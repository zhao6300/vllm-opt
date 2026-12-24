// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Lower an Anthropic request into the OpenAI chat-completions request the
//! chat route serves.
//!
//! Port of `AnthropicServingMessages.to_chat_completion_request` in
//! `vllm/entrypoints/anthropic/serving.py`, which builds a
//! `ChatCompletionRequest` the same way.

use indexmap::IndexMap;
use serde_json::{Map, Value};
use serde_json_fmt::JsonFormat;

use super::types::{
    ContentBlock, Effort, MessageContent, MessagesRequest, PromptFields, Role, ThinkingConfig,
    Tool as AnthropicTool, ToolChange, ToolChangeKind, ToolChoiceKind, ToolResultContent,
    python_repr, python_str,
};
use crate::error::{ApiError, bail_invalid_request};
use crate::routes::openai::ChatCompletionRequest;
use crate::routes::openai::utils::structured_outputs::{JsonSchemaFormat, ResponseFormat};
use crate::routes::openai::utils::types::{
    ChatMessage, ContentPart, Function, FunctionCallResponse, FunctionChoice, ImageUrl,
    MessageContent as ChatContent, ReasoningEffort, StreamOptions, StringOrArray, Tool, ToolCall,
    ToolChoice, ToolChoiceObject, ToolChoiceValue,
};
use crate::utils::unix_timestamp;

/// Claude Code's attribution header, which carries a per-request hash that
/// defeats prefix caching.
const BILLING_HEADER_PREFIX: &str = "x-anthropic-billing-header";

/// Text substituted for an attachment the server cannot parse, so the model
/// can tell the user it was not read. Same text as Python's
/// `unsupported_attachment_note()`.
const UNSUPPORTED_ATTACHMENT_NOTE: &str = "[附件无法被服务器解析，内容未包含在本次对话中。\
                                           请告知用户该附件未被读取，并请用户粘贴文本内容或改发图片。]";

/// How a request is lowered, resolved per server (see `probe.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptPolicy {
    /// Whether the chat template requires system-first ordering, so inline
    /// system messages are merged into the leading system prompt.
    pub merge_inline_system: bool,
    /// `reasoning_effort` for `thinking.type` `disabled`/`between_tools`.
    pub disabled_thinking_effort: ReasoningEffort,
}

/// Lower the prompt fields: messages, tools, tool choice, output format and
/// thinking. Sampling fields are the caller's; see [`messages_chat_request`].
pub fn prompt_chat_request(
    prompt: PromptFields,
    policy: PromptPolicy,
) -> Result<ChatCompletionRequest, ApiError> {
    let tools = resolve_tools(&prompt)?;
    let PromptFields {
        model,
        messages,
        system,
        output_config,
        thinking,
        tool_choice,
        tools: _,
        chat_template_kwargs,
    } = prompt;

    let mut chat_messages = Vec::new();
    convert_system(
        system.as_ref(),
        &messages,
        policy.merge_inline_system,
        &mut chat_messages,
    );
    convert_messages(messages, policy.merge_inline_system, &mut chat_messages);

    let mut request = ChatCompletionRequest {
        model: Some(model),
        messages: chat_messages,
        chat_template_kwargs,
        ..Default::default()
    };

    // `_handle_output_config`.
    if let Some(output_config) = output_config {
        if let Some(schema) = output_config.format.and_then(|format| format.schema) {
            request.response_format = Some(ResponseFormat::JsonSchema {
                json_schema: JsonSchemaFormat {
                    name: "json_schema".to_string(),
                    description: None,
                    schema: Value::Object(schema),
                    strict: None,
                },
            });
        }
        if let Some(effort) = output_config.effort {
            request.reasoning_effort = Some(effort.into());
        }
    }

    // `_handle_thinking`. `display` is intentionally ignored: suppressing
    // reasoning would mark it ended for structured outputs and drop it from
    // multi-turn history.
    match thinking {
        // "none" clears enable_thinking for templates that honor it; models
        // that cannot disable thinking are configured with a low effort.
        Some(thinking) if thinking.is_disabled() => {
            request.reasoning_effort = Some(policy.disabled_thinking_effort);
        }
        Some(ThinkingConfig::Enabled { budget_tokens, .. }) => {
            request.thinking_token_budget = Some(budget_tokens);
        }
        // "adaptive" pins nothing: the model chooses depth beneath the
        // ceiling already set from output_config.effort.
        _ => {}
    }

    // `_convert_tool_choice`.
    if let Some(choice) = tool_choice {
        request.parallel_tool_calls = Some(!choice.disable_parallel_tool_use.unwrap_or(false));
        request.tool_choice = Some(match choice.kind {
            ToolChoiceKind::Auto => ToolChoice::Value(ToolChoiceValue::Auto),
            ToolChoiceKind::Any => ToolChoice::Value(ToolChoiceValue::Required),
            ToolChoiceKind::None => ToolChoice::Value(ToolChoiceValue::None),
            ToolChoiceKind::Tool => ToolChoice::Object(ToolChoiceObject::Function {
                function: FunctionChoice {
                    name: choice.name.unwrap_or_default(),
                },
            }),
        });
    }

    // `_convert_tools`.
    if let Some(tools) = tools {
        request.tools = Some(tools.into_iter().map(function_tool).collect());
        request.tool_choice.get_or_insert(ToolChoice::Value(ToolChoiceValue::Auto));
    }

    Ok(request)
}

/// Lower a `/v1/messages` request: the prompt plus Python's
/// `_build_base_request` sampling fields and `_handle_streaming_options`.
#[expect(deprecated)]
pub fn messages_chat_request(
    request: MessagesRequest,
    policy: PromptPolicy,
) -> Result<ChatCompletionRequest, ApiError> {
    let MessagesRequest {
        prompt,
        max_tokens,
        _metadata: _,
        stop_sequences,
        stream,
        temperature,
        top_k,
        top_p,
        mm_payload,
        return_mm_kwargs,
        cache_salt,
        watermarking,
        min_tokens,
        kv_transfer_params,
        ec_transfer_params,
        vllm_xargs,
    } = request;
    let max_tokens = u32::try_from(max_tokens).unwrap_or(u32::MAX);
    Ok(ChatCompletionRequest {
        max_tokens: Some(max_tokens),
        max_completion_tokens: Some(max_tokens),
        stop: stop_sequences.map(StringOrArray::Array),
        temperature,
        top_p,
        top_k,
        // Python's default is 0 too, so 0 stays unset like a chat request's.
        min_tokens: (min_tokens != 0).then_some(min_tokens),
        watermarking,
        cache_salt,
        kv_transfer_params,
        ec_transfer_params,
        vllm_xargs,
        stream,
        stream_options: stream.then_some(StreamOptions {
            include_usage: Some(true),
            continuous_usage_stats: Some(true),
        }),
        mm_payload,
        return_mm_kwargs,
        ..prompt_chat_request(prompt, policy)?
    })
}

impl From<Effort> for ReasoningEffort {
    fn from(effort: Effort) -> Self {
        match effort {
            Effort::Low => Self::Low,
            Effort::Medium => Self::Medium,
            Effort::High => Self::High,
            Effort::XHigh => Self::XHigh,
            Effort::Max => Self::Max,
        }
    }
}

fn function_tool(tool: AnthropicTool) -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: Function {
            name: tool.name,
            description: tool.description,
            parameters: Some(tool.input_schema),
            strict: tool.strict,
            defer_loading: tool.defer_loading,
        },
        defer_loading: None,
        namespace: None,
        function_json: None,
    }
}

/// Apply `tool_addition`/`tool_removal` blocks in `messages` to `tools`.
///
/// Chat templates see a single tool list, so this resolves the tools in effect
/// at the end of the conversation: a tool added by reference is no longer
/// deferred, a tool added by value is declared, and a removed tool is dropped.
fn resolve_tools(prompt: &PromptFields) -> Result<Option<Vec<AnthropicTool>>, ApiError> {
    let changes: Vec<_> = prompt
        .messages
        .iter()
        .flat_map(|message| message.content.blocks())
        .filter_map(ContentBlock::tool_change)
        .collect();
    if changes.is_empty() {
        return Ok(prompt.tools.clone());
    }

    // Like a Python dict: a repeated name keeps its first position.
    let mut tools: IndexMap<String, AnthropicTool> = prompt
        .tools
        .iter()
        .flatten()
        .map(|tool| (tool.name.clone(), tool.clone()))
        .collect();
    let mut removed = std::collections::HashSet::new();
    for (kind, change) in changes {
        let name = match change {
            ToolChange::ToolDefinition { definition } => {
                tools.insert(definition.name.clone(), definition.clone());
                definition.name.clone()
            }
            ToolChange::ToolReference { name } => {
                let Some(tool) = tools.get_mut(name) else {
                    bail_invalid_request!(
                        "{} references tool {}, which is not declared in tools",
                        kind.block_type(),
                        python_repr(&Value::String(name.clone()))
                    );
                };
                if kind == ToolChangeKind::Addition {
                    tool.defer_loading = None;
                }
                name.clone()
            }
        };
        if kind == ToolChangeKind::Removal {
            removed.insert(name);
        } else {
            removed.remove(&name);
        }
    }
    Ok(Some(
        tools
            .into_iter()
            .filter(|(name, _)| !removed.contains(name))
            .map(|(_, tool)| tool)
            .collect(),
    ))
}

/// Text of a system prompt or system message, without billing headers.
/// `None` when it has no text blocks.
fn system_text(content: &MessageContent) -> Option<String> {
    match content {
        MessageContent::Text(text) => {
            (!text.starts_with(BILLING_HEADER_PREFIX)).then(|| text.clone())
        }
        MessageContent::Blocks(blocks) => {
            let parts: Vec<&str> = blocks
                .iter()
                .filter_map(|block| match block {
                    ContentBlock::Text { text: Some(text) }
                        if !text.is_empty() && !text.starts_with(BILLING_HEADER_PREFIX) =>
                    {
                        Some(text.as_str())
                    }
                    _ => None,
                })
                .collect();
            (!parts.is_empty()).then(|| parts.concat())
        }
    }
}

/// `_convert_system_message`: the top-level `system` field, plus inline
/// system messages when they must be merged, joined with no separator.
fn convert_system(
    system: Option<&MessageContent>,
    messages: &[super::types::Message],
    merge_inline_system: bool,
    out: &mut Vec<ChatMessage>,
) {
    let mut parts: Vec<String> = Vec::new();
    match system {
        Some(MessageContent::Text(text)) if !text.is_empty() => parts.push(text.clone()),
        Some(MessageContent::Blocks(blocks)) => {
            for block in blocks {
                if let ContentBlock::Text { text: Some(text) } = block
                    && !text.is_empty()
                    && !text.starts_with(BILLING_HEADER_PREFIX)
                {
                    parts.push(text.clone());
                }
            }
        }
        _ => {}
    }
    if merge_inline_system {
        parts.extend(
            messages
                .iter()
                .filter(|message| message.role == Role::System)
                .filter_map(|message| system_text(&message.content))
                .filter(|text| !text.is_empty()),
        );
    }
    if !parts.is_empty() {
        out.push(ChatMessage::System {
            content: Some(ChatContent::Text(parts.concat())),
            tools: None,
            name: None,
            response_format: None,
        });
    }
}

/// `_convert_messages`.
fn convert_messages(
    messages: Vec<super::types::Message>,
    merge_inline_system: bool,
    out: &mut Vec<ChatMessage>,
) {
    for message in messages {
        if message.role == Role::System {
            // Merged into the leading system prompt when required.
            if !merge_inline_system
                && let Some(text) = system_text(&message.content)
                && !text.is_empty()
            {
                out.push(ChatMessage::System {
                    content: Some(ChatContent::Text(text)),
                    tools: None,
                    name: None,
                    response_format: None,
                });
            }
            continue;
        }
        let converted = match message.content {
            MessageContent::Text(text) => ConvertedContent {
                content: Some(ChatContent::Text(text)),
                ..Default::default()
            },
            MessageContent::Blocks(blocks) => convert_blocks(blocks, message.role, out),
        };
        match message.role {
            // A user message left without content (only tool results) is
            // dropped; its reasoning and tool calls have no user slot.
            Role::User => {
                if let Some(content) = converted.content {
                    out.push(ChatMessage::User {
                        content,
                        name: None,
                        task: None,
                    });
                }
            }
            Role::Assistant => out.push(ChatMessage::Assistant {
                content: converted.content,
                name: None,
                tool_calls: (!converted.tool_calls.is_empty()).then_some(converted.tool_calls),
                reasoning: (!converted.reasoning.is_empty()).then(|| converted.reasoning.concat()),
                task: None,
                refusal: None,
            }),
            Role::System => unreachable!("system messages are handled above"),
        }
    }
}

#[derive(Default)]
struct ConvertedContent {
    content: Option<ChatContent>,
    tool_calls: Vec<ToolCall>,
    reasoning: Vec<String>,
}

/// `_convert_message_content`: tool results of a user message become tool
/// messages in `out`, ahead of the message itself.
fn convert_blocks(
    blocks: Vec<ContentBlock>,
    role: Role,
    out: &mut Vec<ChatMessage>,
) -> ConvertedContent {
    let mut parts = Vec::new();
    let mut converted = ConvertedContent::default();
    for block in blocks {
        match block {
            ContentBlock::Text { text: Some(text) } if !text.is_empty() => {
                parts.push(ContentPart::Text { text });
            }
            ContentBlock::Image {
                source: Some(source),
            } if !source.is_empty() => parts.push(image_part(&source)),
            ContentBlock::Document {} => parts.push(ContentPart::Text {
                text: UNSUPPORTED_ATTACHMENT_NOTE.to_string(),
            }),
            ContentBlock::Thinking {
                thinking: Some(thinking),
            } => converted.reasoning.push(thinking),
            ContentBlock::ToolUse { id, name, input } => converted.tool_calls.push(ToolCall {
                id: id.unwrap_or_else(|| format!("call_{}", unix_timestamp())),
                tool_type: "function".to_string(),
                function: FunctionCallResponse {
                    name: name.unwrap_or_default(),
                    arguments: Some(python_json_dumps(&Value::Object(input.unwrap_or_default()))),
                    namespace: None,
                },
                namespace: None,
            }),
            ContentBlock::ToolResult {
                tool_use_id,
                content,
            } => match role {
                Role::User => convert_user_tool_result(tool_use_id, content, out),
                _ => {
                    let text = match content {
                        None => String::new(),
                        Some(ToolResultContent::Text(text)) => text,
                        Some(ToolResultContent::Items(items)) if items.is_empty() => String::new(),
                        Some(ToolResultContent::Items(items)) => python_repr(&Value::Array(
                            items.into_iter().map(Value::Object).collect(),
                        )),
                    };
                    parts.push(ContentPart::Text {
                        text: format!("Tool result: {text}"),
                    });
                }
            },
            // Redacted thinking is opaque; tool references are expanded inside
            // tool results; tool changes only reach the tool list.
            _ => {}
        }
    }
    converted.content = match parts.len() {
        0 => None,
        1 if matches!(parts[0], ContentPart::Text { .. }) => {
            let Some(ContentPart::Text { text }) = parts.pop() else {
                unreachable!()
            };
            Some(ChatContent::Text(text))
        }
        _ => Some(ChatContent::Parts(parts)),
    };
    converted
}

/// `_convert_user_tool_result`: one tool message, then a user message with
/// any images the result carried.
fn convert_user_tool_result(
    tool_use_id: Option<String>,
    content: Option<ToolResultContent>,
    out: &mut Vec<ChatMessage>,
) {
    let mut text = String::new();
    let mut image_urls = Vec::new();
    let mut tool_references = Vec::new();
    match content {
        Some(ToolResultContent::Text(content)) => text = content,
        Some(ToolResultContent::Items(items)) => {
            let mut text_parts: Vec<String> = Vec::new();
            for item in items {
                match item.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        text_parts.push(item.get("text").map(python_str).unwrap_or_default())
                    }
                    Some("image") => {
                        let source = item
                            .get("source")
                            .and_then(Value::as_object)
                            .cloned()
                            .unwrap_or_default();
                        image_urls.push(image_source_url(&source));
                    }
                    Some("tool_reference") => {
                        let name = ["tool_name", "name"]
                            .into_iter()
                            .filter_map(|key| item.get(key))
                            .find(|value| super::types::python_truthy(value));
                        if let Some(name) = name {
                            tool_references.push(ContentPart::ToolReference {
                                name: python_str(name),
                            });
                        }
                    }
                    Some("document") => text_parts.push(UNSUPPORTED_ATTACHMENT_NOTE.to_string()),
                    _ => {}
                }
            }
            text = text_parts.join("\n");
        }
        None => {}
    }

    let content = if tool_references.is_empty() {
        ChatContent::Text(text)
    } else {
        // One tool message per tool_result. Chat templates that expand tool
        // references check the first content part.
        if !text.is_empty() {
            tool_references.push(ContentPart::Text { text });
        }
        ChatContent::Parts(tool_references)
    };
    out.push(ChatMessage::Tool {
        content,
        tool_call_id: tool_use_id.unwrap_or_default(),
    });
    if !image_urls.is_empty() {
        out.push(ChatMessage::User {
            content: ChatContent::Parts(
                image_urls
                    .into_iter()
                    .map(|url| ContentPart::ImageUrl {
                        image_url: ImageUrl { url, detail: None },
                        uuid: None,
                    })
                    .collect(),
            ),
            name: None,
            task: None,
        });
    }
}

fn image_part(source: &Map<String, Value>) -> ContentPart {
    ContentPart::ImageUrl {
        image_url: ImageUrl {
            url: image_source_url(source),
            detail: None,
        },
        uuid: None,
    }
}

/// `_convert_image_source_to_url`: a `url` source is passed through; any
/// other is base64 data turned into a data URI.
fn image_source_url(source: &Map<String, Value>) -> String {
    let field =
        |key: &str, default: &str| source.get(key).map_or_else(|| default.to_string(), python_str);
    if source.get("type").and_then(Value::as_str) == Some("url") {
        return field("url", "");
    }
    format!(
        "data:{};base64,{}",
        field("media_type", "image/jpeg"),
        field("data", "")
    )
}

/// Python's `json.dumps` with default arguments: `", "`/`": "` separators
/// and non-ASCII escaped. Floats are not reformatted to Python's `repr`.
fn python_json_dumps(value: &Value) -> String {
    JsonFormat::new()
        .comma(", ")
        .and_then(|format| format.colon(": "))
        .expect("valid JSON separators")
        .ascii(true)
        .format_to_string(value)
        .expect("serialize a JSON value")
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::routes::anthropic::types::CountTokensRequest;

    const POLICY: PromptPolicy = PromptPolicy {
        merge_inline_system: false,
        disabled_thinking_effort: ReasoningEffort::None,
    };

    fn lower(body: Value, policy: PromptPolicy) -> Value {
        let request: MessagesRequest = serde_json::from_value(body).unwrap();
        request.validate().unwrap();
        let chat = messages_chat_request(request, policy).unwrap();
        serde_json::to_value(chat).unwrap()
    }

    fn messages(body: Value, policy: PromptPolicy) -> Value {
        lower(body, policy)["messages"].clone()
    }

    fn body(messages: Value) -> Value {
        json!({"model": "m", "max_tokens": 64, "messages": messages})
    }

    #[test]
    fn sampling_fields_and_streaming_options() {
        let chat = lower(
            json!({
                "model": "m", "max_tokens": 64, "stream": true, "stop_sequences": ["x"],
                "temperature": 0.5, "top_p": 0.9, "top_k": 4, "min_tokens": 2,
                "cache_salt": "salt", "watermarking": true, "vllm_xargs": {"a": 1},
                "messages": [{"role": "user", "content": "hi"}]
            }),
            POLICY,
        );
        expect_test::expect![[r#"{"model":"m","max_tokens":64,"max_completion_tokens":64,"stop":["x"],"stream":true,"stream_options":{"include_usage":true,"continuous_usage_stats":true},"temperature":0.5,"top_p":0.8999999761581421,"watermarking":true,"top_k":4,"min_tokens":2,"cache_salt":"salt","vllm_xargs":{"a":1}}"#]]
        .assert_eq(&{
            let mut chat = chat;
            let map = chat.as_object_mut().unwrap();
            map.retain(|key, _| {
                [
                    "model",
                    "max_tokens",
                    "max_completion_tokens",
                    "stop",
                    "temperature",
                    "top_p",
                    "top_k",
                    "min_tokens",
                    "cache_salt",
                    "watermarking",
                    "vllm_xargs",
                    "stream",
                    "stream_options",
                    "tools",
                    "tool_choice",
                ]
                .contains(&key.as_str())
            });
            chat.to_string()
        });
    }

    #[test]
    fn system_prompt_drops_billing_headers_and_keeps_inline_system_in_place() {
        let messages_value = json!([
            {"role": "user", "content": "a"},
            {"role": "system", "content": "reminder"},
            {"role": "system", "content": ""},
            {"role": "user", "content": "b"},
        ]);
        let mut request = body(messages_value);
        request["system"] = json!([
            {"type": "text", "text": "x-anthropic-billing-header: cc=1"},
            {"type": "text", "text": "You are "},
            {"type": "text", "text": "Claude."},
        ]);
        expect_test::expect![[r#"
            [{"role":"system","content":"You are Claude."},{"role":"user","content":"a"},{"role":"system","content":"reminder"},{"role":"user","content":"b"}]"#]]
        .assert_eq(&messages(request.clone(), POLICY).to_string());
        expect_test::expect![[r#"
            [{"role":"system","content":"You are Claude.reminder"},{"role":"user","content":"a"},{"role":"user","content":"b"}]"#]]
        .assert_eq(
            &messages(
                request,
                PromptPolicy {
                    merge_inline_system: true,
                    ..POLICY
                },
            )
            .to_string(),
        );
    }

    #[test]
    fn blocks_become_parts_reasoning_tool_calls_and_tool_messages() {
        let converted = messages(
            body(json!([
                {"role": "user", "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAA"}},
                    {"type": "image", "source": {"type": "url", "url": "https://x/y.png"}},
                    {"type": "document", "source": {}},
                ]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "hm", "signature": "s"},
                    {"type": "redacted_thinking", "data": "opaque"},
                    {"type": "text", "text": "calling"},
                    {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {"q": "é", "n": 1}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [
                        {"type": "text", "text": "r1"},
                        {"type": "text", "text": "r2"},
                        {"type": "image", "source": {"data": "BBB"}},
                    ]},
                    {"type": "text", "text": "next"},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_2", "content": [
                        {"type": "tool_reference", "tool_name": "g"},
                        {"type": "text", "text": "found"},
                    ]},
                ]},
                {"role": "assistant", "content": [
                    {"type": "tool_result", "tool_use_id": "x", "content": [{"type": "text", "text": "it's"}]},
                ]},
            ])),
            POLICY,
        );
        expect_test::expect![[r#"
            [
              {
                "role": "user",
                "content": [
                  {
                    "type": "text",
                    "text": "look"
                  },
                  {
                    "type": "image_url",
                    "image_url": {
                      "url": "data:image/png;base64,AAA"
                    }
                  },
                  {
                    "type": "image_url",
                    "image_url": {
                      "url": "https://x/y.png"
                    }
                  },
                  {
                    "type": "text",
                    "text": "[附件无法被服务器解析，内容未包含在本次对话中。请告知用户该附件未被读取，并请用户粘贴文本内容或改发图片。]"
                  }
                ]
              },
              {
                "role": "assistant",
                "content": "calling",
                "tool_calls": [
                  {
                    "id": "toolu_1",
                    "type": "function",
                    "function": {
                      "name": "f",
                      "arguments": "{\"q\": \"\\u00e9\", \"n\": 1}"
                    }
                  }
                ],
                "reasoning": "hm"
              },
              {
                "role": "tool",
                "content": "r1\nr2",
                "tool_call_id": "toolu_1"
              },
              {
                "role": "user",
                "content": [
                  {
                    "type": "image_url",
                    "image_url": {
                      "url": "data:image/jpeg;base64,BBB"
                    }
                  }
                ]
              },
              {
                "role": "user",
                "content": "next"
              },
              {
                "role": "tool",
                "content": [
                  {
                    "type": "tool_reference",
                    "name": "g"
                  },
                  {
                    "type": "text",
                    "text": "found"
                  }
                ],
                "tool_call_id": "toolu_2"
              },
              {
                "role": "assistant",
                "content": "Tool result: [{'type': 'text', 'text': \"it's\"}]"
              }
            ]"#]]
        .assert_eq(&serde_json::to_string_pretty(&converted).unwrap());
    }

    #[test]
    fn tools_tool_choice_output_config_and_thinking() {
        let mut request = body(json!([{"role": "user", "content": "hi"}]));
        request["tools"] =
            json!([{"name": "f", "description": "d", "input_schema": {}, "strict": true}]);
        request["tool_choice"] = json!({"type": "any", "disable_parallel_tool_use": true});
        request["output_config"] = json!({"effort": "high", "format": {"type": "json_schema", "schema": {"type": "object"}}});
        request["thinking"] = json!({"type": "disabled"});
        let chat = lower(
            request,
            PromptPolicy {
                disabled_thinking_effort: ReasoningEffort::Low,
                ..POLICY
            },
        );
        expect_test::expect![[r#"
            [{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object"},"strict":true}}] "required" false "low" {"type":"json_schema","json_schema":{"name":"json_schema","schema":{"type":"object"}}}"#]]
        .assert_eq(&format!(
            "{} {} {} {} {}",
            chat["tools"],
            chat["tool_choice"],
            chat["parallel_tool_calls"],
            chat["reasoning_effort"],
            chat["response_format"]
        ));

        let mut request = body(json!([{"role": "user", "content": "hi"}]));
        request["tools"] = json!([]);
        request["thinking"] = json!({"type": "enabled", "budget_tokens": 1024});
        request["max_tokens"] = json!(2048);
        request["tool_choice"] = json!({"type": "tool", "name": "f"});
        let chat = lower(request, POLICY);
        expect_test::expect![[r#"[] {"type":"function","function":{"name":"f"}} 1024"#]].assert_eq(
            &format!(
                "{} {} {}",
                chat["tools"], chat["tool_choice"], chat["thinking_token_budget"]
            ),
        );
    }

    #[test]
    fn mid_conversation_tool_changes_resolve_the_tool_list() {
        let request: CountTokensRequest = serde_json::from_value(json!({
            "model": "m",
            "tools": [
                {"name": "a", "input_schema": {}, "defer_loading": true},
                {"name": "b", "input_schema": {}},
            ],
            "messages": [
                {"role": "system", "content": [
                    {"type": "tool_addition", "tool": {"type": "tool_reference", "name": "a"}},
                    {"type": "tool_removal", "tool": {"type": "tool_reference", "name": "b"}},
                    {"type": "tool_addition", "tool": {"type": "tool_definition",
                     "definition": {"name": "c", "input_schema": {"type": "object"}}}},
                ]},
                {"role": "user", "content": "hi"},
            ],
        }))
        .unwrap();
        request.validate().unwrap();
        let chat = prompt_chat_request(request.prompt, POLICY).unwrap();
        let names: Vec<_> = chat
            .tools
            .unwrap()
            .into_iter()
            .map(|tool| (tool.function.name, tool.function.defer_loading))
            .collect();
        assert_eq!(names, [("a".to_string(), None), ("c".to_string(), None)]);

        let request: CountTokensRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "system", "content": [
                {"type": "tool_removal", "tool": {"type": "tool_reference", "name": "x"}},
            ]}],
        }))
        .unwrap();
        let error = prompt_chat_request(request.prompt, POLICY).unwrap_err();
        assert_eq!(
            error.to_error_response().error.message,
            "tool_removal references tool 'x', which is not declared in tools"
        );
    }
}
