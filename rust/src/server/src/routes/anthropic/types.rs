// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Wire types of the Anthropic Messages API.
//!
//! Mirrors `vllm/entrypoints/anthropic/protocol.py`. Like the pydantic models,
//! unknown fields are ignored. Python's field and model validators run in
//! [`MessagesRequest::validate`] and [`CountTokensRequest::validate`], whose
//! errors use the shared "Bad Request" envelope like Python's request
//! validation handler; the tool `type` check runs during deserialization so it
//! wins over a missing `input_schema`, as in Python.

use std::collections::HashMap;

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};

use crate::error::ApiError;
use crate::routes::inference::generate::MmPayload;
use crate::routes::openai::utils::types::{VllmXargs, deserialize_request_top_k};

/// A `system` prompt or message `content`: a string or content blocks.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Blocks(Vec<ContentBlock>),
}

impl MessageContent {
    /// The content blocks, empty for string content.
    pub fn blocks(&self) -> &[ContentBlock] {
        match self {
            Self::Text(_) => &[],
            Self::Blocks(blocks) => blocks,
        }
    }
}

/// One request content block. Like Python's single `AnthropicContentBlock`
/// model, every field is optional unless noted, and fields of other block
/// types are ignored.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    Text {
        #[serde(default)]
        text: Option<String>,
    },
    Image {
        #[serde(default)]
        source: Option<Map<String, Value>>,
    },
    /// Not parsed: replaced with a note telling the model it was not read.
    Document {},
    ToolUse {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        name: Option<String>,
        #[serde(default)]
        input: Option<Map<String, Value>>,
    },
    ToolResult {
        #[serde(default)]
        tool_use_id: Option<String>,
        #[serde(default)]
        content: Option<ToolResultContent>,
    },
    ToolReference {},
    Thinking {
        #[serde(default)]
        thinking: Option<String>,
    },
    /// Safety-filtered reasoning with opaque `data`; accepted and skipped.
    RedactedThinking {},
    /// Adds a tool mid-conversation. Only allowed in `system` role messages.
    ToolAddition {
        tool: ToolChange,
    },
    /// Removes a tool mid-conversation. Only allowed in `system` role
    /// messages, and only by reference.
    ToolRemoval {
        tool: ToolChange,
    },
}

impl ContentBlock {
    /// The tool change of a `tool_addition` or `tool_removal` block.
    pub fn tool_change(&self) -> Option<(ToolChangeKind, &ToolChange)> {
        match self {
            Self::ToolAddition { tool } => Some((ToolChangeKind::Addition, tool)),
            Self::ToolRemoval { tool } => Some((ToolChangeKind::Removal, tool)),
            _ => None,
        }
    }
}

/// `content` of a `tool_result` block.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum ToolResultContent {
    Text(String),
    Items(Vec<Map<String, Value>>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolChangeKind {
    Addition,
    Removal,
}

impl ToolChangeKind {
    pub fn block_type(self) -> &'static str {
        match self {
            Self::Addition => "tool_addition",
            Self::Removal => "tool_removal",
        }
    }
}

/// The tool named or defined by a `tool_addition`/`tool_removal` block.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolChange {
    ToolReference { name: String },
    ToolDefinition { definition: Tool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    User,
    Assistant,
    System,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: MessageContent,
}

/// A custom tool. Anthropic-defined tools (`web_search_*`, `bash_*`, ...)
/// are rejected by `type` before their missing `input_schema` is reported.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(try_from = "Map<String, Value>")]
pub struct Tool {
    pub name: String,
    pub description: Option<String>,
    /// JSON Schema of the input; `type` defaults to `object`.
    pub input_schema: Map<String, Value>,
    pub strict: Option<bool>,
    pub defer_loading: Option<bool>,
}

#[derive(Deserialize)]
struct ToolFields {
    name: String,
    #[serde(default)]
    description: Option<String>,
    input_schema: Map<String, Value>,
    #[serde(default)]
    strict: Option<bool>,
    #[serde(default)]
    defer_loading: Option<bool>,
}

impl TryFrom<Map<String, Value>> for Tool {
    type Error = String;

    fn try_from(map: Map<String, Value>) -> Result<Self, String> {
        match map.get("type") {
            None | Some(Value::Null) => {}
            Some(Value::String(tool_type)) if tool_type == "custom" => {}
            Some(tool_type) => {
                return Err(format!(
                    "tool type {} is not supported; only custom tools with an input_schema are \
                     supported",
                    python_repr(tool_type)
                ));
            }
        }
        let ToolFields {
            name,
            description,
            mut input_schema,
            strict,
            defer_loading,
        } = serde_json::from_value(Value::Object(map)).map_err(|error| error.to_string())?;
        input_schema
            .entry("type")
            .or_insert_with(|| Value::String("object".to_string()));
        Ok(Self {
            name,
            description,
            input_schema,
            strict,
            defer_loading,
        })
    }
}

/// `tool_choice`. `disable_parallel_tool_use` applies to every type.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ToolChoice {
    #[serde(rename = "type")]
    pub kind: ToolChoiceKind,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub disable_parallel_tool_use: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoiceKind {
    Auto,
    Any,
    Tool,
    None,
}

/// Effort levels of `output_config.effort`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl Effort {
    pub const ALL: [Self; 5] = [Self::Low, Self::Medium, Self::High, Self::XHigh, Self::Max];
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct JsonOutputFormat {
    /// Python's `json_schema` field, spelled by its `schema` alias.
    #[serde(default)]
    pub schema: Option<Map<String, Value>>,
    #[serde(rename = "type", default)]
    pub _kind: JsonSchemaKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JsonSchemaKind {
    #[default]
    JsonSchema,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct OutputConfig {
    #[serde(default)]
    pub effort: Option<Effort>,
    #[serde(default)]
    pub format: Option<JsonOutputFormat>,
}

/// `thinking.display`: accepted but ignored, as in Python; reasoning is always
/// returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingDisplay {
    Summarized,
    Omitted,
    Updates,
}

/// Extended-thinking configuration.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ThinkingConfig {
    /// Thinking with a fixed token budget (at least 1024).
    Enabled {
        budget_tokens: i64,
        #[serde(default, rename = "display")]
        _display: Option<ThinkingDisplay>,
    },
    Disabled,
    /// Thinking whose depth the model chooses.
    Adaptive {
        #[serde(default, rename = "display")]
        _display: Option<ThinkingDisplay>,
    },
    /// Off up front but may resume between tool calls. vLLM maps this to
    /// disabled thinking; any reasoning the model emits is still returned.
    BetweenTools,
}

impl ThinkingConfig {
    /// Whether this disables upfront thinking.
    pub fn is_disabled(&self) -> bool {
        matches!(self, Self::Disabled | Self::BetweenTools)
    }
}

/// The fields `/v1/messages`, `/v1/messages/count_tokens` and
/// `/v1/messages/render` all lower into the chat prompt.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct PromptFields {
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(default)]
    pub system: Option<MessageContent>,
    #[serde(default)]
    pub output_config: Option<OutputConfig>,
    #[serde(default)]
    pub thinking: Option<ThinkingConfig>,
    #[serde(default)]
    pub tool_choice: Option<ToolChoice>,
    #[serde(default)]
    pub tools: Option<Vec<Tool>>,
    /// Extra keyword arguments for the chat template (vLLM extension).
    #[serde(default)]
    pub chat_template_kwargs: Option<HashMap<String, Value>>,
}

impl PromptFields {
    /// Python's `validate_model`, `validate_system`, the message role check
    /// of tool changes, and the `tool_choice` and `thinking` validators.
    fn validate(&self) -> Result<(), ApiError> {
        if self.model.is_empty() {
            return Err(validation_error("Model is required", "body.model"));
        }
        if let Some(system) = &self.system {
            reject_tool_changes(system, "body.system")?;
        }
        for message in &self.messages {
            if message.role != Role::System {
                reject_tool_changes(&message.content, "body.messages")?;
            }
            for block in message.content.blocks() {
                if let ContentBlock::ToolRemoval { tool } = block
                    && !matches!(tool, ToolChange::ToolReference { .. })
                {
                    return Err(validation_error(
                        "tool_removal only accepts a tool_reference",
                        "body.messages",
                    ));
                }
            }
        }
        if let Some(choice) = &self.tool_choice
            && choice.kind == ToolChoiceKind::Tool
            && choice.name.as_deref().is_none_or(str::is_empty)
        {
            return Err(validation_error(
                "tool_choice.name is required when type is 'tool'",
                "body.tool_choice",
            ));
        }
        if let Some(ThinkingConfig::Enabled { budget_tokens, .. }) = &self.thinking
            && *budget_tokens < 1024
        {
            return Err(validation_error(
                "thinking.budget_tokens must be greater than or equal to 1024",
                "body.thinking.enabled.budget_tokens",
            ));
        }
        Ok(())
    }
}

fn reject_tool_changes(content: &MessageContent, param: &str) -> Result<(), ApiError> {
    match content
        .blocks()
        .iter()
        .find_map(|block| block.tool_change().map(|(kind, _)| kind))
    {
        Some(kind) => Err(validation_error(
            &format!(
                "{} blocks are only allowed in messages with role \"system\"",
                kind.block_type()
            ),
            param,
        )),
        None => Ok(()),
    }
}

/// An error of Python's request validation, which answers 400 with the
/// shared envelope rather than the Anthropic one.
fn validation_error(message: &str, param: &str) -> ApiError {
    ApiError::JsonParseError {
        message: message.to_string(),
        param: Some(param.to_string()),
    }
}

/// `POST /v1/messages` (and `/v1/messages/render`) request.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct MessagesRequest {
    #[serde(flatten, deserialize_with = "crate::utils::json::flattened")]
    pub prompt: PromptFields,
    pub max_tokens: i64,
    /// Accepted and ignored, as in Python.
    #[serde(default, rename = "metadata")]
    pub _metadata: Option<Map<String, Value>>,
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(default, deserialize_with = "null_as_false")]
    pub stream: bool,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default, deserialize_with = "deserialize_request_top_k")]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub top_p: Option<f32>,

    // vLLM-specific fields that are not in the Anthropic spec.
    /// What the render response's `features` carry; only read by
    /// `/v1/messages/render`.
    #[serde(default)]
    pub mm_payload: Option<MmPayload>,
    /// Deprecated alias: `false` means `mm_payload: "none"`.
    #[serde(default)]
    pub return_mm_kwargs: Option<bool>,
    #[serde(default)]
    pub cache_salt: Option<String>,
    #[serde(default)]
    pub watermarking: Option<bool>,
    #[serde(default)]
    pub min_tokens: u32,
    #[serde(default)]
    pub kv_transfer_params: Option<HashMap<String, Value>>,
    #[serde(default)]
    pub ec_transfer_params: Option<HashMap<String, Value>>,
    #[serde(default)]
    pub vllm_xargs: Option<VllmXargs>,
}

fn null_as_false<'de, D: Deserializer<'de>>(deserializer: D) -> Result<bool, D::Error> {
    Ok(Option::<bool>::deserialize(deserializer)?.unwrap_or(false))
}

impl MessagesRequest {
    /// Python's request validators.
    pub fn validate(&self) -> Result<(), ApiError> {
        self.prompt.validate()?;
        if self.max_tokens == 0 {
            return Err(validation_error(
                "max_tokens=0 (prompt-cache pre-warming) is not supported: vLLM samples at \
                 least one token per request, so use max_tokens=1 to warm the cache",
                "body.max_tokens",
            ));
        }
        if self.max_tokens < 0 {
            return Err(validation_error(
                "max_tokens must be positive",
                "body.max_tokens",
            ));
        }
        // P/D prefill legs are sent with max_tokens=1 and never decode; the
        // decode leg carries the client's max_tokens and is still checked.
        let remote_decode = self
            .kv_transfer_params
            .as_ref()
            .and_then(|params| params.get("do_remote_decode"))
            .is_some_and(python_truthy);
        if !remote_decode
            && let Some(ThinkingConfig::Enabled { budget_tokens, .. }) = &self.prompt.thinking
            && *budget_tokens >= self.max_tokens
        {
            return Err(validation_error(
                "thinking.budget_tokens must be less than max_tokens",
                "body",
            ));
        }
        Ok(())
    }
}

/// `POST /v1/messages/count_tokens` request.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct CountTokensRequest {
    #[serde(flatten, deserialize_with = "crate::utils::json::flattened")]
    pub prompt: PromptFields,
}

impl CountTokensRequest {
    pub fn validate(&self) -> Result<(), ApiError> {
        self.prompt.validate()
    }
}

/// `POST /v1/messages/count_tokens` response.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CountTokensResponse {
    pub input_tokens: usize,
    pub context_management: ContextManagement,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ContextManagement {
    pub original_input_tokens: usize,
}

/// Token usage. Cache fields are omitted when unknown.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Usage {
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub cache_creation_input_tokens: Option<usize>,
    pub cache_read_input_tokens: Option<usize>,
    pub output_tokens_details: Option<OutputTokensDetails>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OutputTokensDetails {
    pub thinking_tokens: usize,
}

/// Why generation stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    EndTurn,
    MaxTokens,
    StopSequence,
    ToolUse,
}

impl StopReason {
    /// The serialized name, as output logging reports it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::EndTurn => "end_turn",
            Self::MaxTokens => "max_tokens",
            Self::StopSequence => "stop_sequence",
            Self::ToolUse => "tool_use",
        }
    }
}

/// One response content block.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseContentBlock {
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Map<String, Value>,
    },
    /// `signature` is absent on `content_block_start`, like Python.
    Thinking {
        thinking: String,
        signature: Option<String>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MessageType {
    #[default]
    Message,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AssistantRole {
    #[default]
    Assistant,
}

/// Non-streaming `/v1/messages` response. Like Python's
/// `model_dump(exclude_none=True)`, `None` fields are omitted.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MessagesResponse {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: MessageType,
    pub role: AssistantRole,
    pub content: Vec<ResponseContentBlock>,
    pub model: String,
    pub stop_reason: Option<StopReason>,
    pub stop_sequence: Option<String>,
    pub usage: Usage,
    pub kv_transfer_params: Option<Value>,
    pub ec_transfer_params: Option<Value>,
}

/// The `message` of `message_start`. Unlike [`MessagesResponse`], it carries
/// explicit `null` stop fields, as Python's `exclude_unset` dump does.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StartMessage {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: MessageType,
    pub role: AssistantRole,
    pub content: Vec<ResponseContentBlock>,
    pub model: String,
    pub stop_reason: Option<StopReason>,
    pub stop_sequence: Option<String>,
    pub usage: Usage,
}

/// Delta of a `content_block_delta` event.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type")]
pub enum ContentDelta {
    #[serde(rename = "text_delta")]
    Text { text: String },
    #[serde(rename = "input_json_delta")]
    InputJson { partial_json: String },
    #[serde(rename = "thinking_delta")]
    Thinking { thinking: String },
    #[serde(rename = "signature_delta")]
    Signature { signature: String },
}

/// Delta of the `message_delta` event; both fields are always present.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MessageDelta {
    pub stop_reason: Option<StopReason>,
    pub stop_sequence: Option<String>,
}

/// Anthropic error detail.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ErrorDetail {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub message: String,
}

/// One streamed event. The wire `type` is the variant name; the SSE `event:`
/// line repeats it.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StreamEvent {
    MessageStart {
        message: StartMessage,
    },
    ContentBlockStart {
        content_block: ResponseContentBlock,
        index: usize,
    },
    ContentBlockDelta {
        delta: ContentDelta,
        index: usize,
    },
    ContentBlockStop {
        index: usize,
    },
    MessageDelta {
        delta: MessageDelta,
        usage: Usage,
    },
    MessageStop,
    Error {
        error: ErrorDetail,
    },
}

impl StreamEvent {
    pub fn event_type(&self) -> &'static str {
        match self {
            Self::MessageStart { .. } => "message_start",
            Self::ContentBlockStart { .. } => "content_block_start",
            Self::ContentBlockDelta { .. } => "content_block_delta",
            Self::ContentBlockStop { .. } => "content_block_stop",
            Self::MessageDelta { .. } => "message_delta",
            Self::MessageStop => "message_stop",
            Self::Error { .. } => "error",
        }
    }
}

/// Error response body: `{"type": "error", "error": {...}}`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ErrorResponse {
    #[serde(rename = "type")]
    pub kind: ErrorResponseType,
    pub error: ErrorDetail,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorResponseType {
    Error,
}

/// Python's truthiness of a JSON value.
pub fn python_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(number) => number.as_f64().is_some_and(|value| value != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// Python's `str()` of a JSON value, as f-strings print it.
pub fn python_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => python_repr(other),
    }
}

/// Python's `repr()` of a JSON value decoded by `json.loads`.
///
/// Floats use Rust's shortest round-trip form, which matches Python's
/// `repr` except for exponent spelling.
pub fn python_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => python_repr_str(text),
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(python_repr).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(key, value)| format!("{}: {}", python_repr_str(key), python_repr(value)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn python_repr_str(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn request(body: Value) -> Result<MessagesRequest, String> {
        let request: MessagesRequest =
            serde_json::from_value(body).map_err(|error| error.to_string())?;
        request.validate().map_err(|error| error.to_error_response().error.message)?;
        Ok(request)
    }

    fn base() -> Value {
        json!({"model": "m", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]})
    }

    fn with(mut body: Value, key: &str, value: Value) -> Value {
        body[key] = value;
        body
    }

    #[test]
    fn python_validators() {
        let cases = [
            with(base(), "model", json!("")),
            with(base(), "max_tokens", json!(0)),
            with(base(), "max_tokens", json!(-1)),
            with(base(), "tool_choice", json!({"type": "tool"})),
            with(
                base(),
                "thinking",
                json!({"type": "enabled", "budget_tokens": 1000}),
            ),
            with(
                base(),
                "thinking",
                json!({"type": "enabled", "budget_tokens": 2048}),
            ),
            with(
                base(),
                "tools",
                json!([{"type": "web_search_20250305", "name": "w"}]),
            ),
            with(
                base(),
                "system",
                json!([{"type": "tool_addition", "tool": {"type": "tool_reference", "name": "t"}}]),
            ),
            with(
                base(),
                "messages",
                json!([{"role": "system", "content": [
                    {"type": "tool_removal", "tool": {"type": "tool_definition",
                     "definition": {"name": "t", "input_schema": {}}}}
                ]}]),
            ),
            with(
                base(),
                "thinking",
                json!({"type": "enabled", "budget_tokens": 1024, "display": "x"}),
            ),
        ];
        let errors: Vec<String> = cases
            .into_iter()
            .map(|body| request(body).expect_err("invalid request"))
            .collect();
        expect_test::expect![[r#"
            [
                "Model is required",
                "max_tokens=0 (prompt-cache pre-warming) is not supported: vLLM samples at least one token per request, so use max_tokens=1 to warm the cache",
                "max_tokens must be positive",
                "tool_choice.name is required when type is 'tool'",
                "thinking.budget_tokens must be greater than or equal to 1024",
                "thinking.budget_tokens must be less than max_tokens",
                "tool type 'web_search_20250305' is not supported; only custom tools with an input_schema are supported",
                "tool_addition blocks are only allowed in messages with role \"system\"",
                "tool_removal only accepts a tool_reference",
                "unknown variant `x`, expected one of `summarized`, `omitted`, `updates`",
            ]
        "#]]
        .assert_debug_eq(&errors);
    }

    #[test]
    fn remote_decode_skips_the_thinking_budget_check() {
        let body = with(
            with(
                base(),
                "thinking",
                json!({"type": "enabled", "budget_tokens": 2048}),
            ),
            "kv_transfer_params",
            json!({"do_remote_decode": true}),
        );
        request(body).unwrap();
    }

    #[test]
    fn tool_input_schema_type_defaults_to_object() {
        let body = with(
            base(),
            "tools",
            json!([{"type": "custom", "name": "t", "input_schema": {"properties": {}}}]),
        );
        let request = request(body).unwrap();
        assert_eq!(
            request.prompt.tools.unwrap()[0].input_schema["type"],
            json!("object")
        );
    }

    #[test]
    fn python_repr_matches_python() {
        let value = json!([{"type": "text", "text": "it's"}, null, true, 1, "a\"b'c\n"]);
        assert_eq!(
            python_repr(&value),
            r#"[{'type': 'text', 'text': "it's"}, None, True, 1, 'a"b\'c\n']"#
        );
    }
}
