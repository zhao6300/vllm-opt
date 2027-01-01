// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Build Anthropic responses and stream events from the chat event stream.
//!
//! Port of `messages_full_converter` and `message_stream_converter` in
//! `vllm/entrypoints/anthropic/serving.py`. Python converts the OpenAI chat
//! response and chunks; this converts the `vllm-chat` events those are built
//! from, so it sees the same text, reasoning and tool-call deltas.

use std::collections::HashMap;

use serde_json::{Map, Value};
use uuid::Uuid;
use vllm_chat::{AssistantBlockKind, AssistantMessageExt as _, ChatEvent, FinishReason};
use vllm_engine_core_client::protocol::output::StopReason as EngineStopReason;

use super::types::{
    AssistantRole, ContentDelta, ErrorDetail, MessageDelta, MessageType, MessagesResponse,
    OutputTokensDetails, ResponseContentBlock, StartMessage, StopReason, StreamEvent, Usage,
};
use crate::error::{ApiError, invalid_request};
use crate::routes::openai::utils::types::Usage as ChatUsage;

/// Anthropic's `error.type` for an HTTP status. SDKs dispatch on it, so it
/// uses Anthropic's vocabulary rather than vLLM's error class names.
pub fn error_type(status: u16) -> &'static str {
    match status {
        400 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        // vLLM reports overload as HTTP 503.
        503 => "overloaded_error",
        status if status >= 500 => "api_error",
        _ => "invalid_request_error",
    }
}

/// The Anthropic error detail of an [`ApiError`].
pub fn error_detail(error: &ApiError) -> ErrorDetail {
    ErrorDetail {
        kind: error_type(error.status_code().as_u16()),
        message: error.to_error_response().error.message,
    }
}

/// `_build_anthropic_usage`.
///
/// Anthropic defines `total_input == input_tokens + cache_read +
/// cache_creation`. vLLM's `prompt_tokens` is the total, so `input_tokens =
/// prompt_tokens - cache_read - cache_creation`. Cache fields come from
/// `prompt_tokens_details` and are omitted when it is absent (for example
/// with `--enable-prompt-tokens-details` off).
/// `output_tokens_details.thinking_tokens` is taken from
/// `completion_tokens_details.reasoning_tokens`.
pub fn anthropic_usage(usage: &ChatUsage) -> Usage {
    let mut input_tokens = usage.prompt_tokens;
    let (mut cache_read, mut cache_creation) = (None, None);
    if let Some(details) = &usage.prompt_tokens_details {
        input_tokens = input_tokens.saturating_sub(details.cached_tokens);
        cache_read = Some(details.cached_tokens);
        input_tokens = input_tokens.saturating_sub(details.created_cache_tokens);
        cache_creation = Some(details.created_cache_tokens);
    }
    Usage {
        input_tokens,
        output_tokens: usage.completion_tokens.unwrap_or(0),
        cache_creation_input_tokens: cache_creation,
        cache_read_input_tokens: cache_read,
        output_tokens_details: (usage.completion_tokens_details.as_ref()).map(|details| {
            OutputTokensDetails {
                thinking_tokens: details.reasoning_tokens,
            }
        }),
    }
}

/// `_to_anthropic_stop_reason`: map a finish reason to Anthropic's
/// `(stop_reason, stop_sequence)`.
///
/// Anthropic reports `tool_use` whenever the model invoked a tool; the chat
/// layer finishes a named (forced) tool call with a plain stop, so
/// `tool_used` records whether a `tool_use` block was produced. `max_tokens`
/// always wins. A matched stop string wins unless the tool calls are complete
/// (`tool_complete`): a call it cut short must not run.
pub fn stop_reason(
    finish_reason: &FinishReason,
    tool_used: bool,
    tool_complete: bool,
) -> (Option<StopReason>, Option<String>) {
    match finish_reason {
        FinishReason::Length => (Some(StopReason::MaxTokens), None),
        FinishReason::Stop(stop) => {
            if tool_complete {
                return (Some(StopReason::ToolUse), None);
            }
            // A matched stop string is a stop sequence; a stop token ID or
            // EOS is not.
            if let Some(EngineStopReason::Text(text)) = stop {
                return (Some(StopReason::StopSequence), Some(text.clone()));
            }
            if tool_used {
                (Some(StopReason::ToolUse), None)
            } else {
                (Some(StopReason::EndTurn), None)
            }
        }
        // Python maps finish reasons other than `stop`/`tool_calls`/`length`
        // (`abort`, `repetition`) to no stop reason.
        FinishReason::Abort | FinishReason::Repetition(_) | FinishReason::Error(_) => (None, None),
    }
}

fn signature() -> String {
    Uuid::new_v4().simple().to_string()
}

/// `messages_full_converter`: reasoning, then text, then the tool calls. An
/// empty completion is one empty text block, Anthropic's canonical shape.
pub fn full_response(
    id: String,
    model: String,
    message: &[vllm_chat::AssistantContentBlock],
    finish_reason: &FinishReason,
    usage: &ChatUsage,
    kv_transfer_params: Option<Value>,
    ec_transfer_params: Option<Value>,
) -> Result<MessagesResponse, ApiError> {
    let tool_used = message.has_tool_calls();
    // Arguments are decoded below, so parsed calls are complete.
    let (stop_reason, stop_sequence) = stop_reason(finish_reason, tool_used, tool_used);

    let mut content = Vec::new();
    if let Some(reasoning) = message.reasoning() {
        content.push(ResponseContentBlock::Thinking {
            thinking: reasoning,
            signature: Some(signature()),
        });
    }
    let text = message.text();
    if !text.is_empty() {
        content.push(ResponseContentBlock::Text { text });
    }
    for call in message.tool_calls() {
        let input: Map<String, Value> = serde_json::from_str(&call.arguments).map_err(|error| {
            invalid_request!("tool call arguments are not a JSON object: {}", error)
        })?;
        content.push(ResponseContentBlock::ToolUse {
            id: call.id.clone(),
            name: call.name.clone(),
            input,
        });
    }
    if content.is_empty() {
        content.push(ResponseContentBlock::Text {
            text: String::new(),
        });
    }
    Ok(MessagesResponse {
        id,
        kind: MessageType::Message,
        role: AssistantRole::Assistant,
        content,
        model,
        stop_reason,
        stop_sequence,
        usage: anthropic_usage(usage),
        kv_transfer_params,
        ec_transfer_params,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockType {
    Text,
    Thinking,
    ToolUse,
}

/// The open content block.
#[derive(Debug)]
struct ActiveBlock {
    kind: BlockType,
    index: usize,
    /// Sent as a `signature_delta` when a thinking block stops.
    signature: Option<String>,
    tool_use_id: Option<String>,
}

/// `message_stream_converter`'s state machine.
///
/// Text that arrives while a `tool_use` block is open is buffered and sent as
/// its own text block once the tool block stops, so a tool call's input is
/// never interleaved with text.
pub struct MessageStreamer {
    id: String,
    model: String,
    /// Index of the next content block.
    next_index: usize,
    active: Option<ActiveBlock>,
    pending_text: Vec<String>,
    tool_used: bool,
    /// Streamed arguments of the latest `tool_use` block; only the last call
    /// can be cut short by a stop string.
    last_tool_args: String,
    tool_index_to_id: HashMap<usize, String>,
}

impl MessageStreamer {
    pub fn new(id: String, model: String) -> Self {
        Self {
            id,
            model,
            next_index: 0,
            active: None,
            pending_text: Vec::new(),
            tool_used: false,
            last_tool_args: String::new(),
            tool_index_to_id: HashMap::new(),
        }
    }

    /// Events for one chat event. A `Done` that carries an engine error is the
    /// caller's to report through [`Self::on_error`].
    pub fn on_event(&mut self, event: &ChatEvent) -> Vec<StreamEvent> {
        match event {
            ChatEvent::Start {
                prompt_token_ids, ..
            } => vec![StreamEvent::MessageStart {
                message: StartMessage {
                    id: self.id.clone(),
                    kind: MessageType::Message,
                    role: AssistantRole::Assistant,
                    content: vec![],
                    model: self.model.clone(),
                    stop_reason: None,
                    stop_sequence: None,
                    // Deviation: Python's first chunk also carries the cache
                    // split when prompt-token details are enabled; the chat
                    // event stream knows it only at the end.
                    usage: Usage {
                        input_tokens: prompt_token_ids.len(),
                        output_tokens: 0,
                        cache_creation_input_tokens: None,
                        cache_read_input_tokens: None,
                        output_tokens_details: None,
                    },
                },
            }],
            ChatEvent::BlockDelta { kind, delta, .. } if !delta.is_empty() => match kind {
                AssistantBlockKind::Reasoning => {
                    let mut events = Vec::new();
                    if self.active_kind() != Some(BlockType::Thinking) {
                        events.extend(self.stop_and_flush());
                        events.push(self.start_block(ResponseContentBlock::Thinking {
                            thinking: String::new(),
                            signature: None,
                        }));
                    }
                    events.push(self.delta(ContentDelta::Thinking {
                        thinking: delta.clone(),
                    }));
                    events
                }
                AssistantBlockKind::Text { .. } => {
                    if self.active_kind() == Some(BlockType::ToolUse) {
                        self.pending_text.push(delta.clone());
                        return vec![];
                    }
                    let mut events = Vec::new();
                    if self.active_kind() != Some(BlockType::Text) {
                        events.extend(self.stop_and_flush());
                        events.push(self.start_block(ResponseContentBlock::Text {
                            text: String::new(),
                        }));
                    }
                    events.push(self.delta(ContentDelta::Text {
                        text: delta.clone(),
                    }));
                    events
                }
                AssistantBlockKind::ToolCall => vec![],
            },
            ChatEvent::ToolCallStart { index, id, name } => {
                self.tool_index_to_id.insert(*index, id.clone());
                if self.active_tool_use_id() == Some(id.as_str()) {
                    return vec![];
                }
                let mut events = self.stop_and_flush();
                self.tool_used = true;
                self.last_tool_args.clear();
                events.push(self.start_block(ResponseContentBlock::ToolUse {
                    id: id.clone(),
                    name: name.clone(),
                    input: Map::new(),
                }));
                events
            }
            ChatEvent::ToolCallArgumentsDelta { index, delta } if !delta.is_empty() => {
                // Arguments of a call whose block was already closed by other
                // content are dropped, as in Python.
                let tool_use_id = self.tool_index_to_id.get(index).map(String::as_str);
                if tool_use_id.is_none() || self.active_tool_use_id() != tool_use_id {
                    return vec![];
                }
                self.last_tool_args.push_str(delta);
                vec![self.delta(ContentDelta::InputJson {
                    partial_json: delta.clone(),
                })]
            }
            _ => vec![],
        }
    }

    /// The closing events of a generation that finished normally.
    pub fn on_finish(
        &mut self,
        finish_reason: &FinishReason,
        usage: &ChatUsage,
    ) -> Vec<StreamEvent> {
        let mut events = self.stop_and_flush();
        let tool_complete = self.tool_used
            && serde_json::from_str::<serde::de::IgnoredAny>(&self.last_tool_args).is_ok();
        let (stop_reason, stop_sequence) =
            stop_reason(finish_reason, self.tool_used, tool_complete);
        events.push(StreamEvent::MessageDelta {
            delta: MessageDelta {
                stop_reason,
                stop_sequence,
            },
            usage: anthropic_usage(usage),
        });
        events.push(StreamEvent::MessageStop);
        events
    }

    /// Close the open block without flushing buffered text, then report the
    /// error. No `message_stop` follows, as in Python.
    pub fn on_error(&mut self, error: &ApiError) -> Vec<StreamEvent> {
        let mut events = self.stop_active_block();
        events.push(StreamEvent::Error {
            error: error_detail(error),
        });
        events
    }

    fn active_kind(&self) -> Option<BlockType> {
        self.active.as_ref().map(|block| block.kind)
    }

    fn active_tool_use_id(&self) -> Option<&str> {
        self.active.as_ref()?.tool_use_id.as_deref()
    }

    fn start_block(&mut self, block: ResponseContentBlock) -> StreamEvent {
        let (kind, signature, tool_use_id) = match &block {
            ResponseContentBlock::Text { .. } => (BlockType::Text, None, None),
            ResponseContentBlock::Thinking { .. } => (BlockType::Thinking, Some(signature()), None),
            ResponseContentBlock::ToolUse { id, .. } => {
                (BlockType::ToolUse, None, Some(id.clone()))
            }
        };
        self.active = Some(ActiveBlock {
            kind,
            index: self.next_index,
            signature,
            tool_use_id,
        });
        StreamEvent::ContentBlockStart {
            content_block: block,
            index: self.next_index,
        }
    }

    fn delta(&self, delta: ContentDelta) -> StreamEvent {
        StreamEvent::ContentBlockDelta {
            delta,
            index: self.active.as_ref().map_or(self.next_index, |block| block.index),
        }
    }

    fn stop_active_block(&mut self) -> Vec<StreamEvent> {
        let Some(block) = self.active.take() else {
            return vec![];
        };
        let mut events = Vec::new();
        if let Some(signature) = block.signature {
            events.push(StreamEvent::ContentBlockDelta {
                delta: ContentDelta::Signature { signature },
                index: block.index,
            });
        }
        events.push(StreamEvent::ContentBlockStop { index: block.index });
        self.next_index += 1;
        events
    }

    /// Stop the open block, then send buffered text as its own block.
    fn stop_and_flush(&mut self) -> Vec<StreamEvent> {
        let buffered = std::mem::take(&mut self.pending_text);
        let mut events = self.stop_active_block();
        if buffered.is_empty() {
            return events;
        }
        events.push(self.start_block(ResponseContentBlock::Text {
            text: String::new(),
        }));
        events.push(self.delta(ContentDelta::Text {
            text: buffered.concat(),
        }));
        events.extend(self.stop_active_block());
        events
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vllm_chat::AssistantToolCall;

    use super::*;
    use crate::routes::openai::utils::types::{CompletionTokenUsageInfo, PromptTokenUsageInfo};

    fn usage(details: bool) -> ChatUsage {
        ChatUsage {
            prompt_tokens: 100,
            total_tokens: 105,
            completion_tokens: Some(5),
            prompt_tokens_details: details.then_some(PromptTokenUsageInfo {
                cached_tokens: 80,
                created_cache_tokens: 10,
            }),
            completion_tokens_details: None,
        }
    }

    fn render(events: &[StreamEvent]) -> String {
        events
            .iter()
            .map(|event| {
                format!(
                    "{} {}",
                    event.event_type(),
                    serde_json::to_string(event).unwrap()
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn text(kind: AssistantBlockKind, delta: &str) -> ChatEvent {
        ChatEvent::BlockDelta {
            index: 0,
            kind,
            delta: delta.to_string(),
            token_count: 0,
            logprobs: Vec::new(),
        }
    }

    /// Signatures are random; fix them for snapshots.
    fn fixed(events: Vec<StreamEvent>) -> Vec<StreamEvent> {
        events
            .into_iter()
            .map(|event| match event {
                StreamEvent::ContentBlockDelta {
                    delta: ContentDelta::Signature { .. },
                    index,
                } => StreamEvent::ContentBlockDelta {
                    delta: ContentDelta::Signature {
                        signature: "<sig>".to_string(),
                    },
                    index,
                },
                event => event,
            })
            .collect()
    }

    #[test]
    fn usage_subtracts_cache_tokens() {
        expect_test::expect![[r#"
            {"input_tokens":10,"output_tokens":5,"cache_creation_input_tokens":10,"cache_read_input_tokens":80}
            {"input_tokens":100,"output_tokens":5}"#]]
        .assert_eq(&format!(
            "{}\n{}",
            serde_json::to_string(&anthropic_usage(&usage(true))).unwrap(),
            serde_json::to_string(&anthropic_usage(&usage(false))).unwrap()
        ));
    }

    /// A route that counts reasoning tokens reports them as thinking tokens.
    #[test]
    fn usage_reports_reasoning_tokens_as_thinking_tokens() {
        let usage = ChatUsage {
            completion_tokens_details: Some(CompletionTokenUsageInfo {
                reasoning_tokens: 3,
            }),
            ..usage(false)
        };
        expect_test::expect![[r#"{"input_tokens":100,"output_tokens":5,"output_tokens_details":{"thinking_tokens":3}}"#]]
            .assert_eq(&serde_json::to_string(&anthropic_usage(&usage)).unwrap());
    }

    #[test]
    fn stop_reasons() {
        let text = || FinishReason::Stop(Some(EngineStopReason::Text("END".to_string())));
        let cases = [
            stop_reason(&FinishReason::Length, true, true),
            stop_reason(&FinishReason::Stop(None), false, false),
            stop_reason(&text(), false, false),
            stop_reason(&text(), true, false),
            stop_reason(&text(), true, true),
            stop_reason(
                &FinishReason::Stop(Some(EngineStopReason::TokenId(7))),
                false,
                false,
            ),
            stop_reason(&FinishReason::Stop(None), true, false),
            stop_reason(&FinishReason::Abort, false, false),
        ];
        expect_test::expect![[r#"
            [
                (
                    Some(
                        MaxTokens,
                    ),
                    None,
                ),
                (
                    Some(
                        EndTurn,
                    ),
                    None,
                ),
                (
                    Some(
                        StopSequence,
                    ),
                    Some(
                        "END",
                    ),
                ),
                (
                    Some(
                        StopSequence,
                    ),
                    Some(
                        "END",
                    ),
                ),
                (
                    Some(
                        ToolUse,
                    ),
                    None,
                ),
                (
                    Some(
                        EndTurn,
                    ),
                    None,
                ),
                (
                    Some(
                        ToolUse,
                    ),
                    None,
                ),
                (
                    None,
                    None,
                ),
            ]
        "#]]
        .assert_debug_eq(&cases);
    }

    #[test]
    fn stream_orders_blocks_and_buffers_text_during_tool_use() {
        let mut streamer = MessageStreamer::new("chatcmpl-1".to_string(), "m".to_string());
        let mut events = Vec::new();
        for event in [
            ChatEvent::Start {
                prompt_token_ids: Arc::from(vec![1, 2, 3]),
                prompt_logprobs: None,
                prompt_cache_usage: Default::default(),
            },
            text(AssistantBlockKind::Reasoning, "think"),
            text(AssistantBlockKind::Text { phase: None }, ""),
            text(AssistantBlockKind::Text { phase: None }, "hi"),
            ChatEvent::ToolCallStart {
                index: 0,
                id: "call_1".to_string(),
                name: "f".to_string(),
            },
            ChatEvent::ToolCallArgumentsDelta {
                index: 0,
                delta: "{\"a\":".to_string(),
            },
            text(AssistantBlockKind::Text { phase: None }, "late"),
            ChatEvent::ToolCallArgumentsDelta {
                index: 0,
                delta: " 1}".to_string(),
            },
            ChatEvent::ToolCallEnd {
                index: 0,
                call: AssistantToolCall {
                    id: "call_1".to_string(),
                    name: "f".to_string(),
                    arguments: "{\"a\": 1}".to_string(),
                },
            },
        ] {
            events.extend(streamer.on_event(&event));
        }
        events.extend(streamer.on_finish(
            &FinishReason::Stop(Some(EngineStopReason::Text("</x>".to_string()))),
            &usage(true),
        ));
        expect_test::expect![[r#"
            message_start {"type":"message_start","message":{"id":"chatcmpl-1","type":"message","role":"assistant","content":[],"model":"m","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":3,"output_tokens":0}}}
            content_block_start {"type":"content_block_start","content_block":{"type":"thinking","thinking":""},"index":0}
            content_block_delta {"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"think"},"index":0}
            content_block_delta {"type":"content_block_delta","delta":{"type":"signature_delta","signature":"<sig>"},"index":0}
            content_block_stop {"type":"content_block_stop","index":0}
            content_block_start {"type":"content_block_start","content_block":{"type":"text","text":""},"index":1}
            content_block_delta {"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"},"index":1}
            content_block_stop {"type":"content_block_stop","index":1}
            content_block_start {"type":"content_block_start","content_block":{"type":"tool_use","id":"call_1","name":"f","input":{}},"index":2}
            content_block_delta {"type":"content_block_delta","delta":{"type":"input_json_delta","partial_json":"{\"a\":"},"index":2}
            content_block_delta {"type":"content_block_delta","delta":{"type":"input_json_delta","partial_json":" 1}"},"index":2}
            content_block_stop {"type":"content_block_stop","index":2}
            content_block_start {"type":"content_block_start","content_block":{"type":"text","text":""},"index":3}
            content_block_delta {"type":"content_block_delta","delta":{"type":"text_delta","text":"late"},"index":3}
            content_block_stop {"type":"content_block_stop","index":3}
            message_delta {"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"input_tokens":10,"output_tokens":5,"cache_creation_input_tokens":10,"cache_read_input_tokens":80}}
            message_stop {"type":"message_stop"}"#]]
        .assert_eq(&render(&fixed(events)));
    }

    #[test]
    fn stream_error_closes_the_block_without_flushing() {
        let mut streamer = MessageStreamer::new("id".to_string(), "m".to_string());
        streamer.on_event(&ChatEvent::ToolCallStart {
            index: 0,
            id: "call_1".to_string(),
            name: "f".to_string(),
        });
        streamer.on_event(&text(AssistantBlockKind::Text { phase: None }, "buffered"));
        let events = streamer.on_error(&ApiError::ServiceUnavailable {
            message: "busy".to_string(),
        });
        expect_test::expect![[r#"
            content_block_stop {"type":"content_block_stop","index":0}
            error {"type":"error","error":{"type":"overloaded_error","message":"busy"}}"#]]
        .assert_eq(&render(&events));
    }

    #[test]
    fn full_response_orders_thinking_text_and_tool_use() {
        let message = vec![
            vllm_chat::AssistantContentBlock::Text {
                text: "a".to_string(),
                phase: None,
            },
            vllm_chat::AssistantContentBlock::Reasoning {
                text: "r".to_string(),
            },
            vllm_chat::AssistantContentBlock::ToolCall(AssistantToolCall {
                id: "call_1".to_string(),
                name: "f".to_string(),
                arguments: "{\"x\": 1}".to_string(),
            }),
        ];
        let mut response = full_response(
            "chatcmpl-1".to_string(),
            "m".to_string(),
            &message,
            &FinishReason::Stop(None),
            &usage(false),
            None,
            None,
        )
        .unwrap();
        if let ResponseContentBlock::Thinking { signature, .. } = &mut response.content[0] {
            assert_eq!(signature.as_ref().unwrap().len(), 32);
            *signature = Some("<sig>".to_string());
        }
        expect_test::expect![[r#"
            {"id":"chatcmpl-1","type":"message","role":"assistant","content":[{"type":"thinking","thinking":"r","signature":"<sig>"},{"type":"text","text":"a"},{"type":"tool_use","id":"call_1","name":"f","input":{"x":1}}],"model":"m","stop_reason":"tool_use","usage":{"input_tokens":100,"output_tokens":5}}"#]]
        .assert_eq(&serde_json::to_string(&response).unwrap());

        let empty = full_response(
            "id".to_string(),
            "m".to_string(),
            &[],
            &FinishReason::Length,
            &usage(false),
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(&empty.content).unwrap(),
            serde_json::json!([{"type": "text", "text": ""}])
        );
    }
}
