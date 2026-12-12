// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Streaming event state machine for the Responses API.
//!
//! Maps the structured `vllm-chat` event stream (`ChatEvent`) onto the OpenAI
//! Responses SSE event protocol. Event shapes and emission order mirror the
//! simple (non-Harmony) streaming path of the Python frontend in
//! `vllm/entrypoints/openai/responses/streaming_events.py`, with one
//! deliberate improvement: item IDs stay consistent between streamed events
//! and the terminal response payload.

use std::sync::Arc;

use serde::Serialize;
use serde_json::{Value, json};
use uuid::Uuid;
use vllm_chat::{
    AssistantBlockKind, AssistantContentBlock, AssistantToolCall, ChatEvent, FinishReason,
};
use vllm_text::DecodedLogprobs;

use crate::routes::openai::utils::logprobs::position_to_chat_logprobs_content;

use super::custom::{InputPrefixDecoder, decode_input};
use super::tools::{ResponsesToolNames, ToolIdentity};
use super::types::{
    AssistantRole, RawMessageAndToken, RawMessageType, ResponseItemStatus,
    ResponseOutputContentPart, ResponseOutputItem, ResponsesResponse, TextPart,
};

/// One Responses API SSE event payload.
///
/// The wire `type` comes from [`Self::event_type`], which also names the SSE
/// `event:` line, so it is added by [`SequencedEvent`] rather than repeated
/// as a serde tag.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub(crate) enum ResponseStreamEvent {
    Created {
        response: Arc<ResponsesResponse>,
    },
    InProgress {
        response: Arc<ResponsesResponse>,
    },
    Completed {
        response: Arc<ResponsesResponse>,
    },
    Incomplete {
        response: Arc<ResponsesResponse>,
    },
    Failed {
        response: Arc<ResponsesResponse>,
    },
    OutputItemAdded {
        output_index: u32,
        item: ResponseOutputItem,
    },
    OutputItemDone {
        output_index: u32,
        item: ResponseOutputItem,
    },
    ContentPartAdded {
        item_id: String,
        output_index: u32,
        content_index: u32,
        part: ResponseStreamPart,
    },
    ContentPartDone {
        item_id: String,
        output_index: u32,
        content_index: u32,
        part: ResponseStreamPart,
    },
    OutputTextDelta {
        item_id: String,
        output_index: u32,
        content_index: u32,
        delta: String,
        /// Logprobs of this delta's tokens, without `bytes`.
        logprobs: Vec<Value>,
    },
    OutputTextDone {
        item_id: String,
        output_index: u32,
        content_index: u32,
        text: String,
        /// Always empty, like Python.
        logprobs: Vec<Value>,
    },
    ReasoningTextDelta {
        item_id: String,
        output_index: u32,
        content_index: u32,
        delta: String,
    },
    ReasoningTextDone {
        item_id: String,
        output_index: u32,
        content_index: u32,
        text: String,
    },
    FunctionCallArgumentsDelta {
        item_id: String,
        output_index: u32,
        delta: String,
    },
    FunctionCallArgumentsDone {
        item_id: String,
        output_index: u32,
        name: String,
        arguments: String,
    },
    CustomToolCallInputDelta {
        item_id: String,
        output_index: u32,
        delta: String,
    },
    CustomToolCallInputDone {
        item_id: String,
        output_index: u32,
        input: String,
    },
}

impl ResponseStreamEvent {
    /// Return the wire event type (used for `type` and the SSE `event:` line).
    pub(crate) fn event_type(&self) -> &'static str {
        match self {
            Self::Created { .. } => "response.created",
            Self::InProgress { .. } => "response.in_progress",
            Self::Completed { .. } => "response.completed",
            Self::Incomplete { .. } => "response.incomplete",
            Self::Failed { .. } => "response.failed",
            Self::OutputItemAdded { .. } => "response.output_item.added",
            Self::OutputItemDone { .. } => "response.output_item.done",
            Self::ContentPartAdded { .. } => "response.content_part.added",
            Self::ContentPartDone { .. } => "response.content_part.done",
            Self::OutputTextDelta { .. } => "response.output_text.delta",
            Self::OutputTextDone { .. } => "response.output_text.done",
            Self::ReasoningTextDelta { .. } => "response.reasoning_text.delta",
            Self::ReasoningTextDone { .. } => "response.reasoning_text.done",
            Self::FunctionCallArgumentsDelta { .. } => "response.function_call_arguments.delta",
            Self::FunctionCallArgumentsDone { .. } => "response.function_call_arguments.done",
            Self::CustomToolCallInputDelta { .. } => "response.custom_tool_call_input.delta",
            Self::CustomToolCallInputDone { .. } => "response.custom_tool_call_input.done",
        }
    }
}

/// Wire form of one event: `type` and `sequence_number` next to the payload,
/// matching how the Python frontend serializes its typed SDK events.
/// `sequence_number` is assigned centrally by the SSE encoder for all events
/// of one request.
#[derive(Debug, Serialize)]
pub(crate) struct SequencedEvent<'a> {
    #[serde(rename = "type")]
    event_type: &'static str,
    sequence_number: u64,
    #[serde(flatten)]
    event: &'a ResponseStreamEvent,
}

impl<'a> SequencedEvent<'a> {
    pub(crate) fn new(event: &'a ResponseStreamEvent, sequence_number: u64) -> Self {
        Self {
            event_type: event.event_type(),
            sequence_number,
            event,
        }
    }
}

/// Content part carried by `response.content_part.*` events.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub(crate) enum ResponseStreamPart {
    Output(ResponseOutputContentPart),
    Reasoning(TextPart),
}

/// A logprob as carried by `response.output_text.delta`: unlike the output
/// item's, it has no `bytes` (OpenAI's `ResponseTextDeltaEvent.Logprob`).
fn stream_logprob(logprob: &Value) -> Value {
    let top = logprob["top_logprobs"].as_array().map(|top| {
        top.iter()
            .map(|entry| json!({"token": entry["token"], "logprob": entry["logprob"]}))
            .collect::<Vec<_>>()
    });
    json!({
        "token": logprob["token"],
        "logprob": logprob["logprob"],
        "top_logprobs": top.unwrap_or_default(),
    })
}

fn extend_part_logprobs(part: &mut ResponseOutputContentPart, extra: &[Value]) {
    if let ResponseOutputContentPart::OutputText { logprobs, .. } = part {
        logprobs.get_or_insert_with(Vec::new).extend_from_slice(extra);
    }
}

fn extend_message_logprobs(item: &mut ResponseOutputItem, item_id: &str, extra: &[Value]) {
    if let ResponseOutputItem::Message { id, content, .. } = item
        && id == item_id
        && let Some(part) = content.first_mut()
    {
        extend_part_logprobs(part, extra);
    }
}

/// Delta event moving the streamed custom tool input to `payload`, if it
/// changed. An input that does not extend what was streamed cannot be
/// retracted, so it is resent in full, as Python does.
fn custom_input_delta(
    item_id: &str,
    output_index: u32,
    streamed: &mut String,
    payload: &str,
) -> Vec<ResponseStreamEvent> {
    if payload == streamed {
        return vec![];
    }
    let delta = payload.strip_prefix(streamed.as_str()).unwrap_or(payload).to_string();
    *streamed = payload.to_string();
    vec![ResponseStreamEvent::CustomToolCallInputDelta {
        item_id: item_id.to_string(),
        output_index,
        delta,
    }]
}

/// State machine that maps one `vllm-chat` event stream onto Responses API
/// SSE events.
///
/// Items open lazily on the first non-empty delta so empty blocks never
/// appear in the stream, matching the Python state machine. Completed items
/// are the response's `output` for both streaming and non-streaming
/// requests, so streamed events and the terminal payload agree about items
/// and IDs.
pub(crate) struct OutputItemStreamer {
    /// The currently open output item, if any.
    current: Option<OpenItem>,
    /// Whether reasoning items appear in the stream and final output.
    include_reasoning: bool,
    /// Reports calls of flat namespaced tool names with their namespace.
    tool_names: ResponsesToolNames,
    /// Items completed so far, in output order.
    completed_items: Vec<ResponseOutputItem>,
    /// Whether the last completed item still owes its `output_item.done`
    /// event: its status is unknown until another item starts or generation
    /// ends.
    last_item_done_pending: bool,
    /// Top-logprobs count when output logprobs are requested.
    top_logprobs: Option<i32>,
    /// Events of the current decoded update, held until its
    /// `LogprobsDelta` arrives (chat emits it after the update's blocks) so
    /// the logprobs go on the update's text delta. Only used with logprobs.
    held: Vec<ResponseStreamEvent>,
    /// Captures the raw prompt and output tokens for `enable_response_messages`.
    raw: Option<RawCapture>,
}

/// Prompt and output tokens of one request, for `enable_response_messages`.
struct RawCapture {
    tokenizer: vllm_text::tokenizer::DynTokenizer,
    skip_special_tokens: bool,
    prompt_tokens: Vec<u32>,
    output_tokens: Vec<u32>,
}

/// The currently streamed assistant output item.
enum OpenItem {
    Reasoning {
        item_id: String,
        text: String,
    },
    Message {
        item_id: String,
        text: String,
        /// Logprobs of the text so far, with `bytes`.
        logprobs: Vec<Value>,
    },
    FunctionCall {
        item_id: String,
        call_id: String,
        /// The name the model called, flat for a namespaced function.
        called_name: String,
        arguments: String,
    },
    /// A `custom` tool call. `arguments` are the shim function arguments;
    /// `payload` is the part of the free-form input already streamed.
    CustomToolCall {
        item_id: String,
        call_id: String,
        name: String,
        arguments: String,
        payload: String,
        decoder: InputPrefixDecoder,
    },
}

impl OutputItemStreamer {
    pub(crate) fn new(
        include_reasoning: bool,
        tool_names: ResponsesToolNames,
        top_logprobs: Option<i32>,
    ) -> Self {
        Self {
            top_logprobs,
            held: Vec::new(),
            raw: None,
            current: None,
            include_reasoning,
            tool_names,
            completed_items: Vec::new(),
            last_item_done_pending: false,
        }
    }

    /// Capture the raw prompt and output tokens, as Python's
    /// `enable_response_messages` does.
    pub(crate) fn with_raw_messages(
        mut self,
        tokenizer: vllm_text::tokenizer::DynTokenizer,
        skip_special_tokens: bool,
    ) -> Self {
        self.raw = Some(RawCapture {
            tokenizer,
            skip_special_tokens,
            prompt_tokens: Vec::new(),
            output_tokens: Vec::new(),
        });
        self
    }

    /// The `input_messages` and `output_messages` of the response, when
    /// requested. Like Python's `SimpleContext`, the prompt is one message
    /// and the output is one message (none when nothing was generated).
    /// `message` is the tokens decoded here: the prompt keeps special
    /// tokens and the output follows `skip_special_tokens`.
    pub(crate) fn take_raw_messages(
        &mut self,
    ) -> Option<(Vec<RawMessageAndToken>, Vec<RawMessageAndToken>)> {
        let raw = self.raw.take()?;
        let message = |tokens: Vec<u32>, skip: bool| RawMessageAndToken {
            message: raw.tokenizer.decode(&tokens, skip).unwrap_or_default(),
            tokens,
            kind: RawMessageType::RawMessageTokens,
        };
        let output = if raw.output_tokens.is_empty() {
            vec![]
        } else {
            vec![message(raw.output_tokens.clone(), raw.skip_special_tokens)]
        };
        Some((vec![message(raw.prompt_tokens.clone(), false)], output))
    }

    /// Process one chat event, returning the SSE events to emit.
    pub(crate) fn on_event(&mut self, event: &ChatEvent) -> Vec<ResponseStreamEvent> {
        let events = self.on_event_inner(event);
        if self.top_logprobs.is_none() {
            return events;
        }
        self.held.extend(events);
        match event {
            ChatEvent::LogprobsDelta {
                logprobs: Some(logprobs),
                ..
            } => {
                self.attach_logprobs(logprobs);
                std::mem::take(&mut self.held)
            }
            ChatEvent::LogprobsDelta { .. } => std::mem::take(&mut self.held),
            _ => vec![],
        }
    }

    /// Put the logprobs of one decoded update on the text delta it produced,
    /// and on the message item that text belongs to.
    fn attach_logprobs(&mut self, logprobs: &DecodedLogprobs) {
        let top_logprobs = self.top_logprobs.unwrap_or(0);
        let full: Vec<Value> = logprobs
            .positions
            .iter()
            .filter_map(|position| {
                position_to_chat_logprobs_content(position, top_logprobs, false).ok()
            })
            .filter_map(|content| serde_json::to_value(content).ok())
            .collect();
        if full.is_empty() {
            return;
        }
        let Some(item_id) = self.held.iter_mut().find_map(|event| match event {
            ResponseStreamEvent::OutputTextDelta {
                item_id,
                logprobs: delta_logprobs,
                ..
            } => {
                *delta_logprobs = full.iter().map(stream_logprob).collect();
                Some(item_id.clone())
            }
            _ => None,
        }) else {
            return;
        };

        // The message may have been closed within the same update.
        if let Some(OpenItem::Message {
            item_id: open_id,
            logprobs,
            ..
        }) = self.current.as_mut()
            && *open_id == item_id
        {
            logprobs.extend(full);
            return;
        }
        for item in self.completed_items.iter_mut() {
            extend_message_logprobs(item, &item_id, &full);
        }
        for event in &mut self.held {
            match event {
                ResponseStreamEvent::OutputItemDone { item, .. } => {
                    extend_message_logprobs(item, &item_id, &full);
                }
                ResponseStreamEvent::ContentPartDone {
                    item_id: part_item,
                    part: ResponseStreamPart::Output(part),
                    ..
                } if *part_item == item_id => extend_part_logprobs(part, &full),
                _ => {}
            }
        }
    }

    fn on_event_inner(&mut self, event: &ChatEvent) -> Vec<ResponseStreamEvent> {
        if let Some(raw) = self.raw.as_mut() {
            match event {
                ChatEvent::Start {
                    prompt_token_ids, ..
                } => raw.prompt_tokens = prompt_token_ids.to_vec(),
                ChatEvent::LogprobsDelta { token_ids, .. } => {
                    raw.output_tokens.extend_from_slice(token_ids);
                }
                _ => {}
            }
        }
        let mut events = match event {
            ChatEvent::Start { .. } | ChatEvent::LogprobsDelta { .. } | ChatEvent::Done { .. } => {
                vec![]
            }
            ChatEvent::BlockStart { .. } => vec![],
            ChatEvent::BlockDelta { kind, delta, .. } => {
                if delta.is_empty() {
                    return vec![];
                }
                match kind {
                    AssistantBlockKind::Reasoning => {
                        if !self.include_reasoning {
                            return vec![];
                        }
                        let mut events = self.open_reasoning_if_needed();
                        events.push(self.reasoning_delta(delta.clone()));
                        events
                    }
                    AssistantBlockKind::Text => {
                        let mut events = self.open_message_if_needed();
                        events.push(self.text_delta(delta.clone()));
                        events
                    }
                    // Tool-calls flow through the dedicated events.
                    AssistantBlockKind::ToolCall => vec![],
                }
            }
            ChatEvent::BlockEnd { block, .. } => match block.kind() {
                AssistantBlockKind::Reasoning if !self.include_reasoning => vec![],
                AssistantBlockKind::Reasoning => self.close_reasoning(block_text(block)),
                AssistantBlockKind::Text => self.close_message(block_text(block)),
                // Tool-call blocks flow through the dedicated events.
                AssistantBlockKind::ToolCall => vec![],
            },
            ChatEvent::ToolCallStart { id, name, .. } => {
                let mut events = self.close_current(None);
                events.push(if self.tool_names.is_custom(name) {
                    self.open_custom_tool_call(id, name)
                } else {
                    self.open_function_call(id, name)
                });
                events
            }
            ChatEvent::ToolCallArgumentsDelta { delta, .. } => {
                if delta.is_empty() {
                    return vec![];
                }
                if matches!(self.current, Some(OpenItem::CustomToolCall { .. })) {
                    return self.custom_tool_call_delta(delta);
                }
                vec![self.function_call_delta(delta.clone())]
            }
            ChatEvent::ToolCallEnd { call, .. } => self.close_current(Some(call)),
        };
        if let Some(position) = events
            .iter()
            .position(|event| matches!(event, ResponseStreamEvent::OutputItemAdded { .. }))
            && let Some(done) = self.take_last_item_done()
        {
            events.insert(position, done);
        }
        events
    }

    /// Close any still-open item, returning the close events.
    ///
    /// `finish_reason` is `None` when the stream failed before its terminal
    /// event. The item generation stopped in is marked incomplete when it was
    /// cut: by the token limit (the chat layer closes open blocks before the
    /// terminal event, so it is the last item), or by a stream failure (only
    /// an item still open was cut).
    pub(crate) fn on_stream_end(
        &mut self,
        finish_reason: Option<&FinishReason>,
    ) -> Vec<ResponseStreamEvent> {
        let interrupted = self.current.is_some();
        let mut events = std::mem::take(&mut self.held);
        events.extend(self.close_current(None));
        let cut = match finish_reason {
            Some(FinishReason::Length) => true,
            Some(_) => false,
            None => interrupted,
        };
        if cut && let Some(last) = self.completed_items.last_mut() {
            last.mark_incomplete();
        }
        events.extend(self.take_last_item_done());
        events
    }

    /// Take the deferred `output_item.done` event of the last completed item.
    fn take_last_item_done(&mut self) -> Option<ResponseStreamEvent> {
        if !std::mem::take(&mut self.last_item_done_pending) {
            return None;
        }
        let item = self.completed_items.last()?.clone();
        Some(ResponseStreamEvent::OutputItemDone {
            output_index: self.output_index() - 1,
            item,
        })
    }

    /// Return the completed output items, the response's `output`.
    pub(crate) fn into_output_items(self) -> Vec<ResponseOutputItem> {
        self.completed_items
    }

    /// Index of the next output item.
    fn output_index(&self) -> u32 {
        self.completed_items.len() as u32
    }

    fn open_reasoning_if_needed(&mut self) -> Vec<ResponseStreamEvent> {
        if self.current.is_some() {
            return vec![];
        }
        let item_id = format!("rs_{}", Uuid::new_v4().simple());
        let item = ResponseOutputItem::Reasoning {
            id: item_id.clone(),
            summary: vec![],
            content: None,
            status: Some(ResponseItemStatus::InProgress),
        };
        let output_index = self.output_index();
        self.current = Some(OpenItem::Reasoning {
            item_id: item_id.clone(),
            text: String::new(),
        });
        vec![
            ResponseStreamEvent::OutputItemAdded { output_index, item },
            ResponseStreamEvent::ContentPartAdded {
                item_id,
                output_index,
                content_index: 0,
                part: ResponseStreamPart::Reasoning(TextPart::reasoning_text(String::new())),
            },
        ]
    }

    fn open_message_if_needed(&mut self) -> Vec<ResponseStreamEvent> {
        if self.current.is_some() {
            return vec![];
        }
        let item_id = format!("msg_{}", Uuid::new_v4().simple());
        let item = ResponseOutputItem::Message {
            id: item_id.clone(),
            role: AssistantRole,
            status: ResponseItemStatus::InProgress,
            content: vec![],
        };
        let output_index = self.output_index();
        self.current = Some(OpenItem::Message {
            item_id: item_id.clone(),
            text: String::new(),
            logprobs: Vec::new(),
        });
        vec![
            ResponseStreamEvent::OutputItemAdded { output_index, item },
            ResponseStreamEvent::ContentPartAdded {
                item_id,
                output_index,
                content_index: 0,
                part: ResponseStreamPart::Output(ResponseOutputContentPart::OutputText {
                    text: String::new(),
                    annotations: vec![],
                    logprobs: Some(vec![]),
                }),
            },
        ]
    }

    fn open_function_call(&mut self, id: &str, name: &str) -> ResponseStreamEvent {
        let item_id = format!("fc_{}", Uuid::new_v4().simple());
        let call_id = id.to_string();
        let output_index = self.output_index();
        self.current = Some(OpenItem::FunctionCall {
            item_id: item_id.clone(),
            call_id: call_id.clone(),
            called_name: name.to_string(),
            arguments: String::new(),
        });
        let ToolIdentity { namespace, name } = self.tool_names.decode(name);
        let item = ResponseOutputItem::FunctionCall {
            id: item_id,
            call_id,
            name: name.to_string(),
            namespace: namespace.map(str::to_string),
            arguments: String::new(),
            status: Some(ResponseItemStatus::InProgress),
        };
        ResponseStreamEvent::OutputItemAdded { output_index, item }
    }

    fn open_custom_tool_call(&mut self, id: &str, name: &str) -> ResponseStreamEvent {
        let item_id = format!("ctc_{}", Uuid::new_v4().simple());
        let output_index = self.output_index();
        self.current = Some(OpenItem::CustomToolCall {
            item_id: item_id.clone(),
            call_id: id.to_string(),
            name: name.to_string(),
            arguments: String::new(),
            payload: String::new(),
            decoder: InputPrefixDecoder::default(),
        });
        let item = ResponseOutputItem::CustomToolCall {
            id: item_id,
            call_id: id.to_string(),
            name: name.to_string(),
            input: String::new(),
        };
        ResponseStreamEvent::OutputItemAdded { output_index, item }
    }

    fn custom_tool_call_delta(&mut self, delta: &str) -> Vec<ResponseStreamEvent> {
        let output_index = self.output_index();
        let Some(OpenItem::CustomToolCall {
            item_id,
            arguments,
            payload,
            decoder,
            ..
        }) = self.current.as_mut()
        else {
            unreachable!("custom tool call delta requires an open custom tool call item");
        };
        arguments.push_str(delta);
        match decoder.advance(arguments) {
            Some(decoded) => custom_input_delta(item_id, output_index, payload, decoded),
            None => vec![],
        }
    }

    fn reasoning_delta(&mut self, delta: String) -> ResponseStreamEvent {
        let Some(OpenItem::Reasoning { item_id, text }) = self.current.as_mut() else {
            unreachable!("reasoning delta requires an open reasoning item");
        };
        text.push_str(&delta);
        ResponseStreamEvent::ReasoningTextDelta {
            item_id: item_id.clone(),
            output_index: self.output_index(),
            content_index: 0,
            delta,
        }
    }

    fn text_delta(&mut self, delta: String) -> ResponseStreamEvent {
        let Some(OpenItem::Message { item_id, text, .. }) = self.current.as_mut() else {
            unreachable!("text delta requires an open message item");
        };
        text.push_str(&delta);
        ResponseStreamEvent::OutputTextDelta {
            item_id: item_id.clone(),
            output_index: self.output_index(),
            content_index: 0,
            delta,
            logprobs: vec![],
        }
    }

    fn function_call_delta(&mut self, delta: String) -> ResponseStreamEvent {
        let Some(OpenItem::FunctionCall {
            item_id, arguments, ..
        }) = self.current.as_mut()
        else {
            unreachable!("function call delta requires an open function call item");
        };
        arguments.push_str(&delta);
        ResponseStreamEvent::FunctionCallArgumentsDelta {
            item_id: item_id.clone(),
            output_index: self.output_index(),
            delta,
        }
    }

    /// Close the current item, emitting the done event sequence.
    ///
    /// `final_call` overrides the streamed tool-call payload with the parser's
    /// final tool-call block when available.
    fn close_current(
        &mut self,
        final_call: Option<&AssistantToolCall>,
    ) -> Vec<ResponseStreamEvent> {
        let Some(open) = self.current.take() else {
            return vec![];
        };
        let output_index = self.output_index();
        let (events, item) = match open {
            OpenItem::CustomToolCall {
                item_id,
                call_id,
                name,
                arguments,
                mut payload,
                ..
            } => {
                let (call_id, name, arguments) = match final_call {
                    Some(call) => (call.id.clone(), call.name.clone(), call.arguments.clone()),
                    None => (call_id, name, arguments),
                };
                let input = decode_input(&arguments);
                let mut events = custom_input_delta(&item_id, output_index, &mut payload, &input);
                events.push(ResponseStreamEvent::CustomToolCallInputDone {
                    item_id: item_id.clone(),
                    output_index,
                    input: input.clone(),
                });
                let item = ResponseOutputItem::CustomToolCall {
                    id: item_id,
                    call_id,
                    name,
                    input,
                };
                (events, item)
            }
            OpenItem::Reasoning { item_id, text } => {
                let part = TextPart::reasoning_text(text.clone());
                let item = ResponseOutputItem::Reasoning {
                    id: item_id.clone(),
                    summary: vec![],
                    content: Some(vec![part.clone()]),
                    status: Some(ResponseItemStatus::Completed),
                };
                (
                    vec![
                        ResponseStreamEvent::ReasoningTextDone {
                            item_id: item_id.clone(),
                            output_index,
                            content_index: 0,
                            text,
                        },
                        ResponseStreamEvent::ContentPartDone {
                            item_id,
                            output_index,
                            content_index: 0,
                            part: ResponseStreamPart::Reasoning(part),
                        },
                    ],
                    item,
                )
            }
            OpenItem::Message {
                item_id,
                text,
                logprobs,
            } => {
                let part = ResponseOutputContentPart::OutputText {
                    text: text.clone(),
                    annotations: vec![],
                    logprobs: (!logprobs.is_empty()).then_some(logprobs),
                };
                let item = ResponseOutputItem::Message {
                    id: item_id.clone(),
                    role: AssistantRole,
                    status: ResponseItemStatus::Completed,
                    content: vec![part.clone()],
                };
                (
                    vec![
                        ResponseStreamEvent::OutputTextDone {
                            item_id: item_id.clone(),
                            output_index,
                            content_index: 0,
                            text,
                            logprobs: vec![],
                        },
                        ResponseStreamEvent::ContentPartDone {
                            item_id,
                            output_index,
                            content_index: 0,
                            part: ResponseStreamPart::Output(part),
                        },
                    ],
                    item,
                )
            }
            OpenItem::FunctionCall {
                item_id,
                call_id,
                called_name,
                arguments,
            } => {
                let (call_id, called_name, arguments) = match final_call {
                    Some(call) => (call.id.clone(), call.name.clone(), call.arguments.clone()),
                    None => (call_id, called_name, arguments),
                };
                let ToolIdentity { namespace, name } = self.tool_names.decode(&called_name);
                let events = vec![ResponseStreamEvent::FunctionCallArgumentsDone {
                    item_id: item_id.clone(),
                    output_index,
                    name: name.to_string(),
                    arguments: arguments.clone(),
                }];
                let item = ResponseOutputItem::FunctionCall {
                    id: item_id,
                    call_id,
                    name: name.to_string(),
                    namespace: namespace.map(str::to_string),
                    arguments,
                    status: Some(ResponseItemStatus::Completed),
                };
                (events, item)
            }
        };
        self.completed_items.push(item);
        self.last_item_done_pending = true;
        events
    }

    /// Close the reasoning item if it is currently open. The block text
    /// assembled by the parser is authoritative over accumulated deltas.
    fn close_reasoning(&mut self, final_text: Option<&str>) -> Vec<ResponseStreamEvent> {
        if let Some(OpenItem::Reasoning { text, .. }) = self.current.as_mut()
            && let Some(final_text) = final_text
        {
            *text = final_text.to_string();
        }
        if !matches!(self.current, Some(OpenItem::Reasoning { .. })) {
            // Empty reasoning blocks never opened; nothing to close.
            return vec![];
        }
        self.close_current(None)
    }

    /// Close the message item if it is currently open. The block text
    /// assembled by the parser is authoritative over accumulated deltas.
    fn close_message(&mut self, final_text: Option<&str>) -> Vec<ResponseStreamEvent> {
        if let Some(OpenItem::Message { text, .. }) = self.current.as_mut()
            && let Some(final_text) = final_text
        {
            *text = final_text.to_string();
        }
        if !matches!(self.current, Some(OpenItem::Message { .. })) {
            // Empty text blocks never opened; nothing to close.
            return vec![];
        }
        self.close_current(None)
    }
}

/// Extract the text of one text/reasoning block.
fn block_text(block: &AssistantContentBlock) -> Option<&str> {
    match block {
        AssistantContentBlock::Reasoning { text } | AssistantContentBlock::Text { text } => {
            Some(text)
        }
        AssistantContentBlock::ToolCall(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::*;

    #[test]
    fn empty_function_call_emits_arguments_done() {
        let mut streamer = OutputItemStreamer::new(true, ResponsesToolNames::default(), None);
        streamer.on_event(&ChatEvent::ToolCallStart {
            index: 0,
            id: "call_1".to_string(),
            name: "empty".to_string(),
        });

        let mut events = streamer.on_event(&ChatEvent::ToolCallEnd {
            index: 0,
            call: AssistantToolCall {
                id: "call_1".to_string(),
                name: "empty".to_string(),
                arguments: String::new(),
            },
        });
        events.extend(streamer.on_stream_end(Some(&FinishReason::Stop(None))));
        let payloads: Vec<Value> = events
            .iter()
            .map(|event| serde_json::to_value(SequencedEvent::new(event, 0)).unwrap())
            .collect();

        assert_eq!(payloads[0]["type"], "response.function_call_arguments.done");
        assert_eq!(payloads[0]["arguments"], "");
        assert_eq!(payloads[1]["type"], "response.output_item.done");
    }

    /// The item generation stopped in is `incomplete` when the token limit or
    /// a stream failure cut it; items that finished before stay `completed`.
    #[test]
    fn item_cut_by_the_stream_end_is_incomplete() {
        let text_delta = |index, kind, delta: &str| ChatEvent::BlockDelta {
            index,
            kind,
            delta: delta.to_string(),
            token_count: None,
        };
        let reasoning_then_open_text = vec![
            text_delta(0, AssistantBlockKind::Reasoning, "think"),
            ChatEvent::BlockEnd {
                index: 0,
                block: AssistantContentBlock::Reasoning {
                    text: "think".to_string(),
                },
            },
            text_delta(1, AssistantBlockKind::Text, "hel"),
        ];
        // The chat layer closes open blocks before its terminal event.
        let mut reasoning_then_closed_text = reasoning_then_open_text.clone();
        reasoning_then_closed_text.push(ChatEvent::BlockEnd {
            index: 1,
            block: AssistantContentBlock::Text {
                text: "hel".to_string(),
            },
        });
        let cases = [
            ("stream failure, item open", &reasoning_then_open_text, None),
            (
                "stream failure, items closed",
                &reasoning_then_closed_text,
                None,
            ),
            (
                "length",
                &reasoning_then_closed_text,
                Some(FinishReason::Length),
            ),
            (
                "stop",
                &reasoning_then_closed_text,
                Some(FinishReason::stop_eos()),
            ),
        ];

        let mut lines = Vec::new();
        for (name, events, finish_reason) in cases {
            let mut streamer = OutputItemStreamer::new(true, ResponsesToolNames::default(), None);
            let mut stream_events = Vec::new();
            for event in events {
                stream_events.extend(streamer.on_event(event));
            }
            stream_events.extend(streamer.on_stream_end(finish_reason.as_ref()));
            let status = |item: &ResponseOutputItem| {
                serde_json::to_value(item).unwrap()["status"].as_str().unwrap().to_string()
            };
            let done: Vec<String> = stream_events
                .iter()
                .filter_map(|event| match event {
                    ResponseStreamEvent::OutputItemDone { item, .. } => Some(status(item)),
                    _ => None,
                })
                .collect();
            let output: Vec<String> = streamer.into_output_items().iter().map(status).collect();
            lines.push(format!("{name}: done {done:?}, output {output:?}"));
        }
        expect_test::expect![[r#"
            stream failure, item open: done ["completed", "incomplete"], output ["completed", "incomplete"]
            stream failure, items closed: done ["completed", "completed"], output ["completed", "completed"]
            length: done ["completed", "incomplete"], output ["completed", "incomplete"]
            stop: done ["completed", "completed"], output ["completed", "completed"]"#]].assert_eq(&lines.join("\n"));
    }

    #[test]
    fn empty_reasoning_block_is_not_an_output_item() {
        let mut streamer = OutputItemStreamer::new(true, ResponsesToolNames::default(), None);
        for event in [
            ChatEvent::BlockStart {
                index: 0,
                kind: AssistantBlockKind::Reasoning,
            },
            ChatEvent::BlockEnd {
                index: 0,
                block: AssistantContentBlock::Reasoning {
                    text: String::new(),
                },
            },
            ChatEvent::BlockStart {
                index: 1,
                kind: AssistantBlockKind::Text,
            },
            ChatEvent::BlockDelta {
                index: 1,
                kind: AssistantBlockKind::Text,
                delta: "hi".to_string(),
                token_count: None,
            },
            ChatEvent::BlockEnd {
                index: 1,
                block: AssistantContentBlock::Text {
                    text: "hi".to_string(),
                },
            },
        ] {
            streamer.on_event(&event);
        }

        let items = streamer.into_output_items();
        assert!(
            matches!(&items[..], [ResponseOutputItem::Message { .. }]),
            "{items:?}"
        );
    }
}
