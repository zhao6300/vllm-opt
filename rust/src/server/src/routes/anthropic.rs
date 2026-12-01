// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Anthropic Messages API: `/v1/messages`, `/v1/messages/count_tokens`, and
//! (in `render.rs`) `/v1/messages/render`.
//!
//! Port of `vllm/entrypoints/anthropic/`. Like Python, a request is lowered
//! into an OpenAI chat-completions request (`convert.rs`) and served by the
//! chat path; the output is converted back (`output.rs`).
//!
//! Errors of the handler use Anthropic's `{"type": "error", ...}` envelope.
//! Errors of request parsing and Python's request validators keep the shared
//! envelope, as Python's request validation handler answers them before the
//! Anthropic router sees the request.

pub(crate) mod convert;
mod output;
pub(crate) mod probe;
pub(crate) mod types;

use std::convert::Infallible;
use std::sync::Arc;

use asynk_strim_attr::{TryYielder, try_stream};
use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::HeaderMap;
use axum::response::sse::Event;
use axum::response::{IntoResponse, Response};
use futures::StreamExt as _;
use thiserror_ext::AsReport as _;
use tracing::error;
use tracing_futures::Instrument as _;
use vllm_chat::{ChatEvent, ChatEventStreamTrait, CollectedAssistantMessage, FinishReason};

use self::convert::{messages_chat_request, prompt_chat_request};
use self::output::{MessageStreamer, error_detail, full_response};
use self::types::{
    ContextManagement, CountTokensRequest, CountTokensResponse, ErrorResponse, ErrorResponseType,
    MessagesRequest, StreamEvent,
};
use crate::error::{ApiError, chat_request_error, engine_error, server_error, text_request_error};
use crate::render::RenderContext as _;
use crate::routes::openai::chat_completions::convert::prepare_chat_request;
use crate::routes::openai::utils::types::Usage;
use crate::routes::openai::utils::validate_max_output_tokens;
use crate::state::AppState;
use crate::utils::{EventExt as _, resolve_request_context, sse_response};

/// An error answered with Anthropic's envelope.
pub(crate) struct AnthropicError(pub ApiError);

impl From<ApiError> for AnthropicError {
    fn from(error: ApiError) -> Self {
        Self(error)
    }
}

impl IntoResponse for AnthropicError {
    fn into_response(self) -> Response {
        let body = ErrorResponse {
            kind: ErrorResponseType::Error,
            error: error_detail(&self.0),
        };
        let mut response = (self.0.status_code(), Json(body)).into_response();
        // Read by `--log-error-stack`, like for every other error response.
        response.extensions_mut().insert(self.0.to_error_response());
        response
    }
}

/// Parse a body and run Python's request validators; their errors keep the
/// shared envelope.
fn parse<T>(
    body: Result<Json<T>, JsonRejection>,
    validate: impl FnOnce(&T) -> Result<(), ApiError>,
) -> Result<T, ApiError> {
    let Json(body) = body?;
    validate(&body)?;
    Ok(body)
}

/// Create one message (`POST /v1/messages`).
pub async fn create_messages(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Json<MessagesRequest>, JsonRejection>,
) -> Response {
    match parse(body, MessagesRequest::validate) {
        Ok(body) => serve_messages(state, headers, body)
            .await
            .unwrap_or_else(|error| AnthropicError(error).into_response()),
        Err(error) => error.into_response(),
    }
}

async fn serve_messages(
    state: Arc<AppState>,
    headers: HeaderMap,
    body: MessagesRequest,
) -> Result<Response, ApiError> {
    // Python serves these through the chat path, so IDs are chat IDs.
    let request_context = resolve_request_context(&headers, "chatcmpl-", None)?;
    let policy = state.anthropic.resolve(state.as_ref(), body.prompt.thinking.as_ref()).await;
    let stream = body.stream;
    let chat_body = messages_chat_request(body, policy)?;
    let requested_model = chat_body.model.as_deref().filter(|model| !model.is_empty());
    let lora_resolution = state
        .resolve_model_with_default_mm_loras(requested_model, chat_body.media_modalities())
        .await;
    let prepared = prepare_chat_request(chat_body, &lora_resolution, request_context)?;
    validate_max_output_tokens(
        "max_completion_tokens",
        prepared.chat_request.sampling_params.max_tokens,
        state.llm().info().max_model_len,
    )?;
    let request_span = tracing::info_span!(
        "messages",
        request_id = %prepared.request_id,
        engine_request_id = tracing::field::Empty,
    );
    let enable_prompt_tokens_details = state.api_server_options.enable_prompt_tokens_details;

    let chat_stream = state
        .chat
        .chat(prepared.chat_request)
        .instrument(request_span.clone())
        .await
        .map_err(|error| chat_request_error("failed to submit messages request", error))?;

    if stream {
        let streamer = MessageStreamer::new(prepared.request_id, prepared.response_model);
        let events = message_events(chat_stream, streamer, enable_prompt_tokens_details)
            .instrument(request_span);
        return Ok(sse_response(
            events,
            state.api_server_options.sse_keep_alive_interval,
        ));
    }

    let CollectedAssistantMessage {
        message,
        usage,
        finish_reason,
        kv_transfer_params,
        ec_transfer_params,
        ..
    } = chat_stream.collect_message().instrument(request_span).await.map_err(|error| {
        server_error!(
            "failed to collect messages response: {}",
            error.to_report_string()
        )
    })?;
    if let FinishReason::Error(error) = &finish_reason {
        return Err(engine_error(error.as_deref()));
    }
    let response = full_response(
        prepared.request_id,
        prepared.response_model,
        &message,
        &finish_reason,
        &Usage::from_token_usage(usage.engine, enable_prompt_tokens_details, None),
        kv_transfer_params,
        ec_transfer_params,
    )?;
    Ok(Json(response).into_response())
}

/// Convert one chat event stream into Anthropic SSE events. Errors become an
/// `error` event, so the transport stream itself stays infallible.
#[try_stream]
async fn message_events(
    mut stream: impl ChatEventStreamTrait + Unpin,
    mut streamer: MessageStreamer,
    enable_prompt_tokens_details: bool,
    mut y: TryYielder<Event, Infallible>,
) -> Result<(), Infallible> {
    let events = loop {
        match stream.next().await {
            Some(Ok(ChatEvent::Done {
                finish_reason,
                usage,
                ..
            })) => {
                break match &finish_reason {
                    FinishReason::Error(error) => {
                        streamer.on_error(&engine_error(error.as_deref()))
                    }
                    _ => streamer.on_finish(
                        &finish_reason,
                        &Usage::from_token_usage(usage.engine, enable_prompt_tokens_details, None),
                    ),
                };
            }
            Some(Ok(event)) => {
                for event in streamer.on_event(&event) {
                    y.yield_ok(sse_event(&event)).await;
                }
            }
            Some(Err(error)) => {
                error!(error = %error.as_report(), "messages stream failed");
                break streamer.on_error(&chat_request_error("messages stream failed", error));
            }
            None => {
                break streamer.on_error(&server_error!(
                    "messages stream ended before generation completed"
                ));
            }
        }
    };
    for event in events {
        y.yield_ok(sse_event(&event)).await;
    }
    Ok(())
}

/// `event: <type>` and `data: <json>`, as Python's `wrap_data_with_event`.
fn sse_event(event: &StreamEvent) -> Event {
    Event::default().event(event.event_type()).json(event)
}

/// Count the prompt tokens of a request (`POST /v1/messages/count_tokens`).
///
/// Like Python, a prompt longer than `max_model_len` is counted, not
/// rejected.
pub async fn count_tokens(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Json<CountTokensRequest>, JsonRejection>,
) -> Response {
    match parse(body, CountTokensRequest::validate) {
        Ok(body) => serve_count_tokens(state, headers, body).await.map_or_else(
            |error| AnthropicError(error).into_response(),
            |response| Json(response).into_response(),
        ),
        Err(error) => error.into_response(),
    }
}

async fn serve_count_tokens(
    state: Arc<AppState>,
    headers: HeaderMap,
    body: CountTokensRequest,
) -> Result<CountTokensResponse, ApiError> {
    // Python serves these through the chat path, so IDs are chat IDs.
    let request_context = resolve_request_context(&headers, "chatcmpl-", None)?;
    let policy = state.anthropic.resolve(state.as_ref(), body.prompt.thinking.as_ref()).await;
    let chat_body = prompt_chat_request(body.prompt, policy)?;
    let requested_model = chat_body.model.as_deref().filter(|model| !model.is_empty());
    let lora_resolution = state.resolve_model(requested_model).await;
    let prepared = prepare_chat_request(chat_body, &lora_resolution, request_context)?;
    let text_request = state
        .chat
        .request_processor()
        .prepare_for_tokenization(prepared.chat_request)
        .await
        .map_err(|error| chat_request_error("count_tokens failed", error))?;
    let input_tokens = state
        .chat
        .text()
        .request_processor()
        .tokenize(text_request)
        .map_err(|error| text_request_error("count_tokens failed", error))?
        .len();
    Ok(CountTokensResponse {
        input_tokens,
        context_management: ContextManagement {
            original_input_tokens: input_tokens,
        },
    })
}
