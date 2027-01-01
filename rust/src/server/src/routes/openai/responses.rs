// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! OpenAI Responses API handler for the Rust frontend.
//!
//! Implements the stateless subset of the Python frontend's
//! `vllm/entrypoints/openai/responses/serving.py`: single-turn generation
//! from full conversation replays, streaming and non-streaming, with
//! reasoning items and function tool calls. Store-dependent features
//! (`background`, `previous_response_id`, response retrieval/cancellation)
//! require a server-side response store that this frontend does not have;
//! see `validate.rs` for the enforced behavior.

pub mod types;

mod convert;
mod custom;
mod store;
mod streaming;
mod tools;
mod validate;

pub(crate) use self::store::ResponseStore;

use std::convert::Infallible;
use std::sync::Arc;

use asynk_strim_attr::{TryYielder, try_stream};
use axum::extract::rejection::QueryRejection;
use axum::extract::{Path, Query, State};
use axum::http::HeaderMap;
use axum::response::sse::Event;
use axum::response::{IntoResponse, Response};
use futures::{Stream, StreamExt as _, pin_mut};
use thiserror_ext::AsReport as _;
use tracing::{Instrument as _, error, info, trace};
use vllm_chat::{
    AssistantBlockKind, ChatEvent, ChatEventStream, ChatEventStreamTrait, ChatTokenUsage,
    FinishReason,
};
use vllm_llm::RequestTimestamps;

pub(crate) use self::convert::prepare_responses_request;
use self::convert::{build_response, build_usage};
use self::store::{CancelOutcome, EventLog, FinishLogOnDrop, Frame};
use self::streaming::{
    OutputItemStreamer, OutputTextLogprobs, ResponseStreamEvent, SequencedEvent,
};
use self::types::{
    IncompleteDetails, RawMessageAndToken, ResponseError, ResponseItemStatus, ResponseOutputItem,
    ResponsesRequest, ResponsesResponse,
};
use crate::config::ApiServerOptions;
use crate::error::{
    ApiError, bail_invalid_request, chat_request_error, engine_error, server_error,
};
use crate::routes::openai::utils::metrics::PerRequestMetrics;
use crate::routes::openai::utils::validate_max_output_tokens;
use crate::routes::output_log::{
    LoggedOutput, StreamDeltaLog, UpdateOutput, assistant_output_text,
};
use crate::state::AppState;
use crate::utils::{
    EventExt as _, InstrumentStreamExt as _, Json, resolve_request_context, sse_response,
    unix_timestamp,
};

/// Create one response (`POST /v1/responses`).
pub async fn create_responses(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<ResponsesRequest>,
) -> Result<Response, ApiError> {
    let stream_requested = body.stream.unwrap_or(false);
    let request_context = resolve_request_context(&headers, "resp_", body.request_id.as_deref())?;
    let lora_resolution = state
        .resolve_model_with_loras(body.model.as_deref().filter(|model| !model.is_empty()))
        .await;

    let store_enabled = state.api_server_options.enable_responses_api_store;
    let store_response = store_enabled && body.store.unwrap_or(true);
    let background = body.background.unwrap_or(false);
    let previous = match body.previous_response_id.as_deref() {
        Some(id) => Some(state.responses.previous(id).ok_or_else(|| response_not_found(id))?),
        None => None,
    };

    let prepared = prepare_responses_request(
        body,
        &lora_resolution,
        request_context,
        store_enabled,
        previous,
    )?;
    validate_max_output_tokens(
        "max_output_tokens",
        prepared.chat_request.sampling_params.max_tokens,
        state.llm().info().max_model_len,
    )?;
    let request_span = tracing::info_span!(
        "responses",
        request_id = %prepared.request_id,
        engine_request_id = tracing::field::Empty,
    );
    // Python stores the request messages when `store` is on; a later
    // `previous_response_id` continues them.
    let stored_messages = (store_response || background)
        .then(|| Arc::new(prepared.chat_request.messages.clone()))
        .filter(|_| store_response);

    let created_at = unix_timestamp();
    let api_server_options = state.api_server_options;

    let chat_stream = state
        .chat
        .chat(prepared.chat_request)
        .instrument(request_span.clone())
        .await
        .map_err(|error| chat_request_error("failed to submit responses request", error))?;
    // Echo the values the engine uses, as Python does, rather than the request's.
    let response = build_response(
        prepared.meta,
        chat_stream.sampling(),
        prepared.request_id,
        created_at,
    );

    let mut items = OutputItemStreamer::new(
        prepared.include_reasoning,
        prepared.output_text_top_logprobs.map(|top_logprobs| OutputTextLogprobs {
            top_logprobs,
            return_tokens_as_token_ids: api_server_options.default_return_tokens_as_token_ids,
        }),
        prepared.tool_names,
    );
    if let Some(skip_special_tokens) = prepared.raw_messages_skip_special_tokens {
        items = items.with_raw_messages(state.chat.text().tokenizer(), skip_special_tokens);
    }

    if background {
        let mut queued = response.clone();
        queued.status = ResponseItemStatus::Queued;
        let id = queued.id.clone();
        let log = stream_requested.then(|| Arc::new(EventLog::default()));
        state.responses.put_background(queued.clone(), stored_messages, log.clone());
        let task_state = Arc::clone(&state);
        let task_id = id.clone();
        let task_log = log.clone();
        let task = tokio::spawn(
            async move {
                match task_log {
                    Some(log) => {
                        run_background_stream(
                            &task_state,
                            log,
                            responses_event_stream(
                                chat_stream,
                                response,
                                items,
                                api_server_options,
                            ),
                        )
                        .await;
                    }
                    None => match collect_responses(
                        chat_stream,
                        response,
                        items,
                        &task_state.api_server_options,
                    )
                    .await
                    {
                        Ok(done) => task_state.responses.complete(done),
                        Err(error) => {
                            error!(?error, "background response failed");
                            task_state.responses.fail(&task_id);
                        }
                    },
                }
            }
            .instrument(request_span),
        );
        state.responses.set_task(&id, task.abort_handle());
        return Ok(match log {
            Some(log) => frames_response(log.replay(None), &api_server_options),
            None => Json(queued).into_response(),
        });
    }

    if stream_requested {
        let state_for_store = Arc::clone(&state);
        let event_stream = responses_event_stream(chat_stream, response, items, api_server_options)
            .inspect(move |event| {
                if store_response
                    && let Ok(event) = event
                    && let Some(done) = terminal_response(event)
                {
                    state_for_store.responses.put(done, stored_messages.clone());
                }
            });
        let sse_stream = responses_sse_stream(event_stream).instrument_stream(request_span);
        Ok(sse_response(
            sse_stream,
            api_server_options.sse_keep_alive_interval,
        ))
    } else {
        let response = collect_responses(chat_stream, response, items, &api_server_options)
            .instrument(request_span)
            .await?;
        if store_response {
            state.responses.put(response.clone(), stored_messages);
        }
        Ok(Json(response).into_response())
    }
}

/// The final response a terminal lifecycle event carries.
fn terminal_response(event: &ResponseStreamEvent) -> Option<ResponsesResponse> {
    match event {
        ResponseStreamEvent::Completed { response }
        | ResponseStreamEvent::Incomplete { response }
        | ResponseStreamEvent::Failed { response } => Some((**response).clone()),
        _ => None,
    }
}

/// Drive a background streaming request: record every event, and the final
/// response, independently of any client. The log ends when the task does,
/// including when a cancel aborts it.
async fn run_background_stream(
    state: &AppState,
    log: Arc<EventLog>,
    events: impl Stream<Item = Result<ResponseStreamEvent, Infallible>>,
) {
    let _finish = FinishLogOnDrop(Arc::clone(&log));
    pin_mut!(events);
    let mut sequence = 0u64;
    while let Some(Ok(event)) = events.next().await {
        if let Some(done) = terminal_response(&event) {
            // Before the frame, so a client that saw it can `GET` the result.
            state.responses.complete(done);
        }
        let data = serde_json::to_string(&SequencedEvent::new(&event, sequence))
            .expect("serialize response event");
        log.push(Frame {
            event_type: event.event_type(),
            data,
        });
        sequence += 1;
    }
}

/// Serve stored frames as an SSE response.
fn frames_response(
    frames: impl Stream<Item = Frame> + Send + 'static,
    options: &ApiServerOptions,
) -> Response {
    let events = frames.map(|frame| {
        Ok::<_, Infallible>(Event::default().event(frame.event_type).data(frame.data))
    });
    sse_response(events, options.sse_keep_alive_interval)
}

/// Query of `GET /v1/responses/{response_id}`.
#[derive(Debug, serde::Deserialize)]
pub struct RetrieveParams {
    starting_after: Option<u64>,
    #[serde(default)]
    stream: bool,
}

/// Retrieve one response (`GET /v1/responses/{response_id}`), or with
/// `stream=true` replay its events after `starting_after`.
///
/// Like Python, a stored response that has no event log (anything but a
/// background streaming request) cannot be replayed.
pub async fn retrieve_response(
    State(state): State<Arc<AppState>>,
    Path(response_id): Path<String>,
    params: Result<Query<RetrieveParams>, QueryRejection>,
) -> Result<Response, ApiError> {
    let Query(params) = params?;
    let response = state
        .responses
        .get(&response_id)
        .ok_or_else(|| response_not_found(&response_id))?;
    if !params.stream {
        return Ok(Json(response).into_response());
    }
    let Some(log) = state.responses.events(&response_id) else {
        bail_invalid_request!(param = "response_id", "Unknown response_id: {response_id}");
    };
    Ok(frames_response(
        log.replay(params.starting_after),
        &state.api_server_options,
    ))
}

/// Cancel one response (`POST /v1/responses/{response_id}/cancel`): only a
/// queued or in-progress background response can be cancelled.
pub async fn cancel_response(
    State(state): State<Arc<AppState>>,
    Path(response_id): Path<String>,
) -> Result<Response, ApiError> {
    match state.responses.cancel(&response_id) {
        CancelOutcome::NotFound => Err(response_not_found(&response_id)),
        CancelOutcome::NotCancellable => bail_invalid_request!(
            param = "response_id",
            "Cannot cancel a synchronous response."
        ),
        CancelOutcome::Cancelled(response) => Ok(Json(response).into_response()),
    }
}

/// The error for an ID the store does not hold, which is every ID without the
/// store.
fn response_not_found(response_id: &str) -> ApiError {
    ApiError::not_found(format!("Response with id '{response_id}' not found."))
}

/// Collect one non-streaming response by driving the streaming state machine
/// and keeping its terminal response.
///
/// Unlike Chat Completions, which folds through `collect_message`, the
/// Responses terminal event carries the complete response, so `output` comes
/// from the same item rules in both modes. Errors still map to HTTP statuses
/// instead of a `failed` response.
async fn collect_responses(
    mut stream: ChatEventStream,
    response: ResponsesResponse,
    mut items: OutputItemStreamer,
    ApiServerOptions {
        enable_log_requests,
        log_outputs,
        enable_per_request_metrics,
        ..
    }: &ApiServerOptions,
) -> Result<ResponsesResponse, ApiError> {
    let mut token_ids = Vec::new();
    let terminal = loop {
        let Some(event) = stream.next().await else {
            return Err(server_error!(
                "responses stream ended before generation completed"
            ));
        };
        let event = event
            .map_err(|error| chat_request_error("failed to collect responses result", error))?;
        if log_outputs.logs_complete() {
            match &event {
                ChatEvent::LogprobsDelta { token_ids: ids, .. } => token_ids.extend_from_slice(ids),
                ChatEvent::Done {
                    message,
                    finish_reason,
                    ..
                } if !matches!(finish_reason, FinishReason::Error(_)) => {
                    log_outputs.log(
                        LoggedOutput::Response,
                        &assistant_output_text(message),
                        Some(&token_ids),
                        Some(finish_reason.as_str()),
                    );
                }
                _ => {}
            }
        }
        // Only the final output matters here; the item events are discarded.
        items.on_event(&event);
        if let Some(terminal) = TerminalOutput::from_event(event, false) {
            break terminal;
        }
    };

    if let FinishReason::Error(error) = &terminal.finish_reason {
        return Err(engine_error(error.as_deref()));
    }
    items.on_stream_end(Some(&terminal.finish_reason));

    if *enable_log_requests {
        info!(
            model = %response.model,
            prompt_tokens = terminal.usage.prompt_token_count,
            output_tokens = terminal.usage.output_token_count,
            finish_reason = terminal.finish_reason.as_str(),
            "responses finished"
        );
    }

    let raw_messages = items.take_raw_messages();
    Ok(completed_response(
        response,
        items.into_output_items(),
        terminal,
        *enable_per_request_metrics,
        raw_messages,
    ))
}

/// Map the internal finish reason onto the response status.
fn response_status(finish_reason: &FinishReason) -> ResponseItemStatus {
    match finish_reason {
        FinishReason::Length => ResponseItemStatus::Incomplete,
        FinishReason::Abort => ResponseItemStatus::Cancelled,
        FinishReason::Error(_) => ResponseItemStatus::Failed,
        FinishReason::Stop(_) | FinishReason::Repetition(_) => ResponseItemStatus::Completed,
    }
}

/// Terminal event metadata captured from the internal `Done` chat event.
struct TerminalOutput {
    usage: ChatTokenUsage,
    finish_reason: FinishReason,
    kv_transfer_params: Option<serde_json::Value>,
    ec_transfer_params: Option<serde_json::Value>,
    timestamps: RequestTimestamps,
    first_content_token_ts: Option<f64>,
}

impl TerminalOutput {
    /// Take the terminal metadata from a `Done` event.
    fn from_event(event: ChatEvent, streaming: bool) -> Option<Self> {
        match event {
            ChatEvent::Done {
                // The output items already carry the parser's final blocks.
                message: _,
                usage,
                finish_reason,
                kv_transfer_params,
                ec_transfer_params,
                timestamps,
                first_content_token_ts,
                ..
            } => Some(Self {
                usage,
                finish_reason,
                kv_transfer_params: kv_transfer_params.map(|params| *params),
                ec_transfer_params: ec_transfer_params.map(|params| *params),
                timestamps,
                first_content_token_ts: first_content_token_ts.filter(|_| streaming),
            }),
            _ => None,
        }
    }
}

/// Finish the in-progress response of a generation that ended normally.
fn completed_response(
    response: ResponsesResponse,
    output: Vec<ResponseOutputItem>,
    TerminalOutput {
        usage,
        finish_reason,
        kv_transfer_params,
        ec_transfer_params,
        timestamps,
        first_content_token_ts,
    }: TerminalOutput,
    enable_per_request_metrics: bool,
    raw_messages: Option<(Vec<RawMessageAndToken>, Vec<RawMessageAndToken>)>,
) -> ResponsesResponse {
    let status = response_status(&finish_reason);
    let (input_messages, output_messages) = raw_messages.unzip();
    ResponsesResponse {
        status,
        incomplete_details: (status == ResponseItemStatus::Incomplete).then(|| IncompleteDetails {
            reason: "max_output_tokens".to_string(),
        }),
        output,
        usage: Some(build_usage(&usage)),
        metrics: enable_per_request_metrics.then(|| {
            PerRequestMetrics::from_timestamps(
                timestamps,
                usage.output_token_count,
                first_content_token_ts,
            )
        }),
        kv_transfer_params,
        ec_transfer_params,
        input_messages,
        output_messages,
        ..response
    }
}

/// Fail the in-progress response with a server error.
fn failed_response(
    response: ResponsesResponse,
    output: Vec<ResponseOutputItem>,
    message: &str,
    usage: Option<&ChatTokenUsage>,
) -> ResponsesResponse {
    ResponsesResponse {
        status: ResponseItemStatus::Failed,
        error: Some(ResponseError {
            code: "server_error".to_string(),
            message: message.to_string(),
        }),
        output,
        usage: usage.map(build_usage),
        ..response
    }
}

/// Convert one chat event stream into Responses API SSE events.
///
/// Emits `response.created`/`response.in_progress` upfront, item events as
/// generation proceeds, and one terminal lifecycle event. A length-limited
/// response emits `response.incomplete`; an aborted response uses
/// `response.completed` with a `cancelled` response status because the
/// Responses streaming schema has no separate cancellation event. Mid-stream
/// errors are reported through `response.failed` so the transport stream
/// itself stays infallible.
#[try_stream]
async fn responses_event_stream(
    mut stream: impl ChatEventStreamTrait + Unpin,
    response: ResponsesResponse,
    mut items: OutputItemStreamer,
    ApiServerOptions {
        log_outputs,
        enable_per_request_metrics,
        ..
    }: ApiServerOptions,
    mut y: TryYielder<ResponseStreamEvent, Infallible>,
) -> Result<(), Infallible> {
    let initial = Arc::new(response);
    y.yield_ok(ResponseStreamEvent::Created {
        response: Arc::clone(&initial),
    })
    .await;
    y.yield_ok(ResponseStreamEvent::InProgress {
        response: Arc::clone(&initial),
    })
    .await;
    let response = Arc::unwrap_or_clone(initial);

    let mut delta_log = log_outputs.logs_deltas().then(|| StreamDeltaLog::new(log_outputs));
    let mut terminal = None;
    while let Some(next) = stream.next().await {
        match next {
            Ok(event) => {
                match &event {
                    ChatEvent::LogprobsDelta { token_ids, .. } => {
                        if let Some(delta_log) = delta_log.as_mut() {
                            delta_log.end_update(token_ids);
                        }
                    }
                    ChatEvent::Done {
                        message,
                        finish_reason,
                        ..
                    } if !matches!(finish_reason, FinishReason::Error(_)) => {
                        if let Some(delta_log) = delta_log.as_mut() {
                            delta_log.finish(Some(finish_reason.as_str()));
                        }
                        if log_outputs.logs_complete() {
                            log_outputs.log(
                                LoggedOutput::StreamComplete,
                                &assistant_output_text(message),
                                None,
                                Some(finish_reason.as_str()),
                            );
                        }
                    }
                    _ => {}
                }
                for event in items.on_event(&event) {
                    // Record each delta as its frame is yielded to the
                    // response body: one chat event can become several frames,
                    // and a stream dropped between them never yields the rest.
                    if let Some(delta_log) = delta_log.as_mut() {
                        record_sent_output(&mut delta_log.current, &event);
                    }
                    y.yield_ok(event).await;
                }
                if let Some(output) = TerminalOutput::from_event(event, true) {
                    terminal = Some(output);
                    break;
                }
            }
            Err(error) => {
                error!(error = %error.as_report(), "responses stream failed");
                for event in items.on_stream_end(None) {
                    y.yield_ok(event).await;
                }
                let failed = failed_response(
                    response,
                    items.into_output_items(),
                    "The response stream failed before generation completed.",
                    None,
                );
                y.yield_ok(ResponseStreamEvent::Failed {
                    response: Arc::new(failed),
                })
                .await;
                return Ok(());
            }
        }
    }

    for event in items.on_stream_end(terminal.as_ref().map(|output| &output.finish_reason)) {
        y.yield_ok(event).await;
    }
    let raw_messages = items.take_raw_messages();
    let output = items.into_output_items();

    let final_response = match terminal {
        None => {
            error!("responses stream ended before the terminal done event");
            failed_response(
                response,
                output,
                "The response stream ended before generation completed.",
                None,
            )
        }
        Some(terminal) if matches!(terminal.finish_reason, FinishReason::Error(_)) => {
            failed_response(
                response,
                output,
                "The model failed to generate a response.",
                Some(&terminal.usage),
            )
        }
        Some(terminal) => completed_response(
            response,
            output,
            terminal,
            enable_per_request_metrics,
            raw_messages,
        ),
    };
    y.yield_ok(terminal_event(Arc::new(final_response))).await;
    Ok(())
}

/// Record the output text one Responses frame sends to the client.
fn record_sent_output(output: &mut UpdateOutput, event: &ResponseStreamEvent) {
    match event {
        ResponseStreamEvent::OutputTextDelta { delta, .. } => {
            output.push_block_delta(AssistantBlockKind::Text { phase: None }, delta);
        }
        ResponseStreamEvent::ReasoningTextDelta { delta, .. } => {
            output.push_block_delta(AssistantBlockKind::Reasoning, delta);
        }
        ResponseStreamEvent::FunctionCallArgumentsDelta { delta, .. } => {
            output.tool_arguments.push_str(delta);
        }
        _ => {}
    }
}

/// Build the Responses lifecycle event that carries one terminal response.
fn terminal_event(response: Arc<ResponsesResponse>) -> ResponseStreamEvent {
    match response.status {
        ResponseItemStatus::Incomplete => ResponseStreamEvent::Incomplete { response },
        ResponseItemStatus::Failed => ResponseStreamEvent::Failed { response },
        // The Responses streaming API exposes no `response.cancelled` event.
        // Preserve the cancellation outcome on the response object itself.
        ResponseItemStatus::Completed | ResponseItemStatus::Cancelled => {
            ResponseStreamEvent::Completed { response }
        }
        ResponseItemStatus::Queued
        | ResponseItemStatus::InProgress
        | ResponseItemStatus::Cancelling => {
            unreachable!("terminal responses are completed or failed")
        }
    }
}

/// Convert Responses API SSE events into transport-level SSE events,
/// assigning `sequence_number` globally and emitting both `event:` and
/// `data:` lines like the Python frontend.
#[try_stream]
async fn responses_sse_stream(
    stream: impl Stream<Item = Result<ResponseStreamEvent, Infallible>>,
    mut y: TryYielder<Event, Infallible>,
) -> Result<(), Infallible> {
    pin_mut!(stream);
    let mut sequence = 0u64;
    while let Some(next) = stream.next().await {
        let event = match next {
            Ok(event) => event,
            Err(error) => match error {},
        };
        trace!(?event, "responses emitting event");
        let sse_event = Event::default()
            .event(event.event_type())
            .json(&SequencedEvent::new(&event, sequence));
        y.yield_ok(sse_event).await;
        sequence += 1;
    }
    Ok(())
}
