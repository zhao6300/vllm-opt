// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! In-memory response store behind `VLLM_ENABLE_RESPONSES_API_STORE`.
//!
//! Mirrors the Python frontend's `response_store`, `msg_store`, `event_store`
//! and `background_tasks`: stored responses back `GET /v1/responses/{id}`,
//! `POST /v1/responses/{id}/cancel`, `previous_response_id`, and the replay
//! of background streams.
//!
//! Like Python, nothing is ever evicted, so a long-running server with the
//! store enabled grows without bound.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use futures::Stream;
use tokio::sync::Notify;
use tokio::task::AbortHandle;
use vllm_chat::ChatMessage;

use super::types::{ResponseItemStatus, ResponseOutputItem, ResponsesResponse};

/// One serialized SSE event, kept so a replay is byte-identical.
#[derive(Debug, Clone)]
pub(crate) struct Frame {
    pub event_type: &'static str,
    pub data: String,
}

impl Frame {
    fn is_terminal(&self) -> bool {
        matches!(
            self.event_type,
            "response.completed" | "response.incomplete" | "response.failed"
        )
    }
}

/// The SSE events of one background streaming request.
///
/// Python replays until `response.completed` or `response.incomplete`; this
/// log also ends on `response.failed` and once its producer is gone (for
/// example after a cancel), where Python would wait forever.
#[derive(Debug, Default)]
pub(crate) struct EventLog {
    state: Mutex<LogState>,
    notify: Notify,
}

#[derive(Debug, Default)]
struct LogState {
    frames: Vec<Frame>,
    finished: bool,
}

impl EventLog {
    pub(crate) fn push(&self, frame: Frame) {
        self.state.lock().expect("event log lock").frames.push(frame);
        self.notify.notify_waiters();
    }

    /// Mark the producer as gone: replays end after the last frame.
    pub(crate) fn finish(&self) {
        self.state.lock().expect("event log lock").finished = true;
        self.notify.notify_waiters();
    }

    /// Replay the frames after `starting_after` (a `sequence_number`), then
    /// follow new ones until a terminal event or the end of the log.
    pub(crate) fn replay(
        self: Arc<Self>,
        starting_after: Option<u64>,
    ) -> impl Stream<Item = Frame> {
        let start = starting_after.map_or(0, |after| after as usize + 1);
        futures::stream::unfold((self, start, false), |(log, index, done)| async move {
            if done {
                return None;
            }
            let frame = loop {
                let notified = log.notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                let next = {
                    let state = log.state.lock().expect("event log lock");
                    match state.frames.get(index) {
                        Some(frame) => Some(Some(frame.clone())),
                        None if state.finished => Some(None),
                        None => None,
                    }
                };
                match next {
                    Some(frame) => break frame,
                    None => notified.await,
                }
            };
            let frame = frame?;
            let terminal = frame.is_terminal();
            Some((frame, (log, index + 1, terminal)))
        })
    }
}

/// Ends an [`EventLog`] when its producing task finishes or is aborted.
pub(crate) struct FinishLogOnDrop(pub Arc<EventLog>);

impl Drop for FinishLogOnDrop {
    fn drop(&mut self) {
        self.0.finish();
    }
}

#[derive(Debug)]
struct Entry {
    response: ResponsesResponse,
    /// Chat messages of the request, which `previous_response_id` continues.
    messages: Option<Arc<Vec<ChatMessage>>>,
    events: Option<Arc<EventLog>>,
    task: Option<AbortHandle>,
}

/// What a request that continues a stored response needs from it.
#[derive(Debug, Clone)]
pub(crate) struct PreviousResponse {
    pub output: Vec<ResponseOutputItem>,
    pub messages: Option<Arc<Vec<ChatMessage>>>,
}

#[derive(Debug)]
pub(crate) enum CancelOutcome {
    NotFound,
    /// The response is not queued or in progress.
    NotCancellable,
    Cancelled(Box<ResponsesResponse>),
}

#[derive(Debug, Default)]
pub(crate) struct ResponseStore {
    entries: Mutex<HashMap<String, Entry>>,
}

impl ResponseStore {
    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, Entry>> {
        self.entries.lock().expect("response store lock")
    }

    /// Store a finished response.
    pub(crate) fn put(&self, response: ResponsesResponse, messages: Option<Arc<Vec<ChatMessage>>>) {
        self.lock().insert(
            response.id.clone(),
            Entry {
                response,
                messages,
                events: None,
                task: None,
            },
        );
    }

    /// Store a queued background response and its event log, if streaming.
    pub(crate) fn put_background(
        &self,
        response: ResponsesResponse,
        messages: Option<Arc<Vec<ChatMessage>>>,
        events: Option<Arc<EventLog>>,
    ) {
        self.lock().insert(
            response.id.clone(),
            Entry {
                response,
                messages,
                events,
                task: None,
            },
        );
    }

    pub(crate) fn set_task(&self, id: &str, task: AbortHandle) {
        if let Some(entry) = self.lock().get_mut(id) {
            entry.task = Some(task);
        }
    }

    /// Replace the stored response with its final state, unless the client
    /// cancelled it meanwhile. Python skips the same case.
    pub(crate) fn complete(&self, response: ResponsesResponse) {
        if let Some(entry) = self.lock().get_mut(&response.id) {
            if entry.response.status != ResponseItemStatus::Cancelled {
                entry.response = response;
            }
            entry.task = None;
        }
    }

    /// Mark a background response failed unless it already finished or was
    /// cancelled.
    pub(crate) fn fail(&self, id: &str) {
        if let Some(entry) = self.lock().get_mut(id) {
            if !matches!(
                entry.response.status,
                ResponseItemStatus::Completed | ResponseItemStatus::Cancelled
            ) {
                entry.response.status = ResponseItemStatus::Failed;
            }
            entry.task = None;
        }
    }

    pub(crate) fn get(&self, id: &str) -> Option<ResponsesResponse> {
        self.lock().get(id).map(|entry| entry.response.clone())
    }

    pub(crate) fn events(&self, id: &str) -> Option<Arc<EventLog>> {
        self.lock().get(id).and_then(|entry| entry.events.clone())
    }

    pub(crate) fn previous(&self, id: &str) -> Option<PreviousResponse> {
        self.lock().get(id).map(|entry| PreviousResponse {
            output: entry.response.output.clone(),
            messages: entry.messages.clone(),
        })
    }

    /// Cancel a queued or in-progress response and abort its task.
    pub(crate) fn cancel(&self, id: &str) -> CancelOutcome {
        let mut entries = self.lock();
        let Some(entry) = entries.get_mut(id) else {
            return CancelOutcome::NotFound;
        };
        if !matches!(
            entry.response.status,
            ResponseItemStatus::Queued | ResponseItemStatus::InProgress
        ) {
            return CancelOutcome::NotCancellable;
        }
        entry.response.status = ResponseItemStatus::Cancelled;
        if let Some(task) = entry.task.take() {
            task.abort();
        }
        CancelOutcome::Cancelled(Box::new(entry.response.clone()))
    }
}
