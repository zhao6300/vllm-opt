// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use super::types::{ResponseInclude, ResponsesRequest};
use crate::error::{ApiError, bail_invalid_request};

/// The most ranked candidates a client may request per position.
const MAX_TOP_LOGPROBS: i32 = 20;

/// Validate Responses API protocol invariants and reject unimplemented request
/// fields.
///
/// Cross-route domain rules (sampling bounds, `max_tokens`, logprobs, token
/// IDs, `cache_salt`, chat messages/tools) belong in `vllm-text` or
/// `vllm-chat`, not here.
///
/// Store-dependent features depend on `VLLM_ENABLE_RESPONSES_API_STORE=1`:
/// `store=true` without the store is silently downgraded, as in Python, but
/// `background=true` with `store=true` is a 400. `previous_response_id` is
/// resolved by the handler against the store.
///
/// Errors use the shared frontend envelope with numeric HTTP codes.
pub(super) fn validate_request(
    request: &ResponsesRequest,
    store_enabled: bool,
) -> Result<(), ApiError> {
    if request.background.unwrap_or(false) && request.store.unwrap_or(true) && !store_enabled {
        bail_invalid_request!(
            param = "background",
            "This vLLM engine does not support `store=True` and therefore does not support the \
             background mode. To enable these features, set the environment variable \
             `VLLM_ENABLE_RESPONSES_API_STORE=1` when launching the vLLM server."
        );
    }
    if request.previous_response_id.is_some()
        && request.previous_input_messages.as_ref().is_some_and(|m| !m.is_empty())
    {
        bail_invalid_request!(
            param = "previous_response_id",
            "Only one of `previous_input_messages` and `previous_response_id` can be set."
        );
    }

    if request
        .top_logprobs
        .is_some_and(|count| !(0..=MAX_TOP_LOGPROBS).contains(&count))
    {
        bail_invalid_request!(
            param = "top_logprobs",
            "top_logprobs must be between 0 and {MAX_TOP_LOGPROBS}"
        );
    }

    reject_unsupported_fields(request)?;

    Ok(())
}

/// Reject request fields that are accepted for deserialization but not yet
/// implemented in the Rust frontend.
fn reject_unsupported_fields(request: &ResponsesRequest) -> Result<(), ApiError> {
    if request
        .previous_input_messages
        .as_ref()
        .is_some_and(|messages| !messages.is_empty())
    {
        bail_invalid_request!(
            param = "previous_input_messages",
            "previous_input_messages requires Harmony rendering, which is not supported by this frontend."
        );
    }

    if request.prompt.is_some() {
        bail_invalid_request!(param = "prompt", "prompt template is not supported");
    }

    // Encrypted reasoning is an accepted no-op for Codex, which also replays
    // plaintext reasoning items; encrypted reasoning is never generated.
    if let Some(include) = &request.include
        && let Some(ResponseInclude::Unsupported(value)) =
            include.iter().find(|value| matches!(value, ResponseInclude::Unsupported(_)))
    {
        bail_invalid_request!(
            param = "include",
            "include value `{value}` is not supported by this frontend"
        );
    }

    // Empty maps carry no information, so they are accepted.
    if request.media_io_kwargs.as_ref().is_some_and(|map| !map.is_empty()) {
        bail_invalid_request!(
            param = "media_io_kwargs",
            "media_io_kwargs is not supported."
        );
    }

    if request.mm_processor_kwargs.as_ref().is_some_and(|map| !map.is_empty()) {
        bail_invalid_request!(
            param = "mm_processor_kwargs",
            "mm_processor_kwargs is not supported."
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn base_request() -> ResponsesRequest {
        serde_json::from_value(json!({
            "input": "hello",
        }))
        .unwrap()
    }

    #[test]
    fn background_true_is_rejected() {
        let mut request = base_request();
        request.background = Some(true);
        let error = validate_request(&request, false).unwrap_err();
        assert!(matches!(error, ApiError::InvalidRequest { .. }));
    }

    #[test]
    fn previous_response_id_with_previous_input_messages_is_rejected() {
        let mut request = base_request();
        request.previous_response_id = Some("resp_1".to_string());
        request.previous_input_messages = Some(vec![json!({"role": "user", "content": "hi"})]);
        assert!(matches!(
            validate_request(&request, true),
            Err(ApiError::InvalidRequest { .. })
        ));
    }

    #[test]
    fn background_is_accepted_with_the_store() {
        let mut request = base_request();
        request.background = Some(true);
        assert!(validate_request(&request, true).is_ok());
    }

    #[test]
    fn store_true_without_background_is_accepted() {
        let request = serde_json::from_value(json!({"input": "hello", "store": true})).unwrap();
        assert!(validate_request(&request, false).is_ok());
    }

    #[test]
    fn prompt_template_is_rejected() {
        let mut request = base_request();
        request.prompt = Some(json!({"id": "ptmpl"}));
        let error = validate_request(&request, false).unwrap_err();
        assert!(matches!(error, ApiError::InvalidRequest { .. }));
    }

    #[test]
    fn harmony_history_is_rejected() {
        let mut request = base_request();
        request.previous_input_messages = Some(vec![json!({"role": "user", "content": "hi"})]);
        assert!(matches!(
            validate_request(&request, false),
            Err(ApiError::InvalidRequest { .. })
        ));
    }

    #[test]
    fn spaces_between_special_tokens_false_is_accepted() {
        let mut request = base_request();
        request.spaces_between_special_tokens = false;
        assert!(validate_request(&request, false).is_ok());
    }

    #[test]
    fn max_tool_calls_is_accepted_without_builtin_tools() {
        let mut request = base_request();
        request.echo.max_tool_calls = Some(1);
        assert!(validate_request(&request, false).is_ok());
    }

    #[test]
    fn empty_previous_input_messages_are_accepted_as_no_history() {
        let mut request = base_request();
        request.previous_input_messages = Some(vec![]);

        assert!(validate_request(&request, false).is_ok());
    }

    #[test]
    fn output_presentation_controls_are_accepted_for_compatibility() {
        let request = serde_json::from_value(json!({
            "input": "hello",
            "include": ["reasoning.encrypted_content"],
            "reasoning": {"summary": "concise"},
            "text": {"verbosity": "low"},
        }))
        .unwrap();
        assert!(validate_request(&request, false).is_ok());
    }

    #[test]
    fn python_includable_values_are_accepted_and_unknown_ones_rejected() {
        let request = |include: serde_json::Value| -> ResponsesRequest {
            serde_json::from_value(json!({"input": "hello", "include": include})).unwrap()
        };
        let accepted = request(json!([
            "code_interpreter_call.outputs",
            "computer_call_output.output.image_url",
            "file_search_call.results",
            "message.input_image.image_url",
            "message.output_text.logprobs",
            "reasoning.encrypted_content",
        ]));
        assert!(validate_request(&accepted, false).is_ok());

        let error =
            validate_request(&request(json!(["web_search_call.results"])), false).unwrap_err();
        assert!(matches!(
            error,
            ApiError::InvalidRequest {
                param: Some("include"),
                ..
            }
        ));
    }
}
