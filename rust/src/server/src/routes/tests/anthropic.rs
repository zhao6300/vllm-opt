// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! HTTP-level coverage for the Rust Anthropic Messages API.

use std::sync::Arc;

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use serde_json::json;
use serial_test::serial;

use super::*;

fn messages_body(extra: serde_json::Value) -> serde_json::Value {
    let mut body = json!({
        "model": "Qwen/Qwen1.5-0.5B-Chat",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hello"}],
    });
    body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    body
}

async fn call(app: &axum::Router, uri: &str, body: serde_json::Value) -> (StatusCode, String) {
    let response = app
        .clone()
        .call(
            Request::builder()
                .method("POST")
                .uri(uri)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .expect("build request"),
        )
        .await
        .expect("call app");
    let status = response.status();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("read body");
    (
        status,
        String::from_utf8(bytes.to_vec()).expect("utf8 body"),
    )
}

/// `event:` and `data:` of each SSE frame.
fn sse_frames(text: &str) -> Vec<(String, serde_json::Value)> {
    text.split("\n\n")
        .filter(|frame| !frame.trim().is_empty())
        .map(|frame| {
            let event =
                frame.lines().find_map(|line| line.strip_prefix("event: ")).expect("event line");
            let data =
                frame.lines().find_map(|line| line.strip_prefix("data: ")).expect("data line");
            (
                event.to_string(),
                serde_json::from_str(data).expect("data json"),
            )
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_non_streaming_returns_message_object() {
    let (app, engine_task) = test_app_with_engine_handle().await;
    let (status, body) = call(&app, "/v1/messages", messages_body(json!({}))).await;
    engine_task.await.expect("mock engine task");
    assert_eq!(status, StatusCode::OK, "{body}");
    let mut json: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert!(json["id"].as_str().unwrap().starts_with("chatcmpl-"));
    json["id"] = json!("<id>");
    expect_test::expect![[r#"{"id":"<id>","type":"message","role":"assistant","content":[{"type":"text","text":"hi"}],"model":"Qwen/Qwen1.5-0.5B-Chat","stop_reason":"end_turn","usage":{"input_tokens":22,"output_tokens":3}}"#]]
    .assert_eq(&json.to_string());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_streaming_emits_anthropic_events() {
    let (app, engine_task) = test_app_with_backend_and_stream_output_specs(
        Arc::new(FakeChatBackend::with_model_id("Qwen/Qwen3-0.6B")),
        weather_tool_call_output_specs(),
    )
    .await;
    let tools = json!([{
        "name": "get_weather",
        "description": "Get weather",
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
    }]);
    let (status, body) = call(
        &app,
        "/v1/messages",
        messages_body(json!({"stream": true, "tools": tools})),
    )
    .await;
    engine_task.await.expect("mock engine task");
    assert_eq!(status, StatusCode::OK, "{body}");
    let frames = sse_frames(&body);
    for (event, data) in &frames {
        assert_eq!(data["type"], event.as_str());
    }
    let summary: Vec<String> = frames
        .iter()
        .map(|(event, data)| match event.as_str() {
            "content_block_start" => format!("{event} {}", data["content_block"]["type"]),
            "content_block_delta" => format!("{event} {}", data["delta"]["type"]),
            "message_delta" => format!("{event} {}", data["delta"]),
            _ => event.clone(),
        })
        .collect();
    expect_test::expect![[r#"
        [
            "message_start",
            "content_block_start \"thinking\"",
            "content_block_delta \"thinking_delta\"",
            "content_block_delta \"signature_delta\"",
            "content_block_stop",
            "content_block_start \"tool_use\"",
            "content_block_delta \"input_json_delta\"",
            "content_block_stop",
            "message_delta {\"stop_reason\":\"tool_use\",\"stop_sequence\":null}",
            "message_stop",
        ]
    "#]]
    .assert_debug_eq(&summary);
    let tool_start = frames
        .iter()
        .find(|(_, data)| data["content_block"]["type"] == "tool_use")
        .unwrap();
    assert_eq!(tool_start.1["content_block"]["name"], "get_weather");
    assert_eq!(tool_start.1["index"], 1);
    let partial_json: String = frames
        .iter()
        .filter(|(_, data)| data["delta"]["type"] == "input_json_delta")
        .map(|(_, data)| data["delta"]["partial_json"].as_str().unwrap())
        .collect();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&partial_json).unwrap(),
        json!({"city": "Paris"})
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_errors_use_the_anthropic_envelope_after_validation() {
    let (app, _engine_task) = test_app_with_engine_handle().await;

    // Request validation keeps the shared envelope, as in Python.
    let (status, body) = call(
        &app,
        "/v1/messages",
        messages_body(json!({"max_tokens": 0})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let json: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(json["error"]["type"], "Bad Request", "{body}");
    assert_eq!(json["error"]["param"], "body.max_tokens");

    // An unknown model is reported by the handler.
    let (status, body) = call(
        &app,
        "/v1/messages",
        messages_body(json!({"model": "missing"})),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let json: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(json["type"], "error", "{body}");
    assert_eq!(json["error"]["type"], "not_found_error");

    let (status, body) = call(
        &app,
        "/v1/messages/count_tokens",
        json!({"model": "missing", "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    let json: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(json["error"]["type"], "not_found_error");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn count_tokens_matches_the_rendered_prompt() {
    let (app, _engine_task) = test_app_with_engine_handle().await;
    let messages = json!([{"role": "user", "content": "hello"}]);
    let (status, body) = call(
        &app,
        "/v1/messages/count_tokens",
        json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "system": "be brief", "messages": messages}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let json: serde_json::Value = serde_json::from_str(&body).unwrap();

    let (_, tokenized) = call(
        &app,
        "/tokenize",
        json!({"messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hello"},
        ]}),
    )
    .await;
    let tokenized: serde_json::Value = serde_json::from_str(&tokenized).unwrap();
    assert_eq!(json["input_tokens"], tokenized["count"], "{body}");
    assert_eq!(
        json["context_management"]["original_input_tokens"],
        json["input_tokens"]
    );

    // Disabled thinking probes the renderer for its effort, then counts.
    let (status, body) = call(
        &app,
        "/v1/messages/count_tokens",
        json!({"model": "Qwen/Qwen1.5-0.5B-Chat", "messages": messages,
               "thinking": {"type": "disabled"}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
}

#[tokio::test]
async fn messages_render_matches_chat_render() {
    let app = test_render_app();
    let (status, rendered) = call(
        &app,
        "/v1/messages/render",
        json!({
            "model": "render-model", "max_tokens": 8, "system": "be brief",
            "messages": [{"role": "user", "content": "hello"}],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{rendered}");
    let rendered: serde_json::Value = serde_json::from_str(&rendered).unwrap();

    let (_, chat) = call(
        &app,
        "/v1/chat/completions/render",
        json!({
            "model": "render-model", "max_tokens": 8, "max_completion_tokens": 8,
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hello"},
            ],
        }),
    )
    .await;
    let chat: serde_json::Value = serde_json::from_str(&chat).unwrap();
    assert_eq!(rendered["token_ids"], chat["token_ids"]);
    assert_eq!(rendered["sampling_params"], chat["sampling_params"]);
    assert!(rendered["request_id"].as_str().unwrap().starts_with("chatcmpl-"));
}

/// Tool changes resolve to the tool list in effect at the end of the
/// conversation, as in Python: a deferred tool named by reference is loaded,
/// a definition declares (or redeclares, in place) a tool, and a removed tool
/// is dropped. A system message holding only tool changes renders no turn.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_apply_tool_changes_to_the_rendered_tools() {
    let backend = hf_chat_backend(concat!(
        "{% for t in tools or [] %}{{ t.function.name }}",
        "{% if t.function.description %}({{ t.function.description }}){% endif %}",
        "{% if t.function.defer_loading %}?{% endif %},{% endfor %}|",
        "{% for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}",
    ))
    .await;
    let app = build_render_router(Arc::new(RenderState {
        model: "backend-model".to_owned(),
        served_model_names: ServedModelNames::new(vec!["render-model".to_owned()]),
        max_model_len: None,
        text: TextRequestProcessor::new(Arc::new(FakeChatBackend::new()), u32::MAX),
        chat: ChatRequestProcessor::new(backend, MmInputFormat::for_test(), None),
        lora_modules: Vec::new(),
        anthropic: Default::default(),
    }));

    let reference = |kind: &str, name: &str| {
        json!({"type": kind, "cache_control": {"type": "ephemeral"},
            "tool": {"type": "tool_reference", "name": name}})
    };
    let definition = |name: &str, description: &str| {
        json!({"type": "tool_addition", "tool": {"type": "tool_definition", "definition":
            {"name": name, "description": description, "input_schema": {}}}})
    };
    for (changes, expected) in [
        (
            json!([reference("tool_addition", "search")]),
            "get_weather,search,|user:Hi;",
        ),
        (
            json!([definition("lookup", "v1")]),
            "get_weather,search?,lookup(v1),|user:Hi;",
        ),
        (
            json!([reference("tool_removal", "get_weather")]),
            "search?,|user:Hi;",
        ),
        (
            json!([definition("get_weather", "v2"), definition("lookup", "v1")]),
            "get_weather(v2),search?,lookup(v1),|user:Hi;",
        ),
    ] {
        let body = json!({"model": "render-model", "max_tokens": 1,
            "tools": [{"name": "get_weather", "input_schema": {}},
                {"name": "search", "input_schema": {}, "defer_loading": true}],
            "tool_choice": {"type": "none"},
            "messages": [{"role": "user", "content": "Hi"},
                {"role": "system", "content": changes}]});
        let (status, rendered) = call(&app, "/v1/messages/render", body).await;
        assert_eq!(status, StatusCode::OK, "{rendered}");
        let rendered: serde_json::Value = serde_json::from_str(&rendered).unwrap();
        let rendered: Vec<u32> = serde_json::from_value(rendered["token_ids"].clone()).unwrap();
        assert_eq!(
            fake_chat_tokenizer().decode(&rendered, false).unwrap(),
            expected
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn messages_reject_invalid_tool_changes() {
    let (app, _engine_task) = test_app_with_engine_handle().await;
    let reference = json!({"type": "tool_reference", "name": "unknown"});
    let definition =
        json!({"type": "tool_definition", "definition": {"name": "lookup", "input_schema": {}}});
    for (role, block, expected_error) in [
        (
            "system",
            json!({"type": "tool_addition", "tool": {"type": "tool_reference"}}),
            "",
        ),
        (
            "system",
            json!({"type": "tool_addition", "tool": reference}),
            "tool_addition references tool 'unknown', which is not declared in tools",
        ),
        (
            "system",
            json!({"type": "tool_removal", "tool": reference}),
            "tool_removal references tool 'unknown', which is not declared in tools",
        ),
        (
            "system",
            json!({"type": "tool_removal", "tool": definition}),
            "tool_removal only accepts a tool_reference",
        ),
        (
            "user",
            json!({"type": "tool_addition", "tool": definition}),
            "tool_addition blocks are only allowed in messages with role \\\"system\\\"",
        ),
    ] {
        let body = json!({"model": "Qwen/Qwen1.5-0.5B-Chat",
            "messages": [{"role": "user", "content": "hello"}, {"role": role, "content": [block]}]});
        let (status, response) = call(&app, "/v1/messages/count_tokens", body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{response}");
        assert!(response.contains(expected_error), "{response}");
    }
}

/// Disabled thinking lowers to `none` effort, which a template that rejects it
/// renders with the fallback effort on every Messages route.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial]
async fn disabled_thinking_falls_back_when_the_template_rejects_none() {
    let backend = hf_chat_backend(concat!(
        "{% if reasoning_effort == 'none' %}",
        "{{ raise_exception('reasoning_effort=none is not supported') }}{% endif %}",
        "{{ reasoning_effort }}|{% for message in messages %}{{ message.role }}:{{ message.content }};{% endfor %}",
    ))
    .await;
    let expected = token_ids("low|user:Hi;");
    let body = json!({"max_tokens": 64, "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "Hi"}]});

    let mut render_app = build_render_router(Arc::new(RenderState {
        model: "backend-model".to_string(),
        served_model_names: ServedModelNames::new(vec!["render-model".to_string()]),
        max_model_len: None,
        text: TextRequestProcessor::new(Arc::new(FakeChatBackend::new()), u32::MAX),
        chat: ChatRequestProcessor::new(backend.clone(), MmInputFormat::for_test(), None),
        lora_modules: Vec::new(),
        anthropic: Default::default(),
    }));
    let mut render_body = body.clone();
    render_body["model"] = json!("render-model");
    let (status, rendered) = post_json(&mut render_app, "/v1/messages/render", render_body).await;
    assert_eq!(status, StatusCode::OK, "{rendered}");
    assert_eq!(rendered["token_ids"], json!(expected));

    let expected_count = expected.len();
    let (mut app, engine_task) = test_app_with_chat_and_engine_request_check(
        move |llm| ChatLlm::new(TextLlm::new(llm, Arc::new(FakeChatBackend::new())), backend),
        move |request| assert_eq!(decode_prompt_token_ids(request).unwrap(), expected),
    )
    .await;
    let mut body = body;
    body["model"] = json!("Qwen/Qwen1.5-0.5B-Chat");
    let (status, count) = post_json(&mut app, "/v1/messages/count_tokens", body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{count}");
    assert_eq!(count["input_tokens"], expected_count);
    let (status, response) = post_json(&mut app, "/v1/messages", body).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    engine_task.finish().await;
}
