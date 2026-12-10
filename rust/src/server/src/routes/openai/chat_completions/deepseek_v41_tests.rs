// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Chat Completions requests rendered for DeepSeek V4.1, against the prompts
//! the checkpoint's official encoder writes for them.
//!
//! Each `fixtures/deepseek_v41/<case>.json` is a request body, and `<case>.txt`
//! is the official encoder's prompt for it, written by `generate.py`. The
//! expected prompts come from the encoder rather than this renderer, so they
//! are compared with `assert_eq!` instead of an updatable snapshot.

use std::fs;
use std::path::PathBuf;

use vllm_chat::{ChatRenderer, DeepSeekV41ChatRenderer};

use super::convert::prepare_chat_request;
use super::types::ChatCompletionRequest;
use crate::lora::LoraModelResolution;
use crate::model_names::ServedModelNames;
use crate::utils::ResolvedRequestContext;

/// Lower the request body in `fixtures/deepseek_v41/<case>.json` and render it.
fn render_case(case: &str) -> String {
    let path = fixture_dir().join(format!("{case}.json"));
    let request: ChatCompletionRequest =
        serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    let served = LoraModelResolution {
        model_names: ServedModelNames::new(vec![request.model.clone().unwrap()]),
        lora_request: None,
    };
    let prepared =
        prepare_chat_request(request, &served, ResolvedRequestContext::default()).unwrap();
    DeepSeekV41ChatRenderer::default()
        .render(&prepared.chat_request)
        .unwrap()
        .prompt
        .into_text()
        .unwrap()
}

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("src/routes/openai/chat_completions/fixtures/deepseek_v41")
}

#[test]
fn renders_requests_as_the_official_encoder() {
    for case in [
        "official_tool_call",
        "official_multi_turn",
        "official_latest_reminder",
        "official_action_task",
        "official_images",
        "namespaced_tools",
        "tasks_and_response_format",
        "task_user_ends_merge",
        "action_task_thinking",
    ] {
        let expected = fs::read_to_string(fixture_dir().join(format!("{case}.txt"))).unwrap();
        assert_eq!(render_case(case), expected, "case {case}");
    }
}
