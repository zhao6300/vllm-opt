// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Per-server lowering policy, found by rendering probe conversations.
//!
//! Port of `AnthropicServingMessages._should_merge_inline_system` and
//! `DisabledThinkingEffortResolver` in `vllm/entrypoints/anthropic/serving.py`.
//!
//! Deviation: Python probes inline system messages at startup; this probes on
//! the first Anthropic request, and caches both results for the server's
//! lifetime like Python. The HF probe renders the template once, without
//! tools, where Python also renders the tool-use variant.

use std::sync::OnceLock;

use tracing::{debug, info, warn};
use vllm_text::Prompt;

use super::convert::PromptPolicy;
use super::types::{Effort, ThinkingConfig};
use crate::config::AnthropicDisabledThinkingEffort;
use crate::render::RenderContext;
use crate::routes::openai::ChatCompletionRequest;
use crate::routes::openai::chat_completions::convert::prepare_chat_request;
use crate::routes::openai::utils::types::{ChatMessage, MessageContent, ReasoningEffort};
use crate::utils::ResolvedRequestContext;

/// Resolves and caches the [`PromptPolicy`] of one server.
#[derive(Debug, Default)]
pub struct PromptPolicyResolver {
    /// `--anthropic-disabled-thinking-effort`.
    configured_effort: AnthropicDisabledThinkingEffort,
    disabled_thinking_effort: OnceLock<ReasoningEffort>,
    merge_inline_system: OnceLock<bool>,
}

impl PromptPolicyResolver {
    pub fn new(configured_effort: AnthropicDisabledThinkingEffort) -> Self {
        Self {
            configured_effort,
            ..Default::default()
        }
    }

    /// The policy for a request with `thinking`. The effort is probed only
    /// when thinking is disabled, as in Python.
    pub async fn resolve(
        &self,
        ctx: &impl RenderContext,
        thinking: Option<&ThinkingConfig>,
    ) -> PromptPolicy {
        let merge_inline_system = match self.merge_inline_system.get() {
            Some(merge) => *merge,
            None => {
                let merge = should_merge_inline_system(ctx).await;
                if merge {
                    warn!(
                        "The chat template requires system-first ordering, so inline system \
                         messages in /v1/messages requests (e.g. Claude Code's per-turn \
                         reminders) are merged into the leading system prompt. Each new one \
                         changes the prompt prefix, so the rest of the conversation misses the \
                         prefix cache."
                    );
                }
                *self.merge_inline_system.get_or_init(|| merge)
            }
        };
        let disabled_thinking_effort = if thinking.is_some_and(ThinkingConfig::is_disabled) {
            self.disabled_thinking_effort(ctx).await
        } else {
            ReasoningEffort::None
        };
        PromptPolicy {
            merge_inline_system,
            disabled_thinking_effort,
        }
    }

    async fn disabled_thinking_effort(&self, ctx: &impl RenderContext) -> ReasoningEffort {
        if let Some(effort) = self.disabled_thinking_effort.get() {
            return *effort;
        }
        let effort = match self.configured_effort.fixed() {
            Some(effort) => effort,
            None => {
                let effort = probe_disabled_thinking_effort(ctx).await;
                info!(
                    effort = effort.as_str(),
                    "Anthropic thinking.type=disabled/between_tools maps to this reasoning_effort"
                );
                effort
            }
        };
        *self.disabled_thinking_effort.get_or_init(|| effort)
    }
}

impl AnthropicDisabledThinkingEffort {
    /// The effort, unless it is `auto`.
    fn fixed(self) -> Option<ReasoningEffort> {
        Some(match self {
            Self::Auto => return None,
            Self::None => ReasoningEffort::None,
            Self::Low => ReasoningEffort::Low,
            Self::Medium => ReasoningEffort::Medium,
            Self::High => ReasoningEffort::High,
            Self::Xhigh => ReasoningEffort::XHigh,
            Self::Max => ReasoningEffort::Max,
        })
    }
}

/// Render `messages` through the chat path, as a request would be.
async fn render(
    ctx: &impl RenderContext,
    messages: Vec<ChatMessage>,
    reasoning_effort: Option<ReasoningEffort>,
    add_generation_prompt: bool,
) -> Option<Prompt> {
    let request = ChatCompletionRequest {
        messages,
        reasoning_effort,
        add_generation_prompt: Some(add_generation_prompt),
        ..Default::default()
    };
    let lora_resolution = ctx.resolve_model(None).await;
    let context = ResolvedRequestContext {
        request_id: "anthropic-probe".to_string(),
        ..Default::default()
    };
    let chat_request = match prepare_chat_request(request, &lora_resolution, context) {
        Ok(prepared) => prepared.chat_request,
        Err(error) => {
            debug!(error = %error.to_error_response().error.message, "probe lowering failed");
            return None;
        }
    };
    match ctx.chat_processor().prepare_for_tokenization(chat_request).await {
        Ok(text_request) => Some(text_request.prompt),
        Err(error) => {
            debug!(error = %thiserror_ext::AsReport::as_report(&error), "probe rendering failed");
            None
        }
    }
}

fn message(role: &str, text: &str) -> ChatMessage {
    let content = MessageContent::Text(text.to_string());
    match role {
        "system" => ChatMessage::System {
            content: Some(content),
            tools: None,
            name: None,
            response_format: None,
        },
        _ => ChatMessage::User {
            content,
            name: None,
            task: None,
        },
    }
}

/// Use `low` if the renderer rejects or ignores `none`.
///
/// `none` is ignored when it renders the same prompt as a thinking effort,
/// e.g. GLM-5.3 treats unknown efforts as `max`.
async fn probe_disabled_thinking_effort(ctx: &impl RenderContext) -> ReasoningEffort {
    let probe = |effort| render(ctx, vec![message("user", "Hi")], Some(effort), true);
    let Some(none_prompt) = probe(ReasoningEffort::None).await else {
        return ReasoningEffort::Low;
    };
    for effort in Effort::ALL {
        if probe(effort.into()).await.as_ref() == Some(&none_prompt) {
            return ReasoningEffort::Low;
        }
    }
    ReasoningEffort::None
}

/// Whether inline system messages must be merged into the leading one.
///
/// A Jinja template is rendered with a `[system, user, system, user]`
/// conversation; if it raises (e.g. Qwen's `loop.first` guard), the model
/// needs system-first ordering. Other renderers are probed with markers, see
/// [`renderer_keeps_inline_system`].
async fn should_merge_inline_system(ctx: &impl RenderContext) -> bool {
    if !ctx.text_processor().has_tokenizer() {
        return true;
    }
    if ctx.chat_processor().renders_request_chat_template() {
        let messages = ["system", "user", "system", "user"]
            .into_iter()
            .map(|role| message(role, "t"))
            .collect();
        return render(ctx, messages, None, false).await.is_none();
    }
    !renderer_keeps_inline_system(ctx).await
}

/// Probe a non-Jinja renderer (e.g. DeepSeek V4.1's encoder).
///
/// Inline system messages must render in order as distinct system turns, and
/// a trailing one must still be followed by the generation prompt. DeepSeek
/// V4 appends their text to the user turn, V3.2 puts it after the generation
/// prompt, and Mistral moves it into the last user turn.
async fn renderer_keeps_inline_system(ctx: &impl RenderContext) -> bool {
    const MARKERS: [&str; 4] = ["SYSA", "USRA", "SYSB", "USRB"];
    let messages: Vec<ChatMessage> = ["system", "user", "system", "user"]
        .into_iter()
        .zip(MARKERS)
        .map(|(role, marker)| message(role, marker))
        .collect();
    let text = |prompt: Prompt| match prompt {
        Prompt::Text(text) => Some(text),
        Prompt::TokenIds(token_ids) => {
            ctx.text_processor().tokenizer().decode(&token_ids, false).ok()
        }
    };
    let render_text =
        async |messages: Vec<ChatMessage>| text(render(ctx, messages, None, true).await?);
    let (Some(full), Some(trailing), Some(as_user)) = (
        render_text(messages.clone()).await,
        render_text(messages[..3].to_vec()).await,
        render_text(vec![
            messages[0].clone(),
            messages[1].clone(),
            message("user", MARKERS[2]),
        ])
        .await,
    ) else {
        return false;
    };
    keeps_inline_system(&full, &trailing, &as_user)
}

/// The marker checks of [`renderer_keeps_inline_system`] on the three
/// rendered prompts.
fn keeps_inline_system(full: &str, trailing: &str, as_user: &str) -> bool {
    const MARKERS: [&str; 4] = ["SYSA", "USRA", "SYSB", "USRB"];
    let positions: Option<Vec<usize>> = MARKERS.iter().map(|marker| full.find(marker)).collect();
    let Some(positions) = positions else {
        return false;
    };
    if !positions.is_sorted() {
        return false;
    }
    // The text between the first user turn and the second system marker.
    let separator = |text: &str| -> String {
        let start = text.find(MARKERS[1]).map(|index| index + MARKERS[1].len());
        let end = text.find(MARKERS[2]);
        match (start, end) {
            (Some(start), Some(end)) if start <= end => text[start..end].to_string(),
            _ => String::new(),
        }
    };
    let system_separator = separator(full);
    if system_separator.trim().is_empty() || system_separator == separator(as_user) {
        return false;
    }
    let generation_prompt = &full[positions[3] + MARKERS[3].len()..];
    trailing.ends_with(&format!("{}{generation_prompt}", MARKERS[2]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marker_probe_requires_distinct_ordered_system_turns() {
        // Distinct system turns, and a trailing one keeps the generation prompt.
        assert!(keeps_inline_system(
            "<s>SYSA<u>USRA<s>SYSB<u>USRB<a>",
            "<s>SYSA<u>USRA<s>SYSB<a>",
            "<s>SYSA<u>USRA<u>SYSB<a>",
        ));
        // System text appended to the user turn, like DeepSeek V4.
        assert!(!keeps_inline_system(
            "<s>SYSA<u>USRA\n\nSYSB<u>USRB<a>",
            "<s>SYSA<u>USRA\n\nSYSB<a>",
            "<s>SYSA<u>USRA<u>SYSB<a>",
        ));
        // Rendered the same as a user turn.
        assert!(!keeps_inline_system(
            "<s>SYSA<u>USRA<u>SYSB<u>USRB<a>",
            "<s>SYSA<u>USRA<u>SYSB<a>",
            "<s>SYSA<u>USRA<u>SYSB<a>",
        ));
        // A trailing system message lands after the generation prompt.
        assert!(!keeps_inline_system(
            "<s>SYSA<u>USRA<s>SYSB<u>USRB<a>",
            "<s>SYSA<u>USRA<a><s>SYSB",
            "<s>SYSA<u>USRA<u>SYSB<a>",
        ));
        // Out of order.
        assert!(!keeps_inline_system(
            "<s>SYSA<s>SYSB<u>USRA<u>USRB<a>",
            "",
            "",
        ));
    }
}
