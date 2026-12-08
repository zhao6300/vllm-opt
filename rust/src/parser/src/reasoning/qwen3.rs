// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_tokenizer::{DecodedText, DynTokenizer};
use xgrammar_structural_tag::format::Format;

use crate::output_grammar::{self, OutputGrammarContext};
use crate::utils::MarkerToken;

use super::{
    DelimitedReasoningParser, DelimitedReasoningParserBuilder, ReasoningDelta, ReasoningParser,
    Result,
};

const TOOL_CALL_START: &str = "<tool_call>";

/// The `<think>...</think>` parser of the Qwen families, following the Python
/// frontend's Qwen3 parser grammar.
///
/// A `<tool_call>` token inside reasoning ends it, because the model may start
/// a call without closing `</think>` first; a tokenizer without that token
/// leaves `</think>` the only end. A `<think>` inside reasoning and a
/// `</think>` after it are dropped.
pub(super) fn qwen_reasoning_builder(tokenizer: DynTokenizer) -> DelimitedReasoningParserBuilder {
    let tool_call = tokenizer.token_to_id(TOOL_CALL_START).map(|id| MarkerToken {
        text: TOOL_CALL_START.to_string(),
        id,
    });
    DelimitedReasoningParserBuilder::new(tokenizer, "<think>", "</think>")
        .with_implicit_end_tokens(tool_call.into_iter().collect())
        .with_stray_delimiters_dropped()
}

/// Reasoning parser for the Qwen3/Qwen3.5 family.
///
/// This parser uses standard `<think>...</think>` delimiters; see
/// [`qwen_reasoning_builder`].
pub struct Qwen3ReasoningParser {
    inner: DelimitedReasoningParser,
}

impl Qwen3ReasoningParser {
    /// Create a Qwen3 parser backed by the shared delimited state machine.
    pub fn new(tokenizer: DynTokenizer) -> Result<Self> {
        Ok(Self {
            inner: qwen_reasoning_builder(tokenizer)
                .with_after_start("\n")
                .with_before_end("\n")
                .with_after_end("\n\n")
                .build()?,
        })
    }
}

impl ReasoningParser for Qwen3ReasoningParser {
    fn create(tokenizer: DynTokenizer) -> Result<Box<dyn ReasoningParser>>
    where
        Self: Sized + 'static,
    {
        Ok(Box::new(Self::new(tokenizer)?))
    }

    fn initialize(&mut self, prompt_token_ids: &[u32]) -> Result<()> {
        self.inner.initialize(prompt_token_ids)
    }

    fn wrap_visible_format(
        &self,
        _ctx: &OutputGrammarContext<'_>,
        visible: &Format,
    ) -> output_grammar::Result<Option<Format>> {
        Ok(Some(self.inner.wrap_visible_format(visible)))
    }

    fn push(&mut self, delta: DecodedText) -> Result<ReasoningDelta> {
        Ok(self.inner.push(delta))
    }

    fn finish(&mut self) -> Result<ReasoningDelta> {
        Ok(self.inner.finish())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vllm_tokenizer::test_utils::decode_chunks;
    use xgrammar_structural_tag::ToolChoice;
    use xgrammar_structural_tag::format::Format;

    use super::Qwen3ReasoningParser;
    use crate::output_grammar::OutputGrammarContext;
    use crate::reasoning::ReasoningParser;
    use crate::reasoning::tests::{
        SPECIAL_BOUNDARY_ID, THINK_END_ID, THINK_START_ID, content_str, fake_tokenizer, push_str,
        reasoning_str,
    };

    const TOOL_CALL_ID: u32 = 300;

    /// Stream `chunks` after `prompt` with a tokenizer that has `<tool_call>`,
    /// and return the whole reasoning and content.
    fn stream(prompt: &[u32], chunks: &[&str]) -> (String, String) {
        let tokenizer = Arc::new(fake_tokenizer().with_regular_token("<tool_call>", TOOL_CALL_ID));
        let mut parser = Qwen3ReasoningParser::new(tokenizer.clone()).unwrap();
        parser.initialize(prompt).unwrap();
        let (mut reasoning, mut content) = (String::new(), String::new());
        let mut deltas: Vec<_> = decode_chunks(tokenizer.as_ref(), chunks)
            .into_iter()
            .map(|chunk| parser.push(chunk).unwrap())
            .collect();
        deltas.push(parser.finish().unwrap());
        for delta in &deltas {
            reasoning.push_str(reasoning_str(delta).unwrap_or_default());
            content.push_str(content_str(delta).unwrap_or_default());
        }
        (reasoning, content)
    }

    #[test]
    fn qwen3_without_prompt_markers_expects_start_token() {
        let tokenizer = Arc::new(fake_tokenizer());
        let mut parser = Qwen3ReasoningParser::new(tokenizer).unwrap();

        let delta = push_str(&mut parser, "reason</think>answer");
        assert_eq!(delta.reasoning, None);
        assert_eq!(content_str(&delta), Some("reason</think>answer"));
    }

    #[test]
    fn qwen3_prompt_end_marker_starts_in_content() {
        let tokenizer = Arc::new(fake_tokenizer());
        let mut parser = Qwen3ReasoningParser::new(tokenizer).unwrap();
        parser.initialize(&[THINK_END_ID]).unwrap();

        let delta = push_str(&mut parser, "answer");
        assert_eq!(delta.reasoning, None);
        assert_eq!(content_str(&delta), Some("answer"));
    }

    #[test]
    fn qwen3_tolerates_old_and_new_formats() {
        let tokenizer = Arc::new(fake_tokenizer());

        let mut old_parser = Qwen3ReasoningParser::new(tokenizer.clone()).unwrap();
        let old = push_str(&mut old_parser, "<think>reason</think>answer");
        assert_eq!(reasoning_str(&old), Some("reason"));
        assert_eq!(content_str(&old), Some("answer"));

        let mut new_parser = Qwen3ReasoningParser::new(tokenizer).unwrap();
        new_parser.initialize(&[THINK_START_ID]).unwrap();
        let new = push_str(&mut new_parser, "reason</think>answer");
        assert_eq!(reasoning_str(&new), Some("reason"));
        assert_eq!(content_str(&new), Some("answer"));
    }

    #[test]
    fn qwen3_stops_scanning_at_last_special_token() {
        let tokenizer = Arc::new(fake_tokenizer());
        let mut parser = Qwen3ReasoningParser::new(tokenizer).unwrap();

        parser.initialize(&[THINK_START_ID, SPECIAL_BOUNDARY_ID]).unwrap();

        let delta = push_str(&mut parser, "answer");
        assert_eq!(delta.reasoning, None);
        assert_eq!(content_str(&delta), Some("answer"));
    }
    #[test]
    fn qwen3_tool_call_token_ends_reasoning() {
        assert_eq!(
            stream(
                &[THINK_START_ID],
                &["\nreason\n\n<tool_", "call>\n<function=f>"]
            ),
            (
                "reason\n\n".to_string(),
                "<tool_call>\n<function=f>".to_string()
            )
        );
    }

    #[test]
    fn qwen3_drops_stray_delimiters_once_reasoning_is_closed() {
        assert_eq!(
            stream(
                &[THINK_START_ID],
                &["\n<think>reason\n</think>\n\nan</think>swer"]
            ),
            ("reason".to_string(), "answer".to_string())
        );
        // Thinking off: the prompt closed reasoning.
        assert_eq!(
            stream(&[THINK_START_ID, THINK_END_ID], &["\n\n</think>answer"]),
            (String::new(), "answer".to_string())
        );
    }

    #[test]
    fn qwen3_output_grammar_keeps_the_tool_call_token_out_of_reasoning() {
        let tokenizer = Arc::new(fake_tokenizer().with_regular_token("<tool_call>", TOOL_CALL_ID));
        let mut parser = Qwen3ReasoningParser::new(tokenizer).unwrap();
        parser.initialize(&[THINK_START_ID]).unwrap();
        let tool_choice = ToolChoice::required();
        let ctx = OutputGrammarContext {
            tools: &[],
            tool_choice: &tool_choice,
            tool_strict_level: Default::default(),
            parallel_tool_calls: true,
            answer: None,
        };
        let visible = Format::const_string("visible");
        assert_eq!(
            parser.wrap_visible_format(&ctx, &visible).unwrap(),
            Some(Format::sequence(vec![
                Format::sequence(vec![
                    Format::any_tokens_excluding(&["</think>", "<tool_call>"]),
                    Format::token("</think>"),
                    Format::const_string("\n\n"),
                ]),
                visible,
            ]))
        );
    }
}
