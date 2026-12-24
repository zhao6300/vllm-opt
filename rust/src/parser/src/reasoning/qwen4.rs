// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_tokenizer::{DecodedText, DynTokenizer};
use xgrammar_structural_tag::format::Format;

use super::{
    DelimitedReasoningParser, DelimitedReasoningParserBuilder, ReasoningDelta, ReasoningParser,
    ReasoningParserContext, Result,
};
use crate::output_grammar::{self, OutputGrammarContext};

/// Reasoning parser for Qwen4, following the checkpoint's
/// `parse_assistant_response_ids` (`encoding_qwen4.py`).
///
/// Reasoning exists only when the assistant body, the prompt's `<think>`
/// prefill included, begins with `<think>`, and it runs to the first
/// `</think>`. Everything else is content: a `<tool_call>` or `<think>` inside
/// reasoning stays reasoning, and delimiters after it stay content text. The
/// template writes `</think>` and the answer or tool call without separating
/// newlines.
pub struct Qwen4ReasoningParser {
    inner: DelimitedReasoningParser,
}

impl Qwen4ReasoningParser {
    /// Create a Qwen4 parser backed by the shared delimited state machine.
    pub fn new(tokenizer: DynTokenizer) -> Result<Self> {
        Ok(Self {
            inner: DelimitedReasoningParserBuilder::new(tokenizer, "<think>", "</think>")
                .with_reasoning_only_at_body_start()
                .build()?,
        })
    }

    pub fn create(ctx: ReasoningParserContext) -> Result<Box<dyn ReasoningParser>> {
        Ok(Box::new(Self::new(ctx.tokenizer)?))
    }
}

impl ReasoningParser for Qwen4ReasoningParser {
    fn initialize(&mut self, prompt_token_ids: &[u32]) -> Result<()> {
        self.inner.initialize(prompt_token_ids)
    }

    fn preserve_special_tokens(&self) -> bool {
        self.inner.preserve_special_tokens()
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

    use vllm_tokenizer::test_utils::{TestTokenizer, decode_chunks, decode_ids};
    use vllm_tokenizer::{DecodedText, Tokenizer as _};
    use xgrammar_structural_tag::ToolChoice;
    use xgrammar_structural_tag::format::Format;

    use super::Qwen4ReasoningParser;
    use crate::output_grammar::OutputGrammarContext;
    use crate::reasoning::tests::{THINK_END_ID, THINK_START_ID, content_str, reasoning_str};
    use crate::reasoning::{ReasoningDelta, ReasoningParser};

    /// The Qwen4 tokenizer has `<tool_call>` as a special token.
    fn tokenizer() -> Arc<TestTokenizer> {
        Arc::new(
            TestTokenizer::new()
                .with_regular_token("<think>", THINK_START_ID)
                .with_regular_token("</think>", THINK_END_ID)
                .with_special_token("<tool_call>", 300),
        )
    }

    /// A parser after the prompt `prompt`, such as `<think>` with thinking on.
    fn parser(tokenizer: &Arc<TestTokenizer>, prompt: &[u32]) -> Qwen4ReasoningParser {
        let mut parser = Qwen4ReasoningParser::new(tokenizer.clone()).unwrap();
        parser.initialize(prompt).unwrap();
        parser
    }

    /// Stream `chunks` after `prompt` and return the whole reasoning and
    /// content.
    fn stream(prompt: &[u32], chunks: &[&str]) -> (String, String) {
        let tokenizer = tokenizer();
        let mut parser = parser(&tokenizer, prompt);
        let mut deltas: Vec<ReasoningDelta> = decode_chunks(tokenizer.as_ref(), chunks)
            .into_iter()
            .map(|chunk| parser.push(chunk).unwrap())
            .collect();
        deltas.push(parser.finish().unwrap());
        let join = |text: fn(&ReasoningDelta) -> Option<&str>| {
            deltas.iter().filter_map(text).collect::<String>()
        };
        (join(reasoning_str), join(content_str))
    }

    fn pair(reasoning: &str, content: &str) -> (String, String) {
        (reasoning.to_string(), content.to_string())
    }

    #[test]
    fn tool_call_inside_reasoning_stays_reasoning() {
        assert_eq!(
            stream(
                &[THINK_START_ID],
                &["reason<tool_call>\n<function=f>", "</think>answer"]
            ),
            pair("reason<tool_call>\n<function=f>", "answer")
        );
    }

    #[test]
    fn unclosed_reasoning_stays_reasoning() {
        assert_eq!(
            stream(&[THINK_START_ID], &["reason<tool_", "call>call"]),
            pair("reason<tool_call>call", "")
        );
    }

    #[test]
    fn start_token_inside_reasoning_stays_reasoning() {
        assert_eq!(
            stream(&[THINK_START_ID], &["a<think>b</think>c"]),
            pair("a<think>b", "c")
        );
    }

    #[test]
    fn delimiters_after_reasoning_stay_content() {
        assert_eq!(
            stream(&[THINK_START_ID], &["r</think>a", "</think>b<think>c"]),
            pair("r", "a</think>b<think>c")
        );
        // Thinking off: the prompt closed reasoning.
        assert_eq!(
            stream(
                &[THINK_START_ID, THINK_END_ID],
                &["</think>a<think>b</think>c"]
            ),
            pair("", "</think>a<think>b</think>c")
        );
    }

    #[test]
    fn reasoning_opens_only_at_body_start() {
        assert_eq!(stream(&[], &["<think>r</think>a"]), pair("r", "a"));
        assert_eq!(
            stream(&[], &["a", "<think>r</think>b"]),
            pair("", "a<think>r</think>b")
        );
    }

    #[test]
    fn ordinary_delimiter_spellings_stay_text() {
        let tokenizer = tokenizer();
        let mut parser = parser(&tokenizer, &[THINK_START_ID]);

        let mut ids = tokenizer.encode_ordinary("a</think>b").unwrap();
        ids.push(THINK_END_ID);
        ids.extend(tokenizer.encode_ordinary("c").unwrap());
        let delta: DecodedText = decode_ids(tokenizer.as_ref(), &ids);
        let delta = parser.push(delta).unwrap();
        assert_eq!(reasoning_str(&delta), Some("a</think>b"));
        assert_eq!(content_str(&delta), Some("c"));
    }

    #[test]
    fn special_delimiters_are_preserved_in_decoding() {
        let special = Arc::new(
            TestTokenizer::new()
                .with_special_token("<think>", THINK_START_ID)
                .with_special_token("</think>", THINK_END_ID),
        );
        assert!(parser(&special, &[]).preserve_special_tokens());
        assert!(!parser(&tokenizer(), &[]).preserve_special_tokens());
    }

    #[test]
    fn output_grammar_reasoning_body_excludes_only_the_end_token() {
        let tokenizer = tokenizer();
        let tool_choice = ToolChoice::required();
        let ctx = OutputGrammarContext {
            tools: &[],
            tool_choice: &tool_choice,
            tool_strict_level: Default::default(),
            parallel_tool_calls: true,
            answer: None,
            commentary: None,
        };
        let visible = Format::const_string("visible");

        let reasoning = parser(&tokenizer, &[THINK_START_ID]);
        assert_eq!(
            reasoning.wrap_visible_format(&ctx, &visible).unwrap(),
            Some(Format::sequence(vec![
                Format::sequence(vec![
                    Format::any_tokens_excluding(&["</think>"]),
                    Format::token("</think>"),
                ]),
                visible.clone(),
            ]))
        );
        let closed = parser(&tokenizer, &[THINK_START_ID, THINK_END_ID]);
        assert_eq!(
            closed.wrap_visible_format(&ctx, &visible).unwrap(),
            Some(visible)
        );
    }
}
