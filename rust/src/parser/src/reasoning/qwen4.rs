// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_tokenizer::{DecodedText, DynTokenizer};
use xgrammar_structural_tag::format::Format;

use crate::output_grammar::{self, OutputGrammarContext};
use crate::utils::{Marker, MarkerToken};

use super::{
    DelimitedReasoningParser, DelimitedReasoningParserBuilder, ReasoningDelta, ReasoningParser,
    Result,
};

const TOOL_CALL_START: &str = "<tool_call>";

/// Reasoning parser for Qwen4, following the Python frontend's Qwen4 parser.
///
/// It uses bare `<think>...</think>` delimiters. A `<tool_call>` inside
/// reasoning ends it, because the model may start a call without closing
/// `</think>` first. Like the tool parser, it takes the wrapper from its token
/// when the tokenizer has one, so the model quoting the format stays reasoning.
pub struct Qwen4ReasoningParser {
    inner: DelimitedReasoningParser,
}

impl Qwen4ReasoningParser {
    /// Create a Qwen4 parser backed by the shared delimited state machine.
    pub fn new(tokenizer: DynTokenizer) -> Result<Self> {
        let tool_call = match tokenizer.token_to_id(TOOL_CALL_START) {
            Some(id) => Marker::token(&MarkerToken {
                text: TOOL_CALL_START.to_string(),
                id,
            }),
            None => Marker::text(TOOL_CALL_START),
        };
        Ok(Self {
            inner: DelimitedReasoningParserBuilder::new(tokenizer, "<think>", "</think>")
                .with_implicit_end_openers(vec![tool_call])
                .build()?,
        })
    }
}

impl ReasoningParser for Qwen4ReasoningParser {
    fn create(tokenizer: DynTokenizer) -> Result<Box<dyn ReasoningParser>>
    where
        Self: Sized + 'static,
    {
        Ok(Box::new(Self::new(tokenizer)?))
    }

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

    use vllm_tokenizer::Tokenizer as _;
    use vllm_tokenizer::test_utils::{TestTokenizer, decode_chunks, decode_ids};

    use super::Qwen4ReasoningParser;
    use crate::reasoning::ReasoningParser;
    use crate::reasoning::tests::{THINK_START_ID, content_str, fake_tokenizer, reasoning_str};
    use crate::tool::test_utils::test_tools;
    use crate::tool::{Qwen3CoderToolParser, ToolParser, ToolParserEvent, ToolParserOutput};

    const TOOL_CALL_ID: u32 = 300;

    fn tokenizer() -> TestTokenizer {
        fake_tokenizer().with_special_token("<tool_call>", TOOL_CALL_ID)
    }

    /// A parser in reasoning, as after a prompt ending in `<think>`.
    fn reasoning_parser(tokenizer: &Arc<TestTokenizer>) -> Qwen4ReasoningParser {
        let mut parser = Qwen4ReasoningParser::new(tokenizer.clone()).unwrap();
        parser.initialize(&[THINK_START_ID]).unwrap();
        parser
    }

    #[test]
    fn tool_call_token_ends_reasoning_and_heads_the_content() {
        let tokenizer = Arc::new(tokenizer());
        let mut parser = reasoning_parser(&tokenizer);

        let [chunk] = decode_chunks(tokenizer.as_ref(), &["reason\n\n<tool_call>call"])
            .try_into()
            .unwrap();
        let delta = parser.push(chunk).unwrap();
        assert_eq!(reasoning_str(&delta), Some("reason\n\n"));
        assert_eq!(content_str(&delta), Some("<tool_call>call"));
    }

    #[test]
    fn tool_call_without_closing_think_reaches_the_tool_parser() {
        let tokenizer = Arc::new(tokenizer());
        let mut reasoning = reasoning_parser(&tokenizer);
        let mut tools = Qwen3CoderToolParser::create(&test_tools(), tokenizer.clone()).unwrap();

        let text = "Let me check.\n\n<tool_call>\n<function=get_weather>\n\
                    <parameter=location>\nParis\n</parameter>\n</function>\n</tool_call>";
        let [chunk] = decode_chunks(tokenizer.as_ref(), &[text]).try_into().unwrap();
        let delta = reasoning.push(chunk).unwrap();
        assert_eq!(reasoning_str(&delta), Some("Let me check.\n\n"));

        let mut output = ToolParserOutput::default();
        tools.parse_into(delta.content.unwrap(), &mut output).unwrap();
        let calls: Vec<_> = output
            .events
            .iter()
            .filter_map(|event| match event {
                ToolParserEvent::ToolCall(call) => Some((call.name.as_deref(), &call.arguments)),
                ToolParserEvent::Text(_) => None,
            })
            .collect();
        assert_eq!(
            calls,
            [(Some("get_weather"), &r#"{"location": "Paris"}"#.to_string())]
        );
    }

    #[test]
    fn tool_call_token_split_across_chunks_ends_reasoning() {
        let tokenizer = Arc::new(tokenizer());
        let mut parser = reasoning_parser(&tokenizer);

        let [head, rest] = decode_chunks(tokenizer.as_ref(), &["reason<tool_", "call>call"])
            .try_into()
            .unwrap();
        let delta = parser.push(head).unwrap();
        assert_eq!(reasoning_str(&delta), Some("reason"));
        assert_eq!(content_str(&delta), None);
        let delta = parser.push(rest).unwrap();
        assert_eq!(reasoning_str(&delta), None);
        assert_eq!(content_str(&delta), Some("<tool_call>call"));
    }

    #[test]
    fn content_after_the_tool_call_stays_content() {
        let tokenizer = Arc::new(tokenizer());
        let mut parser = reasoning_parser(&tokenizer);

        let [head, rest] = decode_chunks(tokenizer.as_ref(), &["reason<tool_call>a", "b"])
            .try_into()
            .unwrap();
        let _ = parser.push(head).unwrap();
        let delta = parser.push(rest).unwrap();
        assert_eq!(reasoning_str(&delta), None);
        assert_eq!(content_str(&delta), Some("b"));
    }

    #[test]
    fn ordinary_tool_call_spelling_stays_reasoning() {
        let tokenizer = Arc::new(tokenizer());
        let mut parser = reasoning_parser(&tokenizer);

        let ids = tokenizer.encode_ordinary("quote <tool_call> then").unwrap();
        let delta = parser.push(decode_ids(tokenizer.as_ref(), &ids)).unwrap();
        assert_eq!(reasoning_str(&delta), Some("quote <tool_call> then"));
        assert_eq!(content_str(&delta), None);
    }

    #[test]
    fn closed_reasoning_keeps_the_tool_call_as_content() {
        let tokenizer = Arc::new(tokenizer());
        let mut parser = reasoning_parser(&tokenizer);

        let [chunk] = decode_chunks(tokenizer.as_ref(), &["reason</think>\n\n<tool_call>call"])
            .try_into()
            .unwrap();
        let delta = parser.push(chunk).unwrap();
        assert_eq!(reasoning_str(&delta), Some("reason"));
        assert_eq!(content_str(&delta), Some("\n\n<tool_call>call"));
    }

    #[test]
    fn stream_cut_inside_the_tool_call_token_drops_the_fragment() {
        let tokenizer = Arc::new(tokenizer());
        let mut parser = reasoning_parser(&tokenizer);

        // The stream ends inside a `<tool_call>` token that output holdback split.
        let [head, _] = decode_chunks(tokenizer.as_ref(), &["reason<tool_", "call>"])
            .try_into()
            .unwrap();
        let delta = parser.push(head).unwrap();
        assert_eq!(reasoning_str(&delta), Some("reason"));
        assert!(parser.finish().unwrap().is_empty());
    }
}
