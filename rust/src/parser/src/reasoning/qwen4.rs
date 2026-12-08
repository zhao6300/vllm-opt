// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_tokenizer::{DecodedText, DynTokenizer};
use xgrammar_structural_tag::format::Format;

use super::qwen3::qwen_reasoning_builder;
use super::{DelimitedReasoningParser, ReasoningDelta, ReasoningParser, Result};
use crate::output_grammar::{self, OutputGrammarContext};

/// Reasoning parser for Qwen4, following the Python frontend's Qwen4 parser.
///
/// It shares the Qwen3 grammar (see [`qwen_reasoning_builder`]) with bare
/// delimiters: Qwen4's template writes `</think>` and the answer or tool call
/// without separating newlines.
pub struct Qwen4ReasoningParser {
    inner: DelimitedReasoningParser,
}

impl Qwen4ReasoningParser {
    /// Create a Qwen4 parser backed by the shared delimited state machine.
    pub fn new(tokenizer: DynTokenizer) -> Result<Self> {
        Ok(Self {
            inner: qwen_reasoning_builder(tokenizer).build()?,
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

    use vllm_tokenizer::test_utils::{TestTokenizer, decode_chunks, decode_ids};
    use vllm_tokenizer::{DecodedText, Tokenizer as _};
    use xgrammar_structural_tag::ToolChoice;
    use xgrammar_structural_tag::format::Format;

    use super::Qwen4ReasoningParser;
    use crate::output_grammar::OutputGrammarContext;
    use crate::reasoning::tests::{
        THINK_END_ID, THINK_START_ID, content_str, fake_tokenizer, reasoning_str,
    };
    use crate::reasoning::{ReasoningDelta, ReasoningParser};
    use crate::tool::test_utils::test_tools;
    use crate::tool::{Qwen3CoderToolParser, ToolParser, ToolParserEvent, ToolParserOutput};

    const TOOL_CALL_ID: u32 = 300;

    fn tokenizer() -> TestTokenizer {
        fake_tokenizer().with_special_token("<tool_call>", TOOL_CALL_ID)
    }

    /// A parser after the prompt `prompt`, such as `<think>` with thinking on.
    fn parser(tokenizer: &Arc<TestTokenizer>, prompt: &[u32]) -> Qwen4ReasoningParser {
        let mut parser = Qwen4ReasoningParser::new(tokenizer.clone()).unwrap();
        parser.initialize(prompt).unwrap();
        parser
    }

    fn decode<const N: usize>(tokenizer: &TestTokenizer, chunks: [&str; N]) -> [DecodedText; N] {
        decode_chunks(tokenizer, &chunks).try_into().unwrap()
    }

    /// Stream `chunks` and return the whole reasoning and content.
    fn stream<const N: usize>(
        tokenizer: &Arc<TestTokenizer>,
        prompt: &[u32],
        chunks: [&str; N],
    ) -> (String, String) {
        let mut parser = parser(tokenizer, prompt);
        let mut deltas: Vec<ReasoningDelta> = decode(tokenizer, chunks)
            .into_iter()
            .map(|chunk| parser.push(chunk).unwrap())
            .collect();
        deltas.push(parser.finish().unwrap());
        let join = |text: fn(&ReasoningDelta) -> Option<&str>| {
            deltas.iter().filter_map(text).collect::<String>()
        };
        (join(reasoning_str), join(content_str))
    }

    #[test]
    fn tool_call_token_ends_reasoning_and_heads_the_content() {
        let tokenizer = Arc::new(tokenizer());
        let mut parser = parser(&tokenizer, &[THINK_START_ID]);

        let [chunk] = decode(&tokenizer, ["reason\n\n<tool_call>call"]);
        let delta = parser.push(chunk).unwrap();
        assert_eq!(reasoning_str(&delta), Some("reason\n\n"));
        assert_eq!(content_str(&delta), Some("<tool_call>call"));
    }

    #[test]
    fn tool_call_token_split_across_chunks_ends_reasoning() {
        let tokenizer = Arc::new(tokenizer());
        let mut parser = parser(&tokenizer, &[THINK_START_ID]);

        let [head, rest] = decode(&tokenizer, ["reason<tool_", "call>call"]);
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
        assert_eq!(
            stream(&tokenizer, &[THINK_START_ID], ["reason<tool_call>a", "b"]),
            ("reason".to_string(), "<tool_call>ab".to_string())
        );
    }

    #[test]
    fn ordinary_tool_call_spelling_stays_reasoning() {
        let tokenizer = Arc::new(tokenizer());
        let mut parser = parser(&tokenizer, &[THINK_START_ID]);

        let ids = tokenizer.encode_ordinary("quote <tool_call> then").unwrap();
        let delta = parser.push(decode_ids(tokenizer.as_ref(), &ids)).unwrap();
        assert_eq!(reasoning_str(&delta), Some("quote <tool_call> then"));
        assert_eq!(content_str(&delta), None);
    }

    #[test]
    fn tokenizer_without_the_tool_call_token_ends_reasoning_only_at_think_end() {
        let tokenizer = Arc::new(fake_tokenizer());
        assert_eq!(
            stream(
                &tokenizer,
                &[THINK_START_ID],
                ["reason<tool_call>a</think>b"]
            ),
            ("reason<tool_call>a".to_string(), "b".to_string())
        );
    }

    #[test]
    fn closed_reasoning_keeps_the_tool_call_as_content() {
        let tokenizer = Arc::new(tokenizer());
        assert_eq!(
            stream(
                &tokenizer,
                &[THINK_START_ID],
                ["reason</think><tool_call>call"]
            ),
            ("reason".to_string(), "<tool_call>call".to_string())
        );
    }

    #[test]
    fn stray_delimiters_around_reasoning_are_dropped() {
        let tokenizer = Arc::new(tokenizer());
        // A start token repeated inside reasoning, and an end token repeated
        // after it, as with thinking on and off.
        assert_eq!(
            stream(
                &tokenizer,
                &[THINK_START_ID],
                ["<think>reason</think>an", "</think>swer"]
            ),
            ("reason".to_string(), "answer".to_string())
        );
        assert_eq!(
            stream(
                &tokenizer,
                &[THINK_START_ID, THINK_END_ID],
                ["</think>answer"]
            ),
            (String::new(), "answer".to_string())
        );
    }

    #[test]
    fn ordinary_delimiter_spellings_stay_text() {
        let tokenizer = Arc::new(tokenizer());
        let mut parser = parser(&tokenizer, &[THINK_START_ID]);

        let mut ids = tokenizer.encode_ordinary("a<think>b").unwrap();
        ids.push(THINK_END_ID);
        ids.extend(tokenizer.encode_ordinary("c</think>d").unwrap());
        let delta = parser.push(decode_ids(tokenizer.as_ref(), &ids)).unwrap();
        assert_eq!(reasoning_str(&delta), Some("a<think>b"));
        assert_eq!(content_str(&delta), Some("c</think>d"));
    }

    #[test]
    fn stream_cut_inside_the_tool_call_token_drops_the_fragment() {
        let tokenizer = Arc::new(tokenizer());
        let mut parser = parser(&tokenizer, &[THINK_START_ID]);

        // The stream ends inside a `<tool_call>` token that output holdback split.
        let [head, _] = decode(&tokenizer, ["reason<tool_", "call>"]);
        let delta = parser.push(head).unwrap();
        assert_eq!(reasoning_str(&delta), Some("reason"));
        assert!(parser.finish().unwrap().is_empty());
    }

    #[test]
    fn tool_call_without_closing_think_reaches_the_tool_parser() {
        let tokenizer = Arc::new(tokenizer());
        let mut reasoning = parser(&tokenizer, &[THINK_START_ID]);
        let mut tools = Qwen3CoderToolParser::create(&test_tools(), tokenizer.clone()).unwrap();

        let text = "Let me check.<tool_call>\n<function=get_weather>\n\
                    <parameter=location>\nParis\n</parameter>\n</function>\n</tool_call>";
        let [chunk] = decode(&tokenizer, [text]);
        let delta = reasoning.push(chunk).unwrap();
        assert_eq!(reasoning_str(&delta), Some("Let me check."));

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
    fn special_tool_call_token_is_preserved_in_decoding() {
        // Only the implicit end token is special here.
        let tokenizer = Arc::new(tokenizer());
        assert!(parser(&tokenizer, &[]).preserve_special_tokens());
        assert!(!parser(&Arc::new(fake_tokenizer()), &[]).preserve_special_tokens());
    }

    #[test]
    fn output_grammar_closes_reasoning_before_a_tool_call() {
        let tokenizer = Arc::new(tokenizer());
        let tool_choice = ToolChoice::required();
        let ctx = OutputGrammarContext {
            tools: &[],
            tool_choice: &tool_choice,
            tool_strict_level: Default::default(),
            parallel_tool_calls: true,
            answer: None,
        };
        let visible = Format::const_string("visible");
        let body = Format::any_tokens_excluding(&["</think>", "<tool_call>"]);

        let reasoning = parser(&tokenizer, &[THINK_START_ID]);
        assert_eq!(
            reasoning.wrap_visible_format(&ctx, &visible).unwrap(),
            Some(Format::sequence(vec![
                Format::sequence(vec![body.clone(), Format::token("</think>")]),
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
