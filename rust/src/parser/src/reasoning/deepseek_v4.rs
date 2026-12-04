// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Reasoning parsers for the DeepSeek V4 family.
//!
//! V4 and V4.1 use bare `<think>`/`</think>` delimiters like V3, but the model
//! may start a tool-call block without closing `</think>` first. The wrapper
//! opener ends reasoning and passes through as content, matching the Python
//! parser's `(REASONING, TOOL_START)` transition. An orphan invoke (no
//! wrapper) stays reasoning: the model also drafts calls inside `<think>`, and
//! the two are indistinguishable.

use vllm_tokenizer::{DecodedText, DynTokenizer, Tokenizer};
use xgrammar_structural_tag::format::Format;

use super::{
    DelimitedReasoningParser, DelimitedReasoningParserBuilder, ReasoningDelta, ReasoningParser,
    Result,
};
use crate::output_grammar::{self, OutputGrammarContext};
use crate::utils::{Marker, SpecialToken};

const DSML: &str = "｜DSML｜";

/// Resolve the wrapper openers `<｜DSML｜{name}>` against the tokenizer.
fn wrapper_markers(tokenizer: &dyn Tokenizer, names: &[&str]) -> Vec<Marker> {
    let dsml = tokenizer.token_to_id(DSML).map(|id| SpecialToken {
        text: DSML.to_string(),
        id,
    });
    names
        .iter()
        .map(|name| {
            let spelling = format!("<{DSML}{name}>");
            match &dsml {
                Some(dsml) => {
                    let (before, after) = spelling
                        .split_once(DSML)
                        .expect("every DSML marker contains `｜DSML｜`");
                    Marker::text(before).then_special(dsml).then_text(after)
                }
                None => Marker::text(spelling),
            }
        })
        .collect()
}

macro_rules! deepseek_dsml_reasoning_parser {
    ($parser:ident, $doc:literal, [$($name:literal),* $(,)?]) => {
        #[doc = $doc]
        pub struct $parser {
            inner: DelimitedReasoningParser,
        }

        impl $parser {
            /// Create the parser for one request stream.
            pub fn new(tokenizer: DynTokenizer) -> Result<Self> {
                let markers = wrapper_markers(tokenizer.as_ref(), &[$($name),*]);
                Ok(Self {
                    inner: DelimitedReasoningParserBuilder::new(
                        tokenizer, "<think>", "</think>",
                    )
                    .with_implicit_end_markers(markers)
                    .build()?,
                })
            }
        }

        impl ReasoningParser for $parser {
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
    };
}

deepseek_dsml_reasoning_parser!(
    DeepSeekV4ReasoningParser,
    "Reasoning parser for DeepSeek V4.",
    ["tool_calls", "toolcalls", "tool"]
);

deepseek_dsml_reasoning_parser!(
    DeepSeekV41ReasoningParser,
    "Reasoning parser for DeepSeek V4.1.",
    [
        " calls",
        " tool_calls",
        "tool_calls",
        " toolcalls",
        "toolcalls",
        " tool",
        "tool",
        " function_calls",
        "function_calls",
        "calls",
    ]
);
