// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_tokenizer::{DecodedText, DynTokenizer, Tokenizer};
use winnow::Parser;
use winnow::combinator::alt;
use winnow::error::ErrMode;
use winnow::stream::StreamIsPartial;
use xgrammar_structural_tag::format::Format;

use super::{ReasoningDelta, ReasoningError, Result};
use crate::utils::{
    Marker, MarkerStream, MarkerToken, Scan, attributed_with_markers, parse_any_marker,
    partial_prefix_len, safe_text_len_mul, scan_markers,
};

/// Build a delimited reasoning parser with fixed text at each boundary.
pub(crate) struct DelimitedReasoningParserBuilder {
    tokenizer: DynTokenizer,
    start_token: String,
    end_token: String,
    before_start: &'static str,
    after_start: &'static str,
    before_end: &'static str,
    after_end: &'static str,
    implicit_end: Vec<Marker>,
    implicit_close: Option<Vec<Marker>>,
}

impl DelimitedReasoningParserBuilder {
    /// Configure the tokenizer and reasoning delimiters.
    pub(crate) fn new(
        tokenizer: DynTokenizer,
        start_token: impl Into<String>,
        end_token: impl Into<String>,
    ) -> Self {
        Self {
            tokenizer,
            start_token: start_token.into(),
            end_token: end_token.into(),
            before_start: "",
            after_start: "",
            before_end: "",
            after_end: "",
            implicit_end: Vec::new(),
            implicit_close: None,
        }
    }

    /// Treat a block opened by one of `openers` inside reasoning as a
    /// candidate tool call written without closing `</think>` first.
    ///
    /// The model also drafts such blocks while it reasons, so the block is
    /// held back until it is decided: a later end delimiter, or text after one
    /// of `closers`, makes it reasoning; the end of the stream makes it
    /// content for the tool parser.
    pub(crate) fn with_implicit_end_markers(
        mut self,
        openers: Vec<Marker>,
        closers: Vec<Marker>,
    ) -> Self {
        self.implicit_end = openers;
        self.implicit_close = Some(closers);
        self
    }

    /// End reasoning at any of `openers` inside it: a tool call written
    /// without closing `</think>` first.
    ///
    /// The opener stays at the head of the content, so the tool parser sees
    /// the whole call.
    pub(crate) fn with_implicit_end_openers(mut self, openers: Vec<Marker>) -> Self {
        self.implicit_end = openers;
        self.implicit_close = None;
        self
    }

    /// Include a fixed prefix when it immediately precedes the start marker.
    pub(crate) fn with_before_start(mut self, before_start: &'static str) -> Self {
        self.before_start = before_start;
        self
    }

    /// Consume fixed text immediately after the start marker.
    pub(crate) fn with_after_start(mut self, after_start: &'static str) -> Self {
        self.after_start = after_start;
        self
    }

    /// Include a fixed prefix when it immediately precedes the end marker.
    pub(crate) fn with_before_end(mut self, before_end: &'static str) -> Self {
        self.before_end = before_end;
        self
    }

    /// Consume fixed text immediately after the end marker.
    pub(crate) fn with_after_end(mut self, after_end: &'static str) -> Self {
        self.after_end = after_end;
        self
    }

    /// Create one delimited parser state machine.
    pub(crate) fn build(self) -> Result<DelimitedReasoningParser> {
        let start_token_id = self.tokenizer.token_to_id(&self.start_token).ok_or_else(|| {
            ReasoningError::MissingToken {
                token: self.start_token.clone(),
            }
        })?;
        let end_token_id = self.tokenizer.token_to_id(&self.end_token).ok_or_else(|| {
            ReasoningError::MissingToken {
                token: self.end_token.clone(),
            }
        })?;

        let delimiter = |token: String, id: u32, before: &str| {
            let token = MarkerToken { text: token, id };
            (
                Marker::token(&token),
                Marker::text(before).then_token(&token),
            )
        };
        let (start, framed_start) = delimiter(self.start_token, start_token_id, self.before_start);
        let (end, framed_end) = delimiter(self.end_token, end_token_id, self.before_end);
        let preserve_special_tokens = self.tokenizer.is_special_id(start_token_id)
            || self.tokenizer.is_special_id(end_token_id);

        Ok(DelimitedReasoningParser {
            tokenizer: self.tokenizer,
            start,
            framed_start,
            end,
            framed_end,
            start_token_id,
            end_token_id,
            before_start: self.before_start,
            after_start: self.after_start,
            after_end: self.after_end,
            implicit_end: self.implicit_end,
            implicit_close: self.implicit_close,
            held_opener: None,
            preserve_special_tokens,
            current_in_reasoning: false,
            prompt_closed_reasoning: false,
            buffer: DecodedText::default(),
            pending_after: "",
        })
    }
}

/// Shared incremental state machine for tag-delimited reasoning protocols.
///
/// This helper is intentionally not a public parser type. Model-family parser
/// wrappers own one `DelimitedReasoningParser` internally and expose the
/// request-facing [`super::ReasoningParser`] trait.
///
/// The shared state machine stays generic by deriving its initial
/// `current_in_reasoning` state from the prompt token boundary instead of
/// hardcoding model-family conventions. That means families with the same
/// delimiters can often reuse this implementation even if their chat templates
/// prefill different prompts.
///
/// A delimiter counts only where its dedicated token produced it: the same
/// bytes spelled by ordinary tokens (the model quoting `</think>`) stay body
/// text, as in the Python parsers' streaming path. The parser therefore needs
/// attributed input; fed unattributed text, it never crosses a delimiter.
pub(crate) struct DelimitedReasoningParser {
    tokenizer: DynTokenizer,
    start: Marker,
    framed_start: Marker,
    end: Marker,
    framed_end: Marker,
    start_token_id: u32,
    end_token_id: u32,
    before_start: &'static str,
    after_start: &'static str,
    after_end: &'static str,
    /// Openers of a block that may be a tool call written inside reasoning.
    implicit_end: Vec<Marker>,
    /// Closers of that block, or `None` when the opener ends reasoning at once.
    implicit_close: Option<Vec<Marker>>,
    /// The tokenizer marks a delimiter special, so decoding must keep special
    /// tokens or the delimiter never reaches the parser.
    preserve_special_tokens: bool,

    // Mutable state.
    current_in_reasoning: bool,
    /// The prompt's last reasoning boundary is an end marker.
    prompt_closed_reasoning: bool,
    buffer: DecodedText,
    pending_after: &'static str,
    /// Byte length of an implicit opener at the start of `buffer` whose block
    /// is held back until it is known to be reasoning or a tool call.
    held_opener: Option<usize>,
}

/// What a held implicit block turned out to be.
enum Held {
    /// Undecided: keep holding.
    Wait,
    /// A draft inside reasoning: this many leading bytes are reasoning.
    Reasoning(usize),
    /// A tool call written without `</think>`: the whole buffer is content.
    Content,
}

impl DelimitedReasoningParser {
    /// Whether decoding must keep special tokens for the delimiters to arrive.
    pub(crate) fn preserve_special_tokens(&self) -> bool {
        self.preserve_special_tokens
    }

    /// Initialize the starting state and remaining framing from prompt tokens.
    pub(crate) fn initialize(&mut self, prompt_token_ids: &[u32]) -> Result<()> {
        self.buffer = DecodedText::default();
        self.current_in_reasoning = false;
        self.prompt_closed_reasoning = false;
        self.pending_after = "";
        self.held_opener = None;
        if let Some((index, in_reasoning)) = last_reasoning_boundary_position(
            prompt_token_ids,
            self.start_token_id,
            self.end_token_id,
            self.tokenizer.as_ref(),
        ) {
            self.current_in_reasoning = in_reasoning;
            self.prompt_closed_reasoning = !in_reasoning;
            self.pending_after = if in_reasoning {
                self.after_start
            } else {
                self.after_end
            };
            if !self.pending_after.is_empty() && index + 1 < prompt_token_ids.len() {
                let tail = self.tokenizer.decode(&prompt_token_ids[index + 1..], false)?;
                self.pending_after = self.pending_after.strip_prefix(&tail).unwrap_or("");
            }
        }
        Ok(())
    }

    /// Return whether the parser is currently inside a reasoning section.
    pub(crate) fn in_reasoning(&self) -> bool {
        self.current_in_reasoning
    }

    /// The end delimiter, guarded by its token.
    pub(crate) fn end_marker(&self) -> &Marker {
        &self.end
    }

    /// Wrap visible output from the initialized reasoning and framing state.
    pub(crate) fn wrap_visible_format(&self, visible: &Format) -> Format {
        // A prompt that closed reasoning (e.g. thinking disabled in the chat
        // template) leaves only its unconsumed separator before visible output,
        // as Python constrains it from the first generated token.
        if self.prompt_closed_reasoning {
            if self.pending_after.is_empty() {
                return visible.clone();
            }
            return Format::sequence(vec![
                Format::const_string(self.pending_after),
                visible.clone(),
            ]);
        }

        Format::sequence(vec![self.reasoning_format(), visible.clone()])
    }

    /// The reasoning block before visible output, matched by marker tokens as
    /// the parser matches it.
    ///
    /// The parser opens reasoning only on the start token and leaves it only on
    /// the end token, so a delimiter spelled by ordinary tokens never opens or
    /// closes reasoning. The body excludes the end token, which is therefore
    /// the only way out of reasoning.
    fn reasoning_format(&self) -> Format {
        let mut elements = Vec::new();
        if !self.current_in_reasoning {
            if !self.before_start.is_empty() {
                elements.push(Format::const_string(self.before_start));
            }
            elements.push(Format::token(self.start.as_str()));
        }
        elements.push(Format::any_tokens_excluding(&[self.end.as_str()]));
        elements.push(Format::token(self.end.as_str()));
        if !self.after_end.is_empty() {
            elements.push(Format::const_string(self.after_end));
        }

        let reasoning = Format::sequence(elements);
        if self.current_in_reasoning {
            reasoning
        } else {
            Format::optional(reasoning)
        }
    }

    /// Parse one decoded text delta and return its reasoning/content split.
    pub(crate) fn push(&mut self, delta: DecodedText) -> ReasoningDelta {
        self.buffer.append(delta);
        self.parse_buffer(false)
    }

    /// Flush partial framing and delimiters as body text at end of stream.
    pub(crate) fn finish(&mut self) -> ReasoningDelta {
        if self.current_in_reasoning && self.held_opener.is_none() {
            self.drop_trailing_partial();
        }
        self.parse_buffer(true)
    }

    /// Drop a trailing proper prefix of an implicit end marker.
    ///
    /// A stream cut inside a tool-call opener (`max_tokens`, a stop string)
    /// would otherwise surface the fragment as reasoning.
    fn drop_trailing_partial(&mut self) {
        let mut drop = 0;
        for marker in &self.implicit_end {
            drop = drop.max(partial_prefix_len(&self.buffer.text, marker.as_str()));
        }
        if drop > 0 {
            let keep = self.buffer.text.len() - drop;
            let body = self.buffer.drain_prefix(keep);
            let _ = self.buffer.take();
            self.buffer = body;
        }
    }

    /// Reasoning and content pieces keep the attributions of the tokens that
    /// produced them; delimiter marker spans are drained and dropped, keeping
    /// marker tokens out of any count.
    fn parse_buffer(&mut self, finishing: bool) -> ReasoningDelta {
        let mut delta = ReasoningDelta::default();
        loop {
            if let Some(opener_len) = self.held_opener {
                match self.resolve_held(opener_len, finishing) {
                    Held::Wait => break,
                    Held::Reasoning(len) => {
                        self.held_opener = None;
                        let body = self.buffer.drain_prefix(len);
                        delta.push_reasoning(body);
                    }
                    Held::Content => {
                        self.held_opener = None;
                        self.current_in_reasoning = false;
                        let body = self.buffer.drain_prefix(self.buffer.text.len());
                        delta.push_content(body);
                    }
                }
                continue;
            }
            if !self.pending_after.is_empty() {
                if self.buffer.text.starts_with(self.pending_after) {
                    let _ = self.buffer.drain_prefix(self.pending_after.len());
                } else if !finishing && self.pending_after.starts_with(&self.buffer.text) {
                    break;
                }
                // A mismatch preserves the candidate as body text.
                self.pending_after = "";
            }

            let (marker, framed_marker) = if self.current_in_reasoning {
                (&self.end, &self.framed_end)
            } else {
                (&self.start, &self.framed_start)
            };
            let mut input = attributed_with_markers(&self.buffer, &());
            if finishing {
                // Partial delimiters at the end of the stream are body text.
                let _ = input.complete();
            }
            let boundary = if self.current_in_reasoning {
                match alt((framed_marker, marker)).parse_next(&mut input) {
                    Ok(text) => Some((text.len(), false)),
                    // A delimiter may start here once more input arrives.
                    Err(ErrMode::Incomplete(_)) => None,
                    Err(_) => parse_any_marker(&mut input, &self.implicit_end)
                        .ok()
                        .map(|text| (text.len(), true)),
                }
            } else {
                alt((framed_marker, marker))
                    .parse_next(&mut input)
                    .ok()
                    .map(|text| (text.len(), false))
            };
            let body_len = match boundary {
                Some((boundary_len, implicit)) => {
                    // Zero-width tokens before the delimiter stay in the current state.
                    let body = self.buffer.drain_prefix(0);
                    self.push_body(&mut delta, body);
                    if implicit && self.implicit_close.is_some() {
                        // Hold the block until it is known to be a draft or a call.
                        self.held_opener = Some(boundary_len);
                    } else if implicit {
                        // The opener stays in the buffer as the head of the content.
                        self.current_in_reasoning = false;
                        self.pending_after = "";
                    } else {
                        let _ = self.buffer.drain_prefix(boundary_len);
                        self.current_in_reasoning = !self.current_in_reasoning;
                        self.pending_after = if self.current_in_reasoning {
                            self.after_start
                        } else {
                            self.after_end
                        };
                    }
                    continue;
                }
                // Body text runs up to the next delimiter that may start; the
                // rest is held back. Fails only on an empty input.
                None => {
                    let mut markers: Vec<&Marker> = vec![framed_marker, marker];
                    // Implicit openers only matter inside reasoning; in content
                    // they would hold back the tool call meant for the tool parser.
                    if self.current_in_reasoning {
                        markers.extend(self.implicit_end.iter());
                    }
                    safe_text_len_mul(&mut input, &markers).ok()
                }
            };
            let body = self.buffer.drain_prefix(body_len.unwrap_or(0));
            self.push_body(&mut delta, body);
            if body_len.is_none() {
                break;
            }
        }
        delta
    }

    /// Decide a held implicit block that starts the buffer.
    ///
    /// The end delimiter after the opener means the block was drafted inside
    /// reasoning. So does text after a closer, because a tool call ends the
    /// turn. Otherwise the block is held, and at the end of the stream it is
    /// a tool call written without `</think>`.
    fn resolve_held(&self, opener_len: usize, finishing: bool) -> Held {
        let mut input = attributed_with_markers(&self.buffer, &());
        if finishing {
            let _ = input.complete();
        }
        let start = input.offset();
        let mut markers: Vec<&Marker> = vec![&self.framed_end, &self.end];
        let delimiters = markers.len();
        markers.extend(self.implicit_close.iter().flatten());
        let undecided = if finishing { Held::Content } else { Held::Wait };
        match scan_markers(&input, &markers, start + opener_len) {
            Ok(Scan::Found { at, index }) if index < delimiters => Held::Reasoning(at - start),
            Ok(Scan::Found { at, index }) => {
                let close_end = at - start + markers[index].as_str().len();
                if self.buffer.text[close_end..].trim().is_empty() {
                    undecided
                } else {
                    Held::Reasoning(close_end)
                }
            }
            _ => undecided,
        }
    }

    fn push_body(&self, delta: &mut ReasoningDelta, body: DecodedText) {
        if self.current_in_reasoning {
            delta.push_reasoning(body);
        } else {
            delta.push_content(body);
        }
    }
}

/// Determine the reasoning state implied by the last prompt boundary, if any.
pub(crate) fn last_reasoning_boundary(
    prompt_token_ids: &[u32],
    start_token_id: u32,
    end_token_id: u32,
    tokenizer: &dyn Tokenizer,
) -> Option<bool> {
    last_reasoning_boundary_position(prompt_token_ids, start_token_id, end_token_id, tokenizer)
        .map(|(_, in_reasoning)| in_reasoning)
}

fn last_reasoning_boundary_position(
    prompt_token_ids: &[u32],
    start_token_id: u32,
    end_token_id: u32,
    tokenizer: &dyn Tokenizer,
) -> Option<(usize, bool)> {
    for (index, &token_id) in prompt_token_ids.iter().enumerate().rev() {
        if token_id == start_token_id {
            return Some((index, true));
        }
        if token_id == end_token_id {
            return Some((index, false));
        }
        if tokenizer.is_special_id(token_id) {
            return None;
        }
    }

    None
}
