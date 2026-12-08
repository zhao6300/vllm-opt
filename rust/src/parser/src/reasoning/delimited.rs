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
    implicit_end_tokens: Vec<String>,
    drop_stray_delimiters: bool,
    open_only_at_body_start: bool,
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
            implicit_end_tokens: Vec::new(),
            drop_stray_delimiters: false,
            open_only_at_body_start: false,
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

    /// End reasoning at any of `tokens` inside it: a tool call written
    /// without closing `</think>` first.
    ///
    /// The token stays at the head of the content, so the tool parser sees the
    /// whole call. The output grammar keeps the tokens out of the reasoning
    /// body, so a constrained stream closes reasoning with the end delimiter.
    pub(crate) fn with_implicit_end_tokens(mut self, tokens: Vec<MarkerToken>) -> Self {
        self.implicit_end = tokens.iter().map(Marker::token).collect();
        self.implicit_close = None;
        self.implicit_end_tokens = tokens.into_iter().map(|token| token.text).collect();
        self
    }

    /// Drop a start delimiter inside reasoning, and an end delimiter once
    /// reasoning is closed, which the model may repeat around the block.
    ///
    /// Before reasoning is known to be closed (a prompt without delimiters), an
    /// end delimiter stays content: it is the only trace of the boundary.
    pub(crate) fn with_stray_delimiters_dropped(mut self) -> Self {
        self.drop_stray_delimiters = true;
        self
    }

    /// Open reasoning only on a start delimiter that begins the assistant body,
    /// as a checkpoint parser that reads reasoning from the body's first token.
    ///
    /// Once the body has started, or the prompt closed reasoning, delimiters
    /// outside reasoning are text.
    pub(crate) fn with_reasoning_only_at_body_start(mut self) -> Self {
        self.open_only_at_body_start = true;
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
        let preserve_special_tokens = [start_token_id, end_token_id]
            .into_iter()
            .chain(
                self.implicit_end_tokens
                    .iter()
                    .filter_map(|token| self.tokenizer.token_to_id(token)),
            )
            .any(|id| self.tokenizer.is_special_id(id));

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
            implicit_end_tokens: self.implicit_end_tokens,
            drop_stray_delimiters: self.drop_stray_delimiters,
            open_only_at_body_start: self.open_only_at_body_start,
            held_opener: None,
            preserve_special_tokens,
            current_in_reasoning: false,
            prompt_closed_reasoning: false,
            reasoning_closed: false,
            body_started: false,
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
    /// Implicit end tokens the reasoning body of the output grammar excludes.
    implicit_end_tokens: Vec<String>,
    /// Drop a start delimiter inside reasoning, and an end delimiter once
    /// reasoning is closed.
    drop_stray_delimiters: bool,
    /// Open reasoning only on a start delimiter that begins the body.
    open_only_at_body_start: bool,
    /// The tokenizer marks a delimiter or an implicit end token special, so
    /// decoding must keep special tokens or the marker never reaches the parser.
    preserve_special_tokens: bool,

    // Mutable state.
    current_in_reasoning: bool,
    /// The prompt's last reasoning boundary is an end marker.
    prompt_closed_reasoning: bool,
    /// The prompt or the output has closed reasoning.
    reasoning_closed: bool,
    /// The output has produced body text or a delimiter.
    body_started: bool,
    buffer: DecodedText,
    pending_after: &'static str,
    /// Byte length of an implicit opener at the start of `buffer` whose block
    /// is held back until it is known to be reasoning or a tool call.
    held_opener: Option<usize>,
}

/// A marker at the head of the buffer.
enum Boundary {
    /// The delimiter that toggles the reasoning state.
    Delimiter,
    /// The other state's delimiter, dropped.
    Stray,
    /// An implicit end opener inside reasoning.
    Implicit,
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
        self.reasoning_closed = false;
        self.body_started = false;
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
            self.reasoning_closed = !in_reasoning;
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
    /// the only way out of reasoning, and the implicit end tokens, which would
    /// otherwise end reasoning where the grammar does not.
    fn reasoning_format(&self) -> Format {
        let mut elements = Vec::new();
        if !self.current_in_reasoning {
            if !self.before_start.is_empty() {
                elements.push(Format::const_string(self.before_start));
            }
            elements.push(Format::token(self.start.as_str()));
        }
        let mut excluded = vec![self.end.as_str()];
        excluded.extend(self.implicit_end_tokens.iter().map(String::as_str));
        elements.push(Format::any_tokens_excluding(&excluded));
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
                        self.reasoning_closed = true;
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

            if !self.current_in_reasoning
                && self.open_only_at_body_start
                && (self.reasoning_closed || self.body_started)
            {
                // No delimiter can open reasoning any more: the rest is body text.
                let body = self.buffer.drain_prefix(self.buffer.text.len());
                self.push_body(&mut delta, body);
                break;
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
            let stray = if !self.drop_stray_delimiters {
                None
            } else if self.current_in_reasoning {
                Some(&self.start)
            } else {
                self.reasoning_closed.then_some(&self.end)
            };
            // Implicit openers only matter inside reasoning; in content they
            // would hold back the tool call meant for the tool parser.
            let implicit: &[Marker] = if self.current_in_reasoning {
                &self.implicit_end
            } else {
                &[]
            };
            let boundary = match alt((framed_marker, marker)).parse_next(&mut input) {
                Ok(text) => Some((text.len(), Boundary::Delimiter)),
                // A delimiter may start here once more input arrives.
                Err(ErrMode::Incomplete(_)) => None,
                Err(_) => parse_any_marker(&mut input, stray.as_slice())
                    .ok()
                    .map(|text| (text.len(), Boundary::Stray))
                    .or_else(|| {
                        parse_any_marker(&mut input, implicit)
                            .ok()
                            .map(|text| (text.len(), Boundary::Implicit))
                    }),
            };
            let body_len = match boundary {
                Some((boundary_len, kind)) => {
                    // Zero-width tokens before the delimiter stay in the current state.
                    let body = self.buffer.drain_prefix(0);
                    self.push_body(&mut delta, body);
                    match kind {
                        Boundary::Delimiter => {
                            let _ = self.buffer.drain_prefix(boundary_len);
                            self.body_started = true;
                            self.reasoning_closed |= self.current_in_reasoning;
                            self.current_in_reasoning = !self.current_in_reasoning;
                            self.pending_after = if self.current_in_reasoning {
                                self.after_start
                            } else {
                                self.after_end
                            };
                        }
                        Boundary::Stray => {
                            let _ = self.buffer.drain_prefix(boundary_len);
                        }
                        // Hold the block until it is known to be a draft or a call.
                        Boundary::Implicit if self.implicit_close.is_some() => {
                            self.held_opener = Some(boundary_len);
                        }
                        // The opener stays in the buffer as the head of the content.
                        Boundary::Implicit => {
                            self.current_in_reasoning = false;
                            self.reasoning_closed = true;
                            self.pending_after = "";
                        }
                    }
                    continue;
                }
                // Body text runs up to the next delimiter that may start; the
                // rest is held back. Fails only on an empty input.
                None => {
                    let mut markers: Vec<&Marker> = vec![framed_marker, marker];
                    markers.extend(stray);
                    markers.extend(implicit);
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

    fn push_body(&mut self, delta: &mut ReasoningDelta, body: DecodedText) {
        self.body_started |= !body.text.is_empty();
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
