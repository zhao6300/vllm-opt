// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

mod structural_tag;

use vllm_tokenizer::DecodedText;
use winnow::ascii::multispace0 as ws0;
use winnow::combinator::{alt, preceded, seq, terminated};
use winnow::error::{ContextError, ErrMode};
use winnow::prelude::*;
use winnow::stream::Partial;
use winnow::token::{literal, rest, take_until};
use xgrammar_structural_tag::format::Format;

use super::parameters::ToolSchemas;
use super::utils::{
    MarkerScanState, parse_buffered_event, safe_text_len_mul, take_until_marker,
    take_until_marker_mul,
};
use super::{JsonStyle, OpenToolCall, Result, ToolParser, ToolParserError, ToolParserOutput};
use crate::output_grammar::{self, OutputGrammarContext};
use crate::tool::Tool;

/// Wire-level HY tool-call dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HyDialect {
    V3,
    V4,
}

impl HyDialect {
    fn separator(self) -> &'static str {
        match self {
            Self::V3 => "\n",
            Self::V4 => "",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::V3 => "HY3",
            Self::V4 => "HY4",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HyToolMarkers {
    tool_calls_start: String,
    tool_calls_end: String,
    tool_call_start: String,
    tool_call_end: String,
    tool_sep: Option<String>,
    arg_key_start: String,
    arg_key_end: String,
    arg_value_start: String,
    arg_value_end: String,
}

impl HyToolMarkers {
    pub(crate) fn new(suffix: &str, dialect: HyDialect) -> Self {
        Self {
            tool_calls_start: format!("<tool_calls{suffix}>"),
            tool_calls_end: format!("</tool_calls{suffix}>"),
            tool_call_start: format!("<tool_call{suffix}>"),
            tool_call_end: format!("</tool_call{suffix}>"),
            tool_sep: (dialect == HyDialect::V3).then(|| format!("<tool_sep{suffix}>")),
            arg_key_start: format!("<arg_key{suffix}>"),
            arg_key_end: format!("</arg_key{suffix}>"),
            arg_value_start: format!("<arg_value{suffix}>"),
            arg_value_end: format!("</arg_value{suffix}>"),
        }
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &str> {
        [
            Some(self.tool_calls_start.as_str()),
            Some(self.tool_calls_end.as_str()),
            Some(self.tool_call_start.as_str()),
            Some(self.tool_call_end.as_str()),
            self.tool_sep.as_deref(),
            Some(self.arg_key_start.as_str()),
            Some(self.arg_key_end.as_str()),
            Some(self.arg_value_start.as_str()),
            Some(self.arg_value_end.as_str()),
        ]
        .into_iter()
        .flatten()
    }
}

type HyInput<'i> = Partial<&'i str>;

#[derive(Debug)]
enum HyMode {
    Text,
    /// Between tool calls. A `bare` block began at a `<tool_call>` the model
    /// wrote without `<tool_calls>`, so no block end is expected.
    ToolBlock {
        bare: bool,
    },
    /// After `<tool_call>`, inside the function name.
    CallName {
        bare: bool,
        name_end_scan: MarkerScanState,
    },
    /// Inside a call whose name was emitted.
    ToolCall {
        bare: bool,
        call: OpenToolCall,
        body: CallBody,
    },
    Done,
}

/// Where the parser is inside a tool call.
#[derive(Debug)]
enum CallBody {
    /// Between arguments.
    Arguments,
    /// Inside the value of a string argument, which streams as it arrives.
    StringValue,
    /// Inside a value converted through the tool's schema once it closes.
    BufferedValue {
        key: String,
        value_end_scan: MarkerScanState,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum HyEvent {
    Text {
        len: usize,
    },
    ToolBlockStart,
    CallOpen {
        bare: bool,
    },
    CallName {
        name: String,
    },
    ArgumentStart {
        key: String,
    },
    /// The first `len` buffered bytes continue a streamed string value.
    ValueText {
        len: usize,
    },
    ValueEnd,
    BufferedValue {
        value: String,
    },
    CallEnd,
    /// A `<tool_calls>` or `</tool_calls>` between bare calls.
    SkippedMarker,
    ToolBlockEnd,
    IgnoredRest,
}

/// Tool parser for HY XML-style tool calls.
///
/// Example tool call content:
///
/// ```text
/// <tool_calls>
/// <tool_call>get_weather<tool_sep>
/// <arg_key>city</arg_key><arg_value>Beijing</arg_value>
/// </tool_call>
/// </tool_calls>
/// ```
///
/// As Python's HY4 parser does, the name is emitted once it ends, a string
/// argument streams as its value arrives, and any other argument is converted
/// through the tool's schema once its value closes. A `<tool_call>` the model
/// wrote without `<tool_calls>` still starts a call; such a block ends where no
/// further call follows, and the rest of the output is dropped.
///
/// HY marker tokens are added-vocabulary tokens rather than tokenizer special
/// tokens, so the default `preserve_special_tokens() == false` is sufficient.
pub(crate) struct HyToolParser {
    buffer: DecodedText,
    mode: HyMode,
    emitted_tool_count: usize,
    tool_parameters: ToolSchemas,
    dialect: HyDialect,
    markers: HyToolMarkers,
}

impl HyToolParser {
    /// Create a HY tool parser for one wire dialect.
    pub(crate) fn new(tools: &[Tool], suffix: &str, dialect: HyDialect) -> Self {
        Self {
            buffer: DecodedText::default(),
            mode: HyMode::Text,
            emitted_tool_count: 0,
            tool_parameters: ToolSchemas::from_tools(tools),
            dialect,
            markers: HyToolMarkers::new(suffix, dialect),
        }
    }

    /// Apply one parsed HY event to parser state and output.
    fn apply_event(&mut self, event: HyEvent, output: &mut ToolParserOutput) -> Result<()> {
        match event {
            HyEvent::Text { len } => output.push_text_prefix(&self.buffer, len),
            HyEvent::ToolBlockStart => self.mode = HyMode::ToolBlock { bare: false },
            HyEvent::CallOpen { bare } => {
                self.mode = HyMode::CallName {
                    bare,
                    name_end_scan: MarkerScanState::default(),
                };
            }
            HyEvent::CallName { name } => {
                let HyMode::CallName { bare, .. } = self.mode else {
                    return Err(parsing_failed!("HY call name outside a call"));
                };
                // The template renders JSON values with Python separators.
                let call = OpenToolCall::new(name, self.emitted_tool_count, JsonStyle::Spaced);
                self.emitted_tool_count += 1;
                self.mode = HyMode::ToolCall {
                    bare,
                    call,
                    body: CallBody::Arguments,
                };
            }
            HyEvent::ArgumentStart { key } => {
                let (call, body) = open_call(&mut self.mode)?;
                *body = if self.tool_parameters.is_verbatim_string(&call.name, &key) {
                    call.arguments.open_string(&key);
                    CallBody::StringValue
                } else {
                    CallBody::BufferedValue {
                        key,
                        value_end_scan: MarkerScanState::default(),
                    }
                };
            }
            HyEvent::ValueText { len } => {
                let (call, _) = open_call(&mut self.mode)?;
                call.arguments.push(&self.buffer.text[..len]);
            }
            HyEvent::ValueEnd => {
                let (call, body) = open_call(&mut self.mode)?;
                call.arguments.close();
                *body = CallBody::Arguments;
            }
            HyEvent::BufferedValue { value } => {
                let (call, body) = open_call(&mut self.mode)?;
                let CallBody::BufferedValue { key, .. } =
                    std::mem::replace(body, CallBody::Arguments)
                else {
                    return Err(parsing_failed!(
                        "HY buffered value outside a buffered argument"
                    ));
                };
                let value = self.tool_parameters.convert_param_with_schema(&call.name, &key, value);
                call.arguments.write_value(&key, &value);
            }
            HyEvent::CallEnd => {
                let HyMode::ToolCall { bare, call, .. } =
                    std::mem::replace(&mut self.mode, HyMode::Done)
                else {
                    return Err(parsing_failed!("HY call end outside a call"));
                };
                self.mode = HyMode::ToolBlock { bare };
                output.push_call(call.finish());
            }
            HyEvent::SkippedMarker => {}
            HyEvent::ToolBlockEnd | HyEvent::IgnoredRest => self.mode = HyMode::Done,
        }
        if let HyMode::ToolCall { call, .. } = &mut self.mode
            && let Some(delta) = call.take_delta()
        {
            output.push_call(delta);
        }
        Ok(())
    }
}

/// The open call and the position inside it, for an event inside a call.
fn open_call(mode: &mut HyMode) -> Result<(&mut OpenToolCall, &mut CallBody)> {
    match mode {
        HyMode::ToolCall { call, body, .. } => Ok((call, body)),
        _ => Err(parsing_failed!("HY argument event outside a call")),
    }
}

// No `create`: suffix discovery belongs to the unified HY parser so its
// reasoning and tool delimiters always use the same tokenizer-derived value.
impl ToolParser for HyToolParser {
    fn build_call_format(
        &self,
        ctx: &OutputGrammarContext<'_>,
    ) -> output_grammar::Result<Option<Format>> {
        structural_tag::call_format(&self.markers, self.dialect, ctx)
    }

    fn parse_into(&mut self, chunk: DecodedText, output: &mut ToolParserOutput) -> Result<()> {
        self.buffer.append(chunk);

        while let Some((event, consumed_len)) = parse_buffered_event(&self.buffer.text, |input| {
            parse_next_hy_event(input, &mut self.mode, &self.markers, self.dialect)
        })? {
            self.apply_event(event, output)?;
            self.buffer.discard_prefix(consumed_len);
        }

        Ok(())
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        let mut output = ToolParserOutput::default();
        match self.mode {
            HyMode::Text => output.push_text(self.buffer.take()),
            HyMode::ToolBlock { bare: true } | HyMode::Done => {}
            HyMode::ToolBlock { bare: false }
            | HyMode::CallName { .. }
            | HyMode::ToolCall { .. } => {
                return Err(ToolParserError::IncompleteToolCall {
                    parser: self.dialect.label(),
                });
            }
        }
        let _ = self.reset();
        Ok(output)
    }

    fn reset(&mut self) -> DecodedText {
        self.mode = HyMode::Text;
        self.emitted_tool_count = 0;
        std::mem::take(&mut self.buffer)
    }
}

/// Parse a HY event for the current parser mode.
fn parse_next_hy_event(
    input: &mut HyInput<'_>,
    mode: &mut HyMode,
    markers: &HyToolMarkers,
    dialect: HyDialect,
) -> ModalResult<HyEvent> {
    match mode {
        HyMode::Text => parse_text_event(input, markers),
        HyMode::ToolBlock { bare: false } => parse_tool_block_event(input, markers),
        HyMode::ToolBlock { bare: true } => parse_bare_tool_block_event(input, markers),
        HyMode::CallName { name_end_scan, .. } => {
            call_name_event(input, name_end_scan, markers, dialect)
        }
        HyMode::ToolCall { body, .. } => match body {
            CallBody::Arguments => parse_arguments_event(input, markers),
            CallBody::StringValue => string_value_event(input, markers),
            CallBody::BufferedValue { value_end_scan, .. } => {
                buffered_value_event(input, value_end_scan, markers)
            }
        },
        HyMode::Done => ignored_rest_event(input),
    }
}

/// Parse a text-mode HY event: a tool block start, a bare call start, or text.
fn parse_text_event(input: &mut HyInput<'_>, markers: &HyToolMarkers) -> ModalResult<HyEvent> {
    let starts = [
        markers.tool_calls_start.as_str(),
        markers.tool_call_start.as_str(),
    ];
    alt((
        literal(starts[0]).value(HyEvent::ToolBlockStart),
        literal(starts[1]).value(HyEvent::CallOpen { bare: true }),
        |input: &mut HyInput<'_>| {
            safe_text_len_mul(input, &starts).map(|len| HyEvent::Text { len })
        },
    ))
    .parse_next(input)
}

/// Parse one event between the calls of a HY tool block.
fn parse_tool_block_event(
    input: &mut HyInput<'_>,
    markers: &HyToolMarkers,
) -> ModalResult<HyEvent> {
    preceded(
        ws0,
        alt((
            literal(markers.tool_calls_end.as_str()).value(HyEvent::ToolBlockEnd),
            literal(markers.tool_call_start.as_str()).value(HyEvent::CallOpen { bare: false }),
        )),
    )
    .parse_next(input)
}

/// Parse one event after a bare call: another call, a stray block marker to
/// skip, or the ignored rest of the output.
fn parse_bare_tool_block_event(
    input: &mut HyInput<'_>,
    markers: &HyToolMarkers,
) -> ModalResult<HyEvent> {
    preceded(
        ws0,
        alt((
            literal(markers.tool_call_start.as_str()).value(HyEvent::CallOpen { bare: true }),
            literal(markers.tool_calls_start.as_str()).value(HyEvent::SkippedMarker),
            literal(markers.tool_calls_end.as_str()).value(HyEvent::SkippedMarker),
            rest.value(HyEvent::IgnoredRest),
        )),
    )
    .parse_next(input)
}

/// Parse a HY function name: HY3 ends it with `<tool_sep>`, which this
/// consumes; HY4 with the first argument or the call end, which it leaves.
fn call_name_event(
    input: &mut HyInput<'_>,
    name_end_scan: &mut MarkerScanState,
    markers: &HyToolMarkers,
    dialect: HyDialect,
) -> ModalResult<HyEvent> {
    let name = match dialect {
        HyDialect::V3 => {
            let tool_sep = markers.tool_sep.as_deref().expect("HY3 has a tool separator");
            terminated(
                take_until_marker(tool_sep, name_end_scan),
                literal(tool_sep),
            )
            .parse_next(input)?
        }
        HyDialect::V4 => {
            let ends = [
                markers.arg_key_start.as_str(),
                markers.tool_call_end.as_str(),
            ];
            take_until_marker_mul(&ends, name_end_scan).parse_next(input)?
        }
    };
    let name = name.trim();
    if name.is_empty() {
        return Err(ErrMode::Backtrack(ContextError::new()));
    }
    Ok(HyEvent::CallName {
        name: name.to_string(),
    })
}

/// Parse one event between arguments: the call end or an argument start.
fn parse_arguments_event(input: &mut HyInput<'_>, markers: &HyToolMarkers) -> ModalResult<HyEvent> {
    preceded(
        ws0,
        alt((
            literal(markers.tool_call_end.as_str()).value(HyEvent::CallEnd),
            |input: &mut HyInput<'_>| argument_start_event(input, markers),
        )),
    )
    .parse_next(input)
}

/// Parse an argument key through the start of its value.
fn argument_start_event(input: &mut HyInput<'_>, markers: &HyToolMarkers) -> ModalResult<HyEvent> {
    let (key,) = seq!(
        _: literal(markers.arg_key_start.as_str()),
        take_until(0.., markers.arg_key_end.as_str()),
        _: literal(markers.arg_key_end.as_str()),
        _: ws0,
        _: literal(markers.arg_value_start.as_str()),
    )
    .parse_next(input)?;

    // Argument names are exact schema keys, including surrounding whitespace.
    Ok(HyEvent::ArgumentStart {
        key: key.to_string(),
    })
}

/// Parse one event inside a streamed string value. The call end before the
/// value end makes the call malformed.
fn string_value_event(input: &mut HyInput<'_>, markers: &HyToolMarkers) -> ModalResult<HyEvent> {
    let ends = [
        markers.arg_value_end.as_str(),
        markers.tool_call_end.as_str(),
    ];
    alt((
        literal(ends[0]).value(HyEvent::ValueEnd),
        |input: &mut HyInput<'_>| {
            safe_text_len_mul(input, &ends).map(|len| HyEvent::ValueText { len })
        },
    ))
    .parse_next(input)
}

/// Parse a whole buffered value through its end.
fn buffered_value_event(
    input: &mut HyInput<'_>,
    value_end_scan: &mut MarkerScanState,
    markers: &HyToolMarkers,
) -> ModalResult<HyEvent> {
    let ends = [
        markers.arg_value_end.as_str(),
        markers.tool_call_end.as_str(),
    ];
    let value = terminated(
        take_until_marker_mul(&ends, value_end_scan),
        literal(ends[0]),
    )
    .parse_next(input)?;
    Ok(HyEvent::BufferedValue {
        value: value.to_string(),
    })
}

/// Parse ignored rest after the HY tool block ends.
fn ignored_rest_event(input: &mut HyInput<'_>) -> ModalResult<HyEvent> {
    rest.value(HyEvent::IgnoredRest).parse_next(input)
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use serde_json::{Value, json};
    use thiserror_ext::AsReport;

    use super::{HyDialect, HyToolParser, ToolParser};
    use crate::tool::test_utils::{collect_stream, split_by_chars, test_tools};
    use crate::tool::{Tool, ToolParserOutput, ToolParserTestExt as _};

    fn build_tool_call(function_name: &str, params: &[(&str, &str)]) -> String {
        let params = params
            .iter()
            .map(|(name, value)| format!("<arg_key>{name}</arg_key><arg_value>{value}</arg_value>"))
            .collect::<Vec<_>>()
            .join("\n");
        format!("<tool_call>{function_name}<tool_sep>{params}</tool_call>")
    }

    fn build_tool_calls(tool_calls: &[String]) -> String {
        format!("<tool_calls>\n{}\n</tool_calls>", tool_calls.join("\n"))
    }

    fn parsed_arguments(output: &ToolParserOutput, index: usize) -> Value {
        serde_json::from_str(&output.calls()[index].arguments).unwrap()
    }

    #[test]
    fn hy_v3_does_not_preserve_special_tokens() {
        let parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);

        assert!(!parser.preserve_special_tokens());
    }

    #[test]
    fn hy_v3_parse_complete_without_tool_call_keeps_text() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let output = parser.parse_complete("This is a plain response.").unwrap();

        assert_eq!(output.normal_text(), "This is a plain response.");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn hy_v3_parse_complete_extracts_zero_arg_inline_tool_call() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let output = parser
            .parse_complete(
                "<tool_calls><tool_call>get_current_date<tool_sep></tool_call></tool_calls>",
            )
            .unwrap();

        assert_eq!(output.normal_text(), "");
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_current_date"));
        assert_eq!(parsed_arguments(&output, 0), json!({}));
    }

    #[test]
    fn hy_v3_parse_complete_extracts_zero_arg_newline_tool_call() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let output = parser
            .parse_complete(
                "<tool_calls>\n<tool_call>get_current_date<tool_sep>\n</tool_call>\n</tool_calls>",
            )
            .unwrap();

        assert_eq!(output.calls()[0].name.as_deref(), Some("get_current_date"));
        assert_eq!(parsed_arguments(&output, 0), json!({}));
    }

    #[test]
    fn hy_v3_parse_complete_extracts_arguments_on_same_line() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let output = parser
            .parse_complete(
                "<tool_calls><tool_call>get_weather<tool_sep><arg_key>city</arg_key><arg_value>Beijing</arg_value><arg_key>date</arg_key><arg_value>2026-03-30</arg_value></tool_call></tool_calls>",
            )
            .unwrap();

        assert_eq!(
            parsed_arguments(&output, 0),
            json!({ "city": "Beijing", "date": "2026-03-30" })
        );
    }

    #[test]
    fn hy_v3_parse_complete_extracts_arguments_with_newlines() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let output = parser
            .parse_complete(&build_tool_calls(&[build_tool_call(
                "get_weather",
                &[("city", "Beijing"), ("date", "2026-03-30")],
            )]))
            .unwrap();

        assert_eq!(
            parsed_arguments(&output, 0),
            json!({ "city": "Beijing", "date": "2026-03-30" })
        );
    }

    #[test]
    fn hy_v3_parse_complete_preserves_prefix_and_ignores_trailing_text() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let output = parser
            .parse_complete(&format!(
                "Checking.{} trailing text",
                build_tool_calls(&[build_tool_call("get_current_date", &[])])
            ))
            .unwrap();

        assert_eq!(output.normal_text(), "Checking.");
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_current_date"));
    }

    #[test]
    fn hy_v3_parse_complete_extracts_multiple_tool_calls_in_one_block() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let output = parser
            .parse_complete(&build_tool_calls(&[
                build_tool_call(
                    "get_weather",
                    &[("city", "Beijing"), ("date", "2026-03-30")],
                ),
                build_tool_call(
                    "get_weather",
                    &[("city", "Hangzhou"), ("date", "2026-03-30")],
                ),
            ]))
            .unwrap();

        expect![[r#"
            ToolParserOutput {
                events: [
                    ToolCall(
                        ToolCallDelta {
                            tool_index: 0,
                            name: Some(
                                "get_weather",
                            ),
                            arguments: "{\"city\": \"Beijing\", \"date\": \"2026-03-30\"}",
                        },
                    ),
                    ToolCall(
                        ToolCallDelta {
                            tool_index: 1,
                            name: Some(
                                "get_weather",
                            ),
                            arguments: "{\"city\": \"Hangzhou\", \"date\": \"2026-03-30\"}",
                        },
                    ),
                ],
            }
        "#]]
        .assert_debug_eq(&output);
    }

    #[test]
    fn hy_v3_parse_complete_converts_schema_types() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let output = parser
            .parse_complete(&build_tool_calls(&[build_tool_call(
                "convert",
                &[
                    ("whole", "5.3"),
                    ("flag", "true"),
                    ("payload", r#"{"k":1}"#),
                    ("items", "[1,2]"),
                ],
            )]))
            .unwrap();

        assert_eq!(
            parsed_arguments(&output, 0),
            json!({
                "whole": 5.3,
                "flag": true,
                "payload": { "k": 1 },
                "items": [1, 2]
            })
        );
    }

    #[test]
    fn hy_v4_parse_complete_converts_undeclared_keys_by_additional_properties() {
        let tools = [Tool {
            name: "tally".to_string(),
            description: None,
            parameters: json!({
                "type": "object",
                "additionalProperties": { "type": "integer" }
            }),
            strict: None,
            defer_loading: None,
            definition: None,
        }];
        let output = HyToolParser::new(&tools, "", HyDialect::V4)
            .parse_complete(
                "<tool_calls><tool_call>tally<arg_key>b-c</arg_key><arg_value>2</arg_value></tool_call></tool_calls>",
            )
            .unwrap();

        assert_eq!(parsed_arguments(&output, 0), json!({ "b-c": 2 }));
    }

    #[test]
    fn hy_v3_streaming_without_tool_call_emits_text_incrementally() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let mut output = ToolParserOutput::default();

        output.append(parser.parse_chunk("This is ").unwrap());
        output.append(parser.parse_chunk("a plain ").unwrap());
        output.append(parser.parse_chunk("response.").unwrap());
        output.append(parser.finish().unwrap());

        assert_eq!(output.normal_text(), "This is a plain response.");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn hy_v3_streaming_extracts_zero_arg_tool_call() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let chunks = [
            "<tool_calls>",
            "\n<tool_call>",
            "get_current_date",
            "<tool_sep>",
            "\n</tool_call>",
            "\n</tool_calls>",
        ];

        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_current_date"));
        assert_eq!(parsed_arguments(&output, 0), json!({}));
    }

    #[test]
    fn hy_v3_streaming_extracts_arguments() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let chunks = [
            "<tool_calls>",
            "\n<tool_call>",
            "get_weather",
            "<tool_sep>",
            "\n<arg_key>city</arg_key>",
            "\n<arg_value>Beijing</arg_value>",
            "\n<arg_key>date</arg_key>",
            "\n<arg_value>2026-03-30</arg_value>",
            "\n</tool_call>",
            "\n</tool_calls>",
        ];

        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            parsed_arguments(&output, 0),
            json!({ "city": "Beijing", "date": "2026-03-30" })
        );
    }

    #[test]
    fn hy_v3_streaming_preserves_prefix_text() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let chunks = [
            "Checking.",
            "<tool_calls>",
            "\n<tool_call>",
            "get_current_date",
            "<tool_sep>",
            "\n</tool_call>",
            "\n</tool_calls>",
        ];

        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(output.normal_text(), "Checking.");
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_current_date"));
    }

    #[test]
    fn hy_v3_streaming_extracts_multiple_tool_calls_in_one_block() {
        let input = build_tool_calls(&[
            build_tool_call(
                "get_weather",
                &[("city", "Beijing"), ("date", "2026-03-30")],
            ),
            build_tool_call(
                "get_weather",
                &[("city", "Hangzhou"), ("date", "2026-03-30")],
            ),
        ]);
        let chunks = split_by_chars(&input, 9);
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);

        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(output.calls().len(), 2);
        assert_eq!(parsed_arguments(&output, 0)["city"], json!("Beijing"));
        assert_eq!(parsed_arguments(&output, 1)["city"], json!("Hangzhou"));
    }

    #[test]
    fn hy_v3_streaming_handles_start_marker_split_across_chunks() {
        let input = format!(
            "hello {}",
            build_tool_calls(&[build_tool_call("get_weather", &[("city", "Beijing")])])
        );
        let chunks = split_by_chars(&input, 5);
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);

        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(output.normal_text(), "hello ");
        assert_eq!(output.calls().len(), 1);
        assert_eq!(parsed_arguments(&output, 0), json!({ "city": "Beijing" }));
    }

    #[test]
    fn hy_v3_streaming_emits_the_name_and_string_value_before_the_call_ends() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let output = parser
            .parse_chunk(
                "<tool_calls><tool_call>get_weather<tool_sep><arg_key>city</arg_key><arg_value>Bei",
            )
            .unwrap()
            .coalesce();

        assert_eq!(output.normal_text(), "");
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(output.calls()[0].arguments, r#"{"city": "Bei"#);
    }

    /// A string value streams as it arrives; other values are written once
    /// their value closes, through the schema.
    #[test]
    fn hy_v4_streams_string_values_and_buffers_others() {
        let tools = [Tool {
            name: "write".to_string(),
            description: None,
            parameters: json!({
                "type": "object",
                "properties": {
                    "content": { "type": "string" },
                    "mode": { "type": "integer" }
                }
            }),
            strict: None,
            defer_loading: None,
            definition: None,
        }];
        let mut parser = HyToolParser::new(&tools, "", HyDialect::V4);
        let chunks = [
            "<tool_calls><tool_call>wri",
            "te<arg_key>content</arg_key><arg_value>a \"b\"",
            "\n</arg_val",
            "ue><arg_key>mode</arg_key><arg_value>6",
            "44</arg_value></tool_call></tool_calls>",
        ];
        let deltas = chunks
            .iter()
            .map(|chunk| {
                let calls = parser.parse_chunk(chunk).unwrap();
                calls
                    .calls()
                    .iter()
                    .map(|call| format!("{:?} {}", call.name, call.arguments))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        parser.finish().unwrap();

        expect![[r#"
            [
                [],
                [
                    "Some(\"write\") ",
                    "None {\"content\": \"",
                    "None a \\\"b\\\"",
                ],
                [
                    "None \\n",
                ],
                [
                    "None \"",
                ],
                [
                    "None , \"mode\": 644",
                    "None }",
                ],
            ]
        "#]]
        .assert_debug_eq(&deltas);
    }

    /// As Python, a call written without `<tool_calls>` is still a call, as
    /// are bare calls after it; the rest of the output is dropped.
    #[test]
    fn hy_v4_parses_calls_without_the_tool_block_envelope() {
        let input = "Let me check.<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>\n<tool_call>get_current_date</tool_call></tool_calls> trailing";
        let expected = [
            (Some("get_weather"), json!({ "city": "Paris" })),
            (Some("get_current_date"), json!({})),
        ];
        let complete = HyToolParser::new(&test_tools(), "", HyDialect::V4)
            .parse_complete(input)
            .unwrap();
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V4);
        let streamed = collect_stream(&mut parser, &split_by_chars(input, 3));
        for output in [complete, streamed] {
            assert_eq!(output.normal_text(), "Let me check.");
            let calls = (0..output.calls().len())
                .map(|index| {
                    (
                        output.calls()[index].name.as_deref(),
                        parsed_arguments(&output, index),
                    )
                })
                .collect::<Vec<_>>();
            assert_eq!(calls, expected);
        }
    }

    #[test]
    fn hy_v4_rejects_a_call_end_inside_a_value() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V4);
        let error = parser
            .parse_complete(
                "<tool_calls><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</tool_call></tool_calls>",
            )
            .unwrap_err();

        assert!(error.to_report_string().starts_with("tool parser parsing failed:"));
    }

    #[test]
    fn hy_v3_finish_fails_incomplete_tool_call() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        parser.parse_chunk("<tool_calls><tool_call>get_weather<tool_sep>").unwrap();

        let error = parser.finish().unwrap_err();

        expect!["incomplete HY3 tool call"].assert_eq(&error.to_report_string());
    }

    #[test]
    fn hy_v3_malformed_tool_call_fails_fast() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let error = parser
            .parse_complete(
                "<tool_calls><tool_call>get_weather<tool_sep><arg_key>city</arg_key><arg_value>Beijing</tool_call></tool_calls>",
            )
            .unwrap_err();

        assert!(error.to_report_string().starts_with("tool parser parsing failed:"));
    }

    #[test]
    fn hy_v4_parse_complete_extracts_compact_calls_with_and_without_arguments() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V4);
        let output = parser
            .parse_complete(
                "<tool_calls><tool_call>get_weather<arg_key>city</arg_key><arg_value>Beijing</arg_value><arg_key>date</arg_key><arg_value>2026-03-30</arg_value></tool_call><tool_call>get_current_date</tool_call></tool_calls>",
            )
            .unwrap();

        expect![[r#"
            ToolParserOutput {
                events: [
                    ToolCall(
                        ToolCallDelta {
                            tool_index: 0,
                            name: Some(
                                "get_weather",
                            ),
                            arguments: "{\"city\": \"Beijing\", \"date\": \"2026-03-30\"}",
                        },
                    ),
                    ToolCall(
                        ToolCallDelta {
                            tool_index: 1,
                            name: Some(
                                "get_current_date",
                            ),
                            arguments: "{}",
                        },
                    ),
                ],
            }
        "#]]
        .assert_debug_eq(&output);
    }

    #[test]
    fn hy_v4_streaming_handles_markers_split_across_chunks() {
        let input = "prefix<tool_calls><tool_call>get_weather<arg_key>city</arg_key><arg_value>上海</arg_value></tool_call><tool_call>get_current_date</tool_call></tool_calls>";
        let chunks = split_by_chars(input, 7);
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V4);

        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(output.normal_text(), "prefix");
        assert_eq!(output.calls().len(), 2);
        assert_eq!(parsed_arguments(&output, 0), json!({ "city": "上海" }));
        assert_eq!(output.calls()[1].name.as_deref(), Some("get_current_date"));
        assert_eq!(parsed_arguments(&output, 1), json!({}));
    }

    #[test]
    fn hy_v4_finish_reports_its_dialect_for_incomplete_calls() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V4);
        parser.parse_chunk("<tool_calls><tool_call>get_weather").unwrap();

        let error = parser.finish().unwrap_err();

        expect!["incomplete HY4 tool call"].assert_eq(&error.to_report_string());
    }

    #[test]
    fn hy_v4_malformed_argument_pair_fails_fast() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V4);
        let error = parser
            .parse_complete(
                "<tool_calls><tool_call>get_weather<arg_key>city</arg_key>Beijing</tool_call></tool_calls>",
            )
            .unwrap_err();

        assert!(error.to_report_string().starts_with("tool parser parsing failed:"));
    }

    #[test]
    fn whitespace_distinguishes_argument_names() {
        let tools = [Tool {
            name: "record".to_string(),
            description: None,
            parameters: json!({
                "type": "object",
                "properties": {
                    "count": { "type": "string" },
                    " count ": { "type": "integer" }
                }
            }),
            strict: None,
            defer_loading: None,
            definition: None,
        }];
        let cases = [
            (
                HyDialect::V3,
                "<tool_calls>\n<tool_call>record<tool_sep>\n<arg_key>count</arg_key><arg_value>2</arg_value>\n<arg_key> count </arg_key><arg_value>7</arg_value>\n</tool_call>\n</tool_calls>",
            ),
            (
                HyDialect::V4,
                "<tool_calls><tool_call>record<arg_key>count</arg_key><arg_value>2</arg_value><arg_key> count </arg_key><arg_value>7</arg_value></tool_call></tool_calls>",
            ),
        ];

        for (dialect, input) in cases {
            let expected = json!({ "count": "2", " count ": 7 });

            let output = HyToolParser::new(&tools, "", dialect).parse_complete(input).unwrap();
            assert_eq!(
                parsed_arguments(&output, 0),
                expected,
                "{dialect:?} complete"
            );

            let mut parser = HyToolParser::new(&tools, "", dialect);
            let output = collect_stream(&mut parser, &split_by_chars(input, 1));
            assert_eq!(
                parsed_arguments(&output, 0),
                expected,
                "{dialect:?} streaming"
            );
        }
    }
}
