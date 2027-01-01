// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use serde_json::{Map, Value};
use vllm_tokenizer::DecodedText;
use xgrammar_structural_tag::Model;
use xgrammar_structural_tag::format::Format;

use super::parameters::ToolSchemas;
use super::qwen_coder::{Qwen3CoderToolParser, QwenCoderConfig};
use super::{Result, StructuralTagBuilder, ToolParser, ToolParserContext, ToolParserOutput};
use crate::output_grammar::{self, OutputGrammarContext};

const QWEN4_CONFIG: QwenCoderConfig = QwenCoderConfig {
    parser_name: "Qwen4",
    tool_call_start: "<tool_call>",
    // The template writes content and the first call without a separator, and
    // the checkpoint parser keeps the content verbatim.
    first_tool_call_framing: "",
    next_tool_call_framing: "",
    tool_call_end: "</tool_call>",
    trim_parameter_newlines: true,
    structural_tag_builder: Some(&Model::Qwen3Coder),
    drop_text_after_calls: true,
    convert_arguments: decode_arguments,
};

/// Tool parser for Qwen4, following the checkpoint's serving detector
/// (`qwen4_detector.py`) on Qwen Coder's XML grammar.
///
/// Content ends at the first `<tool_call>`: text between and after calls is
/// dropped, as the checkpoint's `parse_assistant_response_ids` reads only calls
/// there. Parameter values decode with the detector's rules (see
/// [`decode_value`]) rather than the family's schema conversion.
pub struct Qwen4ToolParser {
    inner: Qwen3CoderToolParser,
}

impl Qwen4ToolParser {
    pub fn create(ctx: ToolParserContext<'_>) -> Result<Box<dyn ToolParser>> {
        Ok(Box::new(Self {
            inner: Qwen3CoderToolParser::with_config(
                ctx.tools,
                QWEN4_CONFIG,
                ctx.tokenizer.as_ref(),
            ),
        }))
    }
}

impl ToolParser for Qwen4ToolParser {
    fn preserve_special_tokens(&self) -> bool {
        self.inner.preserve_special_tokens()
    }

    fn structural_tag_builder(&self) -> Option<&dyn StructuralTagBuilder> {
        self.inner.structural_tag_builder()
    }

    fn build_call_format(
        &self,
        ctx: &OutputGrammarContext<'_>,
    ) -> output_grammar::Result<Option<Format>> {
        self.inner.build_call_format(ctx)
    }

    fn parse_into(&mut self, chunk: DecodedText, output: &mut ToolParserOutput) -> Result<()> {
        self.inner.parse_into(chunk, output)
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        self.inner.finish()
    }

    fn reset(&mut self) -> DecodedText {
        self.inner.reset()
    }
}

/// Decode each raw parameter value with its declared schema.
fn decode_arguments(
    schemas: &ToolSchemas,
    function_name: &str,
    params: Vec<(String, String)>,
) -> Map<String, Value> {
    params
        .into_iter()
        .map(|(name, raw)| {
            let value = decode_value(schemas.property_schema(function_name, &name), raw);
            (name, value)
        })
        .collect()
}

/// A parameter type as the detector's `_schema_type` infers it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SchemaType {
    String,
    Integer,
    Number,
    Boolean,
    Object,
    Array,
    Null,
    /// A type name the detector does not decode by, which it treats like no
    /// type.
    Other,
}

impl SchemaType {
    /// The type spelled `name`, ignoring case.
    fn named(name: &str) -> Self {
        match name.to_lowercase().as_str() {
            "string" => Self::String,
            "integer" => Self::Integer,
            "number" => Self::Number,
            "boolean" => Self::Boolean,
            "object" => Self::Object,
            "array" => Self::Array,
            "null" => Self::Null,
            _ => Self::Other,
        }
    }

    /// Infer the type of `schema` as `_schema_type` does: from `type`, the
    /// first non-null `anyOf` / `oneOf` branch, `properties`, `items`, or the
    /// `enum` values. `$ref` is not resolved.
    fn of(schema: &Value) -> Option<Self> {
        let schema = schema.as_object()?;
        match schema.get("type") {
            Some(Value::String(name)) => return Some(Self::named(name)),
            Some(Value::Array(names)) => {
                return Some(
                    names
                        .iter()
                        .find(|name| name.as_str() != Some("null"))
                        .map_or(Self::Null, |name| {
                            name.as_str().map_or(Self::Other, Self::named)
                        }),
                );
            }
            _ => {}
        }
        for union in ["anyOf", "oneOf"] {
            if let Some(Value::Array(choices)) = schema.get(union) {
                return choices.iter().filter_map(Self::of).find(|ty| *ty != Self::Null);
            }
        }
        if schema.contains_key("properties") {
            return Some(Self::Object);
        }
        if schema.contains_key("items") {
            return Some(Self::Array);
        }
        let values: Vec<&Value> = schema
            .get("enum")?
            .as_array()?
            .iter()
            .filter(|value| !value.is_null())
            .collect();
        let all = |pred: fn(&Value) -> bool| values.iter().all(|value| pred(value));
        if values.is_empty() {
            Some(Self::Null)
        } else if all(Value::is_string) {
            Some(Self::String)
        } else if all(Value::is_boolean) {
            Some(Self::Boolean)
        } else if all(|value| value.is_i64() || value.is_u64()) {
            Some(Self::Integer)
        } else if all(Value::is_number) {
            Some(Self::Number)
        } else {
            None
        }
    }
}

/// Decode one raw parameter value as the detector's `_decode_value` does.
///
/// A `string` parameter keeps the text verbatim. Any other value decodes as
/// JSON; the decoded value is kept when it has the declared type (a whole
/// number counts as an integer) or when no type is declared, and the raw text
/// is kept otherwise.
fn decode_value(schema: Option<&Value>, raw: String) -> Value {
    let ty = schema.and_then(SchemaType::of);
    if ty == Some(SchemaType::String) {
        return Value::String(raw);
    }
    let Ok(value) = serde_json::from_str::<Value>(&raw) else {
        return Value::String(raw);
    };
    let decoded = match ty {
        Some(SchemaType::Integer) => match &value {
            Value::Number(number) if number.is_i64() || number.is_u64() => Some(value),
            Value::Number(number) => number
                .as_f64()
                .filter(|number| {
                    number.fract() == 0.0 && *number >= i64::MIN as f64 && *number < i64::MAX as f64
                })
                .map(|number| Value::from(number as i64)),
            _ => None,
        },
        Some(SchemaType::Number) => value.is_number().then_some(value),
        Some(SchemaType::Boolean) => value.is_boolean().then_some(value),
        Some(SchemaType::Object) => value.is_object().then_some(value),
        Some(SchemaType::Array) => value.is_array().then_some(value),
        Some(SchemaType::Null) => value.is_null().then_some(value),
        Some(SchemaType::String | SchemaType::Other) | None => Some(value),
    };
    decoded.unwrap_or(Value::String(raw))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use serde_json::json;
    use vllm_tokenizer::Tokenizer as _;
    use vllm_tokenizer::test_utils::TestTokenizer;

    use super::*;
    use crate::tool::test_utils::{collect_attributed_stream, decode_ids, split_by_chars};
    use crate::tool::tests::assert_tool_framing_preserves_body_whitespace_with;
    use crate::tool::{Tool, ToolParserError};

    /// The Qwen4 tokenizer has the tool-call wrappers as special tokens.
    fn tokenizer() -> TestTokenizer {
        TestTokenizer::new()
            .with_special_token("<tool_call>", 300)
            .with_special_token("</tool_call>", 301)
    }

    fn tool(parameters: Value) -> Tool {
        Tool {
            name: "f".into(),
            description: None,
            strict: None,
            defer_loading: None,
            definition: None,
            parameters,
        }
    }

    fn call(name: &str, params: &[(&str, &str)]) -> String {
        let params: String = params
            .iter()
            .map(|(key, value)| format!("<parameter={key}>\n{value}\n</parameter>\n"))
            .collect();
        format!("<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>")
    }

    /// Parse `text` streamed in every chunk size, check that all splits agree,
    /// and return the result.
    fn parse(tools: &[Tool], text: &str) -> ToolParserOutput {
        let tokenizer = tokenizer();
        let create = || {
            Qwen4ToolParser::create(ToolParserContext {
                tools,
                tokenizer: Arc::new(tokenizer.clone()),
            })
            .unwrap()
        };
        let whole = collect_attributed_stream(create().as_mut(), &tokenizer, &[text]);
        for size in 1..=text.chars().count() {
            let chunks = split_by_chars(text, size);
            assert_eq!(
                collect_attributed_stream(create().as_mut(), &tokenizer, &chunks),
                whole,
                "chunk size {size}"
            );
        }
        whole
    }

    #[test]
    fn content_before_the_first_call_is_kept_verbatim() {
        assert_tool_framing_preserves_body_whitespace_with(
            Qwen4ToolParser::create,
            tokenizer(),
            "",
            "<tool_call>\n<function=get_weather>\n</function>\n</tool_call>",
        );
    }

    #[test]
    fn text_between_and_after_calls_is_dropped() {
        let first = call("f", &[("a", "1")]);
        let second = call("g", &[]);
        let output = parse(&[], &format!("Checking.\n\n{first}\nmid {second} after\n"));
        assert_eq!(output.normal_text(), "Checking.\n\n");
        let calls: Vec<_> = output
            .calls()
            .iter()
            .map(|call| (call.name.as_deref().unwrap(), call.arguments.as_str()))
            .collect();
        assert_eq!(calls, [("f", r#"{"a": 1}"#), ("g", "{}")]);
    }

    #[test]
    fn values_decode_with_the_detector_rules() {
        let tools = [tool(json!({"type": "object", "properties": {
            "s": {"type": "string"},
            "i": {"type": "integer"},
            "w": {"type": "INTEGER"},
            "n": {"type": "number"},
            "b": {"type": "boolean"},
            "o": {"properties": {}},
            "l": {"items": {}},
            "z": {"type": "null"},
            "u": {"type": ["null", "integer"]},
            "a": {"anyOf": [{"type": "null"}, {"type": "number"}]},
            "e": {"enum": [1, 2, null]},
            "x": {"description": "no type"},
        }}))];
        let params = [
            ("s", "3"),
            ("i", "3.0"),
            ("w", "x"),
            ("n", "true"),
            ("b", "1"),
            ("o", r#"{"k": [1]}"#),
            ("l", "{}"),
            ("z", "null"),
            ("u", "4.5"),
            ("a", "2.5"),
            ("e", "2"),
            ("x", "[true]"),
            ("unknown", "7"),
            ("text", "hello"),
        ];
        let output = parse(&tools, &call("f", &params));
        expect_test::expect![[r#"
            "{\"s\": \"3\", \"i\": 3, \"w\": \"x\", \"n\": \"true\", \"b\": \"1\", \"o\": {\"k\": [1]}, \"l\": \"{}\", \"z\": null, \"u\": \"4.5\", \"a\": 2.5, \"e\": 2, \"x\": [true], \"unknown\": 7, \"text\": \"hello\"}"
        "#]]
        .assert_debug_eq(&output.calls()[0].arguments);
    }

    #[test]
    fn unknown_tool_decodes_values_as_json() {
        let output = parse(&[], &call("missing", &[("n", "7"), ("s", "seven")]));
        assert_eq!(output.calls()[0].arguments, r#"{"n": 7, "s": "seven"}"#);
    }

    #[test]
    fn stream_cut_inside_a_call_is_incomplete() {
        let tokenizer = tokenizer();
        let mut parser = Qwen4ToolParser::create(ToolParserContext {
            tools: &[],
            tokenizer: Arc::new(tokenizer.clone()),
        })
        .unwrap();
        let ids = tokenizer.encode("Checking.<tool_call>\n<function=f>\n", false).unwrap();
        let mut output = ToolParserOutput::default();
        parser.parse_into(decode_ids(&tokenizer, &ids), &mut output).unwrap();
        assert_eq!(output.normal_text(), "Checking.");
        assert!(matches!(
            parser.finish(),
            Err(ToolParserError::IncompleteToolCall { parser: "Qwen4" })
        ));
    }

    #[test]
    fn special_wrappers_are_preserved_in_decoding() {
        let parser = Qwen4ToolParser::create(ToolParserContext {
            tools: &[],
            tokenizer: Arc::new(tokenizer()),
        })
        .unwrap();
        assert!(parser.preserve_special_tokens());
        assert!(parser.structural_tag_builder().is_some());
    }
}
