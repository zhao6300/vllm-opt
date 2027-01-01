// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! `custom` (free-form text) tools of a Responses request.
//!
//! Mirrors the Python frontend (`responses/utils.py`, `tool_parsers/utils.py`):
//! the model sees a custom tool as a function with one string `input`
//! parameter, and a call is reported as a `custom_tool_call` item whose
//! `input` is that parameter. Grammar-format custom tools are rejected.

use serde_json::{Value, json};
use vllm_chat::ChatTool;

use super::types::CustomTool;
use crate::error::{ApiError, bail_invalid_request};

const INPUT_KEY: &str = "input";

/// Shim function the model sees for a custom tool.
pub(super) fn custom_tool_as_chat_tool(tool: &CustomTool) -> Result<ChatTool, ApiError> {
    if tool
        .format
        .as_ref()
        .and_then(|format| format.get("type"))
        .and_then(Value::as_str)
        == Some("grammar")
    {
        bail_invalid_request!(
            param = "tools",
            "Custom tools with a grammar format are not supported; only free-form text custom \
             tools are accepted."
        );
    }
    Ok(ChatTool {
        name: tool.name.clone(),
        description: tool.description.clone(),
        parameters: json!({
            "type": "object",
            "properties": {
                INPUT_KEY: {
                    "type": "string",
                    "description": "The freeform text payload for this tool.",
                }
            },
            "required": [INPUT_KEY],
            "additionalProperties": false,
        }),
        strict: None,
        defer_loading: None,
        definition: None,
    })
}

/// Arguments JSON of a shim call carrying `payload`.
pub(super) fn encode_input(payload: &str) -> String {
    json!({ INPUT_KEY: payload }).to_string()
}

fn payload_of(parsed: &Value) -> Option<&str> {
    parsed.get(INPUT_KEY)?.as_str()
}

/// Payload of a completed shim call; arguments that are not the shim object
/// pass through as bare text.
pub(super) fn decode_input(arguments: &str) -> String {
    match serde_json::from_str::<Value>(arguments) {
        Ok(parsed) => payload_of(&parsed).map_or_else(|| arguments.to_string(), str::to_string),
        Err(_) => arguments.to_string(),
    }
}

/// Incremental decoder of the payload of partial shim arguments, so that
/// streamed `custom_tool_call_input` deltas stay a prefix of the final input.
///
/// Port of Python's `extend_custom_tool_input_prefix`: only the newly
/// received tail is decoded, up to the last complete escape sequence, holding
/// back a high surrogate so that a pair is never split.
///
/// Deviation: Python falls back to `partial_json_parser` when the arguments
/// do not start with the canonical `{"input": "` head. This port instead
/// stops streaming then, and the exact payload is emitted at the end of the
/// call. A payload that closes is decoded exactly here, so no fallback is
/// needed for it.
#[derive(Debug, Default)]
pub(super) struct InputPrefixDecoder {
    payload: String,
    /// Byte offset into the arguments of the first undecoded byte; 0 before
    /// the payload head has been seen.
    end: usize,
    gave_up: bool,
}

/// Heads of canonical shim arguments, with and without a space after the
/// colon (Python's `json.dumps` and compact serializers differ).
const HEADS: [&str; 2] = ["{\"input\": \"", "{\"input\":\""];

impl InputPrefixDecoder {
    /// Decode the payload prefix of `arguments`, the accumulated arguments so
    /// far. Returns the new payload when it grew.
    pub(super) fn advance(&mut self, arguments: &str) -> Option<&str> {
        if self.gave_up {
            return None;
        }
        if self.end == 0 {
            match HEADS.iter().find(|head| arguments.starts_with(**head)) {
                Some(head) => self.end = head.len(),
                None if HEADS.iter().any(|head| head.starts_with(arguments)) => return None,
                None => {
                    self.gave_up = true;
                    return None;
                }
            }
        }
        let tail = arguments[self.end..].trim_end();
        let bytes = tail.as_bytes();
        let (mut i, mut cut, mut high_end, mut closed) = (0usize, 0usize, None::<usize>, false);
        while i < bytes.len() {
            if bytes[i] == b'\\' {
                if bytes.get(i + 1) == Some(&b'u') {
                    if let Some(hex) = bytes.get(i + 2..i + 6)
                        && hex.len() == 4
                        && is_high_surrogate_hex(hex)
                    {
                        high_end = Some(i + 6);
                    }
                    i += 6;
                } else {
                    i += 2;
                }
                if i > bytes.len() {
                    break;
                }
            } else if bytes[i] == b'"' {
                // The payload string closed: everything before it is final.
                closed = true;
                break;
            } else {
                i += tail[i..].chars().next().map_or(1, char::len_utf8);
            }
            cut = i;
        }
        if !closed && Some(cut) == high_end {
            cut -= 6;
        }
        let Ok(chunk) = serde_json::from_str::<String>(&format!("\"{}\"", &tail[..cut])) else {
            // The payload string closed, or holds an escape this decoder
            // cannot represent: only a full decode is exact from here.
            self.gave_up = true;
            return None;
        };
        // A closed payload is complete, so later arguments add nothing.
        self.gave_up = closed;
        if chunk.is_empty() {
            return None;
        }
        self.payload.push_str(&chunk);
        self.end += cut;
        Some(&self.payload)
    }
}

fn is_high_surrogate_hex(hex: &[u8]) -> bool {
    let lower: Vec<u8> = hex.to_ascii_lowercase();
    lower.as_slice() >= b"d800".as_slice() && lower.as_slice() <= b"dbff".as_slice()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feed `arguments` in `step`-byte pieces (on char boundaries) and join
    /// the payload growth.
    fn stream(arguments: &str, step: usize) -> String {
        let mut decoder = InputPrefixDecoder::default();
        let mut streamed = String::new();
        let mut end = 0;
        while end < arguments.len() {
            end = (end + step).min(arguments.len());
            while !arguments.is_char_boundary(end) {
                end += 1;
            }
            if let Some(payload) = decoder.advance(&arguments[..end]) {
                assert!(
                    payload.starts_with(&streamed),
                    "{payload:?} !~ {streamed:?}"
                );
                streamed = payload.to_string();
            }
        }
        streamed
    }

    #[test]
    fn encode_decode_roundtrip() {
        let payload = "line1\n\"quoted\" \\ é 😀";
        assert_eq!(decode_input(&encode_input(payload)), payload);
        assert_eq!(decode_input("bare text"), "bare text");
        assert_eq!(decode_input("{\"other\": 1}"), "{\"other\": 1}");
    }

    #[test]
    fn streamed_payload_equals_final_payload_at_every_split() {
        let payload = "say \"hi\"\n\tà 😀 end";
        let arguments = encode_input(payload);
        for step in 1..12 {
            assert_eq!(stream(&arguments, step), payload, "step {step}");
        }
    }

    #[test]
    fn python_style_head_is_accepted() {
        let arguments = "{\"input\": \"abc\"}";
        assert_eq!(stream(arguments, 3), "abc");
    }

    #[test]
    fn surrogate_pair_is_not_split() {
        // U+1F600 is \ud83d\ude00 when escaped.
        let arguments = "{\"input\":\"a\\ud83d\\ude00b\"}";
        let mut decoder = InputPrefixDecoder::default();
        let cut = arguments.find("\\ude00").unwrap();
        assert_eq!(decoder.advance(&arguments[..cut]), Some("a"));
        assert_eq!(decoder.advance(&arguments[..cut + 6]), Some("a😀"));
    }

    #[test]
    fn non_shim_arguments_stop_streaming() {
        let mut decoder = InputPrefixDecoder::default();
        assert_eq!(decoder.advance("not json"), None);
        assert_eq!(decoder.advance("not json at all"), None);
    }
}
