// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Tool namespaces on the Chat Completions API, as DeepSeek V4.1's encoder
//! defines them.
//!
//! A tool or tool call may name a namespace, either beside its function or
//! inside it. The model sees and calls such a tool by its qualified name
//! `namespace::name`, which is the tool's name everywhere in the request; a
//! response reports the namespace and the name inside it apart, as the
//! encoder's parser returns them.

use std::collections::HashMap;

use serde_json::Value;
use vllm_chat::ChatTool;

/// Separates a namespace from the name inside it.
const SEPARATOR: &str = "::";

/// The qualified name of `name` in `namespace`, validated as the encoder
/// validates it: a name already qualified must name the same namespace, and
/// neither part may contain the separator.
pub(super) fn qualify(name: &str, namespace: &str) -> Result<String, String> {
    let name = match name.split_once(SEPARATOR) {
        Some((prefix, _)) if prefix != namespace => {
            return Err(format!(
                "conflicting tool namespaces: {namespace} != {prefix}"
            ));
        }
        Some((_, name)) => name,
        None => name,
    };
    if name.contains(SEPARATOR) {
        return Err(format!("tool name must not contain '{SEPARATOR}': {name}"));
    }
    if namespace.contains(SEPARATOR) {
        return Err(format!(
            "tool namespace must not contain '{SEPARATOR}': {namespace}"
        ));
    }
    Ok(format!("{namespace}{SEPARATOR}{name}"))
}

/// The name of a tool's `namespace` value: the name itself, or the `name` of
/// a `{name, description}` object, whose description must be text.
pub(super) fn namespace_name(namespace: &Value) -> Result<&str, String> {
    match namespace {
        Value::String(name) => Ok(name),
        Value::Object(namespace) => {
            if !matches!(
                namespace.get("description"),
                None | Some(Value::Null | Value::String(_))
            ) {
                return Err("a tool namespace description must be a string".to_string());
            }
            match namespace.get("name") {
                Some(Value::String(name)) => Ok(name),
                _ => Err("a tool namespace object needs a string `name`".to_string()),
            }
        }
        _ => Err("a tool namespace must be a string or an object".to_string()),
    }
}

/// The namespaced tools of one request, by qualified name, to report their
/// calls.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ToolNamespaces {
    /// The byte length of the namespace of each qualified name.
    namespace_len: HashMap<String, usize>,
}

impl ToolNamespaces {
    /// Collect the namespaced tools among `tools`, as lowering declared them.
    pub(super) fn from_tools(tools: &[ChatTool]) -> Self {
        let namespace_len = tools
            .iter()
            .filter_map(|tool| {
                let namespace = tool.definition.as_ref()?.get("namespace")?;
                let namespace = namespace_name(namespace).ok()?;
                Some((tool.name.clone(), namespace.len()))
            })
            .collect();
        Self { namespace_len }
    }

    /// Split the name a call used into the tool's namespace and the name
    /// inside it; a tool outside any namespace keeps its name whole.
    pub(crate) fn split<'a>(&self, name: &'a str) -> (Option<&'a str>, &'a str) {
        match self.namespace_len.get(name) {
            Some(&len) => (Some(&name[..len]), &name[len + SEPARATOR.len()..]),
            None => (None, name),
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{namespace_name, qualify};

    #[test]
    fn qualifies_names_as_the_encoder_does() {
        assert_eq!(qualify("lookup", "search").unwrap(), "search::lookup");
        assert_eq!(
            qualify("search::lookup", "search").unwrap(),
            "search::lookup"
        );
        for (name, namespace) in [
            ("files::lookup", "search"),
            ("lookup::x", "search::y"),
            ("a::b::c", "a"),
            ("lookup", "a::b"),
        ] {
            assert!(qualify(name, namespace).is_err(), "{name} in {namespace}");
        }
    }

    #[test]
    fn reads_namespace_names_from_strings_and_objects() {
        assert_eq!(namespace_name(&json!("search")).unwrap(), "search");
        assert_eq!(
            namespace_name(&json!({"name": "search", "description": "d"})).unwrap(),
            "search"
        );
        assert!(namespace_name(&json!({"description": "d"})).is_err());
        assert!(namespace_name(&json!(1)).is_err());
    }
}
