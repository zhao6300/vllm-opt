// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::header::AUTHORIZATION;
use axum::http::{HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use serde_json::json;

use crate::state::{ApiKeyHash, AppState, hash_api_key};
use crate::utils::Json;

const GUARDED_PREFIXES: &[&str] = &["/v1", "/v2", "/inference"];

/// Routes of the Anthropic Messages API, whose 401 uses Anthropic's error
/// shape.
const ANTHROPIC_PREFIX: &str = "/v1/messages";

/// The Anthropic API key header.
const X_API_KEY: &str = "x-api-key";

/// Authenticate guarded HTTP routes with an API key.
///
/// Mirrors Python `AuthenticationMiddleware`: OPTIONS requests and non-guarded
/// helper endpoints such as `/health` are allowed through without a token.
///
/// A key is presented as `Authorization: Bearer <key>` or, as the Anthropic
/// API also accepts, `x-api-key: <key>`. A request passes when either header
/// carries a valid key: clients such as Claude Code send both, with one of
/// them set to a placeholder.
pub async fn authenticate_api_key(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    if req.method() == Method::OPTIONS || !requires_auth(req.uri().path()) {
        return next.run(req).await;
    }

    let api_key_hashes = state.api_key_hashes();
    if verify_bearer(req.headers().get(AUTHORIZATION), api_key_hashes)
        || verify_api_key(req.headers().get(X_API_KEY), api_key_hashes)
    {
        return next.run(req).await;
    }

    let body = if is_anthropic_path(req.uri().path()) {
        // Anthropic SDKs dispatch on `error.type`.
        json!({
            "type": "error",
            "error": {"type": "authentication_error", "message": "Unauthorized"},
        })
    } else {
        json!({ "error": "Unauthorized" })
    };
    (StatusCode::UNAUTHORIZED, Json(body)).into_response()
}

fn is_anthropic_path(path: &str) -> bool {
    path.strip_prefix(ANTHROPIC_PREFIX)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

fn requires_auth(path: &str) -> bool {
    GUARDED_PREFIXES.iter().any(|prefix| path.starts_with(prefix))
}

fn verify_bearer(authorization: Option<&HeaderValue>, api_key_hashes: &[ApiKeyHash]) -> bool {
    let Some(authorization) = authorization else {
        return false;
    };
    let Ok(authorization) = authorization.to_str() else {
        return false;
    };
    let Some((scheme, token)) = authorization.split_once(' ') else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("bearer") {
        return false;
    }
    key_matches(token, api_key_hashes)
}

/// Check the bare key of an `x-api-key` header.
fn verify_api_key(api_key: Option<&HeaderValue>, api_key_hashes: &[ApiKeyHash]) -> bool {
    api_key
        .and_then(|api_key| api_key.to_str().ok())
        .is_some_and(|api_key| key_matches(api_key, api_key_hashes))
}

/// Compare `key` with every configured key in constant time.
fn key_matches(key: &str, api_key_hashes: &[ApiKeyHash]) -> bool {
    let token_hash = match hash_api_key(key) {
        Ok(hash) => hash,
        Err(error) => {
            tracing::error!(%error, "failed to hash API key");
            return false;
        }
    };
    let mut token_match = false;
    for api_key_hash in api_key_hashes {
        token_match |= constant_time_eq(&token_hash, api_key_hash);
    }
    token_match
}

fn constant_time_eq(left: &ApiKeyHash, right: &ApiKeyHash) -> bool {
    use subtle::ConstantTimeEq;

    bool::from(left.ct_eq(right))
}

#[cfg(test)]
mod tests {
    use super::{constant_time_eq, is_anthropic_path};
    use crate::state::hash_api_key;

    #[test]
    fn constant_time_eq_checks_sha256_digests() {
        let digest = hash_api_key("secret").unwrap();
        assert!(constant_time_eq(&digest, &hash_api_key("secret").unwrap()));
        assert!(!constant_time_eq(&digest, &hash_api_key("secrex").unwrap()));
        assert!(!constant_time_eq(
            &digest,
            &hash_api_key("secret-more").unwrap()
        ));
    }

    #[test]
    fn anthropic_paths_end_at_a_segment_boundary() {
        assert!(is_anthropic_path("/v1/messages"));
        assert!(is_anthropic_path("/v1/messages/count_tokens"));
        assert!(!is_anthropic_path("/v1/messagesx"));
        assert!(!is_anthropic_path("/v1/models"));
    }
}
