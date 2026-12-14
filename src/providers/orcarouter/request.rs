//! Upstream OrcaRouter request preparation, model ID mapping, session
//! affinity header forwarding, and resolved-model header extraction.

use http::{
    HeaderMap, HeaderValue,
    header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE},
};
use serde_json::{Value, json};

use crate::{
    anthropic::schema::MessagesRequest, provider::RequestContext,
    providers::opencode::chat::redact_every_string, registry::normalize_incoming_model,
};

use super::{
    config::OrcaRouterApiKey,
    errors::{self, OrcaRouterError},
};

/// Every OrcaRouter model is addressed as `orcarouter/<model>` so its names
/// never collide with other providers in the proxy.
pub(crate) const MODEL_PREFIX: &str = "orcarouter/";

/// Built-in OrcaRouter router slugs whose upstream ID on OrcaRouter is
/// `orcarouter/<slug>`.
pub(crate) const BUILTIN_ROUTERS: [&str; 6] = [
    "auto",
    "free",
    "fusion",
    "fusion-flash",
    "fusion-mini",
    "pod",
];

/// The Messages API version sent upstream.
const ANTHROPIC_VERSION: &str = "2023-06-01";

/// `max_tokens` when the client omits it, passes `null`, or passes `0`.
const DEFAULT_MAX_TOKENS: u32 = 32_000;

const MAX_SESSION_ID_BYTES: usize = 256;
const MAX_RESOLVED_MODEL_BYTES: usize = 128;

/// Maps an upstream `/v1/models` ID to the proxy's `orcarouter/...` ID.
///
/// Built-in OrcaRouter routers (`orcarouter/auto`, `orcarouter/free`,
/// `orcarouter/fusion`, etc.) keep their single `orcarouter/<slug>` form so
/// callers do not have to write `orcarouter/orcarouter/auto`. Every other
/// upstream ID (including custom routers `orcarouter/<custom>`) gets one
/// `orcarouter/` prefix added so the mapping is unambiguous.
pub(crate) fn proxy_model_id(upstream_id: &str) -> String {
    if let Some(slug) = upstream_id.strip_prefix(MODEL_PREFIX)
        && BUILTIN_ROUTERS.contains(&slug)
    {
        return upstream_id.to_string();
    }
    format!("{MODEL_PREFIX}{upstream_id}")
}

/// Resolves the upstream model ID OrcaRouter expects for `requested` using a
/// pure, stateless transform (never consulting a mutable catalog cache).
///
/// Built-in router slugs (`orcarouter/auto`, `orcarouter/free`, etc.) map back
/// to `"orcarouter/<slug>"`. Any other `orcarouter/<rest>` strips the outer
/// `orcarouter/` prefix, so `orcarouter/anthropic/claude-opus-5` becomes
/// `"anthropic/claude-opus-5"` and `orcarouter/orcarouter/my-router` becomes
/// `"orcarouter/my-router"`.
pub(super) fn upstream_model(requested: &str) -> Result<String, OrcaRouterError> {
    let normalized = normalize_incoming_model(requested);
    let Some(rest) = normalized
        .strip_prefix(MODEL_PREFIX)
        .filter(|name| !name.is_empty())
    else {
        return Err(errors::invalid_model(requested));
    };
    if BUILTIN_ROUTERS.contains(&rest) {
        Ok(format!("{MODEL_PREFIX}{rest}"))
    } else {
        Ok(rest.to_string())
    }
}

fn prepare_body(body: &MessagesRequest, upstream_model: &str) -> Result<Value, serde_json::Error> {
    let mut prepared = serde_json::to_value(body)?;
    if let Value::Object(fields) = &mut prepared {
        fields.insert("model".to_string(), upstream_model.into());
        fields.insert(
            "max_tokens".to_string(),
            body.max_tokens
                .filter(|tokens| *tokens > 0)
                .unwrap_or(DEFAULT_MAX_TOKENS)
                .into(),
        );
    }
    Ok(prepared)
}

fn messages_url(base_url: &str) -> String {
    format!("{base_url}/v1/messages")
}

fn headers(key: &OrcaRouterApiKey, session_id: Option<&str>, stream: bool) -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(AUTHORIZATION, key.bearer_header());
    headers.insert(
        "anthropic-version",
        HeaderValue::from_static(ANTHROPIC_VERSION),
    );
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    if stream {
        headers.insert(ACCEPT, HeaderValue::from_static("text/event-stream"));
    }
    if let Some(session_id) = session_id
        && !session_id.is_empty()
        && session_id.len() <= MAX_SESSION_ID_BYTES
        && session_id.bytes().all(|byte| (b' '..=b'~').contains(&byte))
        && let Ok(value) = HeaderValue::from_str(session_id)
    {
        headers.insert("x-orcarouter-session-id", value);
    }
    headers
}

/// Extracts the concrete upstream model from `X-Orca-Fallback-Model` (when a
/// fallback served the call) or `X-Orca-Resolved-Model` (when a router resolved
/// the call). Rejects overly long, control-containing, or secret-carrying values.
pub(super) fn resolved_model_header(
    headers: &HeaderMap,
    redact: &dyn Fn(&str) -> String,
) -> Option<String> {
    ["x-orca-fallback-model", "x-orca-resolved-model"]
        .into_iter()
        .find_map(|name| {
            let value = headers.get(name)?.to_str().ok()?.trim();
            let valid = !value.is_empty()
                && value.len() <= MAX_RESOLVED_MODEL_BYTES
                && value.bytes().all(|byte| (b' '..=b'~').contains(&byte))
                && !value.chars().any(char::is_control)
                && redact(value) == value;
            valid.then(|| value.to_string())
        })
}

#[derive(Debug)]
pub(super) struct Prepared {
    pub(super) url: String,
    pub(super) headers: HeaderMap,
    pub(super) body: Vec<u8>,
}

pub(super) fn prepare(
    base_url: &str,
    key: &OrcaRouterApiKey,
    body: &MessagesRequest,
    upstream_model: &str,
    ctx: &RequestContext,
    redact: &dyn Fn(&str) -> String,
) -> Result<Prepared, OrcaRouterError> {
    let prepared = prepare_body(body, upstream_model).map_err(|_| errors::unserialisable())?;
    let bytes = serde_json::to_vec(&prepared).map_err(|_| errors::unserialisable())?;
    let url = messages_url(base_url);
    let headers = headers(key, ctx.session_id.as_deref(), body.stream);
    if let Some(monitor) = ctx.monitor.as_ref() {
        monitor.model_resolved(&ctx.req_id, redact(upstream_model));
        monitor.upstream_started(&ctx.req_id);
    }
    if let Some(traffic) = ctx.traffic.as_ref() {
        let captured_headers: serde_json::Map<String, Value> = headers
            .iter()
            .filter(|(name, _)| *name != AUTHORIZATION)
            .map(|(name, value)| {
                (
                    name.as_str().to_string(),
                    value.to_str().unwrap_or("[invalid]").into(),
                )
            })
            .collect();
        traffic.write_json(
            "020-upstream-request",
            &redact_every_string(
                &json!({
                    "method": "POST",
                    "url": &url,
                    "provider": "orcarouter",
                    "headers": captured_headers,
                    "body": prepared,
                }),
                redact,
            ),
        );
    }
    Ok(Prepared {
        url,
        headers,
        body: bytes,
    })
}

#[cfg(test)]
#[path = "request_tests.rs"]
mod tests;
