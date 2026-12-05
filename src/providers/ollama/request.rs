//! The upstream request: the model name Ollama Cloud knows, the body, the
//! headers, and what the monitor and the traffic capture learn before it is
//! sent.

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
    config::OllamaApiKey,
    errors::{self, OllamaError},
};

/// Every Ollama Cloud model is addressed as `ollama/<model name>`, so its
/// names never collide with another provider's.
pub(crate) const MODEL_PREFIX: &str = "ollama/";

/// The Messages API version sent upstream. Ollama Cloud rejects older ones.
const ANTHROPIC_VERSION: &str = "2023-06-01";

/// `max_tokens` of a request that sets none, `null` or zero. The Messages
/// API requires the field.
const DEFAULT_MAX_TOKENS: u32 = 32_000;

/// The model name Ollama Cloud knows for `requested`: `[1m]` and the
/// `ollama/` prefix removed.
///
/// # Errors
///
/// A name without the prefix, or the prefix alone: 400.
pub(super) fn upstream_model(requested: &str) -> Result<String, OllamaError> {
    let normalized = normalize_incoming_model(requested);
    match normalized.strip_prefix(MODEL_PREFIX) {
        Some(name) if !name.is_empty() => Ok(name.to_string()),
        _ => Err(errors::invalid_model(requested)),
    }
}

/// The body sent upstream: the client's request with `model` replaced by
/// `upstream_model` and [`DEFAULT_MAX_TOKENS`] when it sets no positive
/// `max_tokens`. The other top-level fields and the content of every
/// message are sent as the client sent them, and `stream` is written as
/// `false` when the client left it out. A message object keeps only its
/// `role` and `content`, the only keys [`MessagesRequest`] holds for a
/// message. A field Ollama Cloud rejects is removed here and nowhere else.
///
/// # Errors
///
/// Fails when the request cannot be serialised.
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

/// The URL of the Messages API under `base_url`, without a query.
fn messages_url(base_url: &str) -> String {
    format!("{base_url}/v1/messages")
}

/// The request headers: the key as a bearer token, the API version, the
/// body's type and, for a stream, the event-stream `accept`. No
/// `x-api-key` and no `anthropic-beta`.
fn headers(key: &OllamaApiKey, stream: bool) -> HeaderMap {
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
    headers
}

/// A request ready to send.
#[derive(Debug)]
pub(super) struct Prepared {
    /// Where it goes.
    pub(super) url: String,
    /// What it carries besides the body.
    pub(super) headers: HeaderMap,
    /// The serialised body.
    pub(super) body: Vec<u8>,
}

/// Prepares the request for `upstream_model`, tells the monitor which model
/// serves it and that it is about to go upstream, and records it in the
/// traffic capture as `020-upstream-request` without the `authorization`
/// header and with `redact` applied to every string.
///
/// # Errors
///
/// The request cannot be serialised: 400.
pub(super) fn prepare(
    base_url: &str,
    key: &OllamaApiKey,
    body: &MessagesRequest,
    upstream_model: &str,
    ctx: &RequestContext,
    redact: &dyn Fn(&str) -> String,
) -> Result<Prepared, OllamaError> {
    let prepared = prepare_body(body, upstream_model).map_err(|_| errors::unserialisable())?;
    let bytes = serde_json::to_vec(&prepared).map_err(|_| errors::unserialisable())?;
    let url = messages_url(base_url);
    let headers = headers(key, body.stream);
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
                    "provider": "ollama",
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
