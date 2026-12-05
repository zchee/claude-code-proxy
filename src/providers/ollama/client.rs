//! The HTTP side of the Ollama Cloud provider: the client, the three
//! deadlines, and bounded reads of an upstream body.

use std::time::Duration;

use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use http::StatusCode;

use crate::providers::vertex::{
    MAX_BUFFERED_RESPONSE_BYTES,
    client::{ERROR_BODY_TIMEOUT, MAX_ERROR_BODY_BYTES, client_builder, read_bounded},
};

use super::errors::{self, Hints, OllamaError};

/// How long to wait for the response headers. Ollama Cloud answered within
/// two seconds when measured; a request still queued after this is 504.
const RESPONSE_HEADER_TIMEOUT: Duration = Duration::from_secs(300);

/// Longest silence between two chunks of a response body. A model may think
/// for a long time before it writes, so this is generous.
const IDLE_TIMEOUT: Duration = Duration::from_secs(300);

/// The deadlines of one request. Tests shorten them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Timings {
    /// The wait for the response headers.
    pub(super) response_header: Duration,
    /// The wait for a whole error body, at most 64 KiB, once its status is
    /// known. A late body is not used; the status alone decides.
    pub(super) error_body: Duration,
    /// The longest wait for the next chunk of a response body. Only time
    /// spent waiting for the upstream counts, not time the client takes to
    /// read what was already passed on.
    pub(super) idle: Duration,
}

impl Default for Timings {
    fn default() -> Self {
        Self {
            response_header: RESPONSE_HEADER_TIMEOUT,
            error_body: ERROR_BODY_TIMEOUT,
            idle: IDLE_TIMEOUT,
        }
    }
}

/// Why a response body stopped before its end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BodyError {
    /// The connection broke off.
    Broken,
    /// Nothing arrived for this long.
    Idle(Duration),
}

/// The client for `base_url`: no redirects and a bounded connect, as for
/// Vertex AI. A loopback server is reached directly, so the system's HTTP
/// proxy never sees a plain-text request that carries the key; any other
/// server goes through the system proxy settings.
///
/// # Errors
///
/// Fails when the TLS configuration cannot be built.
pub(super) fn build_client(base_url: &str) -> Result<reqwest::Client, OllamaError> {
    let builder = client_builder();
    let builder = if crate::providers::lmstudio::is_loopback_origin(base_url) {
        builder.no_proxy()
    } else {
        builder
    };
    builder.build().map_err(|_| errors::client_unavailable())
}

/// Sends `request` and returns the response once its headers show success.
/// `upstream_status` is set to the upstream's own status as soon as its
/// headers arrive, whatever this returns.
///
/// # Errors
///
/// No connection: 502. No headers within [`Timings::response_header`]: 504.
/// A redirect: 502, not followed. Any other non-success status: the mapped
/// upstream error, its body read within [`Timings::error_body`].
pub(super) async fn send(
    request: reqwest::RequestBuilder,
    timings: &Timings,
    base_url: &str,
    hints: &Hints<'_>,
    redact: &(dyn Fn(&str) -> String + Send + Sync),
    upstream_status: &mut Option<StatusCode>,
) -> Result<reqwest::Response, OllamaError> {
    let response = match tokio::time::timeout(timings.response_header, request.send()).await {
        Err(_) => {
            return Err(errors::header_timeout(
                timings.response_header.as_secs_f64(),
            ));
        }
        Ok(Err(_)) => return Err(errors::unreachable(base_url)),
        Ok(Ok(response)) => response,
    };
    let status = response.status();
    *upstream_status = Some(status);
    if status.is_success() {
        return Ok(response);
    }
    let retry_after = errors::plain_retry_after(response.headers(), redact);
    if status.is_redirection() {
        return Err(errors::redirect(status, retry_after));
    }
    let body = read_error_body(response, timings.error_body).await;
    Err(errors::upstream_error(
        status,
        retry_after,
        body.as_deref(),
        hints,
        redact,
    ))
}

/// The whole error body, or `None` when it is longer than 64 KiB, breaks
/// off, or does not arrive within `deadline`.
async fn read_error_body(response: reqwest::Response, deadline: Duration) -> Option<Vec<u8>> {
    match tokio::time::timeout(deadline, read_bounded(response, MAX_ERROR_BODY_BYTES)).await {
        Ok((body, false)) => Some(body),
        Ok((_, true)) | Err(_) => None,
    }
}

/// `upstream` with a deadline on each wait for its next chunk. The clock
/// runs only while the next chunk is awaited, which happens when the reader
/// asks for it. After an error the stream ends.
pub(super) fn idle_bounded<S, E>(
    upstream: S,
    idle: Duration,
) -> impl Stream<Item = Result<Bytes, BodyError>> + Send + 'static
where
    S: Stream<Item = Result<Bytes, E>> + Send + 'static,
{
    futures_util::stream::unfold(Some(Box::pin(upstream)), move |upstream| async move {
        let mut upstream = upstream?;
        match tokio::time::timeout(idle, upstream.next()).await {
            Ok(Some(Ok(chunk))) => Some((Ok(chunk), Some(upstream))),
            Ok(Some(Err(_))) => Some((Err(BodyError::Broken), None)),
            Ok(None) => None,
            Err(_) => Some((Err(BodyError::Idle(idle)), None)),
        }
    })
}

/// Reads a whole response body of at most 16 MiB.
///
/// # Errors
///
/// A longer body or a broken connection: 502. Silence for the idle
/// deadline: 504.
pub(super) async fn read_body<S>(body: S) -> Result<Vec<u8>, OllamaError>
where
    S: Stream<Item = Result<Bytes, BodyError>>,
{
    let mut body = std::pin::pin!(body);
    let mut read = Vec::new();
    while let Some(chunk) = body.next().await {
        let chunk = chunk.map_err(|error| match error {
            BodyError::Broken => errors::body_broken(),
            BodyError::Idle(idle) => errors::idle_timeout(idle.as_secs_f64()),
        })?;
        if read.len().saturating_add(chunk.len()) > MAX_BUFFERED_RESPONSE_BYTES {
            return Err(errors::too_large(
                MAX_BUFFERED_RESPONSE_BYTES / (1024 * 1024),
            ));
        }
        read.extend_from_slice(&chunk);
    }
    Ok(read)
}

/// Whether the media type of `headers` is `text/event-stream`; parameters
/// such as `charset` are ignored.
pub(super) fn is_event_stream(headers: &http::HeaderMap) -> bool {
    headers
        .get(http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        .is_some_and(|media_type| media_type.trim().eq_ignore_ascii_case("text/event-stream"))
}

#[cfg(test)]
#[path = "client_tests.rs"]
mod tests;
