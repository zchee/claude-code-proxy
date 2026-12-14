//! HTTP transport for OrcaRouter: client construction, response header and
//! idle timeouts, redirect refusal, and bounded body reads.

use std::time::Duration;

use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use http::StatusCode;

use crate::providers::vertex::{
    MAX_BUFFERED_RESPONSE_BYTES,
    client::{ERROR_BODY_TIMEOUT, MAX_ERROR_BODY_BYTES, client_builder, read_bounded},
};

use super::errors::{self, Hints, OrcaRouterError};

const RESPONSE_HEADER_TIMEOUT: Duration = Duration::from_secs(300);
const IDLE_TIMEOUT: Duration = Duration::from_secs(300);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Timings {
    pub(super) response_header: Duration,
    pub(super) error_body: Duration,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BodyError {
    Broken,
    Idle(Duration),
}

pub(super) fn build_client(base_url: &str) -> Result<reqwest::Client, OrcaRouterError> {
    let builder = client_builder();
    let builder = if crate::providers::lmstudio::is_loopback_origin(base_url) {
        builder.no_proxy()
    } else {
        builder
    };
    builder.build().map_err(|_| errors::client_unavailable())
}

pub(super) async fn send(
    request: reqwest::RequestBuilder,
    timings: &Timings,
    base_url: &str,
    hints: &Hints<'_>,
    redact: &(dyn Fn(&str) -> String + Send + Sync),
    upstream_status: &mut Option<StatusCode>,
) -> Result<reqwest::Response, OrcaRouterError> {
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

async fn read_error_body(response: reqwest::Response, deadline: Duration) -> Option<Vec<u8>> {
    match tokio::time::timeout(deadline, read_bounded(response, MAX_ERROR_BODY_BYTES)).await {
        Ok((body, false)) => Some(body),
        Ok((_, true)) | Err(_) => None,
    }
}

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

pub(super) async fn read_body<S>(body: S) -> Result<Vec<u8>, OrcaRouterError>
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
