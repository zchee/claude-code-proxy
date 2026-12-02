//! HTTP driver for Gemini Interactions and its downstream response.

use std::{
    collections::{HashSet, VecDeque},
    convert::Infallible,
    time::{Duration, SystemTime},
};

use axum::body::{Body, Bytes};
use futures_util::stream;
use reqwest::{Client, Request, Url, header};
use serde_json::{Map, Value, json};
use tokio::time::{Instant, sleep_until, timeout_at};

use crate::{
    anthropic::sse::SseEvent,
    provider::{ProviderError, RequestContext},
    providers::{
        codex::native::NativeResponseOutcome,
        grok::translate::stream::SseDecoder,
        vertex::{
            MAX_BUFFERED_RESPONSE_BYTES,
            client::{
                ERROR_BODY_TIMEOUT, MAX_ERROR_BODY_BYTES, read_bounded, safe_response_headers,
            },
        },
    },
    retry::compute_backoff_delay,
    traffic::StreamTrafficCapture,
};

use super::{
    config::{GeminiApiKey, ResolvedGoogleAiConfig},
    errors::{self, Hints, HttpFailure},
    invalid_request,
    redact::Redactor,
    translate::{
        envelope::parse_literal_json,
        reducer::{Actions, Diagnostic, Failure, Response, ResponseOptions, Signal},
        render,
        request::{MissingThoughtPolicy, PreparedRequest, RequestDiagnostics},
        wire::{Frame, WireDiagnostic},
    },
};

const FRAME_OVERHEAD_BYTES: usize = 64 * 1024;
const KEY_HEADER: &str = "x-goog-api-key";

/// Time limits and pre-commit retry policy for one request.
#[derive(Debug, Clone)]
pub struct Timings {
    /// Overrides the configured start deadline when set.
    pub start_timeout: Option<Duration>,
    /// Maximum wait between upstream frames after commit.
    pub idle_timeout: Duration,
    /// Downstream silence before a ping after commit. Zero disables pings.
    pub ping_interval: Duration,
    /// Maximum number of attempts after the first.
    pub max_retries: u32,
    /// Overrides the backoff for tests; still respects upstream retry-after.
    pub retry_wait: Option<Duration>,
}

impl Default for Timings {
    fn default() -> Self {
        Self {
            start_timeout: None,
            idle_timeout: Duration::from_secs(300),
            ping_interval: Duration::from_secs(10),
            max_retries: 3,
            retry_wait: None,
        }
    }
}

fn endpoint(settings: &ResolvedGoogleAiConfig) -> Result<Url, ProviderError> {
    let mut url = settings.base_url.clone();
    url.path_segments_mut()
        .map_err(|()| invalid_request("Invalid Gemini API base URL"))?
        .pop_if_empty()
        .extend([settings.api_version.as_str(), "interactions"]);
    Ok(url)
}

fn outbound_request(
    client: &Client,
    settings: &ResolvedGoogleAiConfig,
    key: &GeminiApiKey,
    prepared: &PreparedRequest,
) -> Result<Request, ProviderError> {
    let accept = if prepared.upstream_streaming {
        "text/event-stream"
    } else {
        "application/json"
    };
    client
        .post(endpoint(settings)?)
        .header(KEY_HEADER, key.header_value())
        .header(header::ACCEPT, accept)
        .json(&prepared.body)
        .build()
        .map_err(|_| errors::transport_failure().error)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LogLevel {
    Debug,
    Warn,
}

#[derive(Debug, PartialEq, Eq)]
struct LogRecord {
    level: LogLevel,
    event: &'static str,
    fields: Map<String, Value>,
}

impl LogRecord {
    fn write(self) {
        let logger = crate::logging::create_logger("google-ai");
        match self.level {
            LogLevel::Debug => logger.debug(self.event, Some(self.fields)),
            LogLevel::Warn => logger.warn(self.event, Some(self.fields)),
        }
    }
}

/// Request identifiers safe to attach to proxy log records.
pub(super) struct RequestLog {
    req_id: String,
    model: Option<String>,
}

impl RequestLog {
    /// Scrubs the request ID if the provider has a configured key.
    pub(super) fn new(req_id: &str, redactor: Option<&Redactor>) -> Self {
        Self {
            req_id: redactor.map_or_else(|| req_id.to_owned(), |redactor| redactor.plain(req_id)),
            model: None,
        }
    }

    /// Adds the validated upstream model to subsequent records.
    pub(super) fn model_resolved(&mut self, model: &str, redactor: &Redactor) {
        self.model = Some(redactor.plain(model));
    }

    fn record<const N: usize>(
        &self,
        level: LogLevel,
        event: &'static str,
        fields: [(&str, Value); N],
    ) -> LogRecord {
        let mut fields: Map<_, _> = fields
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect();
        fields.insert("reqId".into(), json!(self.req_id));
        if let Some(model) = &self.model {
            fields.insert("model".into(), json!(model));
        }
        LogRecord {
            level,
            event,
            fields,
        }
    }

    fn failure(&self, kind: &'static str, attempt: u64) -> LogRecord {
        self.record(
            LogLevel::Warn,
            "google_ai_stream_failed",
            [("kind", json!(kind)), ("attempt", json!(attempt))],
        )
    }

    /// Records a failure before any upstream attempt, preserving the result.
    pub(super) fn local<T>(&self, result: Result<T, ProviderError>) -> Result<T, ProviderError> {
        result.inspect_err(|error| self.failure(error.error_type(), 0).write())
    }

    /// Records the fixed reason for rejecting an owned thought envelope.
    pub(super) fn envelope_rejected(&self, reason: &'static str) {
        self.record(
            LogLevel::Warn,
            "google_ai_envelope_rejected",
            [("reason", json!(reason))],
        )
        .write();
    }

    /// Writes safe request diagnostics once, before the first attempt.
    pub(super) fn request(&self, diagnostics: &RequestDiagnostics) {
        for record in self.request_records(diagnostics) {
            record.write();
        }
    }

    fn request_records(&self, diagnostics: &RequestDiagnostics) -> Vec<LogRecord> {
        let mut records = Vec::new();
        for (event, count) in [
            (
                "google_ai_thinking_text_mismatch",
                diagnostics.thinking_text_mismatches,
            ),
            (
                "google_ai_foreign_thinking_dropped",
                diagnostics.foreign_thinking_dropped,
            ),
            (
                "google_ai_cross_model_thought",
                diagnostics.cross_model_thoughts,
            ),
        ] {
            if count != 0 {
                records.push(self.record(LogLevel::Debug, event, [("count", json!(count))]));
            }
        }
        if let Some(action) = diagnostics.missing_thought {
            let action = match action {
                MissingThoughtPolicy::SendAsIs => "send_as_is",
                MissingThoughtPolicy::DowngradeToText => "downgrade_to_text",
            };
            records.push(self.record(
                LogLevel::Warn,
                "google_ai_history_downgrade",
                [
                    ("reason", json!("missing_thought")),
                    ("action", json!(action)),
                ],
            ));
        }
        if diagnostics.missing_tool_results != 0 || diagnostics.orphan_tool_results != 0 {
            records.push(self.record(
                LogLevel::Warn,
                "google_ai_history_repair",
                [
                    (
                        "missing_tool_results",
                        json!(diagnostics.missing_tool_results),
                    ),
                    (
                        "orphan_tool_results",
                        json!(diagnostics.orphan_tool_results),
                    ),
                ],
            ));
        }
        for field in &diagnostics.dropped_fields {
            records.push(self.record(
                LogLevel::Debug,
                "google_ai_request_field_dropped",
                [("field", json!(field))],
            ));
        }
        records
    }
}

/// Dedupe bounded wire labels over a request; suppression counts are independent
/// of labels and reset for the next attempt.
#[derive(Default)]
struct DiagnosticLog {
    seen: HashSet<WireDiagnostic>,
    reported_suppression: bool,
}

impl DiagnosticLog {
    fn new_attempt(&mut self) {
        self.reported_suppression = false;
    }

    fn should_log(&mut self, diagnostic: &WireDiagnostic) -> bool {
        if matches!(diagnostic, WireDiagnostic::Suppressed(_)) {
            !std::mem::replace(&mut self.reported_suppression, true)
        } else {
            self.seen.insert(diagnostic.clone())
        }
    }

    fn record(
        &mut self,
        log: &RequestLog,
        redactor: &Redactor,
        attempt: u64,
        diagnostic: Diagnostic,
    ) -> Option<LogRecord> {
        Some(match diagnostic {
            Diagnostic::Wire(wire) if self.should_log(&wire) => match wire {
                WireDiagnostic::UnknownMetadataKey(key) => log.record(
                    LogLevel::Debug,
                    "google_ai_unknown_metadata_key",
                    [("name", json!(redactor.plain(&key)))],
                ),
                WireDiagnostic::UnknownSkipped { element, kind } => log.record(
                    LogLevel::Warn,
                    "google_ai_unknown_skipped",
                    [
                        ("element", json!(element)),
                        ("kind", json!(redactor.plain(&kind))),
                    ],
                ),
                WireDiagnostic::Suppressed(count) => log.record(
                    LogLevel::Debug,
                    "google_ai_diagnostics_suppressed",
                    [("attempt", json!(attempt)), ("count", json!(count))],
                ),
            },
            Diagnostic::Wire(_) => return None,
            Diagnostic::TerminalSnapshotMismatch(index) => log.record(
                LogLevel::Warn,
                "google_ai_terminal_snapshot_mismatch",
                [("index", json!(index))],
            ),
            Diagnostic::LargeThought(bytes) => log.record(
                LogLevel::Debug,
                "google_ai_thought_large",
                [("bytes", json!(bytes))],
            ),
            Diagnostic::IncompleteToolPrefix(counts) => log.record(
                LogLevel::Warn,
                "google_ai_incomplete_tool_prefix",
                [
                    ("emitted_calls", json!(counts.emitted_calls)),
                    ("dropped_open_steps", json!(counts.dropped_open_steps)),
                    ("dropped_invalid_calls", json!(counts.dropped_invalid_calls)),
                    (
                        "dropped_completed_calls",
                        json!(counts.dropped_completed_calls),
                    ),
                    (
                        "dropped_completed_text",
                        json!(counts.dropped_completed_text),
                    ),
                ],
            ),
        })
    }
}

struct Attempt {
    reducer: Response,
    decoder: SseDecoder,
    line_has_bytes: bool,
    upstream: Option<reqwest::Response>,
    chunk: Bytes,
}

impl Attempt {
    fn new(options: &ResponseOptions) -> Self {
        let frame_limit = options.envelope_cap + FRAME_OVERHEAD_BYTES;
        Self {
            reducer: Response::new(ResponseOptions {
                message_id: options.message_id.clone(),
                requested_model: options.requested_model.clone(),
                upstream_model: options.upstream_model.clone(),
                envelope_cap: options.envelope_cap,
                unknown_policy: options.unknown_policy,
                function_names: options.function_names.clone(),
                streamed: options.streamed,
                buffer_limit: options.buffer_limit,
                capabilities: options.capabilities,
            }),
            decoder: SseDecoder::with_max_frame_bytes(frame_limit),
            line_has_bytes: false,
            upstream: None,
            chunk: Bytes::new(),
        }
    }

    async fn next_sse(&mut self) -> Input {
        loop {
            if !self.chunk.is_empty() {
                // Feed through at most one line boundary so a bad later frame in
                // the same HTTP chunk cannot erase an already decoded event.
                let end = self.chunk.iter().position(|&b| matches!(b, b'\r' | b'\n'));
                let len = end.map_or(self.chunk.len(), |index| index + 1);
                let before = self.decoder.pending_bytes();
                // A newline appends to a nonempty line (even across chunks);
                // a blank line parses the frame without appending anything.
                let appends_bytes = self.line_has_bytes || end != Some(0);
                self.line_has_bytes = end.is_none();
                match self.decoder.push(&self.chunk.split_to(len)) {
                    Ok(mut events) => {
                        if let Some(event) = events.pop() {
                            return Input::Sse(event);
                        }
                        // With one line boundary per push, a nonempty buffer
                        // becoming empty means a complete no-data frame. An
                        // empty-to-empty push (e.g. a CRLF tail) is not evidence.
                        if before != 0 && self.decoder.pending_bytes() == 0 {
                            return Input::Comment;
                        }
                    }
                    Err(_) if appends_bytes => return Input::Overflow,
                    Err(_) => return Input::Malformed,
                }
                continue;
            }
            let Some(upstream) = &mut self.upstream else {
                return Input::End;
            };
            match upstream.chunk().await {
                Ok(Some(chunk)) => self.chunk = chunk,
                Ok(None) => return Input::End,
                Err(_) => return Input::Broken,
            }
        }
    }

    async fn interaction(&mut self, limit: usize) -> Input {
        let Some(mut upstream) = self.upstream.take() else {
            return Input::End;
        };
        let mut body = Vec::new();
        loop {
            match upstream.chunk().await {
                Ok(Some(chunk)) if chunk.len() <= limit - body.len() => {
                    body.extend_from_slice(&chunk);
                }
                Ok(Some(_)) => return Input::Overflow,
                Ok(None) => return Input::Interaction(body),
                Err(_) => return Input::Broken,
            }
        }
    }
}

enum Input {
    Sse(SseEvent),
    Comment,
    Interaction(Vec<u8>),
    Broken,
    End,
    Deadline,
    Tick,
    Overflow,
    Malformed,
}

/// A complete buffered message or a downstream SSE body that owns the upstream.
pub(super) enum Reply {
    Stream(Body),
    Buffered(Value),
}

/// Owns the upstream and everything needed to translate it. Once committed
/// to SSE, ownership moves into the downstream body, without spawning a task.
struct Driver {
    context: RequestContext,
    outcome: Option<NativeResponseOutcome>,
    timings: Timings,
    options: ResponseOptions,
    hints: Hints,
    redactor: Redactor,
    log: RequestLog,
    attempt: Attempt,
    attempt_count: u64,
    diagnostics: DiagnosticLog,
    capture: Option<StreamTrafficCapture>,
    events: VecDeque<SseEvent>,
    start_deadline: Instant,
    idle_deadline: Instant,
    ping_deadline: Instant,
    committed: bool,
    usage: Value,
    stop_reason: Value,
    failure_kind: Option<&'static str>,
}

/// Drives the request to an error, a buffered reply, or a committed SSE body that takes over the upstream.
pub(super) async fn run(
    client: &Client,
    settings: &ResolvedGoogleAiConfig,
    request: RunRequest<'_>,
    context: RequestContext,
) -> Result<Reply, ProviderError> {
    let RunRequest {
        key,
        timings,
        prepared,
        requested_model,
        streamed,
        outcome,
        redactor,
        log,
    } = request;
    let outbound = log.local(outbound_request(client, settings, key, &prepared))?;
    let now = Instant::now();
    let start_deadline = now + timings.start_timeout.unwrap_or(settings.start_timeout);
    let options = ResponseOptions {
        message_id: format!("msg_{}", uuid::Uuid::new_v4().simple()),
        requested_model,
        upstream_model: prepared.upstream_model,
        envelope_cap: settings.max_thought_bytes,
        unknown_policy: settings.unknown_policy,
        function_names: prepared.function_names,
        streamed,
        buffer_limit: MAX_BUFFERED_RESPONSE_BYTES,
        capabilities: Default::default(),
    };
    if let Some(traffic) = &context.traffic {
        traffic.write_json("020-upstream-request", &redactor.upstream(&prepared.body));
    }
    let driver = Driver {
        capture: context
            .traffic
            .as_ref()
            .map(|traffic| traffic.stream_capture()),
        context,
        outcome,
        timings,
        attempt: Attempt::new(&options),
        options,
        hints: Hints {
            key_source: settings.api_key_source,
        },
        redactor,
        log,
        attempt_count: 0,
        diagnostics: DiagnosticLog::default(),
        events: VecDeque::new(),
        start_deadline,
        idle_deadline: now,
        ping_deadline: now,
        committed: false,
        usage: Value::Null,
        stop_reason: Value::Null,
        failure_kind: None,
    };
    driver
        .start(client, &outbound, prepared.upstream_streaming)
        .await
}

/// Prepared upstream request and the options for its downstream reply.
pub(super) struct RunRequest<'a> {
    pub key: &'a GeminiApiKey,
    pub timings: Timings,
    pub prepared: PreparedRequest,
    pub requested_model: String,
    /// The downstream requested SSE; `prepared.upstream_streaming` controls the upstream wire mode.
    pub streamed: bool,
    pub outcome: Option<NativeResponseOutcome>,
    pub redactor: Redactor,
    pub log: RequestLog,
}

impl Driver {
    async fn start(
        mut self,
        client: &Client,
        request: &Request,
        upstream_streaming: bool,
    ) -> Result<Reply, ProviderError> {
        let mut previous_failure = None;
        loop {
            let failure = match self.send(client, request, previous_failure.take()).await {
                None => loop {
                    let input = self.next_input(upstream_streaming, false).await;
                    let (message, failure) = self.apply(input);
                    if self.committed && self.options.streamed {
                        return Ok(Reply::Stream(self.body(upstream_streaming)));
                    }
                    if let Some(message) = message {
                        self.record_buffered(&message);
                        return Ok(Reply::Buffered(message));
                    }
                    if let Some(failure) = failure {
                        break failure;
                    }
                },
                Some(failure) => failure,
            };
            let retries = u32::try_from(self.attempt_count.saturating_sub(1)).unwrap_or(u32::MAX);
            if !failure.retryable || retries >= self.timings.max_retries {
                return self.fail_before_response(failure.error);
            }
            self.attempt.upstream = None;
            let delay = self.timings.retry_wait.unwrap_or_else(|| {
                Duration::from_millis(compute_backoff_delay(retries, None).wait_ms)
            });
            let delay = delay.max(failure.wait_floor.unwrap_or_default());
            let now = Instant::now();
            if delay >= self.start_deadline.saturating_duration_since(now) {
                return self.fail_before_response(failure.error);
            }
            previous_failure = Some(failure.error);
            sleep_until(now + delay).await;
            self.attempt = Attempt::new(&self.options);
            self.diagnostics.new_attempt();
        }
    }

    async fn send(
        &mut self,
        client: &Client,
        request: &Request,
        previous_failure: Option<ProviderError>,
    ) -> Option<HttpFailure> {
        if Instant::now() >= self.start_deadline {
            return Some(self.send_deadline_failure(previous_failure));
        }
        let attempt = self.attempt_count + 1;
        if let Some(traffic) = &self.context.traffic {
            let names: Vec<_> = request
                .headers()
                .keys()
                .map(header::HeaderName::as_str)
                .collect();
            traffic.write_json(
                "021-upstream-request-metadata",
                &self.redactor.capture(&json!({
                    "method": request.method().as_str(),
                    "url": request.url().as_str(),
                    "attempt": attempt,
                    "header_names": names,
                    // The shared capture writer renders a null credential value as `[redacted]`.
                    "headers": {KEY_HEADER: Value::Null},
                })),
            );
        }
        let Some(request) = request.try_clone() else {
            return Some(errors::transport_failure());
        };
        // Timeout polls its inner future first, so recheck after capture and
        // other synchronous work before giving reqwest a chance to send.
        if Instant::now() >= self.start_deadline {
            return Some(self.send_deadline_failure(previous_failure));
        }
        self.attempt_count = attempt;
        let response = match timeout_at(self.start_deadline, client.execute(request)).await {
            Ok(Ok(response)) => response,
            Ok(Err(_)) => return Some(errors::transport_failure()),
            Err(_) => return Some(self.deadline_failure()),
        };
        let status = response.status();
        if let Some(traffic) = &self.context.traffic {
            let headers = safe_response_headers(response.headers());
            traffic.write_json(
                "030-upstream-response-headers",
                &self.redactor.capture(&json!({
                    "status": status.as_u16(), "headers": headers,
                })),
            );
        }
        if status.is_success() {
            self.attempt.upstream = Some(response);
            return None;
        }
        let headers = response.headers().clone();
        let body_deadline = Instant::now() + ERROR_BODY_TIMEOUT;
        let (body, complete) = match timeout_at(
            self.start_deadline.min(body_deadline),
            read_bounded(response, MAX_ERROR_BODY_BYTES),
        )
        .await
        {
            Ok((body, truncated)) => (body, !truncated),
            // Received headers stay authoritative even when we cannot finish
            // the error body before its allotted read deadline.
            Err(_) => (Vec::new(), false),
        };
        if let Some(traffic) = &self.context.traffic {
            traffic.write_json(
                "031-upstream-error-body",
                &self.redactor.error_body(&body, complete),
            );
        }
        Some(errors::http_failure(
            status,
            &headers,
            &body,
            complete,
            SystemTime::now(),
            &self.hints,
            &|text| self.redactor.text(text),
        ))
    }

    async fn next_input(&mut self, upstream_streaming: bool, input_first: bool) -> Input {
        if !self.committed {
            let next = async {
                if upstream_streaming {
                    self.attempt.next_sse().await
                } else {
                    self.attempt.interaction(self.options.buffer_limit).await
                }
            };
            return timeout_at(self.start_deadline, next)
                .await
                .unwrap_or(Input::Deadline);
        }
        let ping_enabled = self.options.streamed && !self.timings.ping_interval.is_zero();
        tokio::select! {
            biased;
            _ = sleep_until(self.ping_deadline), if ping_enabled && !input_first => Input::Tick,
            frame = self.attempt.next_sse() => frame,
            _ = sleep_until(self.idle_deadline) => Input::Broken,
            _ = sleep_until(self.ping_deadline), if ping_enabled && input_first => Input::Tick,
        }
    }

    fn apply(&mut self, input: Input) -> (Option<Value>, Option<HttpFailure>) {
        let actions = match input {
            Input::Sse(event) => {
                self.idle_deadline = Instant::now() + self.timings.idle_timeout;
                if let Some(capture) = &mut self.capture {
                    let name = event.event.as_deref().map(|name| self.redactor.plain(name));
                    if let Ok(value) = parse_literal_json(event.data.as_bytes()) {
                        capture.upstream_event(name.as_deref(), &self.redactor.upstream(&value));
                    } else if event.data == "[DONE]" {
                        capture.upstream_event(name.as_deref(), &json!("[DONE]"));
                    } else {
                        capture.malformed("upstream", "invalid_json");
                    }
                }
                self.attempt.reducer.frame(Frame::Sse(&event))
            }
            Input::Comment => {
                self.idle_deadline = Instant::now() + self.timings.idle_timeout;
                self.attempt.reducer.frame(Frame::Comment)
            }
            Input::Interaction(body) => {
                if let Some(traffic) = &self.context.traffic
                    && let Ok(value) = parse_literal_json(&body)
                {
                    traffic.write_json(
                        "032-upstream-response-body",
                        &self.redactor.upstream(&value),
                    );
                }
                self.attempt.reducer.frame(Frame::Interaction(&body))
            }
            Input::Broken => self.attempt.reducer.frame(Frame::Broken),
            Input::End => self.attempt.reducer.frame(Frame::End),
            Input::Deadline => self.attempt.reducer.signal(Signal::Deadline),
            Input::Tick => self.attempt.reducer.signal(Signal::Tick),
            Input::Overflow => self.attempt.reducer.signal(Signal::Overflow),
            Input::Malformed => {
                if let Some(capture) = &mut self.capture {
                    capture.malformed("upstream", "invalid_sse");
                }
                let cancelled = self.attempt.reducer.signal(Signal::Cancel);
                self.log_diagnostics(cancelled.diagnostics);
                let error = errors::malformed_stream();
                if self.committed && self.options.streamed {
                    self.events.push_back(errors::sse_error(&error));
                }
                self.record_failure("malformed_stream", &error);
                return (None, Some(non_retryable(error)));
            }
        };
        self.apply_actions(actions)
    }

    fn apply_actions(&mut self, actions: Actions) -> (Option<Value>, Option<HttpFailure>) {
        self.log_diagnostics(actions.diagnostics);
        if actions.committed && !self.committed {
            self.committed = true;
            let now = Instant::now();
            self.idle_deadline = now + self.timings.idle_timeout;
            self.ping_deadline = now + self.timings.ping_interval;
        }
        self.events.extend(actions.events);
        if self.attempt.reducer.is_done() {
            self.attempt.upstream = None;
        }
        let failure = actions.failure.map(|failure| {
            let sanitize = |text: &str| self.redactor.text(text);
            let error = errors::reduction_failure(&failure, &self.hints, &sanitize);
            if actions.needs_upstream_error_event {
                self.events.push_back(errors::sse_error(&error));
            }
            let kind = match failure {
                Failure::Upstream(_) => "upstream_error",
                Failure::Status(_) => "status",
                Failure::Wire(_) => "wire",
                Failure::Protocol(_) => "protocol",
                Failure::Empty => "empty",
                Failure::EmptyIncomplete => "empty_incomplete",
                Failure::Overflow => "overflow",
                Failure::Broken => "broken",
                Failure::Deadline => "deadline",
            };
            if !actions.retryable || self.committed {
                self.record_failure(kind, &error);
            }
            HttpFailure {
                error,
                retryable: actions.retryable,
                wait_floor: None,
            }
        });
        (actions.message, failure)
    }

    fn send_deadline_failure(&mut self, previous: Option<ProviderError>) -> HttpFailure {
        previous.map_or_else(|| self.deadline_failure(), non_retryable)
    }

    fn deadline_failure(&mut self) -> HttpFailure {
        let actions = self.attempt.reducer.signal(Signal::Deadline);
        let (_, failure) = self.apply_actions(actions);
        failure.unwrap_or_else(|| {
            non_retryable(errors::reduction_failure(
                &Failure::Deadline,
                &self.hints,
                &|text| self.redactor.text(text),
            ))
        })
    }

    fn fail_before_response(&mut self, mut error: ProviderError) -> Result<Reply, ProviderError> {
        error.message = self.redactor.plain(&error.message);
        if self.failure_kind.is_none() {
            self.record_failure(error.error_type(), &error);
        }
        if let Some(traffic) = &self.context.traffic {
            traffic.write_json("051-downstream-response", &self.redactor.capture(&json!({
                "type": "error", "error": {"type": error.error_type(), "message": error.message},
            })));
        }
        Err(error)
    }

    fn record_failure(&mut self, kind: &'static str, error: &ProviderError) {
        self.failure_kind = Some(kind);
        self.log.failure(kind, self.attempt_count).write();
        if self.committed
            && let Some(outcome) = &self.outcome
        {
            outcome.fail(self.redactor.plain(&error.message));
        }
    }

    fn record_buffered(&mut self, message: &Value) {
        self.usage = message["usage"].clone();
        self.stop_reason = message["stop_reason"].clone();
        self.update_usage();
        if let Some(traffic) = &self.context.traffic {
            traffic.write_json("051-downstream-response", &self.redactor.capture(message));
        }
    }

    fn update_usage(&self) {
        if let Some(monitor) = &self.context.monitor {
            monitor.usage_updated(
                &self.context.req_id,
                self.usage["input_tokens"].as_u64(),
                self.usage["output_tokens"].as_u64(),
            );
        }
    }

    fn body(self, upstream_streaming: bool) -> Body {
        Body::from_stream(stream::unfold(
            (self, Instant::now()),
            move |(mut driver, yielded_at)| async move {
                // The timer measures time waiting for input, not time the
                // downstream held a chunk without polling the body again.
                driver.idle_deadline += yielded_at.elapsed();
                // Try upstream first on each read. If it produces no output,
                // let a due keepalive run before processing another frame.
                let mut input_first = true;
                loop {
                    if let Some(event) = driver.events.pop_front() {
                        let bytes = driver.write_event(event);
                        return Some((Ok::<_, Infallible>(bytes), (driver, Instant::now())));
                    }
                    if driver.attempt.reducer.is_done() {
                        return None;
                    }
                    let input = driver
                        .next_input(upstream_streaming, std::mem::take(&mut input_first))
                        .await;
                    driver.apply(input);
                }
            },
        ))
    }

    fn write_event(&mut self, mut event: SseEvent) -> Bytes {
        if event.event.as_deref() == Some("error") {
            let value = serde_json::from_str::<Value>(&event.data).unwrap_or(Value::Null);
            let error_type = value
                .pointer("/error/type")
                .and_then(Value::as_str)
                .unwrap_or("api_error");
            let message = value
                .pointer("/error/message")
                .and_then(Value::as_str)
                .unwrap_or("Gemini API stream failed.");
            event = render::error(error_type, &self.redactor.plain(message));
        }
        let name = event.event.as_deref().unwrap_or("message");
        if (self.capture.is_some() || matches!(name, "message_start" | "message_delta"))
            && let Ok(value) = serde_json::from_str::<Value>(&event.data)
        {
            match name {
                "message_start" => {
                    self.usage = value["message"]["usage"].clone();
                    self.update_usage();
                }
                "message_delta" => {
                    self.usage = value["usage"].clone();
                    self.stop_reason = value["delta"]["stop_reason"].clone();
                    self.update_usage();
                }
                _ => {}
            }
            if let Some(capture) = &mut self.capture {
                capture.downstream_event(name, self.redactor.capture(&value));
            }
        }
        self.ping_deadline = Instant::now() + self.timings.ping_interval;
        Bytes::from(render::encode(&event))
    }

    fn log_diagnostics(&mut self, diagnostics: Vec<Diagnostic>) {
        for diagnostic in diagnostics {
            if let Some(record) =
                self.diagnostics
                    .record(&self.log, &self.redactor, self.attempt_count, diagnostic)
            {
                record.write();
            }
        }
    }
}

impl Drop for Driver {
    fn drop(&mut self) {
        self.attempt.upstream = None;
        if !self.attempt.reducer.is_done() {
            let cancelled = self.attempt.reducer.signal(Signal::Cancel);
            self.log_diagnostics(cancelled.diagnostics);
            if self.failure_kind.is_none() {
                self.failure_kind = Some("cancelled");
            }
        }
        if let (Some(traffic), Some(capture)) = (&self.context.traffic, self.capture.take()) {
            let name = if self.options.streamed {
                "061-google-ai-stream-summary"
            } else {
                "061-google-ai-buffered-summary"
            };
            capture.finish_named(
                traffic,
                self.redactor.capture(&json!({
                    "stop_reason": self.stop_reason,
                    "usage": self.usage,
                    "attempts": self.attempt_count,
                    "failure_kind": self.failure_kind,
                })),
                name,
            );
        }
    }
}

fn non_retryable(error: ProviderError) -> HttpFailure {
    HttpFailure {
        error,
        retryable: false,
        wait_floor: None,
    }
}

#[cfg(test)]
#[path = "client_tests.rs"]
mod tests;
