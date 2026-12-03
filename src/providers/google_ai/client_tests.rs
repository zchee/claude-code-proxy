use super::*;
use crate::anthropic::schema::MessagesRequest;
use crate::providers::google_ai::{
    config::resolve_google_ai_config, translate::request::prepare_request,
};

#[test]
fn production_timing_defaults_match_the_provider_contract() {
    let timings = Timings::default();
    assert_eq!(timings.start_timeout, None);
    assert_eq!(timings.idle_timeout, Duration::from_secs(300));
    assert_eq!(timings.ping_interval, Duration::from_secs(10));
    assert_eq!(timings.max_retries, 3);
    assert_eq!(timings.retry_wait, None);
}

#[test]
fn provider_does_not_access_the_retired_auth_directory() {
    let legacy_join =
        regex_lite::Regex::new(r#"\.\s*(?:join|push)\s*\(\s*(?:r#*)?"google-ai(?:["/\\])"#)
            .unwrap();
    for (name, source) in [
        ("mod.rs", include_str!("mod.rs")),
        ("client.rs", include_str!("client.rs")),
        ("errors.rs", include_str!("errors.rs")),
        ("redact.rs", include_str!("redact.rs")),
        ("config.rs", include_str!("config.rs")),
        ("models.rs", include_str!("models.rs")),
    ] {
        assert!(!source.contains("auth.json"), "retired auth file in {name}");
        assert!(
            !legacy_join.is_match(source),
            "retired config path in {name}"
        );
    }
}

#[test]
fn outbound_key_header_is_sensitive_and_not_in_the_url() {
    const KEY: &str = "Synthetic-Local-Header-0123456789";
    let settings = resolve_google_ai_config(
        &Default::default(),
        Some(&json!({
            "apiKey": KEY, "baseUrl": "http://127.0.0.1:8080/synthetic-prefix/",
        })),
    )
    .unwrap();
    let body: MessagesRequest = serde_json::from_value(json!({
        "model": "google-ai/gemini-4-neon", "messages": [{"role":"user", "content":"synthetic"}],
        "max_tokens": 64,
    }))
    .unwrap();
    let prepared = prepare_request(&body, &settings, "gemini-4-neon").unwrap();
    let request = outbound_request(
        &Client::new(),
        &settings,
        settings.api_key.as_ref().unwrap(),
        &prepared,
    )
    .unwrap();
    let key = &request.headers()[KEY_HEADER];
    assert_eq!(key, KEY);
    assert!(key.is_sensitive());
    assert_eq!(
        request.url().path(),
        "/synthetic-prefix/v1beta/interactions"
    );
    assert!(request.url().query().is_none());
    assert!(!format!("{request:?}").contains(KEY));
}

#[test]
fn version_settings_select_the_request_endpoint() {
    let body: MessagesRequest = serde_json::from_value(json!({
        "model": "google-ai/gemini-4-neon", "messages": [{"role":"user", "content":"synthetic"}],
        "max_tokens": 64,
    }))
    .unwrap();
    for (overrides, version, expected) in [
        (None, None, "/synthetic-prefix/v1beta/interactions"),
        (Some("v1"), None, "/synthetic-prefix/v1/interactions"),
        (None, Some("v1"), "/synthetic-prefix/v1/interactions"),
    ] {
        let env = overrides
            .map(|value| [("CCP_GOOGLE_AI_API_VERSION".to_owned(), value.to_owned())].into())
            .unwrap_or_default();
        let mut file =
            json!({"apiKey":"synthetic-key", "baseUrl":"http://127.0.0.1:8080/synthetic-prefix"});
        if let Some(version) = version {
            file["apiVersion"] = json!(version);
        }
        let settings = resolve_google_ai_config(&env, Some(&file)).unwrap();
        let prepared = prepare_request(&body, &settings, "gemini-4-neon").unwrap();
        let request = outbound_request(
            &Client::new(),
            &settings,
            settings.api_key.as_ref().unwrap(),
            &prepared,
        )
        .unwrap();
        assert_eq!(request.url().path(), expected);
    }
}

fn synthetic_redactor(key: &str) -> Redactor {
    let settings =
        resolve_google_ai_config(&Default::default(), Some(&json!({"apiKey": key}))).unwrap();
    Redactor::new(settings.api_key.as_ref().unwrap())
}

#[test]
fn duplicate_wire_diagnostics_across_retries_are_logged_once_and_scrubbed() {
    const KEY: &str = "Synthetic-Local-Header-0123456789";
    let redactor = synthetic_redactor(KEY);
    let mut log = RequestLog::new(&format!("request-{KEY}"), Some(&redactor));
    log.model_resolved(&format!("model-{}", &KEY[..12]), &redactor);
    let mut seen = DiagnosticLog::default();
    let metadata = WireDiagnostic::UnknownMetadataKey(format!("metadata-{KEY}"));
    let skipped = WireDiagnostic::UnknownSkipped {
        element: "event",
        kind: format!("event-{}", &KEY[..12]),
    };
    let record = seen
        .record(&log, &redactor, 1, Diagnostic::Wire(metadata.clone()))
        .unwrap();
    assert_eq!(record.level, LogLevel::Debug);
    assert_eq!(record.event, "google_ai_unknown_metadata_key");
    assert_eq!(
        Value::Object(record.fields),
        json!({
            "reqId":"request-[redacted]", "model":"model-[redacted]", "name":"metadata-[redacted]",
        })
    );
    assert!(
        seen.record(&log, &redactor, 1, Diagnostic::Wire(metadata.clone()))
            .is_none()
    );
    seen.new_attempt();
    assert!(
        seen.record(&log, &redactor, 2, Diagnostic::Wire(metadata))
            .is_none()
    );
    let record = seen
        .record(&log, &redactor, 2, Diagnostic::Wire(skipped))
        .unwrap();
    assert_eq!(record.level, LogLevel::Warn);
    assert_eq!(record.event, "google_ai_unknown_skipped");
    assert_eq!(record.fields["kind"], "event-[redacted]");
    assert_eq!(record.fields["element"], "event");
}

#[test]
fn suppression_is_once_per_attempt_but_known_diagnostics_stay_deduped() {
    let redactor = synthetic_redactor("Synthetic-Local-Header-0123456789");
    let log = RequestLog::new("synthetic-request", Some(&redactor));
    let mut seen = DiagnosticLog::default();
    let diagnostic = Diagnostic::Wire(WireDiagnostic::UnknownMetadataKey("synthetic_name".into()));
    let record = seen.record(&log, &redactor, 1, diagnostic).unwrap();
    assert_eq!(record.fields["name"], "synthetic_name");
    for attempt in [1, 2] {
        if attempt == 2 {
            seen.new_attempt();
            let diagnostic =
                Diagnostic::Wire(WireDiagnostic::UnknownMetadataKey("synthetic_name".into()));
            assert!(seen.record(&log, &redactor, attempt, diagnostic).is_none());
        }
        let record = seen
            .record(
                &log,
                &redactor,
                attempt,
                Diagnostic::Wire(WireDiagnostic::Suppressed(2)),
            )
            .unwrap();
        assert_eq!(record.level, LogLevel::Debug);
        assert_eq!(record.event, "google_ai_diagnostics_suppressed");
        assert_eq!(
            Value::Object(record.fields),
            json!({
                "reqId": "synthetic-request", "attempt": attempt, "count": 2,
            })
        );
        assert!(
            seen.record(
                &log,
                &redactor,
                attempt,
                Diagnostic::Wire(WireDiagnostic::Suppressed(3))
            )
            .is_none()
        );
    }
}

#[test]
fn request_and_terminal_failure_records_contain_only_safe_fields() {
    let log = RequestLog::new("synthetic-request", None);
    let records = log.request_records(&RequestDiagnostics {
        foreign_thinking_dropped: 2,
        missing_tool_results: 1,
        missing_thought: Some(MissingThoughtPolicy::SendAsIs),
        dropped_fields: vec!["synthetic_field"],
        ..RequestDiagnostics::default()
    });
    assert_eq!(
        records
            .iter()
            .map(|record| record.event)
            .collect::<Vec<_>>(),
        [
            "google_ai_foreign_thinking_dropped",
            "google_ai_history_downgrade",
            "google_ai_history_repair",
            "google_ai_request_field_dropped",
        ]
    );
    assert!(
        records
            .iter()
            .all(|record| record.fields["reqId"] == "synthetic-request")
    );
    for (attempt, kind) in [(0, "invalid_request_error"), (2, "broken")] {
        let record = log.failure(kind, attempt);
        assert_eq!(record.level, LogLevel::Warn);
        assert_eq!(record.event, "google_ai_stream_failed");
        assert_eq!(
            Value::Object(record.fields),
            json!({
                "reqId":"synthetic-request", "kind":kind,"attempt":attempt,
            })
        );
    }
}

#[test]
fn overflow_detection_does_not_depend_on_the_shared_decoders_error_prose() {
    assert!(!include_str!("client.rs").contains("Grok SSE frame exceeds the size limit"));
}

#[test]
fn provider_asserts_its_own_redirect_policy() {
    assert!(include_str!("mod.rs").contains(".redirect(reqwest::redirect::Policy::none())"));
}
