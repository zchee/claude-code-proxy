use std::collections::HashMap;

use super::*;
use crate::providers::google_ai::{config::resolve_google_ai_config, translate::envelope};
use crate::traffic::redact_traffic;

const SYNTHETIC_KEY: &str = "Synthetic+Key-0123456789abcdef";
const SYNTHETIC_PREFIX: &str = "Synthetic+Ke";

fn redactor_for(key: &str) -> Redactor {
    let config = resolve_google_ai_config(&HashMap::new(), Some(&json!({"apiKey": key}))).unwrap();
    Redactor::new(config.api_key.as_ref().unwrap())
}

#[test]
fn redactor_debug_does_not_show_the_key_or_its_prefix() {
    let redactor = redactor_for(SYNTHETIC_KEY);
    let debug = format!("{redactor:?}");

    assert_eq!(debug, "Redactor(<redacted>)");
    assert!(!debug.contains(SYNTHETIC_KEY));
    assert!(!debug.contains(SYNTHETIC_PREFIX));
}

#[test]
fn upstream_redacts_signatures_inline_media_and_envelopes_at_any_depth() {
    let redactor = redactor_for(SYNTHETIC_KEY);
    let value = json!({
        "signature": "synthetic-top-level-signature",
        "steps": [
            {"type": "synthetic_unknown_step", "signature": "opaque", "data": "kept",
                "future": [[{"signature": {"hidden": [1, true]}, "other": null}]]},
            {"type": "image", "mime_type": "image/png", "data": "synthetic-image"},
            {"type": "audio", "data": "synthetic-audio"},
            {"type": "video", "data": [1, 2]},
            {"type": "document", "data": "synthetic-document"},
            {"type": "function_call", "arguments": {"data": "kept"}},
            {"type": "text", "data": "also kept"},
            ["ccp:synthetic-other:v1:opaque", "in prose: ccp:marker", 4, false]
        ]
    });

    assert_eq!(
        redactor.upstream(&value),
        json!({
            "signature": "[redacted]",
            "steps": [
                {"type": "synthetic_unknown_step", "signature": "[redacted]", "data": "kept",
                    "future": [[{"signature": "[redacted]", "other": null}]]},
                {"type": "image", "mime_type": "image/png", "data": "[redacted]"},
                {"type": "audio", "data": "[redacted]"},
                {"type": "video", "data": "[redacted]"},
                {"type": "document", "data": "[redacted]"},
                {"type": "function_call", "arguments": {"data": "kept"}},
                {"type": "text", "data": "also kept"},
                ["[redacted]", "in prose: ccp:marker", 4, false]
            ]
        })
    );
}

#[test]
fn upstream_and_capture_scrub_every_spelling_of_the_key_and_prefix_in_strings_and_keys() {
    let redactor = redactor_for(SYNTHETIC_KEY);
    let lowercase = SYNTHETIC_KEY.to_ascii_lowercase();
    let lowercase_prefix = SYNTHETIC_PREFIX.to_ascii_lowercase();
    for secret in [
        SYNTHETIC_KEY,
        SYNTHETIC_PREFIX,
        &lowercase,
        &lowercase_prefix,
        &SYNTHETIC_KEY.replace('S', "%53").replace('+', "%2B"),
        &SYNTHETIC_PREFIX.replace('S', "%53").replace('+', "%2b"),
        &lowercase.replace('s', "%73").replace('+', "%2b"),
        &lowercase_prefix.replace('s', "%73").replace('+', "%2B"),
    ] {
        let value = json!({"outer": [[{
            (format!("key {secret}!")): [format!("value {secret}!"), {"kept": 14}],
            "kept": false
        }]]});
        let expected = json!({"outer": [[{
            "key [redacted]!": ["value [redacted]!", {"kept": 14}], "kept": false
        }]]});

        assert_eq!(
            redactor.upstream(&value),
            expected,
            "synthetic form: {secret}"
        );
        assert_eq!(
            redactor.capture(&value),
            expected,
            "synthetic form: {secret}"
        );
    }
}

#[test]
fn capture_leaves_nonsecret_signatures_media_and_envelopes_alone() {
    let redactor = redactor_for(SYNTHETIC_KEY);
    let value = json!({"items": [
        {"type": "thought", "signature": "synthetic-opaque-signature", "other": SYNTHETIC_KEY},
        {"type": "image", "data": "synthetic-image"},
        "ccp:synthetic-other:v1:opaque"
    ]});
    let expected = json!({"items": [
        {"type": "thought", "signature": "synthetic-opaque-signature", "other": "[redacted]"},
        {"type": "image", "data": "synthetic-image"},
        "ccp:synthetic-other:v1:opaque"
    ]});

    assert_eq!(redactor.capture(&value), expected);
}

#[test]
fn text_scrubs_keys_credentials_and_encoded_runs_then_bounds_output() {
    let redactor = redactor_for(SYNTHETIC_KEY);
    let encoded_run = "QUJD".repeat(20);
    let prefix = "here is ";
    let text = format!(
        "{prefix}{SYNTHETIC_KEY} {SYNTHETIC_PREFIX} ya29.c.synthetic {encoded_run} {}",
        "plain words ".repeat(10_000)
    );

    let actual = redactor.text(&text);

    assert!(actual.starts_with("here is [redacted] [redacted] [redacted] [redacted len=80] "));
    assert!(!actual.contains(SYNTHETIC_PREFIX));
    assert_eq!(actual.chars().count(), 500);
}

#[test]
fn plain_replaces_only_secrets_preserving_long_text_and_unrelated_encodings_byte_for_byte() {
    let redactor = redactor_for(SYNTHETIC_KEY);
    let long_text = "多バイト text\n".repeat(6_000);
    let data = "QUJD".repeat(20);
    let encoded_key = SYNTHETIC_KEY.replace('+', "%2b");
    let unchanged = "ya29.c.synthetic | person@example.test | %25%2B\r\n";
    let text =
        format!("{long_text}{SYNTHETIC_KEY}|{encoded_key}|{SYNTHETIC_PREFIX}|{data}|{unchanged}");

    assert_eq!(
        redactor.plain(&text),
        format!("{long_text}[redacted]|[redacted]|[redacted]|{data}|{unchanged}")
    );
}

#[test]
fn keys_with_literal_percent_signs_are_redacted_verbatim_and_once_percent_encoded() {
    let key = "Synthetic%Key+Percent%End-0123456789";
    let prefix = "Synthetic%Ke";
    let redactor = redactor_for(key);
    let all_bytes_encoded =
        |text: &str| -> String { text.bytes().map(|byte| format!("%{byte:02X}")).collect() };
    let expected = "[redacted] and [redacted] beside %25";
    for (echoed_key, echoed_prefix) in [
        (key.to_owned(), prefix.to_owned()),
        (key.replace('%', "%25"), prefix.replace('%', "%25")),
        (all_bytes_encoded(key), all_bytes_encoded(prefix)),
        (
            key.to_ascii_lowercase().replace('%', "%25"),
            prefix.to_ascii_lowercase().replace('%', "%25"),
        ),
    ] {
        let text = format!("{echoed_key} and {echoed_prefix} beside %25");
        assert_eq!(redactor.plain(&text), expected);
        assert_eq!(redactor.text(&text), expected);
        assert_eq!(
            redactor.upstream(&json!({(echoed_key): echoed_prefix})),
            json!({"[redacted]": "[redacted]"})
        );
    }
}

#[test]
fn keys_without_percent_signs_do_not_add_escaped_percent_variants() {
    let redactor = redactor_for(SYNTHETIC_KEY);

    assert!(redactor.0.escaped_percent.is_none());
}

#[test]
fn short_keys_use_the_whole_key_as_the_prefix() {
    let redactor = redactor_for("Short-Key");

    assert_eq!(
        redactor.plain("Short-Key short-key Shor"),
        "[redacted] [redacted] Shor"
    );
}

#[test]
fn complete_json_error_body_sanitizes_message_code_nested_details_and_keys() {
    let redactor = redactor_for(SYNTHETIC_KEY);
    let body = serde_json::to_vec(&json!({
        "error": {
            "message": format!("invalid {SYNTHETIC_KEY}"),
            "code": SYNTHETIC_PREFIX,
            "details": [{(SYNTHETIC_KEY): ["person@example.test", "ya29.c.synthetic", 5]}]
        }
    }))
    .unwrap();

    assert_eq!(
        redactor.error_body(&body, true),
        json!({"error": {
            "message": "invalid [redacted]",
            "code": "[redacted]",
            "details": [{"[redacted]": ["[redacted]", "[redacted]", 5]}]
        }})
    );
}

#[test]
fn non_json_or_incomplete_error_bodies_record_only_length_and_completeness() {
    let redactor = redactor_for(SYNTHETIC_KEY);
    let valid_json = format!(r#"{{"message":"{SYNTHETIC_KEY}"}}"#);
    let malformed_json = format!(r#"{{"message":"{SYNTHETIC_PREFIX}""#);
    for (body, complete) in [
        (SYNTHETIC_KEY, true),
        (malformed_json.as_str(), true),
        (valid_json.as_str(), false),
        (malformed_json.as_str(), false),
    ] {
        assert_eq!(
            redactor.error_body(body.as_bytes(), complete),
            json!({"bytes": body.len(), "complete": complete})
        );
    }
}

#[test]
fn upstream_capture_hides_valid_malformed_and_legacy_envelopes_before_shared_redaction() {
    let redactor = redactor_for(SYNTHETIC_KEY);
    let step = json!({"type": "thought", "signature": "synthetic-thought"});
    let valid = envelope::encode_envelope("gemini-test", &step, 1024).unwrap();
    let upstream = json!({"items": [
        {"type": "synthetic_future_step", "signature": valid},
        ["ccp:google-ai:v2:malformed", "ccp:google-ai:v1:gemini-test:synthetic-legacy"],
    ]});

    assert_eq!(
        redact_traffic(&redactor.upstream(&upstream)),
        json!({"items": [
            {"type": "synthetic_future_step", "signature": "[redacted]"},
            ["[redacted]", "[redacted]"],
        ]})
    );
}

#[test]
fn only_config_and_the_redactor_can_read_the_raw_key_in_provider_code() {
    for (path, source) in [
        ("mod.rs", include_str!("mod.rs")),
        ("client.rs", include_str!("client.rs")),
        ("errors.rs", include_str!("errors.rs")),
    ] {
        assert!(!source.contains(".secret()"), "raw key accessed in {path}");
    }
}
