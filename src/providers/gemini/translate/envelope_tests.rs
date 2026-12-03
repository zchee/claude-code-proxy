use serde_json::json;

use super::*;

const MODEL: &str = "gemini-test";
const CAP: usize = 4096;
const MARKER: &str = "synthetic-private-thought-content";

#[test]
fn round_trip_preserves_the_entire_step_and_summary_presence() {
    let steps = [
        json!({
            "type": "thought",
            "signature": "synthetic-signature",
            "summary": [
                {"type": "text", "text": "考える 🐱"},
                {"type": "future", "nested": {"data": [null, false, -37]}}
            ],
            "future": {"decimal": 1.25, "wide_integer": u64::MAX}
        }),
        json!({"type": "thought", "signature": "synthetic-signature"}),
        json!({"type": "thought", "signature": "synthetic-signature", "summary": []}),
    ];

    let decoded = steps.each_ref().map(|step| {
        let signature = encode_envelope(MODEL, step, CAP).unwrap();
        decode_envelope(&signature, CAP).unwrap().unwrap()
    });

    for (envelope, step) in decoded.iter().zip(&steps) {
        assert_eq!(envelope.model, MODEL);
        assert_eq!(&envelope.step, step);
    }
    assert!(decoded[1].step.get("summary").is_none());
    assert_eq!(decoded[2].step["summary"], json!([]));
}

#[test]
fn round_trip_keeps_the_reserved_raw_value_key_literal() {
    let step = json!({
        "type": "thought",
        "$serde_json::private::RawValue": "{}",
        "nested": [{"z": true, "$serde_json::private::RawValue": {"data": MARKER}}]
    });
    let key = "$serde_json::private::RawValue";
    assert_eq!(step.as_object().unwrap().keys().next().unwrap(), key);
    assert_eq!(
        step["nested"][0]
            .as_object()
            .unwrap()
            .keys()
            .next()
            .unwrap(),
        key
    );

    let signature = encode_envelope(MODEL, &step, CAP).unwrap();
    let decoded = decode_envelope(&signature, CAP).unwrap().unwrap();

    assert_eq!(decoded.step, step);
}

#[test]
fn literal_json_keeps_the_reserved_key_after_another_key() {
    let input = br#"{"!first":null,"$serde_json::private::RawValue":"{}"}"#;
    let expected = json!({"!first":null,"$serde_json::private::RawValue":"{}"});

    assert_eq!(parse_literal_json(input).unwrap(), expected);
}

#[test]
fn literal_json_rejects_duplicate_keys_with_different_escaping() {
    let input = br#"{"a":1,"\u0061":2}"#;

    assert_eq!(parse_literal_json(input), Err(EnvelopeError::DuplicateKey));
}

#[test]
fn literal_json_matches_stock_values_for_scalars_and_empty_containers() {
    for input in [
        "null",
        "true",
        "false",
        "-42",
        "18446744073709551615",
        "-1.25e-3",
        r#""plain""#,
        r#""escaped \u263a""#,
        "{}",
        "[]",
    ] {
        assert_eq!(
            parse_literal_json(input.as_bytes()).unwrap(),
            serde_json::from_str::<Value>(input).unwrap(),
            "{input}"
        );
    }
}

#[test]
fn encoder_rejects_steps_deeper_than_the_envelope_decoder_can_read() {
    // The parser accepts 127 nested containers; the wrapper and step take two.
    let nested = (0..125).fold(json!(MARKER), |value, _| Value::Array(vec![value]));
    let deepest = json!({"nested": nested});
    let too_deep = json!({"nested": [nested]});

    let signature = encode_envelope(MODEL, &deepest, CAP).unwrap();
    let decoded = decode_envelope(&signature, CAP).unwrap().unwrap();
    assert_eq!(decoded.step, deepest);

    let step_json = too_deep.to_string();
    assert_eq!(parse_literal_json(step_json.as_bytes()).unwrap(), too_deep);
    let (signature, payload) = signed_payload(&format!(
        r#"{{"v":2,"model":"{MODEL}","step":{step_json}}}"#
    ));
    assert_safe_error(
        encode_envelope(MODEL, &too_deep, CAP).unwrap_err(),
        "not_round_trippable",
        &payload,
    );
    assert_rejected(&signature, CAP, "invalid_json", &payload);
}

#[test]
fn round_trip_preserves_json_number_values() {
    let step = json!({
        "type": "thought",
        "scores": [51.248_178_375_505_404, -93.311_370_376_880_33],
        "negative_zero": -0.0,
        "exponents": [2.003_039_774_426_776_2e-253, 7.101_215_824_554_616e260],
        "many_digits": 1.234_567_890_123_456_7,
        "max_unsigned": u64::MAX,
        "min_signed": i64::MIN
    });

    let signature = encode_envelope(MODEL, &step, CAP).unwrap();
    let envelope = decode_envelope(&signature, CAP).unwrap().unwrap();

    assert_eq!(envelope.step, step);
    assert!(
        envelope.step["negative_zero"]
            .as_f64()
            .unwrap()
            .is_sign_negative()
    );
}

#[test]
fn encoded_signature_has_the_expected_wire_format_and_depends_on_model_and_step() {
    let step = json!({"type": "thought"});
    let different_step = json!({"type": "thought", "summary": []});

    let signature = encode_envelope(MODEL, &step, CAP).unwrap();
    let different_model = encode_envelope("gemini-other", &step, CAP).unwrap();
    let different_step = encode_envelope(MODEL, &different_step, CAP).unwrap();

    let body = signature.strip_prefix("ccp:gemini:v2:").unwrap();
    assert!(is_gemini_thought_signature(&signature));
    assert_eq!(body.bytes().filter(|&byte| byte == b'.').count(), 1);
    assert!(
        body.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
    );
    let (payload, encoded_checksum) = body.split_once('.').unwrap();
    assert_eq!(
        URL_SAFE_NO_PAD.decode(payload).unwrap(),
        br#"{"v":2,"model":"gemini-test","step":{"type":"thought"}}"#
    );
    assert_eq!(encoded_checksum, "5MVQJafzROd_DXv1p98BZg");
    assert_ne!(signature, different_model);
    assert_ne!(signature, different_step);
}

#[test]
fn foreign_signatures_are_not_decoded_or_subject_to_the_cap() {
    let foreign = [
        "ErUBCkYIBRgCIkA8YWZbVvLuJ5TkyQ6tOl0p3RVb6m0QZ1qA",
        "ccp:gemini:v1:model:opaque",
        "ccp:google-ai:v2:model:opaque",
        "ccp:google-ai-plan:v1:model:opaque",
        "ccp:antigravity:v1:model:opaque",
        "ccp:vertex:v1:model:opaque",
        "ccp:codex:v1:model:opaque",
        "ccp:unknown:v2:opaque",
        "",
        "ccp:gemini:v20:",
        "ccp:gemini:v2",
        "CCP:GEMINI:V2:",
        "ccp:geminiish:v2:opaque",
        " ccp:gemini:v2:opaque",
    ];

    for signature in foreign {
        assert!(!is_gemini_thought_signature(signature), "{signature:?}");
        assert!(
            decode_envelope(signature, 0).unwrap().is_none(),
            "{signature:?}"
        );
    }
}

fn assert_safe_error(error: EnvelopeError, reason: &str, hidden: &str) {
    assert_eq!(error.reason(), reason);
    assert_eq!(error.to_string(), reason);
    assert_eq!(format!("{error:?}"), reason);
    for text in [error.to_string(), format!("{error:?}")] {
        assert!(!text.contains(MARKER), "{reason} exposed plain content");
        assert!(!text.contains(hidden), "{reason} exposed encoded content");
    }
}

fn assert_rejected(signature: &str, cap: usize, reason: &str, hidden: &str) {
    assert!(is_gemini_thought_signature(signature));
    let error = decode_envelope(signature, cap).expect_err(reason);
    assert_safe_error(error, reason, hidden);
}

#[test]
fn malformed_parts_and_corrupted_bytes_are_rejected() {
    fn flip_first_base64_byte(part: &str) -> String {
        let replacement = if part.starts_with('A') { 'B' } else { 'A' };
        format!("{replacement}{}", &part[1..])
    }

    let step = json!({"type": "thought", "signature": MARKER});
    let envelope = encode_envelope(MODEL, &step, CAP).unwrap();
    let body = envelope.strip_prefix(ENVELOPE_PREFIX).unwrap();
    let (payload, digest) = body.split_once('.').unwrap();
    let cases = [
        (payload.to_owned(), "missing_separator"),
        (format!("{body}.extra"), "extra_separator"),
        (format!("{payload}."), "empty_part"),
        (format!(".{digest}"), "empty_part"),
        (format!("{payload}*.{digest}"), "invalid_payload_base64"),
        (format!("{payload}=.{digest}"), "invalid_payload_base64"),
        (
            format!("{payload}.*{}", &digest[1..]),
            "invalid_checksum_base64",
        ),
        (format!("{payload}.{digest}="), "invalid_checksum_base64"),
        (format!("{payload}.Zg"), "invalid_checksum_length"),
        (format!("{payload}.{digest}AAAA"), "invalid_checksum_length"),
        (
            format!("{}.{digest}", flip_first_base64_byte(payload)),
            "checksum_mismatch",
        ),
        (
            format!("{payload}.{}", flip_first_base64_byte(digest)),
            "checksum_mismatch",
        ),
    ];

    for (body, reason) in cases {
        assert_rejected(&format!("{ENVELOPE_PREFIX}{body}"), CAP, reason, payload);
    }
}

#[test]
fn bare_prefix_is_owned_and_rejected() {
    assert_rejected(ENVELOPE_PREFIX, CAP, "missing_separator", ENVELOPE_PREFIX);
}

#[test]
fn both_base64_segments_require_canonical_url_safe_no_padding() {
    // Each segment contains '-' and '_' and ends in a partial Base64 group.
    let (signature, _) = signed_payload(&format!(
        r#"{{"v":2,"model":"{MODEL}","step":{{"data":"xxxxx>xx?4","signature":"{MARKER}"}}}}"#
    ));
    assert!(decode_envelope(&signature, CAP).unwrap().is_some());
    let body = signature.strip_prefix(ENVELOPE_PREFIX).unwrap();
    let (payload, digest) = body.split_once('.').unwrap();

    let noncanonical_forms = |part: &str| {
        assert!(part.contains('-') && part.contains('_'));
        let prefix = part.strip_suffix('Q').unwrap();
        [
            format!("{part} "),
            part.replace('-', "+").replace('_', "/"),
            format!("{part}=="),
            // Q and R differ only in an unused bit in the final group.
            format!("{prefix}R"),
        ]
    };
    for altered in noncanonical_forms(payload) {
        assert_rejected(
            &format!("{ENVELOPE_PREFIX}{altered}.{digest}"),
            CAP,
            "invalid_payload_base64",
            &altered,
        );
    }
    for altered in noncanonical_forms(digest) {
        assert_rejected(
            &format!("{ENVELOPE_PREFIX}{payload}.{altered}"),
            CAP,
            "invalid_checksum_base64",
            &altered,
        );
    }
}

fn signed_payload(payload: &str) -> (String, String) {
    let payload_bytes = payload.as_bytes();
    let encoded = URL_SAFE_NO_PAD.encode(payload_bytes);
    let digest = Sha256::digest(payload_bytes);
    let digest = URL_SAFE_NO_PAD.encode(&digest[..16]);
    (format!("{ENVELOPE_PREFIX}{encoded}.{digest}"), encoded)
}

#[test]
fn checksummed_but_invalid_json_payloads_are_rejected() {
    let step = json!({"type": "thought", "signature": MARKER});
    let cases = [
        (format!(r#"{{"step":{step}"#), "invalid_json"),
        (
            format!(r#"{{"v":2,"model":"{MODEL}","step":{step}}} true"#),
            "invalid_json",
        ),
        (json!([step]).to_string(), "invalid_payload_shape"),
        (
            json!({"v": 2, "model": MODEL, "step": step, "extra": MARKER}).to_string(),
            "invalid_payload_shape",
        ),
        (
            json!({"v": 1, "model": MODEL, "step": step}).to_string(),
            "invalid_version",
        ),
        (
            json!({"v": "2", "model": MODEL, "step": step}).to_string(),
            "invalid_version",
        ),
        (
            json!({"v": 2.0, "model": MODEL, "step": step}).to_string(),
            "invalid_version",
        ),
        (
            json!({"model": MODEL, "step": step}).to_string(),
            "invalid_version",
        ),
        (
            json!({"v": 2, "model": [MARKER], "step": step}).to_string(),
            "invalid_model",
        ),
        (json!({"v": 2, "step": step}).to_string(), "invalid_model"),
        (json!({"v": 2, "model": MARKER}).to_string(), "missing_step"),
        (
            json!({"v": 2, "model": MODEL, "step": [MARKER]}).to_string(),
            "invalid_step",
        ),
    ];

    for (json, reason) in cases {
        let (signature, encoded_payload) = signed_payload(&json);
        assert_rejected(&signature, CAP, reason, &encoded_payload);
    }
}

#[test]
fn checksummed_duplicate_keys_are_rejected() {
    let step = json!({"type": "thought", "signature": MARKER});
    let cases = [
        format!(r#"{{"v":1,"v":2,"model":"{MODEL}","step":{step}}}"#),
        format!(r#"{{"v":2,"model":0,"model":"{MODEL}","step":{step}}}"#),
        format!(r#"{{"v":2,"model":"{MODEL}","step":0,"step":{step}}}"#),
        format!(r#"{{"v":2,"model":"{MODEL}","step":{{"{MARKER}":0,"{MARKER}":1}}}}"#),
        format!(r#"{{"v":2,"model":"{MODEL}","step":{{"nested":[{{"key":0,"key":1}}]}}}}"#),
    ];

    for json in cases {
        let (signature, payload) = signed_payload(&json);
        assert_rejected(&signature, CAP, "duplicate_key", &payload);
    }
}

#[test]
fn oversized_malformed_envelope_is_rejected_before_decoding() {
    let body = format!("{MARKER}*.**");
    let signature = format!("{ENVELOPE_PREFIX}{body}");

    assert_rejected(
        &signature,
        signature.len(),
        "invalid_checksum_base64",
        &body,
    );
    assert_rejected(&signature, signature.len() - 1, "too_large", &body);
}

#[test]
fn thought_envelope_debug_excludes_model_and_step_content() {
    let step = json!({"thought_field": MARKER});
    let signature = encode_envelope(MODEL, &step, CAP).unwrap();
    let decoded = decode_envelope(&signature, CAP).unwrap().unwrap();

    assert_eq!(format!("{decoded:?}"), "ThoughtEnvelope { .. }");
}

#[test]
fn cap_measures_full_signature_bytes_and_is_inclusive() {
    let step = json!({"type": "thought", "signature": MARKER, "summary": "考える"});
    let signature = encode_envelope(MODEL, &step, CAP).unwrap();
    let cap = signature.len();
    let (payload, _) = signature
        .strip_prefix(ENVELOPE_PREFIX)
        .unwrap()
        .split_once('.')
        .unwrap();

    let encoded = encode_envelope(MODEL, &step, cap).unwrap();
    let decoded = decode_envelope(&signature, cap).unwrap().unwrap();
    let encode_error = encode_envelope(MODEL, &step, cap - 1).unwrap_err();

    assert_eq!(encoded, signature);
    assert_eq!(decoded.step, step);
    assert_safe_error(encode_error, "too_large", payload);
    assert_rejected(&signature, cap - 1, "too_large", payload);
}

#[test]
fn encoder_rejects_a_non_object_without_exposing_content() {
    let step = json!([MARKER]);

    let error = encode_envelope(MODEL, &step, CAP).unwrap_err();

    assert_safe_error(
        error,
        "invalid_step",
        &URL_SAFE_NO_PAD.encode(step.to_string()),
    );
    // Serialization of an in-memory Value into a Vec has no failing I/O path;
    // the defensive error label must nevertheless remain content-free.
    assert_safe_error(
        EnvelopeError::SerializationFailed,
        "serialization_failed",
        &URL_SAFE_NO_PAD.encode(step.to_string()),
    );
}

#[test]
fn large_thought_threshold_is_a_quarter_of_the_cap_rounded_down() {
    assert_eq!(large_thought_threshold(1024 * 1024), 256 * 1024);
    assert_eq!(large_thought_threshold(11), 2);
    assert_eq!(large_thought_threshold(0), 0);
}

#[test]
fn display_text_concatenates_summary_elements_but_replay_keeps_the_original() {
    let step = json!({"type": "thought", "summary": [
        {"type": "text", "text": "前"},
        {"type": "image", "data": "synthetic-image-data"},
        {"type": "audio", "text": "not displayed"},
        {"type": "text", "text": "後"},
        {"type": "text", "text": null},
        {"text": "missing type"},
        null
    ]});

    let text = display_text(&step);
    let envelope = encode_envelope(MODEL, &step, CAP).unwrap();
    let replayed = decode_envelope(&envelope, CAP).unwrap().unwrap();

    assert_eq!(text, "前[image summary][audio summary]後");
    assert_eq!(replayed.step, step);
    assert!(display_text(&json!({"type": "thought"})).is_empty());
    assert!(display_text(&json!({"summary": []})).is_empty());
    assert!(display_text(&json!({"summary": "not an array"})).is_empty());
}
