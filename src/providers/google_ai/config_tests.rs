use serde_json::json;

use super::*;

fn env(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|(name, value)| ((*name).into(), (*value).into()))
        .collect()
}

#[test]
fn resolves_key_in_proxy_env_gemini_env_then_file_order() {
    let file = json!({
        "apiKey": "synthetic-file-key",
        "baseUrl": "http://127.0.0.1:8080/relay",
        "dropSchemaKeywords": ["minimum"],
    });
    for (pairs, expected, source) in [
        (
            &[
                ("CCP_GOOGLE_AI_API_KEY", "synthetic-proxy-env-key"),
                ("GEMINI_API_KEY", "synthetic-gemini-env-key"),
            ][..],
            "synthetic-proxy-env-key",
            ApiKeySource::ProxyEnv,
        ),
        (
            &[
                ("CCP_GOOGLE_AI_API_KEY", "   "),
                ("GEMINI_API_KEY", "synthetic-gemini-env-key"),
            ][..],
            "synthetic-gemini-env-key",
            ApiKeySource::GeminiEnv,
        ),
        (&[][..], "synthetic-file-key", ApiKeySource::File),
    ] {
        let settings = resolve_google_ai_config(&env(pairs), Some(&file)).unwrap();

        assert_eq!(settings.api_key_source, Some(source));
        assert_eq!(settings.api_key.as_ref().unwrap().0, expected);
        let debug = format!("{settings:?}");
        assert!(debug.contains("<redacted>"));
        assert!(debug.contains("base_url: \"http://127.0.0.1:8080/relay\""));
        assert!(debug.contains("drop_schema_keywords: [\"minimum\"]"));
        assert!(!debug.contains(expected));
        assert!(!debug.contains(&expected[..12]));
    }
}

#[test]
fn key_accessors_return_the_resolved_key_with_a_sensitive_header_and_safe_debug() {
    let synthetic_key = "Synthetic+Gemini-Key-0123456789";
    let file = json!({"apiKey": format!("  {synthetic_key}  ")});
    let config = resolve_google_ai_config(&HashMap::new(), Some(&file)).unwrap();
    let key = config.api_key.as_ref().unwrap();
    let header = key.header_value();

    assert_eq!(key.secret(), synthetic_key);
    assert_eq!(header.as_bytes(), synthetic_key.as_bytes());
    assert!(header.is_sensitive());
    assert_eq!(format!("{key:?}"), "<redacted>");
    let config_debug = format!("{config:?}");
    assert!(!config_debug.contains(synthetic_key));
    assert!(!config_debug.contains(&synthetic_key[..12]));
}

#[test]
fn rejects_header_incompatible_api_keys_by_source_without_echoing_values() {
    for (source, key) in [
        ("CCP_GOOGLE_AI_API_KEY", "synthetic-newline\n"),
        ("GEMINI_API_KEY", "synthetic\0control"),
        ("googleAi.apiKey", "synthetic\r\ncontrol"),
        ("googleAi.apiKey", "synthetic-non-ascii-é"),
    ] {
        let (env, file) = if source == "googleAi.apiKey" {
            (HashMap::new(), json!({"apiKey": key}))
        } else {
            (
                env(&[(source, key)]),
                json!({"apiKey": "synthetic-fallback"}),
            )
        };
        let error = resolve_google_ai_config(&env, Some(&file))
            .unwrap_err()
            .to_string();
        assert!(error.contains(source));
        assert!(error.contains("HTTP header value"));
        assert!(!error.contains(key));
        assert!(!error.contains("synthetic"));
    }

    let file = json!({"apiKey": "  synthetic-printable-key  "});
    let settings = resolve_google_ai_config(&HashMap::new(), Some(&file)).unwrap();
    assert_eq!(settings.api_key.unwrap().0, "synthetic-printable-key");
}

#[test]
fn debug_redacts_keys_also_present_in_other_settings() {
    let key = "synthetic-file-key";
    let prefix = &key[..12];
    let file = json!({
        "apiKey": key,
        "baseUrl": format!("http://127.0.0.1:8080/{key}"),
        "dropSchemaKeywords": ["minimum", prefix],
    });
    let config = resolve_google_ai_config(&HashMap::new(), Some(&file)).unwrap();
    let debug = format!("{config:?}");
    assert!(debug.contains("http://127.0.0.1:8080/[redacted]"));
    assert!(debug.contains("drop_schema_keywords: [\"minimum\", \"[redacted]\"]"));
    assert!(!debug.contains(key));
    assert!(!debug.contains(prefix));
}

#[test]
fn ignores_the_generic_google_api_key() {
    let env = env(&[("GOOGLE_API_KEY", "synthetic-ignored-key")]);
    let settings = resolve_google_ai_config(&env, None).unwrap();
    assert!(settings.api_key.is_none());
    assert_eq!(settings.api_key_source, None);

    let file = json!({"apiKey": "synthetic-file-key"});
    let settings = resolve_google_ai_config(&env, Some(&file)).unwrap();
    assert_eq!(settings.api_key_source, Some(ApiKeySource::File));
}

#[test]
fn defaults_without_a_file_or_env() {
    let settings = resolve_google_ai_config(&HashMap::new(), None).unwrap();

    assert_eq!(
        settings.base_url.as_str(),
        "https://generativelanguage.googleapis.com/"
    );
    assert_eq!(settings.api_version, ApiVersion::V1Beta);
    assert_eq!(settings.start_timeout, Duration::from_secs(300));
    assert_eq!(settings.unknown_policy, UnknownPolicy::Fail);
    assert!(settings.drop_schema_keywords.is_empty());
    assert!(settings.upstream_streaming);
    assert_eq!(settings.max_thought_bytes, 1024 * 1024);
}

#[test]
fn resolves_supported_overrides_from_json_and_prefers_env() {
    let file = json!({
        "baseUrl": "http://127.0.0.1:3000/api",
        "apiVersion": "v1",
        "startTimeoutSecs": 900,
        "unknownPolicy": "skip",
        "dropSchemaKeywords": ["oneOf", "$defs"],
        "upstreamStreaming": false,
        "maxThoughtBytes": 8388608,
    });
    let overrides = env(&[
        ("CCP_GOOGLE_AI_BASE_URL", "http://[::1]:4000/internal"),
        ("CCP_GOOGLE_AI_API_VERSION", "v1beta"),
        ("CCP_GOOGLE_AI_START_TIMEOUT_SECS", "30"),
        ("CCP_GOOGLE_AI_UNKNOWN_POLICY", "fail"),
        ("CCP_GOOGLE_AI_DROP_SCHEMA_KEYWORDS", " minimum, pattern "),
        ("CCP_GOOGLE_AI_UPSTREAM_STREAMING", "1"),
        ("CCP_GOOGLE_AI_MAX_THOUGHT_BYTES", "1"),
    ]);

    let settings = resolve_google_ai_config(&HashMap::new(), Some(&file)).unwrap();
    assert_eq!(settings.base_url.as_str(), "http://127.0.0.1:3000/api");
    assert_eq!(settings.api_version, ApiVersion::V1);
    assert_eq!(settings.start_timeout, Duration::from_secs(900));
    assert_eq!(settings.unknown_policy, UnknownPolicy::Skip);
    assert_eq!(settings.drop_schema_keywords, ["oneOf", "$defs"]);
    assert!(!settings.upstream_streaming);
    assert_eq!(settings.max_thought_bytes, 8 * 1024 * 1024);

    let settings = resolve_google_ai_config(&overrides, Some(&file)).unwrap();
    assert_eq!(settings.base_url.as_str(), "http://[::1]:4000/internal");
    assert_eq!(settings.api_version, ApiVersion::V1Beta);
    assert_eq!(settings.start_timeout, Duration::from_secs(30));
    assert_eq!(settings.unknown_policy, UnknownPolicy::Fail);
    assert_eq!(settings.drop_schema_keywords, ["minimum", "pattern"]);
    assert!(settings.upstream_streaming);
    assert_eq!(settings.max_thought_bytes, 1);
}

#[test]
fn invalid_api_version_retains_the_validation_message() {
    for (overrides, file, expected) in [
        (
            env(&[("CCP_GOOGLE_AI_API_VERSION", "v2")]),
            json!({}),
            "Invalid Gemini API setting CCP_GOOGLE_AI_API_VERSION: must be v1 or v1beta",
        ),
        (
            HashMap::new(),
            json!({"apiVersion":"v2"}),
            "Invalid Gemini API setting googleAi.apiVersion: must be v1 or v1beta",
        ),
    ] {
        assert_eq!(
            resolve_google_ai_config(&overrides, Some(&file))
                .unwrap_err()
                .to_string(),
            expected
        );
    }
}

#[test]
fn schema_keyword_lists_accept_empty_overrides_and_reject_empty_members() {
    let file = json!({"dropSchemaKeywords": ["minimum"]});
    let settings = resolve_google_ai_config(
        &env(&[("CCP_GOOGLE_AI_DROP_SCHEMA_KEYWORDS", "")]),
        Some(&file),
    )
    .unwrap();
    assert!(settings.drop_schema_keywords.is_empty());

    let settings =
        resolve_google_ai_config(&HashMap::new(), Some(&json!({"dropSchemaKeywords": []})))
            .unwrap();
    assert!(settings.drop_schema_keywords.is_empty());

    let error = resolve_google_ai_config(
        &env(&[("CCP_GOOGLE_AI_DROP_SCHEMA_KEYWORDS", "minimum, ,pattern")]),
        Some(&file),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("CCP_GOOGLE_AI_DROP_SCHEMA_KEYWORDS: must contain only non-empty strings")
    );

    let error = resolve_google_ai_config(
        &HashMap::new(),
        Some(&json!({"dropSchemaKeywords": ["minimum", " ", "pattern"]})),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("googleAi.dropSchemaKeywords: must contain only non-empty strings"));
}

#[test]
fn rejects_invalid_settings_without_echoing_input() {
    for (field, value) in [
        ("apiKey", json!(["synthetic-sensitive-value"])),
        ("baseUrl", json!(["synthetic-sensitive-value"])),
        ("apiVersion", json!("synthetic-sensitive-value")),
        ("startTimeoutSecs", json!(29)),
        ("startTimeoutSecs", json!(901)),
        ("startTimeoutSecs", json!("30")),
        ("unknownPolicy", json!("synthetic-sensitive-value")),
        ("dropSchemaKeywords", json!(["valid", 42])),
        ("dropSchemaKeywords", json!([""])),
        ("upstreamStreaming", json!("false")),
        ("maxThoughtBytes", json!(0)),
        ("maxThoughtBytes", json!(8388609)),
    ] {
        let file = json!({(field): value});
        let error = resolve_google_ai_config(&HashMap::new(), Some(&file))
            .unwrap_err()
            .to_string();
        assert!(error.contains(&format!("googleAi.{field}")), "{error}");
        assert!(!error.contains("synthetic-sensitive"));
    }
    for (name, value) in [
        ("CCP_GOOGLE_AI_API_VERSION", "v2"),
        ("CCP_GOOGLE_AI_START_TIMEOUT_SECS", "-1"),
        ("CCP_GOOGLE_AI_UNKNOWN_POLICY", "synthetic-sensitive-value"),
        ("CCP_GOOGLE_AI_UPSTREAM_STREAMING", "maybe"),
        ("CCP_GOOGLE_AI_MAX_THOUGHT_BYTES", "8388609"),
    ] {
        let error = resolve_google_ai_config(&env(&[(name, value)]), Some(&json!({})))
            .unwrap_err()
            .to_string();
        assert!(error.contains(name), "{error}");
        assert!(!error.contains("synthetic-sensitive"));
    }
}

#[test]
fn rejects_only_exact_legacy_setting_names() {
    for (field, name, replacement) in LEGACY_SETTINGS {
        for value in [
            json!(null),
            json!(false),
            json!({"secret": "synthetic-legacy-value"}),
        ] {
            let error = resolve_google_ai_config(&HashMap::new(), Some(&json!({(field): value})))
                .unwrap_err()
                .to_string();
            assert!(error.contains(&format!("googleAi.{field}")), "{error}");
            assert!(error.contains(&format!("antigravity.{field}")), "{error}");
            assert!(error.contains("Gemini API uses an API key"), "{error}");
            assert!(!error.contains("synthetic-legacy"));
        }
        let error = resolve_google_ai_config(&env(&[(name, "")]), None)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(name) && error.contains(replacement),
            "{error}"
        );
    }

    let file = json!({"clientIdx": true, "clientSecrets": null, "userAgents": {}});
    let env = env(&[("CCP_GOOGLE_AI_CLIENT_IDX", "synthetic-near-name")]);
    assert!(resolve_google_ai_config(&env, Some(&file)).is_ok());
}

#[test]
fn rejects_unsafe_or_old_base_urls_and_accepts_loopback_http() {
    for (url, reason) in [
        ("http://example.com", "loopback"),
        ("http://localhost.example.com", "loopback"),
        ("ftp://localhost", "https"),
        ("https://user@localhost", "user name or password"),
        (
            "https://:synthetic-url-password@localhost",
            "user name or password",
        ),
        ("https://localhost?", "query or fragment"),
        (
            "https://localhost#synthetic-url-fragment",
            "query or fragment",
        ),
        (
            "https://cloudcode-pa.googleapis.com",
            "renamed antigravity provider",
        ),
        (
            "https://DAILY-CLOUDCODE-PA.GOOGLEAPIS.COM.",
            "renamed antigravity provider",
        ),
    ] {
        let error = resolve_google_ai_config(&env(&[("CCP_GOOGLE_AI_BASE_URL", url)]), None)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("CCP_GOOGLE_AI_BASE_URL") && error.contains(reason),
            "{error}"
        );
        assert!(!error.contains("synthetic-url"), "{error}");
    }
    for url in [
        "http://127.0.0.1:8080/relay",
        "http://[::1]:8080",
        "http://localhost.:8080",
        "https://cloudcode-pa.googleapis.com.example.com",
    ] {
        assert!(validate_api_base_url(url).is_ok(), "{url}");
    }
}
