use serde_json::json;

use super::*;

fn env(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|(name, value)| ((*name).into(), (*value).into()))
        .collect()
}

/// The settings `env` and `file` resolve to; panics unless the provider is
/// on and configured correctly.
fn settings(pairs: &[(&str, &str)], file: Option<&Value>) -> OllamaSettings {
    match resolve_ollama_config(&env(pairs), file) {
        Some(Ok(settings)) => settings,
        other => panic!("{pairs:?}, {file:?}: {other:?}"),
    }
}

/// The error `env` and `file` resolve to; panics unless the provider is on
/// with an invalid setting.
fn error(pairs: &[(&str, &str)], file: Option<&Value>) -> ConfigError {
    match resolve_ollama_config(&env(pairs), file) {
        Some(Err(error)) => error,
        other => panic!("{pairs:?}, {file:?}: {other:?}"),
    }
}

#[test]
fn resolves_the_key_from_the_proxy_env_then_the_ollama_env_then_config_json() {
    let file = json!({"apiKey": "synthetic-file-key"});
    for (pairs, expected, source) in [
        (
            &[
                ("CCP_OLLAMA_API_KEY", "synthetic-proxy-env-key"),
                ("OLLAMA_API_KEY", "synthetic-ollama-env-key"),
            ][..],
            "synthetic-proxy-env-key",
            ApiKeySource::ProxyEnv,
        ),
        (
            &[("OLLAMA_API_KEY", "synthetic-ollama-env-key")][..],
            "synthetic-ollama-env-key",
            ApiKeySource::OllamaEnv,
        ),
        (&[][..], "synthetic-file-key", ApiKeySource::File),
    ] {
        let key = settings(pairs, Some(&file)).api_key.unwrap();
        assert_eq!(key.secret(), expected, "{pairs:?}");
        assert_eq!(key.source(), source, "{pairs:?}");
    }
    assert_eq!(ApiKeySource::ProxyEnv.setting(), "CCP_OLLAMA_API_KEY");
    assert_eq!(ApiKeySource::OllamaEnv.setting(), "OLLAMA_API_KEY");
    assert_eq!(ApiKeySource::File.setting(), "ollama.apiKey");

    // No source at all: on, without a key.
    let none = settings(&[], None);
    assert!(none.api_key.is_none());
    assert_eq!(none.base_url, DEFAULT_BASE_URL);
}

#[test]
fn values_of_only_whitespace_count_as_unset() {
    for blank in ["", " ", "\t", " \n "] {
        let file = json!({"apiKey": "synthetic-file-key"});
        let key = settings(
            &[("CCP_OLLAMA_API_KEY", blank), ("OLLAMA_API_KEY", blank)],
            Some(&file),
        )
        .api_key
        .unwrap();
        assert_eq!(key.source(), ApiKeySource::File, "{blank:?}");

        let key = settings(
            &[
                ("CCP_OLLAMA_API_KEY", blank),
                ("OLLAMA_API_KEY", "synthetic-ollama-env-key"),
            ],
            Some(&file),
        )
        .api_key
        .unwrap();
        assert_eq!(key.source(), ApiKeySource::OllamaEnv, "{blank:?}");

        let file = json!({"apiKey": blank, "baseUrl": blank});
        let resolved = settings(
            &[
                ("CCP_OLLAMA_API_KEY", blank),
                ("OLLAMA_API_KEY", blank),
                ("CCP_OLLAMA_BASE_URL", blank),
                ("CCP_OLLAMA_ENABLED", blank),
            ],
            Some(&file),
        );
        assert!(resolved.api_key.is_none(), "{blank:?}");
        assert_eq!(resolved.base_url, DEFAULT_BASE_URL, "{blank:?}");

        let file = json!({"baseUrl": "http://127.0.0.1:11434"});
        let resolved = settings(&[("CCP_OLLAMA_BASE_URL", blank)], Some(&file));
        assert_eq!(resolved.base_url, "http://127.0.0.1:11434", "{blank:?}");
    }
}

#[test]
fn spaces_around_a_key_are_trimmed() {
    let key = settings(&[("CCP_OLLAMA_API_KEY", "  synthetic-spaced-key  ")], None)
        .api_key
        .unwrap();
    assert_eq!(key.secret(), "synthetic-spaced-key");
}

#[test]
fn the_enabled_flag_reads_eight_spellings_in_any_case() {
    for raw in ["1", "true", "yes", "on", "TRUE", " Yes ", "On"] {
        // The variable turns the provider on even when config.json turns it
        // off.
        let file = json!({"enabled": false});
        assert!(
            matches!(
                resolve_ollama_config(&env(&[("CCP_OLLAMA_ENABLED", raw)]), Some(&file)),
                Some(Ok(_))
            ),
            "{raw:?}"
        );
    }
    for raw in ["0", "false", "no", "off", "FALSE", " No ", "OFF"] {
        let file = json!({"enabled": true, "apiKey": "synthetic-file-key"});
        for pairs in [
            &[("CCP_OLLAMA_ENABLED", raw)][..],
            &[
                ("CCP_OLLAMA_ENABLED", raw),
                ("OLLAMA_API_KEY", "synthetic-ollama-env-key"),
            ][..],
        ] {
            assert!(
                resolve_ollama_config(&env(pairs), Some(&file)).is_none(),
                "{pairs:?}"
            );
        }
    }
}

#[test]
fn config_json_decides_when_the_variable_does_not() {
    for (pairs, file, enabled) in [
        (&[][..], None, true),
        (&[][..], Some(json!({})), true),
        (&[][..], Some(json!({"enabled": true})), true),
        (&[][..], Some(json!({"enabled": false})), false),
        // A value the flag does not know is ignored, as for LM Studio.
        (
            &[("CCP_OLLAMA_ENABLED", "maybe")][..],
            Some(json!({"enabled": false})),
            false,
        ),
        (&[("CCP_OLLAMA_ENABLED", "maybe")][..], None, true),
    ] {
        let resolved = resolve_ollama_config(&env(pairs), file.as_ref());
        assert_eq!(resolved.is_some(), enabled, "{pairs:?}, {file:?}");
    }
}

#[test]
fn a_block_or_flag_of_the_wrong_type_is_an_invalid_setting_unless_turned_off() {
    for (file, setting) in [
        (json!("synthetic-wrong-type"), "ollama"),
        (json!(null), "ollama"),
        (json!(["synthetic"]), "ollama"),
        (json!({"enabled": "false"}), "ollama.enabled"),
        (json!({"enabled": 0}), "ollama.enabled"),
        (json!({"enabled": null}), "ollama.enabled"),
        (json!({"apiKey": 42}), "ollama.apiKey"),
        (json!({"apiKey": null}), "ollama.apiKey"),
        (json!({"baseUrl": false}), "ollama.baseUrl"),
    ] {
        let error = error(&[], Some(&file));
        assert_eq!(error.setting, setting, "{file:?}");
        let text = error.to_string();
        assert!(
            text.starts_with(&format!("Invalid Ollama Cloud setting {setting}: ")),
            "{text}"
        );
        assert!(!text.contains("synthetic"), "{text}");

        // Turned off by the variable, the block is not read at all.
        assert!(
            resolve_ollama_config(&env(&[("CCP_OLLAMA_ENABLED", "0")]), Some(&file)).is_none(),
            "{file:?}"
        );
    }

    // A key from the environment is used without reading the one in the
    // file.
    let file = json!({"apiKey": 42});
    let key = settings(
        &[("OLLAMA_API_KEY", "synthetic-ollama-env-key")],
        Some(&file),
    )
    .api_key
    .unwrap();
    assert_eq!(key.source(), ApiKeySource::OllamaEnv);
}

#[test]
fn base_urls_that_could_leak_the_key_or_miss_the_api_are_rejected() {
    for (url, reason) in [
        ("http://example.com", "https"),
        (
            "https://user:synthetic-url-password@example.com",
            "user name or password",
        ),
        ("https://ollama.com/v1", "without a path"),
        ("https://ollama.com/api", "without a path"),
        ("https://ollama.com?synthetic-url-query", "without a path"),
        ("synthetic-not-a-url", "not a valid URL"),
    ] {
        for (pairs, file, setting) in [
            (
                vec![("CCP_OLLAMA_BASE_URL", url)],
                None,
                "CCP_OLLAMA_BASE_URL",
            ),
            (vec![], Some(json!({"baseUrl": url})), "ollama.baseUrl"),
        ] {
            let error = error(&pairs, file.as_ref());
            assert_eq!(error.setting, setting, "{url}");
            let text = error.to_string();
            assert!(text.contains(setting) && text.contains(reason), "{text}");
            assert!(!text.contains("synthetic"), "{text}");
        }
    }
}

#[test]
fn base_urls_on_https_or_on_loopback_http_resolve_to_their_origin() {
    for (url, origin) in [
        ("http://127.0.0.1:11434", "http://127.0.0.1:11434"),
        ("http://127.0.0.1:18080/", "http://127.0.0.1:18080"),
        ("http://localhost:8080", "http://localhost:8080"),
        ("http://[::1]:9000", "http://[::1]:9000"),
        ("https://ollama.com/", "https://ollama.com"),
        (
            " https://ollama.example:8443 ",
            "https://ollama.example:8443",
        ),
    ] {
        assert_eq!(
            settings(&[("CCP_OLLAMA_BASE_URL", url)], None).base_url,
            origin,
            "{url}"
        );
        let file = json!({"baseUrl": url});
        assert_eq!(settings(&[], Some(&file)).base_url, origin, "{url}");
    }

    // The variable comes before config.json.
    let file = json!({"baseUrl": "http://127.0.0.1:2"});
    assert_eq!(
        settings(
            &[("CCP_OLLAMA_BASE_URL", "http://127.0.0.1:1")],
            Some(&file)
        )
        .base_url,
        "http://127.0.0.1:1"
    );
}

#[test]
fn ollama_host_is_not_read() {
    let resolved = settings(&[("OLLAMA_HOST", "http://127.0.0.1:11434")], None);
    assert_eq!(resolved.base_url, DEFAULT_BASE_URL);
}

#[test]
fn a_key_that_is_not_an_http_header_value_is_an_invalid_setting_naming_its_source() {
    for key in [
        "synthetic-newline\n",
        "synthetic\0control",
        "synthetic\r\ncontrol",
        "synthetic\ttab",
        "synthetic-non-ascii-\u{e9}",
    ] {
        for (pairs, file, setting) in [
            (
                vec![("CCP_OLLAMA_API_KEY", key)],
                Some(json!({"apiKey": "synthetic-fallback"})),
                "CCP_OLLAMA_API_KEY",
            ),
            (
                vec![("OLLAMA_API_KEY", key)],
                Some(json!({"apiKey": "synthetic-fallback"})),
                "OLLAMA_API_KEY",
            ),
            (vec![], Some(json!({"apiKey": key})), "ollama.apiKey"),
        ] {
            let error = error(&pairs, file.as_ref());
            assert_eq!(error.setting, setting, "{key:?}");
            let text = error.to_string();
            assert!(text.contains("HTTP header value"), "{text}");
            assert!(!text.contains("synthetic"), "{text}");
        }
    }
}

#[test]
fn debug_output_never_shows_the_key() {
    let secret = "synthetic-Ollama-Key-0123456789";
    for (pairs, file) in [
        (vec![("CCP_OLLAMA_API_KEY", secret)], None),
        (vec![("OLLAMA_API_KEY", secret)], None),
        (vec![], Some(json!({"apiKey": secret}))),
    ] {
        let resolved = resolve_ollama_config(&env(&pairs), file.as_ref());
        let debug = format!("{resolved:?}");
        assert!(debug.contains("<redacted>"), "{debug}");
        assert!(!debug.contains(secret), "{debug}");
        assert!(!debug.contains(&secret[..12]), "{debug}");

        let key = settings(&pairs, file.as_ref()).api_key.unwrap();
        let debug = format!("{key:?}");
        assert!(debug.contains("<redacted>"), "{debug}");
        assert!(!debug.contains(secret), "{debug}");
    }
}

#[test]
fn the_bearer_header_carries_the_key_and_is_sensitive() {
    let key = settings(&[("CCP_OLLAMA_API_KEY", " synthetic-bearer-key ")], None)
        .api_key
        .unwrap();
    let header = key.bearer_header();
    assert_eq!(header.as_bytes(), b"Bearer synthetic-bearer-key");
    assert!(header.is_sensitive());
}

#[test]
fn reads_its_block_from_a_config_json_whose_sibling_settings_are_broken() {
    let config = tempfile::TempDir::new().unwrap();
    let path = config.path().join("config.json");
    // Wrong types under other providers make the typed settings of
    // config.json unreadable; the Ollama block is read on its own.
    std::fs::write(
        &path,
        json!({
            "opencode": {"baseUrl": false},
            "lmstudio": {"enabled": "synthetic-wrong-type"},
            "gemini": "synthetic-wrong-type",
            "ollama": {"apiKey": "synthetic-file-key", "baseUrl": "http://127.0.0.1:11434"},
        })
        .to_string(),
    )
    .unwrap();
    let file = crate::config::ollama_file_config(config.path());
    let resolved = settings(&[], file.as_ref());
    assert_eq!(resolved.base_url, "http://127.0.0.1:11434");
    let key = resolved.api_key.unwrap();
    assert_eq!(key.secret(), "synthetic-file-key");
    assert_eq!(key.source(), ApiKeySource::File);

    // Without an Ollama block, or with a file that is not JSON, there is
    // nothing to read and the defaults apply.
    std::fs::write(&path, json!({"opencode": {"baseUrl": false}}).to_string()).unwrap();
    assert!(crate::config::ollama_file_config(config.path()).is_none());
    std::fs::write(&path, r#"{"ollama":{"apiKey":"synthetic-file-key"},"#).unwrap();
    assert!(crate::config::ollama_file_config(config.path()).is_none());
}
