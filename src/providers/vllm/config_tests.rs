use serde_json::json;

use super::*;

/// Environment variables of one table row.
type Pairs = &'static [(&'static str, &'static str)];

fn env(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|(name, value)| ((*name).into(), (*value).into()))
        .collect()
}

fn settings(pairs: &[(&str, &str)], file: Option<&Value>) -> VllmSettings {
    match resolve_vllm_config(&env(pairs), file) {
        Some(Ok(settings)) => settings,
        other => panic!("{pairs:?}, {file:?}: {other:?}"),
    }
}

fn error(pairs: &[(&str, &str)], file: Option<&Value>) -> ConfigError {
    match resolve_vllm_config(&env(pairs), file) {
        Some(Err(error)) => error,
        other => panic!("{pairs:?}, {file:?}: {other:?}"),
    }
}

#[test]
fn is_off_until_a_flag_or_a_base_url_asks_for_it() {
    let tests: [(&str, Pairs, Option<Value>, Option<&str>); 9] = [
        ("off: nothing set", &[], None, None),
        ("off: empty block", &[], Some(json!({})), None),
        (
            "off: blank base URL",
            &[("CCP_VLLM_BASE_URL", " ")],
            None,
            None,
        ),
        (
            "on: flag alone uses the default server",
            &[("CCP_VLLM_ENABLED", "yes")],
            None,
            Some(DEFAULT_BASE_URL),
        ),
        (
            "on: env base URL",
            &[("CCP_VLLM_BASE_URL", "http://localhost:4000/")],
            None,
            Some("http://localhost:4000"),
        ),
        (
            "on: file base URL",
            &[],
            Some(json!({"baseUrl": "https://vllm.example:8443"})),
            Some("https://vllm.example:8443"),
        ),
        (
            "on: file flag",
            &[],
            Some(json!({"enabled": true})),
            Some(DEFAULT_BASE_URL),
        ),
        (
            "off: env flag beats a base URL",
            &[
                ("CCP_VLLM_ENABLED", "off"),
                ("CCP_VLLM_BASE_URL", "http://127.0.0.1:4000"),
            ],
            None,
            None,
        ),
        (
            "off: file flag beats a file base URL",
            &[],
            Some(json!({"enabled": false, "baseUrl": "http://127.0.0.1:4000"})),
            None,
        ),
    ];
    for (name, pairs, file, expected) in tests {
        let resolved = resolve_vllm_config(&env(pairs), file.as_ref());
        match expected {
            None => assert!(resolved.is_none(), "{name}: {resolved:?}"),
            Some(base_url) => {
                assert_eq!(settings(pairs, file.as_ref()).base_url, base_url, "{name}")
            }
        }
    }

    // An env flag that is neither on nor off leaves the decision to the file.
    let file = json!({"enabled": false});
    assert!(resolve_vllm_config(&env(&[("CCP_VLLM_ENABLED", "maybe")]), Some(&file)).is_none());
}

#[test]
fn takes_env_over_config_json_for_the_server_and_the_key() {
    let file = json!({"baseUrl": "http://127.0.0.1:9000", "apiKey": "synthetic-file-key"});

    let from_env = settings(
        &[
            ("CCP_VLLM_BASE_URL", "http://127.0.0.1:4000"),
            ("CCP_VLLM_API_KEY", "synthetic-proxy-key"),
            ("VLLM_API_KEY", "synthetic-vllm-key"),
        ],
        Some(&file),
    );
    assert_eq!(from_env.base_url, "http://127.0.0.1:4000");
    assert_eq!(from_env.api_key.unwrap().secret(), "synthetic-proxy-key");

    let vllm_env = settings(&[("VLLM_API_KEY", "synthetic-vllm-key")], Some(&file));
    assert_eq!(vllm_env.base_url, "http://127.0.0.1:9000");
    assert_eq!(vllm_env.api_key.unwrap().secret(), "synthetic-vllm-key");

    let from_file = settings(&[("CCP_VLLM_API_KEY", "  ")], Some(&file));
    assert_eq!(from_file.api_key.unwrap().secret(), "synthetic-file-key");

    let keyless = settings(&[("CCP_VLLM_ENABLED", "1")], None);
    assert!(keyless.api_key.is_none());
}

#[test]
fn rejects_invalid_settings_by_name_without_their_value() {
    let tests: [(&str, Pairs, Option<Value>, &str); 6] = [
        (
            "error: plain http to a remote host",
            &[("CCP_VLLM_BASE_URL", "http://gpu.example:8000")],
            None,
            "CCP_VLLM_BASE_URL",
        ),
        (
            "error: a path such as /v1",
            &[("CCP_VLLM_BASE_URL", "http://127.0.0.1:8000/v1")],
            None,
            "CCP_VLLM_BASE_URL",
        ),
        (
            "error: a key with a line break",
            &[
                ("CCP_VLLM_ENABLED", "1"),
                ("CCP_VLLM_API_KEY", "synthetic-key\n"),
            ],
            None,
            "CCP_VLLM_API_KEY",
        ),
        (
            "error: a block that is not an object",
            &[],
            Some(json!("http://127.0.0.1:8000")),
            "vllm",
        ),
        (
            "error: a flag that is not a boolean",
            &[],
            Some(json!({"enabled": "yes"})),
            "vllm.enabled",
        ),
        (
            "error: a base URL that is not a string",
            &[],
            Some(json!({"baseUrl": 8000})),
            "vllm.baseUrl",
        ),
    ];
    for (name, pairs, file, setting) in tests {
        let error = error(pairs, file.as_ref());
        assert_eq!(error.setting, setting, "{name}");
        assert!(!error.to_string().contains("synthetic-key"), "{name}");
    }
}

#[test]
fn debug_output_hides_the_key() {
    let resolved = settings(
        &[
            ("CCP_VLLM_API_KEY", "synthetic-secret-key"),
            ("CCP_VLLM_ENABLED", "1"),
        ],
        None,
    );
    let printed = format!("{resolved:?}");
    assert!(!printed.contains("synthetic-secret-key"), "{printed}");
    assert!(printed.contains("<redacted>"), "{printed}");
    let header = resolved.api_key.unwrap().bearer_header();
    assert!(header.is_sensitive());
    assert_eq!(header.to_str().unwrap(), "Bearer synthetic-secret-key");
}

#[test]
fn an_env_off_wins_over_a_broken_block_and_null_counts_as_unset() {
    let off = env(&[("CCP_VLLM_ENABLED", "0")]);
    assert!(resolve_vllm_config(&off, Some(&json!("not an object"))).is_none());
    assert!(resolve_vllm_config(&off, Some(&json!({"enabled": "yes"}))).is_none());

    let none = env(&[]);
    assert!(resolve_vllm_config(&none, Some(&json!(null))).is_none());
    assert!(resolve_vllm_config(&none, Some(&json!({"baseUrl": null, "enabled": null}))).is_none());
    let on = settings(
        &[("CCP_VLLM_ENABLED", "1")],
        Some(&json!({"baseUrl": null, "apiKey": null})),
    );
    assert_eq!(on.base_url, DEFAULT_BASE_URL);
    assert!(on.api_key.is_none());
}
