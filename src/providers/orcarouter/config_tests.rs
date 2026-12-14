use serde_json::json;

use super::*;

fn env(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|(name, value)| ((*name).to_string(), (*value).to_string()))
        .collect()
}

#[test]
fn defaults_leave_provider_on_without_key() {
    let settings = resolve_orcarouter_config(&HashMap::new(), None)
        .expect("on by default")
        .expect("valid");
    assert_eq!(settings.base_url, DEFAULT_BASE_URL);
    assert_eq!(settings.oauth_host, DEFAULT_OAUTH_HOST);
    assert!(settings.api_key.is_none());
}

#[test]
fn env_key_takes_precedence_over_orcarouter_env_and_file() {
    let file = json!({"apiKey": "sk-orca-file"});
    let s1 = resolve_orcarouter_config(
        &env(&[
            ("CCP_ORCAROUTER_API_KEY", "sk-orca-ccp"),
            ("ORCAROUTER_API_KEY", "sk-orca-native"),
        ]),
        Some(&file),
    )
    .unwrap()
    .unwrap();
    assert_eq!(s1.api_key.as_ref().unwrap().secret(), "sk-orca-ccp");
    assert_eq!(
        s1.api_key.as_ref().unwrap().source(),
        ApiKeySource::ProxyEnv
    );

    let s2 = resolve_orcarouter_config(
        &env(&[
            ("CCP_ORCAROUTER_API_KEY", "   "),
            ("ORCAROUTER_API_KEY", "sk-orca-native"),
        ]),
        Some(&file),
    )
    .unwrap()
    .unwrap();
    assert_eq!(s2.api_key.as_ref().unwrap().secret(), "sk-orca-native");
    assert_eq!(
        s2.api_key.as_ref().unwrap().source(),
        ApiKeySource::OrcaRouterEnv
    );

    let s3 = resolve_orcarouter_config(&env(&[("ORCAROUTER_API_KEY", "\t ")]), Some(&file))
        .unwrap()
        .unwrap();
    assert_eq!(s3.api_key.as_ref().unwrap().secret(), "sk-orca-file");
    assert_eq!(s3.api_key.as_ref().unwrap().source(), ApiKeySource::File);
}

#[test]
fn enabled_flags_and_unknown_values_follow_provider_convention() {
    let file_off = json!({"enabled": false});
    let file_on = json!({"enabled": true});

    for off in ["0", "false", "NO", "off"] {
        assert!(
            resolve_orcarouter_config(&env(&[("CCP_ORCAROUTER_ENABLED", off)]), Some(&file_on))
                .is_none(),
            "{off}"
        );
    }
    for on in ["1", "TRUE", "yes", "On"] {
        assert!(
            resolve_orcarouter_config(&env(&[("CCP_ORCAROUTER_ENABLED", on)]), Some(&file_off))
                .is_some(),
            "{on}"
        );
    }
    assert!(
        resolve_orcarouter_config(
            &env(&[("CCP_ORCAROUTER_ENABLED", "maybe")]),
            Some(&file_off)
        )
        .is_none()
    );
    assert!(
        resolve_orcarouter_config(&env(&[("CCP_ORCAROUTER_ENABLED", "maybe")]), None).is_some()
    );
    let err = resolve_orcarouter_config(&HashMap::new(), Some(&json!({"enabled": "yes"})))
        .unwrap()
        .unwrap_err();
    assert_eq!(err.setting, "orcarouter.enabled");
}

#[test]
fn urls_require_https_or_loopback_without_path_or_userinfo() {
    for bad in [
        "http://api.orcarouter.ai",
        "https://api.orcarouter.ai/v1",
        "https://user:secret@api.orcarouter.ai",
        "https://api.orcarouter.ai?x=1",
        "https://api.orcarouter.ai#frag",
        "not-a-url",
    ] {
        let err = resolve_orcarouter_config(&env(&[("CCP_ORCAROUTER_BASE_URL", bad)]), None)
            .unwrap()
            .unwrap_err();
        assert_eq!(err.setting, "CCP_ORCAROUTER_BASE_URL");
        assert!(!err.to_string().contains("secret"));

        let err = resolve_orcarouter_config(&env(&[("CCP_ORCAROUTER_OAUTH_HOST", bad)]), None)
            .unwrap()
            .unwrap_err();
        assert_eq!(err.setting, "CCP_ORCAROUTER_OAUTH_HOST");
    }

    let ok = resolve_orcarouter_config(
        &env(&[
            ("CCP_ORCAROUTER_BASE_URL", " http://127.0.0.1:8080/ "),
            ("CCP_ORCAROUTER_OAUTH_HOST", "http://localhost:3000"),
        ]),
        None,
    )
    .unwrap()
    .unwrap();
    assert_eq!(ok.base_url, "http://127.0.0.1:8080");
    assert_eq!(ok.oauth_host, "http://localhost:3000");
}

#[test]
fn key_control_bytes_fail_without_echoing_secret() {
    let secret = "sk-orca-secret\nX-Evil: 1";
    let err = resolve_orcarouter_config(&env(&[("CCP_ORCAROUTER_API_KEY", secret)]), None)
        .unwrap()
        .unwrap_err();
    assert_eq!(err.setting, "CCP_ORCAROUTER_API_KEY");
    assert!(!err.to_string().contains("sk-orca-secret"));
}

#[test]
fn debug_redacts_api_key() {
    let settings = resolve_orcarouter_config(
        &env(&[("CCP_ORCAROUTER_API_KEY", "sk-orca-top-secret-123456")]),
        None,
    )
    .unwrap()
    .unwrap();
    let rendered = format!("{settings:?}");
    assert!(!rendered.contains("sk-orca-top-secret"), "{rendered}");
    assert!(rendered.contains("<redacted>"), "{rendered}");
}
