//! OrcaRouter settings: whether the provider is on, its API key, the API
//! server it sends requests to, and the OAuth host for browser/device sign-in.

use std::{collections::HashMap, fmt};

use http::HeaderValue;
use serde_json::{Map, Value};

/// The API server when nothing else is configured. OrcaRouter serves
/// `/v1/messages` and `/v1/models` under this origin.
pub const DEFAULT_BASE_URL: &str = "https://api.orcarouter.ai";

/// The web/OAuth host when nothing else is configured. Serves OIDC discovery,
/// `/auth`, `/api/v1/auth/keys`, and `/api/v1/auth/device/*`.
pub const DEFAULT_OAUTH_HOST: &str = "https://www.orcarouter.ai";

const ENABLED_ENV: &str = "CCP_ORCAROUTER_ENABLED";
const BASE_URL_ENV: &str = "CCP_ORCAROUTER_BASE_URL";
const OAUTH_HOST_ENV: &str = "CCP_ORCAROUTER_OAUTH_HOST";
const PROXY_KEY_ENV: &str = "CCP_ORCAROUTER_API_KEY";
const ORCAROUTER_KEY_ENV: &str = "ORCAROUTER_API_KEY";

/// The environment variables [`resolve_orcarouter_config`] reads from its copy
/// of the environment.
pub const SETTINGS_ENV: [&str; 5] = [
    ENABLED_ENV,
    PROXY_KEY_ENV,
    ORCAROUTER_KEY_ENV,
    BASE_URL_ENV,
    OAUTH_HOST_ENV,
];

/// Where the API key in use came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApiKeySource {
    /// `CCP_ORCAROUTER_API_KEY`.
    ProxyEnv,
    /// `ORCAROUTER_API_KEY`.
    OrcaRouterEnv,
    /// `orcarouter.apiKey` in `config.json`.
    File,
    /// Minted key stored by `claude-code-proxy orcarouter auth login|device`.
    StoredLogin,
}

impl ApiKeySource {
    /// The name of the setting or credential store, never its value.
    pub fn setting(self) -> &'static str {
        match self {
            Self::ProxyEnv => PROXY_KEY_ENV,
            Self::OrcaRouterEnv => ORCAROUTER_KEY_ENV,
            Self::File => "orcarouter.apiKey",
            Self::StoredLogin => "orcarouter/auth.json",
        }
    }
}

/// An OrcaRouter API key and the source that supplied it. Its debug
/// representation never shows the key.
#[derive(Clone)]
pub struct OrcaRouterApiKey {
    key: String,
    source: ApiKeySource,
}

impl OrcaRouterApiKey {
    /// Constructs a validated key from a stored OAuth login.
    pub fn from_stored(key: String) -> Self {
        Self {
            key,
            source: ApiKeySource::StoredLogin,
        }
    }

    /// The source that supplied the key.
    pub fn source(&self) -> ApiKeySource {
        self.source
    }

    /// The key itself, for taking it out of what the proxy writes.
    pub fn secret(&self) -> &str {
        &self.key
    }

    /// `Bearer <key>` as an `authorization` header value, marked sensitive.
    pub fn bearer_header(&self) -> HeaderValue {
        let mut header = HeaderValue::from_str(&format!("Bearer {}", self.key))
            .expect("the key was checked to be printable ASCII when it was resolved");
        header.set_sensitive(true);
        header
    }
}

impl fmt::Debug for OrcaRouterApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OrcaRouterApiKey")
            .field("source", &self.source)
            .field("key", &format_args!("<redacted>"))
            .finish()
    }
}

/// The settings of an OrcaRouter provider that is on and configured
/// correctly.
#[derive(Debug, Clone)]
pub struct OrcaRouterSettings {
    /// Scheme, host and port of the API server, without a trailing slash.
    pub base_url: String,
    /// Scheme, host and port of the OAuth server, without a trailing slash.
    pub oauth_host: String,
    /// The API key from environment or `config.json`, or `None` when neither
    /// supplies one (a stored OAuth login may still be used).
    pub api_key: Option<OrcaRouterApiKey>,
}

/// An OrcaRouter setting that is present but invalid. Its text names the
/// setting and the reason, never the value, which may hold the key.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("Invalid OrcaRouter setting {setting}: {reason}")]
pub struct ConfigError {
    /// The environment variable, or the `config.json` field as
    /// `orcarouter.<field>`.
    pub setting: &'static str,
    /// Why the value was rejected.
    pub reason: &'static str,
}

/// Resolves the OrcaRouter settings from `env`, a copy of the process
/// environment, over `file`, the `orcarouter` object of `config.json`, over the
/// defaults. It reads neither the process environment nor any file.
///
/// A caller tells four states apart:
///
/// - `None`: the provider is turned off.
/// - `Some(Err(error))`: the provider is on, and `error` names the setting
///   that is present but invalid, and why.
/// - `Some(Ok(settings))` with `settings.api_key` `None`: on, without an
///   env/config key (a stored OAuth login may still supply a key).
/// - `Some(Ok(settings))` with a key: on, and [`OrcaRouterApiKey::source`]
///   names the setting that supplied it.
pub fn resolve_orcarouter_config(
    env: &HashMap<String, String>,
    file: Option<&Value>,
) -> Option<Result<OrcaRouterSettings, ConfigError>> {
    let env_enabled = env.get(ENABLED_ENV).and_then(|raw| parse_flag(raw));
    if env_enabled == Some(false) {
        return None;
    }
    let file = match file {
        None | Some(Value::Null) => None,
        Some(Value::Object(object)) => Some(object),
        Some(_) => return Some(Err(invalid("orcarouter", "must be a JSON object"))),
    };
    if env_enabled.is_none() {
        match file.and_then(|file| file.get("enabled")) {
            None | Some(Value::Null) | Some(Value::Bool(true)) => {}
            Some(Value::Bool(false)) => return None,
            Some(_) => return Some(Err(invalid("orcarouter.enabled", "must be true or false"))),
        }
    }
    Some(resolve_settings(env, file))
}

fn resolve_settings(
    env: &HashMap<String, String>,
    file: Option<&Map<String, Value>>,
) -> Result<OrcaRouterSettings, ConfigError> {
    let base_url = match env_value(env, BASE_URL_ENV) {
        Some(raw) => origin(raw, BASE_URL_ENV)?,
        None => match file_string(file, "baseUrl", "orcarouter.baseUrl")? {
            Some(raw) => origin(raw, "orcarouter.baseUrl")?,
            None => DEFAULT_BASE_URL.to_string(),
        },
    };
    let oauth_host = match env_value(env, OAUTH_HOST_ENV) {
        Some(raw) => origin(raw, OAUTH_HOST_ENV)?,
        None => match file_string(file, "oauthHost", "orcarouter.oauthHost")? {
            Some(raw) => origin(raw, "orcarouter.oauthHost")?,
            None => DEFAULT_OAUTH_HOST.to_string(),
        },
    };

    let key = match [ApiKeySource::ProxyEnv, ApiKeySource::OrcaRouterEnv]
        .into_iter()
        .find_map(|source| env_value(env, source.setting()).map(|raw| (raw, source)))
    {
        Some(found) => Some(found),
        None => file_string(file, "apiKey", ApiKeySource::File.setting())?
            .map(|raw| (raw, ApiKeySource::File)),
    };
    let api_key = key.map(|(raw, source)| api_key(raw, source)).transpose()?;

    Ok(OrcaRouterSettings {
        base_url,
        oauth_host,
        api_key,
    })
}

pub(crate) fn parse_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn env_value<'a>(env: &'a HashMap<String, String>, name: &str) -> Option<&'a str> {
    env.get(name)
        .map(String::as_str)
        .filter(|raw| !raw.trim().is_empty())
}

fn file_string<'a>(
    file: Option<&'a Map<String, Value>>,
    field: &str,
    setting: &'static str,
) -> Result<Option<&'a str>, ConfigError> {
    match file.and_then(|file| file.get(field)) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(raw)) => Ok(Some(raw.as_str()).filter(|raw| !raw.trim().is_empty())),
        Some(_) => Err(invalid(setting, "must be a string")),
    }
}

fn origin(raw: &str, setting: &'static str) -> Result<String, ConfigError> {
    crate::config::credential_origin(raw.trim()).map_err(|reason| invalid(setting, reason))
}

/// Validates an API key string before trimming spaces so leading or trailing
/// control bytes are rejected rather than silently stripped.
pub(crate) fn validate_key_value(raw: &str) -> Result<String, &'static str> {
    if !raw.bytes().all(|byte| (b' '..=b'~').contains(&byte)) {
        return Err(
            "the API key must contain only printable ASCII characters valid in an HTTP header value",
        );
    }
    let trimmed = raw.trim_matches(' ');
    if trimmed.is_empty() {
        return Err("the API key must not be empty");
    }
    Ok(trimmed.to_string())
}

fn api_key(raw: &str, source: ApiKeySource) -> Result<OrcaRouterApiKey, ConfigError> {
    let key = validate_key_value(raw).map_err(|reason| invalid(source.setting(), reason))?;
    Ok(OrcaRouterApiKey { key, source })
}

fn invalid(setting: &'static str, reason: &'static str) -> ConfigError {
    ConfigError { setting, reason }
}

#[cfg(test)]
#[path = "config_tests.rs"]
mod tests;
