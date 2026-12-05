//! Ollama Cloud settings: whether the provider is on, its API key and the
//! server it sends requests to.

use std::{collections::HashMap, fmt};

use http::HeaderValue;
use serde_json::{Map, Value};

/// The server when nothing else is configured: Ollama's cloud, which serves
/// the Anthropic-compatible Messages API at its root.
pub const DEFAULT_BASE_URL: &str = "https://ollama.com";

const ENABLED_ENV: &str = "CCP_OLLAMA_ENABLED";
const BASE_URL_ENV: &str = "CCP_OLLAMA_BASE_URL";
const PROXY_KEY_ENV: &str = "CCP_OLLAMA_API_KEY";
const OLLAMA_KEY_ENV: &str = "OLLAMA_API_KEY";

/// The environment variables [`resolve_ollama_config`] reads from its copy
/// of the environment.
pub const SETTINGS_ENV: [&str; 4] = [ENABLED_ENV, PROXY_KEY_ENV, OLLAMA_KEY_ENV, BASE_URL_ENV];

/// Where the API key in use came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApiKeySource {
    /// `CCP_OLLAMA_API_KEY`.
    ProxyEnv,
    /// `OLLAMA_API_KEY`, the variable Ollama's own tools read.
    OllamaEnv,
    /// `ollama.apiKey` in `config.json`.
    File,
}

impl ApiKeySource {
    /// The name of the setting, never its value.
    pub fn setting(self) -> &'static str {
        match self {
            Self::ProxyEnv => PROXY_KEY_ENV,
            Self::OllamaEnv => OLLAMA_KEY_ENV,
            Self::File => "ollama.apiKey",
        }
    }
}

/// An Ollama API key and the setting that supplied it. Its debug
/// representation never shows the key.
#[derive(Clone)]
pub struct OllamaApiKey {
    key: String,
    source: ApiKeySource,
}

impl OllamaApiKey {
    /// The setting that supplied the key.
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

impl fmt::Debug for OllamaApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OllamaApiKey")
            .field("source", &self.source)
            .field("key", &format_args!("<redacted>"))
            .finish()
    }
}

/// The settings of an Ollama Cloud provider that is on and configured
/// correctly.
#[derive(Debug, Clone)]
pub struct OllamaSettings {
    /// Scheme, host and port of the server, without a trailing slash.
    pub base_url: String,
    /// The API key, or `None` when no setting supplies one.
    pub api_key: Option<OllamaApiKey>,
}

/// An Ollama Cloud setting that is present but invalid. Its text names the
/// setting and the reason, never the value, which may hold the key.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("Invalid Ollama Cloud setting {setting}: {reason}")]
pub struct ConfigError {
    /// The environment variable, or the `config.json` field as
    /// `ollama.<field>`.
    pub setting: &'static str,
    /// Why the value was rejected.
    pub reason: &'static str,
}

/// Resolves the Ollama Cloud settings from `env`, a copy of the process
/// environment, over `file`, the `ollama` object of `config.json`, over the
/// defaults. It reads neither the process environment nor any file.
///
/// A caller tells four states apart:
///
/// - `None`: the provider is turned off.
/// - `Some(Err(error))`: the provider is on, and `error` names the setting
///   that is present but invalid, and why.
/// - `Some(Ok(settings))` with `settings.api_key` `None`: on, without a key.
/// - `Some(Ok(settings))` with a key: on, and [`OllamaApiKey::source`]
///   names the setting that supplied it.
///
/// `CCP_OLLAMA_ENABLED` turns the provider off with `0`, `false`, `no` or
/// `off` and on with `1`, `true`, `yes` or `on`, in any case; any other
/// value is ignored, as LM Studio's flag is. When it does not decide,
/// `ollama.enabled` does, and the provider is on when neither is set.
/// The key comes from `CCP_OLLAMA_API_KEY`, then `OLLAMA_API_KEY`, then
/// `ollama.apiKey`; the server from `CCP_OLLAMA_BASE_URL`, then
/// `ollama.baseUrl`, then [`DEFAULT_BASE_URL`]. A value of only whitespace
/// counts as unset and the next source is read. `OLLAMA_HOST` is not read:
/// it names a local Ollama server, not the cloud.
pub fn resolve_ollama_config(
    env: &HashMap<String, String>,
    file: Option<&Value>,
) -> Option<Result<OllamaSettings, ConfigError>> {
    let env_enabled = env.get(ENABLED_ENV).and_then(|raw| parse_flag(raw));
    if env_enabled == Some(false) {
        return None;
    }
    let file = match file {
        None => None,
        Some(Value::Object(object)) => Some(object),
        // Whether this block meant to turn the provider off cannot be told,
        // so the provider stays on and reports the setting, which sends no
        // request anywhere.
        Some(_) => return Some(Err(invalid("ollama", "must be a JSON object"))),
    };
    if env_enabled.is_none() {
        match file.and_then(|file| file.get("enabled")) {
            None | Some(Value::Bool(true)) => {}
            Some(Value::Bool(false)) => return None,
            Some(_) => return Some(Err(invalid("ollama.enabled", "must be true or false"))),
        }
    }
    Some(resolve_settings(env, file))
}

fn resolve_settings(
    env: &HashMap<String, String>,
    file: Option<&Map<String, Value>>,
) -> Result<OllamaSettings, ConfigError> {
    let base_url = match env_value(env, BASE_URL_ENV) {
        Some(raw) => origin(raw, BASE_URL_ENV)?,
        None => match file_string(file, "baseUrl", "ollama.baseUrl")? {
            Some(raw) => origin(raw, "ollama.baseUrl")?,
            None => DEFAULT_BASE_URL.to_string(),
        },
    };

    let key = match [ApiKeySource::ProxyEnv, ApiKeySource::OllamaEnv]
        .into_iter()
        .find_map(|source| env_value(env, source.setting()).map(|raw| (raw, source)))
    {
        Some(found) => Some(found),
        None => file_string(file, "apiKey", ApiKeySource::File.setting())?
            .map(|raw| (raw, ApiKeySource::File)),
    };
    let api_key = key.map(|(raw, source)| api_key(raw, source)).transpose()?;

    Ok(OllamaSettings { base_url, api_key })
}

/// LM Studio's reading of an on/off flag: `None` for any other value.
fn parse_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// The value of an environment variable that is set to more than
/// whitespace.
fn env_value<'a>(env: &'a HashMap<String, String>, name: &str) -> Option<&'a str> {
    env.get(name)
        .map(String::as_str)
        .filter(|raw| !raw.trim().is_empty())
}

/// A string field of the `ollama` object, `None` when it is absent or only
/// whitespace.
fn file_string<'a>(
    file: Option<&'a Map<String, Value>>,
    field: &str,
    setting: &'static str,
) -> Result<Option<&'a str>, ConfigError> {
    match file.and_then(|file| file.get(field)) {
        None => Ok(None),
        Some(Value::String(raw)) => Ok(Some(raw.as_str()).filter(|raw| !raw.trim().is_empty())),
        Some(_) => Err(invalid(setting, "must be a string")),
    }
}

/// The origin of a base URL, which receives the key: https, or plain http
/// only to a loopback host, without user info or a path.
fn origin(raw: &str, setting: &'static str) -> Result<String, ConfigError> {
    crate::config::credential_origin(raw.trim()).map_err(|reason| invalid(setting, reason))
}

/// A key that can go into an `authorization` header. It is checked before
/// it is trimmed, so a line break or control byte at either end is an
/// error rather than silently dropped.
fn api_key(raw: &str, source: ApiKeySource) -> Result<OllamaApiKey, ConfigError> {
    if !raw.bytes().all(|byte| (b' '..=b'~').contains(&byte)) {
        return Err(invalid(
            source.setting(),
            "the API key must contain only printable ASCII characters valid in an HTTP header value",
        ));
    }
    Ok(OllamaApiKey {
        key: raw.trim_matches(' ').to_string(),
        source,
    })
}

fn invalid(setting: &'static str, reason: &'static str) -> ConfigError {
    ConfigError { setting, reason }
}

#[cfg(test)]
#[path = "config_tests.rs"]
mod tests;
