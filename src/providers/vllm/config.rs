//! vLLM settings: whether the provider is on, the server it sends requests
//! to and the API key that server asks for.

use std::{collections::HashMap, fmt};

use http::HeaderValue;
use serde_json::{Map, Value};

/// The server when the provider is turned on without a base URL: the port
/// `vllm serve` listens on by default, on this machine.
pub const DEFAULT_BASE_URL: &str = "http://127.0.0.1:8000";

const ENABLED_ENV: &str = "CCP_VLLM_ENABLED";
const BASE_URL_ENV: &str = "CCP_VLLM_BASE_URL";
const PROXY_KEY_ENV: &str = "CCP_VLLM_API_KEY";
/// The variable vLLM's documentation uses for the server's key.
const VLLM_KEY_ENV: &str = "VLLM_API_KEY";
const ALLOW_HTTP_ENV: &str = "CCP_VLLM_ALLOW_HTTP";

/// The environment variables [`resolve_vllm_config`] reads from its copy of
/// the environment.
pub const SETTINGS_ENV: [&str; 5] = [
    ENABLED_ENV,
    BASE_URL_ENV,
    PROXY_KEY_ENV,
    VLLM_KEY_ENV,
    ALLOW_HTTP_ENV,
];

/// Why a plain http URL to another machine is refused without the flag.
const REMOTE_HTTP_REFUSED: &str = "must use https (plain http only for a loopback host, or for any \
     host with CCP_VLLM_ALLOW_HTTP=1 or vllm.allowHttp: true)";

/// A vLLM API key. Its debug representation never shows the key.
#[derive(Clone)]
pub struct VllmApiKey(String);

impl VllmApiKey {
    /// `Bearer <key>` as an `authorization` header value, marked sensitive.
    pub fn bearer_header(&self) -> HeaderValue {
        let mut header = HeaderValue::from_str(&format!("Bearer {}", self.0))
            .expect("the key was checked to be printable ASCII when it was resolved");
        header.set_sensitive(true);
        header
    }

    #[cfg(test)]
    pub(crate) fn secret(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for VllmApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("VllmApiKey(<redacted>)")
    }
}

/// The settings of a vLLM provider that is on and configured correctly.
#[derive(Debug, Clone)]
pub struct VllmSettings {
    /// Scheme, host and port of the server, without a trailing slash.
    pub base_url: String,
    /// The key the server was started with (`--api-key`), if any.
    pub api_key: Option<VllmApiKey>,
}

/// A vLLM setting that is present but invalid. Its text names the setting
/// and the reason, never the value, which may hold the key.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("Invalid vLLM setting {setting}: {reason}")]
pub struct ConfigError {
    /// The environment variable, or the `config.json` field as
    /// `vllm.<field>`.
    pub setting: &'static str,
    /// Why the value was rejected.
    pub reason: &'static str,
}

/// Resolves the vLLM settings from `env`, a copy of the process
/// environment, over `file`, the `vllm` object of `config.json`, over the
/// defaults. It reads neither the process environment nor any file.
///
/// Unlike LM Studio and Ollama Cloud, the provider is off unless something
/// asks for it: vLLM has no well-known address to look for, and its default
/// port is shared by many other servers. It is on when `CCP_VLLM_ENABLED`
/// is `1`, `true`, `yes` or `on`, when `vllm.enabled` is `true`, or when a
/// base URL is set in `CCP_VLLM_BASE_URL` or `vllm.baseUrl`; `0`, `false`,
/// `no` or `off` in `CCP_VLLM_ENABLED`, or `vllm.enabled: false`, turns it
/// off even with a base URL. The environment flag decides over the file.
///
/// The server comes from `CCP_VLLM_BASE_URL`, then `vllm.baseUrl`, then
/// [`DEFAULT_BASE_URL`]; the key from `CCP_VLLM_API_KEY`, then
/// `VLLM_API_KEY`, then `vllm.apiKey`. A value of only whitespace counts as
/// unset.
///
/// The server must use https, or plain http to a loopback host, because it
/// receives the key. `CCP_VLLM_ALLOW_HTTP` (a flag read as the others are),
/// else `vllm.allowHttp`, also allows plain http to any host, for a server
/// reached over a network that is encrypted below HTTP, such as a
/// Tailscale or WireGuard tunnel.
pub fn resolve_vllm_config(
    env: &HashMap<String, String>,
    file: Option<&Value>,
) -> Option<Result<VllmSettings, ConfigError>> {
    // The environment's "off" wins before the file is looked at, so it also
    // turns off a provider whose `vllm` block is broken.
    let env_enabled = env.get(ENABLED_ENV).and_then(|raw| parse_flag(raw));
    if env_enabled == Some(false) {
        return None;
    }
    let file = match file {
        None | Some(Value::Null) => None,
        Some(Value::Object(object)) => Some(object),
        Some(_) => return Some(Err(invalid("vllm", "must be a JSON object"))),
    };
    let enabled = match env_enabled {
        Some(flag) => flag,
        None => match file.and_then(|file| file.get("enabled")) {
            Some(Value::Bool(flag)) => *flag,
            Some(Value::Null) | None => {
                // A base URL of the wrong type still asks for the provider,
                // which then reports the setting; null and blank are unset.
                env_value(env, BASE_URL_ENV).is_some()
                    || file
                        .and_then(|file| file.get("baseUrl"))
                        .is_some_and(|value| match value {
                            Value::Null => false,
                            Value::String(raw) => !raw.trim().is_empty(),
                            _ => true,
                        })
            }
            Some(_) => return Some(Err(invalid("vllm.enabled", "must be true or false"))),
        },
    };
    enabled.then(|| resolve_settings(env, file))
}

fn resolve_settings(
    env: &HashMap<String, String>,
    file: Option<&Map<String, Value>>,
) -> Result<VllmSettings, ConfigError> {
    // A value that is set but not a flag is an error rather than ignored:
    // this flag relaxes a rule, so a mistyped "off" must not fail open.
    let allow_http = match env_value(env, ALLOW_HTTP_ENV).map(parse_flag) {
        Some(Some(flag)) => flag,
        Some(None) => {
            return Err(invalid(
                ALLOW_HTTP_ENV,
                "must be 1 or 0, true or false, yes or no, or on or off",
            ));
        }
        None => match file.and_then(|file| file.get("allowHttp")) {
            None | Some(Value::Null) => false,
            Some(Value::Bool(flag)) => *flag,
            Some(_) => return Err(invalid("vllm.allowHttp", "must be true or false")),
        },
    };
    let base_url = match env_value(env, BASE_URL_ENV) {
        Some(raw) => origin(raw, BASE_URL_ENV, allow_http)?,
        None => match file_string(file, "baseUrl", "vllm.baseUrl")? {
            Some(raw) => origin(raw, "vllm.baseUrl", allow_http)?,
            None => DEFAULT_BASE_URL.to_string(),
        },
    };
    let key = match env_value(env, PROXY_KEY_ENV)
        .map(|raw| (raw, PROXY_KEY_ENV))
        .or_else(|| env_value(env, VLLM_KEY_ENV).map(|raw| (raw, VLLM_KEY_ENV)))
    {
        Some(found) => Some(found),
        None => file_string(file, "apiKey", "vllm.apiKey")?.map(|raw| (raw, "vllm.apiKey")),
    };
    let api_key = key
        .map(|(raw, setting)| api_key(raw, setting))
        .transpose()?;
    Ok(VllmSettings { base_url, api_key })
}

/// The reading of an on/off flag the other providers use: `None` for any
/// other value, which then leaves the decision to `config.json`.
fn parse_flag(raw: &str) -> Option<bool> {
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

/// The origin of a base URL, which receives the key: https, or plain http
/// to a loopback host, or to any host when `allow_http` is set; always
/// without user info or a path.
fn origin(raw: &str, setting: &'static str, allow_http: bool) -> Result<String, ConfigError> {
    let raw = raw.trim();
    crate::config::credential_origin_with(raw, allow_http).map_err(|reason| {
        // Refused only for being plain http to another host: name the flag.
        let only_the_scheme =
            !allow_http && crate::config::credential_origin_with(raw, true).is_ok();
        invalid(
            setting,
            if only_the_scheme {
                REMOTE_HTTP_REFUSED
            } else {
                reason
            },
        )
    })
}

/// A key that can go into an `authorization` header. It is checked before
/// it is trimmed, so a line break at either end is an error rather than
/// silently dropped.
fn api_key(raw: &str, setting: &'static str) -> Result<VllmApiKey, ConfigError> {
    if !raw.bytes().all(|byte| (b' '..=b'~').contains(&byte)) {
        return Err(invalid(
            setting,
            "the API key must contain only printable ASCII characters valid in an HTTP header value",
        ));
    }
    Ok(VllmApiKey(raw.trim_matches(' ').to_string()))
}

fn invalid(setting: &'static str, reason: &'static str) -> ConfigError {
    ConfigError { setting, reason }
}

#[cfg(test)]
#[path = "config_tests.rs"]
mod tests;
