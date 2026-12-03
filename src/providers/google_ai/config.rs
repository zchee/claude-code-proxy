//! Gemini Developer API settings and migration checks.

use std::{collections::HashMap, fmt, time::Duration};

use http::HeaderValue;
use serde_json::{Map, Value};
use url::{Host, Url};

use crate::providers::vertex::{client::RESPONSE_HEADER_TIMEOUT, sanitize::redact_secrets};

const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com";
const DEFAULT_MAX_THOUGHT_BYTES: usize = 1024 * 1024;
const MAX_THOUGHT_BYTES: usize = 8 * DEFAULT_MAX_THOUGHT_BYTES;
const PROXY_KEY_ENV: &str = "CCP_GOOGLE_AI_API_KEY";
const GEMINI_KEY_ENV: &str = "GEMINI_API_KEY";
const LEGACY_SETTINGS: [(&str, &str, &str); 3] = [
    (
        "clientId",
        "CCP_GOOGLE_AI_CLIENT_ID",
        "CCP_ANTIGRAVITY_CLIENT_ID",
    ),
    (
        "clientSecret",
        "CCP_GOOGLE_AI_CLIENT_SECRET",
        "CCP_ANTIGRAVITY_CLIENT_SECRET",
    ),
    (
        "userAgent",
        "CCP_GOOGLE_AI_USER_AGENT",
        "CCP_ANTIGRAVITY_USER_AGENT",
    ),
];

pub(super) const KEY_SETUP: &str = "Set CCP_GOOGLE_AI_API_KEY, GEMINI_API_KEY, or googleAi.apiKey in config.json. GOOGLE_API_KEY is not read.";

/// A Gemini API key whose debug representation never reveals the value.
#[derive(Clone)]
pub struct GeminiApiKey(String);

impl GeminiApiKey {
    /// The `x-goog-api-key` value, marked sensitive.
    pub(super) fn header_value(&self) -> HeaderValue {
        let mut header =
            HeaderValue::from_str(&self.0).expect("API key was validated at resolution");
        header.set_sensitive(true);
        header
    }

    /// The raw API key, only for constructing the provider redactor.
    pub(super) fn secret(&self) -> &str {
        &self.0
    }
}

/// The first twelve bytes of a validated ASCII key, or the whole key if shorter.
pub(super) fn api_key_prefix(key: &str) -> &str {
    // The resolver accepts only printable ASCII.
    key.get(..12).unwrap_or(key)
}

impl fmt::Debug for GeminiApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<redacted>")
    }
}

/// Where the effective API key came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ApiKeySource {
    /// The proxy-specific environment variable.
    ProxyEnv,
    /// The Gemini environment variable.
    GeminiEnv,
    /// The provider setting in `config.json`.
    File,
}

impl ApiKeySource {
    /// The setting name, without its value.
    pub fn setting(self) -> &'static str {
        match self {
            Self::ProxyEnv => PROXY_KEY_ENV,
            Self::GeminiEnv => GEMINI_KEY_ENV,
            Self::File => "googleAi.apiKey",
        }
    }
}

/// The version segment of the Interactions API endpoint.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ApiVersion {
    /// The stable API.
    V1,
    /// The default beta API, used by Google's Interactions examples.
    #[default]
    V1Beta,
}

impl ApiVersion {
    /// The version segment as it appears in the API URL.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::V1 => "v1",
            Self::V1Beta => "v1beta",
        }
    }
}

/// How to handle an unrecognized upstream event or step type.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum UnknownPolicy {
    /// Fail the request instead of silently losing data.
    #[default]
    Fail,
    /// Skip unknown elements only if they carry no signature.
    Skip,
}

/// Effective settings, kept separate from whether a key has been supplied.
#[non_exhaustive]
pub struct ResolvedGoogleAiConfig {
    /// The API key, if configured.
    pub api_key: Option<GeminiApiKey>,
    /// The source of the configured API key.
    pub api_key_source: Option<ApiKeySource>,
    /// The validated upstream base URL.
    pub base_url: Url,
    /// The API version.
    pub api_version: ApiVersion,
    /// The time allowed for generation to start.
    pub start_timeout: Duration,
    /// The policy for unknown upstream elements.
    pub unknown_policy: UnknownPolicy,
    /// Schema keywords to remove from tool definitions.
    pub drop_schema_keywords: Vec<String>,
    /// Whether to request a stream from the upstream API.
    pub upstream_streaming: bool,
    /// The maximum size of a thought envelope in bytes.
    pub max_thought_bytes: usize,
}

impl ResolvedGoogleAiConfig {
    pub(super) fn display_base_url(&self) -> String {
        let url = self.base_url.as_str();
        let Some(key) = &self.api_key else {
            return url.to_owned();
        };
        let prefix = api_key_prefix(&key.0);
        redact_secrets(url, &[&key.0, prefix])
    }
}

impl fmt::Debug for ResolvedGoogleAiConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let keywords = self.api_key.as_ref().map(|key| {
            let prefix = api_key_prefix(&key.0);
            self.drop_schema_keywords
                .iter()
                .map(|keyword| redact_secrets(keyword, &[&key.0, prefix]))
                .collect::<Vec<_>>()
        });
        f.debug_struct("ResolvedGoogleAiConfig")
            .field("api_key", &self.api_key)
            .field("api_key_source", &self.api_key_source)
            .field("base_url", &self.display_base_url())
            .field("api_version", &self.api_version)
            .field("start_timeout", &self.start_timeout)
            .field("unknown_policy", &self.unknown_policy)
            .field(
                "drop_schema_keywords",
                &keywords.as_ref().unwrap_or(&self.drop_schema_keywords),
            )
            .field("upstream_streaming", &self.upstream_streaming)
            .field("max_thought_bytes", &self.max_thought_bytes)
            .finish_non_exhaustive()
    }
}

/// A Gemini API settings error. Its text identifies the setting, not its value.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct ConfigError(String);

fn legacy_setting(setting: &str, replacement: &str) -> ConfigError {
    ConfigError(format!(
        "{setting} belonged to the Google AI Ultra plan provider, now named antigravity. Use {replacement} for Antigravity. Gemini API uses an API key. {KEY_SETUP}"
    ))
}

struct Setting {
    env: &'static str,
    field: &'static str,
}

impl Setting {
    fn read<T>(
        &self,
        env: &HashMap<String, String>,
        file: &Map<String, Value>,
        parse_env: impl FnOnce(&str) -> Result<T, &'static str>,
        parse_file: impl FnOnce(&Value) -> Result<T, &'static str>,
    ) -> Result<Option<T>, ConfigError> {
        if let Some(value) = env.get(self.env) {
            return parse_env(value.trim()).map(Some).map_err(|reason| {
                ConfigError(format!("Invalid Gemini API setting {}: {reason}", self.env))
            });
        }
        file.get(self.field)
            .map(parse_file)
            .transpose()
            .map_err(|reason| {
                ConfigError(format!(
                    "Invalid Gemini API setting googleAi.{}: {reason}",
                    self.field
                ))
            })
    }
}

const BASE_URL: Setting = Setting {
    env: "CCP_GOOGLE_AI_BASE_URL",
    field: "baseUrl",
};
const API_VERSION: Setting = Setting {
    env: "CCP_GOOGLE_AI_API_VERSION",
    field: "apiVersion",
};
const START_TIMEOUT: Setting = Setting {
    env: "CCP_GOOGLE_AI_START_TIMEOUT_SECS",
    field: "startTimeoutSecs",
};
const UNKNOWN_POLICY: Setting = Setting {
    env: "CCP_GOOGLE_AI_UNKNOWN_POLICY",
    field: "unknownPolicy",
};
const DROP_SCHEMA_KEYWORDS: Setting = Setting {
    env: "CCP_GOOGLE_AI_DROP_SCHEMA_KEYWORDS",
    field: "dropSchemaKeywords",
};
const UPSTREAM_STREAMING: Setting = Setting {
    env: "CCP_GOOGLE_AI_UPSTREAM_STREAMING",
    field: "upstreamStreaming",
};
const THOUGHT_BYTES: Setting = Setting {
    env: "CCP_GOOGLE_AI_MAX_THOUGHT_BYTES",
    field: "maxThoughtBytes",
};

pub(super) fn settings_env() -> HashMap<String, String> {
    let mut env = [
        PROXY_KEY_ENV,
        GEMINI_KEY_ENV,
        BASE_URL.env,
        API_VERSION.env,
        START_TIMEOUT.env,
        UNKNOWN_POLICY.env,
        DROP_SCHEMA_KEYWORDS.env,
        UPSTREAM_STREAMING.env,
        THOUGHT_BYTES.env,
    ]
    .into_iter()
    .filter_map(|name| {
        std::env::var(name)
            .ok()
            .map(|value| (name.to_owned(), value))
    })
    .collect::<HashMap<_, _>>();
    for (_, name, _) in LEGACY_SETTINGS {
        if std::env::var_os(name).is_some() {
            env.insert(name.to_owned(), String::new());
        }
    }
    env
}

fn string(value: &Value) -> Result<&str, &'static str> {
    value.as_str().map(str::trim).ok_or("must be a string")
}

fn parse_version(value: &str) -> Result<ApiVersion, &'static str> {
    match value {
        "v1" => Ok(ApiVersion::V1),
        "v1beta" => Ok(ApiVersion::V1Beta),
        _ => Err("must be v1 or v1beta"),
    }
}

fn parse_policy(value: &str) -> Result<UnknownPolicy, &'static str> {
    match value {
        "fail" => Ok(UnknownPolicy::Fail),
        "skip" => Ok(UnknownPolicy::Skip),
        _ => Err("must be fail or skip"),
    }
}

fn timeout_seconds(value: Option<u64>) -> Result<Duration, &'static str> {
    value
        .filter(|seconds| (30..=900).contains(seconds))
        .map(Duration::from_secs)
        .ok_or("must be an integer from 30 to 900 seconds")
}

fn schema_keyword(value: Option<&str>) -> Result<String, &'static str> {
    value
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(str::to_owned)
        .ok_or("must contain only non-empty strings")
}

fn thought_bytes(value: Option<usize>) -> Result<usize, &'static str> {
    value
        .filter(|bytes| (1..=MAX_THOUGHT_BYTES).contains(bytes))
        .ok_or("must be an integer from 1 to 8388608 bytes (8 MiB)")
}

/// Resolves env overrides over the `googleAi` JSON object, with no I/O.
///
/// # Errors
///
/// Returns an error for legacy settings or invalid selected values. A missing
/// API key is represented by `None` so local operations can still run.
pub fn resolve_google_ai_config(
    env: &HashMap<String, String>,
    file: Option<&Value>,
) -> Result<ResolvedGoogleAiConfig, ConfigError> {
    let empty = Map::new();
    let file = match file {
        Some(value) => value.as_object().ok_or_else(|| {
            ConfigError("Invalid Gemini API setting googleAi: must be a JSON object".into())
        })?,
        None => &empty,
    };
    for (field, name, replacement) in LEGACY_SETTINGS {
        if env.contains_key(name) {
            return Err(legacy_setting(name, replacement));
        }
        if file.contains_key(field) {
            return Err(legacy_setting(
                &format!("googleAi.{field}"),
                &format!("antigravity.{field}"),
            ));
        }
    }

    let base_url = BASE_URL.read(env, file, validate_api_base_url, |value| {
        validate_api_base_url(string(value)?)
    })?;
    let base_url = match base_url {
        Some(url) => url,
        None => validate_api_base_url(DEFAULT_BASE_URL).map_err(|reason| {
            ConfigError(format!("Invalid Gemini API default base URL: {reason}"))
        })?,
    };
    let api_version = API_VERSION.read(env, file, parse_version, |value| {
        parse_version(string(value)?)
    })?;
    let start_timeout = START_TIMEOUT.read(
        env,
        file,
        |value| timeout_seconds(value.parse().ok()),
        |value| timeout_seconds(value.as_u64()),
    )?;
    let unknown_policy = UNKNOWN_POLICY.read(env, file, parse_policy, |value| {
        parse_policy(string(value)?)
    })?;
    let drop_schema_keywords = DROP_SCHEMA_KEYWORDS.read(
        env,
        file,
        |value| {
            if value.is_empty() {
                return Ok(Vec::new());
            }
            value
                .split(',')
                .map(|part| schema_keyword(Some(part)))
                .collect()
        },
        |value| {
            let array = value.as_array().ok_or("must be an array of strings")?;
            array
                .iter()
                .map(|item| schema_keyword(item.as_str()))
                .collect()
        },
    )?;
    let upstream_streaming = UPSTREAM_STREAMING.read(
        env,
        file,
        |value| match value {
            "true" | "1" => Ok(true),
            "false" | "0" => Ok(false),
            _ => Err("must be true, false, 1, or 0"),
        },
        |value| value.as_bool().ok_or("must be a boolean"),
    )?;
    let max_thought_bytes = THOUGHT_BYTES.read(
        env,
        file,
        |value| thought_bytes(value.parse().ok()),
        |value| thought_bytes(value.as_u64().and_then(|bytes| usize::try_from(bytes).ok())),
    )?;

    let (api_key, api_key_source) = if let Some((key, source)) =
        [ApiKeySource::ProxyEnv, ApiKeySource::GeminiEnv]
            .into_iter()
            .find_map(|source| {
                env.get(source.setting())
                    .map(String::as_str)
                    .filter(|key| !key.trim_matches(' ').is_empty())
                    .map(|key| (key, source))
            }) {
        (Some(key), Some(source))
    } else {
        let key = file
            .get("apiKey")
            .map(|value| {
                value.as_str().ok_or_else(|| {
                    ConfigError(
                        "Invalid Gemini API setting googleAi.apiKey: must be a string".into(),
                    )
                })
            })
            .transpose()?
            .filter(|key| !key.trim_matches(' ').is_empty());
        (key, key.map(|_| ApiKeySource::File))
    };
    let api_key = match (api_key, api_key_source) {
        (Some(key), Some(source)) => {
            // Validate before trimming so leading or trailing control bytes also fail.
            if HeaderValue::from_str(key).is_err()
                || !key.bytes().all(|byte| (b' '..=b'~').contains(&byte))
            {
                return Err(ConfigError(format!(
                    "Invalid Gemini API setting {}: API key must contain only printable ASCII characters valid in an HTTP header value",
                    source.setting(),
                )));
            }
            Some(GeminiApiKey(key.trim_matches(' ').to_owned()))
        }
        _ => None,
    };

    Ok(ResolvedGoogleAiConfig {
        api_key,
        api_key_source,
        base_url,
        api_version: api_version.unwrap_or_default(),
        start_timeout: start_timeout.unwrap_or(RESPONSE_HEADER_TIMEOUT),
        unknown_policy: unknown_policy.unwrap_or_default(),
        drop_schema_keywords: drop_schema_keywords.unwrap_or_default(),
        upstream_streaming: upstream_streaming.unwrap_or(true),
        max_thought_bytes: max_thought_bytes.unwrap_or(DEFAULT_MAX_THOUGHT_BYTES),
    })
}

fn validate_api_base_url(value: &str) -> Result<Url, &'static str> {
    let url = Url::parse(value).map_err(|_| "not a valid URL")?;
    if let Some(Host::Domain(host)) = url.host()
        && matches!(
            host.trim_end_matches('.'),
            "cloudcode-pa.googleapis.com" | "daily-cloudcode-pa.googleapis.com"
        )
    {
        return Err(
            "Cloud Code PA belongs to the renamed antigravity provider; use antigravity.baseUrl or CCP_ANTIGRAVITY_BASE_URL for that provider",
        );
    }
    crate::config::validate_credential_url(&url)?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err("must not contain a query or fragment");
    }
    Ok(url)
}

#[cfg(test)]
#[path = "config_tests.rs"]
mod tests;
