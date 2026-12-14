//! OrcaRouter authentication: OAuth 2.0 + PKCE browser login, RFC 8628 device
//! authorization grant, stored login persistence, and CLI auth handlers.

use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use url::Url;

use crate::auth::{AuthStorage, FileAuthStore, InMemoryAuthStore};
use crate::paths;
use crate::providers::grok::auth::pkce::{PkceCodes, generate_pkce, generate_state};
use crate::providers::lmstudio::is_loopback_origin;

use super::config::{ApiKeySource, OrcaRouterSettings, validate_key_value};
use super::errors::{KEY_PAGE, KEY_SETTINGS, without_control_characters};

const APP_NAME: &str = "claude-code-proxy";
const LOGIN_COMMAND: &str = "claude-code-proxy orcarouter auth login";
const LOGIN_TIMEOUT: Duration = Duration::from_secs(300);
const MAX_AUTH_RESPONSE_BYTES: usize = 256 * 1024;
const DEFAULT_POLL_INTERVAL: Duration = Duration::from_secs(5);
const SLOW_DOWN_INCREMENT: Duration = Duration::from_secs(5);
const MIN_POLL_INTERVAL_SECS: u64 = 1;
const MAX_POLL_INTERVAL_SECS: u64 = 60;
const DEFAULT_DEVICE_CODE_LIFETIME: Duration = Duration::from_secs(600);
const MAX_DEVICE_CODE_LIFETIME: Duration = Duration::from_secs(1800);
const MAX_USER_CODE_LEN: usize = 32;
const GRANT_DEVICE_CODE: &str = "urn:ietf:params:oauth:grant-type:device_code";

/// Persisted OrcaRouter key minted by `orcarouter auth login` or `device`.
#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct StoredAuth {
    pub key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_id: Option<String>,
    pub scope: String,
    pub obtained_at_ms: u64,
    pub oauth_host: String,
}

impl fmt::Debug for StoredAuth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StoredAuth")
            .field("key", &format_args!("<redacted>"))
            .field("user_id", &self.user_id)
            .field("scope", &self.scope)
            .field("obtained_at_ms", &self.obtained_at_ms)
            .field("oauth_host", &self.oauth_host)
            .finish()
    }
}

/// Storage backend for OrcaRouter's minted API key.
#[derive(Clone)]
pub enum AuthStore {
    Empty,
    File { primary: PathBuf, legacy: PathBuf },
    Memory(InMemoryAuthStore<StoredAuth>),
}

impl AuthStore {
    pub fn from_process_env() -> Self {
        Self::File {
            primary: paths::provider_auth_file("orcarouter"),
            legacy: paths::provider_legacy_auth_file("orcarouter"),
        }
    }

    pub fn at_paths(primary: impl Into<PathBuf>, legacy: impl Into<PathBuf>) -> Self {
        Self::File {
            primary: primary.into(),
            legacy: legacy.into(),
        }
    }

    pub fn in_memory() -> Self {
        Self::Memory(InMemoryAuthStore::new())
    }

    pub fn empty() -> Self {
        Self::Empty
    }

    pub fn path(&self) -> String {
        match self {
            Self::Empty => "none".to_string(),
            Self::File { primary, .. } => primary.to_string_lossy().into_owned(),
            Self::Memory(store) => store.path(),
        }
    }

    pub fn load(&self) -> anyhow::Result<Option<StoredAuth>> {
        match self {
            Self::Empty => Ok(None),
            Self::File { primary, legacy } => {
                if let Some(auth) = load_and_validate_file(primary)? {
                    return Ok(Some(auth));
                }
                if primary != legacy
                    && let Some(auth) = load_and_validate_file(legacy)?
                {
                    return Ok(Some(auth));
                }
                Ok(None)
            }
            Self::Memory(store) => match store.load()? {
                Some(auth) => validate_stored_auth(auth, "memory").map(Some),
                None => Ok(None),
            },
        }
    }

    pub fn save(&self, auth: StoredAuth) -> anyhow::Result<()> {
        let auth = validate_stored_auth(auth, "new login")?;
        match self {
            Self::Empty => anyhow::bail!("OrcaRouter auth storage is disabled"),
            Self::File { primary, legacy } => FileAuthStore::new(
                primary.to_string_lossy().into_owned(),
                legacy.to_string_lossy().into_owned(),
            )
            .save(auth),
            Self::Memory(store) => store.save(auth),
        }
    }

    pub fn clear(&self) -> anyhow::Result<()> {
        match self {
            Self::Empty => Ok(()),
            Self::File { primary, legacy } => FileAuthStore::<StoredAuth>::new(
                primary.to_string_lossy().into_owned(),
                legacy.to_string_lossy().into_owned(),
            )
            .clear(),
            Self::Memory(store) => store.clear(),
        }
    }
}

fn load_and_validate_file(path: &std::path::Path) -> anyhow::Result<Option<StoredAuth>> {
    let raw = match fs::read_to_string(path) {
        Ok(raw) => raw,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(anyhow::anyhow!(
                "Failed to read OrcaRouter auth file {}: {err}",
                path.display()
            ));
        }
    };
    let auth: StoredAuth = serde_json::from_str(&raw)
        .map_err(|err| anyhow::anyhow!("Invalid OrcaRouter auth file {}: {err}", path.display()))?;
    let label = path.to_string_lossy().into_owned();
    validate_stored_auth(auth, &label).map(Some)
}

fn validate_stored_auth(mut auth: StoredAuth, location: &str) -> anyhow::Result<StoredAuth> {
    if auth.scope != "api" {
        anyhow::bail!(
            "Invalid OrcaRouter credential scope {:?} in {location}; expected \"api\"",
            auth.scope
        );
    }
    auth.key = validate_key_value(&auth.key)
        .map_err(|reason| anyhow::anyhow!("Invalid OrcaRouter key in {location}: {reason}"))?;
    Ok(auth)
}

#[derive(Debug, Deserialize)]
struct Discovery {
    issuer: String,
    authorization_endpoint: String,
    token_endpoint: String,
    response_types_supported: Vec<String>,
    grant_types_supported: Vec<String>,
    code_challenge_methods_supported: Vec<String>,
    token_endpoint_auth_methods_supported: Vec<String>,
}

#[derive(Deserialize)]
struct KeyExchangeResponse {
    key: String,
    #[serde(default)]
    user_id: Option<String>,
    #[serde(default)]
    scope: Option<String>,
}

#[derive(Deserialize)]
struct DeviceAuthResponse {
    device_code: String,
    user_code: String,
    #[serde(default)]
    verification_uri: Option<String>,
    #[serde(default)]
    verification_uri_complete: Option<String>,
    #[serde(default)]
    expires_in: Option<u64>,
    #[serde(default)]
    interval: Option<u64>,
}

enum DevicePoll {
    Auth(KeyExchangeResponse),
    Pending,
    SlowDown,
}

pub trait DeviceRuntime {
    fn monotonic_now(&self) -> Instant;
    fn unix_time_ms(&self) -> u64;
    fn sleep(&self, duration: Duration);
}

pub struct SystemRuntime;

impl DeviceRuntime for SystemRuntime {
    fn monotonic_now(&self) -> Instant {
        Instant::now()
    }

    fn unix_time_ms(&self) -> u64 {
        now_ms()
    }

    fn sleep(&self, duration: Duration) {
        std::thread::sleep(duration);
    }
}

pub(super) fn blocking_client(oauth_host: &str) -> anyhow::Result<reqwest::blocking::Client> {
    let builder = reqwest::blocking::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(20));
    let builder = if is_loopback_origin(oauth_host) {
        builder.no_proxy()
    } else {
        builder
    };
    Ok(builder.build()?)
}

fn read_bounded_blocking(mut response: reqwest::blocking::Response) -> anyhow::Result<Vec<u8>> {
    if response
        .content_length()
        .is_some_and(|size| size as usize > MAX_AUTH_RESPONSE_BYTES)
    {
        anyhow::bail!("OrcaRouter auth response exceeds the size limit");
    }
    let mut buf = Vec::new();
    let mut chunk = [0_u8; 8192];
    loop {
        let read = response.read(&mut chunk)?;
        if read == 0 {
            break;
        }
        if buf.len().saturating_add(read) > MAX_AUTH_RESPONSE_BYTES {
            anyhow::bail!("OrcaRouter auth response exceeds the size limit");
        }
        buf.extend_from_slice(&chunk[..read]);
    }
    Ok(buf)
}

fn discover(client: &reqwest::blocking::Client, oauth_host: &str) -> anyhow::Result<Discovery> {
    let url = format!("{oauth_host}/.well-known/openid-configuration");
    let response = client.get(url).send()?;
    if !response.status().is_success() {
        anyhow::bail!(
            "OrcaRouter OIDC discovery failed with HTTP {}",
            response.status().as_u16()
        );
    }
    let bytes = read_bounded_blocking(response)?;
    let discovery: Discovery = serde_json::from_slice(&bytes)?;
    validate_discovery(&discovery, oauth_host)?;
    Ok(discovery)
}

fn validate_origin_url(raw: &str, oauth_host: &str, label: &str) -> anyhow::Result<Url> {
    let expected = Url::parse(oauth_host)?;
    let url = Url::parse(raw)?;
    let allow_http = is_loopback_origin(oauth_host);
    let scheme_ok = url.scheme() == "https" || (allow_http && url.scheme() == "http");
    if !scheme_ok
        || !url.username().is_empty()
        || url.password().is_some()
        || url.origin() != expected.origin()
    {
        anyhow::bail!("{label} is outside the configured OrcaRouter OAuth host");
    }
    Ok(url)
}

fn validate_discovery(discovery: &Discovery, oauth_host: &str) -> anyhow::Result<()> {
    if discovery.issuer.trim_end_matches('/') != oauth_host.trim_end_matches('/') {
        anyhow::bail!("OrcaRouter OIDC discovery issuer mismatch");
    }
    validate_origin_url(
        &discovery.authorization_endpoint,
        oauth_host,
        "authorization_endpoint",
    )?;
    validate_origin_url(&discovery.token_endpoint, oauth_host, "token_endpoint")?;
    if !discovery
        .response_types_supported
        .iter()
        .any(|v| v == "code")
        || !discovery
            .grant_types_supported
            .iter()
            .any(|v| v == "authorization_code")
        || !discovery
            .code_challenge_methods_supported
            .iter()
            .any(|v| v == "S256")
        || !discovery
            .token_endpoint_auth_methods_supported
            .iter()
            .any(|v| v == "none")
    {
        anyhow::bail!("OrcaRouter OIDC metadata lacks required PKCE capabilities");
    }
    Ok(())
}

pub fn build_authorize_url(
    authorization_endpoint: &str,
    callback_url: &str,
    pkce: &PkceCodes,
    state: &str,
) -> anyhow::Result<String> {
    let mut url = Url::parse(authorization_endpoint)?;
    url.query_pairs_mut()
        .append_pair("callback_url", callback_url)
        .append_pair("code_challenge", &pkce.challenge)
        .append_pair("code_challenge_method", "S256")
        .append_pair("state", state)
        .append_pair("app_name", APP_NAME)
        .append_pair("scope", "api");
    Ok(url.into())
}

pub fn browser_login(oauth_host: &str, store: &AuthStore) -> anyhow::Result<StoredAuth> {
    let client = blocking_client(oauth_host)?;
    let discovery = discover(&client, oauth_host)?;
    let listener = TcpListener::bind("127.0.0.1:0")?;
    listener.set_nonblocking(true)?;
    let port = listener.local_addr()?.port();
    let callback_url = format!("http://127.0.0.1:{port}/auth/callback");
    let pkce = generate_pkce();
    let state = generate_state();
    let auth_url = build_authorize_url(
        &discovery.authorization_endpoint,
        &callback_url,
        &pkce,
        &state,
    )?;

    println!("Open this URL in your browser to authorize:\n\n  {auth_url}\n");
    if let Err(err) = open_browser(
        &auth_url,
        std::env::consts::OS,
        std::process::Command::spawn,
    ) {
        println!("Could not open browser automatically: {err}");
    }
    let code = wait_for_callback(&listener, &state, LOGIN_TIMEOUT)?;
    let minted = exchange_code(&client, &discovery.token_endpoint, &code, &pkce)?;
    let auth = into_stored_auth(minted, oauth_host, now_ms())?;
    store.save(auth.clone())?;
    Ok(auth)
}

fn exchange_code(
    client: &reqwest::blocking::Client,
    token_endpoint: &str,
    code: &str,
    pkce: &PkceCodes,
) -> anyhow::Result<KeyExchangeResponse> {
    let response = client
        .post(token_endpoint)
        .json(&serde_json::json!({
            "code": code,
            "code_verifier": pkce.verifier,
        }))
        .send()?;
    if !response.status().is_success() {
        anyhow::bail!(
            "OrcaRouter token exchange failed with HTTP {}",
            response.status().as_u16()
        );
    }
    let bytes = read_bounded_blocking(response)?;
    Ok(serde_json::from_slice(&bytes)?)
}

fn into_stored_auth(
    minted: KeyExchangeResponse,
    oauth_host: &str,
    obtained_at_ms: u64,
) -> anyhow::Result<StoredAuth> {
    let scope = minted.scope.unwrap_or_else(|| "api".to_string());
    if scope != "api" {
        anyhow::bail!("OrcaRouter granted unexpected scope {scope:?}; expected \"api\"");
    }
    let key = validate_key_value(&minted.key)
        .map_err(|reason| anyhow::anyhow!("OrcaRouter returned an invalid API key: {reason}"))?;
    let user_id = minted
        .user_id
        .map(|id| without_control_characters(id.trim()))
        .filter(|id| !id.is_empty());
    Ok(StoredAuth {
        key,
        user_id,
        scope,
        obtained_at_ms,
        oauth_host: oauth_host.trim_end_matches('/').to_string(),
    })
}

fn wait_for_callback(
    listener: &TcpListener,
    state: &str,
    timeout: Duration,
) -> anyhow::Result<String> {
    let deadline = Instant::now() + timeout;
    loop {
        if Instant::now() >= deadline {
            anyhow::bail!("OrcaRouter OAuth login timed out");
        }
        match listener.accept() {
            Ok((mut stream, _)) => match handle_callback(&mut stream, state) {
                Callback::Code(code) => return Ok(code),
                Callback::Terminal(error) => anyhow::bail!(error),
                Callback::Ignore => {}
            },
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(error) => return Err(error.into()),
        }
    }
}

enum Callback {
    Code(String),
    Terminal(String),
    Ignore,
}

fn handle_callback(stream: &mut TcpStream, expected_state: &str) -> Callback {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let mut buffer = [0_u8; 8192];
    let Ok(length) = stream.read(&mut buffer) else {
        return Callback::Ignore;
    };
    let request = String::from_utf8_lossy(&buffer[..length]);
    let Some(target) = request.lines().next().and_then(|line| {
        let mut parts = line.split_whitespace();
        (parts.next() == Some("GET"))
            .then(|| parts.next())
            .flatten()
    }) else {
        return Callback::Ignore;
    };
    let Ok(url) = Url::parse(&format!("http://127.0.0.1{target}")) else {
        return Callback::Ignore;
    };
    if url.path() != "/auth/callback" {
        respond(stream, "404 Not Found", "Not found");
        return Callback::Ignore;
    }
    let params: HashMap<_, _> = url.query_pairs().into_owned().collect();
    if let Some(error) = params.get("error") {
        respond(stream, "400 Bad Request", "Authorization failed");
        let clean = without_control_characters(error);
        return Callback::Terminal(format!("OrcaRouter authorization was denied ({clean})"));
    }
    let valid_state = params
        .get("state")
        .is_some_and(|value| constant_time_eq(value, expected_state));
    let code = params.get("code").filter(|value| !value.is_empty());
    if !valid_state || code.is_none() {
        respond(stream, "400 Bad Request", "Invalid authorization callback");
        return Callback::Terminal("OrcaRouter authorization callback is invalid".into());
    }
    respond(
        stream,
        "200 OK",
        "Authorization received. Return to the terminal.",
    );
    Callback::Code(code.unwrap().clone())
}

fn constant_time_eq(left: &str, right: &str) -> bool {
    if left.len() != right.len() {
        return false;
    }
    left.bytes()
        .zip(right.bytes())
        .fold(0_u8, |diff, (a, b)| diff | (a ^ b))
        == 0
}

fn respond(stream: &mut TcpStream, status: &str, body: &str) {
    let response = format!(
        "HTTP/1.1 {status}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(response.as_bytes());
}

fn open_browser(
    url: &str,
    platform: &str,
    execute: impl FnOnce(&mut std::process::Command) -> std::io::Result<std::process::Child>,
) -> anyhow::Result<()> {
    let command = match platform {
        "macos" => ("open", vec![url]),
        "linux" => ("xdg-open", vec![url]),
        "windows" => ("rundll32.exe", vec!["url.dll,FileProtocolHandler", url]),
        _ => return Ok(()),
    };
    execute(std::process::Command::new(command.0).args(command.1))?;
    Ok(())
}

#[cfg(test)]
use open_browser as open_login_url;

#[cfg(test)]
#[allow(clippy::duplicate_mod)]
#[path = "../../../tests/support/oauth_browser_launch.rs"]
mod browser_launch_tests;

pub fn device_login(oauth_host: &str, store: &AuthStore) -> anyhow::Result<StoredAuth> {
    let client = blocking_client(oauth_host)?;
    device_login_with(oauth_host, store, &client, &SystemRuntime)
}

pub fn device_login_with(
    oauth_host: &str,
    store: &AuthStore,
    client: &reqwest::blocking::Client,
    runtime: &dyn DeviceRuntime,
) -> anyhow::Result<StoredAuth> {
    let minted = run_device_flow(client, oauth_host, runtime)?;
    let auth = into_stored_auth(minted, oauth_host, runtime.unix_time_ms())?;
    store.save(auth.clone())?;
    Ok(auth)
}

fn run_device_flow(
    client: &reqwest::blocking::Client,
    oauth_host: &str,
    runtime: &dyn DeviceRuntime,
) -> anyhow::Result<KeyExchangeResponse> {
    let auth = request_device_code(client, oauth_host)?;
    let visit = verification_url(&auth, oauth_host)?;
    let user_code = display_user_code(&auth.user_code)?;
    println!(
        "\nOpen this URL on any device to authorize:\n\n  {visit}\n\nand enter the code:  {user_code}\n"
    );

    let mut interval = auth
        .interval
        .map(|secs| Duration::from_secs(secs.clamp(MIN_POLL_INTERVAL_SECS, MAX_POLL_INTERVAL_SECS)))
        .unwrap_or(DEFAULT_POLL_INTERVAL);
    let lifetime = auth
        .expires_in
        .map(Duration::from_secs)
        .unwrap_or(DEFAULT_DEVICE_CODE_LIFETIME)
        .min(MAX_DEVICE_CODE_LIFETIME);
    let deadline = runtime
        .monotonic_now()
        .checked_add(lifetime)
        .ok_or_else(|| anyhow::anyhow!("OrcaRouter device code lifetime is too large"))?;
    let expired = || {
        anyhow::anyhow!(
            "OrcaRouter device login timed out after {}s",
            lifetime.as_secs()
        )
    };

    loop {
        let remaining = deadline.saturating_duration_since(runtime.monotonic_now());
        if remaining.is_zero() {
            return Err(expired());
        }
        runtime.sleep(interval.min(remaining));
        if runtime.monotonic_now() >= deadline {
            return Err(expired());
        }
        match poll_device_token(client, oauth_host, &auth.device_code)? {
            DevicePoll::Auth(minted) => return Ok(minted),
            DevicePoll::Pending => {}
            DevicePoll::SlowDown => {
                interval = interval.saturating_add(SLOW_DOWN_INCREMENT);
            }
        }
    }
}

fn request_device_code(
    client: &reqwest::blocking::Client,
    oauth_host: &str,
) -> anyhow::Result<DeviceAuthResponse> {
    let response = client
        .post(format!("{oauth_host}/api/v1/auth/device/code"))
        .json(&serde_json::json!({
            "app_name": APP_NAME,
            "scope": "api",
        }))
        .send()?;
    if !response.status().is_success() {
        anyhow::bail!(
            "OrcaRouter device authorization failed with HTTP {}",
            response.status().as_u16()
        );
    }
    let bytes = read_bounded_blocking(response)?;
    Ok(serde_json::from_slice(&bytes)?)
}

fn verification_url(auth: &DeviceAuthResponse, oauth_host: &str) -> anyhow::Result<String> {
    let Some(raw) = auth
        .verification_uri_complete
        .as_deref()
        .or(auth.verification_uri.as_deref())
    else {
        return Ok(format!("{oauth_host}/device"));
    };
    let parsed = validate_origin_url(raw, oauth_host, "verification_uri")?;
    Ok(parsed.to_string())
}

fn display_user_code(raw: &str) -> anyhow::Result<String> {
    let code: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
        .take(MAX_USER_CODE_LEN)
        .collect();
    if code.is_empty() {
        anyhow::bail!("OrcaRouter device authorization returned an empty user code");
    }
    Ok(code)
}

fn poll_device_token(
    client: &reqwest::blocking::Client,
    oauth_host: &str,
    device_code: &str,
) -> anyhow::Result<DevicePoll> {
    let response = client
        .post(format!("{oauth_host}/api/v1/auth/device/token"))
        .json(&serde_json::json!({
            "grant_type": GRANT_DEVICE_CODE,
            "device_code": device_code,
        }))
        .send()?;
    let status = response.status();
    let bytes = read_bounded_blocking(response)?;
    if status.is_success() {
        return Ok(DevicePoll::Auth(serde_json::from_slice(&bytes)?));
    }
    let body: serde_json::Value =
        serde_json::from_slice(&bytes).unwrap_or_else(|_| serde_json::json!({}));
    match body.get("error").and_then(serde_json::Value::as_str) {
        Some("authorization_pending") => Ok(DevicePoll::Pending),
        Some("slow_down") => Ok(DevicePoll::SlowDown),
        Some(error) => {
            let clean = without_control_characters(error);
            anyhow::bail!("OrcaRouter device login failed: {clean}")
        }
        None => anyhow::bail!(
            "OrcaRouter device login failed with HTTP {}",
            status.as_u16()
        ),
    }
}

pub(super) fn status_report(
    resolved: Option<Result<OrcaRouterSettings, impl std::fmt::Display>>,
    store: &AuthStore,
    now_ms: u64,
    disabled_message: &str,
) -> (Vec<String>, Option<String>, Option<String>) {
    let settings = match resolved {
        None => return (Vec::new(), None, Some(disabled_message.to_string())),
        Some(Err(error)) => return (Vec::new(), None, Some(error.to_string())),
        Some(Ok(settings)) => settings,
    };

    if let Some(key) = &settings.api_key {
        let lines = vec![
            "Authenticated: true".to_string(),
            format!("Source: {}", key.source().setting()),
            format!("Base URL: {}", settings.base_url),
            format!("OAuth host: {}", settings.oauth_host),
        ];
        return (lines, None, None);
    }

    match store.load() {
        Ok(Some(stored)) => {
            let mut lines = vec![
                format!("Auth path: {}", store.path()),
                "Authenticated: true".to_string(),
                format!(
                    "Source: {} (stored login)",
                    ApiKeySource::StoredLogin.setting()
                ),
            ];
            if let Some(user_id) = &stored.user_id {
                lines.push(format!("User ID: {user_id}"));
            }
            lines.push(format!("Base URL: {}", settings.base_url));
            lines.push(format!("OAuth host: {}", settings.oauth_host));
            lines.push(format!(
                "Logged in: {} ago",
                human_duration(now_ms.saturating_sub(stored.obtained_at_ms) / 1000)
            ));
            (lines, None, None)
        }
        Ok(None) => {
            let lines = vec![
                "Authenticated: false".to_string(),
                format!("Base URL: {}", settings.base_url),
                format!("OAuth host: {}", settings.oauth_host),
            ];
            let guidance = format!(
                "Run: {LOGIN_COMMAND} (or set {KEY_SETTINGS} to a key created at {KEY_PAGE})"
            );
            (lines, Some(guidance), Some("Not authenticated".to_string()))
        }
        Err(error) => (Vec::new(), None, Some(error.to_string())),
    }
}

pub(super) fn logout_with(
    resolved: Option<Result<OrcaRouterSettings, impl std::fmt::Display>>,
    store: &AuthStore,
) -> anyhow::Result<String> {
    store.clear()?;
    let mut lines = vec![format!(
        "OrcaRouter proxy credentials removed from {}. Any minted API key stays active under Authorized Apps at https://www.orcarouter.ai/console until revoked there.",
        store.path()
    )];
    if let Some(Ok(settings)) = resolved
        && let Some(key) = &settings.api_key
    {
        lines.push(format!(
            "Note: an API key is still configured via {}; unset or remove it to stop using that key.",
            key.source().setting()
        ));
    }
    Ok(lines.join("\n"))
}

pub(super) fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn human_duration(total_secs: u64) -> String {
    let days = total_secs / 86_400;
    let hours = total_secs % 86_400 / 3_600;
    let minutes = total_secs % 3_600 / 60;
    match (days, hours) {
        (0, 0) => format!("{minutes}m"),
        (0, _) => format!("{hours}h {minutes}m"),
        _ => format!("{days}d {hours}h"),
    }
}

#[cfg(test)]
#[path = "auth_tests.rs"]
mod tests;
