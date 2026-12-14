//! Live model catalog: `GET {base_url}/v1/models`, read with the active
//! API key and cached briefly so repeated listings stay responsive.

use std::time::Duration;

use http::{StatusCode, header::AUTHORIZATION};
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokio::time::Instant;

use crate::providers::vertex::client::{MAX_METADATA_BODY_BYTES, read_bounded};

use super::{config::OrcaRouterApiKey, errors::KEY_PAGE, request::proxy_model_id};

const CATALOG_TIMEOUT: Duration = Duration::from_secs(5);
const LIST_TTL: Duration = Duration::from_secs(300);
const FAILURE_TTL: Duration = Duration::from_secs(30);

pub(super) fn key_fingerprint(key: Option<&OrcaRouterApiKey>) -> Option<[u8; 32]> {
    key.map(|key| Sha256::digest(key.secret().as_bytes()).into())
}

pub(super) async fn fetch(
    client: &reqwest::Client,
    base_url: &str,
    key: &OrcaRouterApiKey,
) -> Result<Vec<String>, String> {
    let response = client
        .get(format!("{base_url}/v1/models"))
        .header(AUTHORIZATION, key.bearer_header())
        .timeout(CATALOG_TIMEOUT)
        .send()
        .await
        .map_err(|error| {
            if error.is_timeout() {
                format!(
                    "OrcaRouter at {base_url} did not answer within {}s",
                    CATALOG_TIMEOUT.as_secs()
                )
            } else {
                format!("Could not reach OrcaRouter at {base_url}")
            }
        })?;
    let status = response.status();
    if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
        return Err(format!(
            "OrcaRouter at {base_url} rejected the API key from {} (HTTP {}); check it, run `claude-code-proxy orcarouter auth login`, or create one at {KEY_PAGE}",
            key.source().setting(),
            status.as_u16()
        ));
    }
    if !status.is_success() {
        return Err(format!(
            "OrcaRouter at {base_url} answered HTTP {}",
            status.as_u16()
        ));
    }
    let (body, cut) = read_bounded(response, MAX_METADATA_BODY_BYTES).await;
    if cut {
        return Err(format!(
            "OrcaRouter at {base_url} sent a model list that broke off or is longer than {} MiB",
            MAX_METADATA_BODY_BYTES / (1024 * 1024)
        ));
    }
    parse(&body).ok_or_else(|| {
        format!("OrcaRouter at {base_url} returned a model list the proxy cannot read")
    })
}

/// Extracts `orcarouter/...` chat-capable model IDs from OrcaRouter's
/// `/v1/models` payload.
fn parse(body: &[u8]) -> Option<Vec<String>> {
    let value: Value = serde_json::from_slice(body).ok()?;
    let entries = value.get("data")?.as_array()?;
    let mut models: Vec<String> = entries
        .iter()
        .filter(|entry| supports_messages_or_chat(entry))
        .filter_map(|entry| entry.get("id").and_then(Value::as_str))
        .filter(|id| !id.trim().is_empty() && !id.chars().any(char::is_control))
        .map(proxy_model_id)
        .collect();
    models.sort_unstable();
    models.dedup();
    Some(models)
}

fn supports_messages_or_chat(entry: &Value) -> bool {
    match entry.get("supported_endpoint_types") {
        None | Some(Value::Null) => true,
        Some(Value::Array(types)) if types.is_empty() => true,
        Some(Value::Array(types)) => types.iter().any(|endpoint| {
            matches!(
                endpoint.as_str(),
                Some("anthropic" | "openai" | "openai-response")
            )
        }),
        Some(_) => false,
    }
}

#[derive(Debug, Default)]
pub(super) struct CatalogCache {
    key_fingerprint: Option<[u8; 32]>,
    models: Option<Vec<String>>,
    last: Option<Last>,
}

#[derive(Debug)]
enum Last {
    Listed(Instant),
    Failed { error: String, at: Instant },
}

impl CatalogCache {
    pub(super) fn sync_key(&mut self, fingerprint: Option<[u8; 32]>) {
        if self.key_fingerprint != fingerprint {
            self.key_fingerprint = fingerprint;
            self.models = None;
            self.last = None;
        }
    }

    pub(super) fn clear(&mut self) {
        self.key_fingerprint = None;
        self.models = None;
        self.last = None;
    }

    pub(super) fn models(&self) -> Vec<String> {
        self.models.clone().unwrap_or_default()
    }

    pub(super) fn cached(&self, now: Instant) -> Option<Result<Option<String>, String>> {
        match self.last.as_ref()? {
            Last::Listed(at) if now.saturating_duration_since(*at) < LIST_TTL => Some(Ok(None)),
            Last::Failed { error, at } if now.saturating_duration_since(*at) < FAILURE_TTL => {
                Some(self.failure(error))
            }
            _ => None,
        }
    }

    pub(super) fn record(
        &mut self,
        read: Result<Vec<String>, String>,
        now: Instant,
    ) -> Result<Option<String>, String> {
        match read {
            Ok(models) => {
                self.models = Some(models);
                self.last = Some(Last::Listed(now));
                Ok(None)
            }
            Err(error) => {
                let answer = self.failure(&error);
                self.last = Some(Last::Failed { error, at: now });
                answer
            }
        }
    }

    fn failure(&self, error: &str) -> Result<Option<String>, String> {
        match self.models {
            Some(_) => Ok(Some(format!(
                "listed earlier; the latest read of the list failed: {error}"
            ))),
            None => Err(error.to_string()),
        }
    }
}

#[cfg(test)]
#[path = "catalog_tests.rs"]
mod tests;
