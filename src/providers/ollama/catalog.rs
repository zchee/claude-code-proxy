//! The live model list: `GET {base}/api/tags`, read with the key and kept
//! for a while, because `models` and `GET /v1/models` ask for it often.

use std::time::Duration;

use http::{StatusCode, header::AUTHORIZATION};
use serde_json::Value;
use tokio::time::Instant;

use crate::providers::vertex::client::{MAX_METADATA_BODY_BYTES, read_bounded};

use super::{config::OllamaApiKey, errors::KEY_PAGE, request::MODEL_PREFIX};

/// A listing must not hang on a server that accepts the connection but does
/// not answer.
const CATALOG_TIMEOUT: Duration = Duration::from_secs(3);

/// How long a list that was read is used before it is read again.
const LIST_TTL: Duration = Duration::from_secs(300);

/// How long a failed read is answered from memory, so an outage does not
/// cost every listing the full timeout.
const FAILURE_TTL: Duration = Duration::from_secs(30);

/// Reads the model list from `base_url` with `key`.
///
/// # Errors
///
/// The reason for the operator, naming the key's setting for a 401 or 403
/// and never the key.
pub(super) async fn fetch(
    client: &reqwest::Client,
    base_url: &str,
    key: &OllamaApiKey,
) -> Result<Vec<String>, String> {
    let response = client
        .get(format!("{base_url}/api/tags"))
        .header(AUTHORIZATION, key.bearer_header())
        .timeout(CATALOG_TIMEOUT)
        .send()
        .await
        .map_err(|error| {
            if error.is_timeout() {
                format!(
                    "Ollama Cloud at {base_url} did not answer within {}s",
                    CATALOG_TIMEOUT.as_secs()
                )
            } else {
                format!("Could not reach Ollama Cloud at {base_url}")
            }
        })?;
    let status = response.status();
    if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
        return Err(format!(
            "Ollama Cloud at {base_url} rejected the API key from {} (HTTP {}); check it, or create one at {KEY_PAGE}",
            key.source().setting(),
            status.as_u16()
        ));
    }
    if !status.is_success() {
        return Err(format!(
            "Ollama Cloud at {base_url} answered HTTP {}",
            status.as_u16()
        ));
    }
    let (body, cut) = read_bounded(response, MAX_METADATA_BODY_BYTES).await;
    if cut {
        return Err(format!(
            "Ollama Cloud at {base_url} sent a model list that broke off or is longer than {} MiB",
            MAX_METADATA_BODY_BYTES / (1024 * 1024)
        ));
    }
    parse(&body).ok_or_else(|| {
        format!("Ollama Cloud at {base_url} returned a model list the proxy cannot read")
    })
}

/// The `ollama/` names of a `/api/tags` body, sorted and without
/// duplicates, or `None` when it is not such a body.
///
/// An entry is kept when it has no `capabilities` (the documented schema
/// has none) or when they include `completion`; an entry that lists other
/// capabilities only cannot answer a Messages request. Its name is `model`,
/// else `name`. An entry whose name holds a control character (below 0x20,
/// 0x7f, or 0x80 to 0x9f) is dropped, since `models` prints the names on a
/// terminal.
fn parse(body: &[u8]) -> Option<Vec<String>> {
    let value: Value = serde_json::from_slice(body).ok()?;
    let entries = value.get("models")?.as_array()?;
    let mut models: Vec<String> = entries
        .iter()
        .filter(|entry| {
            entry
                .get("capabilities")
                .and_then(Value::as_array)
                .is_none_or(|capabilities| {
                    capabilities
                        .iter()
                        .any(|capability| capability.as_str() == Some("completion"))
                })
        })
        .filter_map(|entry| {
            ["model", "name"]
                .into_iter()
                .filter_map(|field| entry.get(field).and_then(Value::as_str))
                .find(|name| !name.trim().is_empty())
        })
        .filter(|name| !name.chars().any(char::is_control))
        .map(|name| format!("{MODEL_PREFIX}{name}"))
        .collect();
    models.sort_unstable();
    models.dedup();
    Some(models)
}

/// The last list read and when, and the last failure, decided by the time
/// passed in. Two listings that arrive together after the list expired may
/// both read it; that is harmless, so nothing serialises them.
#[derive(Debug, Default)]
pub(super) struct CatalogCache {
    models: Option<Vec<String>>,
    last: Option<Last>,
}

#[derive(Debug)]
enum Last {
    Listed(Instant),
    Failed { error: String, at: Instant },
}

impl CatalogCache {
    /// The models of the last list read, or none.
    pub(super) fn models(&self) -> Vec<String> {
        self.models.clone().unwrap_or_default()
    }

    /// What a listing at `now` answers without reading: `None` when the
    /// list must be read.
    pub(super) fn cached(&self, now: Instant) -> Option<Result<Option<String>, String>> {
        match self.last.as_ref()? {
            Last::Listed(at) if now.saturating_duration_since(*at) < LIST_TTL => Some(Ok(None)),
            Last::Failed { error, at } if now.saturating_duration_since(*at) < FAILURE_TTL => {
                Some(self.failure(error))
            }
            _ => None,
        }
    }

    /// Records a read made at `now` and returns what the listing answers: a
    /// list read is used as it is; a failure keeps the list read earlier,
    /// with a note that says why it was not refreshed, and is an error when
    /// no list was ever read.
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
