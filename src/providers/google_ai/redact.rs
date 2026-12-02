//! Capture and diagnostic redaction for the Gemini API provider.

use std::{fmt, sync::Arc};

use serde_json::{Value, json};

use super::config::{GeminiApiKey, api_key_prefix};
use crate::providers::{
    opencode::chat::redact_every_string,
    vertex::sanitize::{redact_secrets, sanitize_vertex_text},
};

/// Removes the request's API key and its prefix, including their ASCII-lowercase forms.
#[derive(Clone)]
pub(super) struct Redactor(Arc<Secrets>);

struct Secrets {
    literal: [String; 4],
    escaped_percent: Option<[String; 4]>,
}

impl fmt::Debug for Redactor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Redactor(<redacted>)")
    }
}

impl Redactor {
    /// Prepares literal and once-percent-encoded forms of the request's API key.
    /// Double encoding and mixed bare and escaped percent signs in one occurrence
    /// are out of scope.
    pub(super) fn new(key: &GeminiApiKey) -> Self {
        let key = key.secret();
        let lowercase = key.to_ascii_lowercase();
        let secrets = [
            key,
            api_key_prefix(key),
            &lowercase,
            api_key_prefix(&lowercase),
        ];
        // The Vertex matcher handles escapes for other bytes but only
        // matches a literal percent sign as itself.
        let escaped_percent = key
            .contains('%')
            .then(|| secrets.map(|secret| secret.replace('%', "%25")));
        Self(Arc::new(Secrets {
            literal: secrets.map(str::to_owned),
            escaped_percent,
        }))
    }

    fn redact(&self, text: &str, redact: fn(&str, &[&str]) -> String) -> String {
        let literal = self.0.literal.each_ref().map(String::as_str);
        if let Some(escaped) = &self.0.escaped_percent {
            let secrets = [literal, escaped.each_ref().map(String::as_str)];
            redact(text, secrets.as_flattened())
        } else {
            redact(text, &literal)
        }
    }

    /// Scrubs and bounds prose for diagnostic messages and log fields.
    pub(super) fn text(&self, text: &str) -> String {
        self.redact(text, sanitize_vertex_text)
    }

    /// Replaces only the secrets, preserving the rest of the string.
    pub(super) fn plain(&self, text: &str) -> String {
        self.redact(text, redact_secrets)
    }

    /// Removes signatures, inline media, proxy envelopes, and secrets from upstream traffic.
    pub(super) fn upstream(&self, value: &Value) -> Value {
        match value {
            Value::Object(object) => {
                let media = matches!(
                    object.get("type").and_then(Value::as_str),
                    Some("image" | "audio" | "video" | "document")
                );
                // Do not clone or scan the contents of fields that are removed whole.
                Value::Object(
                    object
                        .iter()
                        .map(|(key, item)| {
                            let item = if key == "signature" || (media && key == "data") {
                                "[redacted]".into()
                            } else {
                                self.upstream(item)
                            };
                            (self.plain(key), item)
                        })
                        .collect(),
                )
            }
            Value::Array(items) => {
                Value::Array(items.iter().map(|item| self.upstream(item)).collect())
            }
            Value::String(text) if text.starts_with("ccp:") => "[redacted]".into(),
            Value::String(text) => self.plain(text).into(),
            other => other.clone(),
        }
    }

    /// Replaces secrets in strings and object keys without applying upstream payload rules.
    pub(super) fn capture(&self, value: &Value) -> Value {
        redact_every_string(value, &|text| self.plain(text))
    }

    /// Sanitizes complete JSON error bodies; otherwise records only size and completeness.
    pub(super) fn error_body(&self, body: &[u8], complete: bool) -> Value {
        if complete && let Ok(value) = serde_json::from_slice(body) {
            return redact_every_string(&value, &|text| self.text(text));
        }
        json!({"bytes": body.len(), "complete": complete})
    }
}

#[cfg(test)]
#[path = "redact_tests.rs"]
mod tests;
