//! Carries a Gemini Interactions thought step in an Anthropic thinking signature.

use std::fmt;

use base64::{DecodeSliceError, Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use serde::{
    Serialize,
    de::{DeserializeSeed, Deserializer, Error as _, MapAccess, SeqAccess, Visitor},
};
use serde_json::{Map, Value, map::Entry};
use sha2::{Digest as _, Sha256};

/// The exact prefix of Gemini Developer API thought envelopes.
pub const ENVELOPE_PREFIX: &str = "ccp:google-ai:v2:";

const VERSION: u8 = 2;
const CHECKSUM_BYTES: usize = 16;
const ENVELOPE_OVERHEAD: usize = ENVELOPE_PREFIX.len() + 1 + (CHECKSUM_BYTES * 8).div_ceil(6);

/// The original model and complete thought step from a decoded envelope.
#[non_exhaustive]
pub struct ThoughtEnvelope {
    /// The model name used in the original upstream request.
    pub model: String,
    /// The upstream thought step, including any unfamiliar fields.
    pub step: Value,
}

impl fmt::Debug for ThoughtEnvelope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ThoughtEnvelope").finish_non_exhaustive()
    }
}

/// A content-free reason an envelope could not be encoded or decoded.
#[derive(Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("{}", self.reason())]
#[non_exhaustive]
pub enum EnvelopeError {
    /// The envelope is larger than the caller's byte cap.
    TooLarge,
    /// There is no separator between the payload and the checksum.
    MissingSeparator,
    /// There is more than one payload/checksum separator.
    ExtraSeparator,
    /// The payload or checksum is empty.
    EmptyPart,
    /// The payload is not unpadded URL-safe Base64.
    InvalidPayloadBase64,
    /// The checksum is not unpadded URL-safe Base64.
    InvalidChecksumBase64,
    /// The checksum does not decode to 16 bytes.
    InvalidChecksumLength,
    /// The checksum does not match the payload.
    ChecksumMismatch,
    /// The payload is not valid JSON.
    InvalidJson,
    /// A JSON object contains two instances of the same key.
    DuplicateKey,
    /// The payload is not an object or has unexpected envelope fields.
    InvalidPayloadShape,
    /// The version is missing or is not the expected integer.
    InvalidVersion,
    /// The model is missing or is not a string.
    InvalidModel,
    /// The envelope does not contain a thought step.
    MissingStep,
    /// The thought step is not an object.
    InvalidStep,
    /// The payload could not be serialized as JSON.
    SerializationFailed,
    /// The decoder would reject or alter the encoded envelope.
    NotRoundTrippable,
}

impl fmt::Debug for EnvelopeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.reason())
    }
}

impl EnvelopeError {
    /// Returns a stable reason label without any payload content.
    pub const fn reason(self) -> &'static str {
        match self {
            Self::TooLarge => "too_large",
            Self::MissingSeparator => "missing_separator",
            Self::ExtraSeparator => "extra_separator",
            Self::EmptyPart => "empty_part",
            Self::InvalidPayloadBase64 => "invalid_payload_base64",
            Self::InvalidChecksumBase64 => "invalid_checksum_base64",
            Self::InvalidChecksumLength => "invalid_checksum_length",
            Self::ChecksumMismatch => "checksum_mismatch",
            Self::InvalidJson => "invalid_json",
            Self::DuplicateKey => "duplicate_key",
            Self::InvalidPayloadShape => "invalid_payload_shape",
            Self::InvalidVersion => "invalid_version",
            Self::InvalidModel => "invalid_model",
            Self::MissingStep => "missing_step",
            Self::InvalidStep => "invalid_step",
            Self::SerializationFailed => "serialization_failed",
            Self::NotRoundTrippable => "not_round_trippable",
        }
    }
}

/// Returns whether `signature` has our exact prefix, even if its body is invalid.
pub fn is_google_ai_thought_signature(signature: &str) -> bool {
    signature.starts_with(ENVELOPE_PREFIX)
}

/// Returns the envelope size above which a caller should log a large thought.
///
/// Compare the encoded signature's byte length with `>` against this threshold.
pub const fn large_thought_threshold(cap: usize) -> usize {
    cap / 4
}

/// Encodes the whole JSON `step` with the `model` name sent upstream.
///
/// `cap` is the inclusive byte limit for the full signature string, including
/// the prefix, the unpadded Base64 payload, the period, and the unpadded Base64
/// checksum. The checksum detects corruption; it does not authenticate the sender.
/// Exact number round trips rely on `serde_json`'s `float_roundtrip` feature.
/// The encoder never returns a signature the decoder would reject or alter.
///
/// # Errors
///
/// Fails when `step` is not a JSON object, serialization fails, the encoded
/// signature exceeds `cap`, or the decoder cannot reproduce the original
/// model and step (for example, if the step is too deeply nested).
pub fn encode_envelope(model: &str, step: &Value, cap: usize) -> Result<String, EnvelopeError> {
    #[derive(Serialize)]
    struct Payload<'a> {
        v: u8,
        model: &'a str,
        step: &'a Value,
    }

    if !step.is_object() {
        return Err(EnvelopeError::InvalidStep);
    }
    // Borrow the step so the JSON tree is not copied before serialization.
    let payload = serde_json::to_vec(&Payload {
        v: VERSION,
        model,
        step,
    })
    .map_err(|_| EnvelopeError::SerializationFailed)?;
    let len = base64::encoded_len(payload.len(), false)
        .and_then(|bytes| bytes.checked_add(ENVELOPE_OVERHEAD))
        .filter(|&bytes| bytes <= cap)
        .ok_or(EnvelopeError::TooLarge)?;

    let mut signature = String::with_capacity(len);
    signature.push_str(ENVELOPE_PREFIX);
    URL_SAFE_NO_PAD.encode_string(&payload, &mut signature);
    signature.push('.');
    URL_SAFE_NO_PAD.encode_string(checksum(&payload), &mut signature);
    drop(payload);

    match decode_envelope(&signature, cap) {
        Ok(Some(decoded)) if decoded.model == model && decoded.step == *step => Ok(signature),
        _ => Err(EnvelopeError::NotRoundTrippable),
    }
}

/// Decodes our envelope, or returns `Ok(None)` without inspecting a foreign signature.
///
/// # Errors
///
/// Returns a content-free reason if a signature with our prefix is malformed,
/// has the wrong checksum, or exceeds the full signature byte limit `cap`.
pub fn decode_envelope(
    signature: &str,
    cap: usize,
) -> Result<Option<ThoughtEnvelope>, EnvelopeError> {
    let Some(body) = signature.strip_prefix(ENVELOPE_PREFIX) else {
        return Ok(None);
    };
    if signature.len() > cap {
        return Err(EnvelopeError::TooLarge);
    }
    let (payload, encoded_checksum) = body
        .split_once('.')
        .ok_or(EnvelopeError::MissingSeparator)?;
    if encoded_checksum.contains('.') {
        return Err(EnvelopeError::ExtraSeparator);
    }
    if payload.is_empty() || encoded_checksum.is_empty() {
        return Err(EnvelopeError::EmptyPart);
    }

    let mut decoded_checksum = [0; CHECKSUM_BYTES];
    match URL_SAFE_NO_PAD.decode_slice(encoded_checksum, &mut decoded_checksum) {
        Ok(CHECKSUM_BYTES) => {}
        Ok(_) | Err(DecodeSliceError::OutputSliceTooSmall) => {
            return Err(EnvelopeError::InvalidChecksumLength);
        }
        Err(DecodeSliceError::DecodeError(_)) => return Err(EnvelopeError::InvalidChecksumBase64),
    }
    let payload = URL_SAFE_NO_PAD
        .decode(payload)
        .map_err(|_| EnvelopeError::InvalidPayloadBase64)?;
    if decoded_checksum != checksum(&payload) {
        return Err(EnvelopeError::ChecksumMismatch);
    }

    let value = parse_literal_json(&payload)?;
    let Value::Object(mut fields) = value else {
        return Err(EnvelopeError::InvalidPayloadShape);
    };
    if fields.remove("v").and_then(|v| v.as_u64()) != Some(u64::from(VERSION)) {
        return Err(EnvelopeError::InvalidVersion);
    }
    let Some(Value::String(model)) = fields.remove("model") else {
        return Err(EnvelopeError::InvalidModel);
    };
    let step = fields.remove("step").ok_or(EnvelopeError::MissingStep)?;
    if !step.is_object() {
        return Err(EnvelopeError::InvalidStep);
    }
    if !fields.is_empty() {
        return Err(EnvelopeError::InvalidPayloadShape);
    }
    Ok(Some(ThoughtEnvelope { model, step }))
}

/// Parses one JSON value without interpreting any object key as a Serde marker.
///
/// Uses `serde_json`'s number parsing and nesting limit, but does not limit
/// input size. The caller must supply a byte-bounded slice. Keys must be unique
/// within each object, including nested ones.
///
/// # Errors
///
/// Returns [`EnvelopeError::DuplicateKey`] on a repeated key, or
/// [`EnvelopeError::InvalidJson`] for other parse failures or trailing data.
pub fn parse_literal_json(input: &[u8]) -> Result<Value, EnvelopeError> {
    let mut deserializer = serde_json::Deserializer::from_slice(input);
    let mut duplicate_key = false;
    let value = LiteralJson(&mut duplicate_key)
        .deserialize(&mut deserializer)
        .map_err(|_| {
            if duplicate_key {
                EnvelopeError::DuplicateKey
            } else {
                EnvelopeError::InvalidJson
            }
        })?;
    deserializer.end().map_err(|_| EnvelopeError::InvalidJson)?;
    Ok(value)
}

// The seed reuses this visitor for each child instead of invoking Value's
// deserializer, which interprets a reserved object key when raw_value is enabled.
// Sharing the flag lets us classify duplicate keys without retaining Serde errors.
struct LiteralJson<'a>(&'a mut bool);

impl<'de> DeserializeSeed<'de> for LiteralJson<'_> {
    type Value = Value;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for LiteralJson<'_> {
    type Value = Value;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_unit<E: serde::de::Error>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_bool<E: serde::de::Error>(self, value: bool) -> Result<Value, E> {
        Ok(Value::Bool(value))
    }

    fn visit_i64<E: serde::de::Error>(self, value: i64) -> Result<Value, E> {
        Ok(Value::from(value))
    }

    fn visit_u64<E: serde::de::Error>(self, value: u64) -> Result<Value, E> {
        Ok(Value::from(value))
    }

    fn visit_f64<E: serde::de::Error>(self, value: f64) -> Result<Value, E> {
        serde_json::Number::from_f64(value)
            .map(Value::Number)
            .ok_or_else(|| E::custom("non-finite JSON number"))
    }

    fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Value, E> {
        Ok(Value::String(value.to_owned()))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let mut values = Vec::new();
        while let Some(value) = seq.next_element_seed(LiteralJson(self.0))? {
            values.push(value);
        }
        Ok(Value::Array(values))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Value, A::Error> {
        let mut fields = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            match fields.entry(key) {
                Entry::Occupied(_) => {
                    *self.0 = true;
                    return Err(A::Error::custom("duplicate JSON object key"));
                }
                Entry::Vacant(entry) => {
                    entry.insert(map.next_value_seed(LiteralJson(self.0))?);
                }
            }
        }
        Ok(Value::Object(fields))
    }
}

fn checksum(payload: &[u8]) -> [u8; CHECKSUM_BYTES] {
    let mut checksum = [0; CHECKSUM_BYTES];
    checksum.copy_from_slice(&Sha256::digest(payload)[..CHECKSUM_BYTES]);
    checksum
}

/// Joins summary text for display, substituting `[<type> summary]` for non-text elements.
///
/// Elements without a string type and text elements without string text do
/// not contribute display text. Replay uses the original step, not this string.
pub fn display_text(step: &Value) -> String {
    let mut text = String::new();
    if let Some(summary) = step.get("summary").and_then(Value::as_array) {
        for item in summary {
            match item.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if let Some(part) = item.get("text").and_then(Value::as_str) {
                        text.push_str(part);
                    }
                }
                Some(kind) => {
                    text.push('[');
                    text.push_str(kind);
                    text.push_str(" summary]");
                }
                None => {}
            }
        }
    }
    text
}

#[cfg(test)]
#[path = "envelope_tests.rs"]
mod tests;
