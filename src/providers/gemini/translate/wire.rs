//! Classify decoded Interactions frames before response reduction.

use std::{collections::HashSet, fmt};

use serde_json::{Map, Value};
use thiserror::Error;

use crate::anthropic::sse::SseEvent;
use crate::providers::gemini::config::UnknownPolicy;

/// Whether the client preserves trailing thinking.
pub const TAIL_THINKING_KEPT: bool = false;
/// Whether the client preserves thinking-only messages.
pub const THOUGHT_ONLY_KEPT: bool = false;
/// Whether the client preserves trailing thinking in a truncated tool prefix.
pub const TAIL_PREFIX_THINKING_KEPT: bool = false;

/// One already-decoded transport frame.
pub enum Frame<'a> {
    /// An SSE event, including a possible `[DONE]` data marker.
    Sse(&'a SseEvent),
    /// The complete JSON body of a non-streaming upstream Interaction.
    Interaction(&'a [u8]),
    /// A comment without event data.
    Comment,
    /// Upstream EOF.
    End,
    /// An upstream disconnect or idle timeout.
    Broken,
}

/// A protocol problem without payload contents in its formatting.
#[derive(Error, PartialEq, Eq)]
pub enum WireError {
    /// An expected JSON shape or value was absent or mistyped.
    #[error("malformed Gemini {0}")]
    Malformed(&'static str),
    /// A value is outside the supported protocol; the bounded name is for client errors only.
    #[error("unsupported Gemini {0}")]
    Unsupported(&'static str, String),
    /// The upstream would lose replay data if ignored.
    #[error("cannot skip Gemini {0} carrying a signature")]
    SignedSkip(&'static str),
    /// The upstream violated event order or indexing.
    #[error("invalid Gemini event order: {0}")]
    Order(&'static str),
    /// A terminal snapshot element could not be classified.
    #[error("unsupported Gemini terminal snapshot step at index {0}")]
    Snapshot(usize),
    /// The terminal snapshot has more slots than the response can retain.
    #[error("Gemini terminal snapshot exceeds the step limit")]
    Overflow,
}

impl fmt::Debug for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed(kind) => f.debug_tuple("Malformed").field(kind).finish(),
            Self::Unsupported(kind, _) => f.debug_tuple("Unsupported").field(kind).finish(),
            Self::SignedSkip(kind) => f.debug_tuple("SignedSkip").field(kind).finish(),
            Self::Order(reason) => f.debug_tuple("Order").field(reason).finish(),
            Self::Snapshot(index) => f.debug_tuple("Snapshot").field(index).finish(),
            Self::Overflow => f.write_str("Overflow"),
        }
    }
}

/// A diagnostic with bounded names for explicit logging, omitted from `Debug`.
#[derive(Clone, PartialEq, Eq, Hash)]
pub enum WireDiagnostic {
    /// An unrecognized key inside an extensible metadata container.
    UnknownMetadataKey(String),
    /// An unrecognized event, step, or delta discarded under the skip policy.
    UnknownSkipped {
        /// The category of element skipped.
        element: &'static str,
        /// The escaped and bounded discriminator.
        kind: String,
    },
    /// The number of unretained diagnostic occurrences after saturation.
    Suppressed(usize),
}

impl fmt::Debug for WireDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownMetadataKey(key) => f
                .debug_struct("UnknownMetadataKey")
                .field("length", &key.len())
                .finish(),
            Self::UnknownSkipped { element, kind } => f
                .debug_struct("UnknownSkipped")
                .field("element", element)
                .field("length", &kind.len())
                .finish(),
            Self::Suppressed(count) => f.debug_tuple("Suppressed").field(count).finish(),
        }
    }
}

/// Normalized Interaction status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Generation continues.
    InProgress,
    /// The model issued a function call.
    RequiresAction,
    /// Generation finished.
    Completed,
    /// Generation failed.
    Failed,
    /// Generation was cancelled.
    Cancelled,
    /// The output was cut short.
    Incomplete,
    /// The interaction exhausted its budget.
    BudgetExceeded,
    /// The interaction requires a continuation request.
    RequiresContinuation,
}

impl Status {
    /// Return the upstream spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InProgress => "in_progress",
            Self::RequiresAction => "requires_action",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::Incomplete => "incomplete",
            Self::BudgetExceeded => "budget_exceeded",
            Self::RequiresContinuation => "requires_continuation",
        }
    }
}

/// Cumulative upstream usage fields needed downstream.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    /// Total prompt tokens, including cached tokens.
    pub input: Option<u64>,
    /// Cached prompt tokens.
    pub cached: Option<u64>,
    /// Generated tokens excluding hidden thought tokens.
    pub output: Option<u64>,
    /// Hidden thought tokens.
    pub thought: Option<u64>,
}

impl Usage {
    pub(super) fn update(&mut self, latest: Self) {
        self.input = latest.input.or(self.input);
        self.cached = latest.cached.or(self.cached);
        self.output = latest.output.or(self.output);
        self.thought = latest.thought.or(self.thought);
    }
}

/// A permitted upstream step before semantic validation.
#[derive(PartialEq)]
pub enum Step {
    /// A complete or partial opaque thought object.
    Thought(Value),
    /// The concatenated text from a model output step.
    Text(String),
    /// A function call; validation of these fields is deferred until completion.
    Call {
        /// Server-generated call identifier.
        id: Option<String>,
        /// Declared function name.
        name: Option<String>,
        /// Initial argument value.
        arguments: Option<Value>,
    },
}

impl fmt::Debug for Step {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Thought(_) => "Thought",
            Self::Text(_) => "Text",
            Self::Call { .. } => "Call",
        })
    }
}

impl Step {
    fn kind(&self) -> StepKind {
        match self {
            Self::Thought(_) => StepKind::Thought,
            Self::Text(_) => StepKind::Text,
            Self::Call { .. } => StepKind::Call,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StepKind {
    Thought,
    Text,
    Call,
    Ignored,
}

/// Data appended to the currently open upstream step.
#[derive(PartialEq)]
pub enum Delta {
    /// Append a summary value unchanged.
    Summary(Value),
    /// Replace the upstream thought signature.
    Signature(String),
    /// Append visible text.
    Text(String),
    /// Ignore presentation-only annotations.
    Annotation,
    /// Append a function argument fragment.
    Arguments(String),
}

impl fmt::Debug for Delta {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Summary(_) => "Summary",
            Self::Signature(_) => "Signature",
            Self::Text(_) => "Text",
            Self::Annotation => "Annotation",
            Self::Arguments(_) => "Arguments",
        })
    }
}

/// An upstream error to be mapped and sanitized by the HTTP stage.
#[derive(PartialEq)]
pub struct UpstreamError {
    code: Option<String>,
    message: Option<String>,
}

impl UpstreamError {
    /// Returns the raw upstream code and message. The caller must sanitize both before logging or forwarding.
    pub fn untrusted_code_and_message(&self) -> (Option<&str>, Option<&str>) {
        (self.code.as_deref(), self.message.as_deref())
    }
}

impl fmt::Debug for UpstreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UpstreamError").finish_non_exhaustive()
    }
}

/// A terminal Interaction snapshot.
#[derive(PartialEq)]
pub struct Terminal {
    /// Final status from the Interaction object.
    pub status: Status,
    /// The terminal snapshot in upstream index order; `None` is a skipped step.
    pub steps: Vec<Option<Step>>,
}

impl fmt::Debug for Terminal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Terminal")
            .field("status", &self.status)
            .field("step_count", &self.steps.len())
            .finish()
    }
}

/// Exactly one normalized event from a frame or the transport driver.
#[derive(PartialEq)]
pub enum Event {
    /// The interaction was created; record its identifier.
    Created(Option<String>),
    /// An upstream status update.
    Status(Status),
    /// Open a classified step at this upstream index.
    Start(usize, Step),
    /// Open an ignored step at this upstream index.
    Tomb(usize),
    /// Append data to the open step.
    Delta(usize, Delta),
    /// Close the open step.
    Stop(usize),
    /// The upstream completed the Interaction.
    Terminal(Terminal),
    /// An error reported in an upstream event.
    UpErr(UpstreamError),
    /// Upstream EOF or `[DONE]`.
    End,
    /// Upstream disconnect or idle timeout.
    Broken,
    /// A malformed frame or unsupported protocol element.
    Invalid(WireError),
    /// An upstream element intentionally ignored.
    Skipped,
    /// An upstream comment frame.
    Comment,
    /// A downstream keepalive tick.
    Tick,
    /// The pre-commit start deadline expired.
    Deadline,
    /// The downstream dropped the request.
    Cancel,
    /// The response exceeded its buffer limit.
    Overflow,
}

impl fmt::Debug for Event {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Created(_) => f.write_str("Created"),
            Self::Status(status) => f.debug_tuple("Status").field(status).finish(),
            Self::Start(index, step) => f.debug_tuple("Start").field(index).field(step).finish(),
            Self::Tomb(index) => f.debug_tuple("Tomb").field(index).finish(),
            Self::Delta(index, delta) => f.debug_tuple("Delta").field(index).field(delta).finish(),
            Self::Stop(index) => f.debug_tuple("Stop").field(index).finish(),
            Self::Terminal(terminal) => f.debug_tuple("Terminal").field(terminal).finish(),
            Self::UpErr(_) => f.write_str("UpErr"),
            Self::End => f.write_str("End"),
            Self::Broken => f.write_str("Broken"),
            Self::Invalid(error) => f.debug_tuple("Invalid").field(error).finish(),
            Self::Skipped => f.write_str("Skipped"),
            Self::Comment => f.write_str("Comment"),
            Self::Tick => f.write_str("Tick"),
            Self::Deadline => f.write_str("Deadline"),
            Self::Cancel => f.write_str("Cancel"),
            Self::Overflow => f.write_str("Overflow"),
        }
    }
}

/// One classified frame with separate usage and diagnostic side effects.
#[derive(Debug, PartialEq)]
pub struct Classified {
    /// The normalized event.
    pub event: Event,
    /// Any cumulative usage carried by this frame.
    pub usage: Usage,
    /// Deduplicated diagnostics safe for request logging.
    pub diagnostics: Vec<WireDiagnostic>,
}

const MAX_DIAGNOSTICS: usize = 32;
const MAX_LABEL_BYTES: usize = 64;

/// Ordering and diagnostic deduplication for a single upstream attempt.
pub struct Classifier {
    policy: UnknownPolicy,
    created: bool,
    next_index: usize,
    open: Option<StepKind>,
    snapshot_step_limit: usize,
    seen: HashSet<WireDiagnostic>,
    suppressed: usize,
}

impl Classifier {
    /// Start a fresh attempt with an explicit policy and maximum snapshot slot count.
    pub fn new(policy: UnknownPolicy, snapshot_step_limit: usize) -> Self {
        Self {
            policy,
            created: false,
            next_index: 0,
            open: None,
            snapshot_step_limit,
            seen: HashSet::new(),
            suppressed: 0,
        }
    }

    /// Drain the single suppression summary when the attempt ends.
    pub(super) fn take_suppressed(&mut self) -> Option<WireDiagnostic> {
        let count = std::mem::take(&mut self.suppressed);
        (count != 0).then_some(WireDiagnostic::Suppressed(count))
    }

    fn diagnostic(&mut self, out: &mut Classified, diagnostic: WireDiagnostic) {
        if self.seen.contains(&diagnostic) {
            return;
        }
        if self.seen.len() == MAX_DIAGNOSTICS {
            self.suppressed = self.suppressed.saturating_add(1);
            return;
        }
        self.seen.insert(diagnostic.clone());
        out.diagnostics.push(diagnostic);
    }

    fn skip(
        &mut self,
        out: &mut Classified,
        value: &Value,
        category: &'static str,
        kind: &str,
    ) -> Result<Event, WireError> {
        if self.policy == UnknownPolicy::Fail {
            return Err(unsupported(category, kind));
        }
        guard_skip(value, category)?;
        self.diagnostic(
            out,
            WireDiagnostic::UnknownSkipped {
                element: category,
                kind: bounded_label(kind),
            },
        );
        Ok(Event::Skipped)
    }

    fn metadata(&mut self, out: &mut Classified, map: &Map<String, Value>, known: &[&str]) {
        for key in map.keys().filter(|key| !known.contains(&key.as_str())) {
            self.diagnostic(out, WireDiagnostic::UnknownMetadataKey(bounded_label(key)));
        }
    }

    fn annotations(
        &mut self,
        out: &mut Classified,
        annotations: Option<&Value>,
    ) -> Result<(), WireError> {
        let Some(annotations) = annotations else {
            return Ok(());
        };
        for annotation in annotations
            .as_array()
            .ok_or(WireError::Malformed("annotations"))?
        {
            let annotation = object(annotation, "annotation")?;
            self.metadata(out, annotation, ANNOTATION_KEYS);
        }
        Ok(())
    }

    fn usage(
        &mut self,
        out: &mut Classified,
        value: Option<Value>,
        cumulative: bool,
    ) -> Result<(), WireError> {
        let Some(value) = value else { return Ok(()) };
        let map = object(&value, "usage")?;
        self.metadata(out, map, USAGE_KEYS);
        if cumulative {
            out.usage.update(Usage {
                input: number(map, "total_input_tokens")?,
                cached: number(map, "total_cached_tokens")?,
                output: number(map, "total_output_tokens")?,
                thought: number(map, "total_thought_tokens")?,
            });
        }
        Ok(())
    }

    fn created(
        &mut self,
        mut map: Map<String, Value>,
        out: &mut Classified,
    ) -> Result<Event, WireError> {
        if self.created || self.next_index != 0 {
            return Err(WireError::Order(
                "interaction.created must precede all steps and occur at most once",
            ));
        }
        let id = if let Some(interaction) = map.remove("interaction") {
            let mut interaction = into_object(interaction, "interaction")?;
            self.metadata(out, &interaction, INTERACTION_KEYS);
            self.usage(out, interaction.remove("usage"), true)?;
            if let Some(value) = interaction.remove("status") {
                status(value.as_str().ok_or(WireError::Malformed("status"))?)?;
            }
            if let Some(steps) = interaction.remove("steps")
                && !steps.as_array().is_some_and(Vec::is_empty)
            {
                return Err(WireError::Order(
                    "interaction.created may not contain steps",
                ));
            }
            optional_string(interaction.remove("id"), "interaction id")?
        } else {
            None
        };
        self.created = true;
        Ok(Event::Created(id))
    }

    fn terminal(&mut self, value: Value, out: &mut Classified) -> Result<Event, WireError> {
        let mut map = into_object(value, "interaction")?;
        self.metadata(out, &map, INTERACTION_KEYS);
        self.usage(out, map.remove("usage"), true)?;
        let status = status(text(&map, "status")?)?;
        let steps = match map.remove("steps") {
            None => Vec::new(),
            Some(Value::Array(steps)) if steps.len() > self.snapshot_step_limit => {
                return Err(WireError::Overflow);
            }
            Some(Value::Array(steps)) => steps
                .into_iter()
                .enumerate()
                .map(|(index, step)| self.step(step, out).map_err(|_| WireError::Snapshot(index)))
                .collect::<Result<_, _>>()?,
            Some(_) => return Err(WireError::Malformed("terminal steps")),
        };
        Ok(Event::Terminal(Terminal { status, steps }))
    }

    fn sse(&mut self, frame: &SseEvent, out: &mut Classified) -> Result<Event, WireError> {
        if frame.data.trim() == "[DONE]" {
            return Ok(Event::End);
        }
        if frame.data.is_empty() && frame.event.is_none() {
            return Ok(Event::Comment);
        }
        let value = parse_upstream_json(frame.data.as_bytes(), "event JSON")?;
        let map = object(&value, "event")?;
        let kind = text(map, "event_type")?;
        if frame.event.as_deref().is_some_and(|name| name != kind) {
            return Err(WireError::Order("SSE event name disagrees with event_type"));
        }
        let keys: &[&str] = match kind {
            "interaction.created" | "interaction.completed" => &["interaction"],
            "interaction.status_update" => {
                &["interaction_id", "status", "continuation_token", "usage"]
            }
            "step.start" => &["index", "step"],
            "step.delta" => &["index", "delta", "metadata"],
            "step.stop" => &["index", "usage", "step_usage"],
            "error" => &["error"],
            _ => return self.skip(out, &value, "event type", kind),
        };
        keys_only(map, &[keys, &["event_type", "event_id"]], "event key")?;
        let kind = kind.to_owned();
        let mut map = into_object(value, "event")?;
        match kind.as_str() {
            "interaction.created" => self.created(map, out),
            "interaction.completed" => self.terminal(take(&mut map, "interaction")?, out),
            "interaction.status_update" => {
                // `interaction_id` is allowed above but, like `continuation_token`, never read,
                // so it is not validated: an interaction sent with `store: false` has no ID and
                // Google then omits the field although its OpenAPI schema lists it as required.
                self.usage(out, map.remove("usage"), true)?;
                status(text(&map, "status")?).map(Event::Status)
            }
            "step.start" => self.start(map, out),
            "step.delta" => self.delta(map, out),
            "step.stop" => {
                let index = self.open_index(&map)?;
                if self.open == Some(StepKind::Ignored) {
                    for value in map.values() {
                        guard_skip(value, "ignored step stop")?;
                    }
                }
                self.usage(out, map.remove("usage"), true)?;
                self.usage(out, map.remove("step_usage"), false)?;
                self.open = None;
                Ok(Event::Stop(index))
            }
            "error" => {
                let mut error = map
                    .remove("error")
                    .map(|value| into_object(value, "error"))
                    .transpose()?
                    .unwrap_or_default();
                keys_only(&error, &[&["code", "message"]], "error key")?;
                Ok(Event::UpErr(UpstreamError {
                    code: optional_string(error.remove("code"), "error code")?,
                    message: optional_string(error.remove("message"), "error message")?,
                }))
            }
            _ => Err(unsupported("event type", &kind)),
        }
    }

    fn start(
        &mut self,
        mut map: Map<String, Value>,
        out: &mut Classified,
    ) -> Result<Event, WireError> {
        let index = read_index(&map)?;
        if self.open.is_some() || index != self.next_index {
            return Err(WireError::Order(
                "step.start must open the next sequential index",
            ));
        }
        let step = self.step(take(&mut map, "step")?, out)?;
        let (step_kind, event) = if let Some(step) = step {
            (step.kind(), Event::Start(index, step))
        } else {
            (StepKind::Ignored, Event::Tomb(index))
        };
        self.next_index += 1;
        self.open = Some(step_kind);
        Ok(event)
    }

    fn step(&mut self, value: Value, out: &mut Classified) -> Result<Option<Step>, WireError> {
        let kind = text(object(&value, "step")?, "type")?;
        if matches!(kind, "thought" | "model_output" | "function_call") {
            parse_step(self, value, out).map(Some)
        } else {
            self.skip(out, &value, "step type", kind)?;
            Ok(None)
        }
    }

    fn open_index(&self, map: &Map<String, Value>) -> Result<usize, WireError> {
        let index = read_index(map)?;
        if self.open.is_none() || index.checked_add(1) != Some(self.next_index) {
            return Err(WireError::Order(
                "step.delta or step.stop requires the open index",
            ));
        }
        Ok(index)
    }

    fn delta(
        &mut self,
        mut map: Map<String, Value>,
        out: &mut Classified,
    ) -> Result<Event, WireError> {
        let index = self.open_index(&map)?;
        let open = self.open.ok_or(WireError::Order("no open step"))?;
        if open == StepKind::Ignored {
            for value in map.values() {
                guard_skip(value, "ignored step delta")?;
            }
            return Ok(Event::Skipped);
        }
        let value = take(&mut map, "delta")?;
        let delta = object(&value, "delta")?;
        let kind = text(delta, "type")?;
        let (owner, keys): (StepKind, &[&str]) = match kind {
            "thought_summary" => (StepKind::Thought, &["content"]),
            "thought_signature" => (StepKind::Thought, &["signature"]),
            "text" => (StepKind::Text, &["text"]),
            "text_annotation_delta" => (StepKind::Text, &["annotations"]),
            "arguments_delta" => (StepKind::Call, &["arguments"]),
            _ => {
                // Check the entire frame, including its metadata, before discarding it.
                for value in map.values() {
                    guard_skip(value, "delta event")?;
                }
                return self.skip(out, &value, "delta type", kind);
            }
        };
        if owner != open {
            return Err(unsupported("delta for the open step", kind));
        }
        keys_only(delta, &[keys, &["type"]], "delta key")?;
        let delta = match kind {
            "thought_summary" => Delta::Summary(
                delta
                    .get("content")
                    .cloned()
                    .ok_or(WireError::Malformed("thought summary content"))?,
            ),
            "thought_signature" => Delta::Signature(text(delta, "signature")?.to_owned()),
            "text" => Delta::Text(text(delta, "text")?.to_owned()),
            "text_annotation_delta" => {
                self.annotations(out, delta.get("annotations"))?;
                Delta::Annotation
            }
            "arguments_delta" => Delta::Arguments(text(delta, "arguments")?.to_owned()),
            _ => return Err(unsupported("delta type", kind)),
        };
        if let Some(metadata) = map.remove("metadata") {
            let mut metadata = into_object(metadata, "delta metadata")?;
            keys_only(&metadata, &[&["total_usage"]], "delta metadata key")?;
            self.usage(out, metadata.remove("total_usage"), true)?;
        }
        Ok(Event::Delta(index, delta))
    }
}

/// Classify exactly one frame, enforcing the allowlist and per-attempt ordering.
/// The caller must bound the input size before classification.
pub fn classify_frame(classifier: &mut Classifier, frame: Frame<'_>) -> Classified {
    let mut out = Classified {
        event: Event::Comment,
        usage: Usage::default(),
        diagnostics: Vec::new(),
    };
    let result = match frame {
        Frame::Sse(frame) => classifier.sse(frame, &mut out),
        Frame::Interaction(bytes) if classifier.next_index == 0 && !classifier.created => {
            parse_upstream_json(bytes, "interaction JSON")
                .and_then(|interaction| classifier.terminal(interaction, &mut out))
        }
        Frame::Interaction(_) => Err(WireError::Order("whole Interaction after stream data")),
        Frame::Comment => Ok(Event::Comment),
        Frame::End => Ok(Event::End),
        Frame::Broken => Ok(Event::Broken),
    };
    out.event = result.unwrap_or_else(Event::Invalid);
    out
}

/// Parse an upstream JSON payload. The caller must bound its byte size before parsing.
fn parse_upstream_json(bytes: &[u8], context: &'static str) -> Result<Value, WireError> {
    super::envelope::parse_literal_json(bytes).map_err(|_| WireError::Malformed(context))
}

const USAGE_KEYS: &[&str] = &[
    "total_input_tokens",
    "initial_input_tokens",
    "input_tokens_by_modality",
    "total_cached_tokens",
    "cached_tokens_by_modality",
    "total_output_tokens",
    "output_tokens_by_modality",
    "total_tool_use_tokens",
    "tool_use_tokens_by_modality",
    "total_thought_tokens",
    "total_tokens",
    "grounding_tool_count",
];

const INTERACTION_KEYS: &[&str] = &[
    "id",
    "status",
    "steps",
    "usage",
    "model",
    "created",
    "updated",
    "service_tier",
    "object",
    "agent",
    "continuation_token",
    "generation_config",
    "system_instruction",
    "tools",
    "input",
    "response_modalities",
    "response_format",
    "response_mime_type",
    "previous_interaction_id",
    "environment",
    "environment_id",
    "webhook_config",
    "safety_settings",
    "labels",
    "errors",
    "stream",
    "store",
    "background",
    "agent_config",
    "max_total_tokens",
];

const ANNOTATION_KEYS: &[&str] = &[
    "type",
    "document_uri",
    "file_name",
    "source",
    "custom_metadata",
    "page_number",
    "media_id",
    "start_index",
    "end_index",
    "place_id",
    "name",
    "url",
    "review_snippets",
    "speaker",
    "style",
    "title",
    "text",
    "start_offset",
    "end_offset",
];

fn parse_step(
    classifier: &mut Classifier,
    value: Value,
    out: &mut Classified,
) -> Result<Step, WireError> {
    let map = object(&value, "step")?;
    match text(map, "type")? {
        "thought" => Ok(Step::Thought(value)),
        "model_output" => {
            keys_only(map, &[&["type", "content"]], "model output key")?;
            let mut normalized = String::new();
            if let Some(content) = map.get("content") {
                for item in content
                    .as_array()
                    .ok_or(WireError::Malformed("model output content"))?
                {
                    let item = object(item, "model output content item")?;
                    let kind = text(item, "type")?;
                    if kind != "text" {
                        return Err(unsupported("model output content type", kind));
                    }
                    keys_only(
                        item,
                        &[&["type", "text", "annotations"]],
                        "model output content key",
                    )?;
                    classifier.annotations(out, item.get("annotations"))?;
                    normalized.push_str(text(item, "text")?);
                }
            }
            Ok(Step::Text(normalized))
        }
        "function_call" => {
            keys_only(
                map,
                &[&["type", "id", "name", "arguments"]],
                "function call key",
            )?;
            let mut map = into_object(value, "function call")?;
            Ok(Step::Call {
                id: optional_string(map.remove("id"), "function call id")?,
                name: optional_string(map.remove("name"), "function call name")?,
                arguments: map.remove("arguments"),
            })
        }
        kind => Err(unsupported("step type", kind)),
    }
}

fn status(value: &str) -> Result<Status, WireError> {
    match value {
        "in_progress" => Ok(Status::InProgress),
        "requires_action" => Ok(Status::RequiresAction),
        "completed" => Ok(Status::Completed),
        "failed" => Ok(Status::Failed),
        "cancelled" => Ok(Status::Cancelled),
        "incomplete" => Ok(Status::Incomplete),
        "budget_exceeded" => Ok(Status::BudgetExceeded),
        "requires_continuation" => Ok(Status::RequiresContinuation),
        _ => Err(unsupported("status", value)),
    }
}

fn guard_skip(value: &Value, category: &'static str) -> Result<(), WireError> {
    fn signed(value: &Value) -> bool {
        match value {
            Value::Object(map) => map.contains_key("signature") || map.values().any(signed),
            Value::Array(items) => items.iter().any(signed),
            Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => false,
        }
    }
    if signed(value) {
        Err(WireError::SignedSkip(category))
    } else {
        Ok(())
    }
}

fn unsupported(category: &'static str, kind: &str) -> WireError {
    WireError::Unsupported(category, bounded_label(kind))
}

fn bounded_label(value: &str) -> String {
    let mut rendered = String::new();
    let mut ellipsis_boundary = 0;
    for ch in value.chars() {
        let escaped = ch.escape_default();
        let end = rendered.len() + escaped.len();
        if end > MAX_LABEL_BYTES {
            rendered.truncate(ellipsis_boundary);
            rendered.push_str("...");
            break;
        }
        rendered.extend(escaped);
        if end <= MAX_LABEL_BYTES - 3 {
            ellipsis_boundary = end;
        }
    }
    rendered
}

fn keys_only(
    map: &Map<String, Value>,
    groups: &[&[&str]],
    kind: &'static str,
) -> Result<(), WireError> {
    if let Some(key) = map
        .keys()
        .find(|key| !groups.iter().any(|keys| keys.contains(&key.as_str())))
    {
        return Err(unsupported(kind, key));
    }
    Ok(())
}

fn read_index(map: &Map<String, Value>) -> Result<usize, WireError> {
    map.get("index")
        .and_then(Value::as_u64)
        .and_then(|i| usize::try_from(i).ok())
        .ok_or(WireError::Malformed("step index"))
}

fn object<'a>(value: &'a Value, kind: &'static str) -> Result<&'a Map<String, Value>, WireError> {
    value.as_object().ok_or(WireError::Malformed(kind))
}

fn into_object(value: Value, kind: &'static str) -> Result<Map<String, Value>, WireError> {
    match value {
        Value::Object(map) => Ok(map),
        _ => Err(WireError::Malformed(kind)),
    }
}

fn text<'a>(map: &'a Map<String, Value>, key: &'static str) -> Result<&'a str, WireError> {
    map.get(key)
        .and_then(Value::as_str)
        .ok_or(WireError::Malformed(key))
}

fn number(map: &Map<String, Value>, key: &'static str) -> Result<Option<u64>, WireError> {
    map.get(key)
        .map(|value| value.as_u64().ok_or(WireError::Malformed(key)))
        .transpose()
}

fn take(map: &mut Map<String, Value>, key: &'static str) -> Result<Value, WireError> {
    map.remove(key).ok_or(WireError::Malformed(key))
}

fn optional_string(value: Option<Value>, kind: &'static str) -> Result<Option<String>, WireError> {
    match value {
        None => Ok(None),
        Some(Value::String(text)) => Ok(Some(text)),
        Some(_) => Err(WireError::Malformed(kind)),
    }
}

#[cfg(test)]
#[path = "wire_tests.rs"]
mod tests;
