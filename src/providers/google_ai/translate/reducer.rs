//! Reduce normalized Interactions events without transport or logging.

use std::{collections::HashSet, fmt, mem::size_of};

use serde_json::Value;
use thiserror::Error;

use super::envelope::{display_text, encode_envelope, large_thought_threshold, parse_literal_json};
use super::render::{self, Block, StopReason, Thinking};
use super::wire::{
    Classified, Classifier, Delta, Event, Frame, Status, Step, TAIL_PREFIX_THINKING_KEPT,
    TAIL_THINKING_KEPT, THOUGHT_ONLY_KEPT, Terminal, UpstreamError, Usage, WireDiagnostic,
    WireError, classify_frame,
};
use crate::anthropic::sse::SseEvent;
use crate::providers::google_ai::config::UnknownPolicy;
use crate::providers::vertex::MAX_BUFFERED_RESPONSE_BYTES;

/// Client capabilities that determine whether projected thinking can round-trip.
#[derive(Debug, Clone, Copy)]
pub struct Capabilities {
    /// Trailing thinking without truncating a tool prefix is preserved.
    pub tail_ok: bool,
    /// Thinking-only messages are preserved.
    pub thought_only_ok: bool,
    /// Trailing thinking in a truncated tool prefix is preserved.
    pub tail_prefix_ok: bool,
}

impl Default for Capabilities {
    fn default() -> Self {
        Self {
            tail_ok: TAIL_THINKING_KEPT,
            thought_only_ok: THOUGHT_ONLY_KEPT,
            tail_prefix_ok: TAIL_PREFIX_THINKING_KEPT,
        }
    }
}

/// Per-request inputs for response translation.
pub struct ResponseOptions {
    /// Downstream Anthropic message ID supplied by the caller.
    pub message_id: String,
    /// Unmodified model from the downstream request.
    pub requested_model: String,
    /// Model used for the upstream request and replay envelopes.
    pub upstream_model: String,
    /// Maximum full envelope length in bytes.
    pub envelope_cap: usize,
    /// Policy for unsupported upstream elements.
    pub unknown_policy: UnknownPolicy,
    /// Names of tools declared upstream by this request.
    pub function_names: HashSet<String>,
    /// Whether to emit downstream SSE rather than a single message.
    pub streamed: bool,
    /// Maximum raw recovery body and buffered projection bytes, capped at the shared Vertex limit.
    pub buffer_limit: usize,
    /// Round-trip capability flags, normally `Capabilities::default()`.
    pub capabilities: Capabilities,
}

/// Externally driven reducer inputs that have no upstream frame.
#[derive(Debug, Clone, Copy)]
pub enum Signal {
    /// Sent while downstream streaming is idle after commit.
    Tick,
    /// The upstream did not begin before the start deadline.
    Deadline,
    /// The downstream disconnected; drop upstream without further writes.
    Cancel,
    /// A transport-side response buffer overflowed.
    Overflow,
}

/// A terminal failure, independent of the downstream transport.
#[derive(Debug, Error, PartialEq)]
pub enum Failure {
    /// Upstream error event; map and sanitize it before forwarding.
    #[error("Gemini reported an upstream error")]
    Upstream(UpstreamError),
    /// A terminal status that cannot produce a successful reply.
    #[error("Gemini finished with unsuccessful status {}", .0.as_str())]
    Status(Status),
    /// Invalid upstream wire format or event order.
    #[error(transparent)]
    Wire(#[from] WireError),
    /// Upstream steps violated response semantics.
    #[error("invalid Gemini response: {0}")]
    Protocol(&'static str),
    /// An empty terminal response cannot form an assistant message.
    #[error("Gemini returned no output")]
    Empty,
    /// The output limit was reached without a usable prefix.
    #[error("Gemini reached the output limit without usable output; raise max_tokens")]
    EmptyIncomplete,
    /// The configured response buffer limit was exceeded.
    #[error("Gemini response exceeded the response buffer limit")]
    Overflow,
    /// The stream ended without an Interaction terminal.
    #[error("Gemini disconnected before completing its response")]
    Broken,
    /// The driver reached its pre-commit deadline.
    #[error("Gemini did not begin returning output; increase googleAi.startTimeoutSecs")]
    Deadline,
}

impl Failure {
    fn retryable_before_commit(&self) -> bool {
        match self {
            Self::Broken => true,
            Self::Upstream(error) => matches!(
                error.untrusted_code_and_message().0,
                Some("service_unavailable" | "api_error" | "deadline_exceeded" | "gateway_timeout")
            ),
            Self::Status(_)
            | Self::Wire(_)
            | Self::Protocol(_)
            | Self::Empty
            | Self::EmptyIncomplete
            | Self::Overflow
            | Self::Deadline => false,
        }
    }
}

/// Diagnostic values without response content.
#[derive(Debug, PartialEq)]
pub enum Diagnostic {
    /// A classifier diagnostic.
    Wire(WireDiagnostic),
    /// A snapshot disagreed with accumulated steps at this upstream index.
    TerminalSnapshotMismatch(usize),
    /// A completed thought had a large envelope of this many bytes.
    LargeThought(usize),
    /// Truncation projected a prefix that still contains callable tools.
    IncompleteToolPrefix(PrefixCounts),
}

/// Counts to report for a truncated tool prefix.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PrefixCounts {
    /// Function calls kept in the prefix.
    pub emitted_calls: usize,
    /// Open steps excluded at or after the prefix boundary.
    pub dropped_open_steps: usize,
    /// Closed invalid calls excluded at or after the prefix boundary.
    pub dropped_invalid_calls: usize,
    /// Completed calls after the prefix boundary.
    pub dropped_completed_calls: usize,
    /// Completed text steps after the prefix boundary.
    pub dropped_completed_text: usize,
}

/// Transport-independent effects of feeding one input.
#[derive(Default, PartialEq)]
pub struct Actions {
    /// Whether this attempt crossed the upstream start boundary.
    pub committed: bool,
    /// SSE events the driver should write in order.
    pub events: Vec<SseEvent>,
    /// Successful message in non-streamed output mode.
    pub message: Option<Value>,
    /// A failure returned before or after the commit boundary.
    pub failure: Option<Failure>,
    /// Whether the driver may retry within its deadline and retry budget.
    pub retryable: bool,
    /// Whether a committed streamed failure still needs a sanitized SSE error.
    pub needs_upstream_error_event: bool,
    /// Cancelled: immediately drop upstream without writing anything.
    pub cancelled: bool,
    /// Diagnostics the driver may log.
    pub diagnostics: Vec<Diagnostic>,
}

impl fmt::Debug for Actions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Actions")
            .field("committed", &self.committed)
            .field("event_count", &self.events.len())
            .field("has_message", &self.message.is_some())
            .field("failure", &self.failure)
            .field("retryable", &self.retryable)
            .field(
                "needs_upstream_error_event",
                &self.needs_upstream_error_event,
            )
            .field("cancelled", &self.cancelled)
            .field("diagnostic_count", &self.diagnostics.len())
            .finish()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Pre,
    Live,
    Buffering,
    Done,
}

enum Stored {
    Open {
        step: Step,
        arguments: Option<String>,
    },
    Complete {
        raw_thought: Option<Value>,
        block: Block,
    },
    Invalid(Option<Step>),
    Ignored,
}

const STEP_SLOT_BYTES: usize = size_of::<Stored>() + size_of::<usize>();

/// Response reducer and wire classifier for one attempt.
pub struct Response {
    options: ResponseOptions,
    classifier: Classifier,
    phase: Phase,
    committed: bool,
    interaction_id: Option<String>,
    seen_status: Option<Status>,
    usage: Usage,
    steps: Vec<Stored>,
    ids: HashSet<String>,
    buffered_bytes: usize,
    emitted: Vec<usize>,
    live_text: Option<usize>,
}

impl Response {
    /// Create the reducer before reading any upstream response bytes.
    pub fn new(options: ResponseOptions) -> Self {
        Self {
            classifier: Classifier::new(
                options.unknown_policy,
                options.buffer_limit.min(MAX_BUFFERED_RESPONSE_BYTES) / STEP_SLOT_BYTES,
            ),
            options,
            phase: Phase::Pre,
            committed: false,
            interaction_id: None,
            seen_status: None,
            usage: Usage::default(),
            steps: Vec::new(),
            ids: HashSet::new(),
            buffered_bytes: 0,
            emitted: Vec::new(),
            live_text: None,
        }
    }

    /// Return the upstream interaction ID observed in `interaction.created`.
    pub fn interaction_id(&self) -> Option<&str> {
        self.interaction_id.as_deref()
    }

    /// Return whether reduction has ended with success, cancellation or failure.
    pub fn is_done(&self) -> bool {
        self.phase == Phase::Done
    }

    /// Classify and reduce one decoded frame.
    pub fn frame(&mut self, frame: Frame<'_>) -> Actions {
        if self.is_done() {
            return self.actions();
        }
        if let Frame::Interaction(bytes) = frame
            && bytes.len() > self.buffer_limit()
        {
            return self.signal(Signal::Overflow);
        }
        let Classified {
            event,
            usage,
            diagnostics,
        } = classify_frame(&mut self.classifier, frame);
        self.usage.update(usage);
        let mut out = self.actions();
        out.diagnostics
            .extend(diagnostics.into_iter().map(Diagnostic::Wire));
        self.apply(event, out)
    }

    /// Feed a timeout, keepalive, cancellation or overflow from the caller.
    pub fn signal(&mut self, signal: Signal) -> Actions {
        let event = match signal {
            Signal::Tick => Event::Tick,
            Signal::Deadline => Event::Deadline,
            Signal::Cancel => Event::Cancel,
            Signal::Overflow => Event::Overflow,
        };
        self.apply(event, self.actions())
    }

    fn actions(&self) -> Actions {
        Actions {
            committed: self.committed,
            ..Actions::default()
        }
    }

    fn apply(&mut self, event: Event, mut out: Actions) -> Actions {
        if self.is_done() {
            return out;
        }
        if let Err(failure) = self.transition(event, &mut out) {
            self.phase = Phase::Done;
            out.retryable = !self.committed && failure.retryable_before_commit();
            if self.committed && self.options.streamed {
                match &failure {
                    Failure::Upstream(_) => out.needs_upstream_error_event = true,
                    Failure::Wire(WireError::Unsupported(_, kind)) => out
                        .events
                        .push(render::error("api_error", &format!("{failure}: {kind}"))),
                    _ => out
                        .events
                        .push(render::error("api_error", &failure.to_string())),
                }
            }
            out.failure = Some(failure);
        }
        if self.is_done()
            && let Some(diagnostic) = self.classifier.take_suppressed()
        {
            out.diagnostics.push(Diagnostic::Wire(diagnostic));
        }
        out.committed = self.committed;
        out
    }

    fn transition(&mut self, event: Event, out: &mut Actions) -> Result<(), Failure> {
        match event {
            Event::Cancel => {
                self.phase = Phase::Done;
                out.cancelled = true;
            }
            Event::Comment | Event::Skipped => {}
            Event::Status(status) => {
                if status != Status::InProgress {
                    self.seen_status = Some(status);
                }
            }
            Event::Created(id) if self.phase == Phase::Pre => self.interaction_id = id,
            Event::Start(index, step) => self.start(index, Some(step), out)?,
            Event::Tomb(index) => self.start(index, None, out)?,
            Event::Delta(index, delta) => self.delta(index, delta, out)?,
            Event::Stop(index) => self.stop(index, out)?,
            Event::Terminal(terminal) => self.terminal(terminal, out)?,
            Event::UpErr(error) => return Err(Failure::Upstream(error)),
            Event::Broken | Event::End => return Err(Failure::Broken),
            Event::Invalid(WireError::Overflow) => return Err(Failure::Overflow),
            Event::Invalid(error) => {
                if let WireError::Snapshot(index) = error {
                    return Err(snapshot_mismatch(out, index));
                }
                return Err(error.into());
            }
            Event::Overflow => return Err(Failure::Overflow),
            Event::Deadline if self.phase == Phase::Pre => return Err(Failure::Deadline),
            Event::Tick if self.committed => {
                if self.options.streamed {
                    out.events.push(render::ping());
                }
            }
            Event::Created(_) | Event::Deadline | Event::Tick => {
                return Err(Failure::Protocol("unexpected event for response state"));
            }
        }
        Ok(())
    }

    fn commit(&mut self, out: &mut Actions) {
        if !self.committed {
            self.committed = true;
            if self.options.streamed {
                out.events.push(render::message_start(
                    &self.options.message_id,
                    &self.options.requested_model,
                    self.usage,
                ));
            }
        }
    }

    fn start(
        &mut self,
        index: usize,
        step: Option<Step>,
        out: &mut Actions,
    ) -> Result<(), Failure> {
        if index != self.steps.len() {
            return Err(Failure::Protocol("nonsequential step"));
        }
        self.commit(out);
        if matches!(step, Some(Step::Call { .. })) {
            self.phase = Phase::Buffering;
        } else if self.phase == Phase::Pre {
            self.phase = Phase::Live;
        }
        let Some(step) = step else {
            self.charge(STEP_SLOT_BYTES)?;
            self.steps.push(Stored::Ignored);
            return Ok(());
        };
        self.charge(step_size(&step).saturating_add(STEP_SLOT_BYTES))?;
        if let Step::Text(text) = &step
            && self.phase == Phase::Live
            && self.options.streamed
            && !text.is_empty()
        {
            let downstream = self.emitted.len();
            self.live_text = Some(index);
            out.events.push(render::text_start(downstream));
            out.events.push(render::text_delta(downstream, text));
        }
        self.steps.push(Stored::Open {
            step,
            arguments: None,
        });
        Ok(())
    }

    fn delta(&mut self, index: usize, delta: Delta, out: &mut Actions) -> Result<(), Failure> {
        match self.steps.get(index) {
            Some(Stored::Ignored) => return Ok(()),
            Some(Stored::Open { .. }) => {}
            Some(Stored::Complete { .. } | Stored::Invalid(_)) | None => {
                return Err(Failure::Protocol("delta without open step"));
            }
        }
        let size = match &delta {
            Delta::Summary(content) => json_size(content).saturating_add(1),
            Delta::Signature(text) => {
                if let Some(Stored::Open {
                    step: Step::Thought(thought),
                    ..
                }) = self.steps.get(index)
                    && let Some(old) = thought.get("signature")
                {
                    self.buffered_bytes = self.buffered_bytes.saturating_sub(json_size(old));
                }
                json_size(&Value::String(text.clone())).saturating_add(1)
            }
            Delta::Text(text) | Delta::Arguments(text) => text.len(),
            Delta::Annotation => 0,
        };
        self.charge(size)?;
        let Some(Stored::Open { step, arguments }) = self.steps.get_mut(index) else {
            return Err(Failure::Protocol("delta without open step"));
        };
        match (step, delta) {
            (Step::Thought(value), Delta::Summary(content)) => {
                let summary = value
                    .as_object_mut()
                    .ok_or(Failure::Protocol("thought is not an object"))?
                    .entry("summary")
                    .or_insert_with(|| Value::Array(Vec::new()));
                summary
                    .as_array_mut()
                    .ok_or(Failure::Protocol("thought summary is not an array"))?
                    .push(content);
            }
            (Step::Thought(value), Delta::Signature(signature)) => {
                value
                    .as_object_mut()
                    .ok_or(Failure::Protocol("thought is not an object"))?
                    .insert("signature".to_owned(), Value::String(signature));
            }
            (Step::Text(text), Delta::Text(part)) => {
                text.push_str(&part);
                if self.phase == Phase::Live && self.options.streamed && !part.is_empty() {
                    if self.live_text.is_none() {
                        self.live_text = Some(index);
                        out.events.push(render::text_start(self.emitted.len()));
                    }
                    out.events
                        .push(render::text_delta(self.emitted.len(), &part));
                }
            }
            (Step::Text(_), Delta::Annotation) => {}
            (Step::Call { .. }, Delta::Arguments(part)) => {
                arguments.get_or_insert_with(String::new).push_str(&part)
            }
            _ => return Err(Failure::Protocol("delta does not match open step")),
        }
        Ok(())
    }

    fn stop(&mut self, index: usize, out: &mut Actions) -> Result<(), Failure> {
        let Some(slot) = self.steps.get_mut(index) else {
            return Err(Failure::Protocol("stop without open step"));
        };
        if matches!(slot, Stored::Ignored) {
            return Ok(());
        }
        let Stored::Open { step, arguments } = std::mem::replace(slot, Stored::Ignored) else {
            return Err(Failure::Protocol("stop without open step"));
        };
        let completed = self.complete(step, arguments, out)?;
        if self.phase == Phase::Live && self.options.streamed {
            if self.live_text == Some(index) {
                out.events.push(render::block_stop(self.emitted.len()));
                self.live_text = None;
                self.emitted.push(index);
            } else if let Stored::Complete {
                block: block @ Block::Thinking(_),
                ..
            } = &completed
            {
                render::complete_block(&mut out.events, self.emitted.len(), block);
                self.emitted.push(index);
            }
        }
        self.steps[index] = completed;
        Ok(())
    }

    fn complete(
        &mut self,
        step: Step,
        fragments: Option<String>,
        out: &mut Actions,
    ) -> Result<Stored, Failure> {
        let (block, raw_thought) = match step {
            Step::Text(text) => (Block::Text(text), None),
            Step::Thought(step) => {
                if !step
                    .get("signature")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty())
                {
                    return Err(Failure::Protocol("thought signature is missing or empty"));
                }
                let signature = encode_envelope(
                    &self.options.upstream_model,
                    &step,
                    self.options.envelope_cap,
                )
                .map_err(|error| Failure::Protocol(error.reason()))?;
                let bytes = signature.len();
                if bytes > large_thought_threshold(self.options.envelope_cap) {
                    out.diagnostics.push(Diagnostic::LargeThought(bytes));
                }
                let text = display_text(&step);
                self.charge(bytes.saturating_add(text.len()))?;
                (Block::Thinking(Thinking { text, signature }), Some(step))
            }
            Step::Call {
                id,
                name,
                arguments,
            } => {
                if let Some(id) = id.as_ref().filter(|id| !id.is_empty()) {
                    if !self.ids.insert(id.clone()) {
                        return Err(Failure::Protocol("duplicate function call id"));
                    }
                    self.charge(id.len())?;
                }
                let Ok(arguments) = call_input(fragments.as_deref(), arguments) else {
                    return Ok(Stored::Invalid(None));
                };
                match (id, name, arguments) {
                    (Some(id), Some(name), Some(Value::Object(input)))
                        if !id.is_empty() && self.options.function_names.contains(&name) =>
                    {
                        (Block::ToolUse { id, name, input }, None)
                    }
                    (id, name, arguments) => {
                        return Ok(Stored::Invalid(Some(Step::Call {
                            id,
                            name,
                            arguments,
                        })));
                    }
                }
            }
        };
        Ok(Stored::Complete { block, raw_thought })
    }

    fn buffer_limit(&self) -> usize {
        self.options.buffer_limit.min(MAX_BUFFERED_RESPONSE_BYTES)
    }

    fn charge(&mut self, bytes: usize) -> Result<(), Failure> {
        self.buffered_bytes = self.buffered_bytes.saturating_add(bytes);
        if self.buffered_bytes > self.buffer_limit() {
            return Err(Failure::Overflow);
        }
        Ok(())
    }

    fn reconcile(&mut self, snapshot: Vec<Option<Step>>, out: &mut Actions) -> Result<(), Failure> {
        if snapshot.is_empty() {
            return Ok(());
        }
        if snapshot.len() < self.steps.len() {
            return Err(snapshot_mismatch(out, snapshot.len()));
        }
        for (index, step) in snapshot.into_iter().enumerate() {
            if let Some(existing) = self.steps.get(index) {
                let agrees = match step {
                    Some(step) => equivalent(existing, step),
                    None => matches!(existing, Stored::Ignored),
                };
                if !agrees {
                    return Err(snapshot_mismatch(out, index));
                }
            } else if let Some(step) = step {
                self.charge(step_size(&step).saturating_add(STEP_SLOT_BYTES))?;
                match self.complete(step, None, out) {
                    Ok(completed @ Stored::Complete { .. }) => self.steps.push(completed),
                    Err(Failure::Overflow) => return Err(Failure::Overflow),
                    Err(Failure::Protocol(reason)) => {
                        out.diagnostics
                            .push(Diagnostic::TerminalSnapshotMismatch(index));
                        return Err(Failure::Protocol(reason));
                    }
                    _ => return Err(snapshot_mismatch(out, index)),
                }
            } else {
                self.charge(STEP_SLOT_BYTES)?;
                self.steps.push(Stored::Ignored);
            }
        }
        Ok(())
    }

    fn terminal(&mut self, terminal: Terminal, out: &mut Actions) -> Result<(), Failure> {
        if self
            .seen_status
            .is_some_and(|status| status != terminal.status)
        {
            return Err(Failure::Protocol(
                "terminal status disagrees with status update",
            ));
        }
        self.reconcile(terminal.steps, out)?;
        let projection = project_terminal(
            std::mem::take(&mut self.steps),
            terminal.status,
            self.options.capabilities,
        )?;
        if let Some(counts) = projection.counts {
            out.diagnostics
                .push(Diagnostic::IncompleteToolPrefix(counts));
        }
        if self.options.streamed {
            let written = streamed_prefix_len(&projection.blocks, &self.emitted, self.live_text)?;
            self.commit(out);
            if self.live_text.is_some() {
                out.events.push(render::block_stop(self.emitted.len()));
            }
            for (offset, (_, block)) in projection.blocks.into_iter().skip(written).enumerate() {
                render::complete_block(&mut out.events, written + offset, &block);
            }
            render::finish(&mut out.events, projection.stop_reason, self.usage);
        } else {
            out.message = Some(render::buffered(
                &self.options.message_id,
                &self.options.requested_model,
                projection
                    .blocks
                    .into_iter()
                    .map(|(_, block)| block)
                    .collect(),
                projection.stop_reason,
                self.usage,
            ));
        }
        self.phase = Phase::Done;
        Ok(())
    }
}

// Live rendering takes data from the same stored steps as terminal projection.
// Their source indices must therefore agree before writing any projected suffix.
fn streamed_prefix_len(
    blocks: &[(usize, Block)],
    emitted: &[usize],
    live_text: Option<usize>,
) -> Result<usize, Failure> {
    if !blocks
        .iter()
        .take(emitted.len())
        .map(|(source, _)| *source)
        .eq(emitted.iter().copied())
    {
        return Err(Failure::Protocol(
            "projected content does not preserve the streamed prefix",
        ));
    }
    if let Some(open) = live_text {
        if !matches!(blocks.get(emitted.len()), Some((source, Block::Text(_))) if *source == open) {
            return Err(Failure::Protocol(
                "projected content does not preserve the open text prefix",
            ));
        }
        Ok(emitted.len() + 1)
    } else {
        Ok(emitted.len())
    }
}

fn call_input(
    fragments: Option<&str>,
    initial: Option<Value>,
) -> Result<Option<Value>, super::envelope::EnvelopeError> {
    match fragments {
        Some(fragments) => parse_literal_json(fragments.as_bytes()).map(Some),
        None => Ok(initial),
    }
}

fn equivalent(existing: &Stored, incoming: Step) -> bool {
    match (existing, incoming) {
        (
            Stored::Complete {
                raw_thought: Some(thought),
                ..
            }
            | Stored::Open {
                step: Step::Thought(thought),
                ..
            },
            Step::Thought(other),
        ) => *thought == other,
        (
            Stored::Complete {
                block: Block::Text(text),
                ..
            }
            | Stored::Open {
                step: Step::Text(text),
                ..
            },
            Step::Text(other),
        ) => *text == other,
        (
            Stored::Complete {
                block: Block::ToolUse { id, name, input },
                ..
            },
            Step::Call {
                id: other_id,
                name: other_name,
                arguments,
            },
        ) => {
            other_id.as_ref() == Some(id)
                && other_name.as_ref() == Some(name)
                && arguments.as_ref().and_then(Value::as_object) == Some(input)
        }
        (Stored::Invalid(Some(step)), incoming) => *step == incoming,
        (
            Stored::Open {
                step:
                    Step::Call {
                        id,
                        name,
                        arguments: initial,
                    },
                arguments: fragments,
            },
            Step::Call {
                id: other_id,
                name: other_name,
                arguments,
            },
        ) => {
            *id == other_id
                && *name == other_name
                && match fragments {
                    Some(fragments) => {
                        call_input(Some(fragments), None).is_ok_and(|input| input == arguments)
                    }
                    None => *initial == arguments,
                }
        }
        _ => false,
    }
}

fn json_size(value: &Value) -> usize {
    value.to_string().len()
}

fn step_size(step: &Step) -> usize {
    match step {
        Step::Thought(value) => json_size(value),
        Step::Text(text) => text.len(),
        Step::Call {
            id,
            name,
            arguments,
        } => id
            .as_ref()
            .map_or(0, String::len)
            .saturating_add(name.as_ref().map_or(0, String::len))
            .saturating_add(arguments.as_ref().map_or(0, json_size)),
    }
}

fn snapshot_mismatch(out: &mut Actions, index: usize) -> Failure {
    out.diagnostics
        .push(Diagnostic::TerminalSnapshotMismatch(index));
    Failure::Protocol(
        "terminal snapshot disagrees with accumulated steps or contains an invalid step",
    )
}

#[derive(Debug, PartialEq)]
struct Projection {
    blocks: Vec<(usize, Block)>,
    stop_reason: StopReason,
    counts: Option<PrefixCounts>,
}

fn project_terminal(
    steps: Vec<Stored>,
    status: Status,
    flags: Capabilities,
) -> Result<Projection, Failure> {
    match status {
        Status::InProgress
        | Status::Failed
        | Status::Cancelled
        | Status::BudgetExceeded
        | Status::RequiresContinuation => return Err(Failure::Status(status)),
        Status::Completed | Status::RequiresAction => {
            if steps.iter().any(|step| matches!(step, Stored::Open { .. })) {
                return Err(Failure::Protocol("terminal response has an open step"));
            }
            if steps.iter().any(|step| matches!(step, Stored::Invalid(_))) {
                return Err(Failure::Protocol(
                    "terminal response has an invalid function call",
                ));
            }
        }
        Status::Incomplete => {}
    }
    let mut blocks = Vec::new();
    let mut counts = PrefixCounts::default();
    let mut truncated = false;
    for (index, step) in steps.into_iter().enumerate() {
        match step {
            Stored::Ignored => {}
            Stored::Open {
                step: Step::Text(text),
                ..
            }
            | Stored::Complete {
                block: Block::Text(text),
                ..
            } if text.is_empty() => {}
            Stored::Open {
                step: Step::Text(text),
                ..
            } if !truncated => blocks.push((index, Block::Text(text))),
            Stored::Open { .. } => {
                truncated = true;
                counts.dropped_open_steps += 1;
            }
            Stored::Invalid(_) => {
                truncated = true;
                counts.dropped_invalid_calls += 1;
            }
            Stored::Complete { block, .. } => {
                if truncated {
                    match block {
                        Block::Thinking(_) => {
                            return Err(Failure::Protocol(
                                "truncation would discard completed thinking",
                            ));
                        }
                        Block::Text(_) => counts.dropped_completed_text += 1,
                        Block::ToolUse { .. } => counts.dropped_completed_calls += 1,
                    }
                } else {
                    counts.emitted_calls += usize::from(matches!(block, Block::ToolUse { .. }));
                    blocks.push((index, block));
                }
            }
        }
    }
    let calls = counts.emitted_calls > 0;
    if status == Status::RequiresAction && !calls {
        return Err(Failure::Protocol("requires_action without a function call"));
    }
    if blocks
        .last()
        .is_some_and(|(_, block)| matches!(block, Block::Thinking(_)))
        && (!flags.tail_ok
            || (!flags.thought_only_ok
                && blocks
                    .iter()
                    .all(|(_, block)| matches!(block, Block::Thinking(_))))
            || (status == Status::Incomplete && calls && !flags.tail_prefix_ok))
    {
        return Err(Failure::Protocol(
            "Claude Code cannot preserve this trailing thinking",
        ));
    }
    if blocks.is_empty() {
        return Err(if status == Status::Incomplete {
            Failure::EmptyIncomplete
        } else {
            Failure::Empty
        });
    }
    let stop_reason = if calls {
        StopReason::ToolUse
    } else if status == Status::Incomplete {
        StopReason::MaxTokens
    } else {
        StopReason::EndTurn
    };
    Ok(Projection {
        blocks,
        stop_reason,
        counts: (calls && status == Status::Incomplete).then_some(counts),
    })
}

#[cfg(test)]
#[path = "reducer_tests.rs"]
mod tests;
