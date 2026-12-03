//! Render validated Gemini output in the Anthropic Messages protocol.

use std::fmt;

use serde_json::{Map, Value, json};

use super::wire::Usage;
use crate::anthropic::sse::{SseEvent, encode_sse_event};

/// A validated downstream content block.
#[derive(PartialEq)]
pub enum Block {
    /// Model output text, including a usable truncated prefix.
    Text(String),
    /// Thinking with its complete replay envelope.
    Thinking(Thinking),
    /// A validated, declared function call.
    ToolUse {
        /// The original upstream call identifier.
        id: String,
        /// The declared function name.
        name: String,
        /// The parsed argument object.
        input: Map<String, Value>,
    },
}

impl fmt::Debug for Block {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Text(_) => "Text",
            Self::Thinking(_) => "Thinking",
            Self::ToolUse { .. } => "ToolUse",
        })
    }
}

/// Completed thinking that can round-trip to the original upstream step.
#[derive(PartialEq)]
pub struct Thinking {
    /// The human-readable thinking summary.
    pub(super) text: String,
    /// The full replay envelope, not the raw upstream signature.
    pub(super) signature: String,
}

impl fmt::Debug for Thinking {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Thinking")
            .field("text_length", &self.text.len())
            .field("signature_length", &self.signature.len())
            .finish()
    }
}

/// Anthropic stop reason for a successful projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// A complete assistant turn without a function call.
    EndTurn,
    /// The emitted messages include function calls to execute.
    ToolUse,
    /// The response reached its output limit.
    MaxTokens,
}

impl StopReason {
    /// Return the Anthropic wire spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EndTurn => "end_turn",
            Self::ToolUse => "tool_use",
            Self::MaxTokens => "max_tokens",
        }
    }
}

/// Encode a rendered event as SSE bytes, including its event name.
pub fn encode(event: &SseEvent) -> Vec<u8> {
    encode_sse_event(event.event.as_deref(), &event.data)
}

/// Build an SSE error with an Anthropic type and a caller-sanitized message.
pub fn error(error_type: &str, message: &str) -> SseEvent {
    event(
        "error",
        json!({"type":"error","error":{"type":error_type,"message":message}}),
    )
}

pub(super) fn message_start(id: &str, model: &str, usage: Usage) -> SseEvent {
    event(
        "message_start",
        json!({"type":"message_start","message":message(id, model, Vec::new(), None, Usage { output: None, thought: None, ..usage })}),
    )
}

pub(super) fn text_start(index: usize) -> SseEvent {
    block_start(index, json!({"type":"text","text":""}))
}

pub(super) fn text_delta(index: usize, text: &str) -> SseEvent {
    block_delta(index, json!({"type":"text_delta","text":text}))
}

pub(super) fn block_stop(index: usize) -> SseEvent {
    event(
        "content_block_stop",
        json!({"type":"content_block_stop","index":index}),
    )
}

pub(super) fn complete_block(out: &mut Vec<SseEvent>, index: usize, block: &Block) {
    match block {
        Block::Text(text) => {
            out.push(text_start(index));
            if !text.is_empty() {
                out.push(text_delta(index, text));
            }
        }
        Block::Thinking(thinking) => {
            out.push(block_start(
                index,
                json!({"type":"thinking","thinking":"","signature":""}),
            ));
            out.push(block_delta(
                index,
                json!({"type":"thinking_delta","thinking":thinking.text}),
            ));
            out.push(block_delta(
                index,
                json!({"type":"signature_delta","signature":thinking.signature}),
            ));
        }
        Block::ToolUse { id, name, input } => {
            out.push(block_start(
                index,
                json!({"type":"tool_use","id":id,"name":name,"input":{}}),
            ));
            out.push(block_delta(index, json!({"type":"input_json_delta","partial_json":Value::Object(input.clone()).to_string()})));
        }
    }
    out.push(block_stop(index));
}

pub(super) fn ping() -> SseEvent {
    event("ping", json!({"type":"ping"}))
}

pub(super) fn finish(out: &mut Vec<SseEvent>, stop: StopReason, usage: Usage) {
    out.push(event("message_delta", json!({"type":"message_delta","delta":{"stop_reason":stop.as_str(),"stop_sequence":null},"usage":usage_value(usage)})));
    out.push(event("message_stop", json!({"type":"message_stop"})));
}

pub(super) fn buffered(
    id: &str,
    model: &str,
    blocks: Vec<Block>,
    stop: StopReason,
    usage: Usage,
) -> Value {
    let content = blocks
        .into_iter()
        .map(|block| match block {
            Block::Text(text) => json!({"type":"text","text":text}),
            Block::Thinking(Thinking { text, signature }) => {
                json!({"type":"thinking","thinking":text,"signature":signature})
            }
            Block::ToolUse { id, name, input } => {
                json!({"type":"tool_use","id":id,"name":name,"input":input})
            }
        })
        .collect();
    message(id, model, content, Some(stop), usage)
}

fn block_start(index: usize, content: Value) -> SseEvent {
    event(
        "content_block_start",
        json!({"type":"content_block_start","index":index,"content_block":content}),
    )
}

fn block_delta(index: usize, delta: Value) -> SseEvent {
    event(
        "content_block_delta",
        json!({"type":"content_block_delta","index":index,"delta":delta}),
    )
}

fn event(name: &str, payload: Value) -> SseEvent {
    SseEvent {
        event: Some(name.to_owned()),
        data: payload.to_string(),
    }
}

fn message(
    id: &str,
    model: &str,
    content: Vec<Value>,
    stop: Option<StopReason>,
    usage: Usage,
) -> Value {
    json!({"type":"message","id":id,"role":"assistant","model":model,"content":content,"stop_reason":stop.map(StopReason::as_str),"stop_sequence":null,"usage":usage_value(usage)})
}

fn usage_value(usage: Usage) -> Value {
    let cached = usage.cached.unwrap_or_default();
    json!({"input_tokens":usage.input.unwrap_or_default().saturating_sub(cached),"cache_read_input_tokens":cached,"output_tokens":usage.output.unwrap_or_default().saturating_add(usage.thought.unwrap_or_default())})
}

#[cfg(test)]
#[path = "render_tests.rs"]
mod tests;
