//! Translate Anthropic Messages into a stateless Gemini Interactions request.

use std::collections::{HashMap, HashSet};
use std::fmt::Write;

use serde_json::{Map, Value, json};

use super::envelope::{EnvelopeError, decode_envelope, display_text, is_gemini_thought_signature};
use crate::anthropic::schema::MessagesRequest;
use crate::providers::gemini::{
    config::ResolvedGeminiConfig,
    models::{ThinkingLevel, clamp_thinking, max_output_tokens},
};
use crate::providers::translate_shared::{
    ContentBlock, flatten_system_text, normalize_content, parse_content_block,
    read_effort_with_allowed,
};
use crate::providers::vertex::translate::request::{
    Blob, DEFAULT_MAX_OUTPUT_TOKENS, FunctionCallingConfig, FunctionCallingMode,
    FunctionDeclaration, inline_image, is_valid_function_name, read_function_declarations,
    read_stop_sequences, read_tool_choice, render_tool_result,
};

const PROVIDER: &str = "Gemini API";
const MISSING_THOUGHT_POLICY: MissingThoughtPolicy = MissingThoughtPolicy::SendAsIs;

/// How to replay an assistant turn with a function call but no preceding Gemini thought.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissingThoughtPolicy {
    /// Keep the calls and results without synthesizing a signature.
    SendAsIs,
    /// Replace the affected turn's calls and their results with ordinary text.
    DowngradeToText,
}

/// Payload-free diagnostic values for the HTTP caller to log.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct RequestDiagnostics {
    /// Number of tool calls given a synthetic error result.
    pub missing_tool_results: usize,
    /// Number of orphan results demoted to text.
    pub orphan_tool_results: usize,
    /// Number of foreign or redacted thinking blocks discarded.
    pub foreign_thinking_dropped: usize,
    /// Number of display-text mismatches resolved in favor of the envelope.
    pub thinking_text_mismatches: usize,
    /// Number of replayed thoughts originally received from another model.
    pub cross_model_thoughts: usize,
    /// Action taken if any call had no preceding Gemini thought in its turn.
    pub missing_thought: Option<MissingThoughtPolicy>,
    /// Names of unsupported request fields that were present but omitted.
    pub dropped_fields: Vec<&'static str>,
}

/// Wire body and the metadata needed to interpret its response.
pub struct PreparedRequest {
    /// JSON body for the create-interaction call.
    pub body: Value,
    /// Bare model ID sent to Gemini and recorded in thought envelopes.
    pub upstream_model: String,
    /// Whether Gemini returns SSE rather than a buffered interaction.
    pub upstream_streaming: bool,
    /// Function names declared in the outgoing request.
    pub function_names: HashSet<String>,
    /// Safe request observations available to the caller for logging.
    pub diagnostics: RequestDiagnostics,
}

/// Translation failures; each maps to HTTP 400 `invalid_request_error`.
#[derive(thiserror::Error, PartialEq, Eq)]
pub enum RequestError {
    /// An owned thought envelope failed validation; the reason is safe to log.
    #[error("Invalid Gemini thought envelope ({})", .0.reason())]
    EnvelopeRejected(EnvelopeError),
    /// A malformed or unsupported request field, without any client values.
    #[error("{0}")]
    InvalidRequest(&'static str),
    /// A malformed or unsupported request field with bounded, escaped metadata.
    #[error("{0}")]
    InvalidRequestDetail(String),
}

impl std::fmt::Debug for RequestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EnvelopeRejected(reason) => write!(f, "EnvelopeRejected({})", reason.reason()),
            Self::InvalidRequest(_) => f.write_str("InvalidRequest"),
            Self::InvalidRequestDetail(_) => f.write_str("InvalidRequestDetail"),
        }
    }
}

/// Translates an Anthropic request using the already resolved bare Gemini model ID.
///
/// # Errors
///
/// Returns an error for an invalid owned thought envelope or invalid input.
pub fn prepare_request(
    req: &MessagesRequest,
    settings: &ResolvedGeminiConfig,
    upstream_model: &str,
) -> Result<PreparedRequest, RequestError> {
    prepare_with_policy(req, settings, upstream_model, MISSING_THOUGHT_POLICY)
}

fn prepare_with_policy(
    req: &MessagesRequest,
    settings: &ResolvedGeminiConfig,
    upstream_model: &str,
    policy: MissingThoughtPolicy,
) -> Result<PreparedRequest, RequestError> {
    let mut history = History {
        model: upstream_model,
        thought_cap: settings.max_thought_bytes,
        policy,
        result_turns: index_results(req),
        calls: HashMap::new(),
        awaiting: HashSet::new(),
        held_system: Vec::new(),
        steps: Vec::new(),
        diagnostics: RequestDiagnostics::default(),
    };
    for (turn, message) in req.messages.iter().enumerate() {
        match message.role.as_str() {
            "assistant" => history.assistant(turn, &message.content)?,
            "user" => history.user(&message.content)?,
            "system" | "developer" => history.system(&message.content),
            _ => return Err(RequestError::InvalidRequest("Unsupported message role")),
        }
    }
    // Every awaited result is replayed above, so nothing is held here; text is still sent if
    // that ever stops being true.
    history.release_system();

    let mut declarations =
        read_function_declarations(req, PROVIDER).map_err(|_| invalid_tool_declarations(req))?;
    let mut generation = generation_config(req, upstream_model, settings.upstream_streaming)?;
    let choice = read_tool_choice(req).map_err(|_| {
        RequestError::InvalidRequest("Invalid tool_choice; use auto, any, none or a named tool")
    })?;
    let function_names: HashSet<_> = declarations
        .declarations
        .iter()
        .map(|tool| tool.name.clone())
        .collect();
    if let Some(choice) = declarations.tool_choice(choice) {
        if let Some(names) = &choice.allowed_function_names
            && let Some(name) = names.iter().find(|name| !function_names.contains(*name))
        {
            return Err(RequestError::InvalidRequestDetail(format!(
                "tool_choice names undeclared tool {}; use a name declared in tools",
                bounded_identifier(name),
            )));
        }
        generation["tool_choice"] = tool_choice(choice);
    }
    let mut body =
        json!({"model": upstream_model, "stream": settings.upstream_streaming, "store": false});
    body["input"] = Value::Array(history.steps);
    body["generation_config"] = generation;
    if let Some(system) =
        flatten_system_text(req.extra.get("system")).filter(|text| !text.is_empty())
    {
        body["system_instruction"] = Value::String(system);
    }
    if !declarations.declarations.is_empty() {
        let keywords = settings
            .drop_schema_keywords
            .iter()
            .map(String::as_str)
            .collect();
        body["tools"] = Value::Array(
            declarations
                .declarations
                .drain(..)
                .map(|tool| function(tool, &keywords))
                .collect(),
        );
    }
    if let Some(format) = response_format(req)? {
        body["response_format"] = format;
    }
    let mut diagnostics = history.diagnostics;
    diagnostics.dropped_fields = ["metadata", "service_tier", "container", "mcp_servers"]
        .into_iter()
        .filter(|key| req.extra.contains_key(*key))
        .collect();
    if req
        .extra
        .get("tool_choice")
        .and_then(|choice| choice.get("disable_parallel_tool_use"))
        .is_some()
    {
        diagnostics.dropped_fields.push("disable_parallel_tool_use");
    }
    Ok(PreparedRequest {
        body,
        upstream_model: upstream_model.to_owned(),
        upstream_streaming: settings.upstream_streaming,
        function_names,
        diagnostics,
    })
}

fn generation_config(
    req: &MessagesRequest,
    model: &str,
    streamed: bool,
) -> Result<Value, RequestError> {
    let max_tokens = req
        .max_tokens
        .filter(|tokens| *tokens != 0)
        .unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS);
    let mut config =
        json!({"max_output_tokens": max_tokens.min(max_output_tokens(model, streamed))});
    if let Some(sequences) = read_stop_sequences(req)
        .map_err(|_| RequestError::InvalidRequest("stop_sequences must be an array of strings"))?
    {
        config["stop_sequences"] = json!(sequences);
    }
    let (level, summaries) = thinking(req)?;
    if let Some(level) = level {
        config["thinking_level"] = json!(clamp_thinking(model, level).as_str());
    }
    if let Some(summaries) = summaries {
        config["thinking_summaries"] = json!(summaries);
    }
    Ok(config)
}

fn thinking(
    req: &MessagesRequest,
) -> Result<(Option<ThinkingLevel>, Option<&'static str>), RequestError> {
    let thinking = match req.extra.get("thinking") {
        None | Some(Value::Null) => None,
        Some(Value::Object(thinking)) => Some(thinking),
        Some(_) => return Err(RequestError::InvalidRequest("thinking must be an object")),
    };
    let effort = read_effort_with_allowed(req, &["low", "medium", "high", "xhigh", "max"])
        .map_err(|_| {
            RequestError::InvalidRequest(
                "Invalid output_config.effort; use low, medium, high, xhigh or max",
            )
        })?;
    if thinking
        .and_then(|thinking| thinking.get("type"))
        .and_then(Value::as_str)
        == Some("disabled")
    {
        // No documented level is an off switch. Minimal comes closest; a model that does not
        // accept it receives its lowest level instead (see `clamp_thinking`).
        return Ok((Some(ThinkingLevel::Minimal), Some("none")));
    }
    let level = match effort {
        Some("low") => ThinkingLevel::Low,
        Some("medium") => ThinkingLevel::Medium,
        Some("high") => ThinkingLevel::High,
        Some(_) => ThinkingLevel::Xhigh,
        None => {
            let Some(budget) = thinking.and_then(|thinking| thinking.get("budget_tokens")) else {
                let summaries = thinking
                    .and_then(|thinking| thinking.get("type"))
                    .and_then(Value::as_str)
                    .filter(|kind| matches!(*kind, "adaptive" | "enabled"))
                    .map(|_| "auto");
                return Ok((None, summaries));
            };
            match budget.as_u64().ok_or(RequestError::InvalidRequest(
                "thinking.budget_tokens must be an unsigned integer",
            ))? {
                0..4_096 => ThinkingLevel::Low,
                4_096..16_384 => ThinkingLevel::Medium,
                16_384..32_768 => ThinkingLevel::High,
                _ => ThinkingLevel::Xhigh,
            }
        }
    };
    Ok((Some(level), Some("auto")))
}

fn invalid_tool_declarations(req: &MessagesRequest) -> RequestError {
    let invalid_name = req
        .extra
        .get("tools")
        .and_then(Value::as_array)
        .and_then(|tools| {
            tools
                .iter()
                .filter(|tool| {
                    matches!(tool.get("type"), None | Some(Value::Null))
                        || block_type(tool) == Some("custom")
                })
                .filter_map(|tool| tool.get("name").and_then(Value::as_str))
                .find(|name| !is_valid_function_name(name))
        });
    if let Some(name) = invalid_name {
        return RequestError::InvalidRequestDetail(format!(
            "Invalid tool name {}: start with a letter or '_', use only letters, digits, '_', '.', ':', or '-', and use at most 128 characters",
            bounded_identifier(name),
        ));
    }
    RequestError::InvalidRequest("Invalid tools: only well-formed custom functions are supported")
}

fn bounded_identifier(value: &str) -> String {
    const MAX_LEN: usize = 64;
    let mut rendered = String::from("\"");
    let mut last_before_ellipsis = rendered.len();
    for ch in value.chars() {
        let escaped = ch.escape_default();
        let end = rendered.len() + escaped.len();
        if end >= MAX_LEN {
            rendered.truncate(last_before_ellipsis);
            rendered.push_str("...");
            break;
        }
        rendered.extend(escaped);
        if end < MAX_LEN - 3 {
            last_before_ellipsis = end;
        }
    }
    rendered.push('"');
    rendered
}

fn response_format(req: &MessagesRequest) -> Result<Option<Value>, RequestError> {
    let Some(format) = req
        .extra
        .get("output_config")
        .and_then(|config| config.get("format"))
        .filter(|value| !value.is_null())
    else {
        return Ok(None);
    };
    let kind = block_type(format).ok_or(RequestError::InvalidRequest(
        "output_config.format.type must be a string",
    ))?;
    if kind != "json_schema" {
        return Err(RequestError::InvalidRequestDetail(format!(
            "Unsupported output_config.format.type {}; expected json_schema",
            bounded_identifier(kind),
        )));
    }
    let schema = format
        .get("schema")
        .filter(|value| value.is_object())
        .ok_or(RequestError::InvalidRequest(
            "output_config.format requires a JSON Schema object",
        ))?;
    Ok(Some(
        json!({"type": "text", "mime_type": "application/json", "schema": schema}),
    ))
}

fn tool_choice(choice: FunctionCallingConfig) -> Value {
    let mode = match choice.mode {
        FunctionCallingMode::Auto => "auto",
        FunctionCallingMode::Any => "any",
        FunctionCallingMode::None => "none",
    };
    match choice.allowed_function_names {
        Some(tools) => json!({"allowed_tools": {"mode": mode, "tools": tools}}),
        None => json!(mode),
    }
}

fn function(tool: FunctionDeclaration, keywords: &HashSet<&str>) -> Value {
    let mut function = json!({"type": "function", "name": tool.name});
    let mut description = tool.description;
    if let Some(mut schema) = tool.parameters_json_schema {
        if !keywords.is_empty() {
            let mut notes = SchemaNotes::default();
            drop_schema_keywords(&mut schema, keywords, "", &mut notes);
            let notes = notes.finish();
            if !notes.is_empty() {
                let description = description.get_or_insert_with(String::new);
                if !description.is_empty() {
                    description.push_str("\n\n");
                }
                description.push_str("JSON Schema constraints removed for compatibility:");
                description.push_str(&notes);
            }
        }
        function["parameters"] = schema;
    }
    if let Some(description) = description {
        function["description"] = Value::String(description);
    }
    function
}

const SCHEMA_NOTE_LINE_LIMIT: usize = 256;
const SCHEMA_NOTE_LIMIT: usize = 2048;

#[derive(Default)]
struct SchemaNotes {
    lines: Vec<String>,
    bytes: usize,
    omitted: usize,
}

impl SchemaNotes {
    fn push(&mut self, path: &str, value: &Value) {
        if self.omitted > 0 {
            self.omitted += 1;
            return;
        }
        let mut line = BoundedSchemaLine::default();
        let _ = write!(line, "{path}: {value}");
        if line.len > SCHEMA_NOTE_LINE_LIMIT {
            let suffix = format!(" ... ({} bytes)", line.len);
            let mut end = SCHEMA_NOTE_LINE_LIMIT - suffix.len();
            while !line.prefix.is_char_boundary(end) {
                end -= 1;
            }
            line.prefix.truncate(end);
            line.prefix.push_str(&suffix);
        }
        if self.bytes + 1 + line.prefix.len() > SCHEMA_NOTE_LIMIT {
            self.omitted += 1;
        } else {
            self.bytes += 1 + line.prefix.len();
            self.lines.push(line.prefix);
        }
    }

    fn finish(mut self) -> String {
        if self.omitted > 0 {
            loop {
                let summary = format!("{} constraints omitted", self.omitted);
                if self.bytes + 1 + summary.len() <= SCHEMA_NOTE_LIMIT {
                    self.lines.push(summary);
                    break;
                }
                if let Some(line) = self.lines.pop() {
                    self.bytes -= 1 + line.len();
                    self.omitted += 1;
                }
            }
        }
        let mut notes = String::new();
        for line in self.lines {
            notes.push('\n');
            notes.push_str(&line);
        }
        notes
    }
}

#[derive(Default)]
struct BoundedSchemaLine {
    prefix: String,
    len: usize,
    full: bool,
}

impl std::fmt::Write for BoundedSchemaLine {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        self.len += text.len();
        if self.full {
            return Ok(());
        }
        let remaining = SCHEMA_NOTE_LINE_LIMIT - self.prefix.len();
        let mut end = remaining.min(text.len());
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        self.prefix.push_str(&text[..end]);
        self.full = end < text.len();
        Ok(())
    }
}

fn drop_schema_keywords(
    schema: &mut Value,
    keywords: &HashSet<&str>,
    path: &str,
    notes: &mut SchemaNotes,
) {
    match schema {
        Value::Object(fields) => fields.retain(|key, value| {
            let child = pointer_child(path, key);
            if keywords.contains(key.as_str()) {
                notes.push(&child, value);
                return false;
            }
            match key.as_str() {
                // These keys contain maps of schema names, not schema keywords.
                "properties" | "patternProperties" | "$defs" | "definitions"
                | "dependentSchemas" | "dependencies" => {
                    if let Some(schemas) = value.as_object_mut() {
                        for (name, subschema) in schemas {
                            drop_schema_keywords(
                                subschema,
                                keywords,
                                &pointer_child(&child, name),
                                notes,
                            );
                        }
                    }
                }
                // These keys contain literal instance data, not subschemas.
                "const" | "default" | "enum" | "examples" | "example" => {}
                _ => drop_schema_keywords(value, keywords, &child, notes),
            }
            true
        }),
        Value::Array(values) => {
            for (index, value) in values.iter_mut().enumerate() {
                drop_schema_keywords(value, keywords, &format!("{path}/{index}"), notes);
            }
        }
        _ => {}
    }
}

fn pointer_child(parent: &str, key: &str) -> String {
    format!("{parent}/{}", key.replace('~', "~0").replace('/', "~1"))
}

fn block_type(block: &Value) -> Option<&str> {
    block.get("type").and_then(Value::as_str)
}

fn index_results(req: &MessagesRequest) -> HashMap<&str, usize> {
    let mut results = HashMap::new();
    for (turn, message) in req.messages.iter().enumerate() {
        if message.role == "user"
            && let Some(blocks) = message.content.as_array()
        {
            for block in blocks {
                if block_type(block) == Some("tool_result")
                    && let Some(id) = block.get("tool_use_id").and_then(Value::as_str)
                {
                    results.insert(id, turn);
                }
            }
        }
    }
    results
}

struct History<'a> {
    model: &'a str,
    thought_cap: usize,
    policy: MissingThoughtPolicy,
    result_turns: HashMap<&'a str, usize>,
    calls: HashMap<String, HistoricalCall>,
    /// Ids of replayed function calls whose result comes in a later message, with no user text
    /// or media sent since the call.
    ///
    /// System text is held while this is not empty: Google's stateless example puts each
    /// result directly after the model's steps, and nothing documents a step in between.
    awaiting: HashSet<&'a str>,
    /// Text of `system` and `developer` messages not yet sent.
    held_system: Vec<Value>,
    steps: Vec<Value>,
    diagnostics: RequestDiagnostics,
}

struct HistoricalCall {
    name: String,
    downgraded: bool,
}

impl History<'_> {
    fn assistant(&mut self, turn: usize, content: &Value) -> Result<(), RequestError> {
        let mut has_thought = false;
        let mut missing_thought = false;
        let mut calls = Vec::new();
        if let Some(blocks) = content.as_array() {
            self.diagnostics.foreign_thinking_dropped += blocks
                .iter()
                .filter(|block| block_type(block) == Some("redacted_thinking"))
                .count();
        }
        for block in normalize_content(content, Value::Object(Map::new())) {
            match block {
                ContentBlock::Text { text } if !text.is_empty() => {
                    self.steps.push(model_text(text))
                }
                ContentBlock::Thinking {
                    thinking,
                    signature,
                } => {
                    has_thought |= self.replay_thought(&thinking, signature.as_deref())?;
                }
                ContentBlock::ToolUse { id, name, input } => {
                    if id.is_empty() || name.is_empty() || !input.is_object() {
                        return Err(RequestError::InvalidRequest(
                            "assistant tool_use requires a non-empty id and name and an input object",
                        ));
                    }
                    missing_thought |= !has_thought;
                    let mut step = json!({"type": "function_call", "id": id, "name": name});
                    step["arguments"] = input;
                    calls.push((self.steps.len(), id, name));
                    self.steps.push(step);
                }
                _ => {}
            }
        }
        if missing_thought {
            self.diagnostics.missing_thought = Some(self.policy);
        }
        let downgraded = missing_thought && self.policy == MissingThoughtPolicy::DowngradeToText;
        for (index, id, name) in calls {
            if downgraded {
                self.steps[index] = model_text(format!(
                    "[Tool call {name}: {}]",
                    self.steps[index]["arguments"]
                ));
            } else if let Some((awaited, _)) = self
                .result_turns
                .get_key_value(id.as_str())
                .filter(|(_, result_turn)| **result_turn > turn)
            {
                self.awaiting.insert(*awaited);
            } else {
                self.diagnostics.missing_tool_results += 1;
                self.steps.push(function_result(
                    &id,
                    &name,
                    json!("tool result unavailable"),
                    true,
                ));
            }
            if self
                .calls
                .insert(id, HistoricalCall { name, downgraded })
                .is_some()
            {
                return Err(RequestError::InvalidRequest(
                    "assistant tool_use ids must be unique",
                ));
            }
        }
        Ok(())
    }

    fn replay_thought(
        &mut self,
        thinking: &str,
        signature: Option<&str>,
    ) -> Result<bool, RequestError> {
        let Some(signature) = signature.filter(|value| is_gemini_thought_signature(value)) else {
            self.diagnostics.foreign_thinking_dropped += 1;
            return Ok(false);
        };
        let Some(envelope) =
            decode_envelope(signature, self.thought_cap).map_err(RequestError::EnvelopeRejected)?
        else {
            self.diagnostics.foreign_thinking_dropped += 1;
            return Ok(false);
        };
        if block_type(&envelope.step) != Some("thought") {
            return Err(RequestError::EnvelopeRejected(EnvelopeError::InvalidStep));
        }
        self.diagnostics.thinking_text_mismatches +=
            usize::from(display_text(&envelope.step) != thinking);
        self.diagnostics.cross_model_thoughts += usize::from(envelope.model != self.model);
        self.steps.push(envelope.step);
        Ok(true)
    }

    /// Replays the text of a `system` or `developer` message as user input at its position or,
    /// while replayed function calls still wait for results in a later message, after the last
    /// of those results or before the next user text or media, whichever comes first.
    ///
    /// Interactions input has no system step, and `system_instruction` is one string ahead of
    /// the whole history: moving the text there would lose where it was said and change the
    /// start of the prompt each time a later message of this kind arrives.
    fn system(&mut self, content: &Value) {
        let texts = normalize_content(content, Value::Object(Map::new()))
            .into_iter()
            .filter_map(|block| match block {
                ContentBlock::Text { text } if !text.is_empty() => Some(text_part(text)),
                _ => None,
            });
        self.held_system.extend(texts);
        if self.awaiting.is_empty() {
            self.release_system();
        }
    }

    /// Emits the held system text, if any, as one `user_input` step.
    fn release_system(&mut self) {
        let mut parts = std::mem::take(&mut self.held_system);
        self.flush_user(&mut parts);
    }

    fn user(&mut self, content: &Value) -> Result<(), RequestError> {
        let mut parts = Vec::new();
        if let Some(blocks) = content.as_array() {
            for raw in blocks {
                match block_type(raw) {
                    Some("document") => parts.extend(document(raw)?),
                    _ => {
                        validate_image(raw)?;
                        if let Some(block) = parse_content_block(raw, Value::Object(Map::new())) {
                            self.user_block(block, &mut parts)?;
                        }
                    }
                }
            }
        } else {
            for block in normalize_content(content, Value::Object(Map::new())) {
                self.user_block(block, &mut parts)?;
            }
        }
        self.flush_user_content(&mut parts);
        Ok(())
    }

    fn user_block(
        &mut self,
        block: ContentBlock,
        parts: &mut Vec<Value>,
    ) -> Result<(), RequestError> {
        match block {
            ContentBlock::Text { text } if !text.is_empty() => parts.push(text_part(text)),
            ContentBlock::Image { source } => {
                let blob = inline_image(&source, PROVIDER).map_err(|_| {
                    RequestError::InvalidRequest(
                        "Image block with source type base64 requires non-empty data",
                    )
                })?;
                parts.push(image_part(blob));
            }
            ContentBlock::ToolResult {
                tool_use_id,
                content,
                is_error,
            } => {
                self.flush_user_content(parts);
                self.tool_result(&tool_use_id, &content, is_error.unwrap_or(false))?;
            }
            _ => {}
        }
        Ok(())
    }

    fn tool_result(
        &mut self,
        id: &str,
        content: &Value,
        is_error: bool,
    ) -> Result<(), RequestError> {
        if let Some(blocks) = content.as_array() {
            for block in blocks {
                validate_image(block)?;
            }
        }
        let rendered = render_tool_result(content, PROVIDER).map_err(|_| {
            RequestError::InvalidRequest(
                "tool_result image block with source type base64 requires non-empty data",
            )
        })?;
        let call = self.calls.get(id);
        if let Some(call) = call.filter(|call| !call.downgraded) {
            let text = (!rendered.text.is_empty()).then(|| text_part(rendered.text));
            let parts = text
                .into_iter()
                .chain(rendered.images.into_iter().map(image_part))
                .collect();
            self.steps.push(function_result(
                id,
                &call.name,
                Value::Array(parts),
                is_error,
            ));
            if self.awaiting.remove(id) && self.awaiting.is_empty() {
                self.release_system();
            }
            return Ok(());
        }
        if call.is_none() {
            self.diagnostics.orphan_tool_results += 1;
        }
        let name = call.map_or("unknown tool", |call| call.name.as_str());
        let status = if is_error { "error" } else { "result" };
        let mut text = format!("[Tool {status} from {name}] {}", rendered.text);
        if !rendered.images.is_empty() {
            let _ = write!(text, " [omitted images: {}]", rendered.images.len());
        }
        self.steps
            .push(json!({"type": "user_input", "content": [text_part(text)]}));
        Ok(())
    }

    /// Emits the text and media of a user message, after any held system text.
    ///
    /// Such content already separates the calls from their results, so holding system text
    /// any longer would only move it past what the user said next.
    fn flush_user_content(&mut self, parts: &mut Vec<Value>) {
        if !parts.is_empty() {
            self.awaiting.clear();
            self.release_system();
        }
        self.flush_user(parts);
    }

    fn flush_user(&mut self, parts: &mut Vec<Value>) {
        if !parts.is_empty() {
            let mut step = json!({"type": "user_input"});
            step["content"] = Value::Array(std::mem::take(parts));
            self.steps.push(step);
        }
    }
}

fn validate_image(block: &Value) -> Result<(), RequestError> {
    if block_type(block) != Some("image") {
        return Ok(());
    }
    let source =
        block
            .get("source")
            .and_then(Value::as_object)
            .ok_or(RequestError::InvalidRequest(
                "Image block requires a source object with source type base64",
            ))?;
    let kind = match source.get("type") {
        None => "base64",
        Some(Value::String(kind)) => kind,
        Some(_) => {
            return Err(RequestError::InvalidRequest(
                "Image block source type must be the string base64",
            ));
        }
    };
    if kind != "base64" {
        return Err(RequestError::InvalidRequestDetail(format!(
            "Unsupported image block source type {}; use base64",
            bounded_identifier(kind),
        )));
    }
    let mime = match source.get("media_type") {
        None => "image/png",
        Some(Value::String(mime)) => mime,
        Some(_) => {
            return Err(RequestError::InvalidRequest(
                "Image block MIME type for source type base64 must be a string",
            ));
        }
    };
    // The v1 and v1beta ImageContent schemas list the same MIME types.
    if !matches!(
        mime,
        "image/png"
            | "image/jpeg"
            | "image/webp"
            | "image/heic"
            | "image/heif"
            | "image/gif"
            | "image/bmp"
            | "image/tiff"
    ) {
        return Err(RequestError::InvalidRequestDetail(format!(
            "Unsupported image block MIME type {} for source type base64",
            bounded_identifier(mime),
        )));
    }
    if source
        .get("data")
        .and_then(Value::as_str)
        .is_none_or(str::is_empty)
    {
        return Err(RequestError::InvalidRequest(
            "Image block with source type base64 requires non-empty data",
        ));
    }
    Ok(())
}

fn document(block: &Value) -> Result<Option<Value>, RequestError> {
    let source = &block["source"];
    let kind = block_type(source);
    let expected_mime = match kind {
        Some("base64") => "application/pdf",
        Some("text") => "text/plain",
        _ => {
            let kind = kind.map_or_else(|| "(missing or invalid)".to_owned(), bounded_identifier);
            return Err(RequestError::InvalidRequestDetail(format!(
                "Unsupported document source type {kind}; use base64 PDF or plain text",
            )));
        }
    };
    let mime = source.get("media_type").and_then(Value::as_str);
    let kind = kind.unwrap_or_default();
    if mime != Some(expected_mime) {
        let mime = mime.map_or_else(|| "(missing or invalid)".to_owned(), bounded_identifier);
        return Err(RequestError::InvalidRequestDetail(format!(
            "Unsupported document MIME type {mime} for source type {kind}; expected {expected_mime}",
        )));
    }
    let data = source.get("data").and_then(Value::as_str).ok_or_else(|| {
        RequestError::InvalidRequestDetail(format!(
            "Document source type {kind} requires string data",
        ))
    })?;
    if kind == "text" {
        return Ok((!data.is_empty()).then(|| text_part(data.to_owned())));
    }
    if data.is_empty() {
        return Err(RequestError::InvalidRequest(
            "Document source type base64 requires non-empty PDF data",
        ));
    }
    Ok(Some(
        json!({"type": "document", "mime_type": expected_mime, "data": data}),
    ))
}

fn text_part(text: String) -> Value {
    let mut part = json!({"type": "text"});
    part["text"] = Value::String(text);
    part
}

fn image_part(blob: Blob) -> Value {
    let mut part = json!({"type": "image", "mime_type": blob.mime_type});
    part["data"] = Value::String(blob.data);
    part
}

fn model_text(text: String) -> Value {
    let mut step = json!({"type": "model_output"});
    step["content"] = Value::Array(vec![text_part(text)]);
    step
}

fn function_result(id: &str, name: &str, result: Value, is_error: bool) -> Value {
    let mut step =
        json!({"type": "function_result", "call_id": id, "name": name, "is_error": is_error});
    step["result"] = result;
    step
}

#[cfg(test)]
#[path = "request_tests.rs"]
mod tests;
