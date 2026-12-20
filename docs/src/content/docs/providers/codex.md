---
title: Codex
description: Configure ChatGPT Codex authentication, models, reasoning, tools, images, transports, continuation, compaction, and OpenAI-compatible APIs.
---

Codex uses the ChatGPT subscription Responses endpoint at `https://chatgpt.com/backend-api/codex/responses`.

OpenAI's Thibault Sottiaux has publicly welcomed using Codex through other coding
harnesses:

> [Share the recipe. People want to know how to use GPT-5.6 Sol in CC. We don't
> discriminate on the harness.](https://x.com/thsottiaux/status/2075830097488249060)

## Account and authentication

Sign in with a **ChatGPT Plus or Pro account**, not OpenAI API credentials.

```sh
claude-code-proxy codex auth login
# Headless device-code flow
claude-code-proxy codex auth device
claude-code-proxy codex auth status
```

The proxy owns its tokens and does not read native Codex CLI credentials. It refreshes expiring access tokens with a single-flight guard. See [Files and storage](/reference/files-and-storage/) for credential locations.

## Models and fast mode

Select GPT-6.3 Astra with `ANTHROPIC_MODEL=gpt-6.3-astra` or request Fast mode with `gpt-6.3-astra-fast`. Select GPT-6.2 with `ANTHROPIC_MODEL=gpt-6.2-sol` or `ANTHROPIC_MODEL=gpt-6.2-astra`. Use `claude-code-proxy models` as the current catalog. Model access depends on your ChatGPT account. A model rejected by the subscription produces the upstream error verbatim.

The proxy also reads the Codex CLI's optional `$CODEX_HOME/models_cache.json`
(default `~/.codex/models_cache.json`) to recognize additional models. Listed
entries marked `supported_in_api: true` appear in discovery; hidden entries
with that flag can be requested explicitly. Catalog models use their
`use_responses_lite` lane metadata. Built-in models and aliases are unchanged.

The file is checked at most once per second. Missing, malformed, or oversized
(over 8 MiB) files fall back to built-in models. Incomplete entries are skipped.
The catalog is advisory: its age, CLI version, and account identity are not
validated, and it does not guarantee access with the proxy's separate login.
The proxy does not fetch models or read Codex CLI credentials.

Claude-style aliases map to Codex models: `haiku` and `claude-haiku-*` to `gpt-6-luna`, `sonnet` and `claude-sonnet-*` to `gpt-6.1-terra`, and `opus`, `fable`, `claude-opus-*` (including `claude-opus-5-5`), and `claude-fable-*` to `gpt-6-sol`.

Append `-fast` to any registered Codex model to request `service_tier: "priority"`. For example, `gpt-6-sol-fast` selects `gpt-6-sol` with fast service.

Append `-ultrafast` to a model that offers the ultrafast tier to request `service_tier: "ultrafast"`. `gpt-6-astra`, `gpt-6.1-sol`, `gpt-6.2-astra`, and `gpt-6.2-sol` offer it today, so `gpt-6-astra-ultrafast`, `gpt-6.1-sol-ultrafast`, `gpt-6.2-astra-ultrafast`, and `gpt-6.2-sol-ultrafast` are the ultrafast IDs. `gpt-6.3-astra` offers only the priority tier, so it has `gpt-6.3-astra-fast` but no `-ultrafast` form.

On `/v1/messages`, `CCP_CODEX_SERVICE_TIER` or `codex.serviceTier` takes precedence over either suffix. A forced `ultrafast` applies to models that offer it, and the proxy requests `priority` for the others. The OpenAI-compatible routes use only the suffix or, on `/v1/responses`, the request's own `service_tier`.

## Reasoning

Claude Code's `/effort` value maps to Codex `reasoning.effort`: `low`, `medium`, `high`, `xhigh`, or `max`. A proxy override can also force `none` or [`persistent`](#persistent-reasoning).

When reasoning is enabled, the proxy requests an automatic reasoning summary and translates summary deltas into Claude Code thinking blocks. Codex may omit a summary for a simple prompt. `CCP_CODEX_REASONING_SUMMARY=off` suppresses summaries while preserving effort and encrypted continuation content.

Claude Code summary compaction requests are capped at low effort by default because they perform extraction over a large transcript. `CCP_COMPACT_EFFORT=off` disables the cap, `none` removes reasoning, and another valid effort sets a different maximum. The cap never raises effort.

### Persistent reasoning

`gpt-6.3-astra` offers persistent reasoning: instead of working to a fixed reasoning budget, the model manages its own time across repeated attempts on a long task. Select it in one of three ways:

- Use the model ID `gpt-6.3-astra-persistent`, or `gpt-6.3-astra-fast-persistent` for the priority tier. `claude-code-proxy models` lists both.
- Set `CCP_CODEX_EFFORT=persistent` or `codex.effort: "persistent"` to apply it to every Codex request on `/v1/messages` and `/v1/chat/completions`.
- On `/v1/responses` or `/v1/chat/completions`, send the reasoning effort `persistent`.

The proxy sends it as `reasoning.effort: "disabled"`, the name the Codex backend uses and the value the Codex CLI sends for its persistent setting. It is not the `reasoning.experimental.persistent` field of OpenAI's public API. A `-persistent` model ID takes precedence over any effort the request carries and over `CCP_CODEX_EFFORT`, except for Auto Mode classifier requests while `autoReviewEffort` or `CCP_AUTO_REVIEW_EFFORT` is set. On a model without persistent reasoning, a forced `persistent` effort gives way to the effort the request itself asked for, or, without one, to the model's default. `CCP_COMPACT_EFFORT` does not accept `persistent`.

On `/v1/messages`, the proxy also adds what the Codex CLI adds to each persistent request, as developer messages at the end of the input, so the transcript before them stays the same from one request to the next:

- The turn's time budget: the instructions and the deadline sentence from the model's `persistent_turn_budget` in the Codex CLI's model cache (`$CODEX_HOME/models_cache.json`). The deadline is a full budget (24 hours today) after the start of the current user turn, and it moves forward each refresh interval (12 hours today), as in the Codex CLI. A user message that carries a tool result, or nothing but `<system-reminder>` blocks, continues the turn; any other user message starts a new one. A compaction in the middle of a turn can restart the count. Without the model cache, or without a budget in it, this message is left out.
- The current UTC time.

The proxy remembers when each turn started in memory, per Claude Code session and subagent. After a restart, a turn's budget counts from the first request the new process sees, and a request without a session header gets a full budget every time. With `CCP_CODEX_PREVIOUS_RESPONSE_ID=1`, a continued request sends the new input followed by a fresh deadline and time, and the upstream keeps the earlier ones in its history, as the Codex CLI does. The Codex CLI's longer persistent-mode instructions are not added, because they direct the model to Codex tools that Claude Code does not have. Compaction requests get none of these messages and are held to the compaction effort cap unless `CCP_COMPACT_EFFORT=off`. The Codex CLI's `clock.curr_time` and `clock.sleep` tools are not offered, because Claude Code cannot run them. A long reasoning stretch can hold the response head longer than the five-minute header timeout described below; raise `CCP_CODEX_HEADER_TIMEOUT_MS` if persistent requests fail with a header timeout.

### Daybreak

Daybreak Blue is OpenAI's access program with fewer cybersecurity refusals for approved defensive work. It is not a model: the Codex CLI asks for it per request with `access_programs: {"cyber": "daybreak_blue"}` on a model that offers it. The former `gpt-daybreak-blue-latest` model ID is no longer in the Codex catalog, and the ChatGPT backend answers it with HTTP 400 "not supported when using Codex with a ChatGPT account".

Append `-daybreak` to a model ID to ask for Daybreak Blue: `gpt-6-sol-daybreak`, or `gpt-6-sol-fast-daybreak` with the priority tier. `-daybreak` is the last suffix, after `-fast`, `-ultrafast` and `-persistent`; Claude-style aliases such as `opus` have no `-daybreak` form. The proxy removes the suffix from the upstream model and adds the access program to the request on `/v1/messages` (HTTP or WebSocket), `/v1/chat/completions` and `/v1/responses`; on `/v1/responses` it replaces any `access_programs` the body carries. Without the suffix the field is left out, as before. Setting `CCP_CODEX_MODEL` or `codex.model` to a `-daybreak` ID asks for Daybreak on every Codex request that the override applies to.

OpenAI decides per account which models offer Daybreak, so the proxy compiles in no list. It reads `available_access_programs` from the Codex CLI's model cache (`$CODEX_HOME/models_cache.json`) and lists and accepts a `-daybreak` ID only for a model whose entry lists `daybreak_blue` and whose `daybreak_availability` is not `enrollment_required` or `unavailable_for_model`; run the Codex CLI once after signing in to refresh the cache. A `-daybreak` request whose final model does not offer it, after `CCP_CODEX_MODEL` and the web-search lane, fails with HTTP 400 instead of running without Daybreak. An Auto Mode classifier request from a `-daybreak` session keeps the suffix when it is rerouted to a Codex model (`gpt-6-luna` by default, or `autoReviewModel`), so it is sent with Daybreak or refused the same way.

One request runs without Daybreak: a standalone web search (Claude Code's WebSearch tool) goes to the Codex search endpoint, whose request has no access program. The proxy log's `codex_standalone_search_started` line has `daybreakNotApplied: true` for such a request.

## Usage reporting

Terminal `/v1/messages` usage includes Codex reasoning counts in
`output_tokens_details.thinking_tokens` and `output_tokens_details.reasoning_tokens`
when available. Both fields report the same count, already included in
`output_tokens`; do not add them to the output total.

When a `codex.rate_limits` event supplies a subscription snapshot, usage also
includes `codex_rate_limits`: optional `plan_type`, `limit_reached`, `primary`,
and `secondary` fields. Windows contain available `used_percent`,
`window_minutes`, and Unix-seconds `reset_at` values. This is a proxy extension,
not a standard Anthropic field. Clients must tolerate unknown usage fields.
The snapshot is event-derived, not synthesized from HTTP quota headers, so it
may be absent depending on the upstream transport. Streaming terminal usage
and non-streaming message usage use the same shape.

## Responses lanes and parallel tools

The gpt-5.6 and gpt-6 families use Responses Lite by default. Lite requires
`parallel_tool_calls: false`, so function tools run serially. Set
`codex.fullLane: true` or `CCP_CODEX_FULL_LANE=1` to use the full Responses lane
for `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra`, `gpt-6-sol`, `gpt-6.1-sol`,
`gpt-6.1-terra`, `gpt-6.2-astra`, `gpt-6.2-sol`, and `gpt-6.3-astra`. This permits
parallel calls.
The model decides whether to batch tools and respects explicit client
restrictions on parallel calls.

This is not a universal lane override: catalog-only models keep the lane
specified in the local Codex model cache. Luna models stay on Lite.
Automatic hosted web search uses the full lane
regardless of this setting and remaps Luna to its Sol sibling. Forced standalone
search uses `/alpha/search` instead. `/v1/responses` honors the setting;
text-only `/v1/chat/completions` keeps its default lane. Full-lane availability
and quota accounting depend on the upstream subscription; this setting is opt-in.

## Tools and multimodal input

- Claude function tools and tool results map to Responses API function calls and outputs.
- Claude Code's forced `web_search_20250305` subrequest uses Codex's standalone
  `/alpha/search` endpoint. It keeps the resolved model, omits search reasoning,
  and preserves non-empty domain filters, so Luna searches do not require a Sol
  Responses turn. Automatic hosted-search requests remain on the full Responses
  API because the standalone endpoint cannot decide whether to invoke a tool.
  Structured result DTOs map back to Anthropic `server_tool_use` and
  `web_search_tool_result` blocks, while standalone text output remains text.
  The proxy locally estimates input and output tokens and reports search usage.
- Top-level base64 user images map to `input_image`.
- Supported base64 images nested in tool results also map to `input_image`.
- Remote image URLs, malformed images, and unsupported tool-result image forms remain textual placeholders.
- Strict JSON schema output maps to Responses `text.format`.

## Transport and continuation

`auto` is the default transport: it uses WebSocket with HTTP SSE fallback only when setup fails before a request is sent. Set `CCP_CODEX_TRANSPORT=websocket` for WebSocket-only behavior, or `http` for HTTP SSE. A failure after a request is sent does not trigger HTTP replay.

On the HTTP transport, the proxy waits five minutes for the response headers before failing the request. Codex withholds the response head until the model produces its first output, so a large request to a high-effort model can hold it for minutes. `CCP_CODEX_HEADER_TIMEOUT_MS` or `codex.headerTimeoutMs` changes that bound.

WebSocket setup honors `HTTP_PROXY` for `ws://`, `HTTPS_PROXY` for the default `wss://` endpoint, `ALL_PROXY` as a fallback, and `NO_PROXY` exclusions. A normal HTTP proxy can therefore carry the default WebSocket connection with CONNECT; TUN mode is not required. Set proxy variables before starting the process and restart after changing them. For example, setting `HTTPS_PROXY` to `http://127.0.0.1:7890` sends HTTPS/WSS destinations through the HTTP proxy at port 7890; it does not require an `https://` proxy URL.

`CCP_CODEX_PREVIOUS_RESPONSE_ID=1` enables append-only WebSocket continuation. A valid identity containing only a Claude Code session ID owns the Main continuation for that session. Each valid direct Agent ID owns an independent continuation and reusable WebSocket within the same session. Nested Agents are keyed by their direct child ID; the parent ID is validated but does not become part of the owner key. The proxy sends `previous_response_id` only when the translated request shape and transcript extension are safe, and only on the exact live WebSocket that produced that response.

An absent, malformed, or ambiguous identity does not reject the HTTP request; that request proceeds without continuation or WebSocket reuse. If the originating socket is missing, dead, or has been replaced, the proxy retries once with the full translated input and without the stale response ID. Continuation and connection state is held only in memory and is lost when the proxy restarts.

Claude Code background requests that share the Main session ID, such as prompt suggestions, away summaries, session renames, `/btw` side questions, and memory extraction, are recognized by their final user message and get their own continuation and WebSocket. They can read the session's native compaction history but never replace or invalidate it, so they do not break the Main conversation's continuation.

Detected auto-review classifier subrequests are intentionally stateless even when valid session and Agent headers are present. They neither consume nor publish continuation or WebSocket ownership.

## Server compaction

Claude Code normally compacts a long conversation by asking the active model to write a portable text summary. Later turns contain that summary instead of the original transcript. This works across providers, but a prose summary can flatten details from a long, tool-heavy Codex session.

Codex server compaction preserves the same boundary in a model-native form. Codex returns an opaque encrypted `compaction` item representing the earlier Responses history. On later turns, the proxy gives that item back to Codex together with selected recent messages and everything added after the boundary. Claude Code still receives its normal portable summary, so the session has a safe fallback.

This is most useful for long coding sessions where continuity after `/compact` or automatic compaction matters. It does not increase the model's context window or prevent Claude Code from compacting. The boundary also takes longer because it adds one Codex request.

### How it works

1. Claude Code reaches a manual or automatic compaction boundary.
2. The proxy sends the translated conversation to Codex with a trailing `compaction_trigger`.
3. Codex returns an encrypted `compaction` item, which the proxy keeps in memory for that Claude Code session and model.
4. Claude Code completes its normal summary request. The proxy uses the resulting summary as an exact anchor.
5. On subsequent matching turns, the proxy replaces the portable summary with the encrypted item, retained recent context, and post-compaction messages.

The encrypted item remains opaque to the proxy. It is stored only in memory and sent back to Codex as native Responses input.

### Enable server compaction

Server compaction is disabled by default. Enable it in `config.json`:

```json
{
  "codex": {
    "serverCompaction": true
  }
}
```

Or enable it for one proxy process:

```sh
CCP_CODEX_SERVER_COMPACTION=1 claude-code-proxy serve
```

### Fallbacks and visibility

Replay requires the same Claude Code session and Codex model with append-only history. A branch, proxy restart, provider or model change, malformed response, upstream failure, memory limit, or 30 minutes without matching activity discards the native state and uses Claude Code's portable summary instead.

While the native request is active, the monitor shows `compacting`. Structured log events named `server_compaction_triggered`, `server_compaction_completed`, and `server_compaction_failed` report each attempt and outcome.

## OpenAI-compatible APIs

`CCP_CODEX_RESPONSES_API=1` enables both `POST /v1/responses` and `POST /v1/chat/completions`. The setting is under Codex configuration, but the routes also accept Kimi, Grok, OpenCode Go, and Cursor models.

The Responses route preserves native JSON or SSE response bodies for registered Codex models. The Chat Completions route translates standard text messages, reasoning effort, JSON object or JSON Schema output, and buffered or streaming responses. Its omitted reasoning effort defaults to `medium`; the proxy-wide Codex effort override still takes precedence.

The proxy replaces incoming credentials with stored Codex auth for both routes. Response retrieval or deletion, function calling through Chat Completions, and WebSocket ingress are outside their scope. See [HTTP API](/reference/http-api/) for supported Chat Completions fields and error behavior.

## Images API

`CCP_CODEX_IMAGES_API=1` separately enables `POST /v1/images/generations` and `POST /v1/images/edits`. The routes reuse the proxy's stored ChatGPT OAuth session and target the ChatGPT Codex image backend; no OpenAI Platform API key is required.

```sh
CCP_CODEX_IMAGES_API=1 claude-code-proxy serve
```

The model defaults to and is restricted to `gpt-image-2`. Generation accepts JSON. Editing accepts either Codex JSON data URLs or OpenAI-style multipart uploads, which the proxy validates and converts into the Codex JSON contract. Results are returned as `data[].b64_json`. Masks, remote URLs, URL-formatted output, and image variations are not supported.

This is an internal ChatGPT Codex interface rather than the public Platform Images API. It consumes the signed-in account's image quota and can change without public API compatibility guarantees. Image prompts, uploads, generated base64, and upstream error bodies are excluded from traffic captures and persistent error diagnostics.

Because callers are not authenticated, binding to a LAN address lets every firewall-admitted host consume the signed-in account's quota. Restrict the listener to a trusted interface/subnet and never expose it through router forwarding, UPnP, a public tunnel, or permissive IPv6 rules.

See [Configuration](/reference/configuration/) for every Codex setting and [Troubleshooting](/using/troubleshooting/) for auth, model, and transport failures.
