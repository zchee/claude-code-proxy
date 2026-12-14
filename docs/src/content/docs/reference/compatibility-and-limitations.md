---
title: Compatibility and limitations
description: Canonical security, account, protocol, model, context, multimodal, reasoning, tool, session, rate-limit, and deployment boundaries.
---

claude-code-proxy targets Claude Code's practical Anthropic API usage rather than complete protocol equivalence.

## Accounts and provider policy

- Provider subscriptions, allowed models, regions, quotas, and enforcement remain under each provider's control.
- OpenAI has publicly welcomed using Codex through other coding harnesses, but public statements do not guarantee future policy or account treatment.
- Kimi, Grok, Muse, and Cursor use unofficial client integrations. Review the terms and account risk for your use.
- Upstream rate limits are shared with other clients on the same account.
- Vertex AI has no subscription: requests are billed at pay-as-you-go rates to the configured Google Cloud project, and that project's quotas in the chosen location apply.

## Listener security

- Incoming clients are not authenticated.
- The default bind address is `127.0.0.1`.
- A non-loopback listener requires an external firewall or authenticating reverse proxy.
- The proxy stores subscription credentials and can consume account quota, so an exposed listener is equivalent to exposing that capability. With Vertex AI it uses your Google credentials and spends money on your Google Cloud project.

## Anthropic API scope

- Messages supports streaming and non-streaming responses for the fields exercised by Claude Code.
- `?beta=true` does not select a separate implementation.
- Token counts are local estimates, not exact upstream tokenizer or billing counts.
- Claude Code title generation and other structured background requests are forwarded and consume provider tokens.
- Anthropic-specific fields without a provider mapping can be dropped.
- Native OpenAI Responses passthrough is opt-in and applies to registered Codex models.
- Codex Images passthrough is separately opt-in, restricted to `gpt-image-2`, and supports generation plus JSON or multipart edits. Variations, masks, remote image URLs, and URL-formatted outputs are unsupported.

## OpenAI API scope

- `CCP_CODEX_RESPONSES_API=1` enables `/v1/chat/completions` and `/v1/responses` for Codex, Kimi, Grok, Muse, OpenCode Go, Vertex AI, Google AI Ultra plan, OrcaRouter, and Cursor models.
- Codex Responses requests use native passthrough. Requests for the other providers support their mapped subsets of text, reasoning, function tools, tool results, token limits, usage, streaming, aliases, and `[1m]` model hints; exact support depends on the selected provider and model.
- Unsupported non-null request fields return an error instead of being ignored.
- Grok search calls appear as Responses `web_search_call` items. Chat Completions returns the citations without a separate search item.
- Cursor tool bridging supports `Read`, `Write`, and `Bash`. It requires streaming and a stable session ID.
- Stored Responses operations, WebSocket ingress, multiple choices, audio, log probabilities, and arbitrary hosted tools are unsupported.

## Models and context

- Local registration does not guarantee account access to a model.
- Unknown model IDs have no implicit provider fallback.
- Anthropic-style aliases route only to the configured Codex or Kimi alias provider.
- `[1m]` is a Claude Code client hint and does not change upstream context.
- Provider context limits can be lower than Claude Code's local threshold.
- Switching provider or model can clear provider-specific continuation assumptions while Claude Code retains portable history.

## Codex

- Base64 user images and supported base64 tool-result images map to Responses images. Remote URLs and malformed or unsupported nested images remain text placeholders.
- Reasoning summaries can appear as thinking blocks. Codex decides whether a summary is emitted.
- Encrypted reasoning and compaction items remain provider continuation data and are not exposed as raw chain of thought.
- Hosted web search supports mapped domain filters, but the Anthropic `max_uses` value is not enforced because Codex exposes no equivalent limit.
- Strict JSON schema output is translated. Other Anthropic-only output settings can be omitted.
- `previous_response_id` and server compaction state are in memory and require stable session routing.
- Automatic transport fallback occurs only before an upstream request is sent, which avoids replaying possible side effects.

## Kimi

- The proxy exposes one Kimi Code wire model plus local aliases.
- Reasoning effort supports Kimi's low, medium, and high levels.
- Images in tool results use Kimi tool-message image parts.
- The persistent device ID is part of the login identity and must remain stable.

## Grok

- Model availability varies by account and region.
- Hosted general web search and X search are translated with citations and usage.
- Hosted web search omits `max_uses` because the Grok CLI endpoint exposes no
  equivalent cap. Non-null domain filters and user location are rejected because
  dropping them would weaken the caller's requested search scope.
- The implemented multimodal path does not claim general image or video compatibility.

## Muse

- The proxy was checked against one account with an active Muse Code subscription. Other account types are untested.
- Logins have no refresh token and an unknown lifetime. When one stops working, the proxy asks for `claude-code-proxy muse auth login`.
- The API key is one per account and shared with the Muse CLI. The proxy's logout is local; logging out in the Muse CLI may also stop the proxy, which is unconfirmed.
- Reasoning is sent back to Muse through thinking signatures on Anthropic Messages only, not on the OpenAI-compatible routes.
- Anthropic server tools are rejected. Images are not resized or filtered, and very small images can be misread.
- Subscription usage is not shown in the monitor.

## Vertex AI

- Gemini, Anthropic Claude, xAI Grok, OpenAI, Meta Muse, Mistral, Model Garden's managed open models, and endpoints you deployed are supported. Partner models are reached only as `vertex/<publisher>/<model-id>`, managed open models only as `vertex/<publisher>/<model-id>-maas`, and both must be enabled in Model Garden first. A deployed endpoint is reached as `vertex/endpoint/<name>` once `vertex.endpoints` names it; it must be a dedicated endpoint whose container serves OpenAI Chat Completions. The proxy never deploys a model or creates an endpoint.
- The proxy stores no Google credentials and has no login of its own. Application Default Credentials do not follow `CLOUDSDK_CONFIG`.
- The provider was built from Google's API reference without observing live traffic. The [provider page](/providers/vertex/#implemented-from-documentation-only) lists the assumptions and the symptom of each.
- Each family is served only in some locations. Mistral needs `us-central1` or `europe-west4`, Muse always uses `global`, the Llama 4 open models always use `us-east5`, and `CCP_VERTEX_LOCATION_OVERRIDES` or `vertex.locationOverrides` sets the location per publisher or model.
- Gemini thought signatures travel in Claude Code thinking blocks. When one is missing, the proxy sends Google's `skip_thought_signature_validator` placeholder, which Google says can lower answer quality.
- For Gemini, tool schemas are sent unchanged; a schema Gemini rejects fails the request with HTTP 400. Anthropic server tools, Gemini's built-in tools, structured output, document blocks, and image URLs are not supported; the Anthropic advisor tool is left out of the request instead of being rejected.
- Claude requests are passed through. Only `anthropic-beta` values on the list Claude Code uses for Vertex AI are sent, others are dropped without an error, and thinking blocks from other providers are removed. Features Vertex AI does not accept are not checked; the upstream error is returned.
- Grok, OpenAI, Muse, Mistral, and the managed open models do not carry reasoning across turns, and their streams end with an error on any event the proxy does not recognise. Grok, OpenAI, and Muse refuse the hosted web search tool with HTTP 400.
- Among the managed open models, only gpt-oss takes Claude Code's effort as a level, and only GLM and Gemma take a thinking switch: their thinking setting, or without one, whether an effort is set. gpt-oss refuses a forced tool choice with HTTP 400.
- Requests are not retried and there is no model fallback.

## Ollama Cloud

Statements about Ollama's behaviour in this section were measured on 2026-12-05 with Claude Code 2.1.337 and the model this proxy names `ollama/glm-5.3-flash`, by sending requests straight to Ollama Cloud.

- Requests are passed through to Ollama's Anthropic-compatible Messages API with the same top-level fields and message contents, apart from the model name, `max_tokens`, which is set to 32000 when it is missing, `null` or 0, and `stream`, which is sent as `false` when it is missing. A key on a message object other than `role` and `content` is not forwarded; Claude Code 2.1.337 sends none. The `anthropic-beta` header and the request's query string are not sent.
- Ollama documents `tool_choice`, `metadata`, prompt caching (`cache_control`), PDF documents, URL images, citations, and token counting as unsupported, and `budget_tokens` as not enforced. Ollama accepted requests carrying `tool_choice`, `metadata`, or `cache_control` with HTTP 200, which shows only that these fields are not rejected; PDF documents, URL images, and citations were not tried. The proxy forwards these fields unchanged; it does not emulate missing features.
- Hosted web search is not available: Ollama accepted the `web_search_20250305` tool definition without offering it to the model, and the proxy does not map Claude Code's web search to Ollama's own search API.
- Ollama returns thinking blocks without a signature and ignores signatures in history. After switching a conversation to another provider, that provider receives unsigned thinking blocks; Vertex AI's Claude route and the Gemini API provider drop them, so after a switch to either of them the reasoning from Ollama turns is not carried over.
- An `error` event from Ollama before `message_stop`, a stream that ends without `message_stop`, and a stream that stops sending data for 300 seconds all end with an `error` event carrying the fixed message `Ollama Cloud Messages stream is invalid`. An upstream `error` event is replaced by it, unless the upstream event arrived split across chunks, in which case its first part has already reached Claude Code. The upstream message is kept in the traffic capture. Events after `message_stop` are neither inspected nor captured, and later chunks are not read. The chunk that carries `message_stop` is still decoded as a whole, so an event after `message_stop` in that chunk that is not valid UTF-8, or a frame there larger than 1 MiB, still fails the stream.
- `/v1/messages/count_tokens` is a local estimate. The monitor's input token count is approximate: for a stream it keeps the larger of Ollama's estimate in `message_start` and the final count in `message_delta` when the two arrive in separate network chunks, and the final count when they arrive in the same chunk. When Ollama served part of the prompt from its own cache, the final count leaves those tokens out, so the monitor shows the estimate, which includes them, unless the two events arrived in the same chunk.
- `/v1/chat/completions` and `/v1/responses` do not serve `ollama/` models, even with `CCP_CODEX_RESPONSES_API=1`.

See [Ollama Cloud](/providers/ollama/#limits).

## OrcaRouter

- Requests are forwarded untranslated to `POST /v1/messages` on `https://api.orcarouter.ai` (or the configured origin) with `x-orcarouter-session-id` when a Claude Code session ID is present.
- `POST /v1/messages/count_tokens` returns a local token estimate without calling OrcaRouter.
- `/v1/chat/completions` and `/v1/responses` (when `CCP_CODEX_RESPONSES_API=1`) are supported through `generate_anthropic_stream`.
- See [OrcaRouter](/providers/orcarouter/) for model prefix mapping, catalog filtering, and capture redaction.

## Cursor Agent

- An installed Cursor Agent JavaScript bundle supplies protobuf classes.
- The dynamic catalog reflects the installed Cursor Agent and can differ across machines.
- The native tool bridge covers recognized `Read`, `Write`, and `Bash` calls when matching tools and a session ID are present.
- Cursor workspace callbacks and arbitrary native tool forms do not have a general Claude tool bridge.
- Conversation and pending tool state are in memory. Restarts clear them.
- Cursor count-tokens uses a rough rendered-prompt estimate.

## Diagnostics and privacy

- Structured logs redact known credential keys, but user-provided strings can still contain secrets.
- Error captures contain complete redacted failed responses.
- Traffic captures intentionally preserve prompts and tool content for message/Responses diagnostics. Image payloads, encrypted reasoning, and the proxy's reasoning signatures are replaced with length markers.
- Muse traffic captures also replace the request's login token and API key wherever they appear, and scrub Muse error text, `code`, and `param` before writing them.
- Vertex AI traffic captures show the `authorization` header as `[redacted]` and keep the quota project in `x-goog-user-project`. Gemini `thoughtSignature` values and inline image data are replaced with length markers. The upstream response is recorded as decoded events with Google's error and finish messages cleaned, including in `032-upstream-response-body.sse`, never as the raw bytes. A non-streaming Claude response is recorded as cleaned JSON in `032-upstream-response-body`. No Vertex AI capture file holds the access token in any field, and other upstream text is kept whole.
- Gemini API redacts the `x-goog-api-key` header and scrubs key values in the files it writes. Before the provider runs, the shared writer captures `000-metadata.json` and `010-anthropic-request.json` (filename suffixes). It redacts known headers, fields and proxy thought envelopes, but does not search for the key's value: a key pasted into a prompt can remain in the request capture. Keep credentials out of prompts and review the full request directory before sharing it. See [Gemini API traffic captures](/providers/gemini/#traffic-captures).
- Image generation and edit routes never create traffic captures or persist prompts, uploads, data URLs, generated base64, or upstream error bodies.
- Verbose logging and traffic capture should be scoped to a focused local investigation.

For provider-specific behavior, use the [provider pages](/providers/choosing-a-provider/). For released changes, see the [Changelog](/reference/changelog/).
