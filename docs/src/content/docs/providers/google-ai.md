---
title: Gemini API
description: Run Claude Code with a Gemini API key through Google's Interactions API.
---

Use a Gemini API key from Google AI Studio to run Claude Code through the Interactions API. [Google associates each key with a Google Cloud project](https://aistudio.google.com/docs/api-key) and bills paid usage to that project. This proxy route is separate from [Vertex AI](/providers/vertex/), which uses a Google Cloud project and Application Default Credentials, and the [Google AI Ultra plan](/providers/antigravity/), which uses browser sign-in and the subscription's quota.

## Set up the API key

The proxy takes the first non-blank key in this order:

1. `CCP_GOOGLE_AI_API_KEY`
2. `GEMINI_API_KEY`
3. `googleAi.apiKey` in `config.json`

Empty strings and strings containing only ASCII spaces count as unset. The selected key must contain only printable ASCII characters valid in an HTTP header. The proxy trims leading and trailing spaces after validation; it does not fall back from an invalid selected key. It sends the key in `x-goog-api-key`, not in the URL.

If only `GOOGLE_API_KEY` is set, the proxy reports:

```text
Gemini API key is not configured. Set CCP_GOOGLE_AI_API_KEY, GEMINI_API_KEY, or googleAi.apiKey in config.json. GOOGLE_API_KEY is not read.
```

Set `GEMINI_API_KEY` in the proxy's environment, or put the key in `config.json`. Check the local settings:

```sh
claude-code-proxy google-ai auth status
```

When settings resolve, `auth status` prints `API key configured: true` or `API key configured: false`, the `Source:` if a key is set, `Base URL:`, and `API version:`. It does not print the key or contact Google. It exits with status 0 if a key is configured and status 2 if the key is missing. An invalid setting prints only the validation message and exits with status 2. An unreadable or malformed `config.json` is ignored, so a valid environment key can still be used.

`auth login` and `auth device` print API key setup instructions and exit with status 2. `auth logout` prints the same instructions and exits with status 1; it removes nothing. To stop using a key, remove it from its configured source.

Start the proxy:

```sh
claude-code-proxy serve
```

In another terminal, start Claude Code:

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:18765 \
ANTHROPIC_AUTH_TOKEN=unused \
  claude --model google-ai/gemini-4-hydrogen
```

## Endpoint

The default base URL is `https://generativelanguage.googleapis.com`. Set `googleAi.baseUrl` or `CCP_GOOGLE_AI_BASE_URL` to override it. The proxy appends the API version and `interactions` to the base URL, preserving any path prefix. Set `googleAi.apiVersion` or `CCP_GOOGLE_AI_API_VERSION` to `v1beta` (default) or `v1`. [Google describes](https://aistudio.google.com/api-reference/api-versions) `v1` as stable and `v1beta` as offering early features that may change. Set the version to `v1` to use the stable endpoint.

The URL must have a host and use HTTPS, or use plain HTTP with `localhost` (including `localhost.`) or a loopback IP address. User names, passwords, queries and fragments are rejected. The hosts `cloudcode-pa.googleapis.com` and `daily-cloudcode-pa.googleapis.com` are rejected even with trailing dots.

:::caution
The base URL is not an allowlist. Every upstream request sends your API key to the configured host. Only override the endpoint with one you trust to receive the key.
:::

## Move settings from the old Google AI Ultra plan provider

The `google-ai` name used to refer to the Google AI Ultra plan provider, now named `antigravity`. Replace old settings as follows:

| Old `config.json` setting | New `config.json` setting | Old environment variable | New environment variable |
| --- | --- | --- | --- |
| `googleAi.clientId` | `antigravity.clientId` | `CCP_GOOGLE_AI_CLIENT_ID` | `CCP_ANTIGRAVITY_CLIENT_ID` |
| `googleAi.clientSecret` | `antigravity.clientSecret` | `CCP_GOOGLE_AI_CLIENT_SECRET` | `CCP_ANTIGRAVITY_CLIENT_SECRET` |
| `googleAi.userAgent` | `antigravity.userAgent` | `CCP_GOOGLE_AI_USER_AGENT` | `CCP_ANTIGRAVITY_USER_AGENT` |

The proxy rejects those old names if present, even when blank. For example:

```text
CCP_GOOGLE_AI_CLIENT_ID belonged to the Google AI Ultra plan provider, now named antigravity. Use CCP_ANTIGRAVITY_CLIENT_ID for Antigravity. Gemini API uses an API key. Set CCP_GOOGLE_AI_API_KEY, GEMINI_API_KEY, or googleAi.apiKey in config.json. GOOGLE_API_KEY is not read.
```

`googleAi.baseUrl` and `CCP_GOOGLE_AI_BASE_URL` are still valid Gemini API settings. The proxy rejects either Cloud Code PA host. For example, if the URL comes from the environment variable:

```text
Invalid Gemini API setting CCP_GOOGLE_AI_BASE_URL: Cloud Code PA belongs to the renamed antigravity provider; use antigravity.baseUrl or CCP_ANTIGRAVITY_BASE_URL for that provider
```

Neither provider reads or migrates the old `<config dir>/google-ai/` sign-in directory. Sign in again with the [Google AI Ultra plan provider](/providers/antigravity/#signing-in-again) rather than moving the old credential. You can remove the old directory once you no longer need it for an older proxy build.

## Models and thinking

`claude-code-proxy models` lists three Gemini API models:

| Model | Thinking levels | Maximum output with upstream streaming off |
| --- | --- | ---: |
| `google-ai/gemini-4-carbon` | `low`, `medium`, `high` | 32,768 |
| `google-ai/gemini-4-hydrogen` | `low`, `medium`, `high`, `xhigh` | 65,536 |
| `google-ai/gemini-4-neon` | `low`, `medium`, `high`, `xhigh` | 65,536 |

The `google-ai/` prefix selects this provider. After removing the prefix and any trailing `[1m]` hint (case-insensitive), the ID must contain 1–256 ASCII letters, digits, periods, underscores or hyphens. The proxy forwards valid unlisted IDs, but this does not mean Google supports them through Interactions. Bare registered Gemini IDs select Vertex AI. Gemini 4 Live and Live Translate are [Live API models](https://aistudio.google.com/docs/rate-limits); a `google-ai/` name for either is still sent to Interactions, not to the Live API, which this provider does not implement.

`google-ai/gemini-4-argon` is not listed but can still be sent by naming it explicitly. The proxy retains its `high` thinking ceiling and its 32,768-token cap with upstream streaming off. [Google's deprecation notice](https://aistudio.google.com/docs/deprecations) lists December 15, 2026 as Argon's shutdown date and says API requests to that ID will route to Carbon at Carbon's rates from then. The notice gives no end date for the redirect. Select `google-ai/gemini-4-carbon` instead.

The proxy maps valid reasoning settings in this order. An unrecognized string effort is rejected even when thinking is disabled. If the proxy uses `thinking.budget_tokens`, it must be an unsigned integer.

| Claude Code request | Interactions setting |
| --- | --- |
| `thinking.type: "disabled"` | `thinking_level: "low"`, `thinking_summaries: "none"` |
| `output_config.effort` set to `low`, `medium`, `high`, `xhigh` or `max` | Same level except `max` maps to `xhigh`; summaries set to `auto` |
| No effort, `thinking.budget_tokens` set | `low` below 4,096, `medium` from 4,096 to 16,383, `high` from 16,384 to 32,767, `xhigh` from 32,768; summaries set to `auto` |
| Neither effort nor budget; `thinking.type` is `adaptive` or `enabled` | Leave the level to Google; summaries set to `auto` |
| No reasoning settings | Omit both fields |

The proxy lowers levels that exceed a known model's ceiling. [Google's supported levels table](https://aistudio.google.com/docs/thinking) does not show a way to turn thinking off for these models. The proxy maps `disabled` to the lowest level and requests no summaries.

The proxy uses Claude Code's `max_tokens` as `max_output_tokens`, or 32,000 when `max_tokens` is absent or zero. It caps that value at 65,536 when upstream streaming is on, or the model's ceiling in the table when it is off. Unlisted models without a limits entry use the 65,536 cap in both modes and their requested thinking level is not clamped. For Carbon, [Google recommends](https://aistudio.google.com/docs/whats-new-gemini-4-carbon) a cap of at least 32,768 and longer HTTP timeouts for longer generations. That is tuning advice; the proxy does not raise the caller's cap.

## Requests and history

- The proxy translates text, system instructions, client-defined function tools and tool results. Tool choice supports `auto`, `any`, `none` or a named declared tool. `disable_parallel_tool_use` is not forwarded.
- A `system` or `developer` message anywhere in `messages`, which Claude Code sends for mid-conversation reminders, is sent as user input at the same position. The Interactions API has no system step, and the proxy keeps `system_instruction` for the top-level `system` field. Only the text of such a message is sent: `tool_addition` and `tool_removal` blocks, `clear_at` and a per-message `output_config` are dropped. If such a message arrives after a tool call and before its result, with no user text or media sent in between, its text is held until the results of all such calls have been sent, or until user text or media comes first; messages held together are sent as one user input. A Messages request with any other message role is rejected with HTTP 400 `invalid_request_error`.
- User messages and tool results accept inline base64 images. User messages also accept inline base64 PDF (`application/pdf`) or plain-text (`text/plain`) documents. The proxy rejects URL images in user messages and tool results, and URL documents in user messages, with HTTP 400 `invalid_request_error`. It ignores image and document blocks in assistant history. Non-empty data that is otherwise valid in shape but not valid base64 is sent as-is; a 400 from Google comes back as HTTP 400 `invalid_request_error` when Google reports invalid input.
- `/v1/messages/count_tokens` is a local estimate. It checks the model name and settings, but does not require an API key or call Google.

The proxy returns a `ccp:google-ai:v2:` envelope in a `signature_delta` within a `content_block_delta` event for streaming replies and in the thinking block's `signature` field for buffered replies. The envelope contains the upstream model ID and the original Gemini thought step, including its upstream signature. In later requests the proxy replays the original step, not the displayed thinking text. It drops thinking signatures it does not recognize as its own; malformed or oversized envelopes carrying its own prefix fail locally with HTTP 400 `invalid_request_error`.

If an earlier tool call has no preceding replayable thought in that turn, the proxy logs `google_ai_history_downgrade` with `reason: "missing_thought"` and `action: "send_as_is"`; it still sends the call. A missing tool result gets an error result placeholder. A result with no matching call is sent as user text. Both repairs are counted in `google_ai_history_repair`. See [Proxy log](#proxy-log) for the fields.

## Timeouts and retries

`googleAi.startTimeoutSecs` sets the time allowed to send the upstream request and reach its first step, including retries. The range is 30–900 seconds, default 300. If upstream streaming is off, the same deadline covers receipt of a successful upstream response body. While waiting for that body, the proxy sends no downstream events, not even a ping. Keep upstream streaming on unless you need the recovery option, especially for long responses.

For long generations, raise both the proxy start deadline and Claude Code's `API_TIMEOUT_MS` (milliseconds). The proxy can return HTTP 504 if its deadline expires first; if the client times out first, it may not see that error. After the first step, the proxy limits waiting for upstream SSE frames to 300 seconds. Complete comment frames reset this timer; time waiting for the downstream client to read does not count. When the client is streaming, the proxy sends a `ping` after 10 seconds without a downstream event. Pings do not extend the upstream idle limit.

The proxy makes up to four attempts: one initial request and up to three retries. Retries are only before the first accepted response step and only within the start deadline. Retryable failures are transport failures before headers, upstream HTTP 5xx, broken response reads, and stream `error` events with code `service_unavailable`, `api_error`, `deadline_exceeded`, or `gateway_timeout`. A retry sends the whole request again. Google can generate and bill more than once for a single Claude Code request.

The proxy never retries an upstream HTTP 429. It returns a `retry-after` header in whole seconds if Google supplies a usable delay: the upstream header (seconds or an HTTP date) takes precedence over a `google.rpc.RetryInfo` detail in a complete HTTP error body. A date or fractional detail is rounded up; delays over 86,400 seconds are ignored. A 429 may be a spend limit, not necessarily one; [Google's rate-limit documentation](https://aistudio.google.com/docs/rate-limits) lists a Tier 1 rolling limit of $10 over 10 minutes. The proxy adds:

> If this is the Gemini API spend cap (Tier 1: $10 per 10-minute window), wait for the spending window to clear before retrying.

## Errors

For a complete upstream HTTP error, a recognized body code can override the HTTP status, except for upstream HTTP 408, 409, 429 and 5xx. The proxy reads an HTTP error body until the earlier of the start deadline and the error-body timeout. If the body is incomplete, the proxy classifies the error using the received HTTP status. Before the first step, a stream `error` event maps by code alone. After the first step on a streaming client response, the proxy sends an Anthropic SSE `error` event with the mapped type instead of changing the HTTP status. If the proxy rejects an unsupported upstream wire element, it returns HTTP 502 `api_error`, or an SSE `error` with type `api_error` if the client stream has already started.

| Upstream status or code | Client HTTP status and Anthropic type |
| --- | --- |
| 400, 413; `invalid_request`, `parameter_unknown`, `out_of_range`, `failed_precondition`, `bad_request`, `payload_too_large`, `request_entity_too_large` | 400 `invalid_request_error` |
| `model_not_found` | 400 `invalid_request_error`, with a hint to check the ID after `google-ai/` |
| 401; `authentication`, `unauthorized` | 401 `authentication_error` |
| 402; `payment_required` | 403 `permission_error`, with a prepaid credits hint |
| 403; `permission_denied`, `forbidden` | 403 `permission_error` |
| 429; `rate_limit_exceeded`, `quota_exceeded`, `too_many_requests`, `RESOURCE_EXHAUSTED`, `resource_exhausted` | 429 `rate_limit_error` |
| Other HTTP 4xx except 408 and 409 | 400 `invalid_request_error` |
| HTTP 408, 409, 5xx, other unrecognized statuses, or an unrecognized stream error code | 502 `api_error` |

| Local failure | Client HTTP status and Anthropic type |
| --- | --- |
| Missing API key for generation | 401 `authentication_error` |
| Legacy or invalid settings (including a rejected base URL), invalid model ID, or invalid translated request | 400 `invalid_request_error` |
| Request body over 64 MiB | 413 `request_too_large` |
| Start deadline expires before an attempt can send, while waiting for headers, or while waiting for the first step or a successful buffered body | 504 `api_error`. If retry backoff would overrun the deadline or a retry cannot start in time, the proxy returns the previous error. A retry that starts but then times out can return 504. |

## Recovery settings

Leave these at their defaults unless you have a specific failure to diagnose. See [Configuration](/reference/configuration/#gemini-api) for their environment variable equivalents.

| Setting | What to change and when |
| --- | --- |
| `dropSchemaKeywords` | If Google names a rejected keyword in a tool schema, list just that keyword. Default: empty. If any keywords match, the proxy removes them and adds a `JSON Schema constraints removed for compatibility:` note to the tool description. The note lists paths and values, capped at 256 bytes per line and 2,048 bytes per tool excluding the heading. It counts omitted constraints when the total cap is reached and does not enforce the removed constraints. |
| `upstreamStreaming` | Set to `false` to diagnose an upstream SSE issue with buffered JSON; default `true`. This does not change whether Claude Code requested a stream. A successful reply cannot start downstream until its upstream body is complete. |
| `maxThoughtBytes` | Increase if a thought envelope exceeds the cap. Default 1 MiB; allowed range 1–8,388,608 bytes (8 MiB). The SSE frame cap is this value plus 64 KiB. The buffered response limit remains 16 MiB. |
| `unknownPolicy` | Default `fail`. Try `skip` only if an unsupported event or step is blocking a response and losing its content is acceptable. Unknown event, step and delta types can be skipped only if they carry no `signature` field, even nested. Both policies ignore extra keys in interaction, usage and annotation objects and may log them. Malformed known elements and unknown keys in strict structures still fail. For example, `step.delta.metadata` on a supported delta allows only `total_usage`. |

## Proxy log

`proxy.log` records all levels, including debug, as JSON lines without a debug switch. Gemini API records have `"service": "google-ai"`, the event name in `msg`, and request details in `fields`: `reqId` and, after model, settings and key checks, the upstream `model`. `CCP_LOG_STDERR=1` also mirrors debug lines to stderr when mirroring is not suppressed. `CCP_LOG_VERBOSE` controls string truncation, not which levels are recorded.

| Event | Level and additional fields |
| --- | --- |
| `google_ai_stream_failed` | Warn: `kind` describes the failure; `attempt` is the number of upstream attempts, or `0` if none was sent. |
| `google_ai_envelope_rejected` | Warn: `reason` identifies why the proxy rejected a replay envelope. |
| `google_ai_thinking_text_mismatch` | Debug: `count` of history blocks whose displayed text differed from the envelope's text. |
| `google_ai_foreign_thinking_dropped` | Debug: `count` of thinking blocks dropped because they did not have a replayable proxy signature, including redacted thinking blocks. |
| `google_ai_cross_model_thought` | Debug: `count` of valid thought envelopes replayed from a different upstream model. |
| `google_ai_history_downgrade` | Warn: `reason` and `action` indicate a tool call without a replayable thought. |
| `google_ai_history_repair` | Warn: `missing_tool_results` and `orphan_tool_results` count repaired history. |
| `google_ai_request_field_dropped` | Debug: `field` names a dropped request field. |
| `google_ai_unknown_metadata_key` | Debug: `name` identifies an unknown upstream metadata key. |
| `google_ai_unknown_skipped` | Warn: `element` identifies the category and `kind` the unrecognized label. |
| `google_ai_diagnostics_suppressed` | Debug: `attempt` and `count` report suppressed wire diagnostics. |
| `google_ai_terminal_snapshot_mismatch` | Warn: `index` identifies a differing, missing or invalid step in the final snapshot. |
| `google_ai_thought_large` | Debug: `bytes` is the size of a large thought envelope. |
| `google_ai_incomplete_tool_prefix` | Warn: `emitted_calls`, `dropped_open_steps`, `dropped_invalid_calls`, `dropped_completed_calls`, and `dropped_completed_text` describe the partial tool turn. |

## Traffic captures

With `CCP_TRAFFIC_LOG=1`, look in `<state root>/traffic/<session-or-no-session>/<sequence>-<provider>-<request-id>/`. The names below are filename suffixes: the writer adds a sequence prefix, and event files are under `events/`. Depending on the outcome and streaming mode, not every file is present.

| Capture suffix | Contents |
| --- | --- |
| `020-upstream-request.json` | Translated request JSON. |
| `021-upstream-request-metadata.json` | Method, URL, attempt number, and header names; `x-goog-api-key` is shown as `[redacted]`. |
| `030-upstream-response-headers.json` | Upstream status and selected headers. |
| `031-upstream-error-body.json` | Sanitized complete JSON error, or a `bytes` count and `complete` flag. A timed-out read records `bytes: 0` and `complete: false`; a complete non-JSON body records `complete: true`. |
| `032-upstream-response-body.json` | Buffered upstream JSON, when parseable. |
| `051-downstream-response.json` | Buffered Anthropic reply or error returned before streaming starts. |
| `032-upstream-response-body.sse` | Reconstructed upstream SSE from redacted frames, not raw wire bytes. |
| `033-upstream-response-capture.json` | Upstream capture counts and truncation details. |
| `040-upstream-event.json` | One retained upstream event per file, including the `[DONE]` sentinel when captured. |
| `050-downstream-event.json` | One retained downstream SSE event per file. |
| `061-google-ai-stream-summary.json` | Streaming client response summary: `completion.stop_reason`, `completion.usage`, `completion.attempts`, `completion.failure_kind` and capture counts. |
| `061-google-ai-buffered-summary.json` | The same summary fields when the client requests a buffered reply. |

In the files it writes, the Gemini API provider scrubs literal and once-percent-encoded matches for the key, its first 12 characters (or the whole key if shorter), and their ASCII-lowercase forms. For upstream payloads it replaces `signature` fields, `data` in inline media objects, and strings beginning `ccp:` with `[redacted]`. The shared capture writer replaces recognized proxy signature envelopes with length markers in downstream events. Matching is per frame: a key split across SSE frames is not reassembled. Double percent-encoding and a mix of bare and escaped percent signs in one occurrence are not covered. Redacting the first 12 characters can also remove unrelated text that contains them.

Before the provider runs, the shared writer records `010-anthropic-request.json` and `000-metadata.json` (filename suffixes). It redacts known headers, fields and proxy signature envelopes but does not search for the key's value. A key pasted into a prompt can remain in the incoming request capture. Keep credentials out of prompts and review the entire request directory before sharing it; captures can contain prompts and tool content.

## First-use check

Start the proxy with capture enabled:

```sh
CCP_TRAFFIC_LOG=1 claude-code-proxy serve
```

In another terminal, start Claude Code for the three checks:

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:18765 \
ANTHROPIC_AUTH_TOKEN=unused \
  claude --model google-ai/gemini-4-hydrogen
```

Keep upstream streaming enabled for this check and disable traffic capture after diagnosis. Continue in the same conversation for the follow-ups: the proxy replays history supplied by the client, not a previous Interaction ID.

| Turn | What to check | If it differs |
| --- | --- | --- |
| Plain text without tools | The upstream request has `store: false` and `stream: true`. The request metadata shows `/v1beta/interactions` with no key in the URL when using the default base URL and API version. Downstream, `message_start.message.model` matches the request. A text reply with upstream status `completed` ends with a `message_delta` carrying `end_turn` and usage, then `message_stop`. If the status is `incomplete`, the stop reason for text is `max_tokens` instead. The stream summary records the stop reason and usage. | For HTTP 400, check the error message for input or configuration problems. If HTTP 502 or an SSE `error` reports an unsupported upstream element, see [Recovery settings](#recovery-settings) before trying `unknownPolicy: "skip"`. |
| Tool call and result | Downstream, a `tool_use` block retains the upstream `function_call` ID and the stop reason is `tool_use`. In the next upstream request, check for the replayed `thought` (if present), then `function_call` and its `function_result`. | Check the tool name against its declaration. If the upstream error names a schema keyword, add that keyword to `dropSchemaKeywords`. |
| Thinking turn, then a follow-up | When the reply includes thinking, check `signature_delta` in the downstream capture: the signature value is redacted. The next upstream request includes the original `thought` step with its signature redacted in the capture. A tool call with replayable thinking should not by itself trigger `google_ai_history_downgrade`. | Keep the same model across turns and inspect the previous response for a thinking block. Check `google_ai_envelope_rejected` for an invalid envelope, or increase `maxThoughtBytes` if it was too large. |

## Privacy and limitations

- The proxy always sends `store: false`. [Google documents this setting](https://aistudio.google.com/docs/interactions-overview) as opting out of storing the Interaction object. How Google processes requests, monitors for abuse and uses free-tier data is governed by [Google's terms](https://aistudio.google.com/docs/terms), not by this setting.
- The provider is implemented against [Google's public Interactions documentation](https://aistudio.google.com/docs/interactions-overview). Repository HTTP tests exercise the contract against a local upstream, not the live Gemini API.
