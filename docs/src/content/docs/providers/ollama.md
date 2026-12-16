---
title: Ollama Cloud
description: Run Claude Code on Ollama Cloud models with an Ollama API key, through Ollama's Anthropic-compatible Messages API.
---

Ollama Cloud serves an Anthropic-compatible `POST /v1/messages` at `https://ollama.com`. The proxy sends Claude Code's requests there with your Ollama API key and does not translate them: the request body keeps the top-level fields and the message contents Claude Code sent, apart from the model name, a `max_tokens` that is missing, `null` or 0, and a missing `stream`, and a successful response comes back with its bytes unchanged. A key on a message object other than `role` and `content` is not forwarded; Claude Code 2.1.337 sends none. Model names are `ollama/<name>`, and the list is read live from Ollama. This provider is documented and tested for the hosted service only, not against an Ollama server on this machine.

## Set up the API key

Create a key on Ollama's [API keys page](https://ollama.com/settings/keys) while signed in to your Ollama account. [Ollama's documentation](https://docs.ollama.com/api/authentication) says keys do not expire and are revoked on the same page.

The proxy takes the first key it finds in this order:

1. `CCP_OLLAMA_API_KEY`
2. `OLLAMA_API_KEY`, the variable Ollama's own documentation uses
3. `ollama.apiKey` in `config.json`

A value of only whitespace counts as unset, and the next source is read. The selected key must contain only printable ASCII characters valid in an HTTP header; otherwise the proxy reports the setting it came from as invalid rather than falling back to the next source. The key is sent as `Authorization: Bearer`, never as `x-api-key`, and only to the configured base URL.

```sh
export CCP_OLLAMA_API_KEY=YOUR_OLLAMA_API_KEY
claude-code-proxy serve
```

Check the local settings without contacting Ollama:

```sh
claude-code-proxy ollama auth status
```

`auth status` prints whether a key is configured, the setting it came from and the base URL, and never prints the key. It exits with status 0 when a key is configured, and with status 2 when no key is set or a setting is invalid. `auth login` and `auth device` print how to configure the key and exit with status 2. `auth logout` deletes nothing: it prints how to stop using the key (unset both key variables and remove `ollama.apiKey`, or turn the provider off) and exits with status 1. While the provider is turned off, every `ollama auth` command prints that it is off and exits with status 2.

### Without a key

The provider is on by default, even without a key. Until a key is set, the proxy sends no request to Ollama: `claude-code-proxy models` prints `ollama: (no models)`, `GET /v1/models` lists no Ollama models and logs no warning, and a request for an `ollama/<name>` model is answered with HTTP 401 `authentication_error` and this message:

```text
Ollama Cloud API key is not configured. Set CCP_OLLAMA_API_KEY or OLLAMA_API_KEY, or ollama.apiKey in config.json to a key created at https://ollama.com/settings/keys
```

Token counting still works, because it never calls Ollama.

### An exported `OLLAMA_API_KEY` is used

If you export `OLLAMA_API_KEY` for other tools, the proxy finds it too and uses it as the Ollama Cloud key. `claude-code-proxy models` and `GET /v1/models` then read `https://ollama.com/api/tags` with that key, within the cache described under [Models](#models), and `claude-code-proxy serve` without the monitor screen reads it once when it starts. `claude-code-proxy ollama auth status` names the setting that supplies the key, here `Source: OLLAMA_API_KEY`, without contacting Ollama. To keep the proxy away from Ollama Cloud, set `CCP_OLLAMA_ENABLED=0` or `"ollama": {"enabled": false}` in `config.json`.

## Models

Every Ollama Cloud model is named `ollama/<name>`, where `<name>` is the name Ollama uses, including any tag: `ollama/glm-5.3-flash`, `ollama/gemma4:31b`. The `ollama/` prefix is what selects this provider. The proxy removes the prefix and a trailing `[1m]` and sends the rest as the upstream model. A request for `ollama/` with nothing after it is answered with HTTP 400 `invalid_request_error`, whether or not a key is set.

The prefix is required because several Ollama Cloud names are also names of other providers in this proxy: `glm-5.3-flash` and `kimi-k2.7-code` are OpenCode Go models, and `kimi-k3.1-pro` is a Kimi model. A name without the prefix keeps its existing provider, so `glm-5.3-flash` on its own goes to OpenCode Go, not to Ollama Cloud. Every name that starts with `ollama/` routes to Ollama Cloud, listed or not; a name Ollama does not serve comes back as Ollama's 404.

```sh
claude-code-proxy models
```

`claude-code-proxy models` and the proxy's `GET /v1/models` read Ollama's `GET /api/tags` with the key. Models whose capabilities do not include `completion` are left out, because they cannot answer a Messages request; entries without a capabilities list are kept. Ollama retires cloud models often (see [Ollama's model lifecycle page](https://docs.ollama.com/cloud/model-lifecycle)), which is why the proxy keeps no list of its own.

- The proxy server keeps a list it read for 300 seconds, and after a failed read it does not try again for 30 seconds, so a client that lists models repeatedly during an outage does not wait on Ollama each time. Each read waits at most 3 seconds, and a list larger than 1 MiB counts as a failed read.
- `claude-code-proxy models` runs in a new process, so it always reads the list. When the read fails, it prints `ollama: (no models: <reason>)`; the reason says what failed, and for HTTP 401 or 403 names the setting that supplied the key.
- When a read in the proxy server fails after an earlier one succeeded, `GET /v1/models` keeps listing the earlier models and the server logs the reason as a warning, because a failed listing does not mean the models are unavailable. When no read has succeeded yet, `GET /v1/models` lists no Ollama models and the server logs the reason.

Claude Code's `/model` picker only shows gateway models whose IDs begin with `claude` or `anthropic`, so select an Ollama model with `--model`, `/model <id>`, or the environment.

## Configure Claude Code

Claude Code sends background work, its Haiku, Sonnet and Opus tiers, and subagents to separate models. Point all of them at Ollama models; otherwise those requests use Anthropic-style aliases, which follow `aliasProvider` (Codex by default):

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:18765 ANTHROPIC_AUTH_TOKEN=unused
export ANTHROPIC_MODEL=ollama/glm-5.3-flash ANTHROPIC_SMALL_FAST_MODEL=ollama/glm-5.3-flash
export ANTHROPIC_DEFAULT_HAIKU_MODEL=ollama/glm-5.3-flash ANTHROPIC_DEFAULT_SONNET_MODEL=ollama/glm-5.3-flash
export ANTHROPIC_DEFAULT_OPUS_MODEL=ollama/glm-5.3-flash CLAUDE_CODE_SUBAGENT_MODEL=ollama/glm-5.3-flash
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
claude
```

Explicit model overrides, including a configured `autoReviewModel`, still use their selected provider. Choose a model whose `/api/tags` capabilities include `tools`; Claude Code depends on tool calls.

### Context length

Claude Code does not know the context window of an Ollama model. Claude Code 2.1.337 printed a notice that it does not recognize `ollama/glm-5.3-flash` and assumes a window of one million tokens. Look up the model's real limit with Ollama's `/api/show`:

```sh
curl https://ollama.com/api/show -d '{"model":"gemma4:31b"}'
```

This request goes to Ollama itself, so the model name has no `ollama/` prefix. The limit is the `context_length` entry in `model_info`, named after the model family: for `gemma4:31b` it was `"gemma4.context_length": 262144` when this page was written. Set Claude Code's compaction window to that value or lower, so Claude Code compacts the conversation before Ollama rejects it:

```sh
export CLAUDE_CODE_AUTO_COMPACT_WINDOW=262144
```

The same response lists the model's `thinking.values`. See [Compaction settings](/using/configure-claude-code/#compaction-settings).

## Connecting directly, and what the proxy changes

Ollama documents [connecting Claude Code to Ollama Cloud directly](https://docs.ollama.com/integrations/claude-code), without this proxy:

```sh
ANTHROPIC_BASE_URL=https://ollama.com \
ANTHROPIC_AUTH_TOKEN="$OLLAMA_API_KEY" \
ANTHROPIC_API_KEY="" \
  claude --model glm-5.3-flash
```

That command names the model without the prefix because Claude Code talks to Ollama directly. Through the proxy the same model is `ollama/glm-5.3-flash`.

Going through the proxy adds switching between Ollama Cloud and the other providers by model name, in the same Claude Code session; the [monitor](/using/monitor-tui/) with each request's status, model and token counts; [traffic captures](#traffic-captures) with the key removed; and an answer to Claude Code's token-count requests. It also changes the following. Where the table says "Measured", the result comes from requests sent straight to Ollama Cloud on 2026-12-05, with the request Claude Code 2.1.337 sends and the model this proxy names `ollama/glm-5.3-flash`.

| Difference from connecting directly | Reason |
| --- | --- |
| Model names carry the `ollama/` prefix. | Several Ollama Cloud names are also names of other providers in this proxy. |
| Claude Code's request headers are not forwarded. The proxy sets the key, `anthropic-version: 2023-06-01`, `content-type: application/json` and, for a stream, `accept: text/event-stream`; `anthropic-beta` is not sent. | Ollama does not document `anthropic-beta`. Measured: Ollama answered Claude Code's recorded request the same way with and without the header. |
| A query string on Claude Code's request, such as `?beta=true`, is not sent upstream. | The proxy always posts to `<base URL>/v1/messages`. Measured: the results did not differ with and without `?beta=true`. |
| The key is sent only as `Authorization: Bearer`. | This is the header Ollama documents. |
| A request whose `max_tokens` is missing, `null` or 0 gets `max_tokens: 32000`, and a request without `stream` is sent with `"stream": false`. | The Anthropic Messages API requires `max_tokens`, and `false` is its default for `stream`. |
| Nothing Ollama sends after the chunk that holds `message_stop` reaches Claude Code. | The proxy ends the response at `message_stop`. Measured: Ollama sent nothing after `message_stop`. |
| An `error` event from Ollama that arrives before `message_stop` reaches Claude Code as the fixed message `Ollama Cloud Messages stream is invalid`. If the event arrived split across chunks, its first part has already been passed on. | This is how the proxy's Messages passthrough reports a failed stream. The upstream event is kept in the traffic capture. Events after `message_stop` are neither inspected nor captured, and later chunks are not read. The chunk that carries `message_stop` is still decoded as a whole, so an event after `message_stop` in that chunk that is not valid UTF-8, or a frame there larger than 1 MiB, still fails the stream. |
| A stream that ends without `message_stop` gets an `error` event. If it stopped in the middle of an event, a blank line closes that partial event first. | A cut stream is reported as a failure, not as a complete answer, and the `error` event stays readable as a separate event. |
| A successful status with a body of `"type": "error"` becomes the matching error status, whether or not a stream was requested. | Anthropic clients decide on the HTTP status. |
| `POST /v1/messages/count_tokens` is answered by the proxy. | Ollama has no such endpoint; a direct request gets 404. |
| Error bodies are rebuilt by the proxy. | The status stays the same, and so does the error type when Ollama's body names an Anthropic error type. A 401 message gains the setting that supplied the key and the page that creates keys, and a 404 message gains the requested model name and a pointer to `claude-code-proxy models`. A `retry-after` header from Ollama is passed on with an error the proxy makes from Ollama's answer (an error status, the 502 that answers a redirect, or an error body inside a successful answer) when it is a short plain value that does not contain the key: at most 64 characters of ASCII letters, digits, spaces, commas and colons, which covers a number of seconds and the usual HTTP date. Any other value is dropped. Errors the proxy raises itself, such as a successful answer of the wrong kind, a failed read or a timeout, carry no `retry-after`. |
| A redirect becomes HTTP 502. A successful stream answering a request without streaming becomes HTTP 502. A successful answer that is not a stream, to a request with streaming, is read whole: an Anthropic error object becomes that error's status, as for any successful answer with a body of `"type": "error"`, any other body becomes HTTP 502, and silence for 300 seconds while it is read becomes HTTP 504. No response headers within 300 seconds become HTTP 504. | The key is not resent to another host, Claude Code never receives a body it cannot parse, and a stalled request does not hang. |

## Limits

The measurements in this section come from the same requests sent straight to Ollama Cloud on 2026-12-05.

- **What Ollama does not support.** [Ollama's compatibility page](https://docs.ollama.com/api/anthropic-compatibility) lists `tool_choice`, `metadata`, prompt caching (`cache_control`), PDF documents, URL images, citations, message batches and token counting as unsupported, and `budget_tokens` as accepted but not enforced. Measured: Ollama answered with HTTP 200 when `tool_choice`, `metadata`, `cache_control`, `context_management`, `output_config`, adaptive thinking or a tool with `defer_loading` was added, and the recorded Claude Code 2.1.337 request, sent with only the model name changed, was answered with a tool call. A 200 means the field was not rejected, not that it took effect. The proxy forwards these fields unchanged.
- **Web search.** Ollama says hosted web search is not fully supported. Measured: Ollama accepted Anthropic's `web_search_20250305` server tool definition, but the input token count was the same as without it, so the model was not offered the tool. The proxy does not map Claude Code's web search to Ollama's own web search API.
- **Thinking across providers.** Measured: Ollama returns thinking blocks without a signature (no `signature` field and no `signature_delta` event), and it accepted thinking blocks in history with a missing, empty or foreign signature, ignoring the signature. The proxy passes Ollama's thinking blocks into Claude Code's history unchanged. If you switch a conversation to another provider, that provider receives unsigned thinking blocks. Vertex AI's Claude route and the Gemini API provider drop thinking blocks that carry no signature of their own, so after a switch to either of them the reasoning from Ollama turns is not carried over.
- **Token counts.** Ollama calls its token counts approximations, and the monitor's input count is approximate too. In measured streams, `message_start` carried an estimate of the input tokens, and `message_delta` carried the final count, `cache_read_input_tokens` and the output tokens. For a stream the monitor keeps the larger of the input counts it sees when the two events arrive in separate network chunks, and the final count when they arrive in the same chunk. Ollama caches the prompt prefix on its own, without `cache_control`, and the final count then leaves out the cached tokens. Measured with Claude Code's recorded request: `message_start` reported 12,014 input tokens each time; `message_delta` reported 11,538 on the first request and 146 plus 11,392 read from the cache on three repeats. For such a stream the monitor shows the estimate, which includes the cached tokens, when the two events arrive in separate chunks, and the final count, which leaves them out, when they arrive in the same chunk. The output count comes from `message_delta`. A response without streaming carries only the final counts, and the monitor shows those. `POST /v1/messages/count_tokens` is answered with the proxy's own estimate; it needs no key and does not call Ollama.
- **Streams.** Measured: no `ping` events, LF line endings, and nothing after `message_stop`, with the body ending about 0.1 seconds after it. The proxy waits up to 300 seconds between chunks before it ends a stream with an `error` event.
- **OpenAI-compatible routes.** When `CCP_CODEX_RESPONSES_API` turns on `/v1/chat/completions` and `/v1/responses`, they answer `ollama/` models with HTTP 501. Use Anthropic Messages.
- **Local Ollama.** The provider is not documented or tested against an Ollama server on this machine. A loopback base URL is accepted, as described under [Configuration](#configuration), but only Ollama Cloud has been checked. The proxy does not read `OLLAMA_HOST`.
- **Not measured:** the status Ollama returns when a usage limit or balance is exhausted, `error` events inside a stream, PDF documents, URL images, citations, and models other than `ollama/glm-5.3-flash`. The measurements on this page were taken by sending requests straight to Ollama Cloud, not through the proxy; the repository's tests exercise the proxy against a local stand-in for Ollama.

## Configuration

| Environment | Config key | Default | Purpose |
| --- | --- | --- | --- |
| `CCP_OLLAMA_ENABLED` | `ollama.enabled` | `true` | `0`, `false`, `no`, or `off` turns the provider off; it is then neither listed nor routed, and `ollama/` names are unknown models. |
| `CCP_OLLAMA_API_KEY`, then `OLLAMA_API_KEY` | `ollama.apiKey` | unset | Key sent as `Authorization: Bearer`. |
| `CCP_OLLAMA_BASE_URL` | `ollama.baseUrl` | `https://ollama.com` | Ollama Cloud. |

The base URL receives the key, so it must use `https`, or plain `http` only for a loopback host, and must be a scheme, a host and an optional port, without a user name, a password, a path (not `https://ollama.com/v1`), a query or a fragment. An invalid value does not hide the provider: `claude-code-proxy models`, `ollama auth status` and every Ollama request report the setting by name, and no request reaches Ollama. For a loopback base URL the proxy does not use the [outbound proxy](/reference/configuration/#outbound-proxies) variables. See [Configuration](/reference/configuration/#ollama-cloud).

## Errors

- **400 `invalid_request_error`, `Ollama Cloud models are named ollama/<model name>, not 'ollama/'`**: the model name has nothing after the prefix.
- **401 `authentication_error`**: no key is configured, or Ollama rejected the key. Without a key the message is the one under [Without a key](#without-a-key). When Ollama rejects the key, the message is Ollama's own text followed by `Check the API key in <setting>, or create one at https://ollama.com/settings/keys`, where `<setting>` is the setting that supplied the key. Check with `claude-code-proxy ollama auth status`.
- **404 `not_found_error`**: Ollama does not serve that model name. The message is Ollama's own text followed by ``Ollama Cloud did not find the model of ollama/<name>; run `claude-code-proxy models` to list the models it serves``; pick a name from that list. Ollama's own text can suggest a name without the `ollama/` prefix (measured: `Try glm-5.3-flash:cloud.`); through the proxy, every Ollama name carries the prefix.
- **Any error status whose body has no readable message**: when Ollama's error body is not JSON with a message, is larger than 64 KiB, breaks off, or does not arrive within 10 seconds, the message is `Ollama Cloud answered HTTP <status>` in place of Ollama's text, followed by the same hint for 401 and 404.
- **429 `rate_limit_error`**: Ollama's usage limits. A `retry-after` header from Ollama is passed on when it is a short plain value that does not contain the key (at most 64 characters of ASCII letters, digits, spaces, commas and colons, which covers a number of seconds and the usual HTTP date), as it is with every error the proxy makes from Ollama's answer. Ollama does not document the status for an exhausted usage limit or balance; whatever status Ollama returns is kept, with the error type derived from it.
- **An error about the context length in a long conversation**: the conversation has outgrown the model's context window. Set `CLAUDE_CODE_AUTO_COMPACT_WINDOW` as in [Context length](#context-length).
- **500 `api_error`, `Invalid Ollama Cloud setting <setting>: <reason>`**: a setting is invalid; fix the named setting. Token counting answers the same way.
- **502 `api_error`**: Ollama could not be reached, answered with a redirect, or sent a successful response the proxy does not pass on: a stream to a request without streaming; a body that is not a stream to a request with streaming, unless it is an Anthropic error object, which keeps that error's status; without streaming, a body that is not JSON; or a body that is not a stream and is larger than 16 MiB or broke off while the proxy read it.
- **504 `api_error`**: Ollama sent no response headers within 300 seconds, or sent nothing for 300 seconds while the proxy read a body that is not a stream, whether or not a stream was requested.
- **A stream that ends with `Ollama Cloud Messages stream is invalid`**: the stream failed after it started, for example because Ollama sent an `error` event before `message_stop`, the connection dropped, or no data arrived for 300 seconds. The message is the same whatever the cause. The monitor records the request as failed; the cause is in the [traffic capture](#traffic-captures).

## Traffic captures

With `CCP_TRAFFIC_LOG=1`, a streamed Ollama request's capture directory holds `020-upstream-request` (URL, headers other than `authorization`, and body), `032-upstream-response-body.sse` (rebuilt from the parsed events, not the raw bytes), the `040-upstream-event` and `050-downstream-event` files, and `061-ollama-messages-stream-summary`. A failed stream adds `060-ollama-messages-stream-error`, whose `kind` names the failure; the upstream `error` event, if Ollama sent one before `message_stop`, is among the `040-upstream-event` files. A non-streamed request has `032-upstream-response-body` and `051-downstream-response` instead of the event files. The provider removes the key from the files it writes. `000-metadata` and `010-anthropic-request` are written before the provider runs; they redact known headers and fields but are not searched for the key's value, so a key pasted into a prompt can remain there. If Ollama ever wrote the key into a successful answer, Claude Code would receive it unchanged, and when Claude Code sends that answer back as conversation history, the key is written to `010-anthropic-request` of the next request. Captures hold prompts and tool content, so review the whole directory before sharing it. See [Focused traffic capture](/using/troubleshooting/#focused-traffic-capture).

## For contributors

Run the test suite without the key variables and with an empty configuration directory:

```sh
env -u OLLAMA_API_KEY -u CCP_OLLAMA_API_KEY CCP_CONFIG_DIR="$(mktemp -d)" cargo test --all
```

Some in-process tests list models through the default registry, which takes the key from those variables or from `ollama.apiKey` in `config.json`. With a key, they read `https://ollama.com/api/tags` with it. The Ollama tests themselves use a local stand-in for Ollama and never contact `ollama.com`.
