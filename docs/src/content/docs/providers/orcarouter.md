---
title: OrcaRouter
description: Run Claude Code on OrcaRouter models and routers with an OrcaRouter API key or OAuth login through OrcaRouter's Anthropic-compatible Messages API.
---

OrcaRouter serves a first-class Anthropic-compatible `POST /v1/messages` at `https://api.orcarouter.ai`. Every chat model in OrcaRouter's catalog — Anthropic, OpenAI, Google Gemini, DeepSeek, Grok, Qwen, Kimi, MiniMax, Z.ai GLM, Amazon, Meta, `-free` models, and built-in or custom routers — is reachable through that surface without client-side protocol translation. OrcaRouter translates `thinking`, `output_config.effort`, tools, vision, and streaming for non-Anthropic upstreams on its side.

## Set up credentials

You can either configure an API key or sign in with OAuth. The proxy checks sources in this order:

1. `CCP_ORCAROUTER_API_KEY`
2. `ORCAROUTER_API_KEY`
3. `orcarouter.apiKey` in `config.json`
4. A key minted via `claude-code-proxy orcarouter auth login` or `device` and stored in `<configuration-root>/orcarouter/auth.json`

### Option A: API key

Create a key (`sk-orca-...`) in the [OrcaRouter console](https://www.orcarouter.ai/console/token):

```sh
export CCP_ORCAROUTER_API_KEY=sk-orca-...
claude-code-proxy serve
```

### Option B: Browser PKCE or device sign-in

```sh
claude-code-proxy orcarouter auth login
```

On a headless or SSH machine, use the device authorization grant instead:

```sh
claude-code-proxy orcarouter auth device
```

Both flows mint an `api`-scoped key at `https://www.orcarouter.ai` and save it to `<configuration-root>/orcarouter/auth.json` with restrictive permissions.

Check the active credential source without contacting OrcaRouter:

```sh
claude-code-proxy orcarouter auth status
```

`auth status` exits with status 0 when a key or stored login is configured, 1 when unauthenticated, and 2 when settings or `auth.json` are invalid or the provider is turned off.

`claude-code-proxy orcarouter auth logout` deletes `<configuration-root>/orcarouter/auth.json` locally. Minted keys remain active under Authorized Apps in the OrcaRouter console until revoked there, and any key set in the environment or `config.json` stays active until unset.

### Without a key

The provider is enabled by default, even without credentials. Until an API key or stored login is present, the proxy sends nothing to OrcaRouter: `claude-code-proxy models` prints `orcarouter: (no models)`, `GET /v1/models` lists no OrcaRouter models, and `POST /v1/messages` answers HTTP 401 `authentication_error`. Token counting still works locally. To turn the provider off completely, set `CCP_ORCAROUTER_ENABLED=0` or `"orcarouter": {"enabled": false}` in `config.json`.

## Models and routers

Every OrcaRouter model in `claude-code-proxy` uses the `orcarouter/` prefix so names never collide with `codex`, `kimi`, `grok`, `muse`, `opencode`, or `vertex`:

| Proxy model ID | Upstream `model` sent to OrcaRouter | Notes |
| --- | --- | --- |
| `orcarouter/auto`, `orcarouter/free`, `orcarouter/fusion`, `orcarouter/fusion-flash`, `orcarouter/fusion-mini`, `orcarouter/pod` | `orcarouter/<slug>` | Built-in OrcaRouter routers keep their single `orcarouter/` prefix. |
| `orcarouter/orcarouter/<custom-router>` | `orcarouter/<custom-router>` | Custom workspace named routers. |
| `orcarouter/anthropic/claude-opus-5` | `anthropic/claude-opus-5` | Vendor-prefixed catalog model. |
| `orcarouter/openai/gpt-5` | `openai/gpt-5` | OpenAI model via OrcaRouter. |
| `orcarouter/deepseek/deepseek-v4-flash-free` | `deepseek/deepseek-v4-flash-free` | Free-tier model. |
| `orcarouter/gpt-5.6-luna` | `gpt-5.6-luna` | Bare catalog ID, kept distinct from `codex`. |

A trailing `[1m]` hint is stripped before forwarding, and any `orcarouter/<name>` ID routes to OrcaRouter whether or not it appears in the cached catalog.

`claude-code-proxy models` and `GET /v1/models` read `GET /v1/models` from OrcaRouter with the active key, keeping chat/Messages-capable entries (`supported_endpoint_types` absent, empty, or containing `anthropic`, `openai`, or `openai-response`, excluding image-only, video-only, embedding, and System One models).

- The proxy server caches a successful listing for 300 seconds and a failed read for 30 seconds, invalidating immediately if the active key changes.
- On refresh failure after an earlier read succeeded, `GET /v1/models` keeps the earlier list and logs a warning.

## Configure Claude Code

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:18765 ANTHROPIC_AUTH_TOKEN=unused
export ANTHROPIC_MODEL=orcarouter/anthropic/claude-opus-5
export ANTHROPIC_SMALL_FAST_MODEL=orcarouter/auto
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
claude
```

When Claude Code sends `x-claude-code-session-id`, the proxy forwards it as `X-OrcaRouter-Session-Id` so OrcaRouter routers keep the conversation pinned to the same model and warm prompt cache across turns (and group steps in OrcaRouter Insights Sessions). When OrcaRouter returns `X-Orca-Fallback-Model` or `X-Orca-Resolved-Model`, the proxy updates the resolved model shown in the monitor TUI and OpenAI-compatible responses.

## OpenAI-compatible routes

When `CCP_CODEX_RESPONSES_API=1` enables `/v1/chat/completions` and `/v1/responses`, `orcarouter/*` models are also served through the shared `generate_anthropic_stream` path.

## Configuration

| Environment | Config key | Default | Purpose |
| --- | --- | --- | --- |
| `CCP_ORCAROUTER_ENABLED` | `orcarouter.enabled` | `true` | `0`, `false`, `no`, or `off` turns the provider off; `1`, `true`, `yes`, or `on` turns it on. |
| `CCP_ORCAROUTER_API_KEY`, then `ORCAROUTER_API_KEY` | `orcarouter.apiKey` | unset | Key sent as `Authorization: Bearer`. Falls back to `<configuration-root>/orcarouter/auth.json`. |
| `CCP_ORCAROUTER_BASE_URL` | `orcarouter.baseUrl` | `https://api.orcarouter.ai` | API origin (scheme, host, optional port; no `/v1` path, `https` unless loopback). |
| `CCP_ORCAROUTER_OAUTH_HOST` | `orcarouter.oauthHost` | `https://www.orcarouter.ai` | OAuth origin used by `orcarouter auth login` and `device`. |

## Errors and traffic captures

- Upstream HTTP statuses and known Anthropic error types are preserved; OpenAI-shaped and string error bodies are mapped to Anthropic error envelopes.
- `401` adds a hint naming the active credential source and `orcarouter auth login`; `404` and `503` (`model_not_found`) add a hint naming the requested model and `claude-code-proxy models`.
- Short plain `Retry-After` headers (and `error.metadata.retry_after_seconds` on `429`) are passed through. Redirects fail with HTTP `502` so the API key is never sent to another host.
- Streams end at `message_stop`; broken or idle streams (300s) emit an `error` event with `OrcaRouter Messages stream is invalid` and record the failure in the monitor.
- With `CCP_TRAFFIC_LOG=1`, the provider scrubs the active API key from `020-upstream-request`, `032-upstream-response-body`, `040-upstream-event`, `050-downstream-event`, `051-downstream-response`, and stream summary/error files.
