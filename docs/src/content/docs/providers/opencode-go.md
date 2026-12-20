---
title: OpenCode Go
description: Configure an OpenCode Go API key, model routing, streaming, tools, and provider overrides.
---

OpenCode Go uses the API at `https://opencode.ai/zen/go/v1`. Its catalog spans
OpenAI-compatible chat completions, Anthropic-compatible messages, and OpenAI
Responses; the proxy selects the wire protocol for each registered model. Each
mapping is the model's `recommended_api` in OpenCode Go's
[models endpoint](https://opencode.ai/inference/go/v1/models).

## Account and authentication

Subscribe to OpenCode Go, copy your API key, and provide it to the proxy:

```sh
export OPENCODE_API_KEY=YOUR_OPENCODE_GO_API_KEY
claude-code-proxy serve
```

`CCP_OPENCODE_API_KEY` takes precedence over `OPENCODE_API_KEY`. The
`opencode.apiKey` configuration key is also supported. The proxy does not
implement an OpenCode login flow.

## Models

Run `claude-code-proxy models` for the statically registered catalog. Every
registered model has a provider-qualified form. Bare IDs are also accepted when
they do not belong to another provider:

```sh
ANTHROPIC_MODEL=opencode-go/glm-5.4 \
ANTHROPIC_SMALL_FAST_MODEL=opencode-go/glm-5.4 \
  claude --model opencode-go/glm-5.4
```

The bare IDs `gpt-6-luna`, `gpt-5.6-luna`, `grok-4.7`, `kimi-k3.1-pro`, and
`muse-ember-1.1` remain owned by the existing Codex, Grok, Kimi, or Muse
providers. Prefix those IDs with `opencode-go/` to select the OpenCode Go
version. `claude-haiku-5-5`, `kimi-k3.1-pro-fast`, and `kimi-k3` are likewise
only available with the prefix, so a Claude-style or Kimi name never routes to
OpenCode Go implicitly, and a configuration that used `kimi-k3` with Kimi does
not move to OpenCode Go after Kimi Code retires that model.

## Tools and streaming

Claude function definitions, tool choices, tool calls, and tool results are
translated for chat-completions models. Tool-call argument fragments are
streamed incrementally and reassembled into Anthropic `tool_use` blocks.
Upstream tool behavior remains model-dependent.

Models served through the Anthropic-compatible endpoint retain their native
messages stream. Responses-backed models are translated to the same Anthropic
event stream as other providers. The proxy handles `/v1/messages/count_tokens`
locally and does not send that request to OpenCode Go.

## Configuration

- `CCP_OPENCODE_API_KEY`, `OPENCODE_API_KEY`, or `opencode.apiKey` supplies the key.
- `CCP_OPENCODE_BASE_URL` or `opencode.baseUrl` changes the API base URL.

The proxy registers the text models of `/models`; its decision models
(`jev-1.16`, `jev-1.14`, `gemini-decision-2`, `gemini-decision-1`,
`gpt-6-luna-decision`), embedding models,
and `gemini-4-argon` (served on Gemini's own APIs) are not registered.
Unknown IDs are rejected locally. Access or usage-limit
errors for registered models are surfaced from OpenCode.
