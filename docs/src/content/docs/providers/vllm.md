---
title: vLLM
description: List and call the models a vLLM server serves, directly or through a gateway such as LiteLLM, over its Anthropic-compatible Messages API.
---

vLLM's OpenAI-compatible server also serves Anthropic's Messages API,
`POST /v1/messages` and `POST /v1/messages/count_tokens`. The proxy sends
Claude Code's requests there unchanged, including streaming, tool use and
thinking, so nothing is translated. A gateway in front of vLLM that serves the
same routes, such as a LiteLLM proxy, works the same way.

The provider is off until it is given a server, because vLLM has no fixed
address to look for.

## Point the proxy at the server

Start vLLM with a tool-call parser, and a reasoning parser for a model that
thinks, so tool use and thinking reach Claude Code:

```sh
vllm serve Qwen/Qwen3-32B --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3
```

Then give the proxy the server's address:

```sh
export CCP_VLLM_BASE_URL=http://127.0.0.1:8000
claude-code-proxy serve
```

When the server was started with `--api-key`, or the gateway asks for a key,
give the proxy the same key:

```sh
export CCP_VLLM_API_KEY=YOUR_KEY
```

The proxy also reads `VLLM_API_KEY`, the variable vLLM's documentation uses
for that key.
`CCP_VLLM_ENABLED=1` turns the provider on with the default address,
`http://127.0.0.1:8000`.

## Models

Every model is named `vllm/<served model name>`, where the name is the one
`GET /v1/models` shows: the model path, or the `--served-model-name` the
server was started with. The name keeps its case and any `/` in it:

```sh
claude-code-proxy models
```

```text
vllm: vllm/Qwen/Qwen3-32B
```

The list is read from the server each time `claude-code-proxy models` runs and
each time a client calls the proxy's `GET /v1/models`, so a server restarted
with another model shows up without restarting the proxy. A gateway lists
every model it routes, embedding models included; only chat models can answer
a Messages request.

Every name that starts with `vllm/` routes to vLLM, listed or not. The name
without the prefix is what the server receives. Claude Code's `/model` picker
only shows gateway models whose IDs begin with `claude` or `anthropic`, so
select a vLLM model with `--model` or the environment:

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:18765 ANTHROPIC_AUTH_TOKEN=unused
export ANTHROPIC_MODEL=vllm/Qwen/Qwen3-32B
export ANTHROPIC_SMALL_FAST_MODEL=vllm/Qwen/Qwen3-32B
claude
```

## Context length

vLLM serves a model with the context length it was started with
(`--max-model-len`). Claude Code's system prompt and tool definitions take
tens of thousands of tokens, so start the server with a length that leaves
room for the conversation.

## Token counting

The proxy sends `count_tokens` requests to the server. vLLM counts with the
model's own tokenizer; a gateway answers with whatever count it makes, and
LiteLLM answers with its own estimate. A server without that route, such as a
vLLM release from before the Anthropic API, answers 404; the proxy then
answers with its own estimate.

## Configuration

| Environment | Config key | Default | Purpose |
| --- | --- | --- | --- |
| `CCP_VLLM_BASE_URL` | `vllm.baseUrl` | unset | The server. Setting it turns the provider on. |
| `CCP_VLLM_ENABLED` | `vllm.enabled` | off | `1`, `true`, `yes`, or `on` turns the provider on, at `http://127.0.0.1:8000` unless a base URL is set; `0`, `false`, `no`, or `off` turns it off even with a base URL. In the file the value is a boolean. |
| `CCP_VLLM_API_KEY`, then `VLLM_API_KEY` | `vllm.apiKey` | unset | Key sent as `Authorization: Bearer`. |
| `CCP_VLLM_ALLOW_HTTP` | `vllm.allowHttp` | off | `1`, `true`, `yes`, or `on` allows plain `http` to a host that is not a loopback address. `0`, `false`, `no`, or `off` refuses it; any other value of the variable is an error, so a mistyped "off" does not allow it. In the file the value is a boolean. |

```json
{
  "vllm": {
    "baseUrl": "https://vllm.example.com",
    "apiKey": "YOUR_KEY"
  }
}
```

The base URL must be a scheme, a host, and a port only, without `/v1`, and must
use `https` unless the host is a loopback address, since it receives the key.

A server on another machine that serves plain http can still be used:

- Over a network that encrypts the traffic itself, such as Tailscale or a
  WireGuard tunnel, allow plain http for it:

  ```sh
  export CCP_VLLM_BASE_URL=http://gpu-host:8000 CCP_VLLM_ALLOW_HTTP=1
  ```

  The key then crosses that network inside the tunnel's encryption only, so
  allow it only on such a network.
- Otherwise, forward a local port to the server, for example with
  `ssh -L 8000:127.0.0.1:8000 gpu-host`, and use `http://127.0.0.1:8000`. An empty value counts as not set. An invalid value
does not hide the provider: `claude-code-proxy models` and every vLLM request
report the setting by name.

## Errors

- **`(no models: vLLM server is not reachable at ...)`**: nothing listens at
  the base URL, or nothing accepted the connection within a second (a
  stopped VM, a firewall, a tailnet peer with no server on the port). Start
  the server or correct `CCP_VLLM_BASE_URL`. After a failed read the proxy
  lists no vLLM models and does not ask the server again for 30 seconds, and
  the message ends with `(not asked again for 30s after a failed read)` in
  that time; a server that comes back is listed after it.
- **`(no models: ... requires authentication (HTTP 401) ...)`**: the server
  asks for a key. Set `CCP_VLLM_API_KEY` to the key it was started with.
- **502 `Could not reach vLLM at ...`**: the server stopped after the proxy
  started.
- **404 on `/v1/messages`**: the model name is not one the server serves, or
  the vLLM release predates the Anthropic API. Check the name with
  `claude-code-proxy models`, or update vLLM.
- **Tool calls arrive as text**: the server was started without
  `--enable-auto-tool-choice` and a `--tool-call-parser` for the model.
