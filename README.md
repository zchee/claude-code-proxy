# claude-code-proxy

Claude Code, powered by **OpenAI Codex**, **Kimi**, **Grok**, **Muse**,
**OpenCode Go**, **Vertex AI**, **Gemini API**, the **Google AI Ultra plan**,
**Ollama Cloud**, **OrcaRouter**, **Cursor Agent**, **LM Studio**, **vLLM**, or a local **GGUF**
model.

Docs: <https://claude-code-proxy.raine.dev>

LLM docs: <https://claude-code-proxy.raine.dev/llms.txt>

<img src="meta/claude-code-screenshot-2026-07.webp" alt="Claude Code running through claude-code-proxy" />

<a href="https://aventasks.dev/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://aventasks.dev/readme/aven-banner-dark.webp">
    <img src="https://aventasks.dev/readme/aven-banner-light.webp" alt="aven: one task queue for you and your coding agents" width="100%">
  </picture>
</a>

<sub>Also from the author of claude-code-proxy: <a href="https://aventasks.dev/"><b>aven</b></a>, one
queue for every project, with a keyboard-driven TUI for you and a CLI for your
agents.</sub>

## Why?

Claude Code remains an excellent coding harness, with strong tools, skills,
hooks, subagents, and editor integrations. claude-code-proxy keeps that client
experience while translating its Anthropic API traffic for subscription-backed
provider services.

One local process handles provider authentication, model-based routing,
protocol translation, streaming responses, and diagnostics. The built-in
monitor shows sessions, active and recent requests, errors, token usage, and
throughput.

## Quick start with Codex

Install on macOS or Linux:

```sh
brew install raine/claude-code-proxy/claude-code-proxy
```

Or use the release installer:

```sh
curl -fsSL https://raw.githubusercontent.com/raine/claude-code-proxy/main/scripts/install.sh | bash
```

Windows and other prebuilt artifacts are available from
[GitHub Releases](https://github.com/raine/claude-code-proxy/releases).

Sign in with a **ChatGPT Plus or Pro account**, not an OpenAI API account:

```sh
claude-code-proxy codex auth login
```

Start the proxy in one terminal:

```sh
claude-code-proxy serve
```

For a background service, use `claude-code-proxy serve --no-monitor` and attach
from another terminal with `claude-code-proxy monitor`. Closing an attached
dashboard leaves the proxy running.

Start Claude Code in another:

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:18765 \
ANTHROPIC_AUTH_TOKEN=unused \
ANTHROPIC_MODEL=gpt-6-sol[1m] \
ANTHROPIC_SMALL_FAST_MODEL=gpt-6-luna[1m] \
CLAUDE_CODE_AUTO_COMPACT_WINDOW=272000 \
CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK=1 \
  claude
```

See [Getting started](https://claude-code-proxy.raine.dev/getting-started/)
for the complete first session.

Optional Codex image generation and editing can reuse the same ChatGPT login:

```sh
CCP_CODEX_IMAGES_API=1 claude-code-proxy serve
curl http://127.0.0.1:18765/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A paper-cut fox","model":"gpt-image-2"}'
```

The opt-in Images API returns base64 image data and consumes the signed-in account's image quota. Image prompts and payloads are excluded from traffic captures. See the [HTTP API](https://claude-code-proxy.raine.dev/reference/http-api/) for generation and edit schemas.

## Providers

| Provider     | Account                        | Model selection                                 |
| ------------ | ------------------------------ | ----------------------------------------------- |
| Codex        | ChatGPT Plus or Pro            | Registered `gpt-*` models, `-fast`/`-ultrafast` |
| Kimi         | kimi.com with Kimi Code access | `kimi-for-coding` and aliases                   |
| Grok         | grok.com                       | Registered Grok models                          |
| Muse         | Meta account with Muse Code    | Registered `muse-*` models                      |
| OpenCode Go  | OpenCode Go subscription       | Non-conflicting IDs and `opencode-go/<model-id>` |
| Vertex AI    | Google Cloud project           | Registered `gemini-*` models, `vertex/<model-id>`, `vertex/<publisher>/<model-id>` |
| [Gemini API](https://claude-code-proxy.raine.dev/providers/gemini/) | Gemini API key | `gemini/<model-id>` |
| Google AI Ultra plan | Google AI Ultra subscription | `antigravity/<model-id>` |
| [Ollama Cloud](https://claude-code-proxy.raine.dev/providers/ollama/) | Ollama API key | `ollama/<model name>`, listed live from Ollama Cloud |
| [OrcaRouter](https://claude-code-proxy.raine.dev/providers/orcarouter/) | OrcaRouter API key or OAuth login | `orcarouter/<model>` and built-in routers (`orcarouter/auto`, `orcarouter/fusion`, etc.) |
| Cursor Agent | Cursor account                 | Cursor aliases and `cursor:<model-id>` prefixes |
| Local GGUF   | Local llama.cpp server         | `local/gguf` when `CCP_LLAMA_PORT` is set       |
| LM Studio    | LM Studio 0.4.1+ local server  | `lmstudio/<model key>`, listed live from LM Studio |
| [vLLM](https://claude-code-proxy.raine.dev/providers/vllm/) | A vLLM server, or LiteLLM in front of one | `vllm/<served model name>` when `CCP_VLLM_BASE_URL` is set |

Run `claude-code-proxy models` for the current catalog or
`claude-code-proxy models --full` for every dynamic Cursor alias.

> [!WARNING]
> The proxy accepts local requests without client authentication. It binds to
> `127.0.0.1` by default. Protect any non-loopback listener with a firewall or
> authenticating reverse proxy. Provider subscriptions, model access, terms,
> and account enforcement remain under each provider's control. Unofficial
> clients may carry account risk.

## Run a Hugging Face GGUF model locally

Install a recent llama.cpp build with `llama-server`. Download a GGUF
instruction model with a tool-capable chat template from Hugging Face.
Choose a quantization and context size that fit your machine. Start the
model and the proxy in separate terminals:

```sh
llama-server -m /path/to/model.gguf --alias gguf --jinja --host 127.0.0.1 --port 8080
```

```sh
CCP_LLAMA_PORT=8080 claude-code-proxy serve
```

Then start Claude Code in a third terminal. These model settings also route
its standard model tiers and subagents to the local server:

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:18765 ANTHROPIC_AUTH_TOKEN=local
export ANTHROPIC_MODEL=local/gguf ANTHROPIC_SMALL_FAST_MODEL=local/gguf
export ANTHROPIC_DEFAULT_HAIKU_MODEL=local/gguf ANTHROPIC_DEFAULT_SONNET_MODEL=local/gguf
export ANTHROPIC_DEFAULT_OPUS_MODEL=local/gguf CLAUDE_CODE_SUBAGENT_MODEL=local/gguf
claude
```

The proxy lists `local/gguf` when `CCP_LLAMA_PORT` is set. It forwards Anthropic
messages, streams, and token counts over loopback. Model inference needs no
Hugging Face token. Explicit model overrides, including a configured
`autoReviewModel`, still use their selected provider.

## Use the models downloaded into LM Studio

The proxy lists every LLM downloaded into LM Studio on this machine as
`lmstudio/<model key>`, without configuration. It reads LM Studio's server
on port 1234, or, while that server is stopped, the models on disk through
`lms ls`:

```sh
claude-code-proxy models
```

Start the server with `lms server start`, then select a model with
`ANTHROPIC_MODEL=lmstudio/<model key>`. Requests go to LM
Studio's Anthropic-compatible `/v1/messages` unchanged. Set
`CCP_LMSTUDIO_API_KEY` when the server requires authentication,
`CCP_LMSTUDIO_BASE_URL` for another address, or `CCP_LMSTUDIO_ENABLED=0` to
turn the provider off. See
[LM Studio](https://claude-code-proxy.raine.dev/providers/lmstudio/).

## Use a vLLM server

Point the proxy at a vLLM server, or at a gateway such as LiteLLM that serves
vLLM's Anthropic-compatible `/v1/messages`:

```sh
CCP_VLLM_BASE_URL=http://127.0.0.1:8000 CCP_VLLM_API_KEY=YOUR_KEY claude-code-proxy serve
```

The proxy lists every served model as `vllm/<served model name>` from the
server's `GET /v1/models` and forwards requests unchanged. See
[vLLM](https://claude-code-proxy.raine.dev/providers/vllm/).

## Use OrcaRouter

Sign in with OAuth (`claude-code-proxy orcarouter auth login` or `device`), or
export `CCP_ORCAROUTER_API_KEY`:

```sh
CCP_ORCAROUTER_API_KEY=sk-orca-... claude-code-proxy serve
```

Select any catalog model or built-in router with `orcarouter/` (such as
`orcarouter/anthropic/claude-opus-5`, `orcarouter/auto`, or `orcarouter/fusion`).
See [OrcaRouter](https://claude-code-proxy.raine.dev/providers/orcarouter/).

## Documentation

- [What is claude-code-proxy?](https://claude-code-proxy.raine.dev/)
- [Choosing a provider](https://claude-code-proxy.raine.dev/providers/choosing-a-provider/)
- [Configure Claude Code](https://claude-code-proxy.raine.dev/using/configure-claude-code/)
- [Models and routing](https://claude-code-proxy.raine.dev/using/models-and-routing/)
- [Monitor TUI](https://claude-code-proxy.raine.dev/using/monitor-tui/)
- [Troubleshooting](https://claude-code-proxy.raine.dev/using/troubleshooting/)
- [Command reference](https://claude-code-proxy.raine.dev/reference/command-reference/)
- [Configuration](https://claude-code-proxy.raine.dev/reference/configuration/)
- [HTTP API](https://claude-code-proxy.raine.dev/reference/http-api/)
- [Compatibility and limitations](https://claude-code-proxy.raine.dev/reference/compatibility-and-limitations/)
- [For coding agents](https://claude-code-proxy.raine.dev/using/for-coding-agents/)

## Related projects

- [aven](https://github.com/raine/aven): local-first task management for power
  users and agents
- [claude-history](https://github.com/raine/claude-history): search Claude Code
  conversation history from the terminal
- [git-surgeon](https://github.com/raine/git-surgeon): non-interactive
  hunk-level git staging for coding agents
- [workmux](https://github.com/raine/workmux): parallel coding tasks in git
  worktrees and tmux
- [consult-llm](https://github.com/raine/consult-llm): consult other AI models
  from an agent workflow

## License

[MIT](LICENSE)
