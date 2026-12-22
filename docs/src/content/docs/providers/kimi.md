---
title: Kimi
description: Configure Kimi Code authentication, model aliases, reasoning effort, tools, images, video, token refresh, and provider settings.
---

Kimi uses the OpenAI-style chat completions endpoint at `https://api.kimi.com/coding/v1/chat/completions`.

## Account and authentication

Use a **kimi.com account with Kimi Code access**. Authentication is an RFC 8628 device-code flow:

```sh
claude-code-proxy kimi auth login
claude-code-proxy kimi auth status
```

The login prints a verification URL and user code, then polls until authorization completes. Access tokens have a short lifetime and are refreshed before expiry. A persistent device ID is created with the Kimi credential because it is bound into the issued token.

## Model selection

The proxy accepts these names, following [Kimi Code's model table](https://www.kimi.com/code/docs/en/kimi-code/models.html):

| Model name | Sent to Kimi as | Model |
|---|---|---|
| `kimi-for-coding`, `kimi-k2.6`, `k2.6` | `kimi-for-coding` | K2.8 Preview |
| `kimi-for-coding-highspeed` | `kimi-for-coding-highspeed` | K2.7 Code Highspeed |
| `kimi-k3.2-flash`, `k3.2-flash` | `k3.2-flash` | K3.2 Flash |
| `kimi-k3.1-pro`, `k3.1-pro` | `k3.1-pro` | K3.1 Pro |
| `kimi-k3.1-pro-highspeed`, `k3.1-pro-highspeed` | `k3.1-pro-highspeed` | K3.1 Pro Highspeed |

`kimi-k2.6` and `k2.6` are kept as aliases of `kimi-for-coding` for existing configurations; Kimi now serves K2.8 Preview under that id. Kimi Code is retiring K3 (`k3`, `k3-256k`), so the proxy no longer accepts `kimi-k3` or `k3`; use `kimi-k3.1-pro` or `kimi-k3.2-flash`. Which models and context sizes an account can use depends on its Kimi Code plan. Use `[1m]` as a Claude Code compaction hint only when the actual upstream context and your chosen threshold support it.

```sh
ANTHROPIC_MODEL=kimi-for-coding[1m]
ANTHROPIC_SMALL_FAST_MODEL=kimi-for-coding[1m]
```

## Reasoning

Claude Code's `/effort` setting maps to Kimi `reasoning_effort` at `low`, `medium`, or `high`. K3.2 Flash and the K3.1 Pro models take `low`, `high`, or `max` (default `high`). `kimi-for-coding-highspeed` has no adjustable effort, so the proxy sends no `reasoning_effort` for it. Returned reasoning streams into Claude Code thinking blocks. The proxy always asks Kimi for thinking, even when the Anthropic request disables it: K3.2 Flash and the K3.1 Pro models reject a request without thinking.

## Tools and multimodal input

- Claude function tools and tool choice map to Kimi chat-completions tools.
- Tool calls and tool results round-trip through Anthropic content blocks.
- Image input maps to Kimi image content.
- Images inside tool results map to `image_url` parts in tool messages.
- Supported video input maps to Kimi video content.

## OpenAI-compatible APIs

When the OpenAI routes are enabled, Kimi models work with both `POST /v1/chat/completions` and `POST /v1/responses`. You can use text, supported images, reasoning effort, function tools, tool results, token limits, streaming, and usage reporting. See [HTTP API](/reference/http-api/) for the accepted request fields.

## Configuration

`CCP_KIMI_BASE_URL`, `CCP_KIMI_OAUTH_HOST`, and `CCP_KIMI_USER_AGENT` provide explicit endpoint and client overrides. `CCP_USER_AGENT` is the fallback user-agent override. These settings are intended for compatibility and controlled debugging. See [Configuration](/reference/configuration/) for defaults and file keys.

## Limitations and troubleshooting

Account access and rate limits come from Kimi. HTTP 429 is returned to Claude Code with `retry-after`. If login succeeds but requests return 401, inspect token expiry with `kimi auth status`, then log in again. Preserve the Kimi device ID alongside the credential when copying a configuration directory.

The proxy estimates count-tokens locally rather than asking Kimi. See [Compatibility and limitations](/reference/compatibility-and-limitations/) for shared boundaries.
