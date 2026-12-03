# opencode-nvidia-nim-resilience

Single-key resilience plugin for **NVIDIA NIM** in [OpenCode](https://opencode.ai).

Designed for a **single NVIDIA NIM API key** (no multi-key round-robin). It wraps OpenCode's `nvidia` provider requests so transient 429s, 5xx spikes, empty/hung SSE streams, and mid-stream disconnects recover automatically instead of aborting your agent run.

## Features

- **Single-Key Native Auth**: Uses your single NVIDIA NIM key from OpenCode (`/connect` / `opencode auth login`), `NVIDIA_API_KEY`, or `provider.nvidia.options.apiKey` in `opencode.json`. Fails fast on invalid `401` / `403` auth responses instead of spinning retries.
- **Sliding-Window RPM Pacing**: Defaults to `36` RPM with `450ms` minimum spacing (`maxConcurrent: 2`), keeping a single free-tier NIM key safely below NVIDIA's 40 RPM cap.
- **Priority Queue**: Interactive chat/build requests (`priority 0`) jump ahead of background `title`, `summary`, and `compaction_title` calls (`priority 2`, capped at `backgroundMaxRetries`).
- **Adaptive Throttling**: Temporarily drops concurrency to `1` after repeated `429`/`529` responses, lowers effective RPM on `429`, honors `Retry-After` / `x-ratelimit-reset-requests` headers, and gradually recovers after consecutive successes.
- **SSE First-Token Guard**: Pre-buffers incoming SSE events until a real content/reasoning/tool delta arrives, transparently retrying empty streams, role-only disconnects, first-token timeouts, and mid-prebuffer JSON error payloads before OpenCode commits to the stream.
- **Mid-Stream Auto-Resume**: On transient `session.error` drops mid-turn, schedules an automatic `session.promptAsync` continuation for top-level sessions (respecting `maxMidStreamResumes` and skipping child subagent or `opencode-loop` sessions).
- **TUI Toasts & Rotating Logs**: Shows throttled status toasts in OpenCode TUI and writes rotating logs (`2 MB`) to `~/.local/share/opencode/log/nvidia-nim-resilience.log`.

## Installation

### Option 1: Copy into `~/.config/opencode` (Recommended)

Copy `plugins/nvidia-nim-resilience.ts` and `lib/nvidia-nim-core.ts` into your global OpenCode config folder (`~/.config/opencode/`), or into a single project's `.opencode/` folder.

**macOS / Linux:**

```bash
git clone https://github.com/vaibhav7087/opencode-nvidia-nim-resilience.git /tmp/nim-resilience
mkdir -p ~/.config/opencode/plugins ~/.config/opencode/lib
cp /tmp/nim-resilience/plugins/nvidia-nim-resilience.ts ~/.config/opencode/plugins/
cp /tmp/nim-resilience/lib/nvidia-nim-core.ts ~/.config/opencode/lib/
rm -rf /tmp/nim-resilience
```

**Windows (PowerShell):**

```powershell
git clone https://github.com/vaibhav7087/opencode-nvidia-nim-resilience.git "$env:TEMP\nim-resilience"
New-Item -ItemType Directory -Force "$HOME\.config\opencode\plugins", "$HOME\.config\opencode\lib" | Out-Null
Copy-Item "$env:TEMP\nim-resilience\plugins\nvidia-nim-resilience.ts" "$HOME\.config\opencode\plugins\"
Copy-Item "$env:TEMP\nim-resilience\lib\nvidia-nim-core.ts" "$HOME\.config\opencode\lib\"
Remove-Item -Recurse -Force "$env:TEMP\nim-resilience"
```

### Option 2: Reference a local clone from `opencode.json`

Clone this repository anywhere and add the `file://` path to `index.ts` in the `plugin` array of `~/.config/opencode/opencode.json` (or `opencode.jsonc`):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "plugin": [
    "file:///path/to/opencode-nvidia-nim-resilience/index.ts"
  ]
}
```

## Connect Your Single NVIDIA NIM Key

1. Start OpenCode and run `/connect` (or run `opencode auth login` in your terminal).
2. Select **NVIDIA** (`nvidia`) -> **NVIDIA NIM API Key**.
3. Paste your `nvapi-...` key.

Alternatively, export `NVIDIA_API_KEY="nvapi-..."` in your shell environment.

## Optional Configuration

The plugin works out of the box with sensible defaults and **does not require** a config file.

To customize thresholds, copy `nvidia-nim.example.json` to `~/.config/opencode/nvidia-nim.json` (or set `OPENCODE_NIM_CONFIG` to a custom file path):

```json
{
  "enabled": true,
  "rpmLimit": 36,
  "minRequestIntervalMs": 450,
  "maxConcurrent": 2,
  "maxRetries": 20,
  "backgroundMaxRetries": 3,
  "maxRetryElapsedMs": 1200000,
  "baseDelayMs": 2500,
  "rateLimitBaseDelayMs": 6000,
  "overloadBaseDelayMs": 4000,
  "maxDelayMs": 90000,
  "jitterRatio": 0.25,
  "attemptHeaderTimeoutMs": 90000,
  "firstTokenTimeoutMs": 120000,
  "chunkTimeoutMs": 180000,
  "autoResumeOnMidStreamError": true,
  "maxMidStreamResumes": 6,
  "autoResumeDelayMs": 4000,
  "showToasts": true,
  "enableLogging": true
}
```

### Environment Variable Overrides

| Variable | Purpose |
| --- | --- |
| `NVIDIA_API_KEY` | Fallback single API key if not stored via `/connect` |
| `OPENCODE_NIM_CONFIG` | Custom path to `nvidia-nim.json` |
| `NVIDIA_NIM_DISABLE` | Set `1` or `true` to bypass resilience retries/pacing |
| `NVIDIA_NIM_RPM_LIMIT` | Override `rpmLimit` (`1`–`600`) |
| `NVIDIA_NIM_MAX_CONCURRENT` | Override `maxConcurrent` (`1`–`16`) |
| `NVIDIA_NIM_MAX_RETRIES` | Override `maxRetries` (`0`–`100`) |

## Logs & Verification

- **Runtime log file:** `~/.local/share/opencode/log/nvidia-nim-resilience.log` (rotates at `2 MB` to `.log.1`).
- **Run test suite (Node.js 22+):**

```bash
npm test
```

## License

MIT
