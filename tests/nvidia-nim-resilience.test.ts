import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import {
  classifyGenericError,
  classifyHttpError,
  classifySsePayload,
  classifyTransportError,
  computeBackoffDelayMs,
  createNimResilienceFetch,
  DEFAULT_NIM_CONFIG,
  extractRateLimitInfo,
  loadNimConfig,
  NimTrafficScheduler,
  parseDurationToMs,
  parseRetryAfterMs,
  type NimResilienceConfig,
} from "../lib/nvidia-nim-core.ts";
import DefaultPlugin, { NvidiaNimResiliencePlugin } from "../index.ts";

function makeConfig(overrides: Partial<NimResilienceConfig> = {}): NimResilienceConfig {
  return {
    ...DEFAULT_NIM_CONFIG,
    minRequestIntervalMs: 0,
    baseDelayMs: 100,
    rateLimitBaseDelayMs: 200,
    overloadBaseDelayMs: 150,
    maxDelayMs: 5000,
    jitterRatio: 0,
    showToasts: false,
    enableLogging: false,
    ...overrides,
  };
}

function makeSseResponse(chunks: string[], status = 200, headers: Record<string, string> = {}): Response {
  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(chunk));
      }
      controller.close();
    },
  });
  return new Response(stream, {
    status,
    headers: {
      "content-type": "text/event-stream",
      ...headers,
    },
  });
}

test("loadNimConfig reads defaults, custom JSON, env overrides, and ignores unknown fields", () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "nim-resilience-cfg-"));
  const cfgPath = path.join(tmpDir, "nvidia-nim.json");
  const prevRpm = process.env.NVIDIA_NIM_RPM_LIMIT;
  const prevConc = process.env.NVIDIA_NIM_MAX_CONCURRENT;
  const prevRetries = process.env.NVIDIA_NIM_MAX_RETRIES;
  const prevDisable = process.env.NVIDIA_NIM_DISABLE;

  try {
    delete process.env.NVIDIA_NIM_RPM_LIMIT;
    delete process.env.NVIDIA_NIM_MAX_CONCURRENT;
    delete process.env.NVIDIA_NIM_MAX_RETRIES;
    delete process.env.NVIDIA_NIM_DISABLE;

    const defaults = loadNimConfig(path.join(tmpDir, "missing.json"));
    assert.deepEqual(defaults, DEFAULT_NIM_CONFIG);
    assert.equal("apiKeys" in defaults, false);

    fs.writeFileSync(
      cfgPath,
      JSON.stringify({
        rpmLimit: 30,
        maxConcurrent: 3,
        maxRetries: 12,
        apiKeys: ["should-be-ignored"],
      }),
      "utf8"
    );

    const fromFile = loadNimConfig(cfgPath);
    assert.equal(fromFile.rpmLimit, 30);
    assert.equal(fromFile.maxConcurrent, 3);
    assert.equal(fromFile.maxRetries, 12);
    assert.equal("apiKeys" in fromFile, false);

    process.env.NVIDIA_NIM_RPM_LIMIT = "24";
    process.env.NVIDIA_NIM_MAX_CONCURRENT = "4";
    process.env.NVIDIA_NIM_MAX_RETRIES = "7";
    process.env.NVIDIA_NIM_DISABLE = "true";
    const fromEnv = loadNimConfig(cfgPath);
    assert.equal(fromEnv.enabled, false);
    assert.equal(fromEnv.rpmLimit, 24);
    assert.equal(fromEnv.maxConcurrent, 4);
    assert.equal(fromEnv.maxRetries, 7);
  } finally {
    if (prevRpm === undefined) delete process.env.NVIDIA_NIM_RPM_LIMIT;
    else process.env.NVIDIA_NIM_RPM_LIMIT = prevRpm;
    if (prevConc === undefined) delete process.env.NVIDIA_NIM_MAX_CONCURRENT;
    else process.env.NVIDIA_NIM_MAX_CONCURRENT = prevConc;
    if (prevRetries === undefined) delete process.env.NVIDIA_NIM_MAX_RETRIES;
    else process.env.NVIDIA_NIM_MAX_RETRIES = prevRetries;
    if (prevDisable === undefined) delete process.env.NVIDIA_NIM_DISABLE;
    else process.env.NVIDIA_NIM_DISABLE = prevDisable;
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("duration and rate-limit header parsers handle compound durations, seconds, ms, and epoch", () => {
  const now = 1_700_000_000_000;
  assert.equal(parseDurationToMs("250ms", now), 250);
  assert.equal(parseDurationToMs("15s", now), 15000);
  assert.equal(parseDurationToMs("1m30s", now), 90000);
  assert.equal(parseDurationToMs("12", now), 12000);
  assert.equal(parseDurationToMs(String(Math.floor(now / 1000) + 10), now), 10000);

  const headers = new Headers({
    "retry-after": "8",
    "x-ratelimit-remaining-requests": "0",
    "x-ratelimit-reset-requests": "12s",
  });
  assert.equal(parseRetryAfterMs(headers, now), 8000);
  const info = extractRateLimitInfo(headers, now);
  assert.equal(info.retryAfterMs, 8000);
  assert.equal(info.remainingRequests, 0);
  assert.equal(info.resetRequestsMs, 12000);
});

test("single-key HTTP classification does not retry 401/403 auth errors and retries transient errors", () => {
  const auth401 = classifyHttpError(401, "Unauthorized");
  assert.equal(auth401.retryable, false);
  assert.equal(auth401.category, "auth");

  const auth403 = classifyHttpError(403, "Forbidden");
  assert.equal(auth403.retryable, false);
  assert.equal(auth403.category, "auth");

  const waf403 = classifyHttpError(403, "Service temporarily unavailable, please try again");
  assert.equal(waf403.retryable, true);
  assert.equal(waf403.category, "overload");

  const rate429 = classifyHttpError(429, "Too Many Requests", new Headers({ "retry-after": "9" }));
  assert.equal(rate429.retryable, true);
  assert.equal(rate429.category, "rate_limit");
  assert.equal(rate429.retryAfterMs, 9000);

  const overload529 = classifyHttpError(529, "Engine overloaded");
  assert.equal(overload529.retryable, true);
  assert.equal(overload529.category, "overload");

  const permanent400 = classifyHttpError(400, "context_length_exceeded");
  assert.equal(permanent400.retryable, false);
  assert.equal(permanent400.category, "permanent");
});

test("transport, generic error, and SSE payload classifiers handle edge cases", () => {
  const abortController = new AbortController();
  abortController.abort();
  const aborted = classifyTransportError(new Error("aborted"), abortController.signal);
  assert.equal(aborted.retryable, false);
  assert.equal(aborted.category, "aborted");

  const reset = classifyTransportError({ code: "ECONNRESET", message: "socket hang up" });
  assert.equal(reset.retryable, true);
  assert.equal(reset.category, "network");

  const genericMsgAbort = classifyGenericError({ name: "MessageAbortedError", message: "Aborted" });
  assert.equal(genericMsgAbort.retryable, false);
  assert.equal(genericMsgAbort.category, "aborted");

  const generic429 = classifyGenericError({ statusCode: 429, message: "rate limit" });
  assert.equal(generic429.retryable, true);
  assert.equal(generic429.category, "rate_limit");

  assert.equal(classifySsePayload("[DONE]").kind, "done");
  assert.equal(classifySsePayload('{"choices":[{"delta":{"role":"assistant"}}]}').kind, "role_only");
  assert.equal(classifySsePayload('{"choices":[{"delta":{"content":"hello"}}]}').kind, "meaningful_delta");
  assert.equal(classifySsePayload('{"choices":[{"delta":{"reasoning_content":"step"}}]}').kind, "meaningful_delta");

  const sseErr = classifySsePayload('{"error":{"status":503,"message":"upstream overloaded"}}');
  assert.equal(sseErr.kind, "error");
  if (sseErr.kind === "error") {
    assert.equal(sseErr.classification.retryable, true);
    assert.equal(sseErr.classification.category, "overload");
  }
});

test("computeBackoffDelayMs scales exponentially and honors retryAfter floor", () => {
  const cfg = makeConfig({
    rateLimitBaseDelayMs: 1000,
    maxDelayMs: 5000,
    jitterRatio: 0,
  });
  const cls = { retryable: true, category: "rate_limit" as const, reason: "429", retryAfterMs: 3500 };
  assert.equal(computeBackoffDelayMs(1, cls, cfg, () => 0), 3500);
  assert.equal(computeBackoffDelayMs(4, cls, cfg, () => 0), 5000);
});

test("NimTrafficScheduler prioritizes primary turns, paces RPM, and adapts on repeated overload", async () => {
  let now = 10_000;
  const sleeps: number[] = [];
  const scheduler = new NimTrafficScheduler(
    () => now,
    async (ms) => {
      sleeps.push(ms);
      now += ms;
    }
  );
  const cfg = makeConfig({ rpmLimit: 2, minRequestIntervalMs: 500, maxConcurrent: 1 });

  await scheduler.waitForPacingTurn(cfg);
  await scheduler.waitForPacingTurn(cfg);
  await scheduler.waitForPacingTurn(cfg);
  assert.equal(sleeps[0], 500);
  assert.ok(sleeps[1] >= 59000);

  // Adaptive concurrency drops to 1 after 2 overload/rate_limit failures and recovers after 2 successes
  const concCfg = makeConfig({ maxConcurrent: 3 });
  assert.equal(scheduler.getEffectiveConcurrency(concCfg), 3);
  scheduler.recordFailure({ retryable: true, category: "rate_limit", reason: "429" }, concCfg);
  scheduler.recordFailure({ retryable: true, category: "overload", reason: "529" }, concCfg);
  assert.equal(scheduler.getEffectiveConcurrency(concCfg), 1);
  scheduler.recordSuccess(concCfg);
  assert.equal(scheduler.getEffectiveConcurrency(concCfg), 1);
  scheduler.recordSuccess(concCfg);
  assert.equal(scheduler.getEffectiveConcurrency(concCfg), 3);

  // Priority queue releases priority 0 before priority 2
  const order: string[] = [];
  const pCfg = makeConfig({ maxConcurrent: 1 });
  let releaseFirst!: () => void;
  const firstHeld = new Promise<void>((resolve) => {
    releaseFirst = resolve;
  });

  const p0Held = scheduler.withSlot(0, pCfg, undefined, async () => {
    order.push("first");
    await firstHeld;
  });
  const p2 = scheduler.withSlot(2, pCfg, undefined, async () => {
    order.push("background");
  });
  const p0 = scheduler.withSlot(0, pCfg, undefined, async () => {
    order.push("primary");
  });

  releaseFirst();
  await Promise.all([p0Held, p2, p0]);
  assert.deepEqual(order, ["first", "primary", "background"]);
});

test("createNimResilienceFetch uses single key consistently, retries 429/502, and strips internal headers", async () => {
  const seenAuthHeaders: Array<string | null> = [];
  const seenAgentHeaders: Array<string | null> = [];
  let calls = 0;

  const resilientFetch = createNimResilienceFetch({
    getApiKey: async () => "nvapi-single-test-key",
    configProvider: () => makeConfig({ maxRetries: 3 }),
    sleep: async () => {},
    random: () => 0,
    baseFetch: async (_input, init) => {
      calls += 1;
      const headers = new Headers(init?.headers);
      seenAuthHeaders.push(headers.get("authorization"));
      seenAgentHeaders.push(headers.get("x-opencode-nim-agent"));

      if (calls === 1) {
        return new Response("Rate limit exceeded", { status: 429 });
      }
      if (calls === 2) {
        return new Response("Bad gateway", { status: 502 });
      }
      return new Response(JSON.stringify({ ok: true }), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    },
  });

  const res = await resilientFetch("https://integrate.api.nvidia.com/v1/chat/completions", {
    method: "POST",
    headers: {
      "content-type": "application/json",
      "x-opencode-nim-agent": "build",
      "x-opencode-nim-session": "ses_123",
      "x-opencode-nim-model": "meta/llama-3.3-70b-instruct",
    },
    body: JSON.stringify({ model: "meta/llama-3.3-70b-instruct" }),
  });

  assert.equal(res.status, 200);
  assert.equal(calls, 3);
  assert.deepEqual(seenAuthHeaders, [
    "Bearer nvapi-single-test-key",
    "Bearer nvapi-single-test-key",
    "Bearer nvapi-single-test-key",
  ]);
  assert.deepEqual(seenAgentHeaders, [null, null, null]);
});

test("createNimResilienceFetch does not retry 401 auth failure and handles SSE prebuffer errors", async () => {
  let authCalls = 0;
  const authFailFetch = createNimResilienceFetch({
    getApiKey: async () => "nvapi-bad-key",
    configProvider: () => makeConfig({ maxRetries: 5 }),
    sleep: async () => {},
    baseFetch: async () => {
      authCalls += 1;
      return new Response("Unauthorized", { status: 401 });
    },
  });

  const authRes = await authFailFetch("https://integrate.api.nvidia.com/v1/chat/completions", { method: "POST" });
  assert.equal(authRes.status, 401);
  assert.equal(authCalls, 1);

  let sseCalls = 0;
  const sseFetch = createNimResilienceFetch({
    getApiKey: async () => "nvapi-single-key",
    configProvider: () => makeConfig({ maxRetries: 3 }),
    sleep: async () => {},
    random: () => 0,
    baseFetch: async () => {
      sseCalls += 1;
      if (sseCalls === 1) {
        return makeSseResponse([
          'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n',
          'data: {"error":{"status":503,"message":"upstream error from nvidia"}}\n\n',
        ]);
      }
      return makeSseResponse([
        'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"world"}}]}\n\n',
        "data: [DONE]\n\n",
      ]);
    },
  });

  const sseRes = await sseFetch("https://integrate.api.nvidia.com/v1/chat/completions", { method: "POST" });
  assert.equal(sseCalls, 2);
  const fullBody = await sseRes.text();
  assert.match(fullBody, /"content":"Hello "/);
  assert.match(fullBody, /"content":"world"/);
  assert.match(fullBody, /\[DONE\]/);
});

test("NvidiaNimResiliencePlugin wires auth loader, headers, and mid-stream auto-resume", async () => {
  assert.equal(DefaultPlugin, NvidiaNimResiliencePlugin);

  const tmpCfgDir = fs.mkdtempSync(path.join(os.tmpdir(), "nim-plugin-cfg-"));
  const cfgPath = path.join(tmpCfgDir, "nvidia-nim.json");
  fs.writeFileSync(
    cfgPath,
    JSON.stringify({
      autoResumeOnMidStreamError: true,
      autoResumeDelayMs: 200,
      maxMidStreamResumes: 2,
      showToasts: false,
      enableLogging: false,
    }),
    "utf8"
  );

  const prevCfg = process.env.OPENCODE_NIM_CONFIG;
  process.env.OPENCODE_NIM_CONFIG = cfgPath;

  const promptCalls: Array<unknown> = [];
  try {
    const hooks = await NvidiaNimResiliencePlugin({
      client: {
        session: {
          get: async ({ path: p }: any) => ({ data: { id: p.id } }),
          promptAsync: async (args: any) => {
            promptCalls.push(args);
            return { data: true };
          },
        },
        tui: {
          showToast: async () => ({ data: true }),
        },
      } as any,
      project: {} as any,
      directory: tmpCfgDir,
      worktree: tmpCfgDir,
      experimental_workspace: { register: () => {} },
      serverUrl: new URL("http://127.0.0.1:4096"),
      $: {} as any,
    });

    assert.equal(hooks.auth?.provider, "nvidia");
    const loaded = await hooks.auth!.loader!(
      async () => ({ type: "api", key: "nvapi-plugin-single-key" }) as any,
      {} as any
    );
    assert.equal(loaded.apiKey, "nvapi-plugin-single-key");
    assert.equal(loaded.headerTimeout, false);
    assert.equal(typeof loaded.fetch, "function");

    const nimHeaders: Record<string, string> = {};
    await hooks["chat.headers"]!(
      {
        sessionID: "ses_abc",
        agent: "build",
        model: { id: "qwen/qwen3-coder-480b-a35b-instruct", providerID: "nvidia" } as any,
        provider: { info: { id: "nvidia" }, source: "api", options: {} } as any,
        message: {} as any,
      },
      { headers: nimHeaders }
    );
    assert.equal(nimHeaders["x-opencode-nim-agent"], "build");
    assert.equal(nimHeaders["x-opencode-nim-session"], "ses_abc");

    await hooks["chat.params"]!(
      {
        sessionID: "ses_abc",
        agent: "build",
        model: { id: "qwen/qwen3-coder-480b-a35b-instruct", providerID: "nvidia" } as any,
        provider: { info: { id: "nvidia" }, source: "api", options: {} } as any,
        message: {} as any,
      },
      { temperature: 0.7, topP: 1, topK: 0, maxOutputTokens: undefined, options: {} }
    );

    // Non-retryable 401 should NOT trigger auto-resume
    await hooks.event!({
      event: {
        type: "session.error",
        properties: {
          sessionID: "ses_abc",
          error: { name: "APIError", data: { statusCode: 401, message: "Unauthorized" } },
        },
      } as any,
    });
    await new Promise((r) => setTimeout(r, 300));
    assert.equal(promptCalls.length, 0);

    // Transient mid-stream error SHOULD trigger auto-resume
    await hooks.event!({
      event: {
        type: "session.error",
        properties: {
          sessionID: "ses_abc",
          error: { name: "UnknownError", message: "Upstream error from NVIDIA [503]" },
        },
      } as any,
    });
    await new Promise((r) => setTimeout(r, 350));
    assert.equal(promptCalls.length, 1);
  } finally {
    if (prevCfg === undefined) delete process.env.OPENCODE_NIM_CONFIG;
    else process.env.OPENCODE_NIM_CONFIG = prevCfg;
    fs.rmSync(tmpCfgDir, { recursive: true, force: true });
  }
});
