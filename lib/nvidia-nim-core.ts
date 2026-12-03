import fs from "node:fs";
import os from "node:os";
import path from "node:path";

export type FailureCategory =
  | "rate_limit"
  | "overload"
  | "timeout"
  | "network"
  | "server"
  | "auth"
  | "permanent"
  | "aborted";

export interface FailureClassification {
  retryable: boolean;
  category: FailureCategory;
  reason: string;
  retryAfterMs?: number;
}

export interface RateLimitInfo {
  retryAfterMs?: number;
  remainingRequests?: number;
  resetRequestsMs?: number;
}

export interface NimResilienceConfig {
  enabled: boolean;
  rpmLimit: number;
  minRequestIntervalMs: number;
  maxConcurrent: number;
  maxRetries: number;
  backgroundMaxRetries: number;
  maxRetryElapsedMs: number;
  baseDelayMs: number;
  rateLimitBaseDelayMs: number;
  overloadBaseDelayMs: number;
  maxDelayMs: number;
  jitterRatio: number;
  attemptHeaderTimeoutMs: number;
  firstTokenTimeoutMs: number;
  chunkTimeoutMs: number;
  autoResumeOnMidStreamError: boolean;
  maxMidStreamResumes: number;
  autoResumeDelayMs: number;
  showToasts: boolean;
  enableLogging: boolean;
}

export interface NoticeEvent {
  level: "info" | "warning" | "error";
  title: string;
  message: string;
  sessionID?: string;
}

export type FetchLike = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>;

export interface ResilientFetchOptions {
  baseFetch?: FetchLike;
  getApiKey?: () => Promise<string | undefined>;
  configProvider?: () => NimResilienceConfig;
  scheduler?: NimTrafficScheduler;
  logger?: (level: "info" | "warn" | "error", msg: string) => void;
  onNotice?: (notice: NoticeEvent) => void;
  sleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
  now?: () => number;
  random?: () => number;
}

export const DEFAULT_NIM_CONFIG: NimResilienceConfig = {
  enabled: true,
  rpmLimit: 36,
  minRequestIntervalMs: 450,
  maxConcurrent: 2,
  maxRetries: 20,
  backgroundMaxRetries: 3,
  maxRetryElapsedMs: 1200000,
  baseDelayMs: 2500,
  rateLimitBaseDelayMs: 6000,
  overloadBaseDelayMs: 4000,
  maxDelayMs: 90000,
  jitterRatio: 0.25,
  attemptHeaderTimeoutMs: 90000,
  firstTokenTimeoutMs: 120000,
  chunkTimeoutMs: 180000,
  autoResumeOnMidStreamError: true,
  maxMidStreamResumes: 6,
  autoResumeDelayMs: 4000,
  showToasts: true,
  enableLogging: true,
};

const MAX_HEADER_WAIT_CAP_MS = 300000;
const MAX_SSE_PREBUFFER_BYTES = 256 * 1024;
const MAX_LOG_FILE_BYTES = 2 * 1024 * 1024;

const RETRYABLE_HTTP_STATUSES = new Set([
  408, 409, 423, 425, 429, 500, 502, 503, 504, 507, 508,
  520, 521, 522, 523, 524, 525, 526, 527, 528, 529, 530,
]);

const NON_RETRYABLE_5XX_STATUSES = new Set([501, 505]);

const CONTENT_SAFETY_TRANSIENT_RE =
  /content safety screening is temporarily unavailable|safety screening.*temporarily unavailable|moderation service.*temporarily unavailable/i;

const RATE_LIMIT_TEXT_RE =
  /rate[\s_-]?limit|too many requests|requests per minute|tokens per minute|throttl(?:ed|ing)|rate increased too quickly/i;

const OVERLOAD_TEXT_RE =
  /status code 529|\b529\b.*overload|temporarily overloaded|service temporarily unavailable|service unavailable|provider[_ -]?unavailable|upstream error from nvidia|upstream error|upstream idle timeout|engine overloaded|server is busy|at capacity|warming up|model is loading|currently loading|temporarily unavailable|try your request again|please try again/i;

const PERMANENT_CLIENT_ERROR_RE =
  /context[_ ]length[_ ]exceeded|maximum context length|too many tokens|invalid[_ ]request[_ ]error|malformed|model[_ ]not[_ ]found|does not exist|unsupported parameter|unknown parameter/i;

const RETRYABLE_NETWORK_CODE_RE =
  /\b(?:ENOTFOUND|EAI_AGAIN|ECONNREFUSED|ECONNRESET|ETIMEDOUT|EHOSTUNREACH|ENETUNREACH|EPIPE|ECONNABORTED|ESOCKETTIMEDOUT|UND_ERR_CONNECT_TIMEOUT|UND_ERR_HEADERS_TIMEOUT|UND_ERR_BODY_TIMEOUT|UND_ERR_SOCKET|ERR_STREAM_PREMATURE_CLOSE)\b/i;

const RETRYABLE_NETWORK_TEXT_RE =
  /getaddrinfo|unable to connect|cannot connect to api|fetch failed|failed to fetch|socket connection was closed|socket hang up|connection (?:reset|refused|lost|error|closed)|reset before headers|network[\s_-]?error|network connection lost|terminated|upstream.*timeout|sse read timed out|providerheadertimeout|providerresponsestreamerror|stream ended prematurely|timed out|timeout|handshake|tls|ssl.*unexpected eof/i;

function clampInt(value: unknown, fallback: number, min: number, max: number): number {
  const num = Number(value);
  if (!Number.isFinite(num)) return fallback;
  return Math.max(min, Math.min(max, Math.round(num)));
}

function clampFloat(value: unknown, fallback: number, min: number, max: number): number {
  const num = Number(value);
  if (!Number.isFinite(num)) return fallback;
  return Math.max(min, Math.min(max, num));
}

export function getDefaultConfigPath(): string {
  return process.env.OPENCODE_NIM_CONFIG || path.join(os.homedir(), ".config", "opencode", "nvidia-nim.json");
}

export function getDefaultLogPath(): string {
  return path.join(os.homedir(), ".local", "share", "opencode", "log", "nvidia-nim-resilience.log");
}

export function loadNimConfig(configPath = getDefaultConfigPath()): NimResilienceConfig {
  let raw: Record<string, unknown> = {};
  try {
    if (fs.existsSync(configPath)) {
      const content = fs.readFileSync(configPath, "utf8");
      const parsed = JSON.parse(content);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        raw = parsed as Record<string, unknown>;
      }
    }
  } catch {
    // Keep defaults if user config has a temporary syntax issue.
  }

  const envDisabled = process.env.NVIDIA_NIM_DISABLE === "1" || process.env.NVIDIA_NIM_DISABLE === "true";
  return {
    enabled: !envDisabled && (typeof raw.enabled === "boolean" ? raw.enabled : DEFAULT_NIM_CONFIG.enabled),
    rpmLimit: clampInt(process.env.NVIDIA_NIM_RPM_LIMIT ?? raw.rpmLimit, DEFAULT_NIM_CONFIG.rpmLimit, 1, 600),
    minRequestIntervalMs: clampInt(raw.minRequestIntervalMs, DEFAULT_NIM_CONFIG.minRequestIntervalMs, 0, 10000),
    maxConcurrent: clampInt(
      process.env.NVIDIA_NIM_MAX_CONCURRENT ?? raw.maxConcurrent,
      DEFAULT_NIM_CONFIG.maxConcurrent,
      1,
      16
    ),
    maxRetries: clampInt(
      process.env.NVIDIA_NIM_MAX_RETRIES ?? raw.maxRetries,
      DEFAULT_NIM_CONFIG.maxRetries,
      0,
      100
    ),
    backgroundMaxRetries: clampInt(raw.backgroundMaxRetries, DEFAULT_NIM_CONFIG.backgroundMaxRetries, 0, 20),
    maxRetryElapsedMs: clampInt(raw.maxRetryElapsedMs, DEFAULT_NIM_CONFIG.maxRetryElapsedMs, 5000, 7200000),
    baseDelayMs: clampInt(raw.baseDelayMs, DEFAULT_NIM_CONFIG.baseDelayMs, 50, 60000),
    rateLimitBaseDelayMs: clampInt(raw.rateLimitBaseDelayMs, DEFAULT_NIM_CONFIG.rateLimitBaseDelayMs, 100, 120000),
    overloadBaseDelayMs: clampInt(raw.overloadBaseDelayMs, DEFAULT_NIM_CONFIG.overloadBaseDelayMs, 100, 120000),
    maxDelayMs: clampInt(raw.maxDelayMs, DEFAULT_NIM_CONFIG.maxDelayMs, 500, 300000),
    jitterRatio: clampFloat(raw.jitterRatio, DEFAULT_NIM_CONFIG.jitterRatio, 0, 1),
    attemptHeaderTimeoutMs: clampInt(raw.attemptHeaderTimeoutMs, DEFAULT_NIM_CONFIG.attemptHeaderTimeoutMs, 1000, 600000),
    firstTokenTimeoutMs: clampInt(raw.firstTokenTimeoutMs, DEFAULT_NIM_CONFIG.firstTokenTimeoutMs, 1000, 600000),
    chunkTimeoutMs: clampInt(raw.chunkTimeoutMs, DEFAULT_NIM_CONFIG.chunkTimeoutMs, 5000, 600000),
    autoResumeOnMidStreamError:
      typeof raw.autoResumeOnMidStreamError === "boolean"
        ? raw.autoResumeOnMidStreamError
        : DEFAULT_NIM_CONFIG.autoResumeOnMidStreamError,
    maxMidStreamResumes: clampInt(raw.maxMidStreamResumes, DEFAULT_NIM_CONFIG.maxMidStreamResumes, 0, 50),
    autoResumeDelayMs: clampInt(raw.autoResumeDelayMs, DEFAULT_NIM_CONFIG.autoResumeDelayMs, 200, 60000),
    showToasts: typeof raw.showToasts === "boolean" ? raw.showToasts : DEFAULT_NIM_CONFIG.showToasts,
    enableLogging: typeof raw.enableLogging === "boolean" ? raw.enableLogging : DEFAULT_NIM_CONFIG.enableLogging,
  };
}

export function createFileLogger(logPath = getDefaultLogPath(), enabledProvider: () => boolean = () => true) {
  let dirReady = false;
  return (level: "info" | "warn" | "error", msg: string) => {
    if (!enabledProvider()) return;
    try {
      if (!dirReady) {
        fs.mkdirSync(path.dirname(logPath), { recursive: true });
        dirReady = true;
      }
      try {
        const stat = fs.statSync(logPath);
        if (stat.size > MAX_LOG_FILE_BYTES) {
          const rotated = `${logPath}.1`;
          if (fs.existsSync(rotated)) fs.unlinkSync(rotated);
          fs.renameSync(logPath, rotated);
        }
      } catch {
        // Ignore stat/rotation failures.
      }
      const line = `${new Date().toISOString()} [${level.toUpperCase()}] ${msg}\n`;
      fs.appendFileSync(logPath, line, "utf8");
    } catch {
      // Never break request flow on logging I/O error.
    }
  };
}

export function parseDurationToMs(rawValue: string | null | undefined, nowMs = Date.now()): number | undefined {
  if (!rawValue) return undefined;
  const trimmed = rawValue.trim();
  if (!trimmed) return undefined;

  // Match compound durations such as "1m30s", "15s", "250ms".
  if (/^\d+(?:\.\d+)?\s*(?:ms|s|m|h)(?:\s*\d+(?:\.\d+)?\s*(?:ms|s|m|h))*$/i.test(trimmed)) {
    let totalMs = 0;
    const tokenRe = /(\d+(?:\.\d+)?)\s*(ms|s|m|h)/gi;
    let match: RegExpExecArray | null;
    while ((match = tokenRe.exec(trimmed)) !== null) {
      const amount = Number.parseFloat(match[1]);
      const unit = match[2].toLowerCase();
      if (!Number.isFinite(amount) || amount < 0) continue;
      if (unit === "ms") totalMs += amount;
      else if (unit === "s") totalMs += amount * 1000;
      else if (unit === "m") totalMs += amount * 60000;
      else if (unit === "h") totalMs += amount * 3600000;
    }
    return Math.min(MAX_HEADER_WAIT_CAP_MS, Math.ceil(totalMs));
  }

  // Plain numeric string: relative seconds (small), unix epoch seconds, or epoch ms.
  if (/^\d+(?:\.\d+)?$/.test(trimmed)) {
    const num = Number.parseFloat(trimmed);
    if (!Number.isFinite(num) || num < 0) return undefined;
    if (num >= 10_000_000_000) {
      return Math.min(MAX_HEADER_WAIT_CAP_MS, Math.max(0, Math.ceil(num - nowMs)));
    }
    if (num >= 1_000_000_000) {
      return Math.min(MAX_HEADER_WAIT_CAP_MS, Math.max(0, Math.ceil(num * 1000 - nowMs)));
    }
    return Math.min(MAX_HEADER_WAIT_CAP_MS, Math.ceil(num * 1000));
  }

  // HTTP-date format fallback.
  const dateMs = Date.parse(trimmed);
  if (!Number.isNaN(dateMs)) {
    return Math.min(MAX_HEADER_WAIT_CAP_MS, Math.max(0, dateMs - nowMs));
  }

  return undefined;
}

export function parseRetryAfterMs(headers: Headers | null | undefined, nowMs = Date.now()): number | undefined {
  if (!headers) return undefined;
  const retryAfterMsRaw = headers.get("retry-after-ms") ?? headers.get("x-retry-after-ms");
  if (retryAfterMsRaw && /^\d+(?:\.\d+)?$/.test(retryAfterMsRaw.trim())) {
    const ms = Math.ceil(Number.parseFloat(retryAfterMsRaw.trim()));
    if (Number.isFinite(ms) && ms >= 0) return Math.min(MAX_HEADER_WAIT_CAP_MS, ms);
  }

  const retryAfterRaw = headers.get("retry-after");
  if (retryAfterRaw) {
    const parsed = parseDurationToMs(retryAfterRaw, nowMs);
    if (parsed !== undefined) return parsed;
  }

  const resetRaw =
    headers.get("x-ratelimit-reset-requests") ??
    headers.get("x-ratelimit-reset") ??
    headers.get("ratelimit-reset");
  if (resetRaw) {
    const parsed = parseDurationToMs(resetRaw, nowMs);
    if (parsed !== undefined) return parsed;
  }

  return undefined;
}

export function extractRateLimitInfo(headers: Headers | null | undefined, nowMs = Date.now()): RateLimitInfo {
  if (!headers) return {};
  const retryAfterMs = parseRetryAfterMs(headers, nowMs);
  const remRaw =
    headers.get("x-ratelimit-remaining-requests") ??
    headers.get("x-ratelimit-remaining") ??
    headers.get("ratelimit-remaining");
  let remainingRequests: number | undefined;
  if (remRaw !== null && remRaw !== undefined && remRaw.trim() !== "") {
    const parsed = Number.parseInt(remRaw.trim(), 10);
    if (Number.isFinite(parsed) && parsed >= 0) remainingRequests = parsed;
  }
  const resetRaw =
    headers.get("x-ratelimit-reset-requests") ??
    headers.get("x-ratelimit-reset") ??
    headers.get("ratelimit-reset");
  const resetRequestsMs = parseDurationToMs(resetRaw, nowMs);
  return { retryAfterMs, remainingRequests, resetRequestsMs };
}

export function classifyHttpError(
  status: number,
  bodyText: string,
  headers?: Headers | null,
  nowMs = Date.now()
): FailureClassification {
  const snippet = (bodyText || "").slice(0, 1200);
  const rateInfo = extractRateLimitInfo(headers, nowMs);
  const isBillingExhausted = /insufficient[_ ]quota|billing|credits? exhausted|out of credits/i.test(snippet);

  if (CONTENT_SAFETY_TRANSIENT_RE.test(snippet)) {
    return {
      retryable: true,
      category: "overload",
      reason: `HTTP ${status}: NIM content safety screening temporarily unavailable`,
      retryAfterMs: rateInfo.retryAfterMs,
    };
  }

  if (status === 429 || (RATE_LIMIT_TEXT_RE.test(snippet) && !isBillingExhausted)) {
    return {
      retryable: true,
      category: "rate_limit",
      reason: `HTTP ${status}: NVIDIA NIM rate limited`,
      retryAfterMs: rateInfo.retryAfterMs,
    };
  }

  if (status === 529) {
    return {
      retryable: true,
      category: "overload",
      reason: "HTTP 529: NVIDIA NIM service overloaded",
      retryAfterMs: rateInfo.retryAfterMs,
    };
  }

  if (status === 401) {
    return {
      retryable: false,
      category: "auth",
      reason: "HTTP 401: Unauthorized NVIDIA NIM API key",
    };
  }

  if (status === 403) {
    if (OVERLOAD_TEXT_RE.test(snippet) || RATE_LIMIT_TEXT_RE.test(snippet)) {
      return {
        retryable: true,
        category: "overload",
        reason: "HTTP 403: temporary upstream restriction",
        retryAfterMs: rateInfo.retryAfterMs,
      };
    }
    return {
      retryable: false,
      category: "auth",
      reason: "HTTP 403: Forbidden by NVIDIA NIM",
    };
  }

  if (OVERLOAD_TEXT_RE.test(snippet)) {
    return {
      retryable: true,
      category: "overload",
      reason: `HTTP ${status}: upstream temporarily overloaded/unavailable`,
      retryAfterMs: rateInfo.retryAfterMs,
    };
  }

  if (status === 408 || status === 504 || status === 522 || status === 524) {
    return {
      retryable: true,
      category: "timeout",
      reason: `HTTP ${status}: upstream timeout`,
      retryAfterMs: rateInfo.retryAfterMs,
    };
  }

  if (status === 503 || status === 409 || status === 423 || status === 425) {
    return {
      retryable: true,
      category: "overload",
      reason: `HTTP ${status}: upstream temporarily unavailable`,
      retryAfterMs: rateInfo.retryAfterMs,
    };
  }

  if (
    RETRYABLE_HTTP_STATUSES.has(status) ||
    (status >= 500 && status <= 599 && !NON_RETRYABLE_5XX_STATUSES.has(status))
  ) {
    return {
      retryable: true,
      category: "server",
      reason: `HTTP ${status}: transient server error`,
      retryAfterMs: rateInfo.retryAfterMs,
    };
  }

  if (PERMANENT_CLIENT_ERROR_RE.test(snippet) || isBillingExhausted) {
    return {
      retryable: false,
      category: "permanent",
      reason: `HTTP ${status}: non-retryable client/quota error`,
    };
  }

  return {
    retryable: false,
    category: "permanent",
    reason: `HTTP ${status}: non-retryable response`,
  };
}

export function extractErrorDetails(err: unknown): {
  names: string[];
  codes: string[];
  statusCode?: number;
  message: string;
} {
  const names: string[] = [];
  const codes: string[] = [];
  const messages: string[] = [];
  let statusCode: number | undefined;
  const seen = new Set<unknown>();
  let current: unknown = err;

  for (let depth = 0; depth < 6 && current != null && !seen.has(current); depth++) {
    seen.add(current);
    if (typeof current === "string") {
      messages.push(current);
      break;
    }
    if (typeof current !== "object") break;
    const obj = current as Record<string, unknown>;
    if (typeof obj.name === "string" && obj.name) names.push(obj.name);
    if (typeof obj.code === "string" && obj.code) codes.push(obj.code);
    if (typeof obj.statusCode === "number" && statusCode === undefined) statusCode = obj.statusCode;
    else if (typeof obj.status === "number" && statusCode === undefined) statusCode = obj.status;
    if (typeof obj.message === "string" && obj.message) messages.push(obj.message);
    const data = obj.data;
    if (data && typeof data === "object") {
      const dataObj = data as Record<string, unknown>;
      if (typeof dataObj.statusCode === "number" && statusCode === undefined) statusCode = dataObj.statusCode;
      if (typeof dataObj.responseBody === "string" && dataObj.responseBody) messages.push(dataObj.responseBody);
      if (typeof dataObj.message === "string" && dataObj.message) messages.push(dataObj.message);
    }
    current = obj.cause;
  }

  return {
    names,
    codes,
    statusCode,
    message: messages.join(" | "),
  };
}

export function classifyTransportError(
  err: unknown,
  callerSignal?: AbortSignal | null,
  attemptTimedOut = false
): FailureClassification {
  if (callerSignal?.aborted) {
    return {
      retryable: false,
      category: "aborted",
      reason: "Aborted by caller signal",
    };
  }

  const info = extractErrorDetails(err);
  const combined = `${info.names.join(" ")} ${info.codes.join(" ")} ${info.message}`;

  if (attemptTimedOut || info.names.includes("TimeoutError") || /\btimed out\b|\btimeout\b/i.test(combined)) {
    return {
      retryable: true,
      category: "timeout",
      reason: `Attempt timeout: ${info.message || "timed out"}`,
    };
  }

  if (RETRYABLE_NETWORK_CODE_RE.test(combined) || RETRYABLE_NETWORK_TEXT_RE.test(combined)) {
    return {
      retryable: true,
      category: "network",
      reason: `Network/transport error: ${info.codes[0] || info.message || "connection error"}`,
    };
  }

  if (info.names.includes("AbortError")) {
    return {
      retryable: true,
      category: "timeout",
      reason: "Attempt aborted due to internal timeout",
    };
  }

  return {
    retryable: false,
    category: "permanent",
    reason: info.message || "Non-retryable transport exception",
  };
}

export function classifyGenericError(err: unknown): FailureClassification {
  const info = extractErrorDetails(err);
  if (info.names.includes("MessageAbortedError")) {
    return { retryable: false, category: "aborted", reason: "Session aborted by user" };
  }
  if (info.statusCode !== undefined) {
    return classifyHttpError(info.statusCode, info.message);
  }
  const match = info.message.match(/(?:status code|HTTP|\[)\s*(\d{3})\b/i);
  if (match) {
    const code = Number.parseInt(match[1], 10);
    if (code >= 400 && code <= 599) {
      return classifyHttpError(code, info.message);
    }
  }
  if (CONTENT_SAFETY_TRANSIENT_RE.test(info.message)) {
    return { retryable: true, category: "overload", reason: "Content safety screening temporarily unavailable" };
  }
  if (RATE_LIMIT_TEXT_RE.test(info.message)) {
    return { retryable: true, category: "rate_limit", reason: "Rate limited" };
  }
  if (OVERLOAD_TEXT_RE.test(info.message)) {
    return { retryable: true, category: "overload", reason: "Upstream overloaded" };
  }
  return classifyTransportError(err, undefined, false);
}

export type SsePayloadCheckResult =
  | { kind: "ignore" }
  | { kind: "done" }
  | { kind: "meaningful_delta" }
  | { kind: "role_only" }
  | { kind: "error"; classification: FailureClassification };

export function classifySsePayload(dataPayload: string): SsePayloadCheckResult {
  const trimmed = dataPayload.trim();
  if (!trimmed) return { kind: "ignore" };
  if (trimmed === "[DONE]") return { kind: "done" };

  let parsed: Record<string, unknown>;
  try {
    const raw = JSON.parse(trimmed);
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
      return { kind: "ignore" };
    }
    parsed = raw as Record<string, unknown>;
  } catch {
    if (OVERLOAD_TEXT_RE.test(trimmed) || RATE_LIMIT_TEXT_RE.test(trimmed) || CONTENT_SAFETY_TRANSIENT_RE.test(trimmed)) {
      const codeMatch = trimmed.match(/\[(\d{3})\]|\b(429|500|502|503|504|529)\b/);
      const status = codeMatch ? Number.parseInt(codeMatch[1] || codeMatch[2], 10) : 503;
      return {
        kind: "error",
        classification: classifyHttpError(status, trimmed),
      };
    }
    return { kind: "ignore" };
  }

  // Check explicit error payload before inspecting choices (some gateways attach choices + error).
  const errField = parsed.error;
  const topStatus =
    typeof parsed.status === "number"
      ? parsed.status
      : typeof parsed.code === "number" && !Array.isArray(parsed.choices)
        ? parsed.code
        : undefined;

  if (errField != null || parsed.object === "error" || (topStatus !== undefined && topStatus >= 400)) {
    let errText = "";
    let status = topStatus;
    if (typeof errField === "string") {
      errText = errField;
    } else if (errField && typeof errField === "object") {
      const errObj = errField as Record<string, unknown>;
      errText = String(errObj.message ?? errObj.error ?? JSON.stringify(errObj));
      if (typeof errObj.status === "number") status = errObj.status;
      else if (typeof errObj.code === "number") status = errObj.code;
      else if (typeof errObj.code === "string" && /^\d{3}$/.test(errObj.code)) status = Number.parseInt(errObj.code, 10);
    } else {
      errText = String(parsed.message ?? parsed.detail ?? trimmed);
    }
    if (status === undefined) {
      const codeMatch = errText.match(/\[(\d{3})\]|\b(400|401|403|408|429|500|502|503|504|524|529)\b/);
      status = codeMatch ? Number.parseInt(codeMatch[1] || codeMatch[2], 10) : 503;
    }
    return {
      kind: "error",
      classification: classifyHttpError(status, errText),
    };
  }

  const choices = parsed.choices;
  if (Array.isArray(choices) && choices.length > 0) {
    let sawRoleOnly = false;
    for (const item of choices) {
      if (!item || typeof item !== "object") continue;
      const choice = item as Record<string, unknown>;
      if (choice.finish_reason === "error") {
        return {
          kind: "error",
          classification: classifyHttpError(503, trimmed),
        };
      }
      if (typeof choice.text === "string" && choice.text.length > 0) {
        return { kind: "meaningful_delta" };
      }
      if (choice.finish_reason !== null && choice.finish_reason !== undefined && choice.finish_reason !== "") {
        return { kind: "meaningful_delta" };
      }
      if (choice.message && typeof choice.message === "object") {
        return { kind: "meaningful_delta" };
      }
      const delta = choice.delta as Record<string, unknown> | undefined;
      if (delta && typeof delta === "object") {
        if (
          (typeof delta.content === "string" && delta.content.length > 0) ||
          (typeof delta.reasoning_content === "string" && delta.reasoning_content.length > 0) ||
          (typeof delta.reasoning === "string" && delta.reasoning.length > 0) ||
          (Array.isArray(delta.tool_calls) && delta.tool_calls.length > 0) ||
          delta.function_call != null
        ) {
          return { kind: "meaningful_delta" };
        }
        sawRoleOnly = true;
      }
    }
    if (sawRoleOnly) return { kind: "role_only" };
  }

  return { kind: "ignore" };
}

export function computeBackoffDelayMs(
  attempt: number,
  classification: FailureClassification,
  config: NimResilienceConfig,
  randomFn: () => number = Math.random
): number {
  let base = config.baseDelayMs;
  if (classification.category === "rate_limit") base = config.rateLimitBaseDelayMs;
  else if (classification.category === "overload") base = config.overloadBaseDelayMs;

  const exponential = Math.min(config.maxDelayMs, Math.round(base * Math.pow(1.8, Math.max(0, attempt - 1))));
  const jitterSpan = Math.round(exponential * config.jitterRatio);
  const withJitter = exponential + Math.round(randomFn() * jitterSpan);

  if (classification.retryAfterMs !== undefined && classification.retryAfterMs > 0) {
    const serverFloor = Math.min(MAX_HEADER_WAIT_CAP_MS, classification.retryAfterMs + Math.round(randomFn() * 500));
    return Math.max(withJitter, serverFloor);
  }

  return withJitter;
}

export async function sleepWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
  if (ms <= 0) {
    if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
    return;
  }
  if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
  await new Promise<void>((resolve, reject) => {
    let timer: ReturnType<typeof setTimeout>;
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException("Aborted", "AbortError"));
    };
    timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

interface QueuedWaiter {
  priority: number;
  seq: number;
  signal?: AbortSignal;
  resolve: () => void;
  reject: (err: unknown) => void;
}

export class NimTrafficScheduler {
  activeCount = 0;
  queue: QueuedWaiter[] = [];
  seqCounter = 0;
  timestamps: number[] = [];
  lastDispatchAt = 0;
  globalCooldownUntilMs = 0;
  adaptedConcurrencyUntilMs = 0;
  overloadStreak = 0;
  successStreak = 0;
  effectiveRpmOverride: number | null = null;
  reserveChain: Promise<void> = Promise.resolve();
  nowFn: () => number;
  sleepFn: (ms: number, signal?: AbortSignal) => Promise<void>;

  constructor(
    nowFn: () => number = () => Date.now(),
    sleepFn: (ms: number, signal?: AbortSignal) => Promise<void> = sleepWithAbort
  ) {
    this.nowFn = nowFn;
    this.sleepFn = sleepFn;
  }

  getEffectiveConcurrency(config: NimResilienceConfig): number {
    if (this.nowFn() < this.adaptedConcurrencyUntilMs) {
      return 1;
    }
    return config.maxConcurrent;
  }

  getEffectiveRpm(config: NimResilienceConfig): number {
    if (this.effectiveRpmOverride !== null) {
      const floor = Math.min(6, config.rpmLimit);
      return Math.max(floor, Math.min(config.rpmLimit, this.effectiveRpmOverride));
    }
    return config.rpmLimit;
  }

  async withSlot<T>(
    priority: number,
    config: NimResilienceConfig,
    signal: AbortSignal | undefined,
    fn: () => Promise<T>
  ): Promise<T> {
    await this.acquireConcurrency(priority, config, signal);
    try {
      return await fn();
    } finally {
      this.releaseConcurrency(config);
    }
  }

  acquireConcurrency(priority: number, config: NimResilienceConfig, signal?: AbortSignal): Promise<void> {
    if (signal?.aborted) {
      return Promise.reject(new DOMException("Aborted", "AbortError"));
    }
    if (this.activeCount < this.getEffectiveConcurrency(config)) {
      this.activeCount += 1;
      return Promise.resolve();
    }
    return new Promise<void>((resolve, reject) => {
      const waiter: QueuedWaiter = {
        priority,
        seq: this.seqCounter++,
        signal,
        resolve: () => {
          signal?.removeEventListener("abort", onAbort);
          resolve();
        },
        reject: (err) => {
          signal?.removeEventListener("abort", onAbort);
          reject(err);
        },
      };
      const onAbort = () => {
        const idx = this.queue.indexOf(waiter);
        if (idx >= 0) this.queue.splice(idx, 1);
        reject(new DOMException("Aborted", "AbortError"));
      };
      signal?.addEventListener("abort", onAbort, { once: true });
      this.queue.push(waiter);
      this.queue.sort((a, b) => (a.priority !== b.priority ? a.priority - b.priority : a.seq - b.seq));
    });
  }

  releaseConcurrency(config: NimResilienceConfig): void {
    this.activeCount = Math.max(0, this.activeCount - 1);
    while (this.queue.length > 0 && this.activeCount < this.getEffectiveConcurrency(config)) {
      const next = this.queue.shift();
      if (!next) break;
      if (next.signal?.aborted) {
        next.reject(new DOMException("Aborted", "AbortError"));
        continue;
      }
      this.activeCount += 1;
      next.resolve();
    }
  }

  async waitForPacingTurn(config: NimResilienceConfig, signal?: AbortSignal): Promise<void> {
    const nextInChain = this.reserveChain.then(async () => {
      while (true) {
        if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
        const now = this.nowFn();
        const cutoff = now - 60000;

        while (this.timestamps.length > 0 && this.timestamps[0] <= cutoff) {
          this.timestamps.shift();
        }
        const effectiveRpm = this.getEffectiveRpm(config);
        const rpmWaitMs =
          this.timestamps.length >= effectiveRpm ? Math.max(50, this.timestamps[0] + 60100 - now) : 0;
        const intervalWaitMs =
          config.minRequestIntervalMs > 0
            ? Math.max(0, this.lastDispatchAt + config.minRequestIntervalMs - now)
            : 0;
        const globalWaitMs = Math.max(0, this.globalCooldownUntilMs - now);
        const waitMs = Math.max(rpmWaitMs, intervalWaitMs, globalWaitMs);

        if (waitMs <= 0) {
          const stamp = this.nowFn();
          this.timestamps.push(stamp);
          this.lastDispatchAt = stamp;
          return;
        }
        await this.sleepFn(waitMs, signal);
      }
    });

    this.reserveChain = nextInChain.catch(() => {});
    await nextInChain;
  }

  recordSuccess(config: NimResilienceConfig, headers?: Headers | null): void {
    const now = this.nowFn();
    this.overloadStreak = 0;
    this.successStreak += 1;
    if (this.successStreak >= 2 && this.adaptedConcurrencyUntilMs > now) {
      this.adaptedConcurrencyUntilMs = 0;
    }

    if (this.effectiveRpmOverride !== null && this.successStreak >= 4) {
      const bumped = this.effectiveRpmOverride + 2;
      this.effectiveRpmOverride = bumped >= config.rpmLimit ? null : bumped;
      this.successStreak = 0;
    }

    if (headers) {
      const rl = extractRateLimitInfo(headers, now);
      const resetMs = rl.resetRequestsMs ?? rl.retryAfterMs;
      if (rl.remainingRequests === 0 && resetMs && resetMs > 0) {
        const cooldown = Math.min(resetMs, 120000);
        this.globalCooldownUntilMs = Math.max(this.globalCooldownUntilMs, now + cooldown);
      }
    }
  }

  recordFailure(classification: FailureClassification, config: NimResilienceConfig): void {
    const now = this.nowFn();
    this.successStreak = 0;
    this.overloadStreak += 1;

    if (classification.category === "overload" || classification.category === "rate_limit") {
      if (this.overloadStreak >= 2) {
        this.adaptedConcurrencyUntilMs = Math.max(this.adaptedConcurrencyUntilMs, now + 45000);
      }
    }

    if (classification.category === "rate_limit") {
      const currentRpm = this.getEffectiveRpm(config);
      const floor = Math.min(8, config.rpmLimit);
      this.effectiveRpmOverride = Math.max(floor, Math.floor(currentRpm * 0.85));
    }

    if (classification.retryAfterMs && classification.retryAfterMs > 0) {
      this.globalCooldownUntilMs = Math.max(
        this.globalCooldownUntilMs,
        now + Math.min(classification.retryAfterMs, MAX_HEADER_WAIT_CAP_MS)
      );
    }
  }
}

interface MaterializedRequest {
  url: string;
  method: string;
  headers: Headers;
  bodyBytes?: Uint8Array<ArrayBuffer>;
  signal?: AbortSignal;
  agentHint: string;
  sessionHint?: string;
}

async function materializeRequest(input: RequestInfo | URL, init?: RequestInit): Promise<MaterializedRequest> {
  let url: string;
  let method = "GET";
  const headers = new Headers();
  let signal: AbortSignal | undefined = init?.signal ?? undefined;
  let rawBody: BodyInit | null | undefined = init?.body;

  if (input instanceof Request) {
    url = input.url;
    method = (init?.method || input.method || "GET").toUpperCase();
    input.headers.forEach((v, k) => headers.set(k, v));
    if (!signal && input.signal) signal = input.signal;
    if (rawBody === undefined && method !== "GET" && method !== "HEAD" && input.body !== null) {
      const buf = await input.clone().arrayBuffer();
      if (buf.byteLength > 0) {
        rawBody = new Uint8Array(buf);
      }
    }
  } else {
    url = input instanceof URL ? input.toString() : String(input);
    method = (init?.method || "GET").toUpperCase();
  }

  if (init?.headers) {
    new Headers(init.headers).forEach((v, k) => headers.set(k, v));
  }

  const agentHint = (headers.get("x-opencode-nim-agent") || "").trim().toLowerCase();
  const sessionHint = headers.get("x-opencode-nim-session") || undefined;
  headers.delete("x-opencode-nim-agent");
  headers.delete("x-opencode-nim-session");
  headers.delete("x-opencode-nim-model");

  let bodyBytes: Uint8Array<ArrayBuffer> | undefined;
  if (rawBody != null && method !== "GET" && method !== "HEAD") {
    if (typeof rawBody === "string") {
      bodyBytes = new TextEncoder().encode(rawBody);
    } else if (rawBody instanceof Uint8Array) {
      bodyBytes = new Uint8Array(rawBody);
    } else if (rawBody instanceof ArrayBuffer) {
      bodyBytes = new Uint8Array(rawBody);
    } else if (ArrayBuffer.isView(rawBody)) {
      const copy = new Uint8Array(rawBody.byteLength);
      copy.set(new Uint8Array(rawBody.buffer, rawBody.byteOffset, rawBody.byteLength));
      bodyBytes = copy;
    } else if (rawBody instanceof URLSearchParams) {
      bodyBytes = new TextEncoder().encode(rawBody.toString());
    } else if (typeof Blob !== "undefined" && rawBody instanceof Blob) {
      bodyBytes = new Uint8Array(await rawBody.arrayBuffer());
    } else if (typeof ReadableStream !== "undefined" && rawBody instanceof ReadableStream) {
      const reader = rawBody.getReader();
      const chunks: Uint8Array[] = [];
      let total = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value) {
          chunks.push(value);
          total += value.byteLength;
        }
      }
      bodyBytes = new Uint8Array(total);
      let offset = 0;
      for (const c of chunks) {
        bodyBytes.set(c, offset);
        offset += c.byteLength;
      }
    }
  }

  return {
    url,
    method,
    headers,
    bodyBytes,
    signal,
    agentHint,
    sessionHint,
  };
}

function buildPassthroughResponse(
  response: Response,
  bufferedChunks: Uint8Array[],
  reader: ReadableStreamDefaultReader<Uint8Array>,
  readerDone: boolean
): Response {
  let chunkIndex = 0;
  const stream = new ReadableStream<Uint8Array>({
    pull(controller) {
      if (chunkIndex < bufferedChunks.length) {
        controller.enqueue(bufferedChunks[chunkIndex++]);
        return;
      }
      if (readerDone) {
        controller.close();
        return;
      }
      return reader.read().then(
        ({ done, value }) => {
          if (done) {
            controller.close();
          } else if (value) {
            controller.enqueue(value);
          }
        },
        (err) => {
          controller.error(err);
        }
      );
    },
    cancel(reason) {
      if (!readerDone) {
        return reader.cancel(reason).catch(() => {});
      }
      return undefined;
    },
  });

  return new Response(stream, {
    status: response.status,
    statusText: response.statusText,
    headers: response.headers,
  });
}

async function guardSseResponse(
  response: Response,
  config: NimResilienceConfig,
  callerSignal?: AbortSignal
): Promise<
  | { ok: true; response: Response }
  | { ok: false; classification: FailureClassification }
> {
  if (!response.body) {
    return {
      ok: false,
      classification: {
        retryable: true,
        category: "network",
        reason: "SSE response had null body",
      },
    };
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  const bufferedChunks: Uint8Array[] = [];
  let bufferedBytes = 0;
  let pendingLine = "";
  let sawMeaningfulDelta = false;
  let sawRoleOnly = false;
  let dataEventCount = 0;
  let timedOut = false;

  const timer =
    config.firstTokenTimeoutMs > 0
      ? setTimeout(() => {
          timedOut = true;
          reader.cancel(new Error("NVIDIA NIM first-token timeout")).catch(() => {});
        }, config.firstTokenTimeoutMs)
      : undefined;

  const onCallerAbort = () => {
    reader.cancel(new DOMException("Aborted", "AbortError")).catch(() => {});
  };
  callerSignal?.addEventListener("abort", onCallerAbort, { once: true });

  const inspectLine = (rawLine: string): SsePayloadCheckResult | undefined => {
    const line = rawLine.replace(/\r$/, "");
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith(":") || trimmed.startsWith("event:") || trimmed.startsWith("id:") || trimmed.startsWith("retry:")) {
      return undefined;
    }
    const payload = trimmed.startsWith("data:") ? trimmed.slice(5).trimStart() : trimmed;
    if (!payload) return undefined;
    dataEventCount += 1;
    return classifySsePayload(payload);
  };

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (callerSignal?.aborted) {
        await reader.cancel().catch(() => {});
        return {
          ok: false,
          classification: { retryable: false, category: "aborted", reason: "Aborted by caller" },
        };
      }

      if (done) {
        const trailing = pendingLine + decoder.decode();
        if (trailing.trim()) {
          const check = inspectLine(trailing);
          if (check?.kind === "error") {
            if (check.classification.retryable) {
              return { ok: false, classification: check.classification };
            }
            return {
              ok: true,
              response: buildPassthroughResponse(response, bufferedChunks, reader, true),
            };
          }
          if (check?.kind === "meaningful_delta") sawMeaningfulDelta = true;
          if (check?.kind === "role_only") sawRoleOnly = true;
        }

        if (timedOut) {
          return {
            ok: false,
            classification: {
              retryable: true,
              category: "timeout",
              reason: `Timed out waiting ${config.firstTokenTimeoutMs}ms for first NIM token`,
            },
          };
        }

        if (!sawMeaningfulDelta && (dataEventCount === 0 || sawRoleOnly)) {
          return {
            ok: false,
            classification: {
              retryable: true,
              category: "network",
              reason: sawRoleOnly
                ? "SSE stream closed after role header with no tokens"
                : "SSE stream ended cleanly with empty body before first token",
            },
          };
        }

        return {
          ok: true,
          response: buildPassthroughResponse(response, bufferedChunks, reader, true),
        };
      }

      if (value && value.byteLength > 0) {
        bufferedChunks.push(value);
        bufferedBytes += value.byteLength;
        pendingLine += decoder.decode(value, { stream: true });

        let newlineIdx: number;
        while ((newlineIdx = pendingLine.indexOf("\n")) !== -1) {
          const completeLine = pendingLine.slice(0, newlineIdx);
          pendingLine = pendingLine.slice(newlineIdx + 1);
          const check = inspectLine(completeLine);
          if (!check) continue;

          if (check.kind === "error") {
            if (check.classification.retryable) {
              await reader.cancel().catch(() => {});
              return { ok: false, classification: check.classification };
            }
            // Permanent API error delivered via SSE -> pass directly through to OpenCode.
            return {
              ok: true,
              response: buildPassthroughResponse(response, bufferedChunks, reader, false),
            };
          }

          if (check.kind === "meaningful_delta") {
            return {
              ok: true,
              response: buildPassthroughResponse(response, bufferedChunks, reader, false),
            };
          }

          if (check.kind === "role_only") {
            sawRoleOnly = true;
          }
        }

        if (bufferedBytes >= MAX_SSE_PREBUFFER_BYTES) {
          return {
            ok: true,
            response: buildPassthroughResponse(response, bufferedChunks, reader, false),
          };
        }
      }
    }
  } catch (err) {
    await reader.cancel().catch(() => {});
    return {
      ok: false,
      classification: classifyTransportError(err, callerSignal, timedOut),
    };
  } finally {
    if (timer) clearTimeout(timer);
    callerSignal?.removeEventListener("abort", onCallerAbort);
  }
}

export function resolveRequestPriorityAndMaxRetries(
  agentHint: string,
  config: NimResilienceConfig
): { priority: number; maxRetries: number } {
  if (agentHint === "title" || agentHint === "summary" || agentHint === "compaction_title") {
    return {
      priority: 2,
      maxRetries: Math.min(config.backgroundMaxRetries, config.maxRetries),
    };
  }
  return {
    priority: 0,
    maxRetries: config.maxRetries,
  };
}

export function createNimResilienceFetch(options: ResilientFetchOptions = {}): FetchLike {
  const baseFetch: FetchLike = options.baseFetch ?? ((input, init) => fetch(input, init));
  const configProvider = options.configProvider ?? (() => loadNimConfig());
  const nowFn = options.now ?? (() => Date.now());
  const sleepFn = options.sleep ?? sleepWithAbort;
  const randomFn = options.random ?? Math.random;
  const scheduler = options.scheduler ?? new NimTrafficScheduler(nowFn, sleepFn);
  const log = options.logger ?? (() => {});
  const notify = options.onNotice ?? (() => {});

  return async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const config = configProvider();
    const req = await materializeRequest(input, init);
    if (!config.enabled) {
      return baseFetch(req.url, {
        method: req.method,
        headers: req.headers,
        body: req.bodyBytes,
        signal: req.signal,
      });
    }

    const authApiKey = options.getApiKey ? (await options.getApiKey().catch(() => undefined))?.trim() : undefined;
    const envApiKey = process.env.NVIDIA_API_KEY?.trim() || undefined;

    const { priority, maxRetries } = resolveRequestPriorityAndMaxRetries(req.agentHint, config);
    const startMs = nowFn();
    let lastError: Error | undefined;
    let lastResponse: Response | undefined;
    let attempt = 0;

    while (true) {
      if (req.signal?.aborted) {
        throw new DOMException("Aborted", "AbortError");
      }

      const attemptResult = await scheduler.withSlot(priority, config, req.signal, async () => {
        await scheduler.waitForPacingTurn(config, req.signal);
        const attemptHeaders = new Headers(req.headers);
        if (authApiKey) {
          attemptHeaders.set("authorization", `Bearer ${authApiKey}`);
        } else if (!attemptHeaders.has("authorization") && envApiKey) {
          attemptHeaders.set("authorization", `Bearer ${envApiKey}`);
        }

        const attemptController = new AbortController();
        let attemptTimedOut = false;
        const attemptTimer =
          config.attemptHeaderTimeoutMs > 0
            ? setTimeout(() => {
                attemptTimedOut = true;
                attemptController.abort(new Error("NVIDIA NIM attempt header timeout"));
              }, config.attemptHeaderTimeoutMs)
            : undefined;

        const onCallerAbort = () => attemptController.abort(req.signal?.reason);
        req.signal?.addEventListener("abort", onCallerAbort, { once: true });

        try {
          const response = await baseFetch(req.url, {
            method: req.method,
            headers: attemptHeaders,
            body: req.bodyBytes,
            signal: attemptController.signal,
          });
          if (attemptTimer) clearTimeout(attemptTimer);
          req.signal?.removeEventListener("abort", onCallerAbort);

          if (!response.ok) {
            const bodyText = await response.text().catch(() => "");
            const classification = classifyHttpError(response.status, bodyText, response.headers, nowFn());
            return {
              kind: "http_error" as const,
              classification,
              response: new Response(bodyText, {
                status: response.status,
                statusText: response.statusText,
                headers: response.headers,
              }),
            };
          }

          const contentType = (response.headers.get("content-type") || "").toLowerCase();
          if (contentType.includes("text/event-stream")) {
            const guarded = await guardSseResponse(response, config, req.signal);
            if (!guarded.ok) {
              return {
                kind: "sse_error" as const,
                classification: guarded.classification,
              };
            }
            scheduler.recordSuccess(config, response.headers);
            return { kind: "success" as const, response: guarded.response };
          }

          scheduler.recordSuccess(config, response.headers);
          return { kind: "success" as const, response };
        } catch (err) {
          if (attemptTimer) clearTimeout(attemptTimer);
          req.signal?.removeEventListener("abort", onCallerAbort);
          const classification = classifyTransportError(err, req.signal, attemptTimedOut);
          return {
            kind: "transport_error" as const,
            classification,
            error: err instanceof Error ? err : new Error(String(err)),
          };
        }
      });

      if (attemptResult.kind === "success") {
        if (attempt > 0) {
          log("info", `Recovered NIM request on attempt ${attempt + 1} (${req.agentHint || "primary"}).`);
        }
        return attemptResult.response;
      }

      const classification = attemptResult.classification;
      if (attemptResult.kind === "http_error") {
        lastResponse = attemptResult.response;
        lastError = undefined;
      } else if (attemptResult.kind === "transport_error") {
        lastError = attemptResult.error;
        lastResponse = undefined;
      } else {
        lastResponse = undefined;
        lastError = new Error(classification.reason);
      }

      if (classification.category === "aborted" || req.signal?.aborted) {
        throw new DOMException("Aborted", "AbortError");
      }

      if (!classification.retryable) {
        log("warn", `Non-retryable NIM failure (${classification.reason}); returning immediately.`);
        if (lastResponse) return lastResponse;
        throw lastError ?? new Error(classification.reason);
      }

      scheduler.recordFailure(classification, config);

      attempt += 1;
      const elapsedMs = nowFn() - startMs;
      if (attempt > maxRetries || elapsedMs >= config.maxRetryElapsedMs) {
        log(
          "error",
          `Exhausted NIM retries (${attempt - 1}/${maxRetries}, elapsed=${elapsedMs}ms): ${classification.reason}`
        );
        if (classification.category === "auth") {
          notify({
            level: "error",
            title: "NVIDIA NIM Auth Error",
            message: classification.reason,
            sessionID: req.sessionHint,
          });
        }
        if (lastResponse) return lastResponse;
        throw lastError ?? new Error(classification.reason);
      }

      const delayMs = computeBackoffDelayMs(attempt, classification, config, randomFn);

      if (elapsedMs + delayMs > config.maxRetryElapsedMs) {
        log(
          "error",
          `Retry budget exhausted before next wait (${elapsedMs + delayMs}ms > ${config.maxRetryElapsedMs}ms): ${classification.reason}`
        );
        if (lastResponse) return lastResponse;
        throw lastError ?? new Error(classification.reason);
      }

      log("warn", `Retry ${attempt}/${maxRetries} in ${Math.round(delayMs / 100) / 10}s (${classification.reason})`);

      if (priority === 0 && (attempt === 1 || attempt % 3 === 0)) {
        const secs = Math.max(1, Math.round(delayMs / 1000));
        notify({
          level: "warning",
          title: "NVIDIA NIM Resilience",
          message: `${classification.reason}. Retry ${attempt}/${maxRetries} in ${secs}s...`,
          sessionID: req.sessionHint,
        });
      }

      await sleepFn(delayMs, req.signal);
    }
  };
}
