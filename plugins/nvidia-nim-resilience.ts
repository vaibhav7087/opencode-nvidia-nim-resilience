import fs from "node:fs/promises";
import path from "node:path";
import type { Plugin } from "@opencode-ai/plugin";
import {
  classifyGenericError,
  createFileLogger,
  createNimResilienceFetch,
  getDefaultLogPath,
  loadNimConfig,
  NimTrafficScheduler,
  type NimResilienceConfig,
  type NoticeEvent,
} from "../lib/nvidia-nim-core.ts";

interface SessionTrackState {
  providerID: string;
  modelID: string;
  turnHadError: boolean;
  midStreamResumeCount: number;
  lastToastAt: number;
  pendingResumeTimer?: ReturnType<typeof setTimeout>;
}

interface GlobalRuntime {
  scheduler: NimTrafficScheduler;
  logger: (level: "info" | "warn" | "error", msg: string) => void;
  sessionStates: Map<string, SessionTrackState>;
  lastGlobalToastAt: number;
}

const GLOBAL_RUNTIME_SYMBOL = Symbol.for("opencode.nvidiaNimResilience.singleKey.runtime.v1");

function safeLoopID(value: string): string {
  return String(value || "job").replace(/[^a-zA-Z0-9_.-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 80) || "job";
}

function extractProviderID(hookInput: unknown): string {
  if (!hookInput || typeof hookInput !== "object") return "";
  const obj = hookInput as Record<string, any>;
  return String(obj.provider?.info?.id ?? obj.provider?.id ?? obj.model?.providerID ?? "").trim();
}

function extractModelID(hookInput: unknown): string {
  if (!hookInput || typeof hookInput !== "object") return "";
  const obj = hookInput as Record<string, any>;
  return String(obj.model?.id ?? obj.model?.modelID ?? "").trim();
}

async function sdkCallCompat<T = any>(
  fn: ((args: any) => Promise<any>) | undefined,
  ...argVariants: unknown[]
): Promise<T | undefined> {
  if (typeof fn !== "function") return undefined;
  let lastErr: unknown;
  for (const args of argVariants) {
    try {
      const res = await fn(args);
      if (res && typeof res === "object" && "error" in res && res.error) {
        lastErr = res.error;
        continue;
      }
      return (res && typeof res === "object" && "data" in res ? res.data : res) as T;
    } catch (err) {
      lastErr = err;
    }
  }
  if (lastErr) throw lastErr;
  return undefined;
}

async function hasActiveLoopJobInDir(rootDir: string | undefined, sessionID: string): Promise<boolean> {
  if (!rootDir) return false;
  const target = path.join(rootDir, ".opencode", "opencode-loop", `${safeLoopID(sessionID)}.json`);
  try {
    const content = await fs.readFile(target, "utf8");
    const parsed = JSON.parse(content) as { jobs?: Array<Record<string, unknown>> };
    const jobs = Array.isArray(parsed.jobs) ? parsed.jobs : [];
    return jobs.some((job) => {
      if (!job || typeof job !== "object") return false;
      if (job.enabled === false) return false;
      if (job.paused === true) return false;
      if (typeof job.goalStatus === "string" && job.goalStatus !== "active") return false;
      return true;
    });
  } catch {
    return false;
  }
}

async function isLoopManagedSession(directory: string, worktree: string, sessionID: string): Promise<boolean> {
  if (await hasActiveLoopJobInDir(directory, sessionID)) return true;
  if (worktree && worktree !== directory && (await hasActiveLoopJobInDir(worktree, sessionID))) return true;
  return false;
}

function getOrCreateRuntime(): GlobalRuntime {
  const g = globalThis as Record<symbol, GlobalRuntime | undefined>;
  const existing = g[GLOBAL_RUNTIME_SYMBOL];
  if (existing) return existing;

  const scheduler = new NimTrafficScheduler();
  const logger = createFileLogger(getDefaultLogPath(), () => loadNimConfig().enableLogging);
  const created: GlobalRuntime = {
    scheduler,
    logger,
    sessionStates: new Map(),
    lastGlobalToastAt: 0,
  };
  g[GLOBAL_RUNTIME_SYMBOL] = created;
  return created;
}

export const NvidiaNimResiliencePlugin: Plugin = async (input) => {
  const { client, directory, worktree } = input;
  const runtime = getOrCreateRuntime();
  const getConfig = (): NimResilienceConfig => loadNimConfig();

  const getOrInitSessionState = (sessionID: string): SessionTrackState => {
    let st = runtime.sessionStates.get(sessionID);
    if (!st) {
      st = {
        providerID: "",
        modelID: "",
        turnHadError: false,
        midStreamResumeCount: 0,
        lastToastAt: 0,
      };
      runtime.sessionStates.set(sessionID, st);
    }
    return st;
  };

  const showNotice = async (notice: NoticeEvent): Promise<void> => {
    const cfg = getConfig();
    if (!cfg.showToasts) return;
    const now = Date.now();
    if (notice.level !== "error") {
      if (notice.sessionID) {
        const st = getOrInitSessionState(notice.sessionID);
        if (now - st.lastToastAt < 12000) return;
        st.lastToastAt = now;
      } else if (now - runtime.lastGlobalToastAt < 12000) {
        return;
      }
      runtime.lastGlobalToastAt = now;
    }

    try {
      const variant = notice.level === "error" ? "error" : notice.level === "warning" ? "warning" : "info";
      const duration = notice.level === "error" ? 7000 : 4500;
      const tui = (client as any)?.tui;
      await sdkCallCompat(
        tui?.showToast?.bind(tui),
        { body: { title: notice.title, message: notice.message, variant, duration } },
        { title: notice.title, message: notice.message, variant, duration }
      );
    } catch {
      // Ignore TUI toast failures in headless/non-TUI runs.
    }
  };

  return {
    auth: {
      provider: "nvidia",
      methods: [
        {
          type: "api",
          label: "NVIDIA NIM API Key",
        },
      ],
      loader: async (getAuth) => {
        const cfg = getConfig();
        const initialAuth = await getAuth().catch(() => undefined);
        const authKey = initialAuth?.type === "api" ? initialAuth.key?.trim() || undefined : undefined;
        const envKey = process.env.NVIDIA_API_KEY?.trim() || undefined;
        const effectiveInitialKey = authKey ?? envKey;

        if (!cfg.enabled) {
          return effectiveInitialKey ? { apiKey: effectiveInitialKey } : {};
        }

        const resilientFetch = createNimResilienceFetch({
          getApiKey: async () => {
            const auth = await getAuth().catch(() => undefined);
            const key = auth?.type === "api" ? auth.key?.trim() : undefined;
            return key || process.env.NVIDIA_API_KEY?.trim() || undefined;
          },
          configProvider: getConfig,
          scheduler: runtime.scheduler,
          logger: runtime.logger,
          onNotice: (notice) => {
            void showNotice(notice);
          },
        });

        runtime.logger(
          "info",
          `Initialized NVIDIA NIM resilience (rpm=${cfg.rpmLimit}, concurrent=${cfg.maxConcurrent}, maxRetries=${cfg.maxRetries})`
        );

        return {
          ...(effectiveInitialKey ? { apiKey: effectiveInitialKey } : {}),
          headerTimeout: false,
          chunkTimeout: cfg.chunkTimeoutMs,
          fetch: resilientFetch,
        };
      },
    },

    "chat.headers": async (hookInput, output) => {
      if (extractProviderID(hookInput) !== "nvidia") return;
      output.headers["x-opencode-nim-agent"] = hookInput.agent || "default";
      if (hookInput.sessionID) output.headers["x-opencode-nim-session"] = hookInput.sessionID;
      const modelID = extractModelID(hookInput);
      if (modelID) output.headers["x-opencode-nim-model"] = modelID;
    },

    "chat.params": async (hookInput) => {
      if (!hookInput?.sessionID) return;
      const st = getOrInitSessionState(hookInput.sessionID);
      st.providerID = extractProviderID(hookInput);
      st.modelID = extractModelID(hookInput);
      if (st.providerID === "nvidia") {
        st.turnHadError = false;
        if (st.pendingResumeTimer) {
          clearTimeout(st.pendingResumeTimer);
          st.pendingResumeTimer = undefined;
        }
      }
    },

    event: async ({ event }) => {
      if (event.type === "session.status") {
        const props = event.properties as { sessionID?: string; status?: { type?: string } };
        const sessionID = props?.sessionID;
        if (!sessionID) return;
        const st = runtime.sessionStates.get(sessionID);
        if (!st || st.providerID !== "nvidia") return;

        if (props.status?.type === "busy") {
          if (st.pendingResumeTimer) {
            clearTimeout(st.pendingResumeTimer);
            st.pendingResumeTimer = undefined;
          }
        } else if (props.status?.type === "idle" && !st.turnHadError && !st.pendingResumeTimer) {
          st.midStreamResumeCount = 0;
        }
        return;
      }

      if (event.type === "session.idle") {
        const props = event.properties as { sessionID?: string };
        const sessionID = props?.sessionID;
        if (!sessionID) return;
        const st = runtime.sessionStates.get(sessionID);
        if (st && st.providerID === "nvidia" && !st.turnHadError && !st.pendingResumeTimer) {
          st.midStreamResumeCount = 0;
        }
        return;
      }

      if (event.type === "session.error") {
        const props = event.properties as { sessionID?: string; error?: unknown };
        const sessionID = props?.sessionID;
        if (!sessionID) return;
        const st = runtime.sessionStates.get(sessionID);
        if (!st || st.providerID !== "nvidia") return;

        st.turnHadError = true;
        const cfg = getConfig();
        if (!cfg.enabled || !cfg.autoResumeOnMidStreamError) return;

        const classification = classifyGenericError(props.error);
        if (!classification.retryable) return;

        if (await isLoopManagedSession(directory, worktree, sessionID)) return;

        try {
          const sessionApi = (client as any)?.session;
          const sessionInfo = await sdkCallCompat<Record<string, any>>(
            sessionApi?.get?.bind(sessionApi),
            { path: { id: sessionID } },
            { path: { sessionID } },
            { sessionID }
          );
          if (sessionInfo?.parentID) return;
        } catch {
          return;
        }

        if (st.midStreamResumeCount >= cfg.maxMidStreamResumes) {
          runtime.logger(
            "warn",
            `Mid-stream auto-resume limit (${cfg.maxMidStreamResumes}) reached for session ${sessionID}.`
          );
          return;
        }

        if (st.pendingResumeTimer) {
          clearTimeout(st.pendingResumeTimer);
          st.pendingResumeTimer = undefined;
        }

        st.midStreamResumeCount += 1;
        const resumeAttempt = st.midStreamResumeCount;
        st.pendingResumeTimer = setTimeout(async () => {
          st.pendingResumeTimer = undefined;
          if (!st.turnHadError) return;
          runtime.logger(
            "info",
            `Auto-resuming NIM session ${sessionID} after mid-stream interruption (resume ${resumeAttempt}/${cfg.maxMidStreamResumes}).`
          );
          void showNotice({
            level: "info",
            title: "NVIDIA NIM Auto-Resume",
            message: `Resuming session after transient stream drop (${resumeAttempt}/${cfg.maxMidStreamResumes})...`,
            sessionID,
          });
          try {
            st.turnHadError = false;
            const resumeParts = [
              {
                type: "text",
                text: "The NVIDIA NIM response stream was interrupted mid-turn by a transient upstream error. Check the current workspace/file state and continue cleanly from where you left off without repeating completed work.",
              },
            ];
            const sessionApi = (client as any)?.session;
            await sdkCallCompat(
              sessionApi?.promptAsync?.bind(sessionApi),
              { path: { id: sessionID }, body: { parts: resumeParts } },
              { sessionID, parts: resumeParts }
            );
          } catch (err) {
            runtime.logger("error", `Failed auto-resuming NIM session ${sessionID}: ${String(err)}`);
          }
        }, cfg.autoResumeDelayMs);
      }
    },
  };
};
