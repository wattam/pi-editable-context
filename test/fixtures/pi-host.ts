import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { TestContext } from "node:test";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import {
    createAssistantMessageEventStream, fauxAssistantMessage, fauxProvider, fauxToolCall, getCurrentSystemMessage, getCurrentSystemPrompt, getCurrentTools,
    type AssistantMessage, type AssistantMessageEventStream, type FauxModelDefinition, type ImageContent, type Provider, type TextContent,
    type TranscriptContext,
} from "@earendil-works/pi-ai";
import {
    createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager,
    type ExtensionFactory, type ExtensionUIContext, type SessionStartEvent, type ToolDefinition,
} from "@earendil-works/pi-coding-agent";

export const MESSAGES_EVENT = "pi-editable-context:messages";
export const TOOL = "fixture_tool";
const MODEL = "fixture-chat";
export const TEXT_MODEL = "fixture-text";
const WINDOW = 100_000;
/** A valid 1x1 PNG. */
export const PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";

type Workspace = ReturnType<typeof workspace>;
type ToolOutput = string | (TextContent | ImageContent)[];
export type Pi = Awaited<ReturnType<typeof startPi>>;

export function workspace(t: TestContext) {
    const root = mkdtempSync(join(tmpdir(), "pi-editable-context-test-"));
    const agentDir = join(root, "agent");
    const cwd = join(root, "project");
    const sessionDir = join(root, "sessions");
    for (const dir of [agentDir, cwd, sessionDir]) mkdirSync(dir);
    const cleanups: (() => Promise<void>)[] = [];
    t.after(async () => {
        try {
            for (const cleanup of cleanups.reverse()) await cleanup();
        } finally {
            rmSync(root, { recursive: true, force: true });
        }
    });
    return { root, agentDir, cwd, sessionDir, cleanups };
}

export function sha256(text: string): string {
    return createHash("sha256").update(text).digest("hex");
}

/** Paths the spec defines for a session file. */
export function specPaths(sessionFile: string) {
    const base = sessionFile.replace(/\.jsonl$/, "");
    return {
        base,
        file: `${base}.context.json`,
        rejected: `${base}.context.rejected.json`,
        images: `${base}.context-images`,
        archive: (leafId: string) => `${base}.context.${leafId}.json`,
    };
}

export function readMessages(path: string): AgentMessage[] {
    const parsed = JSON.parse(readFileSync(path, "utf8")) as { messages: AgentMessage[] };
    assert.ok(Array.isArray(parsed.messages), `${path} holds a messages array`);
    return parsed.messages;
}

function writeMessages(path: string, messages: unknown[]): void {
    writeFileSync(path, JSON.stringify({ messages }, null, 4));
}

/** Visible text of a Pi or LLM message, with image blocks rendered as `[image]`. */
export function textOf(message: object): string {
    const { content } = message as { content?: unknown };
    if (typeof content === "string") return content;
    if (!Array.isArray(content)) return "";
    return content.map((block: { type: string; text?: string; thinking?: string; name?: string }) => {
        if (block.type === "text") return block.text ?? "";
        if (block.type === "toolCall") return `[toolCall ${block.name}]`;
        if (block.type === "image") return "[image]";
        return "";
    }).join("\n");
}

export function harnessLines(messages: AgentMessage[]): string[] {
    return messages.filter((message) => message.role === "user").map(textOf).filter((text) => text.startsWith("[harness]"));
}

/** The request's messages without Pi's leading system message and prompt patches. */
export function conversation(request: TranscriptContext) {
    return request.messages.filter((message) => message.role !== "system");
}

export function systemPrompt(request: TranscriptContext): string {
    return getCurrentSystemPrompt(request.messages);
}

export function systemMessage(request: TranscriptContext) {
    const message = getCurrentSystemMessage(request.messages);
    assert.ok(message, "the request declares a system message");
    return message;
}

export function tools(request: TranscriptContext) {
    return getCurrentTools(request.messages);
}

export function call(step: string, id: string): AssistantMessage {
    return fauxAssistantMessage(fauxToolCall(TOOL, { step }, { id }), { stopReason: "toolUse" });
}

export function reply(text: string): AssistantMessage {
    return fauxAssistantMessage(text);
}

export function failure(errorMessage: string): AssistantMessage {
    return fauxAssistantMessage([], { stopReason: "error", errorMessage });
}

const NO_USAGE = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } };

/** Stands in for a provider wire: replaces the reported HTTP status (`null` reports none) and can drop usage reports. */
function wire(provider: Provider, options: { status?: number | null; noUsage?: boolean }): Provider {
    if (options.status === undefined && !options.noUsage) return provider;
    type Stream = (model: never, context: never, streamOptions?: { onResponse?: (response: { status: number }, model: never) => unknown }) => AssistantMessageEventStream;
    const adapt = (stream: Stream): Stream => (model, context, streamOptions) => {
        const onResponse = streamOptions?.onResponse;
        const reported = options.status === undefined ? onResponse
            : options.status === null ? undefined
            : (response: { status: number }, responseModel: never) => onResponse?.({ ...response, status: options.status as number }, responseModel);
        const inner = stream(model, context, { ...streamOptions, onResponse: reported });
        if (!options.noUsage) return inner;
        const outer = createAssistantMessageEventStream();
        void (async () => {
            for await (const event of inner) {
                if (event.type === "done") event.message.usage = structuredClone(NO_USAGE);
                if (event.type === "error") event.error.usage = structuredClone(NO_USAGE);
                outer.push(event);
            }
            outer.end();
        })();
        return outer;
    };
    return { ...provider, stream: adapt(provider.stream as Stream) as Provider["stream"], streamSimple: adapt(provider.streamSimple as Stream) as Provider["streamSimple"] };
}

/** Collects what Pi writes to a process stream while `run` executes. */
export async function captureOutput(stream: "stdout" | "stderr", run: () => Promise<unknown>): Promise<string> {
    const target = process[stream];
    const write = target.write;
    let output = "";
    target.write = ((chunk: string | Uint8Array, ...rest: unknown[]) => {
        output += typeof chunk === "string" ? chunk : Buffer.from(chunk).toString("utf8");
        const callback = rest.find((value) => typeof value === "function") as (() => void) | undefined;
        callback?.();
        return true;
    }) as typeof target.write;
    try {
        await run();
    } finally {
        target.write = write;
    }
    return output;
}

export async function eventually(check: () => boolean, message: string): Promise<void> {
    for (let attempt = 0; attempt < 200; attempt++) {
        if (check()) return;
        await new Promise((resolve) => setTimeout(resolve, 10));
    }
    assert.fail(message);
}

export async function startPi(t: TestContext, options: {
    paths?: Workspace;
    sessionManager?: SessionManager;
    settings?: Record<string, unknown>;
    models?: FauxModelDefinition[];
    model?: string;
    hasUI?: boolean;
    enabled?: boolean;
    before?: ExtensionFactory;
    extensionPaths?: string[];
    reason?: SessionStartEvent["reason"];
    status?: number | null;
    noUsage?: boolean;
} = {}) {
    const paths = options.paths ?? workspace(t);
    const { agentDir, cwd, sessionDir, cleanups } = paths;
    const settingsManager = SettingsManager.inMemory({
        cacheWarming: "off",
        retry: { enabled: false },
        compaction: { enabled: true, reserveTokens: 16_384, keepRecentTokens: 8 },
        ...options.settings,
    });
    const events: { sessionId: string; messages: AgentMessage[] }[] = [];
    const compactions: string[] = [];
    const actions = new Map<string, () => ToolOutput | Promise<ToolOutput>>();
    const tool: ToolDefinition = {
        name: TOOL, label: TOOL, description: "Run a fixture step.",
        parameters: { type: "object", properties: { step: { type: "string" } }, required: ["step"] } as unknown as ToolDefinition["parameters"],
        async execute(_id, input) {
            const { step } = input as { step: string };
            const action = actions.get(step);
            assert.ok(action, `no fixture action for ${step}`);
            const output = await action();
            return { content: typeof output === "string" ? [{ type: "text", text: output }] : output, details: {} };
        },
    };
    const extensionFactories: ExtensionFactory[] = [
        (pi) => {
            pi.events.on(MESSAGES_EVENT, (data) => { events.push(structuredClone(data) as (typeof events)[number]); });
            pi.on("session_before_compact", (event) => { compactions.push(event.reason); });
        },
    ];
    if (options.before) extensionFactories.push(options.before);
    if (options.enabled !== false) extensionFactories.push((await import("../../index.ts")).default);
    const resourceLoader = new DefaultResourceLoader({
        cwd, agentDir, settingsManager, extensionFactories, additionalExtensionPaths: options.extensionPaths, noSkills: true, noThemes: true, noPromptTemplates: true, noContextFiles: true,
        appendSystemPrompt: ["fixture leading instruction"],
    });
    await resourceLoader.reload();
    const runtime = await ModelRuntime.create({
        authPath: join(agentDir, "auth.json"), modelsPath: null, allowModelNetwork: false, refreshOnCreate: false,
    });
    const faux = fauxProvider({
        provider: "fixture",
        models: options.models ?? [
            { id: MODEL, contextWindow: WINDOW, input: ["text", "image"] },
            { id: TEXT_MODEL, contextWindow: WINDOW, input: ["text"] },
        ],
    });
    runtime.registerNativeProvider(wire(faux.provider, options));
    const model = faux.getModel(options.model ?? faux.models[0].id);
    assert.ok(model);
    const sessionManager = options.sessionManager ?? SessionManager.create(cwd, sessionDir);
    const { session, extensionsResult } = await createAgentSession({
        cwd, agentDir, settingsManager, resourceLoader, sessionManager, modelRuntime: runtime, model,
        customTools: [tool], noTools: "builtin",
        sessionStartEvent: { type: "session_start", reason: options.reason ?? "startup" },
    });
    assert.deepEqual(extensionsResult.errors, []);
    let closed = false;
    async function close() {
        if (closed) return;
        closed = true;
        try {
            await session.abort();
            await session.extensionRunner.emit({ type: "session_shutdown", reason: "quit" });
        } finally {
            session.dispose();
        }
    }
    cleanups.push(close);
    const notices: { message: string; level?: string }[] = [];
    const errors: unknown[] = [];
    const hasUI = options.hasUI !== false;
    await session.bindExtensions({
        mode: hasUI ? "tui" : "print",
        uiContext: hasUI ? ({ notify(message, level) { notices.push({ message, level }); } } as ExtensionUIContext) : undefined,
        onError(error) { errors.push(error); },
    });
    const requests: TranscriptContext[] = [];

    /** Sends one user prompt; each response answers one model request in order. */
    async function prompt(text: string, ...responses: AssistantMessage[]) {
        const first = requests.length;
        faux.setResponses(responses.map((response) => (context: TranscriptContext) => {
            requests.push(structuredClone(context));
            return response;
        }));
        await session.prompt(text);
        await session.waitForIdle();
        assert.deepEqual(errors, []);
        assert.equal(requests.length - first, responses.length, "each scripted response answered one request");
        return requests.slice(first);
    }

    function contextPaths() {
        const file = sessionManager.getSessionFile();
        assert.ok(file, "the session has a file");
        return specPaths(file);
    }

    return {
        session, manager: sessionManager, faux, paths, requests, notices, events, compactions, actions, prompt, close,
        get contextPaths() { return contextPaths(); },
        readContext: () => readMessages(contextPaths().file),
        writeContext: (messages: unknown[]) => writeMessages(contextPaths().file, messages),
        get warnings() { return notices.filter((notice) => notice.level === "warning").map((notice) => notice.message); },
    };
}

/** Pi session entries hold the raw history, never the edited context. */
export function sessionText(pi: Pi): string {
    const file = pi.manager.getSessionFile();
    assert.ok(file && existsSync(file));
    return readFileSync(file, "utf8");
}
