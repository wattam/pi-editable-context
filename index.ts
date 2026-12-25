import { createHash } from "node:crypto";
import { access, copyFile, lstat, mkdir, readFile, rename, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, isAbsolute, join, resolve } from "node:path";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { isContextOverflow, type Api, type AssistantMessage, type ImageContent, type Model, type Usage } from "@earendil-works/pi-ai";
import { detectSupportedImageMimeTypeFromFile, resizeImage, type ExtensionAPI, type ExtensionContext } from "@earendil-works/pi-coding-agent";

const MESSAGES_EVENT = "pi-editable-context:messages";
const SECTION_TAG = "context_management";
const WARN_RATIO = 0.85;
const DEFAULT_IMAGE_MAX_BYTES = 4.5 * 1024 * 1024;
type FieldCheck = (value: unknown) => boolean;
const isString: FieldCheck = (value) => typeof value === "string";
const isNumber: FieldCheck = (value) => typeof value === "number" && Number.isFinite(value);
const isBoolean: FieldCheck = (value) => typeof value === "boolean";
const USAGE_FIELDS = ["input", "output", "cacheRead", "cacheWrite"];
const STOP_REASONS = ["pending", "stop", "length", "toolUse", "error", "aborted", "deferred"];
const REQUIRED = new Map<string, Record<string, FieldCheck | null>>([
    ["user", { content: null }],
    ["assistant", { content: null, api: isString, provider: isString, model: isString, usage: isUsage, stopReason: (value) => typeof value === "string" && STOP_REASONS.includes(value) }],
    ["toolResult", { toolCallId: isString, toolName: isString, content: null, isError: isBoolean }],
    ["custom", { customType: isString, content: null, display: isBoolean }],
    ["compactionSummary", { summary: isString, tokensBefore: isNumber }],
    ["branchSummary", { summary: isString, fromId: (value) => value === null || isString(value) }],
    ["bashExecution", { command: isString, output: isString, cancelled: isBoolean, truncated: isBoolean }],
]);
/** Roles whose content may hold image blocks. */
const IMAGE_ROLES = ["user", "toolResult", "custom"];
/** Provider errors that reject the transcript itself: tool pairing, thinking signatures, and images. */
const TRANSCRIPT_REJECTION = new RegExp([
    "`tool_use` ids were found without `tool_result` blocks",
    "unexpected `tool_use_id`",
    "No tool output found for function call",
    "No tool call found for function call output",
    "must be followed by tool messages responding to each",
    "must be a response to a preced(?:e)?ing message with 'tool_calls'",
    "number of function response parts",
    "not the same number of function calls and responses",
    "Invalid `signature` in `thinking` block",
    "thinking.{0,40}signature",
    "encrypted content.{0,80}could not be verified",
    "Could not process image",
    "invalid image",
    "image.{0,40}(?:too large|exceeds|not supported|could not be decoded)",
].join("|"), "i");
const IMAGE_EXTENSIONS: Record<string, string> = { "image/png": "png", "image/jpeg": "jpg", "image/gif": "gif", "image/webp": "webp" };

type Block = Record<string, unknown>;
type Loose = Record<string, unknown>;

export interface ContextPaths {
    base: string;
    file: string;
    state: string;
    rejected: string;
    images: string;
    tempDir?: string;
}

export function contextPaths(sessionFile: string | undefined, sessionId: string, tempDir = tmpdir()): ContextPaths {
    const directory = sessionFile === undefined ? resolve(tempDir, `pi-editable-context-${sha256(sessionId)}`) : undefined;
    const base = directory ? join(directory, "session") : resolve(sessionFile!).replace(/\.jsonl$/, "");
    return {
        base,
        file: `${base}.context.json`,
        state: `${base}.context.state.json`,
        rejected: `${base}.context.rejected.json`,
        images: `${base}.context-images`,
        ...(directory ? { tempDir: directory } : {}),
    };
}

type ContextMessage = { message: AgentMessage; source?: string };
type Snapshot = { items: ContextMessage[]; entryId: string | null };
type HarnessEntry = { message: AgentMessage; after: string | null };

type SyncState = {
    version: 2;
    current: Snapshot & { hash: string };
    lastAccepted?: Snapshot;
    harness: HarnessEntry[];
    /** The pre-edit context, kept up to date until the first request uses the edit. */
    beforeEdit?: ContextMessage[];
};

const messagesOf = (items: ContextMessage[]) => items.map(({ message }) => message);

async function readOptional(path: string): Promise<string | undefined> {
    try {
        return await readFile(path, "utf8");
    } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
        return undefined;
    }
}

/** Returns the committed state and whether a sync was interrupted before its final journal write. */
async function readState(paths: ContextPaths): Promise<{ state?: SyncState; interrupted: boolean }> {
    const text = await readOptional(paths.state);
    if (text === undefined) return { interrupted: false };
    let journal: { state?: SyncState; prepared?: SyncState } | undefined;
    try {
        journal = JSON.parse(text);
    } catch {
        return { interrupted: false };
    }
    // The staging file disappears only when the prepared context is renamed into place.
    const staged = journal?.prepared && await lstat(`${paths.file}.stage`).catch((error: NodeJS.ErrnoException) => {
        if (error.code !== "ENOENT") throw error;
        return undefined;
    });
    const committed = journal?.prepared && !staged ? journal.prepared : journal?.state;
    return { state: committed?.version === 2 ? committed : undefined, interrupted: Boolean(journal?.prepared) };
}

async function prepareTempDirectory(path: string): Promise<void> {
    try {
        await mkdir(path, { mode: 0o700 });
    } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
        const info = await lstat(path);
        const uid = process.getuid?.();
        if (!info.isDirectory() || (uid !== undefined && (info.uid !== uid || (info.mode & 0o077) !== 0))) {
            throw new Error(`pi-editable-context: temporary directory is not private: ${path}`);
        }
    }
}

async function writeAtomic(path: string, data: string | Uint8Array): Promise<void> {
    const temporary = `${path}.tmp`;
    await mkdir(dirname(path), { recursive: true });
    try {
        await writeFile(temporary, data, { mode: 0o600 });
        await rename(temporary, path);
    } catch (error) {
        await rm(temporary, { force: true }).catch(() => undefined);
        throw error;
    }
}

function sha256(text: string): string {
    return createHash("sha256").update(text).digest("hex");
}

/** Sync states are never mutated, so each one is stringified once and reused across journal writes. */
const stateTexts = new WeakMap<SyncState, string>();

function stateText(state: SyncState): string {
    let text = stateTexts.get(state);
    if (text === undefined) {
        text = JSON.stringify(state);
        stateTexts.set(state, text);
    }
    return text;
}

function serialize(messages: AgentMessage[]): string {
    return `${JSON.stringify({ messages }, null, 4)}\n`;
}

function isUsage(value: unknown): boolean {
    if (!isObject(value) || !isObject(value.cost)) return false;
    const cost = value.cost;
    return [...USAGE_FIELDS, "totalTokens"].every((field) => isNumber(value[field]))
        && [...USAGE_FIELDS, "total"].every((field) => isNumber(cost[field]));
}

function isObject(value: unknown): value is Loose {
    return value !== null && typeof value === "object" && !Array.isArray(value);
}

/** Applies `convert` to every content block of the messages whose role may hold images. */
async function mapImageBlocks(messages: AgentMessage[], convert: (block: Block) => Promise<Block>): Promise<AgentMessage[]> {
    const converted: AgentMessage[] = [];
    for (const message of messages) {
        const { role, content } = message as unknown as Loose;
        if (!IMAGE_ROLES.includes(role as string) || !Array.isArray(content) || !content.some((block: Block) => block?.type === "image")) {
            converted.push(message);
            continue;
        }
        const blocks: Block[] = [];
        for (const block of content as Block[]) blocks.push(block?.type === "image" ? await convert(block) : block);
        converted.push({ ...message, content: blocks } as unknown as AgentMessage);
    }
    return converted;
}

/** Saves inline image data once per content hash and replaces it with `{ type: "image", path }`. */
export async function externalizeImages(messages: AgentMessage[], imageDir: string): Promise<AgentMessage[]> {
    return mapImageBlocks(messages, async (block) => {
        if (typeof block.data !== "string" || typeof block.mimeType !== "string") return block;
        const ext = IMAGE_EXTENSIONS[block.mimeType] ?? block.mimeType.split("/").at(-1);
        const path = join(imageDir, `${sha256(block.data)}.${ext}`);
        const exists = await access(path).then(() => true, (error: NodeJS.ErrnoException) => {
            if (error.code === "ENOENT") return false;
            throw error;
        });
        if (!exists) {
            await mkdir(imageDir, { recursive: true, mode: 0o700 });
            await writeAtomic(path, Buffer.from(block.data, "base64"));
        }
        return { type: "image", path };
    });
}

/** Turns `{ type: "image", path }` blocks into image content with Pi's MIME and size rules; failures become omission text. */
export async function loadImages(messages: AgentMessage[], options: {
    autoResize: boolean;
    resize?: { maxWidth?: number; maxHeight?: number; maxBytes?: number; jpegQuality?: number };
    cache: Map<string, ImageContent>;
}): Promise<{ messages: AgentMessage[]; errors: string[] }> {
    const { autoResize, resize, cache } = options;
    const errors: string[] = [];
    const load = async (path: string): Promise<ImageContent | string> => {
        const info = await stat(path).catch(() => undefined);
        if (!info?.isFile()) return `image ${path}: missing or unreadable`;
        const key = `${path}\0${info.mtimeMs}\0${info.size}\0${autoResize}\0${JSON.stringify(resize ?? {})}`;
        const cached = cache.get(key);
        if (cached) return cached;
        const mime = await detectSupportedImageMimeTypeFromFile(path).catch(() => undefined);
        if (mime === undefined) return `image ${path}: missing or unreadable`;
        if (mime === null) return `image ${path}: unsupported image type`;
        const bytes = await readFile(path).catch(() => undefined);
        if (!bytes) return `image ${path}: missing or unreadable`;
        let image: ImageContent;
        if (autoResize) {
            const result = await resizeImage(bytes, mime, resize);
            if (!result) return `image ${path}: too large after processing`;
            image = { type: "image", data: result.data, mimeType: result.mimeType };
        } else {
            const data = bytes.toString("base64");
            if (data.length >= (resize?.maxBytes ?? DEFAULT_IMAGE_MAX_BYTES)) return `image ${path}: too large after processing`;
            image = { type: "image", data, mimeType: mime };
        }
        cache.set(key, image);
        return image;
    };
    const loaded = await mapImageBlocks(messages, async (block) => {
        if (typeof block.path !== "string") return block;
        const result = await load(block.path);
        if (typeof result !== "string") return { ...result };
        errors.push(result);
        return { type: "text", text: `[Image omitted: ${result}]` };
    });
    return { messages: loaded, errors };
}

const isText = (block: Block): boolean => block.type === "text" && typeof block.text === "string";
const isPathImage = (block: Block): boolean => block.type === "image" && typeof block.path === "string" && isAbsolute(block.path)
    && Object.keys(block).length === 2;

/** Returns the reason the role's content is malformed, or undefined. */
function contentReason(index: number, role: string, content: unknown): string | undefined {
    if (role === "assistant" || IMAGE_ROLES.includes(role)) {
        if (typeof content === "string" && (role === "user" || role === "custom")) return undefined;
        if (!Array.isArray(content)) return `message ${index}: invalid content`;
        for (const [j, block] of content.entries()) {
            if (!isObject(block)) return `message ${index}: invalid content block ${j}`;
            if (block.type === "image" && !isPathImage(block)) return `message ${index}: image blocks must be {"type": "image", "path": "<absolute path>"}`;
            if (role === "assistant") {
                const valid = isText(block)
                    || (block.type === "thinking" && typeof block.thinking === "string")
                    || (block.type === "toolCall" && typeof block.id === "string" && typeof block.name === "string" && isObject(block.arguments));
                if (!valid) return `message ${index}: invalid content block ${j}`;
            } else if (!isText(block) && !isPathImage(block)) return `message ${index}: invalid content block ${j}`;
        }
    }
    return undefined;
}

/** Both sync hooks run outside tool execution, so the appended batch must be complete. */
function pairingReason(messages: Loose[]): string | undefined {
    const open = new Map<string, number>();
    for (const message of messages) {
        if (message.role === "assistant") {
            if (message.stopReason === "error" || message.stopReason === "aborted") continue;
            for (const block of message.content as Block[]) {
                if (block.type !== "toolCall") continue;
                const id = block.id as string;
                open.set(id, (open.get(id) ?? 0) + 1);
            }
        } else if (message.role === "toolResult") {
            const id = message.toolCallId as string;
            const count = open.get(id);
            if (!count) return `toolResult ${id} has no matching toolCall`;
            if (count === 1) open.delete(id);
            else open.set(id, count - 1);
        }
    }
    const id = open.keys().next();
    return id.done ? undefined : `toolCall ${id.value} has no result`;
}

function imageModelReason(messages: AgentMessage[], model: Model<Api> | undefined): string | undefined {
    if (model?.input.includes("image") === true) return undefined;
    if (messages.some((message) => "content" in message && IMAGE_ROLES.includes(message.role)
        && Array.isArray(message.content) && message.content.some((block) => block.type === "image"))) {
        return `image input not supported by ${model?.id ?? "unknown model"}`;
    }
    return undefined;
}

export function validateMessages(value: unknown, pending: AgentMessage[], model: Model<Api> | undefined): { messages: AgentMessage[] } | { reason: string } {
    if (!isObject(value) || !Array.isArray(value.messages)) return { reason: 'top level must be an object with a "messages" array' };
    const messages = value.messages as Loose[];
    for (const [i, message] of messages.entries()) {
        const role = isObject(message) ? message.role : undefined;
        const checks = typeof role === "string" ? REQUIRED.get(role) : undefined;
        if (!checks) return { reason: `message ${i}: unknown role ${String(role)}` };
        for (const [field, check] of Object.entries({ ...checks, timestamp: isNumber })) {
            if (message[field] === undefined) return { reason: `message ${i} (${role}) lacks ${field}` };
            if (check && !check(message[field])) return { reason: `message ${i} (${role}) has invalid ${field}` };
        }
        const reason = contentReason(i, role as string, message.content);
        if (reason) return { reason };
    }
    const pairing = pairingReason([...messages, ...(pending as unknown as Loose[])]);
    if (pairing) return { reason: pairing };
    const parsed = messages as unknown as AgentMessage[];
    const reason = imageModelReason(parsed, model);
    return reason ? { reason } : { messages: parsed };
}

export function formatTokens(value: number): string {
    if (value < 1_000) return String(value);
    if (value < 1_000_000) return `${(value / 1_000).toFixed(1).replace(/\.0$/, "")}k`;
    return `${(value / 1_000_000).toFixed(1).replace(/\.0$/, "")}m`;
}

export function formatElapsed(ms: number): string {
    const s = Math.floor(ms / 1000);
    const pad = (value: number) => String(value).padStart(2, "0");
    if (s < 60) return `${s}s`;
    if (s < 3600) return `${Math.floor(s / 60)}m ${pad(s % 60)}s`;
    return `${Math.floor(s / 3600)}h ${pad(Math.floor((s % 3600) / 60))}m ${pad(s % 60)}s`;
}

export function reportedUsage(usage: Usage | undefined): boolean {
    return usage !== undefined && usage.input + usage.output + usage.cacheRead + usage.cacheWrite > 0;
}

const requestInput = (usage: Usage): number => usage.input + usage.cacheRead + usage.cacheWrite;

export function formatHarnessLine(
    stats: { round: number; last?: AssistantMessage; window?: number; run: AssistantMessage[]; elapsedMs: number },
    notes: string[],
): string {
    const { round, last, window, run, elapsedMs } = stats;
    const input = last && reportedUsage(last.usage) ? formatTokens(requestInput(last.usage)) : "unknown";
    const limit = window !== undefined && window > 0 ? formatTokens(window) : "unknown";
    const reporting = run.filter((message) => reportedUsage(message.usage)).map((message) => message.usage);
    const sum = (pick: (usage: Usage) => number): number => reporting.reduce((total, usage) => total + pick(usage), 0);
    const total = (pick: (usage: Usage) => number): string => reporting.length > 0 ? formatTokens(sum(pick)) : "unknown";
    const cost = reporting.length > 0 ? `$${sum((usage) => usage.cost.total).toFixed(2)}` : "unknown";
    const line = `[harness] round ${round} | last request ${input} / ${limit} tokens`
        + ` | total in ${total(requestInput)}, out ${total((usage) => usage.output)}, cached ${total((usage) => usage.cacheRead)}`
        + ` | cost ${cost} | ${formatElapsed(elapsedMs)}`;
    return [line, ...notes].join(" | ");
}

export function isTranscriptRejection(message: AssistantMessage, status: number | undefined): boolean {
    return message.stopReason === "error" && !isContextOverflow(message) && (status === undefined || status === 400 || status === 422)
        && TRANSCRIPT_REJECTION.test(message.errorMessage ?? "");
}

export function sectionText(path: string): string {
    return [
        `Your editable context is stored in \`${path}\` as \`{"messages": [...]}\` in Pi's message format. Pi writes it before every request. `
        + "You can edit it to remove, shorten, reorder, or insert anything. If the file changes, your version is what gets sent next, "
        + "followed by any messages added since. Keep every tool call paired with its result. Edit the file with a script, such as `jq` or Node, "
        + "that selects entries by `role`, `toolCallId`, tool name (`name` on `toolCall` blocks, `toolName` on `toolResult` messages), or tool-call "
        + "`arguments`. Do not read the whole file. To drop a tool call, remove its `toolCall` block and its `toolResult` message, and delete any "
        + "assistant message left without content. Good context management reduces overhead and removes irrelevant information so you can stay "
        + "focused and do better work. Replace stale output with the relevant facts and the path to the full output if one exists. "
        + 'To view an image, add `{"type": "image", "path": "<absolute path>"}` to a user message in the file; you will see it on the next request.',
        "After each round, Pi appends one `[harness]` line with the round number, the last request's input size and context window, tokens and cost "
        + "so far, and elapsed time.",
    ].join("\n\n");
}

function warn(ctx: ExtensionContext, message: string): void {
    if (ctx.hasUI) ctx.ui.notify(message, "warning");
    else process.stderr.write(`${message}\n`);
}

function compactionDisabled(path: string): string {
    return `Compaction is disabled by pi-editable-context. Edit ${path} to reduce context.`;
}

export default function piEditableContext(pi: ExtensionAPI): void {
    let paths: ContextPaths | undefined;
    let state: SyncState | undefined;
    let stateExisted = false;
    let notes: string[] = [];
    let run: { round: number; startedAt: number; assistants: AssistantMessage[] } = { round: 0, startedAt: Date.now(), assistants: [] };
    let sent: (Snapshot & { edited: boolean }) | undefined;
    let lastStatus: number | undefined;
    let imageCache = new Map<string, ImageContent>();
    let queue: Promise<unknown> = Promise.resolve();

    /** Runs file syncs one at a time. */
    function exclusive<T>(fn: () => Promise<T>): Promise<T> {
        const result = queue.then(fn);
        queue = result.catch(() => undefined);
        return result;
    }

    function requirePaths(): ContextPaths {
        if (!paths) throw new Error("pi-editable-context: no session has started");
        return paths;
    }

    async function saveState(next: SyncState): Promise<void> {
        await writeAtomic(requirePaths().state, `{"state":${stateText(next)}}`);
        state = next;
        stateExisted = true;
    }

    async function commit(next: Omit<SyncState, "version" | "current">, snapshot: Snapshot): Promise<void> {
        const { file, state: statePath } = requirePaths();
        const text = serialize(messagesOf(snapshot.items));
        const prepared: SyncState = { ...next, version: 2, current: { ...snapshot, hash: sha256(text) } };
        const stage = `${file}.stage`;
        await writeAtomic(stage, text);
        await writeAtomic(statePath, `{${state ? `"state":${stateText(state)},` : ""}"prepared":${stateText(prepared)}}`);
        await rename(stage, file);
        state = prepared;
        await saveState(prepared);
    }

    function project(ctx: ExtensionContext) {
        const branch = ctx.sessionManager.getBranch();
        const order = new Map(branch.map(({ id }, index) => [id, index]));
        const edits = new Map(branch.flatMap((entry) => entry.type === "context_edit" ? [[entry.targetId, entry.replacement]] : []));
        const items = ctx.sessionManager.buildSessionProjection().entries.flatMap(({ sourceEntry, messages }) =>
            messages.filter((message) => message.role !== "system").map((message) => ({ source: sourceEntry.id, message })));
        const position = (id: string | null) => id === null ? -1 : order.get(id) ?? -1;
        return {
            entryId: ctx.sessionManager.getLeafId(),
            position,
            has: (id: string | null) => id === null || order.has(id),
            prune: (base: ContextMessage[]) => base.filter(({ source }) => source === undefined || edits.get(source) !== null),
            after: (id: string | null) => items.filter(({ source }) => position(source) > position(id)),
        };
    }

    async function externalize(items: ContextMessage[]): Promise<ContextMessage[]> {
        const messages = await externalizeImages(messagesOf(items), requirePaths().images);
        return items.map((item, index) => ({ ...item, message: messages[index] }));
    }

    /** Keep source IDs for responses and results even when their visible contents were edited. */
    function editedItems(messages: AgentMessage[], base: ContextMessage[]): ContextMessage[] {
        const key = (message: AgentMessage) => {
            if (message.role === "assistant") return JSON.stringify([message.role, message.timestamp, message.provider, message.responseId]);
            if (message.role === "toolResult") return JSON.stringify([message.role, message.timestamp, message.toolCallId]);
            return undefined;
        };
        const sources = new Map<string, string | undefined>();
        for (const { message, source } of base) {
            const id = key(message);
            if (id !== undefined) sources.set(id, sources.has(id) ? undefined : source);
        }
        return messages.map((message) => {
            const id = key(message);
            return { message, source: id === undefined ? undefined : sources.get(id) };
        });
    }

    function imageOptions(ctx: ExtensionContext) {
        return { autoResize: pi.getSettings().images?.autoResize !== false, resize: ctx.model?.inputLimits?.images?.resize, cache: imageCache };
    }

    async function validateEdit(ctx: ExtensionContext, text: string, pending: AgentMessage[]): Promise<ReturnType<typeof validateMessages>> {
        let parsed: unknown;
        try {
            parsed = JSON.parse(text);
        } catch (error) {
            return { reason: `invalid JSON: ${(error as Error).message}` };
        }
        const result = validateMessages(parsed, pending, ctx.model);
        if ("reason" in result) return result;
        const { errors } = await loadImages(result.messages, imageOptions(ctx));
        return errors.length > 0 ? { reason: errors[0] } : result;
    }

    function rejectEdit(ctx: ExtensionContext, text: string, reason: string): Promise<void> {
        const { rejected } = requirePaths();
        return writeAtomic(rejected, text).then(() => {
            const note = `context edit rejected: ${reason}; previous context restored, your version saved at ${rejected}`;
            notes.push(note);
            warn(ctx, `pi-editable-context: ${note}`);
        });
    }

    async function adoptEdit(ctx: ExtensionContext, text: string | undefined, previous: SyncState | undefined, fresh: ContextMessage[], forRequest: boolean) {
        let base = previous?.current.items ?? [];
        let beforeEdit = previous?.beforeEdit;
        if (previous && text !== undefined && sha256(text) !== previous.current.hash) {
            const result = await validateEdit(ctx, text, messagesOf(fresh));
            if ("reason" in result) await rejectEdit(ctx, text, result.reason);
            else {
                beforeEdit ??= base;
                base = editedItems(result.messages, base);
            }
        }
        if (beforeEdit && forRequest) {
            const messages = messagesOf(base);
            const reason = imageModelReason(messages, ctx.model) ?? (await loadImages(messages, imageOptions(ctx))).errors[0];
            if (reason) {
                await rejectEdit(ctx, serialize(messages), reason);
                base = beforeEdit;
                beforeEdit = undefined;
            }
        }
        return { base, beforeEdit };
    }

    /** Adopts a valid edit, appends newer Pi messages and an optional harness line, and returns the request messages. */
    function sync(ctx: ExtensionContext, options: { harness?: () => string; forRequest: boolean }): Promise<AgentMessage[]> {
        return exclusive(async () => {
            const text = await readOptional(requirePaths().file);
            const projection = project(ctx);
            const onBranch = !state || projection.has(state.current.entryId);
            const previous = text !== undefined && onBranch ? state : undefined;
            if (stateExisted && text === undefined) notes.push("context file was deleted; re-seeded from Pi history");
            if (!onBranch) notes.push("context re-seeded: branch changed");
            const fresh = await externalize(projection.after(previous?.current.entryId ?? null));
            const { base, beforeEdit } = await adoptEdit(ctx, text, previous, fresh, options.forRequest);
            const added = [...fresh];
            const harness = [...(previous?.harness ?? [])];
            if (options.harness) {
                const message = { role: "user", content: options.harness(), timestamp: Date.now() } as const;
                added.push({ message });
                harness.push({ message, after: projection.entryId });
            }
            const items = [...projection.prune(base), ...added];
            const snapshot = { items, entryId: projection.entryId };
            await commit({
                lastAccepted: previous?.lastAccepted, harness,
                beforeEdit: beforeEdit && [...projection.prune(beforeEdit), ...added],
            }, snapshot);
            if (options.forRequest) sent = { ...snapshot, edited: beforeEdit !== undefined };
            const loaded = (await loadImages(messagesOf(items), imageOptions(ctx))).messages;
            pi.events.emit(MESSAGES_EVENT, { sessionId: ctx.sessionManager.getSessionId(), messages: loaded });
            return loaded;
        });
    }

    /** Restores the accepted request, interleaving later harness lines with the new projected Pi messages. */
    async function rollback(ctx: ExtensionContext, message: AssistantMessage, rejected: Snapshot): Promise<void> {
        const current = requirePaths();
        await writeAtomic(current.rejected, serialize(messagesOf(rejected.items)));
        const projection = project(ctx);
        const accepted = state?.lastAccepted;
        const base = accepted && projection.has(accepted.entryId) ? projection.prune(accepted.items) : [];
        const fresh = await externalize(projection.after(accepted && projection.has(accepted.entryId) ? accepted.entryId : null));
        const harness = state?.harness ?? [];
        const items = [...base];
        let index = 0;
        for (const line of harness) {
            while (index < fresh.length && projection.position(fresh[index].source!) <= projection.position(line.after)) items.push(fresh[index++]);
            items.push({ message: line.message });
        }
        items.push(...fresh.slice(index));
        await commit({ lastAccepted: accepted, harness }, { items, entryId: projection.entryId });
        notes.push(`provider rejected the edited context (${message.errorMessage}); last accepted context restored, rejected version saved at ${current.rejected}`);
        warn(ctx, "pi-editable-context: the provider rejected the edited context. The last accepted context was restored and the rejected version saved at "
            + `${current.rejected}. Send a new prompt to continue.`);
    }

    pi.on("session_start", async (_event, ctx) => {
        const current = contextPaths(ctx.sessionManager.getSessionFile(), ctx.sessionManager.getSessionId());
        if (current.tempDir) await prepareTempDirectory(current.tempDir);
        paths = current;
        const stored = await readState(current);
        state = stored.state;
        stateExisted = state !== undefined;
        if (state && stored.interrupted) await saveState(state);
        else if (!state) await rm(current.state, { force: true });
        await rm(`${current.file}.stage`, { force: true });
        notes = [];
        sent = undefined;
        lastStatus = undefined;
        imageCache = new Map();
    });

    pi.on("before_agent_start", (event) => {
        event.systemPromptOptions.sections[SECTION_TAG] = sectionText(requirePaths().file);
        run = { round: 0, startedAt: Date.now(), assistants: [] };
    });

    pi.on("context", async (_event, ctx) => {
        lastStatus = undefined;
        return { messages: await sync(ctx, { forRequest: true }) };
    });

    pi.on("after_provider_response", (event) => {
        lastStatus = event.status;
    });

    pi.on("message_end", async (event, ctx) => {
        const { message } = event;
        if (message.role !== "assistant") return;
        run.assistants.push(message);
        if (message.stopReason === "error" && isContextOverflow(message, ctx.model?.contextWindow)) {
            warn(ctx, compactionDisabled(requirePaths().file));
        }
        const request = sent;
        sent = undefined;
        if (request) await exclusive(async () => {
            if (request.edited && isTranscriptRejection(message, lastStatus)) {
                await rollback(ctx, message, request);
                return;
            }
            if (!state) return;
            const accepted = message.stopReason !== "error" && message.stopReason !== "aborted";
            const { items, entryId } = request;
            if (accepted) await saveState({ ...state, beforeEdit: undefined, lastAccepted: { items, entryId }, harness: [] });
            else if (request.edited) await saveState({ ...state, beforeEdit: undefined });
        });
    });

    pi.on("turn_end", async (event, ctx) => {
        run.round++;
        const round = run.round;
        const line = () => formatHarnessLine({
            round,
            last: event.message.role === "assistant" ? event.message : undefined,
            window: ctx.model?.contextWindow,
            run: run.assistants,
            elapsedMs: Date.now() - run.startedAt,
        }, notes.splice(0));
        await sync(ctx, { harness: line, forRequest: false });
    });

    pi.on("agent_settled", (_event, ctx) => {
        const last = run.assistants.at(-1);
        const window = ctx.model?.contextWindow ?? 0;
        if (ctx.mode !== "tui" || !last || !reportedUsage(last.usage) || window <= 0) return;
        const used = requestInput(last.usage);
        if (used < WARN_RATIO * window) return;
        const pct = Math.round((used / window) * 100);
        ctx.ui.notify(`Context is at ${pct}% of the ${formatTokens(window)}-token window. Edit ${requirePaths().file} to reduce context.`, "warning");
    });

    pi.on("session_before_compact", (event, ctx) => {
        if (event.reason === "manual") warn(ctx, compactionDisabled(requirePaths().file));
        return { cancel: true };
    });

    pi.on("session_tree", async (event, ctx) => {
        const current = requirePaths();
        const archive = `${current.base}.context.${event.oldLeafId ?? "root"}.json`;
        const archived = await exclusive(async () => {
            const exists = await access(current.file).then(() => true, () => false);
            if (exists) await copyFile(current.file, archive);
            // The branch re-seed supersedes the deleted-file re-seed, so sync must not report a missing file as deleted.
            state = undefined;
            stateExisted = false;
            return exists;
        });
        await sync(ctx, { forRequest: false });
        notes.push("context re-seeded: branch changed");
        const saved = archived ? ` Previous context saved at ${archive}.` : "";
        warn(ctx, `pi-editable-context: branch changed; context re-seeded in ${current.file}.${saved}`);
    });

    pi.on("session_shutdown", async (event) => {
        if (paths?.tempDir && event.reason !== "reload") await rm(paths.tempDir, { recursive: true, force: true });
    });
}
