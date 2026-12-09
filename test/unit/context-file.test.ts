import assert from "node:assert/strict";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { Api, ImageContent, Model } from "@earendil-works/pi-ai";
import { contextPaths, externalizeImages, loadImages, validateMessages } from "../../index.ts";
import { PNG, sha256, workspace } from "../fixtures/pi-host.ts";

const ZERO = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } };
const VISION = { id: "fixture-vision", input: ["text", "image"] } as unknown as Model<Api>;
const TEXT_ONLY = { id: "fixture-text", input: ["text"] } as unknown as Model<Api>;

const user = (content: unknown): AgentMessage => ({ role: "user", content, timestamp: 1 }) as AgentMessage;
const toolCall = (id: string) => ({ type: "toolCall", id, name: "bash", arguments: { command: "npm test" } });
const assistant = (content: unknown[], stopReason = "stop"): AgentMessage => ({
    role: "assistant", content, api: "faux", provider: "fixture", model: "fixture-chat", usage: ZERO, stopReason, timestamp: 2,
}) as AgentMessage;
const result = (toolCallId: string, content: unknown[] = [{ type: "text", text: "ok" }]): AgentMessage => ({
    role: "toolResult", toolCallId, toolName: "bash", content, isError: false, timestamp: 3,
}) as AgentMessage;

/** One valid message per role with every field the spec's role table requires. */
const SAMPLES: Record<string, Record<string, unknown>> = {
    user: { role: "user", content: "hello", timestamp: 1 },
    assistant: { role: "assistant", content: [{ type: "text", text: "hi" }], api: "faux", provider: "fixture", model: "m", usage: ZERO, stopReason: "stop", timestamp: 2 },
    toolResult: { role: "toolResult", toolCallId: "call_1", toolName: "bash", content: [{ type: "text", text: "ok" }], isError: false, timestamp: 3 },
    custom: { role: "custom", customType: "note", content: "custom note", display: true, timestamp: 4 },
    compactionSummary: { role: "compactionSummary", summary: "summary", tokensBefore: 10, timestamp: 5 },
    branchSummary: { role: "branchSummary", summary: "branch", fromId: "entry-1", timestamp: 6 },
    bashExecution: { role: "bashExecution", command: "ls", output: "a", cancelled: false, truncated: false, timestamp: 7 },
};
const REQUIRED: Record<string, string[]> = {
    user: ["content", "timestamp"],
    assistant: ["content", "api", "provider", "model", "usage", "stopReason", "timestamp"],
    toolResult: ["toolCallId", "toolName", "content", "isError", "timestamp"],
    custom: ["customType", "content", "display", "timestamp"],
    compactionSummary: ["summary", "tokensBefore", "timestamp"],
    branchSummary: ["summary", "fromId", "timestamp"],
    bashExecution: ["command", "output", "cancelled", "truncated", "timestamp"],
};

function rejects(value: unknown, reason: string, pending: AgentMessage[] = [], model: Model<Api> = VISION) {
    assert.deepEqual(validateMessages(value, pending, model), { reason });
}

test("context paths replace the session file's .jsonl suffix", () => {
    const base = join(tmpdir(), "agent", "sessions", "--home--", "2026-12-07T11-25-26-080Z_abc");
    const paths = contextPaths(`${base}.jsonl`, "abc");
    assert.deepEqual(paths, {
        base, file: `${base}.context.json`, state: `${base}.context.state.json`, rejected: `${base}.context.rejected.json`,
        images: `${base}.context-images`,
    });
});

test("a session without a file uses a per-session file in the temp directory", () => {
    const scratch = join(tmpdir(), "scratch");
    const tempDir = join(scratch, `pi-editable-context-${sha256("session-1")}`);
    const base = join(tempDir, "session");
    assert.deepEqual(contextPaths(undefined, "session-1", scratch), {
        base, file: `${base}.context.json`, state: `${base}.context.state.json`, rejected: `${base}.context.rejected.json`,
        images: `${base}.context-images`, tempDir,
    });
    assert.equal(contextPaths(undefined, "session-2").file, join(tmpdir(), `pi-editable-context-${sha256("session-2")}`, "session.context.json"));
});

test("a file with every role and its required fields is valid", () => {
    const messages = [
        ...Object.values(SAMPLES).filter((sample) => sample.role !== "toolResult"),
        assistant([toolCall("call_1")]), SAMPLES.toolResult,
    ];
    assert.deepEqual(validateMessages({ messages }, [], VISION), { messages });
});

test("the top level must be an object with a messages array", () => {
    for (const value of [null, [], "text", {}, { messages: {} }]) rejects(value, 'top level must be an object with a "messages" array');
});

test("an unknown role is rejected, including system messages", () => {
    rejects({ messages: [SAMPLES.user, { role: "system", content: "prompt", timestamp: 1 }] }, "message 1: unknown role system");
    rejects({ messages: [{ role: "narrator", content: "x", timestamp: 1 }] }, "message 0: unknown role narrator");
});

for (const [role, fields] of Object.entries(REQUIRED)) {
    test(`a ${role} message lacking a required field is rejected`, () => {
        for (const field of fields) {
            const message = { ...SAMPLES[role] };
            delete message[field];
            rejects({ messages: [SAMPLES.user, message] }, `message 1 (${role}) lacks ${field}`);
        }
    });
}

test("required fields must have the types Pi providers expect", () => {
    for (const [role, field, value] of [
        ["user", "timestamp", "now"],
        ["assistant", "usage", {}],
        ["assistant", "usage", { ...ZERO, cost: { ...ZERO.cost, total: null } }],
        ["assistant", "stopReason", "invalid"],
        ["assistant", "api", null],
        ["toolResult", "toolName", null],
        ["toolResult", "isError", "false"],
        ["custom", "display", 1],
        ["compactionSummary", "tokensBefore", "10"],
        ["branchSummary", "fromId", false],
        ["bashExecution", "output", []],
    ] as const) {
        rejects({ messages: [assistant([toolCall("call_1")]), { ...SAMPLES[role], [field]: value }] }, `message 1 (${role}) has invalid ${field}`);
    }
    const messages = [{ ...SAMPLES.branchSummary, fromId: null }];
    assert.deepEqual(validateMessages({ messages }, [], VISION), { messages });
});

test("content blocks must have the shape their role allows", () => {
    rejects({ messages: [user([{ type: "text" }])] }, "message 0: invalid content block 0");
    rejects({ messages: [user([{ type: "text", text: "a" }, { type: "toolCall", id: "x", name: "y", arguments: {} }])] }, "message 0: invalid content block 1");
    rejects({ messages: [SAMPLES.user, assistant([toolCall("call_1")]), result("call_1", [{ type: "thinking", thinking: "x" }])] },
        "message 2: invalid content block 0");
    rejects({ messages: [SAMPLES.user, assistant([{ type: "toolCall", id: "call_1", name: "bash" }])] }, "message 1: invalid content block 0");
    rejects({ messages: [SAMPLES.user, assistant([{ type: "image", path: join(tmpdir(), "a.png") }])] }, "message 1: invalid content block 0");
});

test("inline image data is rejected in favor of path blocks", () => {
    rejects({ messages: [user([{ type: "image", data: PNG, mimeType: "image/png" }])] },
        'message 0: image blocks must be {"type": "image", "path": "<absolute path>"}');
});

test("relative image paths are rejected instead of depending on the working directory", () => {
    rejects({ messages: [user([{ type: "image", path: "shot.png" }])] },
        'message 0: image blocks must be {"type": "image", "path": "<absolute path>"}');
});

test("every tool result needs an earlier unpaired tool call", () => {
    rejects({ messages: [SAMPLES.user, result("call_7")] }, "toolResult call_7 has no matching toolCall");
    rejects({ messages: [SAMPLES.user, result("call_1"), assistant([toolCall("call_1")])] }, "toolResult call_1 has no matching toolCall");
    rejects({ messages: [SAMPLES.user, assistant([toolCall("call_1")]), result("call_1"), result("call_1")] },
        "toolResult call_1 has no matching toolCall");
});

test("a tool call without a result is rejected outside the current batch", () => {
    rejects({ messages: [SAMPLES.user, assistant([toolCall("call_1")]), SAMPLES.user, assistant([{ type: "text", text: "done" }])] },
        "toolCall call_1 has no result");
    const batch = { messages: [SAMPLES.user, assistant([toolCall("call_1"), toolCall("call_2")]), result("call_1")] };
    rejects(batch, "toolCall call_2 has no result");
    assert.ok("messages" in validateMessages(batch, [result("call_2")], VISION));
});

test("pairing includes the pending messages and skips failed or aborted replies", () => {
    const file = { messages: [SAMPLES.user, assistant([toolCall("call_1")])] };
    assert.ok("messages" in validateMessages(file, [result("call_1"), assistant([{ type: "text", text: "done" }])], VISION));
    rejects(file, "toolCall call_1 has no result", [user("next"), assistant([{ type: "text", text: "done" }])]);
    for (const stopReason of ["error", "aborted"]) {
        const failed = { messages: [SAMPLES.user, assistant([toolCall("call_9")], stopReason), user("retry"), assistant([{ type: "text", text: "ok" }])] };
        assert.ok("messages" in validateMessages(failed, [], VISION), stopReason);
    }
});

test("image blocks need a model with image input", () => {
    const value = { messages: [user([{ type: "text", text: "look" }, { type: "image", path: join(tmpdir(), "shot.png") }])] };
    assert.ok("messages" in validateMessages(value, [], VISION));
    rejects(value, "image input not supported by fixture-text", [], TEXT_ONLY);
    assert.deepEqual(validateMessages(value, [], undefined), { reason: "image input not supported by unknown model" });
});

test("inline images are saved once by content hash and replaced with path blocks", async (t) => {
    const { root } = workspace(t);
    const dir = join(root, "images");
    mkdirSync(dir);
    const jpeg = "/9j/4AAQSkZJRgABAQ==";
    const messages: AgentMessage[] = [
        user([{ type: "text", text: "look" }, { type: "image", data: PNG, mimeType: "image/png" }]),
        assistant([toolCall("call_1")]),
        result("call_1", [{ type: "image", data: jpeg, mimeType: "image/jpeg" }]),
        { role: "custom", customType: "shot", content: [{ type: "image", data: "UklGRg==", mimeType: "image/webp" }], display: true, timestamp: 4 } as AgentMessage,
        user([{ type: "image", data: "R0lGODlh", mimeType: "image/gif" }, { type: "image", data: "AAAA", mimeType: "image/avif" }]),
    ];
    const original = structuredClone(messages);
    const externalized = await externalizeImages(messages, dir);
    assert.deepEqual(messages, original);
    const pngPath = join(dir, `${sha256(PNG)}.png`);
    assert.deepEqual(externalized[0], { ...messages[0], content: [{ type: "text", text: "look" }, { type: "image", path: pngPath }] });
    assert.deepEqual(externalized[1], messages[1]);
    assert.deepEqual((externalized[2] as { content: unknown }).content, [{ type: "image", path: join(dir, `${sha256(jpeg)}.jpg`) }]);
    assert.deepEqual((externalized[3] as { content: unknown }).content, [{ type: "image", path: join(dir, `${sha256("UklGRg==")}.webp`) }]);
    assert.deepEqual((externalized[4] as { content: unknown }).content, [
        { type: "image", path: join(dir, `${sha256("R0lGODlh")}.gif`) }, { type: "image", path: join(dir, `${sha256("AAAA")}.avif`) },
    ]);
    assert.deepEqual(readFileSync(pngPath), Buffer.from(PNG, "base64"));
    writeFileSync(pngPath, "existing");
    await externalizeImages(messages, dir);
    assert.equal(readFileSync(pngPath, "utf8"), "existing");
});

test("path image blocks load as image content", async (t) => {
    const { root } = workspace(t);
    const path = join(root, "shot.png");
    writeFileSync(path, Buffer.from(PNG, "base64"));
    const messages = [user([{ type: "text", text: "look" }, { type: "image", path }])];
    const cache = new Map<string, ImageContent>();
    assert.deepEqual(await loadImages(messages, { autoResize: false, cache }), {
        messages: [user([{ type: "text", text: "look" }, { type: "image", data: PNG, mimeType: "image/png" }])], errors: [],
    });
    const resized = await loadImages(messages, { autoResize: true, cache: new Map() });
    assert.deepEqual(resized.errors, []);
    assert.deepEqual((resized.messages[0] as { content: unknown[] }).content[1], { type: "image", data: PNG, mimeType: "image/png" });
});

test("a changed image file is loaded again", async (t) => {
    const { root } = workspace(t);
    const path = join(root, "shot.png");
    writeFileSync(path, Buffer.from(PNG, "base64"));
    const messages = [user([{ type: "image", path }])];
    const cache = new Map<string, ImageContent>();
    await loadImages(messages, { autoResize: false, cache });
    const changed = Buffer.concat([Buffer.from(PNG, "base64"), Buffer.from([0])]);
    writeFileSync(path, changed);
    const loaded = await loadImages(messages, { autoResize: false, cache });
    assert.deepEqual((loaded.messages[0] as { content: unknown[] }).content, [{ type: "image", data: changed.toString("base64"), mimeType: "image/png" }]);
});

test("missing, unsupported, and oversized images become omission text with an error", async (t) => {
    const { root } = workspace(t);
    const missing = join(root, "missing.png");
    const text = join(root, "notes.png");
    writeFileSync(text, "not an image");
    const large = join(root, "large.png");
    writeFileSync(large, Buffer.from(PNG, "base64"));
    const loaded = await loadImages([
        user([{ type: "image", path: missing }, { type: "text", text: "kept" }]),
        user([{ type: "image", path: text }]),
        user([{ type: "image", path: large }]),
    ], { autoResize: false, resize: { maxBytes: 10 }, cache: new Map() });
    const errors = [
        `image ${missing}: missing or unreadable`, `image ${text}: unsupported image type`, `image ${large}: too large after processing`,
    ];
    assert.deepEqual(loaded.errors, errors);
    assert.deepEqual(loaded.messages, [
        user([{ type: "text", text: `[Image omitted: ${errors[0]}]` }, { type: "text", text: "kept" }]),
        user([{ type: "text", text: `[Image omitted: ${errors[1]}]` }]),
        user([{ type: "text", text: `[Image omitted: ${errors[2]}]` }]),
    ]);
});
