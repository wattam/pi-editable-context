import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { fauxAssistantMessage, fauxToolCall, type AssistantMessage } from "@earendil-works/pi-ai";
import { SessionManager } from "@earendil-works/pi-coding-agent";
import { formatTokens, sectionText } from "../../index.ts";
import {
    call, conversation, failure, harnessLines, PNG, readMessages, reply, sessionText, sha256, startPi, systemMessage, systemPrompt, textOf, TOOL, tools, workspace, type Pi,
} from "../fixtures/pi-host.ts";

const LOG = `FAILED test_login\n${"stack frame\n".repeat(3_600)}`;
const SHORT = "FAIL test_login: expected 200, got 401. Full log: artifacts/test.log";
const HARNESS = /^\[harness\] round (\d+) \| last request (\S+) \/ 100k tokens \| total in (\S+), out (\S+), cached (\S+) \| cost \$0\.00 \| \d+s/;

/** `role:text` lines, so a whole projected conversation compares in one assertion. */
function lines(messages: readonly { role: string; content?: unknown }[]): string[] {
    return messages.map((message) => `${message.role}:${textOf(message)}`);
}

function calls(...steps: [string, string][]): AssistantMessage {
    return fauxAssistantMessage(steps.map(([step, id]) => fauxToolCall(TOOL, { step }, { id })), { stopReason: "toolUse" });
}

function shortenLog(messages: AgentMessage[]): AgentMessage[] {
    return messages.map((message) => {
        if (message.role === "toolResult" && message.toolCallId === "call_log") return { ...message, content: [{ type: "text", text: SHORT }] };
        if (message.role === "user" && textOf(message) === "run tests") return { ...message, content: [{ type: "text", text: "run the test suite" }] };
        return message;
    });
}

/** The `context_management` section as Pi renders it, so the request's section compares in one assertion. */
function managementSection(file: string): string {
    return `<context_management>\n${sectionText(file)}\n</context_management>`;
}

async function runTests(pi: Pi) {
    pi.actions.set("log", () => LOG);
    return pi.prompt("run tests", call("log", "call_log"), reply("tests failed"));
}

test("the first request seeds a pretty-printed context file beside the session file", async (t) => {
    const pi = await startPi(t);
    const [request] = await pi.prompt("hello", reply("hi"));
    const { file } = pi.contextPaths;
    assert.equal(file, pi.manager.getSessionFile()!.replace(/\.jsonl$/, ".context.json"));
    const text = readFileSync(file, "utf8");
    const messages = readMessages(file);
    assert.equal(text, `${JSON.stringify({ messages }, null, 4)}\n`);
    assert.deepEqual(lines(conversation(request)), ["user:hello"]);
    assert.deepEqual(lines(messages).slice(0, 2), ["user:hello", "assistant:hi"]);
    assert.equal(messages.length, 3);
    assert.ok(!messages.some((message) => (message.role as string) === "system"));
});

test("a session without a file uses private temp storage, survives reload, and cleans up on quit", async (t) => {
    const paths = workspace(t);
    const manager = SessionManager.inMemory(paths.cwd);
    const pi = await startPi(t, { paths, sessionManager: manager });
    const temp = join(tmpdir(), `pi-editable-context-${sha256(manager.getSessionId())}`);
    const base = join(temp, "session");
    const file = `${base}.context.json`;
    pi.actions.set("shot", () => [{ type: "image", data: PNG, mimeType: "image/png" }]);
    await pi.prompt("hello", call("shot", "call_shot"), reply("hi"));
    writeFileSync(file, "invalid JSON");
    await pi.prompt("check", reply("ok"));
    const images = `${base}.context-images`;
    const artifacts = [file, `${base}.context.state.json`, `${base}.context.rejected.json`, join(images, readdirSync(images)[0])];
    if (process.platform !== "win32") {
        assert.equal(statSync(temp).mode & 0o077, 0);
        for (const path of artifacts) assert.equal(statSync(path).mode & 0o077, 0, path);
    }
    const history = readMessages(file).map((message) => message.role === "user" && textOf(message) === "hello"
        ? { ...message, content: "edited hello" } : message);
    writeFileSync(file, JSON.stringify({ messages: history }));
    await pi.session.reload();
    const [request] = await pi.prompt("after reload", reply("done"));
    assert.equal(textOf(conversation(request)[0]), "edited hello");
    await pi.close();
    assert.equal(existsSync(temp), false);
});

test("the system prompt gains only the context_management section", async (t) => {
    const paths = workspace(t);
    const plain = await startPi(t, { paths, enabled: false, sessionManager: SessionManager.inMemory(paths.cwd) });
    const [before] = await plain.prompt("hello", reply("hi"));
    const pi = await startPi(t, { paths });
    const [after] = await pi.prompt("hello", reply("hi"));
    const { context_management: section, ...others } = systemMessage(after).sections ?? {};
    assert.equal(section, managementSection(pi.contextPaths.file));
    assert.ok(systemPrompt(after).includes(managementSection(pi.contextPaths.file)));
    assert.deepEqual(others, systemMessage(before).sections ?? {});
    assert.deepEqual(systemMessage(after).content, systemMessage(before).content);
    assert.deepEqual(tools(after), tools(before));
    assert.ok(tools(after).some((tool) => tool.name === TOOL));
});

test("a session without a file names its temp context file in the context_management section", async (t) => {
    const paths = workspace(t);
    const manager = SessionManager.inMemory(paths.cwd);
    const pi = await startPi(t, { paths, sessionManager: manager });
    const [request] = await pi.prompt("hello", reply("hi"));
    const file = join(tmpdir(), `pi-editable-context-${sha256(manager.getSessionId())}`, "session.context.json");
    assert.equal(systemMessage(request).sections?.context_management, managementSection(file));
});

test("each completed round appends one harness line that stays out of the Pi session", async (t) => {
    const pi = await startPi(t);
    const requests = await runTests(pi);
    const messages = pi.readContext();
    assert.deepEqual(lines(messages).map((line) => line.replace(/^user:\[harness\].*/, "user:[harness]")), [
        "user:run tests", `assistant:[toolCall ${TOOL}]`, `toolResult:${LOG}`, "user:[harness]", "assistant:tests failed", "user:[harness]",
    ]);
    assert.deepEqual(lines(conversation(requests[1])), lines(messages.slice(0, 4)));
    const assistants = pi.manager.getBranch().flatMap((entry) => entry.type === "message" && entry.message.role === "assistant" ? [entry.message] : []);
    const lines2 = harnessLines(messages);
    for (const [index, line] of lines2.entries()) {
        const match = HARNESS.exec(line);
        assert.ok(match, line);
        const usage = assistants[index].usage;
        const run = assistants.slice(0, index + 1).map((message) => message.usage);
        const sum = (pick: (usage: AssistantMessage["usage"]) => number) => formatTokens(run.reduce((total, item) => total + pick(item), 0));
        assert.deepEqual(match.slice(1), [
            String(index + 1), formatTokens(usage.input + usage.cacheRead + usage.cacheWrite),
            sum((item) => item.input + item.cacheRead + item.cacheWrite), sum((item) => item.output), sum((item) => item.cacheRead),
        ]);
    }
    await pi.prompt("again", reply("done"));
    assert.deepEqual(harnessLines(pi.readContext()).map((line) => HARNESS.exec(line)?.[1]), ["1", "2", "1"]);
    assert.ok(!sessionText(pi).includes("[harness] round"));
    assert.deepEqual(pi.manager.getBranch().flatMap((entry) => entry.type === "message" && entry.message.role !== "system" ? [entry.message.role] : []),
        ["user", "assistant", "toolResult", "assistant", "user", "assistant"]);
});

test("automatic retry keeps the current prompt's round and prior usage", async (t) => {
    const pi = await startPi(t, { status: 429, settings: { retry: { enabled: true, maxRetries: 1, baseDelayMs: 1 } } });
    pi.actions.set("check", () => "checked");
    const requests = await pi.prompt("check", call("check", "call_check"), failure("429 rate limit exceeded"), reply("ok"));
    const harness = harnessLines(pi.readContext()).map((line) => HARNESS.exec(line));
    assert.deepEqual(harness.map((line) => line?.[1]), ["1", "2", "3"]);
    assert.ok(harness[0] && harness[1] && harness[2]);
    assert.ok(harness[2][3] !== harness[2][2], "the total input includes earlier rounds");
    assert.deepEqual(conversation(requests[2]).filter((message) => message.role === "assistant").map((message) => message.stopReason), ["toolUse"]);
});

test("an unknown window and unreported usage appear as unknown", async (t) => {
    const pi = await startPi(t, { models: [{ id: "fixture-unknown", contextWindow: 0, input: ["text"] }], noUsage: true });
    await pi.prompt("hello", reply("hi"));
    const [line] = harnessLines(pi.readContext());
    assert.match(line, /^\[harness\] round 1 \| last request unknown \/ unknown tokens \| total in unknown, out unknown, cached unknown \| cost unknown \| \d+s$/);
});

test("each sync emits the merged messages for the session", async (t) => {
    const pi = await startPi(t);
    await runTests(pi);
    assert.ok(pi.events.length >= 2);
    for (const event of pi.events) assert.equal(event.sessionId, pi.manager.getSessionId());
    assert.deepEqual(JSON.parse(JSON.stringify(pi.events.at(-1)!.messages)), pi.readContext());
});

test("an edit during a tool batch is adopted and the batch is merged after it once", async (t) => {
    const pi = await startPi(t);
    await runTests(pi);
    pi.actions.set("edit", () => {
        pi.writeContext(shortenLog(pi.readContext()));
        return "edited";
    });
    pi.actions.set("check", () => "checked");
    const requests = await pi.prompt("shorten the log", calls(["edit", "call_edit"], ["check", "call_check"]), reply("shortened"));
    const harness = (line: string) => line.replace(/^user:\[harness\].*/, "user:[harness]");
    const expected = [
        "user:run the test suite", `assistant:[toolCall ${TOOL}]`, `toolResult:${SHORT}`, "user:[harness]", "assistant:tests failed", "user:[harness]",
        "user:shorten the log", `assistant:[toolCall ${TOOL}]\n[toolCall ${TOOL}]`, "toolResult:edited", "toolResult:checked", "user:[harness]",
    ];
    assert.deepEqual(lines(conversation(requests[1])).map(harness), expected);
    assert.deepEqual(lines(pi.readContext()).map(harness), [...expected, "assistant:shortened", "user:[harness]"]);
    const results = conversation(requests[1]).filter((message) => message.role === "toolResult").map((message) => message.toolCallId);
    assert.deepEqual(results, ["call_log", "call_edit", "call_check"]);
    assert.ok(sessionText(pi).includes(JSON.stringify(LOG).slice(1, -1)));
    assert.equal(pi.manager.getBranch().filter((entry) => entry.type === "message" && entry.message.role === "toolResult").length, 3);
});

test("user input queued during a tool batch follows the round's harness line", async (t) => {
    const pi = await startPi(t);
    pi.actions.set("wait", async () => {
        await pi.session.steer("also check lint");
        return "waited";
    });
    const requests = await pi.prompt("run tests", call("wait", "call_wait"), reply("done"));
    const sent = lines(conversation(requests[1]));
    assert.deepEqual(sent.slice(0, 3), ["user:run tests", `assistant:[toolCall ${TOOL}]`, "toolResult:waited"]);
    assert.match(sent[3], /^user:\[harness\] round 1 /);
    assert.deepEqual(sent.slice(4), ["user:also check lint"]);
});

test("an edit made between prompts is sent before the new prompt", async (t) => {
    const pi = await startPi(t);
    await runTests(pi);
    const edited = shortenLog(pi.readContext()).filter((message) => !textOf(message).startsWith("[harness]"));
    pi.writeContext(edited);
    const [request] = await pi.prompt("next", reply("ok"));
    assert.deepEqual(lines(conversation(request)), [...lines(edited), "user:next"]);
});

test("an invalid edit is saved aside and the last valid context is restored with a note", async (t) => {
    const pi = await startPi(t);
    await runTests(pi);
    const { file, rejected } = pi.contextPaths;
    let written = "";
    pi.actions.set("break", () => {
        const messages = pi.readContext().filter((message) => !(message.role === "assistant" && textOf(message).startsWith("[toolCall")));
        written = JSON.stringify({ messages }, null, 2);
        writeFileSync(file, written);
        return "broken";
    });
    const valid = pi.readContext();
    const requests = await pi.prompt("break it", call("break", "call_break"), reply("ok"));
    const note = `context edit rejected: toolResult call_log has no matching toolCall; previous context restored, your version saved at ${rejected}`;
    assert.equal(readFileSync(rejected, "utf8"), written);
    const sent = conversation(requests[1]);
    assert.deepEqual(lines(sent.slice(0, valid.length)), lines(valid));
    assert.deepEqual(lines(sent.slice(valid.length, -1)), ["user:break it", `assistant:[toolCall ${TOOL}]`, "toolResult:broken"]);
    assert.ok(textOf(sent.at(-1)!).endsWith(` | ${note}`));
    assert.deepEqual(lines(pi.readContext().slice(0, valid.length)), lines(valid));
    assert.deepEqual(pi.warnings, [`pi-editable-context: ${note}`]);
});

test("invalid JSON from outside a run is rejected at the next request", async (t) => {
    const pi = await startPi(t);
    await pi.prompt("hello", reply("hi"));
    const valid = pi.readContext();
    const { file, rejected } = pi.contextPaths;
    writeFileSync(file, "{ broken");
    let reason = "";
    try {
        JSON.parse("{ broken");
    } catch (error) {
        reason = `invalid JSON: ${(error as Error).message}`;
    }
    const [request] = await pi.prompt("next", reply("ok"));
    assert.deepEqual(lines(conversation(request)), [...lines(valid), "user:next"]);
    assert.equal(readFileSync(rejected, "utf8"), "{ broken");
    const note = `context edit rejected: ${reason}; previous context restored, your version saved at ${rejected}`;
    assert.ok(harnessLines(pi.readContext()).at(-1)!.endsWith(` | ${note}`));
});

test("a deleted file is re-seeded from Pi history and noted", async (t) => {
    const pi = await startPi(t);
    await pi.prompt("hello", reply("hi"));
    rmSync(pi.contextPaths.file);
    const [request] = await pi.prompt("next", reply("ok"));
    assert.deepEqual(lines(conversation(request)), ["user:hello", "assistant:hi", "user:next"]);
    assert.ok(harnessLines(pi.readContext()).at(-1)!.endsWith(" | context file was deleted; re-seeded from Pi history"));
});

test("a session from before the extension is seeded from its history without a note", async (t) => {
    const paths = workspace(t);
    const manager = SessionManager.create(paths.cwd, paths.sessionDir);
    const plain = await startPi(t, { paths, sessionManager: manager, enabled: false });
    await plain.prompt("hello", reply("hi"));
    await plain.close();
    assert.ok(!readdirSync(paths.sessionDir).some((name) => name.includes(".context")));
    const pi = await startPi(t, { paths, sessionManager: SessionManager.open(manager.getSessionFile()!, paths.sessionDir), reason: "resume" });
    const [request] = await pi.prompt("next", reply("ok"));
    assert.deepEqual(lines(conversation(request)), ["user:hello", "assistant:hi", "user:next"]);
    assert.ok(!harnessLines(pi.readContext()).some((line) => line.includes("re-seeded")));
});
