import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import test from "node:test";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { buildSessionContext, estimateTokens } from "@earendil-works/pi-coding-agent";
import { call, captureOutput, MESSAGES_EVENT, reply, startPi, textOf, type Pi } from "../fixtures/pi-host.ts";

/** The agent checkout's `/context` extension; a standalone checkout of this repo does not have it. */
const CONTEXT_EXTENSION = fileURLToPath(new URL("../../../context.ts", import.meta.url));
const skip = existsSync(CONTEXT_EXTENSION) ? false : "extensions/context.ts is only present in the Pi agent checkout";

/** `/context` rounds the same way for every category. */
function compact(value: number): string {
    if (value >= 1_000_000) return `${(value / 1_000_000).toFixed(1).replace(/\.0$/, "")}m`;
    if (value >= 1_000) return `${(value / 1_000).toFixed(1).replace(/\.0$/, "")}k`;
    return value.toLocaleString();
}

function estimate(messages: AgentMessage[]) {
    // `/context` reports the prompt and tool declarations in their own categories.
    const conversation = messages.filter((message) => message.role !== "system");
    const summary = (message: AgentMessage) => message.role === "compactionSummary" || message.role === "branchSummary";
    const sum = (list: AgentMessage[]) => list.reduce((total, message) => total + estimateTokens(message), 0);
    return { messages: compact(sum(conversation.filter((message) => !summary(message)))), summaries: sum(conversation.filter(summary)) };
}

async function report(pi: Pi): Promise<string> {
    return captureOutput("stdout", () => pi.session.prompt("/context"));
}

function category(output: string, label: string): string | undefined {
    return new RegExp(`^- ${label}: (\\S+) tokens$`, "m").exec(output)?.[1];
}

test("/context estimates Messages from the latest merged context of the current session", { skip }, async (t) => {
    let emit: ((data: unknown) => void) | undefined;
    const pi = await startPi(t, {
        hasUI: false,
        extensionPaths: [CONTEXT_EXTENSION],
        before(host) { emit = (data) => host.events.emit(MESSAGES_EVENT, data); },
    });
    pi.actions.set("log", () => "stack frame\n".repeat(2_000));
    await pi.prompt("run tests", call("log", "call_log"), reply("tests failed"));
    pi.writeContext(pi.readContext().map((message): AgentMessage => message.role === "toolResult"
        ? { ...message, content: [{ type: "text", text: "FAIL test_login" }] } : message));
    await pi.prompt("next", reply("ok"));
    const merged = pi.events.at(-1)!.messages;
    assert.ok(merged.some((message) => textOf(message) === "FAIL test_login"));
    const edited = estimate(merged);
    const raw = estimate(buildSessionContext(pi.manager.getBranch(), pi.manager.getLeafId()).messages);
    assert.notEqual(edited.messages, raw.messages);
    assert.equal(category(await report(pi), "Messages"), edited.messages);
    emit!({ sessionId: "another-session", messages: [] });
    assert.equal(category(await report(pi), "Messages"), raw.messages, "another session's messages are not counted");
});

test("/context counts summaries from the merged context", { skip }, async (t) => {
    let emit: ((data: unknown) => void) | undefined;
    const pi = await startPi(t, {
        hasUI: false,
        extensionPaths: [CONTEXT_EXTENSION],
        before(host) { emit = (data) => host.events.emit(MESSAGES_EVENT, data); },
    });
    await pi.prompt("hello", reply("hi"));
    const messages = [
        { role: "compactionSummary", summary: "summary ".repeat(400), tokensBefore: 10_000, timestamp: 1 },
        { role: "user", content: "hello", timestamp: 2 },
    ] as AgentMessage[];
    const before = await report(pi);
    assert.equal(category(before, "Compact / branch summaries"), undefined);
    emit!({ sessionId: pi.manager.getSessionId(), messages });
    const after = await report(pi);
    const expected = estimate(messages);
    assert.equal(category(after, "Messages"), expected.messages);
    assert.equal(category(after, "Compact / branch summaries"), compact(expected.summaries));
});
