import assert from "node:assert/strict";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import test from "node:test";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { call, conversation, failure, harnessLines, reply, startPi, textOf, type Pi } from "../fixtures/pi-host.ts";

const LOG = "FAILED test_login with a long log";
const SHORT = "FAIL test_login: see artifacts/test.log";
const PAIRING = "messages.5: `tool_use` ids were found without `tool_result` blocks immediately after: toolu_01";

function texts(messages: readonly object[]): string {
    return messages.map(textOf).join("\n");
}

/** Accepted run, then a run whose tool shortens the log in the file and whose next request fails with `error`. */
async function editThenFail(pi: Pi, error: string) {
    pi.actions.set("log", () => LOG);
    await pi.prompt("run tests", call("log", "call_log"), reply("tests failed"));
    pi.actions.set("edit", () => {
        pi.writeContext(pi.readContext().map((message): AgentMessage => message.role === "toolResult" && message.toolCallId === "call_log"
            ? { ...message, content: [{ type: "text", text: SHORT }] } : message));
        return "edited";
    });
    const requests = await pi.prompt("shorten the log", call("edit", "call_edit"), failure(error));
    assert.ok(texts(conversation(requests[1])).includes(SHORT), "the edited context reached the provider");
    return requests;
}

for (const status of [400, 422, null]) {
    test(`a recognized transcript rejection (status ${status ?? "unobserved"}) restores the last accepted context without retrying`, async (t) => {
        const pi = await startPi(t, { status });
        const [, rejectedRequest] = await editThenFail(pi, PAIRING);
        const { rejected } = pi.contextPaths;
        assert.ok(readFileSync(rejected, "utf8").includes(SHORT));
        const restored = pi.readContext();
        assert.ok(texts(restored).includes(LOG));
        assert.ok(!texts(restored).includes(SHORT));
        assert.ok(texts(restored).includes("edited"), "messages added since the accepted request follow it");
        const rejectedLines = conversation(rejectedRequest).map(textOf).filter((line) => line.startsWith("[harness]"));
        assert.equal(rejectedLines.length, 3);
        assert.deepEqual(harnessLines(restored).slice(0, -1), rejectedLines, "rollback retains the status line from the edit's tool round");
        const note = `provider rejected the edited context (${PAIRING}); last accepted context restored, rejected version saved at ${rejected}`;
        assert.deepEqual(pi.warnings, [
            `pi-editable-context: the provider rejected the edited context. The last accepted context was restored and the rejected version saved at ${rejected}. `
            + "Send a new prompt to continue.",
        ]);
        const [next] = await pi.prompt("continue", reply("ok"));
        assert.ok(texts(conversation(next)).includes(LOG));
        assert.ok(!texts(conversation(next)).includes(SHORT));
        assert.equal(harnessLines(pi.readContext()).filter((line) => line.endsWith(` | ${note}`)).length, 1);
    });
}

for (const [label, status, error] of [
    ["a rate limit", 429, PAIRING],
    ["an authentication failure", 401, PAIRING],
    ["a context overflow", 400, "prompt is too long: 210000 tokens > 200000 maximum"],
    ["an unrelated bad request", 400, "Invalid value for temperature"],
] as const) {
    test(`${label} after an edit keeps the edited context`, async (t) => {
        const pi = await startPi(t, { status });
        await editThenFail(pi, error);
        assert.equal(existsSync(pi.contextPaths.rejected), false);
        assert.ok(texts(pi.readContext()).includes(SHORT));
        assert.ok(!pi.warnings.some((warning) => warning.includes("provider rejected")));
    });
}

test("a transcript rejection without an adopted edit keeps Pi's handling", async (t) => {
    const pi = await startPi(t, { status: 400 });
    await pi.prompt("hello", reply("hi"));
    await pi.prompt("next", failure(PAIRING));
    assert.equal(existsSync(pi.contextPaths.rejected), false);
    assert.deepEqual(pi.warnings, []);
    assert.ok(!harnessLines(pi.readContext()).some((line) => line.includes("provider rejected")));
});


test("rollback archives the sent edit rather than a concurrent write", async (t) => {
    let duringRequest = () => {};
    const pi = await startPi(t, { status: 400, before: (extension) => { extension.on("after_provider_response", () => duringRequest()); } });
    await pi.prompt("original", reply("ok"));
    pi.writeContext(pi.readContext().map((message) => message.role === "user" && textOf(message) === "original"
        ? { ...message, content: "sent edit" } : message));
    let sent = "";
    duringRequest = () => {
        sent = readFileSync(pi.contextPaths.file, "utf8");
        writeFileSync(pi.contextPaths.file, '{"messages":[],"concurrentWrite":true}');
    };
    await pi.prompt("next", failure(PAIRING));
    assert.match(sent, /sent edit/);
    assert.equal(readFileSync(pi.contextPaths.rejected, "utf8"), sent);
    assert.equal(textOf(pi.readContext()[0]), "original");
});
