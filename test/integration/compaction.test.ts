import assert from "node:assert/strict";
import test from "node:test";
import { fauxAssistantMessage, fauxToolCall } from "@earendil-works/pi-ai";
import { captureOutput, conversation, eventually, failure, harnessLines, reply, startPi, textOf, TOOL } from "../fixtures/pi-host.ts";

const disabled = (path: string) => `Compaction is disabled by pi-editable-context. Edit ${path} to reduce context.`;
const OVERFLOW = "prompt is too long: 210000 tokens > 100000 maximum";

function compactions(pi: Awaited<ReturnType<typeof startPi>>) {
    return pi.manager.getEntries().filter((entry) => entry.type === "compaction");
}

/** Two turns, the last above `keepRecentTokens`, so Pi finds a cut point and reaches the compaction hook. */
async function history(pi: Awaited<ReturnType<typeof startPi>>, last = `again ${"b".repeat(100)}`) {
    await pi.prompt("hello", reply("hi"));
    await pi.prompt(last, reply("ok"));
}

test("/compact is cancelled without a summary request and shows the warning", async (t) => {
    const pi = await startPi(t);
    await history(pi);
    const calls = pi.faux.state.callCount;
    await assert.rejects(pi.session.compact(), /Compaction cancelled/);
    assert.deepEqual(pi.compactions, ["manual"]);
    assert.equal(pi.faux.state.callCount, calls);
    assert.deepEqual(compactions(pi), []);
    assert.deepEqual(pi.warnings, [disabled(pi.contextPaths.file)]);
});

test("without a UI the compaction warning goes to stderr", async (t) => {
    const pi = await startPi(t, { hasUI: false });
    await history(pi);
    const stderr = await captureOutput("stderr", () => assert.rejects(pi.session.compact(), /Compaction cancelled/));
    assert.ok(stderr.includes(`${disabled(pi.contextPaths.file)}\n`));
    assert.deepEqual(pi.notices, []);
});

test("threshold compaction is cancelled silently", async (t) => {
    const pi = await startPi(t, { models: [{ id: "fixture-small", contextWindow: 20_000, input: ["text"] }] });
    await history(pi, `summarize ${"x".repeat(20_000)}`);
    await eventually(() => pi.compactions.includes("threshold"), "threshold compaction was attempted");
    await pi.session.waitForIdle();
    assert.equal(pi.faux.state.callCount, 2);
    assert.deepEqual(compactions(pi), []);
    assert.ok(!pi.warnings.some((warning) => warning.startsWith("Compaction is disabled")));
});

test("a context overflow is not compacted or retried and shows the warning once", async (t) => {
    const pi = await startPi(t);
    await pi.prompt("hello", failure(OVERFLOW));
    await pi.session.waitForIdle();
    assert.ok(pi.compactions.includes("overflow"), "overflow compaction was attempted");
    assert.equal(pi.faux.state.callCount, 1);
    assert.deepEqual(compactions(pi), []);
    assert.deepEqual(pi.warnings.filter((warning) => warning === disabled(pi.contextPaths.file)), [disabled(pi.contextPaths.file)]);
    const [next] = await pi.prompt("smaller", reply("ok"));
    assert.ok(!conversation(next).some((message) => message.role === "assistant" && message.errorMessage === OVERFLOW));
    assert.ok(!harnessLines(pi.readContext()).some((line) => line.includes("re-seeded")));
});

test("the TUI warns at 85% of a known window without editing context or sending a request", async (t) => {
    const pi = await startPi(t, { models: [{ id: "fixture-tiny", contextWindow: 2_000, input: ["text"] }] });
    await pi.prompt(`read ${"x".repeat(8_000)}`, reply("hi"));
    const pattern = new RegExp(`^Context is at (\\d+)% of the 2k-token window\\. Edit ${pi.contextPaths.file.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")} to reduce context\\.$`);
    await eventually(() => pi.warnings.some((warning) => pattern.test(warning)), "the 85% warning was shown");
    const percent = Number(pi.warnings.map((warning) => pattern.exec(warning)?.[1]).find(Boolean));
    assert.ok(percent >= 85, String(percent));
    assert.equal(pi.faux.state.callCount, 1);
    assert.equal(harnessLines(pi.readContext()).length, 1);
});

test("no context warning below 85% or without a UI", async (t) => {
    const roomy = await startPi(t);
    await roomy.prompt("hello", reply("hi"));
    await roomy.session.waitForIdle();
    assert.ok(!roomy.warnings.some((warning) => warning.startsWith("Context is at")));
    const quiet = await startPi(t, { hasUI: false, models: [{ id: "fixture-tiny", contextWindow: 2_000, input: ["text"] }] });
    const stderr = await captureOutput("stderr", async () => {
        await quiet.prompt(`read ${"x".repeat(8_000)}`, reply("hi"));
        await quiet.session.waitForIdle();
    });
    assert.ok(!stderr.includes("Context is at"));
});


test("length recovery keeps an omitted assistant out of the next prompt", async (t) => {
    const pi = await startPi(t);
    await pi.prompt("try", fauxAssistantMessage("truncated reply", { stopReason: "length" }));
    assert.equal(pi.manager.getEntries().filter((entry) => entry.type === "context_edit" && entry.replacement === null).length, 1);
    const [next] = await pi.prompt("try again", reply("done"));
    assert.ok(!conversation(next).some((message) => textOf(message) === "truncated reply"));
});

test("a projected omission removes a previously merged assistant and its tool results together", async (t) => {
    const pi = await startPi(t, { before: (extension) => {
        extension.on("turn_end", (event) => {
            if (event.message.role !== "assistant" || event.message.stopReason !== "length") return;
            const targets = [event.messageEntryId, ...event.toolResultEntryIds];
            return { entries: targets.map((targetId) => ({ type: "context_edit", targetId, replacement: null })) };
        });
    } });
    const [, next] = await pi.prompt("try", fauxAssistantMessage([
        { type: "text", text: "truncated reply" }, fauxToolCall(TOOL, { step: "check" }, { id: "discarded_call" }),
    ], { stopReason: "length" }), reply("done"));
    assert.equal(pi.manager.getEntries().filter((entry) => entry.type === "context_edit" && entry.replacement === null).length, 2);
    assert.ok(!conversation(next).some((message) => message.role === "toolResult" || textOf(message).includes("truncated reply")));
});
