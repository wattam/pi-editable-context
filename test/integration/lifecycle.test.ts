import assert from "node:assert/strict";
import { existsSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import test from "node:test";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { SessionManager } from "@earendil-works/pi-coding-agent";
import { conversation, failure, harnessLines, reply, specPaths, startPi, systemPrompt, textOf, workspace, type Pi } from "../fixtures/pi-host.ts";

function lines(messages: readonly { role: string; content?: unknown }[]): string[] {
    return messages.map((message) => `${message.role}:${textOf(message)}`);
}

/** Rewrites the first prompt in the file and has the next request adopt it. */
async function adoptEdit(pi: Pi) {
    await pi.prompt("hello", reply("hi"));
    pi.writeContext(pi.readContext().map((message): AgentMessage => message.role === "user" && textOf(message) === "hello"
        ? { ...message, content: [{ type: "text", text: "edited hello" }] } : message));
    const [request] = await pi.prompt("second", reply("ok"));
    assert.equal(textOf(conversation(request)[0]), "edited hello");
}

function reopen(pi: Pi) {
    return SessionManager.open(pi.manager.getSessionFile()!, pi.paths.sessionDir);
}

test("the edited context survives /reload", async (t) => {
    const pi = await startPi(t);
    await adoptEdit(pi);
    await pi.session.reload();
    const [request] = await pi.prompt("third", reply("ok"));
    assert.equal(textOf(conversation(request)[0]), "edited hello");
    assert.ok(!harnessLines(pi.readContext()).some((line) => line.includes("re-seeded")));
});

test("a resumed session continues from the file", async (t) => {
    const first = await startPi(t);
    await adoptEdit(first);
    const before = first.readContext();
    await first.close();
    const pi = await startPi(t, { paths: first.paths, sessionManager: reopen(first), reason: "resume" });
    const [request] = await pi.prompt("third", reply("ok"));
    assert.deepEqual(lines(conversation(request)), [...lines(before), "user:third"]);
});

test("a disabled run leaves the file alone and re-enabling appends what was missed", async (t) => {
    const first = await startPi(t);
    await adoptEdit(first);
    const { file } = first.contextPaths;
    const before = readFileSync(file, "utf8");
    await first.close();
    const off = await startPi(t, { paths: first.paths, sessionManager: reopen(first), reason: "resume", enabled: false });
    const [raw] = await off.prompt("while off", reply("noted"));
    assert.equal(textOf(conversation(raw)[0]), "hello");
    assert.ok(!systemPrompt(raw).includes("<context_management>"));
    await off.close();
    assert.equal(readFileSync(file, "utf8"), before);
    const on = await startPi(t, { paths: first.paths, sessionManager: reopen(first), reason: "resume" });
    const [request] = await on.prompt("back", reply("ok"));
    const edited = (JSON.parse(before) as { messages: AgentMessage[] }).messages;
    assert.deepEqual(lines(conversation(request)), [...lines(edited), "user:while off", "assistant:noted", "user:back"]);
});

test("/tree archives the old file and re-seeds from the new branch", async (t) => {
    const pi = await startPi(t);
    await adoptEdit(pi);
    const { file, archive } = pi.contextPaths;
    const before = readFileSync(file, "utf8");
    const oldLeaf = pi.manager.getLeafId()!;
    const target = pi.manager.getBranch().find((entry) => entry.type === "message" && entry.message.role === "assistant");
    assert.ok(target);
    await pi.session.navigateTree(target.id, { summarize: false });
    assert.equal(readFileSync(archive(oldLeaf), "utf8"), before);
    assert.deepEqual(lines(pi.readContext()), ["user:hello", "assistant:hi"]);
    assert.deepEqual(pi.warnings, [`pi-editable-context: branch changed; context re-seeded in ${file}. Previous context saved at ${archive(oldLeaf)}.`]);
    const [request] = await pi.prompt("other way", reply("ok"));
    assert.deepEqual(lines(conversation(request)), ["user:hello", "assistant:hi", "user:other way"]);
    assert.ok(harnessLines(pi.readContext())[0].endsWith(" | context re-seeded: branch changed"));
});

test("/tree with a missing context file re-seeds without naming an archive or reporting a deletion", async (t) => {
    const pi = await startPi(t);
    await adoptEdit(pi);
    const { file, archive } = pi.contextPaths;
    const oldLeaf = pi.manager.getLeafId()!;
    writeFileSync(archive(oldLeaf), "earlier archive\n");
    rmSync(file);
    const target = pi.manager.getBranch().find((entry) => entry.type === "message" && entry.message.role === "assistant");
    assert.ok(target);
    await pi.session.navigateTree(target.id, { summarize: false });
    assert.equal(readFileSync(archive(oldLeaf), "utf8"), "earlier archive\n");
    assert.deepEqual(lines(pi.readContext()), ["user:hello", "assistant:hi"]);
    assert.deepEqual(pi.warnings, [`pi-editable-context: branch changed; context re-seeded in ${file}.`]);
    await pi.prompt("other way", reply("ok"));
    const [line] = harnessLines(pi.readContext());
    assert.ok(line.endsWith(" | context re-seeded: branch changed"));
    assert.ok(!line.includes("deleted"));
});

test("a branch change while the extension is off re-seeds the file from the new branch with a note", async (t) => {
    const first = await startPi(t);
    await adoptEdit(first);
    await first.close();
    const off = await startPi(t, { paths: first.paths, sessionManager: reopen(first), reason: "resume", enabled: false });
    const target = off.manager.getBranch().find((entry) => entry.type === "message" && entry.message.role === "assistant");
    assert.ok(target);
    await off.session.navigateTree(target.id, { summarize: false });
    await off.prompt("other way", reply("ok"));
    await off.close();
    const on = await startPi(t, { paths: first.paths, sessionManager: reopen(first), reason: "resume" });
    const [request] = await on.prompt("back", reply("done"));
    assert.deepEqual(lines(conversation(request)), ["user:hello", "assistant:hi", "user:other way", "assistant:ok", "user:back"]);
    assert.ok(harnessLines(on.readContext())[0].endsWith(" | context re-seeded: branch changed"));
});

test("a fork gets its own file seeded from its own history", async (t) => {
    const paths = workspace(t);
    const first = await startPi(t, { paths });
    await adoptEdit(first);
    const original = readFileSync(first.contextPaths.file, "utf8");
    const forkFile = reopen(first).createBranchedSession(first.manager.getLeafId()!);
    assert.ok(forkFile);
    await first.close();
    assert.equal(existsSync(specPaths(forkFile).file), false);
    const fork = await startPi(t, { paths, sessionManager: SessionManager.open(forkFile, paths.sessionDir), reason: "fork" });
    const [request] = await fork.prompt("forked", reply("ok"));
    assert.deepEqual(lines(conversation(request)), ["user:hello", "assistant:hi", "user:second", "assistant:ok", "user:forked"]);
    assert.notEqual(fork.contextPaths.file, first.contextPaths.file);
    assert.equal(readFileSync(first.contextPaths.file, "utf8"), original);
});


for (const mode of ["reload", "resume"] as const) {
    test(`an edit awaiting its first request retains rollback eligibility across ${mode}`, async (t) => {
        let makeEdit = () => {};
        const first = await startPi(t, { status: 400, before: (extension) => { extension.on("turn_end", () => makeEdit()); } });
        makeEdit = () => first.writeContext(first.readContext().map((message) => message.role === "user" && textOf(message) === "original"
            ? { ...message, content: "unsent edit" } : message));
        await first.prompt("original", reply("ok"));
        makeEdit = () => {};
        assert.equal(textOf(first.readContext()[0]), "unsent edit");
        let pi = first;
        if (mode === "reload") await pi.session.reload();
        else {
            await first.close();
            pi = await startPi(t, { paths: first.paths, sessionManager: reopen(first), status: 400, reason: "resume" });
        }
        const [request] = await pi.prompt("next", failure("Invalid `signature` in `thinking` block"));
        assert.equal(textOf(conversation(request)[0]), "unsent edit");
        assert.equal(textOf(pi.readContext()[0]), "original");
        assert.match(readFileSync(pi.contextPaths.rejected, "utf8"), /unsent edit/);
    });
}

for (const renamed of [false, true]) {
    test(`resume recovers a sync interrupted ${renamed ? "after" : "before"} the context rename`, async (t) => {
        let beforeReply = () => {};
        const first = await startPi(t, { before: (extension) => { extension.on("after_provider_response", () => beforeReply()); } });
        const { file, base } = first.contextPaths;
        const sidecar = `${base}.context.state.json`;
        let previousState = "";
        let previousFile = "";
        beforeReply = () => {
            previousState = readFileSync(sidecar, "utf8");
            previousFile = readFileSync(file, "utf8");
        };
        await first.prompt("original", reply("reply written once"));
        await first.close();
        const prepared = readFileSync(file, "utf8");
        const state = JSON.parse(previousState).state;
        writeFileSync(sidecar, JSON.stringify({ state, prepared: JSON.parse(readFileSync(sidecar, "utf8")).state }));
        if (!renamed) {
            writeFileSync(`${file}.stage`, prepared);
            writeFileSync(file, previousFile);
        }
        const current = first.readContext();
        first.writeContext(current.map((message) => message.role === "user" && textOf(message) === "original"
            ? { ...message, content: "external edit" } : message));
        const pi = await startPi(t, { paths: first.paths, sessionManager: reopen(first), reason: "resume" });
        const [request] = await pi.prompt("next", reply("ok"));
        assert.deepEqual(lines(conversation(request)).filter((line) => !line.startsWith("user:[harness]")),
            ["user:external edit", "assistant:reply written once", "user:next"]);
    });
}
