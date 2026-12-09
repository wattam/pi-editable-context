import assert from "node:assert/strict";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import test from "node:test";
import type { TranscriptContext } from "@earendil-works/pi-ai";
import { call, conversation, harnessLines, PNG, reply, sha256, startPi, TEXT_MODEL, type Pi } from "../fixtures/pi-host.ts";

function images(request: TranscriptContext) {
    return conversation(request).flatMap((message) => Array.isArray(message.content)
        ? message.content.filter((block) => block.type === "image").map((block) => ({ role: message.role, ...block }))
        : []);
}

/** Has the model add a user message showing `path`, as the system prompt section describes. */
function viewImage(pi: Pi, path: string) {
    pi.actions.set("view", () => {
        pi.writeContext([...pi.readContext(), { role: "user", content: [{ type: "text", text: "look" }, { type: "image", path }], timestamp: Date.now() }]);
        return "added";
    });
    return pi.prompt("show me", call("view", "call_view"), reply("seen"));
}

test("inline images in history are stored by hash and sent from their path", async (t) => {
    const pi = await startPi(t);
    pi.actions.set("shot", () => [{ type: "text", text: "screenshot" }, { type: "image", data: PNG, mimeType: "image/png" }]);
    const requests = await pi.prompt("take a screenshot", call("shot", "call_shot"), reply("done"));
    const path = join(pi.contextPaths.images, `${sha256(PNG)}.png`);
    const result = pi.readContext().find((message) => message.role === "toolResult");
    assert.deepEqual(result?.content, [{ type: "text", text: "screenshot" }, { type: "image", path }]);
    assert.deepEqual(readFileSync(path), Buffer.from(PNG, "base64"));
    assert.deepEqual(images(requests[1]), [{ role: "toolResult", type: "image", data: PNG, mimeType: "image/png" }]);
    assert.ok(readFileSync(pi.manager.getSessionFile()!, "utf8").includes(PNG));
});

test("an image path added to the file is sent as image content on the next request", async (t) => {
    const pi = await startPi(t);
    const path = join(pi.paths.root, "shot.png");
    writeFileSync(path, Buffer.from(PNG, "base64"));
    const requests = await viewImage(pi, path);
    assert.deepEqual(images(requests[1]), [{ role: "user", type: "image", data: PNG, mimeType: "image/png" }]);
    assert.ok(!existsSync(pi.contextPaths.rejected));
});

test("an image edit is rejected on a model without image input", async (t) => {
    const pi = await startPi(t, { model: TEXT_MODEL });
    const path = join(pi.paths.root, "shot.png");
    writeFileSync(path, Buffer.from(PNG, "base64"));
    const requests = await viewImage(pi, path);
    assert.deepEqual(images(requests[1]), []);
    assert.ok(harnessLines(pi.readContext())[0].endsWith(
        ` | context edit rejected: image input not supported by ${TEXT_MODEL}; previous context restored, your version saved at ${pi.contextPaths.rejected}`));
    assert.ok(readFileSync(pi.contextPaths.rejected, "utf8").includes(path));
});

test("an image edit with a missing path is rejected", async (t) => {
    const pi = await startPi(t);
    const path = join(pi.paths.root, "missing.png");
    const requests = await viewImage(pi, path);
    assert.deepEqual(images(requests[1]), []);
    assert.ok(harnessLines(pi.readContext())[0].endsWith(
        ` | context edit rejected: image ${path}: missing or unreadable; previous context restored, your version saved at ${pi.contextPaths.rejected}`));
});

test("blocked images keep their path in the file but never reach the provider", async (t) => {
    const pi = await startPi(t, { settings: { images: { blockImages: true } } });
    pi.actions.set("shot", () => [{ type: "image", data: PNG, mimeType: "image/png" }]);
    const requests = await pi.prompt("take a screenshot", call("shot", "call_shot"), reply("done"));
    const result = pi.readContext().find((message) => message.role === "toolResult");
    assert.deepEqual(result?.content, [{ type: "image", path: join(pi.contextPaths.images, `${sha256(PNG)}.png`) }]);
    assert.deepEqual(images(requests[1]), []);
});

test("an image edit adopted at turn end is checked against the model used to send it", async (t) => {
    let adopt = () => {};
    const pi = await startPi(t, { before: (extension) => { extension.on("turn_end", () => adopt()); } });
    const path = join(pi.paths.root, "shot.png");
    writeFileSync(path, Buffer.from(PNG, "base64"));
    adopt = () => pi.writeContext([...pi.readContext(), { role: "user", content: [{ type: "image", path }], timestamp: Date.now() }]);
    await pi.prompt("hello", reply("hi"));
    adopt = () => {};
    assert.ok(readFileSync(pi.contextPaths.file, "utf8").includes(path), "the vision model let the turn-end sync adopt the edit");
    const textModel = pi.faux.getModel(TEXT_MODEL);
    assert.ok(textModel);
    await pi.session.setModel(textModel);
    const [request] = await pi.prompt("now text only", reply("done"));
    assert.deepEqual(images(request), []);
    assert.ok(readFileSync(pi.contextPaths.rejected, "utf8").includes(path));
    assert.ok(!readFileSync(pi.contextPaths.file, "utf8").includes(path));
    assert.match(pi.warnings.at(-1) ?? "", /image input not supported by fixture-text/);
    assert.equal(harnessLines(pi.readContext()).length, 2);
});
