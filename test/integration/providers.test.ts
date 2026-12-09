import assert from "node:assert/strict";
import { writeFileSync } from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { join } from "node:path";
import test, { type TestContext } from "node:test";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { Api, Model } from "@earendil-works/pi-ai";
import type { ExtensionContext } from "@earendil-works/pi-coding-agent";
import { call, PNG, reply, startPi, textOf } from "../fixtures/pi-host.ts";

const LOG = `FAILED test_login\n${"stack frame\n".repeat(500)}`;
const SHORT = "FAIL test_login: expected 200, got 401";

type Body = Record<string, unknown> & { messages?: Record<string, unknown>[]; input?: Record<string, unknown>[] };

/** A local endpoint that records each request body and answers 400, so no request leaves the machine. */
async function endpoint(t: TestContext) {
    const bodies: { url: string; body: Body }[] = [];
    const server = createServer((request, response) => {
        let data = "";
        request.on("data", (chunk) => { data += chunk; });
        request.on("end", () => {
            bodies.push({ url: request.url ?? "", body: JSON.parse(data) as Body });
            response.writeHead(400, { "content-type": "application/json" });
            response.end(JSON.stringify({ type: "error", error: { type: "invalid_request_error", message: "fixture stop" } }));
        });
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    t.after(() => new Promise<void>((resolve) => server.close(() => resolve())));
    return { bodies, port: (server.address() as AddressInfo).port };
}

const APIS: { api: Api; path: string; toolResult: (body: Body) => unknown[] }[] = [
    {
        api: "anthropic-messages", path: "",
        toolResult: (body) => (body.messages ?? []).flatMap((message) => Array.isArray(message.content)
            ? message.content.filter((block: { type: string }) => block.type === "tool_result") : []),
    },
    { api: "openai-responses", path: "/v1", toolResult: (body) => (body.input ?? []).filter((item) => item.type === "function_call_output") },
    { api: "openai-completions", path: "/v1", toolResult: (body) => (body.messages ?? []).filter((message) => message.role === "tool") },
];

for (const { api, path, toolResult } of APIS) {
    test(`the edited context is what ${api} receives`, async (t) => {
        const { bodies, port } = await endpoint(t);
        let registry: ExtensionContext["modelRegistry"] | undefined;
        const pi = await startPi(t, {
            before(host) {
                host.registerProvider("wire", {
                    baseUrl: `http://127.0.0.1:${port}${path}`, api, apiKey: "fixture-key",
                    models: [{
                        id: "wire-model", name: "Wire", reasoning: false, input: ["text", "image"],
                        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }, contextWindow: 100_000, maxTokens: 1_000,
                    }],
                });
                host.on("session_start", (_event, ctx) => { registry = ctx.modelRegistry; });
            },
        });
        pi.actions.set("log", () => LOG);
        await pi.prompt("run tests", call("log", "call_log"), reply("tests failed"));
        const image = join(pi.paths.root, "shot.png");
        writeFileSync(image, Buffer.from(PNG, "base64"));
        pi.writeContext([
            ...pi.readContext().map((message): AgentMessage => {
                if (message.role === "toolResult") return { ...message, content: [{ type: "text", text: SHORT }] };
                if (message.role === "user" && textOf(message) === "run tests") return { ...message, content: "run the test suite" };
                return message;
            }),
            { role: "user", content: [{ type: "text", text: "this screenshot" }, { type: "image", path: image }], timestamp: Date.now() },
        ]);
        const model = registry?.find("wire", "wire-model") as Model<Api> | undefined;
        assert.ok(model);
        await pi.session.setModel(model);
        await pi.prompt("continue");
        assert.equal(bodies.length, 1);
        const { body } = bodies[0];
        const wire = JSON.stringify(body);
        for (const expected of ["run the test suite", SHORT, "[harness] round 1", "this screenshot", PNG, "continue", "<context_management>"]) {
            assert.ok(wire.includes(expected), expected);
        }
        assert.ok(!wire.includes("stack frame"));
        assert.ok(!wire.includes("run tests\""));
        const results = toolResult(body);
        assert.equal(results.length, 1);
        assert.ok(JSON.stringify(results[0]).includes(SHORT));
    });
}
