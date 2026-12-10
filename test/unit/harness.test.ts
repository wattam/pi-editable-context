import assert from "node:assert/strict";
import test from "node:test";
import type { AssistantMessage, Usage } from "@earendil-works/pi-ai";
import { formatElapsed, formatHarnessLine, formatTokens, isTranscriptRejection, reportedUsage, sectionText } from "../../index.ts";

function usage(input: number, cacheRead: number, cacheWrite: number, output: number, total: number): Usage {
    return {
        input, output, cacheRead, cacheWrite, totalTokens: input + output + cacheRead + cacheWrite,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total },
    };
}

function assistant(fields: Partial<AssistantMessage> = {}): AssistantMessage {
    return {
        role: "assistant", content: [], api: "anthropic-messages", provider: "anthropic", model: "claude",
        usage: usage(0, 0, 0, 0, 0), stopReason: "stop", timestamp: 1, ...fields,
    };
}

const FIRST = assistant({ usage: usage(5_000, 50_000, 3_000, 1_500, 0.12) });
const SECOND = assistant({ usage: usage(600, 50_000, 0, 1_400, 0.10) });
const THIRD = assistant({ usage: usage(1_400, 50_000, 10_000, 1_300, 0.09) });
const SILENT = assistant();

test("token counts are abbreviated with one decimal and no trailing .0", () => {
    const cases: [number, string][] = [
        [0, "0"], [999, "999"], [1_000, "1k"], [1_234, "1.2k"], [4_200, "4.2k"], [61_400, "61.4k"], [200_000, "200k"],
        [1_000_000, "1m"], [1_240_000, "1.2m"],
    ];
    for (const [value, expected] of cases) assert.equal(formatTokens(value), expected, String(value));
});

test("elapsed time uses seconds, then minutes, then hours with zero-padded smaller units", () => {
    const cases: [number, string][] = [
        [0, "0s"], [12_000, "12s"], [59_999, "59s"], [60_000, "1m 00s"], [65_000, "1m 05s"], [3_599_000, "59m 59s"],
        [3_665_000, "1h 01m 05s"],
    ];
    for (const [ms, expected] of cases) assert.equal(formatElapsed(ms), expected, String(ms));
});

test("usage counts as reported only when some token count is positive", () => {
    assert.equal(reportedUsage(undefined), false);
    assert.equal(reportedUsage(usage(0, 0, 0, 0, 0.5)), false);
    assert.equal(reportedUsage(usage(0, 1, 0, 0, 0)), true);
    assert.equal(reportedUsage(usage(0, 0, 0, 1, 0)), true);
});

test("the harness line reports the last request, window, run totals, cost, and elapsed time", () => {
    const line = formatHarnessLine({ round: 3, last: THIRD, window: 200_000, run: [FIRST, SECOND, THIRD], elapsedMs: 65_000 }, []);
    assert.equal(line, "[harness] round 3 | last request 61.4k / 200k tokens | total in 170k, out 4.2k, cached 150k | cost $0.31 | 1m 05s");
});

test("unavailable usage and window appear as unknown, never as 0", () => {
    assert.equal(formatHarnessLine({ round: 1, last: SILENT, run: [SILENT], elapsedMs: 12_000 }, []),
        "[harness] round 1 | last request unknown / unknown tokens | total in unknown, out unknown, cached unknown | cost unknown | 12s");
    assert.equal(formatHarnessLine({ round: 1, window: 0, run: [], elapsedMs: 0 }, []),
        "[harness] round 1 | last request unknown / unknown tokens | total in unknown, out unknown, cached unknown | cost unknown | 0s");
});

test("a request without usage never reuses an earlier request's value", () => {
    assert.equal(formatHarnessLine({ round: 2, last: SILENT, window: 200_000, run: [FIRST, SILENT], elapsedMs: 3_000 }, []),
        "[harness] round 2 | last request unknown / 200k tokens | total in 58k, out 1.5k, cached 50k | cost $0.12 | 3s");
});

test("a reported cost of 0 appears as $0.00", () => {
    const free = assistant({ usage: usage(800, 0, 0, 20, 0) });
    assert.equal(formatHarnessLine({ round: 1, last: free, window: 128_000, run: [free], elapsedMs: 1_000 }, []),
        "[harness] round 1 | last request 800 / 128k tokens | total in 800, out 20, cached 0 | cost $0.00 | 1s");
});

test("notes follow the line, each after a further separator", () => {
    const line = formatHarnessLine({ round: 1, last: SILENT, run: [SILENT], elapsedMs: 0 }, ["first note", "second note"]);
    assert.match(line, / \| 0s \| first note \| second note$/);
});

const REJECTIONS = [
    "messages.3: `tool_use` ids were found without `tool_result` blocks immediately after: toolu_01",
    "messages.1.content.0: unexpected `tool_use_id` found in `tool_result` blocks: toolu_01",
    "No tool output found for function call call_abc.",
    "No tool call found for function call output with call_id call_abc.",
    "An assistant message with 'tool_calls' must be followed by tool messages responding to each 'tool_call_id'.",
    "Messages with role 'tool' must be a response to a preceding message with 'tool_calls'",
    "Please ensure that the number of function response parts is equal to the number of function call parts.",
    "There is not the same number of function calls and responses.",
    "messages.1.content.0: Invalid `signature` in `thinking` block",
    "thinking block has an invalid signature",
    "The encrypted content for item rs_123 could not be verified.",
    "Could not process image",
    "Invalid image data in message 2",
    "messages.0.content.1.image.source.base64: image exceeds 5 MB maximum",
];

test("provider 400-class errors about tool pairing, thinking signatures, and images are transcript rejections", () => {
    for (const errorMessage of REJECTIONS) {
        for (const status of [400, 422, undefined]) {
            assert.equal(isTranscriptRejection(assistant({ stopReason: "error", errorMessage }), status), true, `${status} ${errorMessage}`);
        }
    }
});

test("rate limits, authentication, cancellation, overflow, and unrelated errors are not transcript rejections", () => {
    const pairing = REJECTIONS[0];
    for (const status of [401, 403, 429, 500]) {
        assert.equal(isTranscriptRejection(assistant({ stopReason: "error", errorMessage: pairing }), status), false, String(status));
    }
    assert.equal(isTranscriptRejection(assistant({ stopReason: "aborted", errorMessage: pairing }), undefined), false);
    assert.equal(isTranscriptRejection(assistant({ stopReason: "stop", errorMessage: pairing }), 400), false);
    assert.equal(isTranscriptRejection(assistant({ stopReason: "error", errorMessage: "prompt is too long: image too large" }), 400), false);
    for (const errorMessage of ["Invalid value for temperature", "429 Too Many Requests: rate limit exceeded", "You exceeded your current quota"]) {
        assert.equal(isTranscriptRejection(assistant({ stopReason: "error", errorMessage }), 400), false, errorMessage);
    }
    assert.equal(isTranscriptRejection(assistant({ stopReason: "error" }), 400), false);
});

test("the system prompt section names the file and explains script edits and the harness line", () => {
    const path = "/home/u/.pi/agent/sessions/s/abc.context.json";
    assert.equal(sectionText(path), [
        "Your editable context is stored in `/home/u/.pi/agent/sessions/s/abc.context.json` as `{\"messages\": [...]}` in Pi's message format. "
        + "Pi writes it before every request. You can edit it to remove, shorten, reorder, or insert anything. If the file changes, your version is "
        + "what gets sent next, followed by any messages added since. Keep every tool call paired with its result. Edit the file with a script, such "
        + "as `jq` or Node, that selects entries by `role`, `toolCallId`, tool name (`name` on `toolCall` blocks, `toolName` on `toolResult` messages), "
        + "or tool-call `arguments`. Do not read the whole file. To drop a tool call, remove its `toolCall` block and its `toolResult` message, and "
        + "delete any assistant message left without content. Good context management reduces overhead and removes irrelevant information so you can "
        + "stay focused and do better work. Replace stale output with the relevant facts and the path to the full output if one exists. To view an "
        + 'image, add `{"type": "image", "path": "<absolute path>"}` to a user message in the file; you will see it on the next request.',
        "After each round, Pi appends one `[harness]` line with the round number, the last request's input size and context window, tokens and cost "
        + "so far, and elapsed time.",
    ].join("\n\n"));
});

test("the system prompt section drops the removed wording and places the script-edit sentences after the pairing rule", () => {
    const text = sectionText("/agent/sessions/s.context.json");
    assert.ok(!text.includes("with any tool"));
    assert.ok(!text.includes("When the task is done"));
    const order = [
        "Keep every tool call paired with its result. ",
        "Edit the file with a script, such as `jq` or Node, that selects entries by `role`, `toolCallId`, "
        + "tool name (`name` on `toolCall` blocks, `toolName` on `toolResult` messages), or tool-call `arguments`. ",
        "Do not read the whole file. ",
        "To drop a tool call, remove its `toolCall` block and its `toolResult` message, and delete any assistant message left without content. ",
        "Good context management reduces overhead",
    ];
    assert.ok(text.includes(order.join("")), text);
});
