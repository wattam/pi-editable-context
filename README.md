# Pi Editable Context

Let the model edit the context it sees on its next request. Edits do not change Pi's session history or tool declarations.

## Requirements

- Pi 1.10.0. Recheck compatibility before using a newer release.

## Install

Once the repository is public:

```sh
pi install git:github.com/Wattam/pi-editable-context
```

To install from a checkout, run `pi install /path/to/pi-editable-context`. Pi discovers checkouts in the agent's `extensions/` directory automatically. Do not install a second copy.

## Enable

If you use the parent agent repository's `settings.json`, remove `"-extensions/pi-editable-context/index.ts"` from `extensions` and run `/reload`. Restore the exclusion and reload to disable the extension.

## Behavior

- **Context file.** Pi replaces the session file's `.jsonl` suffix with `.context.json`. With `--no-session`, it keeps all context data in a private per-session directory under the OS temp directory. The directory survives `/reload` and is removed when the extension shuts down for the session.
- **Format.** The file is pretty-printed `{"messages": [...]}` in Pi's message format, without system messages. Pi supplies the system prompt and tools. The `context_management` prompt section tells the model where and how to edit the file.
- **Merge.** Before each request and after each round, the extension adopts a valid edit and appends newer Pi messages in order. The first request seeds from the active branch. A deleted file is re-seeded and gets a note in the next `[harness]` line. Pi recovery omissions also remove the discarded messages from the merged context. The `<base>.context.state.json` sidecar stores sync and rollback state.
- **Images.** Use blocks such as `{"type": "image", "path": "/absolute/path.png"}`. Inline images from Pi history are stored by content hash in `<base>.context-images/`. Path images are loaded for the request and follow Pi's image settings and the model's input limits.
- **Validation.** A changed file must be valid JSON with a `messages` array. Messages need a supported role, correctly typed required fields, and valid content blocks. Results must match earlier tool calls, and calls must have results except those in the current batch. Image paths must load within limits, and the model must accept images. The extension saves an invalid version to `<base>.context.rejected.json`, restores the last valid context, appends any new messages, warns, and records the reason in the next `[harness]` line.
- **Provider rejection.** If the first request after an edit receives a recognized tool-pairing, thinking-signature, or image error, the extension saves the version sent to the provider and restores the last accepted context, plus newer Pi messages and round status lines. It warns and notes the rejection in the next `[harness]` line. It does not retry the request. Send a new prompt to continue. Rate limits, authentication failures, aborts, billing limits, and context overflow do not trigger rollback.
- **Round status.** Each round appends one user message to the file, including the final round. It is not saved in Pi history and does not start a request. Rounds restart at 1 for each prompt, not for automatic retries. Missing values are `unknown`. The format is:

  ```text
  [harness] round <n> | last request <input> / <window> tokens | total in <in>, out <out>, cached <cached> | cost <cost> | <elapsed>
  ```

  Input includes cache reads and writes. Totals and elapsed time cover the run. Rejection, rollback, and re-seed notes follow another ` | `.
- **Compaction.** Manual, threshold, and overflow compaction are cancelled without a summary request. Cancelled `/compact` and context-overflow errors show `Compaction is disabled by pi-editable-context. Edit <path> to reduce context.` In non-UI modes the warning goes to stderr. The TUI warns after the run if the last request used at least 85% of a known context window.
- **Lifecycle.** `/tree` saves the old file as `<base>.context.<old-leaf-id>.json` and re-seeds from the new branch. Forks and clones get their own files. `/reload` and `/resume` keep the context. Disabling the extension leaves the file alone; enabling it again appends Pi messages added since the last sync on the same branch.
- **Event.** After each merge, `pi-editable-context:messages` sends `{ sessionId, messages }` over `pi.events`, with loaded image blocks. The parent agent's `/context` command uses matching events to estimate messages and summaries.
- **Claude Agent.** The compatible `pi-claude-agent-provider` rebuilds a native session when an edit no longer matches its checkpoint and the Pi branch is unchanged. The new session receives the edited history as a replay checkpoint. Later appends resume that session. The old native transcript stays intact and Claude's prompt cache restarts.

## Development

Use Node.js 26 and Pi 1.10.0. Run from this package directory:

```sh
npm ci
npm run link:host
npm run typecheck
npm test
```

For a checkout outside the managed Pi `extensions/` directory, set `PI_HOST_NODE_MODULES` to the Pi release's `node_modules` directory before linking. Run `npm run link:host` again after `npm ci`. Pi supplies the peer packages at runtime.

Tests use faux providers and local HTTP fixtures. They require no provider credentials. Run `npm run test:unit` or `npm run test:integration` to select a suite.

## License

[MIT](LICENSE).
