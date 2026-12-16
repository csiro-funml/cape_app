# AGENTS.md

Guidance for coding agents (Claude Code, Codex, etc.) working on the CaPE app. Setup, layout and test commands
live in [README.md](README.md), and contribution rules, including which docs to update, in
[CONTRIBUTING.md](CONTRIBUTING.md). They are not repeated here. Read the [Quick start](README.md#quick-start) and
[Testing](README.md#testing) sections and CONTRIBUTING.md before changing code. [INSTALL.md](INSTALL.md) covers
installation and dependencies, [docs/reference.md](docs/reference.md) describes how the app behaves, and
[USER_GUIDE.md](USER_GUIDE.md) is the end-user walkthrough.

## Coding principles

- **KISS.** Prefer the simplest thing that works. Plain functions over class hierarchies, direct code over
  configurable frameworks.
- **YAGNI.** Build what the task needs, not what it might need later. No speculative options, flags,
  abstractions or "future-proofing".
- **DRY.** Reuse existing helpers before writing new ones (search first). Give repeated magic numbers a single
  named constant, and have tests reference that constant rather than repeat the literal. Do not abstract
  things that only *look* alike.
- **Match the surrounding code.** Follow the naming, comment density and idioms of the file you are editing.
  Keep diffs focused on the task; don't reformat or refactor unrelated code.
- **Python:** type hints throughout. Each package keeps its config in its own `pyproject.toml`.
- **Frontend:** React function components and hooks, plain CSS in `styles.css`. Put pure, testable logic in
  a small module (like `workspace.js` or `graphExport.js`) with a matching `*.test.js`.

## Before you call a change done

- Meet the testing and docs rules in [CONTRIBUTING.md](CONTRIBUTING.md).
- For UI changes, look at the result in the running app (`./start_app.sh`), not just the build. If you
  can't, say so.
- Report results honestly. If a test fails, say so and include the output. If a failure might predate your
  change, confirm it (e.g. `git stash`, rerun, `git stash pop`) instead of assuming. List any verification
  step you skipped.
