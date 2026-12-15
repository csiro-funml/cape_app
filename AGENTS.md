# AGENTS.md

Guidance for coding agents (Claude Code, Codex, etc.) working on the CaPE demo. Setup, layout, test commands
and contribution rules live in [README.md](README.md) and are not repeated here. Read the
[Quick start](README.md#quick-start), [Testing](README.md#testing) and [Contributing](README.md#contributing)
sections before changing code. [INSTALL.md](INSTALL.md) covers installation and dependencies,
[docs/reference.md](docs/reference.md) describes how the demo behaves, and [USER_GUIDE.md](USER_GUIDE.md) is the
end-user walkthrough: update it and its screenshots in `docs/images/` when a change alters what users see or do.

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

- Run the checks in [README.md#testing](README.md#testing) for every area you touched, and add or update
  tests for new behaviour and bug fixes.
- For UI changes, look at the result in the running app (`./start_demo.sh`), not just the build. If you
  can't, say so.
- Report results honestly. If a test fails, say so and include the output. If a failure might predate your
  change, confirm it (e.g. `git stash`, rerun, `git stash pop`) instead of assuming. List any verification
  step you skipped.
- Update the docs in the same change when behaviour, config or setup changes.
