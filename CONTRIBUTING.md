# Contributing

Thanks for helping improve the CaPE app. Report bugs and suggest changes in the repository's GitHub issues, and
propose code or doc changes as pull requests.

## Pull requests

- **Outside the csiro-funml organisation,** fork the repository and open a pull request from a branch of your fork.
  **Inside it,** push a branch to this repository instead. Either way, don't commit directly to `main`.
- Follow the coding principles in [AGENTS.md](AGENTS.md). They apply to people as well as coding agents.
- Keep each pull request to one concern, and use imperative commit subjects (e.g. "Add CSV uploads with
  preprocessing").
- Add or update tests for new behaviour and bug fixes, and check that the [tests](README.md#testing) for every area
  you touched pass and the frontend builds.
- Update the docs in the same pull request: [USER_GUIDE.md](USER_GUIDE.md) and its screenshots in `docs/images/`
  when what users see or do changes, [docs/reference.md](docs/reference.md) for behaviour, config keys or API
  routes, and [INSTALL.md](INSTALL.md) when setup changes.
- Don't commit generated artefacts (`dist/`, `node_modules/`, `.venv/`, caches, `examples/data/`) or secrets.
- Check that the diff contains only what the change needs.

By contributing, you agree that your contributions are licensed under the project's [Apache License 2.0](LICENSE).
