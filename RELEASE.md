# Release policy

`video-use` uses Semantic Versioning:

- PATCH: compatible fixes to helpers, documentation, or quality checks.
- MINOR: compatible EDL fields, CLI commands, engines, or workflow features.
- MAJOR: incompatible EDL, cache, command-line, or skill-contract changes.

## Release checklist

1. Update `CHANGELOG.md` and the version in `pyproject.toml`.
2. Run `uv lock --check`, `uv run python -m compileall -q helpers tests`, and
   both pytest groups: `-m "not e2e"` and `-m e2e`.
3. Run `uv run video-use doctor --json` and build a wheel with `uv build`.
4. Install that wheel into a clean virtual environment and smoke-test
   `video-use --help`, `video-use ingest --help`, `video-use validate --help`,
   and `video-use render --help`.
5. Merge through a pull request after both GitHub Actions jobs pass.
6. Tag the merge commit as `vX.Y.Z` and attach the changelog section to the
   release. Do not tag feature branches.

Hosted Scribe and GPU ASR probes are opt-in release checks because they can
spend credits or download large models. Record their result in release notes
when an ASR integration changed.

The 0.2.0 hosted/local ASR validation record is in
[`docs/pilot-2026-08-11.md`](docs/pilot-2026-08-11.md).
