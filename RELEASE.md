# Release policy

`video-use` uses Semantic Versioning:

- PATCH: compatible fixes to helpers, documentation, or quality checks.
- MINOR: compatible EDL fields, CLI commands, engines, or workflow features.
- MAJOR: incompatible EDL, cache, command-line, or skill-contract changes.

## Release checklist

1. Update `CHANGELOG.md` and the version in `pyproject.toml`.
2. Run `uv run video-use release-check`. It checks the lockfile, source
   compilation, diff whitespace, Ruff, branch coverage, unit/integration tests,
   real ffmpeg E2E renders, package build, and clean-wheel CLI/resources.
3. Run `uv run video-use doctor --json` in the target operator environment.
4. Merge through a reviewed pull request after the local release report passes.
5. Tag the merge commit as `vX.Y.Z` and attach the changelog section to the
   release. Do not tag feature branches.

Hosted Scribe and GPU ASR probes are opt-in release checks because they can
spend credits or download large models. Record their result in release notes
when an ASR integration changed.

The 0.2.0 hosted/local ASR validation record is in
[`docs/pilot-2026-08-11.md`](docs/pilot-2026-08-11.md).
