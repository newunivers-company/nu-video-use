# Release policy

`video-use` uses Semantic Versioning:

- PATCH: compatible fixes to helpers, documentation, or quality checks.
- MINOR: compatible EDL fields, CLI commands, engines, or workflow features.
- MAJOR: incompatible EDL, cache, command-line, or skill-contract changes.

## Release checklist

1. Update `CHANGELOG.md` and the version in `pyproject.toml`.
2. Run `uv run video-use release-check`. It checks the lockfile, source
   compilation, diff whitespace, Ruff, the 57% fast and 65% aggregate branch
   coverage floors plus per-critical-module ratchets, unit/integration tests,
   real ffmpeg E2E renders, two byte-identical package builds, and clean wheel
   and normalized-sdist installs. Retain
   `dist/release-manifest.json` as the artifact identity record.
3. Run `uv run video-use release-evidence --json dist/release-evidence-report.json`
   on the approved NAS. This re-hashes every historical snapshot and binds required evidence
   IDs to exact tree hashes; any stale staging or pending archive fails release.
4. Run `uv run video-use release-finalize` to bind the release manifest,
   artifact hashes, evidence manifest/report, commit, and required experiment
   trees into `dist/release-attestation.json`. For an ASR release, also pass
   `--require-asr`, `--quality-report`, and `--stability-report`.
5. Run `uv run video-use doctor --route <production-route> --json` in the target
   operator environment. A local/quality route is not ready unless its imports
   and CUDA probe pass; a hosted route is not ready without its credential.
6. For ASR changes, run `asr-eval --profile release --gate` on the 90-clip
   verified corpus and `asr-stability --profile release` on three independent
   runs. Archive every passing or failing run.
7. Merge through a reviewed pull request after the local release report passes.
8. Tag the merge commit as `vX.Y.Z` and attach the changelog section to the
   release. Do not tag feature branches.

Hosted Scribe and GPU ASR probes are opt-in release checks because they can
spend credits or download large models. Record their result in release notes
when an ASR integration changed.

The 0.2.0 hosted/local ASR validation record is in
[`docs/pilot-2026-08-11.md`](docs/pilot-2026-08-11.md).
