## What this changes

<!-- What and why. Link the issue if there is one. -->

## Acceptance line

<!-- The line of docs/acceptance.md this adds, edits or proves (A1, A2, ...), or "none" and why. -->

## Risk and how to revert

<!-- What could break, and for whom; whether it touches a sensitive path (docs/review.md).
How to undo it: a revert of this pull request, or what else a revert needs. -->

## Checks

- [ ] Tests run (`uv run --locked --extra dev pytest -q -n auto tests`), and a behavior change comes with a test
- [ ] If `scripts/ci_changes.py` says `disk=true`: `uv run --locked --extra dev bash scripts/disk_tests.sh` on a Mac at the last commit, output above
- [ ] For a curation change: the synthetic golden (`uv run --locked --extra dev python tests/golden/synthetic_build.py /tmp/syn --check`); if the output is meant to change, regenerated with `--update` and explained above
- [ ] For a command added, renamed or removed: the lists in `tests/test_public_commands.py`
- [ ] `uv run --locked --extra dev ruff check src tests`
- [ ] `uv run --locked --extra dev mypy`
- [ ] Docs updated (README, CLAUDE.md, docs/) where the behavior they describe changed
- [ ] No personal data and no real samples: fixtures use generated audio and invented names (Acme, Northwind, ...), and no real vendor, pack or person is named
- [ ] For a device profile: every value cites a manual page or is marked a convention, and what I checked on the hardware is described above
