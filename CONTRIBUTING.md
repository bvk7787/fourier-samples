# Contributing

Fourier Samples is kept by one person in their spare time, so answers are best effort. It serves
one setup (a large Sononym-analyzed library, a Digitakt 2, an M8 and a Squid Salmple, macOS and
Linux) and is shared as is: a change that widens it to other setups is more likely a fork.
Questions go in [Discussions](https://github.com/bvk7787/fourier-samples/discussions), bugs and
requests in issues. Follow the [code of conduct](CODE_OF_CONDUCT.md), and report security problems privately
as [SECURITY.md](SECURITY.md) says. Open an issue and wait for a go-ahead before you write code,
tests included.

## Setup

```bash
git clone https://github.com/bvk7787/fourier-samples.git && cd fourier-samples
uv sync --locked --extra dev       # the locked versions; add --extra clap for real builds
uv run fourier demo                # the whole pipeline on a generated library
```

[CLAUDE.md](CLAUDE.md) has the architecture and the rules the code keeps. Read it before a
larger change.

## How a change is made

The same steps whether a person or a coding agent writes it:

1. **An issue says what the user gets.** For a bug, what went wrong and on what.
2. **The acceptance line first.** A change users will notice adds or edits a line in
   [docs/acceptance.md](docs/acceptance.md). Its test is written next and fails on main.
3. **The change, small.** One idea per pull request. It keeps
   [docs/principles.md](docs/principles.md); changing a principle is its own pull request.
4. **Checks before review.** The pull request shows the test output, and for a curation change
   the synthetic golden (and, on the maintainer's library, the harness) says what moved.
5. **Review to match the risk.** Sensitive paths (sync and delete, the master swap, releases and
   locks, migrations, publishing, CI) get three fresh-context reviewers; other code gets one;
   docs, tests and dependency updates merge once CI passes. [docs/review.md](docs/review.md) has
   the details.
6. **Merge without waiting.** Once review is done, and `scripts/disk_tests.sh` has passed on a Mac
   if the change needs it (below), `gh pr merge --auto --squash` merges when the required checks
   pass. Start the next change in its own worktree, branched from main, and look at open pull
   requests between changes; don't poll the checks.
7. **After the merge,** `ci.yml` runs in full and `full.yml` adds what it doesn't cover. A failure
   there is the next pull request.

## Checks and CI

```bash
uv run ruff check src tests && uv run mypy
uv run pytest -q -n auto -m "not slow" tests                     # the fast tests
uv run pytest -q -n auto -m acceptance tests                     # docs/acceptance.md
uv run pytest -q -n auto tests                                   # everything, end-to-end runs included
uv run python tests/golden/synthetic_build.py /tmp/syn --check   # the synthetic golden
uv run bash scripts/disk_tests.sh                                # the disk-sensitive tests, on a Mac
```

A pull request waits on three checks: `gate` (ruff, mypy, the fast tests and the synthetic golden
on Linux, Python 3.12), `acceptance` (every line of docs/acceptance.md) and `package` (the wheel
installs and runs). `changes` skips what the pull request's files can't affect
(`scripts/ci_changes.py`): a docs-only one runs just the tests that read the docs. A skipped check
counts as passed, and main runs all of them after the merge.

`macos` runs beside them and isn't required, because GitHub is often short of Macs. It holds the
fast tests of sync, the master swap, the locks, the Squid stick and the code that clears or
replaces files in the master, on a disk that ignores case (the ones that fake a FAT card on the
temp disk, marked `needs_case_sensitive_tmp`, run only in `gate`), and runs only when something
they rest on changed. Such a pull request shows the output of `scripts/disk_tests.sh` from a Mac.
To see whether yours is one (`disk=true`):

```bash
git diff --name-only origin/main... | python3 scripts/ci_changes.py
```

After each merge `full.yml` runs five more jobs on Linux: the end-to-end tests, the fast tests on
Python 3.11, 3.13 and 3.14, and the golden's variants (`--without ableton`, `--scale`, `--interrupt
KICKS,PADS`). Every night it runs the end-to-end and disk-sensitive tests on macOS. Every Monday it
runs all of those, and installs without uv.lock: the lowest versions pyproject allows run the demo,
and the newest, with the [clap] extra, load the real CLAP model. When `ci.yml` or `full.yml` fails
on main, `watch.yml` opens or updates one "CI failing on main" issue. It also runs a job again when
GitHub dropped it for want of a machine.

`-n auto` runs one worker per CPU; drop it for `--pdb`. End-to-end modules that share one sandbox
are marked `slow` and `xdist_group`, so one worker runs them in order.

**The golden.** `tests/golden/synthetic_build.py` generates 280 samples with a stand-in Sononym
database, builds them with a stand-in CLAP (no model, no download) and compares the result field
by field with `tests/golden/synthetic-<os>.json`. A change meant to alter picks regenerates it
with `--update` and says in the pull request what moved and why.

**The sorting test.** `tests/test_decisions.py` runs the real routing and selection on thousands of
invented sounds and compares where each one goes, and why, with `tests/data/decisions/expected.tsv`. A rule
change regenerates it with `python tests/test_decisions.py --update`; the file's diff is the record,
and the pull request gives a reason for each group that moved. It tests sorting, not which candidates are
picked: its docstring lists what it can't see.

**The harness.** The golden can't show how a rule plays on a real library, so a curation change
also runs `scripts/golden_harness.py --reference <releases/vN>` on the maintainer's library. It
rebuilds the release from frozen copies of the database, caches, ratings and locks, without
touching the real home, master or devices, and lists every difference. A refactor comes back
identical; a rule change explains each move.

## What a pull request needs

- **Tests.** A behavior change comes with a test.
- **Command names.** Adding, renaming or removing a command updates `tests/test_public_commands.py`.
- **Settings, rarely.** A new value is a plain constant unless it names a
  user's own packs (a library rule: `_setting("NAME", default, "what it does")` plus a line in
  `settings.SETTABLE`). A removed one is a
  changelog line.
- **No one's library.** Code, tests and docs name no real sample pack or vendor. Tests use
  invented names (Acme, Northwind, ...).
- **Device profiles** cite a manual page for every value or mark it a convention or unverified
  ([docs/device-profiles.md](docs/device-profiles.md)). Say what you checked on the hardware.

## Releases

A maintainer bumps `version` in `pyproject.toml`, moves the changelog's entries under the new
version and pushes a matching tag `v<version>`. `.github/workflows/release.yml` runs the fast tests
on the tagged commit, checks that its `macos` job passed on main, builds the package, checks that
it installs and `fourier demo` runs, and publishes to PyPI with Trusted Publishing.

Fourier Samples doesn't accept code that circumvents copy protection or DRM. It reads the open
formats soundfile reads.
