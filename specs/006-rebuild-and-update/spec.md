# 006 Rebuild and update

Key: `UPDATE` · Status: draft · Principles: 2, 3

A user adds packs, changes a setting or upgrades Fourier, rebuilds, and sees only the changes
they caused, each with its reason.

## User stories

### Story 1: rebuild without churn (P1)

As a producer who knows their set, I want a rebuild to keep every file that's still eligible,
so that a small change doesn't reshuffle thousands of sounds.

Checked on its own by: building twice with nothing changed gives the same manifest.

#### UPDATE-1.1 Nothing changed, nothing moves

Check: untested T10 (readiness/tasks.md)

Given a built master and no change to the library, ratings or config, when the user builds
again, then the master is the same, file for file.

#### UPDATE-1.2 A change moves only what it touches

Check: manual each change to curation: scripts/golden_harness.py on the maintainer's library moves only the files the change touches

Given one rule, knob or rating changed, when the user builds, then only files that change
touches move, and the rest keep their folders and names.

#### UPDATE-1.3 A rebuild analyzes nothing it already has

Given a library analyzed before, when the user builds again, then nothing is analyzed again,
and a file only touched keeps its analysis.

#### UPDATE-1.5 Adding a pack analyzes only its files

Check: untested T16 (readiness/tasks.md)

Given a library analyzed before, when the user adds a pack and builds, then only the new files
are analyzed.

#### UPDATE-1.4 Moved and renamed files keep their analysis and ratings

Given files moved or renamed inside the library, when the user builds, then they're matched by
content and keep their analysis, ratings and place in the master.

### Story 2: see what changed and why (P1)

As someone who loads the result onto hardware, I want each build to say what changed and why,
so that I can decide whether to publish it.

Checked on its own by: a build after a change writes a changelog and a per-file CSV with
reasons.

#### UPDATE-2.1 Each build writes what changed

Given a build after an earlier one, when it finishes, then the master's `CHANGELOG.md` gives the
counts per category, renamed folders and why files left or joined, and a `changes.csv` gives
each file with its reason.

#### UPDATE-2.2 Every file left out has its reason

Given any file a build left out, when the user asks `fourier why`, then the reason names the rule
and, for a gate, the file's value and the threshold.

### Story 3: add packs without touching a release (P2)

As a producer with songs on v1, I want to add a new pack's sounds without anything already
released moving, so that v2 only adds.

Checked on its own by: `build --base v1 --only-pack` then `publish --dry-run --base v1` shows
only additions.

#### UPDATE-3.1 An additive build only adds

Check: untested T16 (readiness/tasks.md)

Given `fourier build --base v1 --only-pack "New Pack"`, when it finishes, then every v1 audio
file keeps its path and bytes, and each category adds at most its `--allowance` share (at least
one file).

### Story 4: upgrade Fourier (P1)

As a user on an older version, I want an upgrade to keep my settings, home, master, releases and
CLAP install, so that I don't redo setup.

Checked on its own by: `uv tool upgrade fourier-samples` then `fourier doctor` passes.

#### UPDATE-4.1 An upgrade keeps the CLAP install

Check: manual each release: on a uv tool install with CLAP, `uv tool upgrade fourier-samples` then `fourier doctor` shows CLAP installed

Given a uv tool install with CLAP, when the user runs `uv tool upgrade fourier-samples`, then
CLAP and its PyTorch build are still installed.

#### UPDATE-4.2 An older database migrates

Given a database from an older version, when the new version opens it, then it migrates in
place and the build equals one from a fresh database.

#### UPDATE-4.3 Release notes say what changes for users

Check: manual each release: CHANGELOG.md's entry for the version says what a user sees change, and what a rebuild after upgrading will move

Given a new version on PyPI, when the user reads its changelog entry, then it says what changes
for them and whether a rebuild moves files.

## Requirements

- **UPDATE-FR-01** Builds are deterministic; the previous build's picks stay while eligible
  (`FOURIER_NO_STICKY=1` builds fresh) (UPDATE-1.1, UPDATE-1.2).
- **UPDATE-FR-02** A file's identity is the hash of its bytes (UPDATE-1.3, UPDATE-1.4).
- **UPDATE-FR-03** Database changes are numbered, additive migrations (UPDATE-4.2).

## Success criteria

- **UPDATE-SC-01** A rebuild with nothing changed moves 0 files.
- **UPDATE-SC-02** Every file that left or joined between two builds has a reason in
  `changes.csv`.

## Edge cases

- A clock shift (whole hours) on a copied library keeps the analysis.
- A copy of the library without file times: no re-analysis of everything.
- A rated file replaced by other audio: its rating no longer applies, and the build says so
  (RATE-2.5).

## Open questions

- None.
