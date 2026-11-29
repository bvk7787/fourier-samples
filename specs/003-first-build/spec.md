# 003 First build

Key: `BUILD` · Status: draft · Principles: 2, 3, 6, 7

A user builds a master from their own library: a few thousand sounds in named category and
family folders, sized to the library, checked by verify before it replaces anything.

## User stories

### Story 1: build a master (P1)

As a producer with a library of sample packs, I want one command to scan, analyze and build, so
that I get a curated master without running each stage myself.

Checked on its own by: a first run without Sononym or Live, setup to publish.

#### BUILD-1.1 One command does every stage

Given a fresh setup, when the user runs `fourier build`, then it scans the library, analyzes
what's new, builds every category, runs verify, and only then puts the master in place.

#### BUILD-1.2 It works without Sononym or Live

Given a library with neither Sononym's nor Live's data, when the user builds, then every
category the library has sounds for fills, from file names, folders and Fourier's own analysis.

#### BUILD-1.3 A build that stops picks up where it left off

Check: ci build variants / An interrupted build resumes to the same result

Given a build stopped part way, when the user runs `fourier
build --resume`, then the finished categories are kept and the result equals an uninterrupted
build.

#### BUILD-1.4 It stops before scanning when CLAP is missing

Given CLAP isn't installed, when the user runs `fourier build`, then it stops before the scan
and says `fourier setup` installs it.

#### BUILD-1.5 A dry run reads only

Given any state, when the user runs `fourier build --dry-run`, then it writes nothing and shows
files and disk space per category, and the build's time once the library is analyzed.

### Story 2: a master that fits the library (P1)

As someone with a few packs, I want a master in proportion to my library,
so that a small library still fills every category it has sounds for.

Checked on its own by: a small library builds a master its own size and passes verify.

#### BUILD-2.1 A small library gets a master its size

Given a library with fewer usable samples than the style's budgets need, when it builds, then
the budgets scale to the library and verify passes.

#### BUILD-2.2 A category with too few samples is left empty and named

Given a library with nothing for a category, when it builds, then that category is empty, the
summary names it, and the build still succeeds.

#### BUILD-2.3 A small library's verify warns only about real problems

Check: gap T04 (readiness/tasks.md)

Given a library of a few packs, when verify runs, then no WARN only says the library is small,
and the summary says once what a bigger library would add (#84).

### Story 3: understand the output (P2)

As a user watching a long build, I want a short summary and the detail in a log, so that I can
see what happened without reading thousands of lines.

Checked on its own by: a quiet build on a terminal prints a summary read from the manifest.

#### BUILD-3.1 The terminal gets a summary, the log gets everything

Given a build on a terminal, when it finishes, then the terminal shows files per category,
empty categories, unrecognized samples, verify's result and where the master and log are, and
the full output is in `~/.fourier/logs/build-*.log`.

#### BUILD-3.2 A stopped build shows the log's last lines

Given a build that stops, when it ends, then the terminal shows the log's last lines and where
the rest is (SAFE-2.1 covers the master).

#### BUILD-3.3 Unrecognized samples are counted and listed

Given samples no name rule recognized, when the build ends, then the summary counts them once
and `fourier why --unrecognized` lists them with the folders holding most of them.

### Story 4: stop clearly when the library isn't there (P1)

As a user whose library is on an external drive or in the cloud, I want a build to stop rather
than build a short master, so that a missing drive doesn't empty my sampler.

Checked on its own by: a build with the library folder gone stops before anything changes.

#### BUILD-4.1 A missing or empty library folder stops the build

Given a library folder that's missing or empty, when the user builds, then it stops with one
line naming the folder.

#### BUILD-4.2 Many sources gone stops the build until a scan

Given many of the master's sources gone from disk but still pickable, when the user builds with
`--no-scan`, then it stops and says to scan.

#### BUILD-4.3 An unplugged linked pack stops the build

Given a folder symlink in the library whose target is gone, when the user builds, then it stops
and names the link, unless `--allow-missing`.

#### BUILD-4.4 Cloud-only picks download first

Given picks that are only in the cloud, when the build exports them, then it downloads each
first and stops if one won't.

## Requirements

- **BUILD-FR-01** A build writes only `<master>.next`, the Fourier home and, after it passes,
  the master and `<master>.prev` (BUILD-1.1, SAFE-2.1).
- **BUILD-FR-02** Each finished category is recorded for `--resume` (BUILD-1.3).
- **BUILD-FR-03** The build's scale factor follows the library and is recorded in the manifest
  (BUILD-2.1).

## Success criteria

- **BUILD-SC-01** The synthetic golden builds the same manifest on every CI platform run.
- **BUILD-SC-02** A resumed build's manifest equals an uninterrupted one's.
- **BUILD-SC-03** On the maintainer's library (about 250,000 files) a build after the first
  takes under 30 minutes.

## Edge cases

- A library shared with another config in the same database: only this config's folders count.
- Damaged audio (NaN, unreadable): left out and named, never a crash.
- A cloud-synced library: analysis skips cloud-only files and the build downloads its picks.

## Open questions

- None.
