# Fourier Samples constitution

Version 1.0 (2026-11-28). These are the rules the code already keeps, written down so every spec
and pull request can be held to them. CLAUDE.md says how the code keeps each one.

## Principles

### 1. Your library is read-only

Fourier reads sample folders and the Sononym and Live databases, and never changes them. Only
`fourier tools import-folder` writes into a library folder, and it only adds copies. Everything
Fourier writes goes to the places README.md's "Safety and trust" table lists.

*Why:* a library is years of someone's collecting. A tool that can damage it won't be trusted
with it.

### 2. Nothing a user relies on is replaced until the new one passes

A build goes into `<master>.next` and replaces the master only after every category built and
verify passed. A render replaces the previous render only when it finished. A release never
changes, and a path on a device that a release locked stays, with its audio, in every later
release.

*Why:* projects on a sampler point at file paths. A broken path is a broken song.

### 3. Every change can be explained

Builds are deterministic and stable: a rule change moves only the files it touches. Each file
in the master records where it came from, each file a build left out records why, and each
build says what changed since the last one. `fourier why` answers for any file.

*Why:* a producer who can't tell why a sound moved stops trusting the set.

### 4. Device facts come from the manuals

Every value in a device profile cites a page of its manual with a verbatim quote, or says it's
a convention or unverified.

*Why:* a wrong limit corrupts a card or fills a folder the device can't show.

### 5. No one's library in the code

The code, tests and docs name no real sample pack or vendor, and rules for particular packs live
in a user's overlay. Fourier ships no audio and no weights learned from someone's samples.

*Why:* it has to work on libraries its author never saw, and it can't carry anyone's licensed
material.

### 6. It works with what the user has

Sononym, Ableton Live, a GPU and a big library are all optional. Without them Fourier falls back
to file names, folders and its own analysis, and a small library gets a master in proportion.
macOS and Linux get the same behavior and run the same tests.

*Why:* most people who'd use it have some of these and not others.

### 7. Plain words, and always a next step

Output is written for producers. A problem is one plain line that says what happened and what
to do next, and doctor sorts every check into OK, WARN, NEXT, FAIL or INFO. A crash prints one
line and keeps the traceback in a file for a bug report.

*Why:* the people it's for can paste commands into Terminal, and many can't read a stack trace.

### 8. Local and private

No telemetry. The network is used only to install the CLAP software and download its model,
with the user's say-so, and for a local LLM on `localhost` when it's turned on.

*Why:* a sample library is personal, and nothing about it needs to leave the computer.

### 9. Every promise has a check

A behavior users rely on has an acceptance scenario in a spec and a test or a named check that
proves it. A bug that got through becomes a regression test. Changes reach main only through a
pull request whose CI passed, never a direct push or an admin bypass.

*Why:* one maintainer can't hold all of this in their head, and neither can a contributor.

## Governance

- A pull request that changes what a user does or sees changes its spec in the same pull
  request. One that would break a principle changes this file first, in a pull request of its
  own, and bumps the version: the minor number for a clarification, the major for a principle
  added, removed or reversed.
- Changes to sync and delete paths, the master swap, releases and locks, database migrations,
  publishing and CI get a maintainer's own read before they merge.
- When this file and another doc disagree, this file wins until one of them is fixed.
