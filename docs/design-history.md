# Design history

The decisions that shaped Fourier Samples, and why. The rules themselves are in
[curation.md](curation.md).

## Releases and path locks

Samplers keep track of samples in ways a reorganized card breaks. An M8 song refers to samples by
path, so a renamed folder breaks it; a Digitakt 2 follows a rename but drops a deleted sample
from every project. Curation, though, keeps improving. So the two were separated: the master is a
working draft any rule change may reshape, and a release is an immutable copy of it. Rendering a
release records each path on the device, and later releases keep those paths and their audio
whatever the rules now say.

## Stable builds

Without stable picks, a rule change reshuffled thousands of files and every build meant
relearning the library. Now the previous build's files and folder names stay while still
eligible, so a change moves only the files it touches and a second build in a row changes no
audio. That also made a reproducible golden build possible, and everything after leaned on it.

## How it became configurable

Early versions assumed one library on one machine, with their taste in about 300 constants. The
work that followed had one hard rule: the reference release had to rebuild with zero
differences after every change, checked by a harness that rebuilds it from frozen copies of every
input. In phases, every constant became a layered setting, classification moved behind
pluggable providers with path and audio fallbacks for libraries without Sononym, a sound model
learned from pack names, presets and fifteen knobs covered other styles, and devices got one
profile schema that cites the manual.

It worked, and it made the tool weaker. Each setting added tests and docs, the fallbacks needed
goldens of their own, and much of the code served users who didn't exist yet.

## The opinionated cuts (November 2026)

So Fourier went back to serving one setup well and saying so.

- **Sononym is required, Live is optional.** The fallbacks only served libraries Sononym hadn't
  analyzed. Requiring it removed the path and audio fallback routing and the sound model and its
  trainer. Without Live, words in names stand in for its tags, and ratings work through
  `fourier review rate`.
- **One style.** The six presets went. The code's defaults are the breakbeat and acid style the
  maintainer plays, and `tempo` and `categories` adjust it. (In January 2027 the amounts
  went back to an overlay: how much of each kind, and which styles the loops leave out.)
- **Six settings.** `devices`, `categories`, `tempo`, `size`, `vendors` and `sources`, plus
  library rules in a private overlay for rules that name particular packs. Hundreds of other
  values are constants again: changing one is a commit with a test. `--set` went.
- **No escape hatches.** `publish --force`, `--no-verify`, `--as-version` and `render --no-lock`
  were the ways to break a release. A release is never overwritten, is cut
  only from a master that passes verify, and always locks its paths.
- **SQLite, macOS and Linux.** The maintainer's home, the golden and the demo all used SQLite,
  so the DuckDB default for new homes was the least tested path. Windows never fully worked.

Two older decisions still hold: rules that match particular packs live in a private overlay,
never in the code, and every device fact cites the manual, since a limit written from memory can
be wrong.

## Key detection

Phrase keys come only from what a pack states. On 1,425 loops whose pack names state a key and
mode, four audio key detectors found that key at most 56% of the time, and most misses were a
fifth away. The `key` analysis step that stored its reading is gone.
