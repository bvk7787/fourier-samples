# Design history

Fourier Samples curates a large sample library for hardware samplers; the Dirtywave M8 and
Elektron Digitakt 2 profiles are the reference devices. The curation rules are in
[curation.md](curation.md); this page covers how the tool became something anyone can run, why
it's shaped the way it is, and the reasons behind the curation rules
([Curation decisions](#curation-decisions)).

## Why releases and path locks

Samplers keep track of samples in ways a reorganized card can break. M8 songs refer to samples
by path, so a renamed folder breaks old M8 projects; the Digitakt 2 follows a rename but drops a
deleted sample from every preset that used it. Curation, though, keeps improving (loop onsets,
pitch checks, names). The answer was to separate the two. The master is a working draft that
any rule change may reshape, and a release is an immutable copy of it. Rendering a release for a
device records each file's path there, and later builds keep those paths (and the audio behind
them) whatever the rules now say. A new version only adds.

## Why stable builds

Without stable builds, a rule change can reshuffle thousands of files, and every build means
relearning the library. Builds became stable (the previous build's files and folders stay while
still eligible), so a change moves only the files it touches, and a second build in a row
changes no audio at all. That also made a reproducible "golden" rebuild possible, which
everything after leaned on.

## How it became configurable

Early versions assumed one library and one machine: they needed one commercial sample
browser's database to classify anything, and their taste lived in about 300 constants in
Python. The work that followed had one hard rule: after every change, the reference release
had to rebuild with zero differences, checked by a sealed harness that rebuilds a release from
frozen copies of every input.

It went in phases. First the groundwork: a home folder that can move, that harness, CI and an
inventory of every setting. Then every setting became overridable in layers (preset, overlay,
`fourier.toml`, `--set`), with a synthetic library and a golden build in CI, so taste lives in
config and a test runs anywhere. Classification moved behind pluggable providers, with built-in
path and audio providers standing in when no sample browser's data is there. The taxonomy went
into one file, with knobs and presets for the choices people actually make. The command line
shrank to 17 top-level commands in sections (`setup`, `doctor` and `demo` among them), with
power tools under `fourier tools`, and devices got one profile schema that cites the manual for
every value. Last came portability (a platform adapter, resumable builds, measured build times,
numbered migrations, a pinned model) and this public repository.

## Decisions along the way

- **Library-specific rules leave the code, not the tool.** Rules that only match particular
  packs became library rules, empty by default and set by a user's overlay, and tests use
  invented vendor and pack names.
- **Few settings.** Making everything overridable cost more than it gave. In November 2026 the
  settings came down to the six knobs, the library rules, `add_categories` and `LIBRARY_SCALE`
  (`settings.SETTABLE`), and `--set` went; every other value is a constant again.
- **Every device fact cites the manual.** A limit written from memory can be wrong, so
  profiles carry a verbatim quote and page for each value, and a test checks them against the
  manual. A built-in manual search was removed in favor of citing pages directly.
- **Open formats.** The tool reads what soundfile reads (WAV, AIFF, FLAC, OGG, MP3). Fourier
  Samples doesn't accept code that circumvents copy protection. (A preparer plug-in hook for
  other formats was removed in November 2026: nothing used it.)
- **CLAP as an extra, pinned.** Clustering and naming use CLAP embeddings; the model is one
  pinned revision so every install embeds the same way.

## Curation decisions

The curation rules as they stand, one line each with its reason. [curation.md](curation.md) has
the rules themselves.

- **Sononym and Live are optional equals.** Without them the built-in path and audio providers
  classify, so the tool runs on any library.
- **The fallbacks route nothing when Sononym and Live are there.** A change to the path, audio or
  sound-model code then can't move such a build.
- **The sound model learns only from pack makers' names and your ratings.** Kept apart from
  Sononym's and Live's data, a database with or without them trains the same weights.
- **No sound-model weights ship.** Sample licenses differ, and some forbid training models on
  their sounds.
- **The sound model never places instrument, waves, stabs or phrases.** On one large library its
  recall was 76-90% on drums and 17-53% on tonal sounds.
- **CLAP embeds a file's first 10 seconds.** Its feature extractor crops a longer clip at a random
  offset, so a long loop would embed differently on every run.
- **`balanced` is the default and `breaks-acid` the reference.** `balanced` spreads budgets
  evenly over every category; the goldens build `breaks-acid`.
- **Fewer, fuller folders.** About 12 per category with 15-120 files each, under the 128-file
  browsing convention of both devices.
- **The master follows the library's size.** Below 8 usable samples per budgeted file it shrinks
  in proportion, so every category of a small library still gets a fair share.
- **Two files build a scaled category.** One file is no choice, and alone in a small library's
  category it's more often a stray than a sound to play.
- **Retired categories merged.** MALLETS went into ACOUSTIC and SYNTH, SCRATCHES into FX as a
  band; `RENAMED_CATEGORIES` keeps old ratings landing.
- **A bare number in a name is a tempo only at whole bars.** A take number fits whole beats by
  chance far more often.
- **Loops fold into the `tempo` range's top octave.** Half- and double-time loops are then filed
  at the tempo they'd play at; a name's tempo stays as written, except a half-time break doubles.
- **A fold never leaves a narrow tempo range.** Halving a 174 BPM break in a 118-140 style would
  move it further out of range.
- **Classic breaks get their own folder, all kept.** The band is a label for the loops a user
  calls classic; a name says nothing about where a loop came from or its license.
- **Stereo only where it's real.** A file whose side sits 30 dB under its mid has no audible
  width, and stereo doubles Digitakt RAM.
- **A file that cancels in mono keeps its louder channel.** A clap that vanishes in mono is a
  fault; a partly out-of-phase file is a listening call, so verify only warns.
- **Voices, keys and acoustic instruments retune by at most 3 semitones.** Further sounds
  chipmunk or synthetic.
- **A retune needs two readings that agree.** A pitch read off part of a sung phrase, a noise or
  a hit can't be trusted alone.
- **A pYIN pitch a fifth over the named note leaves the name alone.** It's usually that note's
  3rd harmonic, which pitch trackers lock onto.
- **Kits are leveled per role.** Kits then swap without a jump in level or balance.
- **Acoustic kits first, at most 10 drum machines.** The sets shouldn't lean too hard on
  particular drum machines.
- **File and folder names fit the M8.** `STEM_MAX` (46) and `FAMILY_NAME_MAX` (44) keep the
  longest path under the M8's 127 characters, and one name serves every device and Live.
- **Folder names stay put across builds.** A folder keeps its name while it's still true, for the
  same reason builds keep their picks (above, "Why stable builds").
- **Added categories number from 20.** Adding or removing one never renumbers another's device
  folder, which path locks depend on.
- **The Digitakt 2 render nests CATEGORY/family like the M8's.** Folding the family into the file
  name would put a whole category in one list.
- **Copies are confirmed by audio.** Two chords of one pack sat at CLAP 0.9997 and
  cross-correlate at 0.1, while one chord's mono and stereo editions sat at 0.966; real copies
  cross-correlate at 1.0.
- **PIANO and ACOUSTIC prune only true copies.** A multisample's notes sit above the prune's
  CLAP 0.985 and would go as duplicates.
- **The near-duplicate prune stays CLAP-only.** It misses gain-and-dither copies, but another
  measure would move the picks of a build that fills every category.
- **The master is built locally.** A build rewrites many files at once, and a sync client can
  leave conflict copies beside them.
- **Phrase keys come only from what the pack states.** Detected keys were too unreliable (below).

### Key detection

On one library's 600 phrases, reading keys from names (bare capital letters after the tempo
included) keyed 469 phrases where written keys alone keyed 289. Bare-letter keys agreed with the
loudest chroma class about as often as written keys (28% against 23%; chance is 8%), while 14 of
15 keys borrowed from neighboring files contradicted the file's own letter. So a file borrows a
key only when at least two neighbors state one and all agree.

On 1,425 loops whose pack names state a key and mode (2026-10), audio key detection found that
key at most 56% of the time:

- the standard key profiles: at most 39%, over seven chroma types;
- profiles learned from the library, scored one vendor at a time: 44%;
- an audio toolkit's EDM profiles: 41%, and 56% for its minor-only profile (the labels were 93%
  minor);
- a CNN key model trained on dance music: 40%.

Most misses were a fifth away. Each detector's surest answers were right about two times in
three; all four agreeing, with the CNN at least 80% sure, was right 87% of the time on 11% of
the loops. The `key` analysis step still stores its reading, and nothing curates by it.
