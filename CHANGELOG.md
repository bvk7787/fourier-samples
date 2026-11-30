# Changelog

All notable changes to Fourier Samples are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) (before 1.0, a minor version may
change the CLI or the config).

## [Unreleased]

### Added

- Acceptance covers the music (A20 to A27: best copy wins, tuning within 5 cents and a tritone, one note per C, whole-beat loops, loop level, folder bounds, Keeps stay), and docs/review.md says how a change is reviewed.
- `phrases.csv` in the master lists each phrase's folder, file, tempo and the key its pack states, with where that key came from (#43, #50).
- `fourier verify` fails a master that breaks a build rule: copies left in, two notes on one C, oversized retunes, loop bar math, kit slots, ratings (#52, #69).
- The why log records a reason for every file a rule leaves out, and each build lists its leavers and joiners in `<stamp>.changes.csv` (#61).
- `fourier review rate <file> drop --set` (also `misfiled --set`, or a `scope` column of `set` in `review import`) rates a whole multisample set (#63).

### Changed

- `size = "library"` is the new default: the budgets, scaled down for a small library, as a config with no `size` line built before. `size = "fixed"` now builds the full budgets whatever the library's size, so a config that set it on a small library builds a bigger master (delete the line to keep the old size). `[advanced] LIBRARY_SCALE` is retired: `true` warns, `false` stops and points at `size = "fixed"`.
- Settings are the six knobs, the library rules an overlay sets and `add_categories`, plus `LIBRARY_SCALE`, which only `size` sets (44 in all); 49 more tunables are constants. Setting anything else, including names retired before 0.2 (`SOUND_*`, the fallback settings), stops with one line. `--set` is gone. `fourier config explain` with no name lists the settings. Each manifest's `tunables_hash` changes once.
- No escape hatches on releases: `publish --force`, `--no-verify` and `--as-version`, `render --no-lock`, `build --no-loudness` and `--no-transcode`, and `FOURIER_NO_PITCH_CHECK` are gone. A release is never overwritten, is cut only from a master that passes verify, and always locks its paths when rendered.
- Windows support code and the Windows CI run are gone, and so are the `generic_44k` and `generic_48k` profiles (use `generic_sd_card` for a card, `generic_folder` otherwise). `review import` reads UTF-8 CSVs only, a Fourier home on a file system without locks stops with one line, and `setup --yes` picks `generic_folder`.
- SQLite is the only library database. A home an older version gave a DuckDB database (`library.duckdb`) stops with one line: move it aside and run `fourier build`, which analyzes the library again. alembic, pydantic, pydantic-settings and duckdb-engine are no longer installed (`duckdb` stays, to read Sononym 1.6+).
- CI after a merge is five jobs (end-to-end on Linux and macOS, fast tests on Python 3.11 and 3.14, the golden's variants). The CLI snapshot is gone; `tests/test_public_commands.py` pins every command by name.
- A renamed folder is new files to Sononym: after Sononym rescans, `fourier tools scan --prune` drops the old rows, and the next build analyzes them again and keeps them in place.

- Sononym is required. Without a readable Sononym database, `fourier tools scan` and `fourier build` (except with `--no-scan` or `--dry-run`) stop before writing anything, with one line saying where Fourier looked and to set `sononym_db`, and `fourier doctor` FAILs it. `providers` must include `sononym`. `fourier setup` finds `sononym.db` in the library folder, asks for it when it isn't there (or takes `--sononym`), and writes `sononym_db`. The golden's builds without Sononym and the tests that built without it are gone.
- The routing without Sononym is gone. The path and audio providers, the CLAP fallback and the sound model place no file, the analysis steps cover the samples Sononym analyzed, and the analysis no longer trains a sound model by itself. `fourier why --unrecognized` and the build's "no rule recognized" lines are removed, and so are the 16 tunables only that routing read (`CLAP_FALLBACK_*`, `CLAP_REHOME_MARGIN`, `ANON_LOOP_*`, `GRID_*`, `DERIVED_BAR_COUNTS`, `SOUND_MODEL_OVERRIDE_MIN`, `MUSICAL_HAR_MIN`). A build with Sononym picks the same files.
- The sound model is gone: `fourier tools train`, `fourier tools analyze --only sound`, `fourier setup --sound-model/--no-sound-model`, the sound model's line in `fourier why` and `db-stats --disagreements`, `$FOURIER_SOUND_MODEL` and the `SOUND_*` settings. The path and audio labels are no longer stored or scored against Sononym (the build's `shadow` lines and `db-stats --shadow` go); the name rules read them straight from `metadata/names.py`, the old `shadow.py`. A config that still sets a removed setting (any `SOUND_*` key, or one of the 16 above) loads with one warning per line and builds the same, through one table of retired settings (`layers.RETIRED`). A build with Sononym picks the same files. An existing `~/.fourier/sound_model.npz` and its report are no longer read; you can delete them.
- Folder descriptions from a local LLM are gone: `fourier build --describe/--no-describe`, `fourier setup --llm/--no-llm` and its Ollama step (setup has five steps now), and `$FOURIER_DESCRIBE_CACHE`. The manifest still writes `desc`, now always empty, so a master built with descriptions loses them at its next build. `fourier tools audit` names its blind-spot clusters by their top filename words. The preparer plug-ins are gone too: `fourier/preparers.py`, the `fourier.preparers` entry-point group and `fourier tools import-folder --no-preparers`. Import-folder still copies or decodes what soundfile reads. A config that still sets `DESCRIBE`, `DEFAULT_MODEL` or `preparers` loads with one warning and builds the same.
- 175 internal settings are plain constants now: the audio safety values, the routing words and patterns, and the algorithm parameters (`EDGE_FADE_MS`, `DEMO_PATH`, `NEAR_DUP_COS`, `SLICE_MIN_HITS`, ...). Their values are unchanged, so builds pick the same files. A config that sets one of the constants in `[advanced]` or an overlay's `advanced:` stops with one line naming the file: "`NAME` in <file> isn't a setting (`fourier config explain` lists them)". Each manifest's `tunables_hash` changes once, since it now covers only the remaining settings.
- One style: the code's defaults are breaks-acid's now (its budgets, drum loops in 5-BPM folders from 85 to 180 BPM, trap, dubstep and future bass folders left out of the drum loops, no surplus round), and the presets are gone: `config/presets/`, an overlay's `extends`, `fourier setup --preset` and its "What do you make?" question, and the preset list in `fourier config show`. A `fourier.toml` with `preset = "breaks-acid"` loads with one warning and builds the same. Any other `preset`, the `balanced` that setup used to write included, stops with one line saying to delete it, since the build would differ from what it asked for. An added category's `presets: {breaks-acid: ...}` still applies; other names there are ignored.
- Six settings: `devices`, `categories`, `tempo`, `size`, `vendors` and `sources`. The knobs `loudness`, `retune`, `stereo`, `names`, `sets`, `fold`, `words`, `scale` and `files` are retired: builds always tune melodic one-shots to C, limit loops up to 3 dB, fold near-mono files to mono, tidy names, make 00_KITS and 00_SLICE, fold half- and double-time loops and size the master to the library. A config that sets one to that value (`retune = "detect"`) loads with one warning and builds the same; any other value, and any `files`, stops with one line saying to delete it. `fourier setup` no longer writes `fold` and has no `--processing` (prepared or as-is) step. 116 more settings are plain constants: the style's own values and what the retired knobs set (`LOOP_LIMIT_DB`, `KIT_COUNT`, `DRUMLOOP_DUR_MAX`, ...). Builds pick the same files; each manifest's `tunables_hash` changes once more.
- Fewer commands. `fourier search`, `fourier tools dedup`, `fourier tools resolve`, `fourier tools import-folder` and `fourier devices new` are gone, and so are `fourier build --per-family` (it did nothing) and `--clap-z`, and `fourier publish`'s hidden `--release`. Fourier now never writes into a library folder. For a device of your own, copy a package profile into `~/.config/fourier/devices` (docs/usage.md, "Your own device"); profiles already there still load. The `NAMES`, `SETS_ON`, `TEMPO_FOLDING` and `PATH_WORDS` constants are gone with the code they switched, and `DEFAULT_PER_FAMILY` (what `--per-family` set) with them: a config that sets one to what builds use loads with one warning, and any other value stops with one line. Builds pick the same files.
- `fourier demo` scans a stand-in Sononym database in its library folder, so it builds the same master as the CI's synthetic golden. The first-run tests run with Sononym and without Live.
- CI gates a pull request on three checks (gate, acceptance, package). The jobs a pull request doesn't need run after merge and weekly, and a failure opens a "CI failing on main" issue.
- New docs/principles.md and docs/acceptance.md: 18 acceptance lines a release has to meet, each with its test, checked on every pull request.
- Shorter docs: guide.md is folded into usage.md and start.md, CLAUDE.md and curation.md are cut down, and so are the README and SKILL.md.
- Docs: usage.md shows a small library overlay, device-profiles.md checks a profile against the demo, and the README says how to install main (#87, #104).
- `fourier setup` suggests `generic_sd_card` for an unlisted SD-card sampler, and its last line gives the order: build, publish, render the release (#87, #104).
- One definition of "the same sound" (a recording, its editions, a multisample set, a numbered series) now drives copies, set caps, one note per C and kit takes (#62).
- A Drop or Misfiled rating reaches every copy and edition of its recording, and a dropped note's slot no longer refills from its own set (#63, #71).
- A retune to C needs two of the file name, Sononym's root and Fourier's own pitch reading to agree, or one reading with nothing against it (#64).
- A retune to C goes the shorter way, never over 6 semitones, and a tonal folder's note is the median its files play after retuning (#49).
- Loop tempos: a tempo in a name or folder is used only when the loop is whole beats at it; BPM folders and decimal tempos are read (#50, #65).
- Hats are banded open or closed by how long they sound, so a short tick in a long file no longer plays a kit's open hat (#55).
- Wavetables longer than 1 s are left out of every category, and single cycles in a wavetable pack's kit folder go to WAVES (#53).
- Loops that are mostly silence are left out of DRUMLOOPS, PHRASES and 00_SLICE (#57).
- FX keeps at most 2 notes of one multisample set per folder (#54).
- The analysis runs one worker per CPU per step, up to 6, so small machines start fewer processes (#92).
- CI test jobs run in a clean venv and retry once on a macOS import flake (#59).

### Fixed

- Two notes of a multisample set could ship on one C (`..._C2` and `..._C2_2`): the pitch checks, which run after one note per C, can retune a pick onto a C a set-mate already plays. A build now checks one note per C again after them and leaves out the larger shift without refilling, and reads a note renamed for the C pYIN hears at that C, within a category and across categories. This changes some picks.
- A tempo then a bare key with its sharp or flat (`Qzv_130_D#`, `Qzv 128 Eb`) now marks a loop when the file is whole bars long at that tempo, so a loop named that way leaves the one-shot folders for PHRASES. Multisampled one-shots named a number then a note (`Keys 127 Eb`, `Bass 101 F#`) stay where they are, and so does a bare natural letter (`Qzv 120 C`). This changes some picks.
- A copy's or a note's keeper could drop out when its folder picked again in a later round of the copy prune or one note per C, so verify failed on files left out for a keeper the master didn't hold. A fresh build now keeps those keepers, which changes some picks.
- Verify no longer fails three things the build does on purpose: an organ-named wavetable frame in WAVES, a loop-folder file in a tonal one-shot folder whose source is within the 4 s gate but whose retuned export runs longer, and two notes of a set three octaves apart that pYIN read in the wrong octave (verify now takes a pYIN-rooted note's C from its exported name, as the build numbers it). No file moves.
- `fourier build --base vN` works without rsync (#103).
- `fourier tools audit` runs on a default master (#103).
- `fourier setup` stops when its check would read another config than the one it writes, and says how to get back to yours (#103).
- `fourier devices list` fits one line per device in 80 columns and never cuts a device ID (#89, #103).
- A build stopped while swapping in the new master is finished by the next `fourier build`; render and publish wait for it (#102).
- `fourier render` and `fourier publish` refuse an output folder that overlaps the master, the Fourier home or a release (#101).
- `fourier tools db-stats --missing --prune` refuses while a library folder is missing, and asks for `--force` before removing over a fifth of the samples (#101).
- An interrupted `fourier publish` removes its own leftover copy, so the next publish runs (#101).
- A failed or stopped render leaves the previous render intact, and `fourier sync` copies only a finished render (#100).
- `fourier sync` keeps card files the device changed (M8 slice points) unless you pass `--overwrite-changed`; `--delete` removes only unchanged files it wrote (#100).
- Sources with more than two channels fold to stereo in the master and every render, so the M8 and Digitakt 2 can play them (#99).
- First-build estimates count every analysis step and use a CPU rate for CLAP on machines without an NVIDIA GPU (#93).
- A first build encodes its CLAP text prompts in batches, about 5x faster, and shows a progress line (#93).
- Ctrl-C during the analysis stops within seconds and keeps finished work; a worker out of memory says what to run instead (#92).
- A library drive unplugged during the analysis no longer leaves its files marked analyzed (#92).
- `fourier build -j 2` or more no longer hangs on Linux or stops with "Could not set lock" on a DuckDB home (#107).
- Ctrl-C during the category stage of a parallel build stops it at once (#107).
- A build on a DuckDB home no longer stops with "not enough values to unpack" on a large library or tag import (#90).
- A build without Live tags no longer prints ratings lines of zeros, and a missing library overlay is one plain line (#88).
- `fourier tools resolve` before the first build says to run `fourier build` and exits 1 (#86).
- A rebuild in a shell pointed at the demo uses the demo's stand-in CLAP encoder, with no model download (#85).
- The scan skips Fourier's own folders inside the library, so a release's files never come back as samples; `fourier doctor` notes such a folder (#77).
- Numbered sets: a note read a semitone or an octave off no longer breaks its set or lands two notes on one C (#76).
- A stereo sound shipped as two mono files (L / R) counts as one recording, and a bare number after a velocity is a round robin (#72).
- A drum hit named only by its folder stays a drum when Live tags it "Timpani" (#74).
- Key and pedal noises recorded beside a sampled instrument's notes stay out of the tonal categories (#74).
- One note per set and C holds across categories and among a category's picks, so whole instruments no longer drop out of a master (#49, #70, #75).
- An automatic misfile detection covers only its own file, copies and editions, and the why log no longer says "you rated" for one (#70).
- Two editions by name count as one recording only while they still sound alike, and a download-part number no longer splits a pack's editions (#70).
- A file a Keep or Move rating pinned into a banded category no longer fails `fourier verify` on its band (#60).
- Multisample notes are grouped however the name states the note (glued on, below octave 0, before an ID or hex code), so set caps apply (#54).
- A retune by Sononym's root needs a steady note in Fourier's own pitch reading; sung phrases and cowbells were retuned off part of them (#54).
- Routing: named risers and sweeps go to FX, hats take their folder's open or closed, and kit slots skip pedal hats and much quieter takes (#66).
- Routing: pack prefixes, ID tokens and mic tags no longer name a drum or a chord, and drums named by kind home ahead of instrument categories (#47, #56).
- Routing: a "Drum Loop" tag no longer pulls bass lines, melodic loops or effects into DRUMLOOPS, and sample chains and Live's own recordings stay out of the wrong categories (#47, #56).
- Fills, rolls, swung loops and phrases that start late behind silence are rotated to their downbeat (#57, #65).
- A recording shipped twice (renamed, another edition, a shorter cut) stays once within a category and across categories, with the audio deciding (#44, #46, #51, #58).
- Device path locks follow a library that moved, so a render no longer writes a second "_2" copy beside each locked file (#48).
- A parallel build's log shows each category's own lines and its failed export count, and the why log matches the build after the cross-category dedupe (#52).
- Folder levelling reads wide stereo files at the level they play, single cycles reach the -1 dBFS ceiling, and phase-fixed one-shots keep their peak (#52).

## [0.1.2] - 2026-10-07

### Added

- The sound model's training report gives each category's precision at every confidence
  threshold, so a weak category (often SYNTH, PADS or FX) shows where its placements stop being
  trustworthy ([#3](https://github.com/bvk7787/fourier-samples/issues/3)).

### Changed

- Without Sononym, the count of samples the library's names label (which decides whether to
  train the sound model) is kept between builds and redone only when the samples, ratings,
  settings or naming rules change: about a minute saved per build on a large library
  ([#4](https://github.com/bvk7787/fourier-samples/issues/4)).
- `vendors = "auto"` is the default, as `fourier setup` already wrote it: a config without a
  `vendors` line now detects each library folder's layout instead of always taking the first
  folder as the vendor. A config that relied on the old default and wants to keep it says
  `vendors = "first-folder"`.
- The master's `manifest.json` (format 3) records each source path relative to its library
  folder, and the library folders once, with the home folder written as `~`: a manifest no
  longer repeats your home folder in every entry, so it can be shared. Fourier reads format 1
  and 2 manifests (absolute paths) as before, and builds are unchanged.

### Fixed

- Audio is read through soundfile only: a file it can't open is reported as unreadable instead
  of falling back to audioread, which is slow, decodes differently and warns about modules
  Python 3.13 removed. Every file soundfile opens decodes exactly as before
  ([#7](https://github.com/bvk7787/fourier-samples/issues/7)).
- With one worker (`--workers 1`), the pitch and event analysis steps run in this process
  instead of a one-process pool, so no worker can die under them.
- `fourier --help` lists `tools train` with the other power tools.

## [0.1.1] - 2026-10-06

### Changed

- Documentation rewritten to be shorter and plainer, with consistent numbers and American
  spelling.
- Diagrams in the README (library to device), the guide (releases and path locks) and
  docs/curation.md (the build pipeline), drawn by GitHub from Mermaid text. The README's
  terminal capture shows the demo alone.
- CI runs on Python 3.11 to 3.14 (3.14 on Linux and macOS), measures test coverage on one job,
  and type-checks the source with mypy (lenient settings for now, in pyproject.toml; the lines
  it first flagged are marked in the code).
- The workflows pin each action to a commit and check out without keeping credentials. An
  OpenSSF Scorecard workflow scores the repository's security practices weekly.
- transformers 5.10.1 in uv.lock (Dependabot): its advisories are on no path Fourier uses, and
  CLAP embeds identically with it (400 library samples and every category phrase, compared with
  5.3.0).
- Windows left the CI matrix because it doesn't work yet (fourier.toml paths, rsync, SQLite file
  locks; [#9](https://github.com/bvk7787/fourier-samples/issues/9)). The `Windows` workflow runs
  the suite there by hand.

### Fixed

- Drums and drum loops whose stereo channels partly cancel are written mono (their louder
  channel) from a correlation of -0.3 or 4.5 dB lost summed to mono, where other categories
  still need -0.8 or 10 dB. A hat or snare no longer thins out on a mono system; ordinary
  wide stereo stays stereo.
- CLAP embedded a file over 10 seconds differently on every run, because its feature extractor
  crops a longer clip at a random offset. It now hears and decodes only the first 10 seconds, so
  the same file always gets the same embedding. A library analyzed with 0.1.0 keeps its earlier
  embeddings until `fourier tools analyze --only clap --force` redoes them.
- Saving ratings to a bare file name (`FOURIER_RATINGS=ratings.json`) failed; it saves in the
  current folder now ([#22](https://github.com/bvk7787/fourier-samples/issues/22)).

## [0.1.0] - 2026-10-04

The first public release.

### Added

- `fourier build` curates a sample library into one master of `CATEGORY/family/file.wav`
  folders: 19 categories in play order (an overlay can add more), families clustered from CLAP
  embeddings and named for how they sound, drum kits (`KITS`), slice-ready loops (`SLICE`), and
  a manifest recording where each file came from and why it's there.
- Builds are deterministic, stable (a rule change moves only the files it touches) and
  resumable (`--resume`), swap in only when every category built and verify passed, and size
  the master to the library (`scale = "library"`; `files = N` and `scale = "off"` keep fixed
  budgets, `size` caps them for a device).
- The export fixes DC offset, phase-flipped stereo, clicks at the end, hot starts, long tails,
  per-folder loudness and notes a few cents off.
- Any library layout works, with or without Sononym and Ableton Live: built-in `path` and
  `audio` classifiers, your own `words` and `vendors = "auto"` stand in, cloud-only files are
  counted and downloaded when a build picks them, and the library's files are never changed.
- A sound model trained on your own library's file and folder names and your ratings (never on
  Sononym's or Live's analysis) places what no name rule recognizes, alongside CLAP's prompts;
  `fourier tools train` trains it any time, and Fourier ships no weights.
- `fourier setup` is a step-by-step wizard (or `--yes` with flags) that asks for the sample
  folders, devices and style, installs the CLAP model, can add a local LLM through Ollama, and
  runs doctor's checks and the first build; `fourier demo` runs the whole pipeline
  on a generated library.
- `fourier --help` lists 17 commands in sections, with the steps underneath in `fourier tools`;
  `doctor`, `verify`, `why`, `diff`, `search` and a report page (`fourier open report`) show
  what a build will do or did.
- Ratings (Keep, Drop, Misfiled) from `fourier review rate`, `review import` (a CSV, which the
  report page exports) or tags in Ableton Live's browser steer every build, and `fourier review`
  queues the files whose rating teaches the most.
- `fourier publish` cuts immutable releases, `fourier render` converts one for a device and
  locks its paths there, and `fourier sync` copies a render to an SD card; device profiles for
  the Elektron Digitakt 2 and Dirtywave M8 cite their manuals, with generic profiles and
  `fourier devices new` for others.
- Style presets, fifteen knobs, overlays and `--set` layer over the code's defaults (`fourier
  config show|explain|edit`); a second config can share the Fourier home; preparer plug-ins
  (`fourier.preparers`) add open formats.
- Commands that write or delete refuse folders they didn't make, and a first run's usual errors
  are one line saying what to run.
- Documentation (README, `docs/start.md` for people new to Terminal, `docs/guide.md`,
  `docs/usage.md`, `docs/curation.md`) and a skill for coding assistants
  (`skills/fourier/SKILL.md`); `fourier --version` and `python -m fourier`; Python 3.11 to 3.13
  on macOS and Linux, with Windows experimental.

The [README](README.md) has the full tour.

[Unreleased]: https://github.com/bvk7787/fourier-samples/compare/v0.1.2...HEAD
[0.1.2]: https://github.com/bvk7787/fourier-samples/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/bvk7787/fourier-samples/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/bvk7787/fourier-samples/releases/tag/v0.1.0
