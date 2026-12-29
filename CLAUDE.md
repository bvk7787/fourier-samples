# Fourier Samples

The `fourier` command curates a large Sononym-analyzed sample library into one **master** of
`CATEGORY/family/file.wav` folders, then renders it for the Digitakt 2, the M8 and the Squid
Salmple. This file is for whoever changes the code, people and coding agents alike.

Every change keeps [docs/principles.md](docs/principles.md) and is checked against
[docs/acceptance.md](docs/acceptance.md). [CONTRIBUTING.md](CONTRIBUTING.md), "How a change is
made", is the process, and [docs/review.md](docs/review.md) is how it's reviewed.

## Pull requests

- **Merge without waiting.** Once the review its tier needs is done ([docs/review.md](docs/review.md)), and
  `scripts/disk_tests.sh` has passed on a Mac if `scripts/ci_changes.py` says `disk=true`, run
  `gh pr merge --auto --squash` and start the next task.
- **Never wait for GitHub's checks or poll them,** and never wait for `macos`: it isn't required. Look at
  the open pull requests between tasks, and fix any that failed.

## The pipeline

```
scan       ingest/                Sononym's sync (required); Live's tags
analyze    analysis/              librosa, events, quality, CLAP embeddings, Fourier's own pitch
resolve    metadata/              the rows curation reads, straight from Sononym, Live and Fourier's
                                  own analysis (rows.py); resolve.py picks tempo, root and
                                  one-shot/loop, and records each one's source
route      packs/curate/homes     compute_homes: which category each sample belongs to (rules.py)
select     packs/curate/gate      _select_records: the gates (length, clipping, copies, tempo, CLAP)
shape      packs/curate/category  build_taxonomy: budgets, clusters into families (families.py),
                                  names, picks
export     packs/curate/audio     _process_audio: tune, mono, DC, trim, fades, loudness;
                                  devices/exporter.py: conversion and file names
verify     packs/verify           outcomes of the finished master, measured anew; no build rules
swap       cli/build              <master>.next replaces the master only when verify passed
publish    packs/releases         releases/vN, which never changes
render     packs/render           the master or a release for one device profile; locks its paths
sync       cli/releases, syncplan a render copied onto an SD card or stick, only into the
                                  profile's own folders (paths.roots), with your frozen sets
                                  (set_export) beside it
```

`route_rows`, `_select_records` and `build_taxonomy` are short lists of named steps that share
one state object (`_Route`, with a fresh `_Row` per row; `_Gate`; `_Category`). A new rule goes
inside the step that decides it, at its place in the order: moving a step, a gate or a loop
changes picks. Its code goes in the module of that stage: routing in `homes.py`, a gate in
`gate.py` or `guards.py`, families and picks in `families.py`, DSP in `audio.py` (the list is
in `packs/curate/__init__.py`).

[docs/curation.md](docs/curation.md) has the rules each stage applies; `fourier why <name>`
explains one file from what the build recorded (`packs/why_log.py`): the rule that decided its
home, and why each category left it out. It runs no rule of its own. A new routing rule is a
step in `homes.py` (`_STEP_OF`) that records itself with `say`, under its own id; its place in
`packs/why.py`'s `ROUTE_STEPS` sets the order routing runs it and `fourier why` numbers it
(`ACTS`), and its line goes in `_RULES`.

## Where things are

| Path | What it holds |
|------|---------------|
| `src/fourier/cli/` | One module per command group. `_app.py` is the root group; `doctor.py` is demo and doctor. |
| `src/fourier/packs/` | Curation and everything after it: curate, curate_config, rules, tempo, naming, sets, mpc (MPC program kits), verify, why, releases, render, device_lock, ratings, answers (one log of every answer, which ratings.json can be worked out from; no build reads it yet), contest (two ways of learning taste, compared on ratings you already gave, and a blind contest between the master and a sealed model's choices; no build calls it), models (sealed models in <home>/models, with a registry; no build reads them), squid, squid_scenes and squid_list (a bank set from the user's own list of scenes); frozen (scenes or kits with a copy of their sounds, <home>/sets); set_export (those as folders of WAVs); samples_ii (the Samples II's kits, from a recipe, never the master) and take_rules (which recorded takes match). |
| `src/fourier/packs/curate/` | Curation, one module per stage: notes, audio, fetch, reach, guards, homes, families, copies, sticky, gate, taste, category, parallel. |
| `src/fourier/metadata/` | The providers (sononym, ableton), name words (`names.py`), the resolver and the rows curation reads. |
| `src/fourier/ingest/`, `analysis/`, `db/`, `devices/` | The scan (and `ingest/survey.py`, the file count doctor makes), the analysis, the database and its migrations, device profiles and export. For the Squid Salmple: `devices/squid_facts.py` holds its stick layout and counts, `devices/squid_meta.py` reads and writes its `busy` chunk, A/B-tested against SquidManager, `devices/squid_check.py` models its loader, `packs/squid.py` writes its bank sets and `packs/squid_scenes.py` picks its scenes and keeps them in the scenes lock. |
| `src/fourier/settings.py`, `layers.py`, `knobs.py`, `places.py`, `platforms.py`, `digest.py` | Settings, config layers, knobs, paths, OS differences, a file's md5. |
| `src/fourier/guards.py`, `card.py`, `cardrecord.py`, `syncplan.py` | The guards on commands that delete or replace files. `guards.py`: Fourier's own places and the master, output and release checks (curation's gates are `packs/curate/guards.py`). `card.py`: a card's names, the folders a profile owns there and the checks before a sync writes. `cardrecord.py`: what earlier syncs wrote on a card. `syncplan.py`: `plan_sync`'s named steps sort each file into a `SyncPlan` by `Outcome`, and `record_sync` records it. `safety.py` re-exports them all under the old name; a test patches a name where the code looks it up. |
| `config/` | `taxonomy.yaml`, `devices/`, `providers/`, `squid_templates.yaml` (a user's own in `~/.config/fourier` comes first). |
| `tests/`, `tests/golden/` | The suite, with `helpers.py` for code only tests need; the synthetic build and its golden. |
| `scripts/` | The golden harness for a real library, manifest diffs, the render audit. |

## Rules the code keeps

- **The library is only read.** Fourier writes the master, renders, releases and its home
  (`$FOURIER_HOME`). Run in-progress code with its own home and its own outputs:
  `FOURIER_HOME=~/.fourier-dev FOURIER_CONFIG=~/.fourier-dev/fourier.toml`, a copy of the real
  config whose `[output]` master, renders and publish are scratch folders. That runs beside
  the real one safely. A second home with the real config would write the real master,
  renders and releases: its build, render, sync or publish stops at once while a real run
  holds them (`homelock.py`), and replaces them when none does.
- **Six knobs and library rules.** `settings.SETTABLE` lists every setting: the knobs
  (`knobs.py`: devices, categories, tempo, size, vendors, sources), the library rules an overlay's
  `advanced:` sets, and `add_categories`. Each is `NAME = _setting("NAME", default, "what it
  does")` in `curate_config` or `sets`, and `fourier config explain` prints that line; every
  other value is a plain constant. Layers resolve as defaults <
  overlay < `fourier.toml`, and any other name stops with one line. `layers.RETIRED` holds gone
  settings a real config may still have; they load with one warning or stop with one line.
  There are no presets and no `--set` config override (`review rate --set` is unrelated).
- **Releases have no escape hatches.** A release is never overwritten, is cut only from a master
  that passes verify, and always locks its paths when rendered. There is no `--force`,
  `--no-verify` or `--no-lock` on publish or render; don't add one. The device lock
  (`packs/device_lock.py`) alone keeps a device whole across releases, so a build never has to
  extend an earlier release. The Squid's scenes lock (`packs/squid_scenes.py`) keeps its scene
  banks' picks the same way, saved with the render as the device lock is. What a release holds is read from `releases/vN/manifest.json`; the
  `release` tables older databases hold are left alone.
- **SQLite only** (`<home>/library.db`). A DuckDB home stops with one line
  (`db/session.check_sqlite`); the `duckdb` package stays only to read Sononym's database.
  A schema change is a nullable column `init_db` adds, or a numbered, additive migration in
  `db/migrations.py` (none yet after version 3). A model may stop declaring a column or table;
  an older database keeps it. A database older than version 3 stops with one line
  (`migrations.check`).
- **Curation reads samples through `metadata/rows.py`.** It reads `sononym_meta`,
  `samples.ableton_tags` and `sample_features` directly, and Sononym's labels through the map in
  `config/providers/sononym.yaml`. Nothing keeps a second copy of them; the `labels` and
  `descriptors` tables older databases hold are left alone.
- **Device facts cite the manual**: `{value, cite: <id>}` or `{value, status: convention | unverified}`.
  Code reads a value the profile states from the profile, so a user's override applies. The
  Squid's stick layout, which no profile sets, is `devices/squid_facts.py`, each value with its
  page.
- **No one's library in the code.** Tests use invented names (Acme, Northwind, Zorbl, Qzv).
- **Builds are deterministic and stable.** Earlier picks stay while eligible
  (`FOURIER_NO_STICKY=1` builds fresh), and every exclusion records its reason in the why log.
- **verify checks outcomes.** `packs/verify`'s own code imports nothing from curate,
  curate_config, rules, naming, sets, identity, scale or metadata.names, and reads ratings only
  through `packs/ratings.py` (`tests/test_verify_boundary.py`); numbers both sides need go in
  `packs/limits.py`. The pitch reading is in `packs/played_pitch.py`, which the build asks too, so
  verify also counts the sounds the build gave up tuning. A rule only the build's logic can judge gets a unit test.
- **Command names are pinned** by `tests/test_public_commands.py`; there's no CLI snapshot. The
  quiet build reads `verify: `, `WARN `, `... left empty` and `New master in place at `
  (`cli/quiet.py`).
- **macOS and Linux only**, with the differences in `platforms.py`.

## Checks

Run them through uv with the locked versions (`uv run --locked --extra dev ...`, as CI does;
shown without the prefix):

```bash
ruff check src tests && mypy
pytest -q -n auto -m "not slow" tests                    # the fast tests (CI's gate)
pytest -q -n auto -m acceptance tests                    # docs/acceptance.md (CI's acceptance)
python tests/golden/synthetic_build.py /tmp/syn --check  # 280 generated files vs the golden
```

A change meant to alter picks regenerates the golden with `--update` and says what moved. On the
maintainer's library, `scripts/golden_harness.py --reference <releases/vN>` rebuilds a release
from frozen copies and compares it exactly. The suite never reads the machine it runs on (`conftest.py`).

## The workflow

```bash
fourier doctor                           # what a build needs, and what's ready
fourier build [--dry-run | --resume]     # scan, analyze, build into <master>.next, verify, swap
fourier why "<name>"                     # where a sample landed, or why it was left out
fourier review rate "<name>" 4|3|2|1|misfiled [--to CATEGORY]
fourier publish --notes "..."            # releases/vN
fourier render <device> --release vN     # a device folder; locks its paths
fourier sync <device> <volume>           # an SD-card device
```
