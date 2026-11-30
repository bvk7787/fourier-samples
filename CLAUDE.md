# Fourier Samples

The `fourier` command curates a large sample library into one **master** of
`CATEGORY/family/file.wav` folders, then renders it for each hardware sampler. This file is for
whoever changes the code, people and coding agents alike. Users read [README.md](README.md),
[docs/start.md](docs/start.md) and [docs/usage.md](docs/usage.md).

Every change keeps [docs/principles.md](docs/principles.md) and is checked against
[docs/acceptance.md](docs/acceptance.md). [CONTRIBUTING.md](CONTRIBUTING.md), "How a change is
made", is the process.

## The pipeline

```
scan       ingest/          Sononym's sync (required; a walk too with --walk); Live's tags
analyze    analysis/        librosa, events, quality, CLAP embeddings, Fourier's own pitch and key
resolve    metadata/        providers -> the rows curation reads (rows.py); resolve.py picks tempo,
                            root and one-shot/loop, and records each one's source
route      packs/curate     compute_homes: which category each sample belongs to (rules.py)
select     packs/curate     _select_records: the gates (length, clipping, copies, tempo, CLAP)
shape      packs/curate     build_taxonomy: budgets, clusters into families, names, picks
export     packs/curate     _process_audio: retune, mono, DC, trim, fades, loudness;
                            devices/exporter.py: conversion and file names
verify     packs/verify     every rule checked again on the finished master
swap       cli/build        <master>.next replaces the master only when verify passed
publish    packs/releases   releases/vN, which never changes
render     packs/render     the master or a release for one device profile; locks its paths
sync       cli/releases     a render copied onto an SD card
```

`fourier why <name>` explains any file from what the build recorded in
`$FOURIER_HOME/why/<master key>/` (packs/why_log.py). `fourier why --rules` prints the routing
order. [docs/curation.md](docs/curation.md) has the rules each stage applies.

## Where things are

| Path | What it holds |
|------|---------------|
| `src/fourier/cli/` | One module per command group. `_app.py` is the root group and its help sections; `setup.py` is setup, demo and doctor. |
| `src/fourier/packs/` | Curation and everything after it: curate, curate_config (most of the settings), rules, naming, sets, verify, why, releases, render, device_lock, ratings. |
| `src/fourier/metadata/` | The providers (sononym, ableton), the name and shape words (`names.py`), the resolver and the rows curation reads. |
| `src/fourier/ingest/`, `analysis/`, `db/`, `devices/` | The scan, the analysis, the database and its migrations, device profiles and export. |
| `src/fourier/places.py`, `layers.py`, `knobs.py`, `platforms.py` | Where things are, the config layers, the settings users see, what differs between macOS and Linux. |
| `config/` | `taxonomy.yaml`, `tunables.yaml`, `devices/`, `providers/`. |
| `tests/` | The suite; `tests/golden/` holds the synthetic build and its golden. |
| `scripts/` | The golden harness for a real library, manifest diffs, the render audit. |

## Rules the code keeps

- **The library is only read.** Fourier writes the master, renders, releases and its home
  (`$FOURIER_HOME`, default `~/.fourier`), and nothing in a library folder. Run in-progress
  code with its own home (`FOURIER_HOME=~/.fourier-dev`) when you have a library you care
  about.
- **Device facts cite the manual.** Every value in `config/devices/*.yaml` is
  `{value, cite: <id>}` or `{value, status: convention | unverified}`.
  `tests/test_device_citations.py` checks each quote against its PDF when
  `FOURIER_MANUALS_DIR` has it. See docs/device-profiles.md.
- **No one's library in the code.** Rules for particular packs are class `library`: empty in
  the code, set in a user's overlay. Tests use invented names (Acme, Northwind, Zorbl).
- **Settings.** Users see six knobs (`knobs.py`: devices, categories, tempo, size, vendors,
  sources) and `[advanced]` for the library, vendor, taxonomy and device classes. A setting in
  the curation modules is `NAME = _tunable("NAME", default)` with a class line in
  `config/tunables.yaml` (`tests/test_tunables_inventory.py`), and
  `tests/data/tunables_snapshot.json` pins the defaults, which are the one style Fourier builds
  (breaks-acid's; there are no presets). Every other value there is a plain constant. Layers
  resolve as defaults < overlay < `fourier.toml [advanced]` < `--set` (`layers.py`).
  `fourier config show` and `fourier config explain KEY` say what resolved and from where. A
  removed setting goes in `layers.RETIRED`, so a config that still sets it loads with one
  warning (a retired knob at the value builds use; any other value is an error); a former
  setting that's a constant now is in `layers.CONSTANTS`, and setting it is an error.
- **Metadata comes through providers.** Curation reads `metadata/rows.py`; nothing in `packs/`
  names a provider's tables. Each database column has one source (`db/models.py`,
  `rows.field_source`). Sononym classifies.
- **CLAP is pinned** to one revision (`CLAP_REVISION`: embeddings compare only within one) and
  loads offline once it's downloaded.
- **The database is SQLite** (`<home>/library.db`), his home's too. A DuckDB file stops with one
  line (`db/session.check_sqlite`); the `duckdb` package stays only to read Sononym's own
  database. Changes are a nullable column that `init_db` adds, or a numbered, additive migration
  in `db/migrations.py`.
- **Builds are deterministic and stable.** The previous build's picks stay while they're
  eligible (`FOURIER_NO_STICKY=1` builds fresh). A rule that leaves a file out records its own
  reason key in the why log.
- **The command names are pinned.** `tests/test_public_commands.py` lists every command and
  subcommand. Adding, renaming or removing one updates it.
- **The quiet build reads lines it expects.** Keep `verify: `, `WARN `, `... left empty` and
  `New master in place at ` as they are (`cli/quiet.py`).
- **System differences live in `platforms.py`.** No platform checks anywhere else.
- **Releases never change.** Don't use `publish --force` or `--no-verify` unless asked.
- **No code that gets around copy protection**, here or in a plug-in.

## Checks

The suite never reads the machine it runs on: `conftest.py` clears the `FOURIER_*` variables
and gives each pytest-xdist worker its own `$HOME` and Fourier home. macOS and Linux run the
same tests. End-to-end modules that share one sandbox are marked
`pytestmark = [pytest.mark.slow, pytest.mark.xdist_group("<module>")]`.

```bash
ruff check src tests && mypy
pytest -q -n auto -m "not slow" tests                    # the fast tests (CI's gate)
pytest -q -n auto -m acceptance tests                    # every line of docs/acceptance.md (CI's acceptance)
pytest -q -n auto tests                                  # everything
python tests/golden/synthetic_build.py /tmp/syn --check  # 280 generated files vs tests/golden/synthetic-<os>.json
```

CI runs the gate, acceptance and package on every pull request. After a merge and every Monday,
`full.yml` runs the end-to-end tests on Linux and macOS, the fast tests on Python 3.11 and 3.14,
and the golden's variants: `--without ableton`, `--scale` and `--interrupt KICKS,PADS`. A change
meant to alter the output regenerates the golden with `--update` and says what moved. On a real
library, `scripts/golden_harness.py --reference <releases/vN>` rebuilds a release from frozen
copies and compares it exactly, without touching the real home, master or locks.

## The workflow

```bash
fourier setup && fourier doctor          # config and the CLAP model; then what's ready (OK/WARN/NEXT/FAIL)
fourier build [--dry-run | --resume]     # scan, analyze what's new, build into <master>.next, verify, swap
fourier why "<name>"                     # where a sample landed, or why it was left out
fourier review rate "<name>" keep|drop|misfiled [--to CATEGORY]
fourier publish --notes "..."            # releases/vN
fourier render <device> --release vN     # a device folder; locks its paths
fourier sync <device> <volume>           # an SD-card device
```

A release rendered for a device locks each file's path there. Later builds keep locked paths
and their audio, and never reuse a retired path. `fourier render <device> --dry-run` exits
non-zero on anything that would break one. Changes after a version is on a device go into the
next version (`fourier build --base vN` only adds).
