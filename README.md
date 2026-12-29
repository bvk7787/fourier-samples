# Fourier Samples

Turn a big, messy sample library into small, well-organized folders for your hardware sampler.

[![CI](https://github.com/bvk7787/fourier-samples/actions/workflows/ci.yml/badge.svg)](https://github.com/bvk7787/fourier-samples/actions/workflows/ci.yml)
![Python 3.11 to 3.14](https://img.shields.io/badge/python-3.11%20to%203.14-blue)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/bvk7787/fourier-samples/blob/main/LICENSE)
![Status: alpha](https://img.shields.io/badge/status-alpha-orange)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/bvk7787/fourier-samples/badge)](https://scorecard.dev/viewer/?uri=github.com/bvk7787/fourier-samples)

Years of sample packs add up to more files than anyone can browse, and a sampler's screen shows
about ten names at a time. Fourier Samples (the `fourier` command) picks the best of them, sorts
them into `CATEGORY/family/file.wav` folders named for what they sound like, fixes what would
bite on the device (DC offset, phase-flipped stereo, clicks, notes a few cents off) and renders
the result for the Elektron Digitakt 2, the Dirtywave M8 and the ALM Squid Salmple (its Pool and
bank sets). Once a release is on a device its paths stay put, so your projects keep working.

![fourier demo builds, verifies and renders a master from a generated library](https://github.com/bvk7787/fourier-samples/raw/main/docs/images/demo.svg)

## Who it's for

Fourier is built for one setup and has strong opinions about it: a large library analyzed by
Sononym, a Digitakt 2, an M8 and a Squid Salmple, on a Mac or Linux. It builds one style.
Breaks, jungle, drum and bass and acid come first, house and techno after, so drum loops get the
biggest share, filed in 5-BPM folders from 85 to 180 BPM. Six settings adjust it, and everything else is a constant.

If your setup is close to that, it fits. If it isn't, fork it. Fourier doesn't browse or tag a
library (Sononym does that), edit samples or find new ones, and it ships no audio. Any sampler
that loads WAV folders can use `generic_sd_card` or `generic_folder`, without the care the three
reference devices get.

## What a build makes

A build reads your **library** and writes the **master**, the curated set. A **render** is the
master converted for one device. A **release** is a saved copy of the master that never changes,
and it's what you load onto a device.

```
your library                                 the master                 device renders
Acme Drums Vol 3/                            KICKS/                     01_KICKS/
  Kits/Kit 07/BD_Demo_07.wav        --->       tight-punchy/              tight-punchy/
  One Shots/Kick_Soft_A#1.wav                    BD_Demo_07.wav             BD_Demo_07.wav
Northwind Loops/                             DRUMLOOPS/                 08_DRUMLOOPS/
  174/Break 174 dusty.aif                      170-175bpm-dusty/          170-175bpm-dusty/
  ...                                            Break_174_dusty.wav        Break_174_dusty.wav
                                             KITS/                      00_KITS/
                                             manifest.json  loops.csv
                                             phrases.csv
```

The master holds nineteen categories in play order, families of similar sounds named by CLAP (an
AI model that runs on your computer), drum kits, and a manifest that
records where every file came from and why it's there (`fourier why <name>`). A large library
gets about 11,500 sounds; a few packs get a master in proportion.

## Requirements

- **Sononym** (paid), with your library added and fully analyzed. Fourier reads its analysis.
- **macOS or Linux**, Python 3.11 or later (uv brings one). Tested on Apple Silicon. No Windows.
- **PyTorch and Transformers (about 1 GB installed, about 6 GB on Linux) and the CLAP model (about 600 MB)**,
  installed once, and **about 25 GB free** for a large library's master, renders and releases.
- **Hours for the first build** of a large library. Later builds take minutes.
- **Optional:** Ableton Live. A build reads its tags when they're there; rating works without it.

## Install and try it

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # installs uv; then reopen Terminal
uv tool install fourier-samples
fourier demo                                       # a generated library, built and rendered in ./fourier-demo
```

The demo needs no library, no Sononym and no model, and touches nothing outside its folder. In a
clone of this repository, `uv run --python 3.13 --locked fourier demo` runs the code you're
looking at.

## Your library

Add your sample folder in Sononym and let it finish analyzing. Then install CLAP, which listens to
every sound so Fourier can sort the ones whose names say nothing:

```bash
uv tool install "fourier-samples[clap]"     # adds PyTorch and Transformers
uvx --from huggingface_hub hf download laion/clap-htsat-unfused --revision 8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a
```

Name your folders and devices in `~/.config/fourier/fourier.toml`. Two lines are enough:

```toml
library = ["~/Samples"]                    # the folder Sononym analyzed, with its sononym.db
devices = ["digitakt_2", "m8_tracker"]     # and "squid_salmple"
```

`fourier doctor` checks all of it, says what's missing and estimates the first build's time. In a
clone, use `uv sync --python 3.13 --locked --extra clap` for the first command and put
`uv run --locked --extra clap` before each `fourier`.

## The workflow

```bash
fourier build                           # scan, analyze what's new, build and verify (resumable)
fourier publish --notes "first set"     # releases/v1, which never changes
fourier render digitakt_2 --release v1  # v1 for the device, its paths locked there
fourier render m8_tracker --release v1  # and for the M8,
fourier sync m8_tracker /Volumes/M8     # onto its card
```

New to Terminal? [Getting started on a Mac](https://github.com/bvk7787/fourier-samples/blob/main/docs/start.md)
goes one step at a time. [Usage](https://github.com/bvk7787/fourier-samples/blob/main/docs/usage.md)
covers releases, loading each device, rating, settings and troubleshooting.
[Curation](https://github.com/bvk7787/fourier-samples/blob/main/docs/curation.md) has the rules a
build follows. A coding assistant can read
[skills/fourier/SKILL.md](https://github.com/bvk7787/fourier-samples/blob/main/skills/fourier/SKILL.md).

## Updating

```bash
uv tool upgrade fourier-samples       # keeps PyTorch, Transformers and your settings
fourier doctor                        # then check
```

An upgrade keeps your config, home, master and releases. pipx, reinstalls and PyTorch updates are
in [Installing and updating](https://github.com/bvk7787/fourier-samples/blob/main/docs/usage.md#installing-and-updating).

## Safety and trust

Your library is only read: Fourier reads your sample folders and the Sononym and Live databases
(read-only, and not official APIs, so an app update can break the reading) and never writes into
a library folder. What it writes:

| What | Where, by default | Moved by |
|------|-------------------|----------|
| Your config, which Fourier only reads | `~/.config/fourier/fourier.toml` | `--config` or `$FOURIER_CONFIG` |
| Home: database, CLAP index, caches, ratings, build history, frozen sets | `~/.fourier` | `$FOURIER_HOME` |
| Master, with `<master>.next` during a build and `<master>.prev` after | `~/Music/FourierCurated` | `[output] master` |
| Renders | `~/Music/FourierRenders` | `[output] renders` |
| Releases and device path locks | `~/Music/Fourier` | `[output] publish` |
| The CLAP model | `~/.cache/huggingface` | `$HF_HOME` |
| Run locks: one writing run at a time per output folder | `/tmp/fourier-runs-<uid>` | nothing: all your runs share them |
| A card's folder | `/Samples/Fourier` on the M8's card, with your frozen sets in `/Samples/Fourier-Sets`; `Pool/Fourier` and the bank sets a sync made under `/ALM022` on the Squid's stick | the device profile |

- **Nothing is replaced until it passes.** A build goes into `<master>.next` and replaces the
  master only when every category built and `fourier verify` passed: outcome checks on the
  files, the limits, the ratings and the audio. `fourier publish` releases only a master that
  passes, and never overwrites a release. There is no option to skip either.
- **It refuses to overwrite what it didn't make**, and `fourier sync --delete` removes only
  unchanged files it put on the card.
- **Fourier makes no network requests** and sends no telemetry. You download PyTorch and the CLAP
  model yourself, with the two commands under [Your library](#your-library). If your library is in
  a cloud folder, a build has your Mac download the picks that aren't on its disk.
- **Your master, renders and releases are copies of your samples**, under their licenses. Keep
  them for your own use. The manifest and logs name your packs, so check them before posting.
- **How it's tested.** Every pull request runs lint, types, the fast tests, a synthetic build
  and the [acceptance lines](https://github.com/bvk7787/fourier-samples/blob/main/docs/acceptance.md).
  A change to sync or the swap also runs its tests on a Mac.
  Changes are reviewed as [docs/review.md](https://github.com/bvk7787/fourier-samples/blob/main/docs/review.md)
  says. Tested on hardware with a Digitakt 2 (OS 1.16) and an M8.

Provided as is, under Apache-2.0, without warranty. Keep backups of anything you can't replace.

## How it's built

Fourier Samples has one maintainer, and coding agents write and review most of its changes. An
agent that writes a change works from a spec. A reviewer is an agent with a fresh context: it
hasn't seen the conversation that wrote the change. Code off the sensitive paths gets one
fresh-context review. A change to a sensitive path (sync and `--delete`, the master swap, locks,
migrations, publish and releases, verify, CI) gets three fresh-context reviewers; it merges on 2
of 3 approvals, and the maintainer reads the evidence. A review of the whole repo runs several
finders in parallel, and separate verifier agents then try to refute each finding; only a
finding that survives is reported. Each promise to users is a line in
[docs/acceptance.md](https://github.com/bvk7787/fourier-samples/blob/main/docs/acceptance.md)
with its own test. A curation change also runs a golden harness that rebuilds a release from
frozen copies and shows which picks moved, if any, and why.
[CLAUDE.md](https://github.com/bvk7787/fourier-samples/blob/main/CLAUDE.md) has the rules the
agents work from, and [docs/review.md](https://github.com/bvk7787/fourier-samples/blob/main/docs/review.md)
the review in full. [docs/review-record.md](https://github.com/bvk7787/fourier-samples/blob/main/docs/review-record.md)
records what each review round found.

## Contributing and license

[CONTRIBUTING.md](https://github.com/bvk7787/fourier-samples/blob/main/CONTRIBUTING.md),
[the principles](https://github.com/bvk7787/fourier-samples/blob/main/docs/principles.md),
[the design history](https://github.com/bvk7787/fourier-samples/blob/main/docs/design-history.md),
the [code of conduct](https://github.com/bvk7787/fourier-samples/blob/main/CODE_OF_CONDUCT.md),
the [security policy](https://github.com/bvk7787/fourier-samples/blob/main/SECURITY.md) and the
[changelog](https://github.com/bvk7787/fourier-samples/blob/main/CHANGELOG.md).

Copyright 2026 the Fourier Samples authors. Apache-2.0
([LICENSE](https://github.com/bvk7787/fourier-samples/blob/main/LICENSE),
[NOTICE](https://github.com/bvk7787/fourier-samples/blob/main/NOTICE)); third-party terms,
including the CLAP model's training data and the MIT license of the code ported from
SquidManager, in
[THIRD_PARTY_NOTICES.md](https://github.com/bvk7787/fourier-samples/blob/main/THIRD_PARTY_NOTICES.md).
Elektron, Digitakt, Dirtywave, M8, ALM, Squid Salmple, Ableton, Live, Sononym and the other
product names here are trademarks of their owners. Fourier Samples is an independent project, not
affiliated with or endorsed by any of them.
