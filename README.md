# Fourier Samples

Turn a big, messy sample library into small, well-organized folders for your hardware sampler.

[![CI](https://github.com/bvk7787/fourier-samples/actions/workflows/ci.yml/badge.svg)](https://github.com/bvk7787/fourier-samples/actions/workflows/ci.yml)
![Python 3.11 to 3.14](https://img.shields.io/badge/python-3.11%20to%203.14-blue)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/bvk7787/fourier-samples/blob/main/LICENSE)
![Status: alpha](https://img.shields.io/badge/status-alpha-orange)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/bvk7787/fourier-samples/badge)](https://scorecard.dev/viewer/?uri=github.com/bvk7787/fourier-samples)

Years of sample packs add up to more files than anyone can browse, and a sampler's screen shows
about ten names at a time. Fourier Samples (the `fourier` command) picks the best of them and
sorts them into `CATEGORY/family/file.wav` folders named for what they sound like. It fixes what
would bite on the device: DC offset, phase-flipped stereo, clicks at the end, notes a few cents
off. Then it renders the result for each sampler, such as the Elektron Digitakt 2 and the
Dirtywave M8. Your library is only read. Once a release is on a device its paths
stay put, so the projects you make with it keep working.

**New to Terminal?** [Getting started on a Mac](https://github.com/bvk7787/fourier-samples/blob/main/docs/start.md) takes you from nothing to
sounds on your sampler, one step at a time, with what you should see after each.

![fourier demo builds, verifies and renders a master from a generated library](https://github.com/bvk7787/fourier-samples/raw/main/docs/images/demo.svg)

## What a build makes

A build reads your **library** (your sample packs) and writes the **master**, the curated set.
A **render** is the master converted for one device. A **release** is a saved copy of the master
that never changes, and it's what you load onto a device.

```
your library                                 the master                 device renders
Acme Drums Vol 3/                            KICKS/                     01_KICKS/
  Kits/Kit 07/BD_Demo_07.wav        --->       tight-punchy/              tight-punchy/
  One Shots/Kick_Soft_A#1.wav                    BD_Demo_07.wav             BD_Demo_07.wav
Northwind Loops/                             DRUMLOOPS/                 08_DRUMLOOPS/
  174/Break 174 dusty.aif                      170-175bpm-dusty/          170-175bpm-dusty/
  ...                                            Break_174_dusty.wav        Break_174_dusty.wav
                                             KITS/  SLICE/              00_KITS/  00_SLICE/
                                             manifest.json  loops.csv
                                             phrases.csv
```

- **Nineteen categories** in play order, from kicks and snares through drum loops, synths and
  pads to FX and voices, plus any your own overlay adds.
- **Families** of similar sounds, named for what they share. CLAP, an AI model that runs on
  your computer, listens to each sample. Drum loops go into 5-BPM tempo folders.
- **Drum kits and slice-ready loops** built from the picks (`KITS`, `SLICE`).
- **A manifest** recording where every file came from and why it's there (`fourier why <name>`).
- **One style.** Breaks, jungle, drum and bass and acid first, house and techno after: drum
  loops get the biggest share, filed at 85 to 180 BPM. `tempo` and `categories` adjust it.
- **A master the size of your library.** A large library gets the full set, about 11,500
  sounds. A few packs get a master in proportion.

**For** anyone with a large library of sample packs and a hardware sampler (a Digitakt 2, an
M8, or anything that loads WAV folders) who wants several thousand good, consistently named
sounds on it, and can paste a few commands into Terminal. **Not for** browsing or tagging a
library (a sample browser does that), editing samples, or finding new ones. It ships no audio.

## Try it in a minute

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # installs uv (it brings its own Python)
```

Then quit Terminal and open it again so it finds uv, and run:

```bash
uv tool install fourier-samples
fourier demo
```

`fourier demo` needs no library, no Sononym and no model. It generates 280 synthetic samples in
`./fourier-demo` (or `--dir PATH`), builds and verifies a master from them, and renders it for
the Digitakt 2 and the M8, in a minute or two. Everything stays in that folder. pipx, pip and
installing from main are in [usage.md](https://github.com/bvk7787/fourier-samples/blob/main/docs/usage.md#installing-and-updating).

## Requirements

- **Sononym** (paid). Add your library folder in Sononym and let it finish analyzing: Fourier
  reads its analysis, and `fourier setup` asks where its database is.
- **macOS or Linux**, with Python 3.11 or later (uv brings one). Tested on Apple Silicon.
  There's no Windows support.
- **About 800 MB of downloads** for a real build: PyTorch, Transformers and the CLAP model,
  which `fourier setup` installs once. The demo needs none of it.
- **About 25 GB free** for a large library's master, renders and releases.
- **Hours for the first build** of a large library, which analyzes every sample. Setup and
  `fourier doctor` estimate it for yours. Later builds take minutes.
- **Optional:** Ableton Live (a build reads its auto-tags when they're there; rating works
  without it).

## Quick start on your own library

```bash
fourier setup                           # your samples, Sononym's database and devices; the CLAP model
fourier build                           # scan, analyze what's new, build and verify (resumable)
fourier open report                     # a page in your web browser: listen, see why, rate
fourier publish --notes "first set"     # save it as releases/v1, which never changes
fourier render digitakt_2 --release v1  # v1 for the Digitakt 2, its paths locked on the device
fourier open renders digitakt_2         # the folders to drag into Elektron Transfer
fourier render m8_tracker --release v1 && fourier sync m8_tracker /Volumes/M8   # or onto the M8's card
```

Setup asks a few questions, one step at a time, and writes `~/.config/fourier/fourier.toml`
(`fourier config edit` opens it). It has six settings (`fourier config explain` lists them);
rules for your own packs go in an optional overlay. `fourier setup --yes --library ~/Samples --device digitakt_2`
answers them up front. Run setup again and it keeps the config it wrote; `--force` replaces it. Its last step is `fourier doctor`, which marks each line OK, WARN, NEXT
(the first build does it), FAIL (it would stop a build) or INFO, and says what to do.

`fourier build --dry-run` shows files, disk space and time per category without writing
anything. A render of a release locks its paths on the device and later releases keep them, so
your projects keep working. A render without `--release` is a preview whose paths can change.

[docs/usage.md](https://github.com/bvk7787/fourier-samples/blob/main/docs/usage.md) covers what
comes next: releases and adding packs, loading each device, rating, settings, and
what to do when something goes wrong. Working with a coding assistant?
[skills/fourier/SKILL.md](https://github.com/bvk7787/fourier-samples/blob/main/skills/fourier/SKILL.md)
teaches it the safe commands and how to read a build. Save it as
`~/.claude/skills/fourier/SKILL.md` for Claude Code, or point your assistant at it.

## Updating

```bash
uv tool upgrade fourier-samples       # keeps PyTorch, Transformers and your settings
fourier doctor                        # then check
```

An upgrade keeps your settings, your Fourier home, the master and your releases. [Installing and
updating](https://github.com/bvk7787/fourier-samples/blob/main/docs/usage.md#installing-and-updating)
has pipx, reinstalls and updating PyTorch.

## Devices

| Profile | Device | Renders |
|---------|--------|---------|
| `digitakt_2` | Elektron Digitakt 2 | `NN_CATEGORY/family`, 48 kHz / 16-bit, stereo kept |
| `m8_tracker` | Dirtywave M8 | `/Samples/Fourier/NN_CATEGORY/family`, 44.1 kHz / 16-bit, whole path under 128 characters |
| `generic_folder` | a folder for a DAW or a computer | `NN_CATEGORY/family`, 44.1 kHz / 24-bit WAV, no folder or name limits |
| `generic_sd_card` | a sampler that reads WAV from an SD card | `/Fourier/NN_CATEGORY/family`, 44.1 kHz / 16-bit, 128 files a folder, plain-ASCII names; unverified defaults |

Every value in a profile cites the device's manual or says it's a convention or unverified.
Your device isn't listed? Copy `generic_sd_card.yaml` into `~/.config/fourier/devices` and edit
it ([your own device](https://github.com/bvk7787/fourier-samples/blob/main/docs/usage.md#your-own-device)).

## Safety and trust

**Your library is read-only.** Fourier Samples reads your sample folders and, when they're
there, the Sononym and Live databases (read-only, and not official APIs, so an app update can
break the reading). It never writes into a library folder. What it writes:

| What | Where, by default | Moved by |
|------|-------------------|----------|
| Config | `~/.config/fourier/fourier.toml` | `fourier setup --to` |
| Home: database (SQLite), CLAP index, caches, ratings, build history | `~/.fourier` | `$FOURIER_HOME` |
| Master, plus `<master>.next` during a build and `<master>.prev` after one | `~/Music/FourierCurated` | `[output] master` |
| Renders (each marked with a `.fourier-render` file) | `~/Music/FourierRenders` | `[output] renders` |
| Releases and device path locks | `~/Music/Fourier/releases`, `~/Music/Fourier/devices` | `[output] publish` |
| The CLAP model | `~/.cache/huggingface` | `$HF_HOME` |
| A card's folder, with a `.fourier-card` marker | `/Samples/Fourier` on the M8's card | the device profile |
| Live rating sidecars | inside the master only | |

- **It refuses to overwrite what it didn't make.** A build stops if the master holds a file it
  didn't make. It never builds into a library, a release or a non-empty folder of yours, and a
  render only replaces a folder marked as a render. `fourier sync` keeps a card file the device
  changed, and `--delete` removes only unchanged files it put on that card.
- **Nothing is replaced until it passes.** A build goes into `<master>.next` and replaces the
  master only when every category built and `fourier verify` (more than 100 checks) passed. A
  stopped build leaves the master unchanged, and `fourier build --resume` picks up from there.
- **Undo.** The previous master stays in `<master>.prev` until the next build. A release never
  changes: `fourier publish` verifies the master, cuts the next number and never overwrites
  one. To roll a device back, render an earlier release.
- **Network.** When you say yes, `fourier setup` installs PyTorch and Transformers and
  downloads the CLAP model once from Hugging Face, pinned to one revision. After that the model
  loads offline. Nothing else, and no telemetry.
- **Audio and licenses.** It reads open formats, doesn't circumvent copy protection and
  distributes no audio. Your master, renders and releases are copies of your samples, under
  their licenses, so keep them for your own use. The manifest, build logs and `fourier doctor`
  output name your folders and packs, so check them before posting.
  [THIRD_PARTY_NOTICES.md](https://github.com/bvk7787/fourier-samples/blob/main/THIRD_PARTY_NOTICES.md)
  covers the CLAP model's training data.
- **How it's tested.** Every pull request runs lint, mypy, the fast tests, the synthetic build
  and the [acceptance tests](https://github.com/bvk7787/fourier-samples/blob/main/docs/acceptance.md)
  on Linux, and each merge adds macOS and the end-to-end runs. The tests check the library is
  unchanged afterward. Tested on hardware with a Digitakt 2 (OS 1.16) and an M8.
  Fresh-context AI reviewers check each code change, three of them on risky paths ([how a
  change is reviewed](https://github.com/bvk7787/fourier-samples/blob/main/docs/review.md)).
- **Provided as is**, under Apache-2.0, without warranty. Keep backups of anything you can't
  replace.

## Uninstall

Run `uv tool uninstall fourier-samples` (or `pipx uninstall` / `pip uninstall`), then delete
the folders in the table above that you no longer want ([step by step in
Finder](https://github.com/bvk7787/fourier-samples/blob/main/docs/start.md#9-uninstall)). The
master, renders and releases are plain WAV folders, yours to keep.

## Compared with

- **Sononym** (paid) is a sample browser with similarity search and auto-categorization. It
  helps you find a sound. Fourier Samples builds and maintains the folders on a device, and can
  read Sononym's analysis.
- **SampleStack** (macOS) validates, converts and exports samples for many samplers
  (https://samplestack.app). Fourier Samples picks the set from a whole library and keeps device
  paths stable across releases.
- **DigiChain** (web) builds sample chains from files you've already chosen
  (https://digichain.brianbar.net).

## Contributing and license

Issues and pull requests are welcome: see
[CONTRIBUTING.md](https://github.com/bvk7787/fourier-samples/blob/main/CONTRIBUTING.md),
[the principles](https://github.com/bvk7787/fourier-samples/blob/main/docs/principles.md) every
change keeps, [the acceptance list](https://github.com/bvk7787/fourier-samples/blob/main/docs/acceptance.md)
every pull request is checked against, the
[code of conduct](https://github.com/bvk7787/fourier-samples/blob/main/CODE_OF_CONDUCT.md),
the [security policy](https://github.com/bvk7787/fourier-samples/blob/main/SECURITY.md) and the
[changelog](https://github.com/bvk7787/fourier-samples/blob/main/CHANGELOG.md).

Copyright 2026 the Fourier Samples authors. Apache-2.0
([LICENSE](https://github.com/bvk7787/fourier-samples/blob/main/LICENSE),
[NOTICE](https://github.com/bvk7787/fourier-samples/blob/main/NOTICE)); third-party terms,
including the CLAP model's training data, in
[THIRD_PARTY_NOTICES.md](https://github.com/bvk7787/fourier-samples/blob/main/THIRD_PARTY_NOTICES.md).

Elektron, Digitakt, Dirtywave, M8, Ableton, Live, Sononym, SampleStack, DigiChain and the other
product and company names here, including instrument names used to label folders, are
trademarks of their owners. Fourier Samples is an independent project, not affiliated with or
endorsed by any of them.
