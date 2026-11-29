---
name: fourier
description: Help someone use Fourier Samples (the `fourier` command), which curates a sample library into device-ready folders for hardware samplers. Use when they ask about setting it up, a build's result, a sample in the wrong place, loading a Digitakt 2, M8 or other sampler, releases, ratings, or tuning fourier.toml.
---

# Fourier Samples, for an assistant helping its user

Fourier Samples reads a sample library and builds a **master** of `CATEGORY/family/file.wav`
folders. `fourier render <device>` converts it for one sampler, and `fourier publish` cuts a
release (`releases/vN`) that never changes, so projects on the device keep working.

For the steps, send the user to the docs instead of repeating them:
[getting started on a Mac](https://github.com/bvk7787/fourier-samples/blob/main/docs/start.md)
for someone new to Terminal (walk them through it a step at a time), and
[usage.md](https://github.com/bvk7787/fourier-samples/blob/main/docs/usage.md) for releases,
rating, settings, common fixes and every command. `fourier <command> --help` is always current,
so check it before suggesting an option you aren't sure of.

## Ground rules

- **The library is only read.** Don't move, rename or delete the user's samples to fix a build.
  A rating, a `words` entry or an overlay fixes a misplaced sample.
- **Releases never change.** Don't run `fourier publish --force` or `--no-verify`, don't edit
  `releases/` or the device lock files, and don't delete a release a device render came from.
  Changes go into the next release. For a set the user will make music with, render a release
  (`fourier render <device> --release vN`); a render of the master is a preview the next build
  can move.
- **Ask before the long or the irreversible.** A first `fourier build` takes hours on a large
  library, `fourier sync --delete` removes files from a card, and `fourier publish` makes a
  permanent release. Say what it will do and let the user start it.
- **Device facts come from the manual.** In a device profile, cite the manual's page for each
  limit or mark it unverified. Don't state a sampler's limits from memory.
- **The sound model is the user's.** It's learned from their samples and stays in their Fourier
  home. Never suggest sharing or committing it.

## Reading what Fourier says

- **`fourier doctor`**: one line per check. OK is fine, WARN is worth a look, NEXT is something
  the first build does itself, INFO needs nothing. Only FAIL stops a build, and each FAIL says
  what to do. Start here when something's wrong.
- **A build** prints a summary: files per category, categories left empty, how many samples no
  rule recognized, verify's result and the path of the full log (`~/.fourier/logs/build-*.log`).
  verify PASS with WARN lines is normal. A build that stopped leaves the master unchanged;
  `fourier build --resume` continues.
- **`fourier why "<name>"`** says in one line where a sample landed or why it was left out (a
  gate, the budget, a near-duplicate, the per-vendor share). `--detail` gives every rule, vote
  and score, and `--unrecognized` lists what no rule recognized.
- **"The details, for a bug report: <file>"** means a command hit something unexpected. The file
  is a Python traceback; `fourier -v <command>` shows it on screen.

## Safe commands

These read or preview and change nothing:

```bash
fourier doctor
fourier why "<name>"                       # also --detail, --unrecognized
fourier config show                        # settings in effect and where each came from
fourier config explain <setting>
fourier build --dry-run                    # files, disk space and time per category
fourier publish --dry-run
fourier render <device> --dry-run          # what would change on the device
fourier sync <device> <volume> --dry-run
fourier releases
fourier devices list
fourier open <master|renders|releases|logs|home> --print   # a folder's path
```

`fourier open report` opens a page in the user's browser to listen and rate, and `fourier config
edit` opens fourier.toml in their editor. Both are safe to suggest.

For a change to Fourier's own code, read `CLAUDE.md` and `AGENTS.md` in the repository first.
