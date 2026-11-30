# Getting started on a Mac

This page is the first hour: from nothing to a set of sounds on your Digitakt 2 or M8, one step
at a time, with what you should see after each. It's written for someone at home in a DAW and
Elektron Transfer who has never used Terminal. Linux works too, with the same commands.

Fourier reads your sample packs, picks several thousand of the best sounds and sorts them into
folders named for what they sound like. **Your sample packs are never changed, moved or
renamed.** [Usage](usage.md) is the reference for everything after this page, and its
[glossary](usage.md#words-used-here) explains the words.

## What you need

| | |
|---|---|
| **A Mac with Apple Silicon** | That's what it's tested on. Intel Macs are untested. |
| **Sononym** (paid) | Fourier reads Sononym's analysis of your samples (step 4). |
| **Free disk space** | About 25 GB for the full set from a large library, about 5 GB for the starter set. |
| **An internet connection** for setup | About 800 MB, once. After that it works offline. |
| **Time** | 10 to 20 minutes to set up. The first build takes hours on a large library; setup tells you how long. |
| **Your samples on this Mac** | On its own disk or an external drive. In iCloud Drive, right-click the folder and choose **Keep Downloaded** first. |

## 1. Open Terminal

Open **Applications > Utilities > Terminal**, or press **Cmd-Space**, type `Terminal` and press
**Return**. A window opens with a line ending in `%`. To run a command from this page, copy it,
paste it into Terminal (Cmd-V) and press **Return**. It's finished when the `%` line comes back.
Anything after a `#` is a note you don't need to type. **Ctrl-C** stops a running command.

## 2. Install it

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

This installs uv, which also brings Python. It ends with **everything's installed!** Now **quit
Terminal (Cmd-Q) and open it again**, then:

```bash
uv tool install fourier-samples
fourier --version
```

You should see `fourier (Fourier Samples)` and a version number. **`command not found`?** Quit
and reopen Terminal. Still not found? Run `uv tool update-shell`, then quit and reopen once more.

## 3. Try the demo

```bash
fourier demo
```

It makes a small library of test tones, builds a curated set and converts it for the Digitakt 2
and the M8, all inside a new `fourier-demo` folder in your home folder. It takes a minute or two.
`open fourier-demo` shows the result in Finder. Drag the folder to the Trash when you're done.

## 4. Set it up for your samples

Open Sononym, add your sample folder as a library and wait until it has analyzed every file.
Then:

```bash
fourier setup
```

Setup goes through five numbered steps. Pressing **Return** takes the suggested answer in
`[brackets]`.

1. **Your samples.** Drag your sample folder from Finder into Terminal and press Return. Setup
   looks for Sononym's database, `sononym.db`, in that folder, and asks you to drag it in if it
   isn't there.
2. **Devices.** Type the number next to your sampler and press Return; for both, separate the
   numbers with a comma. Then **How big a set?**: `starter` (about 1,500 sounds, 1 GB, quick to
   load), `standard` (about 4,500, 3 GB) or `full` (about 11,500, 7 GB). Starting small is fine.
   Press Return to keep every kind of sound, and Return again to keep the suggested folders in
   your Music folder.
3. **The config file.** Your answers are saved to `~/.config/fourier/fourier.toml`.
4. **The CLAP model.** CLAP listens to each sample so Fourier can sort a sound even when its
   name says nothing. Say yes. It downloads about 800 MB.
5. **Check.** Each line is **OK**, **WARN** (worth a look), **NEXT** (the first build does it),
   **FAIL** (would stop a build, with what to do) or **INFO**. Setup then offers to start the
   first build: unless your library is small, type `n` and start it as in step 5 below.

## 5. The first build

```bash
caffeinate -i fourier build
```

`caffeinate -i` keeps the Mac awake; keep it plugged in with the lid open. The build says
how long it expects to take, then listens to every sample (the long part) and builds and checks
the set. Ctrl-C stops it, and `fourier build --resume` carries on later. It ends with a summary:

```
Built 18 categories, 553 files:
  KICKS         74        SUB           26
  ...
1 category left empty: too few samples the rules recognize for them (WAVES).
verify: PASS -- 109 pass, 0 warn, 0 fail
New master in place at /Users/you/Music/FourierCurated
```

**verify: PASS** means no check failed; WARN lines point at something worth a look and stop
nothing. Then:

```bash
fourier open report
```

This opens a page in your browser with every category, family and file, a play button for each,
and what the build left out and why. **K**, **D** and **M** rate a file Keep, Drop or Misfiled
([rating](usage.md#listening-and-rating)).

## 6. Put it on your sampler

Save the set as **release v1**. A release never changes, so the sounds your projects use stay
where they are after later builds:

```bash
fourier publish --notes "first set"
```

**Digitakt 2:**

```bash
fourier render digitakt_2 --release v1
fourier open renders digitakt_2
```

The second line opens the converted folders in Finder. Select the `digitakt_2` folder and press
Cmd-I to check its size against the free space Transfer shows on the +Drive. Connect the
Digitakt 2 over USB, open Elektron Transfer, make a folder on the +Drive (such as `/fourier`) and
drag the numbered folders (`00_KITS`, `01_KICKS`, ...) into it. A full set takes hours over USB,
so run `caffeinate -i` in a Terminal window until Transfer finishes, then press Ctrl-C.

On the Digitakt 2, `01_KICKS` to `19_VOX` hold the categories, `00_KITS` holds drum kits and
`00_SLICE` holds loops ready for slicing. A project holds up to 400 MB of samples (manual p.17),
so load the ones you use.

**M8:** put the M8 in disk mode so its card shows in Finder's sidebar, and replace `M8` in
`/Volumes/M8` with the card's name:

```bash
fourier render m8_tracker --release v1
fourier sync m8_tracker /Volumes/M8
```

It copies into `/Samples/Fourier` on the card. Eject the card in Finder before you unplug.

**Next:** new packs, settings and ratings go into the next release, v2, which keeps every sound
v1 put on the device. [Releases](usage.md#releases-keeping-your-projects-working) shows how, and
[When something goes wrong](usage.md#when-something-goes-wrong) covers problems. `fourier doctor`
is always the first thing to run.

## 7. Uninstall

```bash
uv tool uninstall fourier-samples
```

`FourierCurated`, `FourierRenders` and `Fourier` in your Music folder are plain WAV folders,
yours to keep or delete. To remove Fourier's own files, choose **Go > Go to Folder** in Finder
(Cmd-Shift-G), paste each of these and drag the folder to the Trash:

- `~/.fourier` (its database and caches)
- `~/.config/fourier` (your settings)
- `~/.cache/huggingface/hub/models--laion--clap-htsat-unfused` (the CLAP model)
