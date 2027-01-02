# Using Fourier Samples

The reference for everything after the [README](../README.md)'s first steps. [curation.md](curation.md) has the rules a build follows. Each command's `--help`
is always current.

## Commands

| Section | Command | What it does |
|---------|---------|--------------|
| Get started | `demo` | Runs the whole pipeline on a generated library, in a sandbox folder |
| | `doctor` | Shows what a build needs, what's missing, and roughly how long a first build takes |
| Build and load | `build` | Scans, analyzes what's new, builds the master and verifies it (`CATEGORY`, `--dry-run`, `--resume`, `-j N`, `--no-scan`) |
| | `trial` | Tries a build on a copy of your home and reports what it would change; `trial accept` and `trial undo` ([below](#trying-a-change-first)) |
| | `render` | Converts the master or a release for one device (`--release vN`, `--dry-run`, `--check`, `--new-only`) |
| | `sync` | Copies a render onto a mounted SD card (`--delete`, `--dry-run`, `--overwrite-changed`, `--preview`, `--no-sets`) |
| | `sets` | Freezes your Squid scenes or Samples II kits with a copy of every sound: `freeze`, `update`, `export`, `list`, `check` ([below](#frozen-sets)) |
| Releases | `publish` | Cuts an immutable release from the master (`--dry-run`) |
| | `releases` | Lists the releases on disk, which is latest, and each one's notes |
| Look inside | `why` | Says where a sample landed and why (`--detail`, `--rules`) |
| | `verify` | Checks the master's outcomes: files, limits, ratings, audio (`--render DEVICE`, `--quick`, `--detail`) |
| | `diff` | Shows what changed between two builds |
| Settings | `config` | `show` what's in effect, `explain NAME` what a setting does |
| | `devices` | The device profiles: `list` and `show ID` |
| Listen and rate | `review` | `rate`, `log` |
| Advanced | `tools` | `scan` and `analyze` (the steps a build runs), `audit` (what the master leaves out), `db-stats`, `squid-check` (what a Squid Salmple would load) |

## Words used here

| Word | Meaning |
|------|---------|
| library | your sample folders, as `fourier.toml` names them. Fourier only reads them |
| master | the curated folder a build makes (`~/Music/FourierCurated`) |
| category | a top-level folder of the master, such as `KICKS` or `DRUMLOOPS` |
| family | a folder inside a category: similar sounds, named for what they share |
| band | a split a category's folders never mix: closed and open hats, a loop's tempo range |
| render | the master or a release converted for one device |
| release | an immutable copy of the master, `releases/vN` |
| path lock | the record of the paths a released render put on a device; later releases keep them |
| library rule | a setting about your own packs and folders (`BUDGETS`, `NEVER_IN`, ...), set in an overlay |
| overlay | a private YAML file with rules for your own packs and categories |
| CLAP | the AI model that listens to each sound and describes it; it runs on your computer |

## Installing and updating

CI tests Python 3.11, 3.12 and 3.14 on Linux, and 3.12 on macOS. The
[README](../README.md#requirements) lists what a real build needs.

**Other ways to install.** `pipx install fourier-samples`, or `pip install fourier-samples` in a
virtual environment. The docs follow main, and PyPI can lag it (CHANGELOG.md lists what main has
under Unreleased). To install main:

```bash
uv tool install --reinstall "fourier-samples[clap] @ git+https://github.com/bvk7787/fourier-samples"
```

**From a checkout.** Run it through uv, which installs the versions in `uv.lock`, the ones CI
tests:

```bash
uv sync --python 3.13 --locked --extra clap      # once
uv run --locked --extra clap fourier doctor
```

An alias runs it from any folder:
`alias fourier='uv run --project ~/path/to/fourier-samples --locked --extra clap fourier'`. With
`--locked`, uv stops when pyproject.toml and uv.lock disagree, and after a `git pull` that changes
the lock, the next run installs what it pins.

PyTorch and Transformers take about 1 GB on a Mac and about 6 GB on Linux, where the lock's PyTorch
is the CUDA one.

**Updating.** `uv tool upgrade fourier-samples`, then `fourier doctor`. With pipx,
`pipx upgrade fourier-samples`.

**An older home.** The database is SQLite, `~/.fourier/library.db`, at schema version 3. An older
version gave a new home `library.duckdb`, which Fourier no longer reads, and a SQLite database from
before version 3 is no longer migrated: either way every command stops with one line naming it.
Move it aside and run `fourier build`, which rebuilds the database from Sononym and analyzes the
library again (as long as a first build).

## Trying a change first

```bash
fourier trial more-slow-loops --set SLOW_LOOP_SHARE=0.2
```

This copies your home and master to `~/.fourier-trials/more-slow-loops`, builds there and prints a report. Your own files
are only read. On a Mac (APFS) the copies take no space until something in them changes; elsewhere they take as much as the originals.

- `--set NAME=VALUE` tries a library rule in place of your value for it, and can be given more than once.
  `--overlay FILE` tries an edited copy of your overlay. With neither, the trial shows what your next build would do with your new samples and answers.
- **The report** compares the trial with your master, and with your last release if that's another version. It lists:
  - the sounds you rated 4 or 3, moved or hold that left. The command exits 1 when your master loses one.
  - the answers that weren't used, and why.
  - what each setting did. That takes one more build for each, without it.
  - what changed in each category and in the kits. `report.md` in the trial's folder has every sound with its reason.
- `--round` asks for an improvement round ([below](#an-improvement-round)).
- The trial takes in what you rated in the map so far, in its own copy of the log.
- `base.json` there records what the trial started from. A name is used once: delete the folder when you're done with it.

```bash
fourier trial accept more-slow-loops
fourier trial undo
```

**Accept** puts the trial's master, database, build history and settings in place of yours. Your `fourier.toml` keeps its
comments: only the lines of the settings you tried change. It stops, and changes nothing, when

- anything the trial started from has changed since, a build or a scan for example. Answers you gave since don't count: they're
  all kept, and your next build uses them.
- the trial would lose a sound you rated 4 or 3, moved or hold, by your answers as they are now. One you only said is filed right
  is named and stops nothing.
- another program has the database open.

**Undo** brings your last version back byte for byte, as long as nothing but your answers has changed since the accept. One
version is kept, in `~/.fourier/accepts`, until the next accept. If an accept or undo is cut off, the next `fourier` command
finishes it before it does anything else, and `fourier trial undo` goes back instead.

### An improvement round

```bash
fourier trial january --round
```

Picks stay put, so after new packs a better sound seldom gets in by itself. A round is a trial that also swaps up to 4% of
each category: in comes the sound that brings your library nearest to a pick, out goes the one of its kind that is missed
least. `--round 8` swaps up to 8%. 10 is the most, with what your answers change counted in, and a round stops just short of it.
Expect the first rounds to use their whole share; later ones stop sooner, when no swap is worth it.

- What you rated 4 or 3, moved or hold never leaves. What you rated 2 goes first, once something good can take its place.
- In drum loops, where its guess of your taste is proven, a loop never makes room for one you're less likely to like.
- A sound you said is filed right may leave like any unrated one: that says where it belongs, and a rating says you like it.
- The report lists every swap with what it does for your set: how many of your sounds had no pick much like them and now have
  one, and which pick, if any, stands in for the one that left. Nothing changes until `fourier trial accept january`.

A hit that's in a kit stays unless you rated it 2. Kits are made again from the new picks, though, so some of their files can change, and the
report names a kit that goes. The best time to ask is after adding packs.

## Releases: keeping your projects working

A later build can move, rename or drop files. An M8 song finds its samples by path, so a moved
file goes missing from it. A Digitakt 2 project finds samples by content, so it follows a rename,
but a file deleted from the +Drive drops out of every project (manual p.29). A release keeps both
safe.

```mermaid
flowchart LR
    b1["fourier build"] --> v1["publish v1"] --> r1["render --release v1"] --> dev[("Your device")]
    b2["later build<br/>new packs, ratings"] --> v2["publish v2"] --> r2["render --release v2<br/>keeps v1's paths, adds files"] --> dev
    r1 -. "path lock" .-> r2
```

`fourier publish` verifies the master, then copies it to `releases/vN` with the next number.
Rendering a release records every path it put on the device. Every later release keeps those
paths with their names and audio, and never reuses a retired one. `fourier render <device>`
without `--release` is a preview of the master, whose files the next build can move. To roll a
device back, render an earlier release.

**The next release.** Add new packs in Sononym and let it finish analyzing; a build uses only
what Sononym has analyzed. Then build, check, publish and render it. `--new-only` also copies
just the files v2 adds into a folder of their own, laid out as on the device, so you load only
those:

```bash
fourier build
fourier publish --dry-run                     # what v2 would change against v1
fourier render digitakt_2 --dry-run           # what the master changes on the device: must say SAFE
fourier publish --notes "new packs"
fourier render digitakt_2 --release v2 --new-only
```

`publish --dry-run` shows what moved or dropped, which is normal after a rebuild, and exits 0. It
exits non-zero only when it can't make the plan: no master, a master that fails verify, a
releases folder that needs fixing, or a `--base` that isn't there. A dropped file stays on the device from its release, and the
render's `--dry-run` is the check that matters. On the M8, `sync --delete` never removes a locked
file.

### Loading a device

**Digitakt 2.** In Elektron Transfer, make a folder on the +Drive and drag the render's numbered
folders into it. Transfer never overwrites a file of the same name (Transfer's manual,
pp. 10-11), so to replace a load, delete that folder in Transfer first. Keep the Mac awake
(`caffeinate -i`) until it finishes.

**M8 and other SD cards.** `fourier sync m8_tracker /Volumes/M8` copies the render into the
profile's card folder (`/Samples/Fourier` on the M8), without the `._` files macOS leaves, and
later syncs copy only the files whose contents changed. They compare md5s, and a file left as the
last sync wrote it isn't read again.

- A file the device changed since the last sync (slice points the M8 saved) is kept and listed;
  `--overwrite-changed` replaces it.
- On a card an older Fourier synced, a file that differs from what it recorded may be old audio
  that version left or your edit, so it's listed in red and left until `--overwrite-changed`.
- `--delete` also removes files the render no longer has, but only unchanged files a sync put
  there, and only the folders that leaves empty. A file neither the render nor a sync made
  stops it.
- Songs on the M8 load samples by path, so sync a release's render (`render m8_tracker
  --release v1`). A preview of the master gets a warning, since the next build can move its
  paths, and `--delete` refuses one unless you pass `--preview`.
- Your frozen sets go on the card with it, in `Fourier-Sets` beside the card folder
  (`/Samples/Fourier-Sets`), once you've exported them beside the render:
  `fourier sets export ~/Music/FourierRenders/m8_tracker-sets my-scenes/v1 my-kits/v1 --for m8_tracker`.
  They're kept, compared and recorded the same way, but `--delete` never removes one, so an older
  version's scenes stay until you delete them. `--overwrite-changed` goes for both folders. A sync
  copies nothing while the export is another version than your list or recipe is frozen to, and says
  what to run. `--no-sets` leaves them out.
- Sync copies only a finished render. A render is written beside the previous one and replaces
  it once it finishes, so it needs room for both.

**Squid Salmple.** See [below](#the-squid-salmple).

## Devices

| Sampler | Profile |
|---------|---------|
| Elektron Digitakt 2 | `digitakt_2`: `NN_CATEGORY/family`, 48 kHz / 16-bit, stereo kept |
| Dirtywave M8 | `m8_tracker`: `/Samples/Fourier/NN_CATEGORY/family`, 44.1 kHz / 16-bit, paths under 128 characters |
| SoundForce Samples II | `samples_ii`: one folder a kit from your recipe ([below](#samples-ii-kits)), 44.1 kHz / 16-bit mono |
| ALM Squid Salmple | `squid_salmple`: `/ALM022/Pool/Fourier/NN_CATEGORY/family` and the bank sets of your own scenes, 44.1 kHz / 16-bit mono, 11 s at most |

Every value in a profile cites the device's manual or says it's a convention or unverified.

### Samples II kits

The SoundForce Samples II has no velocity and one button that steps through folders, so what it
plays well is a kit of matched takes: several real hits of one drum on each channel, in a
shuffled order that uses every take before any repeats. `fourier render samples_ii` builds those
folders from a recipe you write, `~/.config/fourier/samples_ii_kits.yaml`:

```yaml
kits:                                   # in stick order: 01_DUSTY, 02_...
  - name: DUSTY                         # 1 to 16 capitals, digits or dashes
    beat: boom bap, 88                  # a note for you
    kick: Acme/Tape Kit/Kick mf*.wav    # a file pattern under your library folder
    snare:                              # or a list: the first with enough matching takes wins
      - Acme/Tape Kit/Snare Center*.wav
      - Acme/Tape Kit/Snare Edge*.wav
    hat: {file: Acme/Long/Hats.wav, within: 16, spacing: [0.25, 1]}     # one long recording
    open: {file: Acme/Long/Hats.wav, within: 14, spacing: [1.8, 5]}
    ride: Acme/Tape Kit/Ride*.wav
    # snare_rules: false                # no pitch or ring rules for this kit's snare
    # level: {snare: 3, hat: 3}         # one hit a strength: use the hardest, evened out (below)
```

- **One drum, one way of hitting it, per source.** Two sources are never mixed. For a long
  recording, `within` is how far below its loudest hit to look (dB), `time` which part of the
  file, and `spacing` the seconds to the next hit, which tells closed hats from open ones.
- **What it picks.** 7 snares and closed hats (5 at least) and 5 of the rest (3 at least), close
  in level, tone and, for kicks and snares, pitch. An odd number, because the module repeats one
  order: four takes on a four-hit bar would put the same take on the same beat each time. A kit
  that can't be made stops the render with the reason, and the last render stays.
- **A pack with one hit a strength** (soft to hard, for a sampler that plays by velocity) has no
  matching takes. `level` names the drums to even out and how many hits of each: 3, 5 or 7. It
  takes that many of the hardest and turns each up to the hardest one's level. Doubled hits,
  copies, half-open hats and another pitch still stay out, but tone may differ: a soft hit turned
  up is thinner and can sound scratchy, so start with 3 and listen before you keep more.
- **How it sounds.** One gain a piece, never one a take (unless `level` says so); hats sit under the snare by how loud
  they sound, and every kit is trimmed to one loudness (one whose
  peaks leave no room stays quieter, and the render says by how much). A kick, snare or closed hat that rings
  long is shortened.
- **Kits stay as you know them.** `samples_ii.kits.json` beside the device path locks keeps each
  kit's takes when the library grows. A piece is picked again only when its source in the recipe,
  or the file of one of its takes, changed, and the render says so. Delete the kit from that file
  to pick it afresh.
- **To keep the kits whatever happens to the library**, [freeze them](#frozen-sets).
- **On the module** (firmware 2.0): copy the kit folders and `settings.txt` from the render to
  the root of the stick. `settings.txt` sets every channel to `multi_sample_locked`, mutes
  channel 4 by channel 3 (a closed hat stops the open one) and leaves the rest as the module
  starts out. It replaces the stick's own, so keep a copy of that one if you changed it. A kit
  folder on the stick with a `settings.txt` of its own keeps using that. Without
  these settings the five channels play the folder's first five files, kicks first.
- **Packing.** The module packs a kit the first time it loads it, so step through them all once
  before you play. Folders packed in the maker's Samples II Manager load faster. Pack where the
  render is, or on a copy; a later render stops rather than delete a folder you packed or a
  `settings.txt` you changed, until you move it. Before you copy a kit whose takes changed,
  delete its folder on the stick, or the module can keep playing its old packed file.

It holds nothing of the master, so leave it out of `devices`; `--release`, `--check` and
`--dry-run` don't apply to it.

### The Squid Salmple

`fourier render squid_salmple` writes what goes under `/ALM022` on its USB stick:

```
Pool/Fourier/08_DRUMLOOPS/170-175bpm/break_174_dusty.wav     a curated Pool to browse
Set Scenes/Bank 1/info.txt                                   "174 HARB"
Set Scenes/Bank 1/1/B1acme_roll.wav                          a bank channel, settings inside
```

- **The Pool** is curated for the 4 GB stick the module ships with: the profile's
  `paths.pool_categories` keep the drums, kits, breaks, stabs, pads, synths, keys, vox, FX and
  blips (waves, subs, phrases, acoustic and birds stay on the other devices), and `paths.pool_family_max` keeps 24 files a family folder, breaks aside, the ones
  rated 4 first, then each pack in turn. Files are mono, 16-bit, 44.1 kHz, folded the way every mono render
  folds (a phase-inverted file keeps one channel). The Squid holds about 11 s a channel: a loop
  over 11 s keeps the most whole bars that fit, down to a power of two (7 bars keep 4, so it
  still lines up with a 16-step pattern), anything else is cut at 11 s, both with a short
  fade. Breaks (`DRUMLOOPS`) carry markers on their beat grid from sample 0, before
  the audio as editors write them, which the Squid turns into one cue set per 8th note (every 2nd
  past 63, so an 8-bar loop gets one a beat). A break whose file brings its own slice points (cue
  markers) keeps those. So a Pool break's cue set 0 is its first 8th,
  where a bank's break has the whole loop as cue set 0 and the 8ths after it. A Pool file carries no settings chunk: the
  Squid's would name the channel it was made for, and a Pool file goes into any channel.
  Family folders and file names are lower case (`paths.lowercase_names`): the Pool lists a folder
  alphabetically, and where case puts a name is unknown.
- **The banks are your own scenes.** Fourier picks nothing for them. Two files of yours say what's in them:
  `~/.config/fourier/squid_templates.yaml` has the channel layout, the CV map and the bank sets, and
  a list beside it has the scenes, a bank each, up to 99. Copy the package's
  `config/squid_templates.yaml` to start one; its top explains every key. Without one, a render
  writes the Pool alone. Like device profiles, a `squid_templates.yaml` in a `$FOURIER_DEVICES`
  folder comes first, and `FOURIER_DEVICES=none` reads none. A mistake in either file, or a link to
  one that's gone, stops the render with one line naming the file.

  ```yaml
  # squid_templates.yaml, below its layout and cv
  Scenes: {set: Scenes, list: squid_scenes.yaml, channels: [1, 2, 3, 4, 5, 6, 7, 8]}
  ```

  ```yaml
  # squid_scenes.yaml
  release: v5
  scenes:
    - name: HARBOR                    # the bank shows "174 HARB"
      bpm: 174
      breaks:                         # one for each break channel
        - {file: DRUMLOOPS/170-175bpm/acme_roll.wav, bars: 4}
        - {file: DRUMLOOPS/170-175bpm/acme_stomp.wav, bars: 2}
      shots: [VOX/ad-libs/hey.wav, FX/impacts/boom.wav]
      atmos: PADS/dark/drift.wav
      voices:                         # one for each tonal channel
        - {file: VOX/held/ooh_e3.wav, as: voice, tune: -4}
        - {file: PIANO/c3/soft_c3.wav, as: key}
        - {file: SUB/short/low_c1.wav, as: bass, tune: 12}
  ```

  The layout can hold `break`, `shadow`, `shots`, `atmos` and `tonal` channels. Paths are inside
  the release the list names, whatever you render, so a scene keeps its sounds when the library
  changes. A release or file that isn't there stops the render before it writes anything.
  Breaks play their first `bars`, stretched to the scene's `bpm` (a file whose length doesn't fit
  them stops the render), with a slice every 8th note. `tune` is
  the semitones that bring a sound to C. `as` is `voice`, `key`, `stab`, `chord`, `lead`, `bass`
  or `acid`: it sets the level, and a `voice` also loops while its gate is high. The other kinds
  play once. A scene can name a `release` of its own. Append new scenes to keep the bank numbers
  you know. To keep the scenes when the release goes, [freeze them](#frozen-sets).
- **What a bank holds.** Every channel starts from the Squid's defaults at the speed the module
  saves (32750), and the layout sets only what it lists. A file's name starts with its role's
  letter and its channel (`B1`, `T8`), so the 8 characters the Squid shows tell the channels apart.
  Every bank fills all 8 channels: one the set doesn't use is an empty `Bank N/chan-00N.wav` with
  no numbered folder, the way the module's own saves hold an empty channel, so loading the bank
  clears what the last bank left there. Names are plain ASCII (`Café` is `Cafe`), as the Squid's
  screen is.
- **Saving into your own set.** A bank you save on the module, in any set, is yours from then
  on: a sync keeps it whole.
- **`fourier tools squid-check <path>`** reads a stick, its `ALM022` folder, a render or one WAV
  the way the Squid's loader would, and changes nothing. It prints the bank sets and banks
  with the names the Squid shows, then each problem with the manual page or firmware note it
  comes from: ERROR when the Squid would ignore or lose something, WARN when what it does is
  unknown or likely surprising, INFO when it's worth knowing. `--json` gives the full report;
  it exits 1 on any ERROR. The 11 s a channel holds and the 8 characters a name shows are the
  profile's (`audio.max_duration_s`, `paths.shown_name_length`): a `squid_salmple` profile of
  your own that overrides them changes what the render's banks hold and what the check holds
  files to.

`fourier sync squid_salmple /Volumes/SQUID` copies the render into `Pool/Fourier` and into the
bank sets and banks a sync made, which the card record lists, and touches nothing else on the
stick: the default banks, your own bank sets and the rest of `Pool` stay as they are.

- A set folder on the stick that this card's sync record doesn't list, even one named like
  Fourier's, is left alone and its template's banks aren't copied. The sync names it: if it's
  yours, give the template another set and render again; if an earlier Fourier made it (a lost
  record), move it off the stick and sync again. Names compare the way the stick does, so a
  set whose name changed only in case stays one set.
- A bank is one unit. A bank a sync made is replaced whole while every file in it is one a sync
  wrote, unchanged. A bank holding anything else (the module saved it, under the same names or
  new ones) or one you made is kept as it is and listed, `--overwrite-changed` and `--delete`
  included, and doesn't stop a `--delete`. To get Fourier's bank back, move that bank folder out
  of its set (or rename the set) and sync again.
- When a new render has fewer banks, `--delete` removes the banks a sync made and nobody changed,
  then a set it made that's left empty.
- A stick takes 16 bank sets, the default one included. A sync that would end with more (a
  `--delete` counts the sets it removes) stops before it writes anything and names Fourier's.
  `--delete --dry-run` lists the files and folders the real run removes.
- A Pool folder lists 256 entries. A sync that would add past that, in `Pool` or in one of
  Fourier's folders under it, stops before it writes anything and names the folder.

### Frozen sets

Your list of Squid scenes and your Samples II recipe name sounds in a release or your library. A
frozen set has its own copy of every one, so it renders the same when the release is gone or a
pack has moved.

```bash
fourier sets freeze my-scenes squid_salmple     # v1, from your list of scenes
fourier sets freeze my-kits samples_ii          # v1, from your recipe
```

Then add the line it prints to the top of `squid_scenes.yaml` or `samples_ii_kits.yaml`:

```yaml
frozen: my-scenes/v1
```

- **What a set holds.** `~/.fourier/sets/my-scenes/v1` has the sounds, each named by its hash,
  your list or recipe as it was, and `manifest.json` (checked by a hash of its own): each sound's hash, its library file and the
  release it came from. Scenes keep the release's files. Kits keep each take, and of a long
  recording only the stretch the take is.
- **Rendering one** (`fourier render`, as before) reads its sounds from there only. A sound that's
  missing or changed stops the render and is named, the last render stays, and nothing is put in
  its place. The channel layout and CV map stay in `squid_templates.yaml`, so you can change them
  without a new version.
- **Changing one.** Edit your list or recipe. Renders stay on the version it names, and say that
  the file has changes. `fourier sets update my-scenes --dry-run` shows what would change, and
  without `--dry-run` writes v2. Sounds v1 has come from v1, so only new ones need a release or the
  library. Change the `frozen` line to use v2. v1 stays as it was.
- **When Fourier's own processing changes** the same files can render differently. The render warns
  you and names the scenes or kits.
- **For a sampler or a DAW:** `fourier sets export OUT my-scenes/v1 my-kits/v1` writes
  `OUT/Fourier-Sets/SCENES/174 HARBOR/` and `OUT/Fourier-Sets/KITS/DUSTY/`, the part first in each
  file's name (`BASS_low.wav`), with a number when there are several. The files are stereo and full
  length where the Squid's and the Samples II's are short and mono, at the same tempo, tuning and
  balance. They're 24-bit at each file's own rate, or what a device plays with `--for m8_tracker`.
  `SCENES` and `KITS` each hold one set, and the `version.txt` in each names its version. Exporting a set
  replaces that folder in full and leaves the other alone. `--remove my-kits` takes a set out. It
  stops when another set is in the folder, or when `--only` would leave a part of the whole set there.
  A Fourier release never changes an export. `fourier sync` [loads](#loading-a-device) the one in
  `<renders>/m8_tracker-sets` onto the M8's card.
- `fourier sets list` shows your sets, and `fourier sets check` checks every sound's hash. Back up
  `~/.fourier/sets`: it's the only copy.

## Listening and rating

Rate a file from 4 to 1 and every later build follows:

| Rating | Meaning | What builds do |
|--------|---------|----------------|
| **4** | I'd reach for this | it's in, and stays |
| **3** | happy to have it | it stays if it's in, and wins when two sounds are close |
| **2** | nothing special | it never comes in new, and leaves when something good can replace it |
| **1** | wrong or broken | it's out |

The number is all that counts: a 4 is a 4 wherever you gave it. A **Misfiled** moves to the category you name, with its stars. A 3
doesn't pass a quality check or change a category. Once you've rated about 60 drum
loops, some liked and some not, the tempos, packs and makers you like get more of the room.

You answer in a listening app. An answer you give an agent in chat goes in with one command:

```bash
fourier review rate "Kick 01" 4                          # a name, a library path or KICKS/family/file.wav
fourier review rate "Loop 07" 3 --note "ghost notes, a bit bright"
fourier review rate "Snare Tight 03" misfiled --to CLAPS
fourier review rate "Snare Tight 04" right               # it's filed right: no build moves it to another category
fourier review rate "Loop 07" right --band tops          # and this drum loop is a top (or full, or fills)
fourier review rate "Loop 09" hold                       # keep it while it's picked, without a rating
fourier review rate "Acme/Breaks/Loop 07.wav" 4 --to DRUMLOOPS     # a file the master doesn't hold
fourier review rate "Kick 01" undo                       # take back the last answer to it, and say what counts now
fourier review log                                       # take in new answers, and say which can't be used
```

A name that fits several sounds lists them and writes nothing. An answer covers the file's exact copies and the same recording in another format
(a `.wav` and its `.aif`, a pack shipped twice), not another version of it, and follows the file by content through a renamed folder. A 1 covers
one note of a multisample set. A file the master doesn't hold can be rated 4 to 1 too, once it's scanned
(`fourier tools scan`): a 4 joins the next build in the category the last one filed it under, or the one `--to` names,
and a 1 stays out. One `undo` takes back one thing you said, a hold
apart from a rating. It takes back an app's answer as well, though the app goes on
showing it. What you said before it counts again, also when an app's correction took its place. It says what counted
and what counts now, as a build reads it. A blind repeat changes no rating, so `undo` leaves it.

`~/.fourier/answers/log.jsonl` is one record of every answer: ratings, misfiles, holds and undos, one line
each, only ever added to. It starts with the first answer you give by `fourier review`, and a listening app's answers
wait until then. It's the only record: a build and every command that reads
your ratings first take in what the listening apps have written, work the ratings out from the log
(`answers/ratings.json`) and name any answer they can't use. `review rate` adds a line.
Nothing in Ableton Live rates a sound. A home with ratings and no log stops and says so. `fourier review log` does the
same by itself and names each new answer.

- Your latest answer to a sound counts, whichever list or category it came from. The order of the lines
  decides, and a time is only information. Each file keeps the answers you gave it. When a file goes and an
  identical one is still there, its answers pass to that one.
- A sound you called misfiled stays out of that category whatever you say of it elsewhere later, until an
  answer puts it back there.
- A sound you said is filed right (`right`, or the listening app's answer) never moves to another category, until you say
  otherwise. It isn't promised a place. [Curation](curation.md#7-ratings) says where a build saves the rules that disagree.
- An answer counts for the audio you heard. If the file was renamed before the answer came in, the answer
  follows it; if other audio has taken its place, the answer waits and the command asks you to rate it again.
- Damage never stops an answer from being saved. The command names a damaged line and its sound, and lines
  lost from the end: the log's length and checksum are also kept in `~/.config/fourier`. The backup is a copy
  of the log in git. `--restore FILE` puts one back, keeps what only the log has, and names what neither has.
- It stops when the library isn't there or more than 5 rated files are missing; `--deleted` says you deleted
  them. A rated file whose contents changed keeps its rating and is named, so you can listen again.

## Settings

Your settings are plain lines in `fourier.toml`.
`fourier config show` prints what the config and your overlay set, with the file that set each,
and `fourier config explain <name>` says what one does (`--detail`: its default, its value now and
where that's set). Any other
rule name stops with one line naming it, and any other key is ignored with a warning.

### Your taste

Which sounds you like comes from your ratings. How much you want of each kind goes in a private overlay
(below): `BUDGETS`, `BAND_SHARES` and `SHAKEN_SHARE` (shakers in PERC), and `DRUMLOOP_STYLES_OUT` for styles the drum loops leave out.

The rest is how Fourier works, and no setting. Drum loops sit in 5-BPM folders from 85 to 180 BPM, and basses
and synths that move come before ones that sit still. Melodic one-shots are tuned to C. Loops get up to 3 dB of limiting. Kicks, subs and near-mono files are made mono. Names are
tidied, and every build makes `00_KITS`.

### Your packs

Fourier reads every folder in `library`; to use only some packs, list just those. Sononym
classifies each file by its sound, so names don't matter much. Words in names and folders
(`kick`, `BD`, `HiHat58`, `pad`, ...) stand in for Live's tags when Live isn't there.

Rules for your own packs, and categories only your library needs, go in a private overlay that
fourier.toml names (`overlay = "my-library.yaml"`, read from fourier.toml's folder). Its
`packs:` table says what your packs are, a row a folder ([Your packs](curation.md#your-packs)). Its
`advanced:` table sets library rules, which ship empty; `fourier config explain` lists them, and
`fourier config explain <rule>` says what one does:

```yaml
# my-library.yaml
packs:
  - {folder: Acme Grand, is: piano}              # its files go to PIANO, and only there
  - {folder: Acme Synths, names: each}           # every numbered file is a sound of its own
advanced:
  NAME_BOILERPLATE:                              # cut from file names; the list replaces the default
    - '[ _-]*sample[ _-]?pack(?=[ _-]|$)'
```

A whole new category goes in the same file: see
[Adding a category](curation.md#adding-a-category).

### Configuration

Fourier reads one config: `--config`, then `$FOURIER_CONFIG`, then a `fourier.toml` in the
current folder, else `~/.config/fourier/fourier.toml`.

```toml
library = ["~/Samples", "/Volumes/Archive/Drums"]   # your sample folders; a bare name ("Samples") matches it on any drive
sononym_db = "~/Samples/sononym.db"                  # only when it isn't in a library folder
devices = ["digitakt_2"]
[output]
master = "~/Music/FourierCurated"                    # the default; renders and publish are set the same way, each a whole path or ~/
```

Keep the master on the computer's own disk (APFS, or a Linux filesystem), never on a FAT or exFAT
stick: a build there can lose a file whose name changes only in case or accents.

**A second library or set** needs a second config with its own `[output]` folders, so it gets its
own master, renders and releases. Use it as `fourier --config ~/house.toml build`. Give it its own home
(`FOURIER_HOME=~/.fourier-house`) to keep ratings and build history apart too.

**Environment.** These variables win over `fourier.toml` and the defaults:

- `FOURIER_HOME`: the home (`~/.fourier`): database, ratings, build history, frozen sets and caches.
- `FOURIER_CONFIG`: the config file; `none` reads none.
- `FOURIER_LIBRARY`: the library folders, separated like `PATH`, in place of `library`.
- `FOURIER_CURATED_DIR`: the master, in place of `[output] master`.
- `FOURIER_LOCK_DIR`: the device path locks, in place of `<publish>/devices`.
- `FOURIER_DEVICES`: folders of your own device profiles and Squid templates
  (`squid_templates.yaml`) and Samples II recipe, separated like `PATH`; `none` reads none.
- `FOURIER_NO_STICKY=1`: fresh picks, without the last build's.
- `FOURIER_REPICK=KICKS,HATS`: fresh picks in these categories only. The sounds you rated 4 or 3 there, or agreed
  to keep (`hold`), hold
  their places while they pass every rule, and the new picks spread around them.
- `FOURIER_SWEEP=SYNTH:static,PADS:vendor_capped`: apply these rules to the picks you have, too. A rule that only says
  there are better sounds, or enough of a kind, otherwise just turns new files away.
- `FOURIER_NO_AUDIO_CACHE=1`, `FOURIER_NO_RENDER_CACHE=1`: build or render without the caches.
- `FOURIER_RENDER_CACHE`, `FOURIER_STAGING_DIR`: the render cache and the release staging folder.
- `FOURIER_MANUALS_DIR`: the manual PDFs the device-citation tests check quotes against.

Fourier sets `FOURIER_RESOLVED_CONFIG`, `FOURIER_NOT_SCANNED` and `FOURIER_ROUND` (a trial's) and `FOURIER_VERBOSE` (`fourier -v`) for its own worker
processes.

**A cloud-synced library** works best kept downloaded. Otherwise doctor counts the
cloud-only files, the analysis skips them (`fourier tools analyze --download` fetches them), and
a build downloads its picks first.

**A drive that isn't there.** A build stops before anything changes when a library folder is
missing or empty, a linked folder that holds samples leads nowhere, or many of the master's
sources are gone. After renaming a folder, let Sononym rescan, then run
`fourier tools scan --prune`; the next build keeps the files where they were. Files deleted on
purpose leave with `fourier tools db-stats --missing --prune`.

## When something goes wrong

- **`fourier doctor` first.** Each line is OK, WARN (worth a look), NEXT (the first build does
  it), FAIL (would stop a build, with what to do) or INFO. It exits non-zero only on a FAIL.
  In a shell pointed at the demo, it checks the demo, which needs no model and analyzes nothing.
- **Reading a build.** A build shows a summary: files per category, categories left empty,
  verify's result and where the full log is (`~/.fourier/logs`; `--verbose` prints it all).
  verify PASS with WARN lines is normal.
- **A build stopped.** The master is unchanged until a whole build has verified, and `fourier
  build --resume` picks up. A one-category build (`fourier build KICKS`) writes into the master
  directly, so run `fourier verify` after it.
- **Undo a build.** The previous master stays beside it as `<master>.prev` until the next build.
  Rename the master, then rename `.prev` to the master's name.
- **A release you haven't loaded is wrong.** Publish the next one; a release no device rendered
  locks nothing. Don't delete a release.
- **Publish refuses a master that fails verify.** Each FAIL names the file; `fourier why` says
  how it got there. A FAIL that's wrong is a bug in verify: report it.
- **"No Sononym database".** Check that Sononym has finished analyzing, then set
  `sononym_db` in `fourier.toml` if `sononym.db` isn't in a library folder.
- **"The details, for a bug report: <file>"**: attach that file to an issue. `fourier -v
  <command>` shows it on screen.

Ask in [Discussions](https://github.com/bvk7787/fourier-samples/discussions) with `fourier
doctor`'s output, or open an issue with the build log.

### Common fixes

| What you see | Why, and what to do |
|--------------|---------------------|
| A sample is in the wrong place | `fourier why "<part of its name>"` says which rule put it there. Rate it Misfiled and the next build moves it. |
| My loops are in the wrong tempo folder | A loop's tempo comes from its name or a folder that states one, then Sononym, then Fourier's own reading, folded by octaves to between 90 and 180 BPM. Put the tempo in the file's or folder's name (`86bpm`) and it's filed there. |
| My 8-bar loops are missing | Drum loops are at most 16 s (8 bars at 120 BPM). |
| My lo-fi or trap loops are missing | Drums under a chord read as tonal ("too harmonic"), and an overlay may leave a style out (`DRUMLOOP_STYLES_OUT`). |
| My bass is called C but was an F | Tonal one-shots are tuned to C and renamed for the note they now play. |
| Some files are in no category | `fourier why "<file>"` names the gate, the budget or the copy that kept it out. |
| A file is "too quiet" | It's near-silent once trimmed, or a soft velocity layer of a louder take. |
| Builds are slow | `fourier build -j 4` builds categories in parallel. The first build's analysis is the long part, and it runs once. |
| A render cut my folder names | The device isn't in `devices`, so the master's names weren't sized for it. Add it and build again. |
