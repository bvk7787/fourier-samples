# Using Fourier Samples

Everything after the first build, and every command and setting. To install and make a first
build, see the [README](../README.md), or [getting started on a Mac](start.md) if you're new to
Terminal. [curation.md](curation.md) has the rules a build follows.

## Commands

`fourier --help` lists them in these sections, and each command's `--help` says more.

| Section | Command | What it does |
|---------|---------|--------------|
| Get started | `setup` | Sets up for your library, step by step: samples, devices, size (`--size`), categories to leave out, the CLAP model, a check |
| | `demo` | Runs the whole pipeline on a generated library, in a sandbox folder |
| | `doctor` | Shows what a build needs, what's missing, and how long analysis and the build take |
| Build and load | `build` | Scans the library, analyzes what's new, builds the master and verifies it (`--all`, `CATEGORY`, `--dry-run`, `--resume`, `--base vN`, `--no-scan`) |
| | `render` | Converts the master or a release for one device (`--release vN`, `--dry-run`, `--check`). `--new-only` puts the files a release adds in a folder of their own |
| | `sync` | Copies a render onto a mounted SD card (`--delete`, `--dry-run`) |
| Releases | `publish` | Cuts an immutable release from the master (`--dry-run` shows what it would change) |
| | `releases` | Lists the releases on disk and which is latest (`recorded`, `import vN`) |
| Look inside | `open` | Opens the master, a device's render, the releases or the build logs in your file browser (`--print`: the path). `open report` opens a page in your web browser to listen, see why and rate |
| | `why` | Says where a sample landed and why, in one line (`--detail`: every rule, vote and score; `--rules`) |
| | `verify` | Checks every curation rule on the master (`--render DEVICE`, `--quick`; `--detail` lists each category short of candidates, which a small library has many of) |
| | `diff` | Shows what changed between two builds |
| Settings | `config` | Your settings: `edit` (opens fourier.toml in a text editor), `show`, `explain NAME` (`--detail`: the exact rule) |
| | `devices` | The device profiles: `list` and `show ID` |
| Listen and rate | `review` | The listening loop: `rate` and `import` (no Live needed), `queue`, `score`, `misfiles`, and `ratings` (harvests Live's tags) |
| Advanced | `tools` | `scan` and `analyze` (the steps a build runs), `audit` (what the master leaves out), `db-stats` (the database, `--missing`, `--metadata`) |

## Words used here

| Word | Meaning |
|------|---------|
| library | your sample folders, as `fourier.toml` names them. Fourier only reads them |
| master | the curated folder a build makes (`~/Music/FourierCurated`) |
| category | a top-level folder of the master, such as `KICKS` or `DRUMLOOPS` |
| family | a folder inside a category: similar sounds, named for what they share |
| band | a split a category's folders never mix: closed and open hats, a loop's tempo range |
| render | a folder of the master or a release converted for one device |
| release | an immutable copy of the master, `releases/vN` |
| path lock | the record of the paths a released render put on a device. Later releases keep them |
| knob | one of six plain settings in `fourier.toml`: `devices`, `categories`, `tempo`, `size`, `vendors`, `sources` |
| library rule | a setting about your own packs and folders (`PIANO_PACKS`, `UMBRELLA_VENDORS`, ...), set in an overlay's `advanced:` |
| overlay | a private YAML file with rules for your own packs and categories |
| provider | a source of labels: Sononym, Live, or the built-in path and audio classifiers |

## Installing and updating

**What it needs.** macOS or Linux with Python 3.11 or later; uv picks one for the tool and
downloads it if needed. CI tests 3.11, 3.12 and 3.14 (3.13 isn't run there). It's tested on
Apple Silicon, and Intel Macs are untested. There's no Windows support.

- **The CLAP model**, for a real build. `fourier setup` installs PyTorch and Transformers and
  downloads the model once, about 800 MB in all: PyTorch about 200 MB (about 750 MB installed)
  and the model about 600 MB. On Linux with an NVIDIA GPU, PyTorch's CUDA build is several GB.
  The demo needs none of this.
- **Disk.** About 25 GB free for a large library. The master is about 7 GB, less for a smaller
  library or with `size`. Each device render and release takes up to as much again, plus the
  downloads and the caches in `~/.fourier`.
- **Time.** The first build analyzes every sample, which takes hours on a large library, and
  longer where PyTorch runs on the CPU alone (an Intel Mac without an AMD graphics card, Linux
  without an NVIDIA GPU). `fourier setup` and `fourier doctor` estimate it first. Later builds
  only analyze what's new.
- **Any library layout.** Maker or pack folders, folders by sound type, or one flat folder.
- **Sononym, required.** A build reads Sononym's classification and measurements of your
  library: add the library folder in Sononym and let it finish analyzing first. Without a
  readable Sononym database, `fourier tools scan` and `fourier build` stop with one line, and
  `fourier doctor` FAILs. `sononym_db` in fourier.toml names it (setup writes it).
- **Optional: Ableton Live.** When its file index is there, a build reads Live's auto-tags.
  Rating works without Live (`fourier review rate`).

**Other ways to install.** With Python 3.11 or later already there, `pipx install
fourier-samples` works, or `pip install fourier-samples` in a virtual environment. These docs
follow the code on main, and the release on PyPI can be behind it (CHANGELOG.md lists what main
has under Unreleased). To install main:

```bash
uv tool install --reinstall "fourier-samples @ git+https://github.com/bvk7787/fourier-samples"
fourier setup      # puts back the CLAP software a reinstall leaves out
```

**Updating.**

```bash
uv tool upgrade fourier-samples       # keeps your setup: PyTorch, Transformers and their build
fourier doctor                        # then check
```

`fourier setup` installs PyTorch and Transformers into the uv tool as `--with` requirements,
which `uv tool upgrade` keeps. On Linux without an NVIDIA GPU, it pins the CPU build from
PyTorch's CPU index, so an upgrade never pulls the CUDA build (several GB the machine can't use).
To update PyTorch, run `fourier setup` again; it asks, then pins the new version. With pipx, run
`pipx upgrade fourier-samples`. In a virtual environment, `pip install -U` the address you
installed from.

`uv tool install --reinstall` drops PyTorch and Transformers, so run `fourier setup` afterwards
to put CLAP back (`fourier doctor` reminds you). An upgrade doesn't touch your config, home,
master or releases.

The home's database is SQLite, `~/.fourier/library.db`. An older version gave a new home a DuckDB
database, `library.duckdb`, which Fourier no longer reads: every command that opens it stops
with one line naming it. Move it aside and run `fourier build`, which rebuilds the database from
Sononym and analyzes the library again (as long as a first build).

## Releases: keeping your projects working

A later build can move, rename or drop files. On the M8 a song finds its samples by path, so a
moved file goes missing from it. A Digitakt 2 project finds its samples by their content, so a
moved or renamed file is still found, but a file deleted from the +Drive drops out of every
project (manual p.29). A release keeps both safe.

```bash
fourier publish --notes "first set"        # releases/v1: a copy of the master that never changes
fourier render digitakt_2 --release v1     # render it, and lock its paths on that device
```

```mermaid
flowchart LR
    b1["fourier build"] --> v1["publish v1"] --> r1["render --release v1"] --> dev[("Your device")]
    b2["later build<br/>new packs, ratings"] --> v2["publish v2"] --> r2["render --release v2<br/>keeps v1's paths, adds files"] --> dev
    r1 -. "path lock" .-> r2
```

The lock records every path the render put on the device. Every later release keeps those
paths with their names and audio, and never reuses a retired one. `fourier render digitakt_2`
without `--release` renders the master itself: a preview to try a set on the device, whose
files the next build can move. `fourier publish` verifies the master first and publishes only
one that passes. Each publish takes the next number, and none overwrites a release.
`fourier releases` lists what you've published and which is latest. To roll a device back,
render an earlier release.

**The next release.** New packs, new settings and your ratings go into the next release. Build,
publish v2 and render it. The render keeps every path v1 put on the device and adds the new
files beside them. `--new-only` also copies just the new files into a folder of their own
(`<render>-new-in-v2`), in the same folders as on the device, so you load only those:

```bash
fourier build
fourier publish --notes "new packs"
fourier render digitakt_2 --release v2 --dry-run   # what changes on the device
fourier render digitakt_2 --release v2 --new-only
fourier open renders digitakt_2-new-in-v2          # drag these into the same +Drive folder
```

`fourier publish --dry-run` shows what a release would change against the last one, and exits
non-zero when it would move, change or remove a released file. `fourier render <device>
--dry-run` shows what a render would change on the device, and exits non-zero when a path there
would lose its audio.

**Only adding, nothing else changing.** An additive build copies a release as it is and adds
new samples without touching anything already in it:

```bash
fourier build --base v1 --only-pack "New Pack"   # or --since 2026-10-01; --allowance sets how much it may grow
fourier publish --dry-run --base v1              # what v2 would change
fourier publish --notes "new pack"
```

### Loading a device

**Digitakt 2.** `fourier open renders digitakt_2` shows the render in Finder. In Elektron
Transfer, make a folder on the +Drive (such as `/fourier`) and drag the render's category
folders into it. Transfer adds them beside what's on the +Drive and never overwrites a file of
the same name (its manual, pp. 10-11). To replace a load, delete that folder in Transfer first.
A large load takes a while, so keep the Mac awake (`caffeinate -i`) until it finishes.

**M8 and other SD cards.** Render for the M8 (`fourier render m8_tracker --release v1`), put the
M8 in disk mode, then run `fourier sync m8_tracker /Volumes/M8`. Sync copies into the profile's card folder (`/Samples/Fourier` on the M8),
without the `._` files macOS leaves, and later syncs copy only what changed.

- A file the device changed since the last sync (slice points the M8 saved in the WAV) is kept
  and listed. `--overwrite-changed` replaces it.
- `--delete` also removes files the render no longer has. It removes only unchanged files a
  sync put there, and a file neither the render nor an earlier sync made stops it.
- It copies only a finished render made for that device. With `--delete`, only a full render;
  a `--new-only` folder syncs without it.
- `--dry-run` shows what it would copy.

A render writes only its own folder. It's written beside the previous one and replaces it once
it finishes, so it needs room for both. If a render is stopped while it swaps the two, the next
render or sync puts the finished one in place (or the previous one back) and says so.

## Other samplers

| Sampler | Profile to use |
|---------|----------------|
| Elektron Digitakt 2 | `digitakt_2` |
| Dirtywave M8 | `m8_tracker` |
| A sampler that reads WAV from an SD card (MPC, SP-404, 1010music Blackbox, Synthstrom Deluge, Teenage Engineering samplers, ...) | `generic_sd_card`, or better, a profile of your own (below) |
| A DAW, a computer folder, or a sampler you copy files to yourself | `generic_folder` |
| The first Elektron Digitakt, Model:Samples and other Elektron samplers | not profiled yet: a profile of your own (below). They hold less, so set `size` |

`fourier devices list` shows the profiles. For a sampler without one, a profile of your own
fits better than a generic one: it sets the device's sample rate, folder depth and name
limits. Share the profile in Discussions.

### Your own device

Copy a package profile close to your device (`generic_sd_card.yaml` for a card sampler; the
package's `config/devices` folder, or [on
GitHub](https://github.com/bvk7787/fourier-samples/tree/main/config/devices)) to
`~/.config/fourier/devices/<id>.yaml`, change its `id` and `name`, and set what the device
plays and how it organizes files. Mark each value `status: unverified` until you cite the
manual. From then on, `fourier render <id>` and `devices = ["<id>"]` in `fourier.toml` use it.

```bash
fourier devices show my_sampler     # loads it and shows where each value comes from; `fourier doctor` checks its limits
fourier render my_sampler
```

Your profiles survive an update of Fourier Samples. The [device profile
guide](device-profiles.md) covers the fields, path limits, where profiles are loaded from,
what a render does with each value, and how to check a profile against the device's manual.

## Listening and rating

Rate the master's files and every later build follows: a **Keep** stays, a **Drop** goes, and
a **Misfiled** moves to the category you name. Every way of rating writes the same store,
`~/.fourier/ratings.json`.

The easiest is `fourier open report`. Listen in your web browser and press K, D or M beside a
file; Misfiled asks which category. **Export ratings** saves a `ratings.csv`, and `fourier
review import ~/Downloads/ratings.csv` hands it to the next build. From the command line:

```bash
fourier review rate "Kick 01" keep                       # a name, a library path or KICKS/family/file.wav
fourier review rate "Snare Tight 03" misfiled --to CLAPS
fourier review rate "Pad C3" drop --set                  # every note of the instrument
fourier review rate "Kick 01" clear                      # remove a rating
fourier review import ratings.csv                        # header: path (or name), rating, category, scope
fourier review queue                                     # the files whose rating teaches most, in <master>/_REVIEW
fourier review score                                     # a build against your ratings
```

`review rate` takes what `fourier why` takes, and asks which file you mean when a name matches
several. `review import` reads a CSV with a `path` or `name` column, a `rating` column (keep,
drop, misfiled), an optional `category` column for a misfiled file and an optional `scope`
column (`set` for a drop or misfiled that covers the file's whole set). Save it as CSV UTF-8.
It lists the rows it couldn't match.

A rating covers its file's byte copies and editions (a `.wav` and its `.aif`, a pack shipped
twice). A drop is one note of a multisample set unless `--set`, and a misfiled covers its set.
Ratings follow a file by its content, so a renamed folder keeps them. A Keep whose
file is gone is passed over with a warning until you clear it.

With Ableton Live you can tag files in its browser instead (Fourier|Keep, Fourier|Drop,
Fourier|Misfiled, Fourier|Move-CLAPS). `fourier review ratings` and every build harvest the
tags. Change a Live tag's rating in Live. `queue` and `score` don't need Live.

## Making it yours

Your settings are plain lines in `fourier.toml`, and `fourier config edit` opens it.
`fourier config show` prints the knobs the config sets and the library rules your overlay sets,
each with the file that set it (`--all` adds the values the knobs stand for). `fourier config
explain` lists the settings, `fourier config explain <name>` says what one does, and `--detail`
adds the exact rule. `fourier build --dry-run` shows files, disk space and time per category
before you build. A setting that's been retired (`preset`, for one) still loads: Fourier prints
one line saying it no longer does anything, and you can delete it. Any other name Fourier
doesn't know in `[advanced]` or `advanced:` stops with one line naming it.

### The style

Fourier builds one style: breaks, jungle, drum and bass and acid first, house and techno after.
Drum loops get the biggest budget, in 5-BPM folders from 85 to 180 BPM with half time folded
up, then synths and basses. Trap, dubstep and future bass folders stay out of the drum loops.
`tempo` and `categories` adjust it (below).

An older config's `preset = "breaks-acid"` line prints one line saying it does nothing, and you
can delete it. Any other `preset` stops with an error until you delete the line, since the
build would differ from what it asked for.

### Knobs

Six settings adjust the style:

```toml
devices = ["digitakt_2", "m8_tracker"]      # what you build for; names fit the strictest one
categories = { WAVES = "off", VOX = 1.5 }   # off, on, or a budget weight
tempo = "85-180"                            # where the 5-BPM loop folders lie, and where loops fold
size = "library"                            # the budgets, scaled down for a small library (the default); "fixed"; "auto" fits the devices; "5GB"
vendors = "auto"                            # a library's layout decides its vendors; "first-folder"
sources = { home = { "Acme Pads" = "PADS" }, favor = ["Acme"] }   # a pack's one home; a nudge
```

`size = "1GB"` is setup's starter and `"3GB"` its standard. `size = "fixed"` builds the full
budgets on a small library.

The rest is fixed, because it's what playing from a sampler needs. Melodic one-shots are tuned
to C. Loops are limited up to 3 dB toward an even level. Near-mono files, kicks and subs are made
mono, and names are tidied. Half- and double-time loops fold into the tempo range, a build makes
00_KITS and 00_SLICE, and the master follows the library's size unless `size = "fixed"`.

The settings that used to change those are retired: `loudness`, `retune`, `stereo`, `names`,
`sets`, `fold`, `words`, `scale` and `files`, and `[advanced] LIBRARY_SCALE`
(`size = "fixed"` does what `false` did). A config that sets one to the value builds use anyway (`retune = "detect"`,
say) loads with one line saying to delete it. Any other value stops with one line, since the
build would differ from what it asks for.

**Tempo folding.** Half and double time are one tempo on a sampler, so a loop's tempo folds by
octaves into the top octave of the `tempo` range: with `85-180`, an 86 BPM break is filed at 172.
A fold never takes a loop out of a narrower range. With `tempo = "118-140"`, a 174 BPM break
stays at 174, and with `"70-100"`, a 120 BPM loop stays at 120.

**Vendors.** No vendor may supply more than 40% of a category (`sources.vendor_max`). With
`vendors = "auto"`, the default (and what `fourier setup` writes), each library folder's layout
decides the vendor:

- vendor or pack folders: the first folder;
- folders by sound type (`Drums/Kicks`, `Loops`): no vendor, so no cap;
- an umbrella folder of packs (`Downloads/`): the folder below it;
- a flat folder of files: no cap.

`fourier doctor` and setup print the layout in one line. `vendors = "first-folder"` always takes
the first folder.

**Library scaling.** The master scales with the library and stops growing at the full budgets.

- With fewer than 8 usable samples for each file the budgets add up to, every budget is scaled
  by the library's share of that.
- A category keeps up to 24 of its usable files and about 1 in 8 beyond, or its scaled budget if
  that's more.
- A category builds from at least 2 usable samples.
- Folders hold about 24 files.

"Usable" is counted before the near-duplicate prune and the gates. Near-identical takes, files a
gate turns away and categories under their minimum take some out, so doctor, setup and `build
--dry-run` give the master's size as "up to about N files".

With `breaks-acid`, a 40-sample library gets a master of about 30 files, 400 samples about 340,
4,000 about 900 and 40,000 about 5,400, depending on how the sounds spread over the categories.
A large library's build is unchanged. `size` and the category weights still set the budgets the
master grows toward.

### Your packs

**Which packs.** Fourier reads every folder in `library`. To use only some, list just those:
`library = ["~/Samples/Drums", "~/Samples/Acme"]`. There is no per-pack exclude.

**Names Fourier doesn't know.** Sononym classifies each file by its sound, so a file needs no
particular name. Fourier still reads the words in names and folders (`kick`, `BD`, `SD`, `CH`,
`HiHat58`, `808s`, `pad`, `FX`, `vox`, ...; see config/providers/path.yaml): without Live they
stand in for its tags, and they tell a named drum hit from a loop. A pack that's all one kind of
sound can go to one category with `sources = { home = { "Acme Pads" = "PADS" } }`.

**An overlay.** Rules for your own packs, and categories only your library needs, go in a
private YAML file that fourier.toml names (`overlay = "my-library.yaml"`; a relative path is
read from fourier.toml's folder). Its `advanced:` table sets library rules, which ship empty;
`fourier config explain` lists them, and the comment by each in `packs/curate_config.py`
(`KIT_ACOUSTIC_PACKS` in `packs/sets.py`) says what it matches:

```yaml
# my-library.yaml   (fourier.toml: overlay = "my-library.yaml")
advanced:
  PIANO_PACKS: "^(Acme Grand|Qxvwz Uprights)$"   # packs whose files go to PIANO, and only there
  FAVORED_SOURCES: "Acme Breaks"                 # a nudge toward these sources (matched on the path)
  NAME_BOILERPLATE:                              # cut from file names; the list replaces the default
    - '[ _-]*sample[ _-]?pack(?=[ _-]|$)'
    - '[ _-]*acme(?=[ _-]|$)'
```

`fourier config show` lists what the overlay's `advanced:` section set. A whole new category
goes in the same file: see "Adding a category" in the [curation
reference](https://github.com/bvk7787/fourier-samples/blob/main/docs/curation.md).

## Configuration

`fourier setup` writes `~/.config/fourier/fourier.toml` (`--to` puts it elsewhere). A file named
by `--config` or `$FOURIER_CONFIG`, or a `fourier.toml` in the current folder, takes precedence.
The one thing a build needs is your library:

```toml
library = ["~/Samples", "/Volumes/Archive/Drums"]   # your sample folder(s); or $FOURIER_LIBRARY
devices = ["digitakt_2"]                             # what you render for
[output]
master = "~/Music/FourierCurated"                    # the default
```

A library entry can be a bare folder name (`library = ["Samples"]`). It matches that folder
wherever it is, so one config works when the library moves between drives.

**A second library.** `fourier setup --to ~/other.toml --library ~/Other` writes a second config
and names its master, renders and releases after it (`~/Music/FourierCurated-other`,
`FourierRenders-other`, `Fourier-other`), so the two libraries never share a master. Use it with
`fourier --config ~/other.toml ...`.

Both configs share the home (`~/.fourier`) and its database. Each config's commands read only
the samples under its own library folders ("N samples from other libraries left out"), and a
sample both libraries hold is analyzed once. Before its first scan, the new library sees none of
the other's samples: doctor says the first build scans it, and `build --dry-run` sizes the
master from its files. Ratings are kept apart by path. Build history is the home's:
CHANGELOG.md, the changes list, `fourier diff` and sticky folder names compare with the home's
last build, whichever library made it. For a second library, give it its own home
(`FOURIER_HOME=...`).

Every build records its library in the master's manifest. A build into a master another
library's build made stops before changing anything, and doctor FAILs it. Give each config its
own `[output] master`. To separate the database, CLAP index, caches, ratings and build history
too, give the other config its own home: `FOURIER_HOME=~/.fourier-other fourier --config ~/other.toml build`.

**Two sets from one library**, such as a breaks set and a house set, work the same way: a
second config with its own `[output]` folders (`fourier setup --to ~/house.toml`, then `fourier
--config ~/house.toml build`). On an SD card both would sync into the same folder, so give the
second device profile its own card folder (`paths.card_dir`, [your own device](#your-own-device)).

**A cloud-synced library** (iCloud Drive, OneDrive, Dropbox) works best kept downloaded. If it
isn't, `fourier setup` and `fourier doctor` count the cloud-only files, and a build's analysis
skips them (`fourier tools analyze --download` fetches them). A build downloads its picks first,
and stops without writing anything if one won't download.

**What the scan reads.** The scan reads Sononym's database. With `fourier tools scan --walk` it
also walks the library folders for `.wav .aif .aiff .aifc .flac .mp3 .ogg .opus .caf` files,
whichever the installed soundfile reads. `.m4a` isn't read. It reports what it skipped, by
extension.

- A corrupt or empty audio file is listed as an error and left out. `fourier doctor` lists them,
  and a scan reads them again only once they change.
- Dot files and Fourier's own folders are skipped. With Sononym the scan skips them too: a
  publish root inside the library (releases, device locks) is indexed by Sononym, never taken
  back in by Fourier. A render or release folder inside the library is refused unless it's the
  `[output] renders` or `publish` folder (or inside it), which the scan skips. None of them may
  be, hold or sit in the master, its `.next` or `.prev`, or the Fourier home.
- A folder symlink that leads out of the library folder (a pack on another drive) is followed,
  and its files are filed where the link puts them. Each real folder is walked once.
- Samples the walk no longer finds (moved, renamed, deleted) are marked missing and left out of
  builds until they're back. `fourier tools db-stats --missing --prune` removes them. It refuses
  while a library folder is missing or empty (an unplugged drive), and asks for `--force`
  before removing more than a fifth of the samples.
- A renamed folder is new files to Sononym. After Sononym rescans, `fourier tools scan --prune`
  drops the old rows; the next build analyzes the files again and keeps them where the master
  had them, with the same name and audio (ratings follow the content).

**A drive that isn't there.** A build stops before anything changes when:

- a library folder is missing or empty (an unmounted drive);
- a folder symlink in it leads nowhere (a pack on a drive that isn't plugged in). Both the build
  and `fourier doctor` say "a linked folder is unavailable", and `--allow-missing` builds
  without it;
- many of the master's sources are gone from disk while the database would still pick them;
- a pick can't be exported.

The message says which files and what to run.

## When something goes wrong

- **`fourier doctor` first.** Each line is OK (fine), WARN (worth a look), NEXT (the first
  build does it itself: scan, analyze, index, download the model), FAIL (it would stop a build,
  such as no CLAP install, no library, or a folder it can't read) or INFO (nothing to do). Each
  FAIL says what to do, and doctor exits non-zero only on a FAIL.
- **Reading a build.** On a terminal a build shows its progress, then a summary: the files in
  each category, any category left empty, verify's result,
  and where the master and the full log are (`fourier open logs`). `fourier build --verbose`
  prints everything. verify PASS with WARN lines is normal; the warnings say what to look at.
- **A release you haven't loaded is wrong.** Leave it and publish the next one: a release no
  device rendered locks nothing. Check the new one against what a device holds with
  `fourier render <device> --release vN --dry-run`. Don't delete a release.
- **Publish refuses a master that fails verify.** Each FAIL names the file; `fourier why
  "<name>"` says how it got there. A FAIL that's wrong is a bug in verify: report it.
- **A sample is in the wrong place.** `fourier why "<part of its name>"` says which rule put it
  there (`--detail` for every rule, vote and score). Rate it Misfiled and the next build moves
  it.
- **A build stopped.** It prints the last lines of its log and where the rest is. The master is
  unchanged until a whole build has verified, and `fourier build --resume` picks up where it
  left off. A one-category build (`fourier build KICKS`) writes into the master directly, so run
  `fourier verify` after it.
- **Undo a build.** The previous master is kept beside it as `<master>.prev` until the next
  build. Rename the master to something else, then rename the `.prev` folder to the master's
  name. `fourier open` shows the master in Finder. Releases aren't touched by a build.
- **A command stopped** with "The details, for a bug report: <file>". That file has what
  happened, and `fourier -v <command>` shows it on screen.

Something still odd? Ask in [Discussions](https://github.com/bvk7787/fourier-samples/discussions)
with `fourier doctor`'s output. Or open an issue with it and the build log, or the error file a
stopped command names. The [contributing guide](../CONTRIBUTING.md) says what helps.

### Common fixes

| What you see | Why, and what to do |
|--------------|---------------------|
| My loops are in the wrong tempo folder | A loop's tempo comes from its name (`120bpm`, `_120_`) or a folder that states one (`Loops 126 BPM`), then Sononym's analysis, then Fourier's own. It then folds into the top octave of your `tempo` range. Set `tempo` to the range you play. |
| My 8-bar loops are missing | Drum loops are at most 16 s (8 bars at 120 BPM). Longer ones stay out. |
| My lo-fi drum loops are missing | Filtered drums, or drums under a chord, read as tonal: `fourier why` says "too harmonic". The style keeps them out of the drum loops. |
| Some files are in no category | `fourier why "<file>"` says which rule kept it out, or that the last build left it out of its category (a gate, the budget, a near-duplicate). |
| My bass is called C but was an F | Tonal one-shots are retuned to C and renamed for the note they now play ("Bass_F1" becomes "Bass_C1"), so they play in key across the keyboard. |
| My trap loops are missing | Trap, dubstep and future bass folders stay out of the drum loops (`fourier why`: "an off-style loop"). |
| My sounds came out at a different pitch, level or name | Fourier prepares them for hardware: melodic one-shots tuned to C, loops evened out, near-mono files made mono, tidy names (see [Knobs](#knobs)). |
| The set is too big for my card or takes too long to load | `size = "1GB"` (or a card's size) makes it fit. `fourier build --dry-run` shows the size per category first. |
| I only want some of my packs | List just those folders in `library` (see [Your packs](#your-packs)). For a sample service's downloads, add its download folder to `library`. |
| Builds are slow | `fourier build -j 4` (or more) builds categories in parallel. The first build's analysis is the long part, and it runs once, on one worker per CPU. |
| A file is "too quiet" | It is near-silent once trimmed, or a soft velocity layer of a louder take, so export skipped it. |
| One pack fills a whole category | The vendor cap is reading the wrong folder. With `vendors = "first-folder"`, a library organized by sound type has one "vendor" per type folder, so the cap can't tell your packs apart. `vendors = "auto"` detects the layout. |
| My second library's build stopped: "holds another library's build" | Its config has no `[output] master` of its own, so it uses the first library's master. Set one in its config; `fourier setup --to` gives a new config its own. Nothing was changed. |
| A render cut my folder names | The device isn't in `devices`, so the master's names weren't sized for its path limit. Render and `render --check` say how many names were cut, one per folder. Add the device to `devices` and build again for names that fit. |
| A copy of a file is "not in the master" | Byte-identical copies are kept once. `fourier why "<copy>"` names the file the master holds. |
