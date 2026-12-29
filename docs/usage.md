# Using Fourier Samples

The reference for everything after the first build. [Getting started](start.md) covers the
first hour, and [curation.md](curation.md) has the rules a build follows. Each command's `--help`
is always current.

## Commands

| Section | Command | What it does |
|---------|---------|--------------|
| Get started | `setup` | Sets up for your library: samples, Sononym's database, devices, size (`--size`), the CLAP model, a check |
| | `demo` | Runs the whole pipeline on a generated library, in a sandbox folder |
| | `doctor` | Shows what a build needs, what's missing, and roughly how long a first build takes |
| Build and load | `build` | Scans, analyzes what's new, builds the master and verifies it (`CATEGORY`, `--dry-run`, `--resume`, `-j N`, `--no-scan`) |
| | `render` | Converts the master or a release for one device (`--release vN`, `--dry-run`, `--check`, `--new-only`) |
| | `sync` | Copies a render onto a mounted SD card (`--delete`, `--dry-run`, `--overwrite-changed`, `--preview`, `--no-sets`) |
| | `sets` | Freezes your Squid scenes or Samples II kits with a copy of every sound: `freeze`, `update`, `export`, `list`, `check` ([below](#frozen-sets)) |
| Releases | `publish` | Cuts an immutable release from the master (`--dry-run`) |
| | `releases` | Lists the releases on disk, which is latest, and each one's notes |
| Look inside | `open` | Opens the master, a device's render, the releases, the logs, the home, or `config` (your fourier.toml) (`--print`: the path) |
| | `why` | Says where a sample landed and why (`--detail`, `--rules`) |
| | `verify` | Checks the master's outcomes: files, limits, ratings, audio (`--render DEVICE`, `--quick`, `--detail`) |
| | `diff` | Shows what changed between two builds |
| Settings | `config` | `edit` opens fourier.toml, `show` what's in effect, `explain NAME` what a setting does |
| | `devices` | The device profiles: `list` and `show ID` |
| Listen and rate | `review` | `rate`, `import`, `queue`, `score`, `misfiles`, and `ratings` (harvests Live's tags) |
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
| knob | one of the six settings in `fourier.toml` |
| library rule | a setting about your own packs and folders (`PIANO_PACKS`, ...), set in an overlay |
| overlay | a private YAML file with rules for your own packs and categories |
| CLAP | the AI model that listens to each sound and describes it; it runs on your computer |

## Installing and updating

CI tests Python 3.11, 3.12 and 3.14 on Linux, and 3.12 on macOS. The
[README](../README.md#requirements) lists what a real build needs.

**Other ways to install.** `pipx install fourier-samples`, or `pip install fourier-samples` in a
virtual environment. The docs follow main, and PyPI can lag it (CHANGELOG.md lists what main has
under Unreleased). To install main:

```bash
uv tool install --reinstall "fourier-samples @ git+https://github.com/bvk7787/fourier-samples"
fourier setup      # puts back the CLAP software a reinstall leaves out
```

**From a checkout.** Run it through uv, which installs the versions in `uv.lock`, the ones CI
tests:

```bash
uv sync --locked --extra clap      # once (fourier setup runs this too)
uv run --locked --extra clap fourier doctor
```

An alias runs it from any folder:
`alias fourier='uv run --project ~/path/to/fourier-samples --locked --extra clap fourier'`. With
`--locked`, uv stops when pyproject.toml and uv.lock disagree, and after a `git pull` that changes
the lock, the next run installs what it pins. On Linux without an NVIDIA GPU, `fourier setup` installs
PyTorch's CPU build instead: the lock's is the CUDA one, several GB larger.

**Updating.** `uv tool upgrade fourier-samples`, then `fourier doctor`. `fourier setup`
installs PyTorch and Transformers into the uv tool as `--with` requirements, which an upgrade
keeps and updates; on Linux without an NVIDIA GPU it installs PyTorch's CPU build.
`uv tool install --reinstall` drops them, so run `fourier setup` afterwards. With pipx,
`pipx upgrade fourier-samples`.

**An older home.** The database is SQLite, `~/.fourier/library.db`, at schema version 3. An older
version gave a new home `library.duckdb`, which Fourier no longer reads, and a SQLite database from
before version 3 is no longer migrated: either way every command stops with one line naming it.
Move it aside and run `fourier build`, which rebuilds the database from Sononym and analyzes the
library again (as long as a first build).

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
fourier open renders digitakt_2-new-in-v2     # drag these into the same +Drive folder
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
| ALM Squid Salmple | `squid_salmple`: `/ALM022/Pool/Fourier/NN_CATEGORY/family` and ten bank sets, 44.1 kHz / 16-bit mono, 11 s at most |
| Another sampler that reads WAV from an SD card | `generic_sd_card`: 44.1 kHz / 16-bit, 128 files a folder, plain-ASCII names; unverified |
| A DAW or a folder you copy yourself | `generic_folder`: 44.1 kHz / 24-bit, no limits |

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
Set F-Scene/Bank 1/info.txt                                  "S174 01"
Set F-Scene/Bank 1/1/B1break_174_dusty.wav                   a bank channel, settings inside
Set F-Brk/  Set F-DnB/  Set F-Drum/  Set F-Tone/  ...        the parts bins
```

- **The Pool** is curated for the 4 GB stick the module ships with: the profile's
  `paths.pool_categories` keep the drums, kits, breaks, stabs, pads, synths, keys, vox, FX and
  blips (wavetables feed `F-Wave`; subs, phrases, acoustic and birds stay on the other
  devices), and `paths.pool_family_max` keeps 24 files a family folder, breaks aside, the ones
  rated Keep first, then each pack in turn. What a cap leaves out still feeds the bank sets.
  Files are mono, 16-bit, 44.1 kHz, folded the way every mono render
  folds (a phase-inverted file keeps one channel). The Squid holds about 11 s a channel: a loop
  over 11 s keeps the most whole bars that fit, down to a power of two (7 bars keep 4, so it
  still lines up with a 16-step pattern), anything else is cut at 11 s, both with a short
  fade. Breaks (`DRUMLOOPS`) carry markers on their beat grid from sample 0, before
  the audio as editors write them, which the Squid turns into one cue set per 8th note (every 2nd
  past 63, so an 8-bar loop gets one a beat). A break whose file brings its own slice points (cue
  markers) keeps those. So a Pool break's cue set 0 is its first 8th,
  where a bank's break has the whole loop as cue set 0 and the 8ths after it. A Pool file carries no settings chunk: the
  Squid's would name the channel it was made for, and a Pool file goes into any channel.
- **One layout for every bank.** A channel can move its output only to its neighbour within its
  group of four (manual p.16), so the channels follow the Squid's output pairs. Outputs 1+2,
  3+4 and 5+6 carry drum bus material; 7+8 is the melodic pair, meant to be patched apart
  from it (its own mixer channel):

  | Out | Channels | What they hold |
  |---|---|---|
  | 1+2 | 1 break A, 2 break B | breaks of one tempo and one length in bars, choking each other; cue set 0 the whole loop, then one from each 8th note, playing through to the loop's end (a trigger plays on from its slice until the next trigger or the choke, like a start-point retrigger); tops loops (hats and percussion alone) stay in the Pool |
  | 3+4 | 3 hit A, 4 hit B | one `00_KITS` kit: 3 its snare (else clap), 4 its closed hat (else open), each with up to 3 recorded takes of it (an MPC program's round robins of the hit's dynamic, `take_of` in the manifest), a random one on each trigger, the way a round-robin kit plays; a hit without takes plays alone. A cue set never holds another drum: a kit's claps, toms, perc and cymbals have their own gates in `F-Drum` |
  | 5+6 | 5 kick, 6 vox | 5 the kit's kick, then kicks of its family, each a cue set (the kit's plays; pick another on the module); 6 `VOX` |
  | 7+8 | 7 texture, 8 tonal | 7 `PADS` and `FX`, two pads to each FX file; 8 a `SYNTH`, `STABS` or `PIANO` one-shot tuned to C (playing within C2 to C5 first), chromatic quantize, low-pass filter; both go round their categories and families in turn, as 6 does |

  **One CV map**, so a CV input does the same whatever bank is loaded: CV 1 selects the
  slice (the cue set) on 1 and 2 (0 V the whole loop), and CV 4, the first input of an Axon
  expander, is the fill macro: bits, rate and decay on break channels 1 and 2, decay on the
  snare and hat channels. Rising CV crunches and shortens them, and an Axon-2's first knob does
  it by hand; the kick is left as it is. CV 2 and 3 are free for a jam's own assignments
  (`F-Drum` tunes its tom with CV 2). With no Axon, move the fill to CV 3 in a copy of the
  templates (below), in the shared `cv` and in `F-Drum`'s own. For per-hit variation on a kit
  without takes, patch a random S&H (Pam's outputs 7 and 8, say) into a free CV input and assign
  it to pitch_shift or decay on channels 3 and 4 at a low depth, so each hit comes out a little
  different. The tonal filter and decay go well on the Axon-2's
  other knobs, CV 5 to 7, and are left unassigned. CV 4 to 7 as the Axon's inputs 1 to 4 is
  SquidManager's numbering, not yet checked on a module.
- **The bank sets**, at most 99 banks each:

  | Set | Banks | What it is |
  |---|---|---|
  | `F-Scene` | 16 (`banks`), named `S174 03` | complete scenes: every channel filled with parts that go together (two breaks of one tempo, one kit with its kick, a vox, a texture and a tonal one-shot), spread over three tempo bands (85-100, 118-140, 160-175, the template's `bands`), each band in turn; within a band, breaks you rated Keep or Favorite come first, then the master's order |
  | `F-Brk` | one per two breaks, named `B124 03` | breaks from 80 to 152 BPM (its `bands`), two of one tempo and length a bank on channels 1-2, in tempo order; past 99 banks each tempo keeps banks in proportion to the loops it has, the ones with a break rated Keep first, then its families in turn, and the render says how many didn't fit; a tempo's odd break shares a bank with another tempo's within 3% and of its length, else goes alone |
  | `F-DnB` | the same, named `D174 03` | breaks from 153 to 185 BPM, the same way |
  | `F-Drum` | one per kit, named for it: `909 07` | a full kit, one drum per gate, each with its takes: 1 clap, 2 tom, 3 snare, 4 closed hat (choking the open hat on 6), 5 kick, 6 open hat, 7 crash or ride, 8 perc. 3, 4 and 5 match the scenes, so a gate means the same in every bank. Its own CV map: CV 4 decay on 1-4 and 6, CV 2 the tom's speed. The kits filling the most gates come first; a kit without a snare of its own is skipped, and a gate its kit has nothing for is empty (the render says how often) |
  | `F-Wave` | one per 3 wavetables, named `WAVE 01` | 6, 7 and 8 each a wavetable: a WAVES folder's cycles (a table's frames in order, or loose single cycles dark to bright) as 64 cycles of 337 samples (C3 at 0 V), one cue set each, chromatic, level 20. 6 and 7 play a note while the gate is high, the cue set chosen as it starts; 8 runs free (it E-Triggers itself at each cycle's end, ALM's own recipe), so CV 1 sweeps it while it plays |
  | `F-Chop` | one per vocal phrase or pack, named `CHOP 01` | 6 twelve VOX one-shots of one family, a random one each trigger (on the drum bus); 7 a VOX loop cut at its onsets, CV 1 picking the word and the gate how much of it plays (held, it loops); 8 a VOX note tuned to C, chromatic |
  | `F-Rise` | one per riser, named `RISE 01` | 7 a riser whose end E-Triggers 8, eight impacts of one family (a random one), so the drop always lands; CV 1 picks the whole riser or its last half, quarter or 8th, every one ending on the drop. 5 plays 6's crash reversed and fires it at its end |
  | `F-Rec` | one, named `REC 01` | empty channels set up to record into: 1 a buffer to resample a break into, 7 a looper (held, its gate loops the take), 8 a takes channel (record with Extend: each take is a cue set, CV 1 picks it, chromatic). Record mode, the record lock and monitoring are set on the module |
  | `F-Tone` | one per tonal one-shot, vox or texture | vox on 6, texture on 7, tonal on 8, each going round its families; the render says how many of each didn't fit |
  | `F-Keys` | one per keys, pad or synth one-shot, named `KEYS 01` | 6 a `PIANO` one-shot, 7 a `PADS` one-shot that loops while its gate is high, 8 a `SYNTH` one-shot (low-pass), each tuned to C and chromatic, so V/Oct plays them in key |

  The sampler bins (`F-Wave`, `F-Chop`, `F-Rise`, `F-Rec`) sit on fixed channels: load a whole
  bank, or LOAD 1 a channel into the same channel of another bank, since its e_trig, choke and
  CV name channels by number. CV 1 picks the cue set in all of them, as it does on breaks. The
  role with the most material makes a bin's banks, and one with less goes round again (the
  impacts beside every riser, the shouts beside every phrase). A wavetable whose frames each
  hold 2 or more periods (some FM tables are cut so) plays at one cycle a frame, in tune.
  The kits are the `00_KITS` kits, then the kits the build's kit plan makes past its count
  from packs with a kick, a snare and a closed and an open hat (they play at their pack's
  level), up to 99, leaving out a kit whose files are mostly an earlier kit's.
  A new scene takes the kit the fewest new scenes have, one whose packs' loops sit in its
  tempo band first (else the band its name gives in the template's `kit_tempos`).
  Pool family folders and file names are lower case (`paths.lowercase_names`): the Pool lists
  a folder alphabetically, and where case puts a name is unknown.

  A parts bin's channel sits at its layout channel, so LOAD 1 of a channel from `F-Drum`
  (3 to 5), `F-Brk`, `F-DnB` or `F-Tone` drops it into the same slot of a scene with the same
  settings and CV. A bank channel's file name starts with its role's letter and its channel
  (`B1`, `S3`, `K5`, `T8`), then the Pool file's name, so the 8 characters the Squid shows tell
  the channels apart and give 6 to what each holds; the bank's name carries its tempo or kit.
  Every bank fills all 8 channels: a channel the set doesn't use, or the master has nothing
  for (the render says so), is an empty `Bank N/chan-00N.wav` with no numbered folder, the way
  the module's own saves hold an empty channel, so loading the bank clears what the last bank
  left there. Tuned means the build knows the pitch and played it at C. Names are plain ASCII
  (`Café` is `Cafe`), as the Squid's screen is.
- **Saving into your own set.** A bank you save on the module, in any set, is yours from then
  on: a sync keeps it whole. To build up a set of your own, make a `Set <name>` folder on the
  stick (one with a name that doesn't start with `F-`) and save banks into it on the module:
  load a scene, swap channels in with LOAD 1 from the parts bins, then SAVE.
- **The scenes lock.** A release render records each scene bank's picks, channel by channel,
  in `squid_salmple.scenes.json` beside the device path locks (the `publish` folder's
  `devices`), and the next release starts from it: a scene keeps its bank number and its
  picks while they're in the master; a channel whose file left is refilled from the same role
  (a break from the same tempo band), the others left alone; one nothing can refill is empty,
  with a WARNING; new material only adds scenes after the locked ones, up to `banks`. The lock
  is saved with the render, once it's in place, as a device lock is. A render of the master
  (no `--release`) reads it and never writes it, and `fourier render squid_salmple --release
  vN --dry-run` says how many scenes it would keep, refill and add. The parts bins aren't
  locked and may change between releases.
- **The templates file** is yours, `~/.config/fourier/squid_templates.yaml`, when it's there,
  else the package's (`config/squid_templates.yaml`). Like device profiles, a
  `squid_templates.yaml` in a `$FOURIER_DEVICES` folder comes first, and
  `FOURIER_DEVICES=none` uses the package's. `fourier devices show squid_salmple` and each
  render name the file in use. Its `layout` and `cv` hold the layout and the CV map, and each
  set names the layout channels it fills. Each channel starts from the Squid's defaults at the
  speed the module saves (32750), and the layout sets only what it lists. To change them, copy
  the package's file to `~/.config/fourier/squid_templates.yaml` and edit the copy; the next
  render writes it. Three roles are there for a layout of your own: `shadow` (the bank's first
  break again, short random pieces of it with `cue_random`), `shots` (vocal one-shots and
  impacts, a cue set each) and `atmos` (pads and FX with no note in
  their name or tuning). A mistake in the file
  stops the render with one line naming the file and the set, or the line of a YAML error.
- **A set of your own scenes.** A template with `list: <file>`, in place of `bank` and `scenes`,
  writes the scenes in that file, which sits beside the templates file. Fourier picks nothing for
  it: bank 1 is the first scene, and so on, up to 99.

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

### Your own device

Copy `generic_sd_card.yaml` (the file `fourier devices show generic_sd_card` prints, or
[on GitHub](https://github.com/bvk7787/fourier-samples/tree/main/config/devices)) to
`~/.config/fourier/devices/<id>.yaml`, change its `id` and `name`, and set what the device plays
and its limits, each marked `status: unverified` until you cite the manual. Then:

```bash
fourier devices show my_sampler     # each value and where it comes from
fourier render my_sampler
```

Add it to `devices` in `fourier.toml` so builds size names for it. Your profiles survive an
update. [device-profiles.md](device-profiles.md) covers the fields and what a render does with
each.

## Listening and rating

Rate a file from 4 to 1 and every later build follows:

| Rating | Meaning | What builds do |
|--------|---------|----------------|
| **4** (keep) | I'd reach for this | always include it |
| **3** (good) | happy to have it | take it ahead of similar unrated sounds |
| **2** (fine) | nothing special | take it only where there's room |
| **1** (drop) | wrong or broken | leave it out |

A **Misfiled** moves to the category you name. A 3 or a 2 only orders the sounds that would share a
folder: it doesn't pass a quality check or change a category. Once you've rated about 60 drum
loops, some liked and some not, the tempos, packs and makers you like get more of the room. Every way of rating writes
`~/.fourier/ratings.json`, or the answer log below in a home that has one.

From the command line:

```bash
fourier review rate "Kick 01" 4                          # a name, a library path or KICKS/family/file.wav
fourier review rate "Loop 07" 3 --note "ghost notes, a bit bright"
fourier review rate "Snare Tight 03" misfiled --to CLAPS
fourier review rate "Pad C3" drop --set                  # every note of the instrument
fourier review rate "Acme/Breaks/Loop 07.wav" keep --to DRUMLOOPS     # a file the master doesn't hold
fourier review rate "Kick 01" clear
fourier review import ratings.csv                        # columns: path (or name), rating, category, scope, notes
fourier review import heard.csv --teach                   # builds learn your taste from them, and none is kept in or left out
fourier review unpin                                      # the ratings you already gave only teach too
fourier review hold grooves.txt                           # keep these picks when new packs arrive, unrated
fourier review queue                                     # the files whose rating teaches most, in <master>/_REVIEW
fourier review score                                     # a build against your ratings
fourier review log                                       # take in new answers, and say which can't be used
```

A rating covers its file's byte copies and editions (a `.wav` and its `.aif`, a pack shipped
twice) and follows the file by content through a renamed folder. A drop covers one note of a
multisample set unless `--set`. A file the master doesn't hold can be rated too, once it's scanned
(`fourier tools scan`): a Keep joins the next build in the category the last one filed it under, or
the one `--to` (in a CSV, `category`) names, and a Drop stays out. `review import` reads UTF-8 CSV
(Excel's "CSV UTF-8") and lists the rows it couldn't match.

With Ableton Live you can tag files in its browser instead (`Fourier|Keep`, `Fourier|Drop`,
`Fourier|Misfiled`, `Fourier|Move-CLAPS`). `fourier review ratings` and every build harvest the
tags. Live has no tag for a 3 or a 2: rating a file one takes its Fourier tag off, and tagging it or
making it a Favorite in Live later wins. Taking a tag off in Live leaves the rating; `fourier review rate
"<name>" clear` removes both.

`~/.fourier/answers/log.jsonl` is one record of every answer: ratings, misfiles, holds and undos, one line
each, only ever added to. In a home that has it, it's the only record: a build and every command that reads
your ratings first take in what the listening apps have written, work the ratings out from the log
(`answers/ratings.json`) and name any answer they can't use. `review rate`, `import`, `hold` and `unpin` add
lines. Live's tags no longer count there, and the old `ratings.json` isn't read. `fourier review log` does the
same by itself and names each new answer.

- Your latest answer to a sound counts, whichever list or category it came from. The order of the lines
  decides, and a time is only information. Identical files are one sound: when one goes, its answers stay with
  the other.
- A sound you called misfiled stays out of that category whatever you say of it elsewhere later, until an
  answer puts it back there.
- An answer counts for the audio you heard. If the file was renamed before the answer came in, the answer
  follows it; if other audio has taken its place, the answer waits and the command asks you to rate it again.
- Damage never stops an answer from being saved. The command names a damaged line and its sound, and lines
  lost from the end: the log's length and checksum are also kept in `~/.config/fourier`. The backup is a copy
  of the log in git. `--restore FILE` puts one back, keeps what only the log has, and names what neither has.
- It stops when the library isn't there or more than 5 rated files are missing; `--deleted` says you deleted
  them. A rated file whose contents changed keeps its rating and is named, so you can listen again.

## Settings

Your settings are plain lines in `fourier.toml`; `fourier config edit` opens it. A config that
`--config` names and isn't there yet comes from `fourier --config <path> setup`.
`fourier config show` prints what the config and your overlay set, with the file that set each,
and `fourier config explain <name>` says what one does (`--detail`: a knob's exact rule, or a
library rule's default, its value now and where that's set). Any other
name stops with one line naming it. A retired setting set to what builds do anyway
(`retune = "detect"`, `preset = "breaks-acid"`) loads with one line saying to delete it; set to
anything else, it stops, since the build would differ from what it asks for.

### The style

Fourier builds one style: breaks, jungle, drum and bass and acid first, house and techno after.
Drum loops get the biggest budget, in 5-BPM folders from 85 to 180 BPM, then synths and basses.
Trap, dubstep and future bass folders stay out of the drum loops. Melodic one-shots are tuned to
C. Loops get up to 3 dB of limiting. Kicks, subs and near-mono files are made mono. Names are
tidied, and every build makes `00_KITS`. None of that is a setting.

### Knobs

```toml
devices = ["digitakt_2", "m8_tracker"]      # what you build for; names fit the strictest one
categories = { WAVES = "off", VOX = 1.5 }   # off, on, or a budget weight
tempo = "85-180"                            # where the 5-BPM loop folders lie, and where loops fold
size = "library"                            # the default: the budgets, scaled down for a small library
vendors = "auto"                            # how a library's layout names its vendors; or "first-folder"
sources = { home = { "Acme Pads" = "PADS" }, favor = ["Acme"] }   # a pack's one home; a nudge (melodic categories)
```

- **`size`**: `"library"` (the default) shrinks the master in proportion for a small library;
  `"fixed"` builds the full budgets whatever the library's size; `"auto"` fits half the smallest
  device's storage; `"4GB"` fits a card. Setup's starter is `"1GB"` and standard `"3GB"`.
- **`tempo`**: where the drum-loop tempo folders lie, and where a detected tempo folds by
  octaves (the range's top octave), since a detector can read half or double: with `85-180`, a
  break Sononym hears at 86 is filed at 172. A tempo the file, its folder ("86bpm") or
  the pack's REX2 file of the same loop states is filed as stated. A fold never takes a loop out of a narrower range.
- **`vendors`**: no vendor may supply more than 40% of a category. With `"auto"`, vendor or pack
  folders give the first folder, an umbrella folder of packs (`Downloads/`) the one below it, and
  folders by sound type or a flat folder no vendor at all. `fourier doctor` prints the layout.

### Your packs

Fourier reads every folder in `library`; to use only some packs, list just those. Sononym
classifies each file by its sound, so names don't matter much. Words in names and folders
(`kick`, `BD`, `HiHat58`, `pad`, ...) stand in for Live's tags when Live isn't there.

Rules for your own packs, and categories only your library needs, go in a private overlay that
fourier.toml names (`overlay = "my-library.yaml"`, read from fourier.toml's folder). Its
`advanced:` table sets library rules, which ship empty; `fourier config explain` lists them, and
`fourier config explain <rule>` says what one does:

```yaml
# my-library.yaml
advanced:
  PIANO_PACKS: "^(Acme Grand|Qxvwz Uprights)$"   # packs whose files go to PIANO, and only there
  FAVORED_SOURCES: "Acme Synths"                 # a nudge toward these sources in the melodic categories (matched on the path)
  NAME_BOILERPLATE:                              # cut from file names; the list replaces the default
    - '[ _-]*sample[ _-]?pack(?=[ _-]|$)'
```

A whole new category goes in the same file: see
[Adding a category](curation.md#adding-a-category).

### Configuration

`fourier setup` writes the config Fourier reads: `--config`, then `$FOURIER_CONFIG`, then a
`fourier.toml` in the current folder, else `~/.config/fourier/fourier.toml`. Run again on an
existing config (`--force` skips the question), it saves the old file as `fourier.toml.bak`
(or `.bak.2` and on, beside an earlier one), writes your new answers and keeps everything else
in it, `[output]` included. With `--yes`, a `--size` you leave out keeps the old size; the old
Sononym database stays only when none is given or found in the library folders you answer.

```toml
library = ["~/Samples", "/Volumes/Archive/Drums"]   # your sample folders; a bare name ("Samples") matches it on any drive
sononym_db = "~/Samples/sononym.db"                  # setup writes it
devices = ["digitakt_2"]
[output]
master = "~/Music/FourierCurated"                    # the default; renders and publish are set the same way, each a whole path or ~/
```

Keep the master on the computer's own disk (APFS, or a Linux filesystem), never on a FAT or exFAT
stick: a build there can lose a file whose name changes only in case or accents.

**A second library or set**: `fourier --config ~/house.toml setup` writes a second config. Give
it its own `[output]` folders so it gets its own master, renders and releases, and use it as
`fourier --config ~/house.toml build`. Give it its own home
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
  to keep (`fourier review hold`), hold
  their places while they pass every rule, and the new picks spread around them.
- `FOURIER_NO_AUDIO_CACHE=1`, `FOURIER_NO_RENDER_CACHE=1`: build or render without the caches.
- `FOURIER_RENDER_CACHE`, `FOURIER_STAGING_DIR`: the render cache and the release staging folder.
- `FOURIER_MANUALS_DIR`: the manual PDFs the device-citation tests check quotes against.

Fourier sets `FOURIER_RESOLVED_CONFIG` and `FOURIER_VERBOSE` (`fourier -v`) for its own worker
processes.

**A cloud-synced library** works best kept downloaded. Otherwise setup and doctor count the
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
  verify's result and where the full log is (`fourier open logs`; `--verbose` prints it all).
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
- **"No Sononym database".** Check that Sononym has finished analyzing, then run `fourier setup`
  again, which finds `sononym.db` in a library folder or asks you to drag it in, or set
  `sononym_db` with `fourier config edit`.
- **"The details, for a bug report: <file>"**: attach that file to an issue. `fourier -v
  <command>` shows it on screen.

Ask in [Discussions](https://github.com/bvk7787/fourier-samples/discussions) with `fourier
doctor`'s output, or open an issue with the build log.

### Common fixes

| What you see | Why, and what to do |
|--------------|---------------------|
| A sample is in the wrong place | `fourier why "<part of its name>"` says which rule put it there. Rate it Misfiled and the next build moves it. |
| My loops are in the wrong tempo folder | A loop's tempo comes from its name or a folder that states one, then Sononym, then Fourier's own reading, folded into your `tempo` range. Set `tempo` to the range you play. |
| My 8-bar loops are missing | Drum loops are at most 16 s (8 bars at 120 BPM). |
| My lo-fi or trap loops are missing | Drums under a chord read as tonal ("too harmonic"), and trap, dubstep and future bass folders stay out of the drum loops by design. |
| My bass is called C but was an F | Tonal one-shots are tuned to C and renamed for the note they now play. |
| Some files are in no category | `fourier why "<file>"` names the gate, the budget or the copy that kept it out. |
| A file is "too quiet" | It's near-silent once trimmed, or a soft velocity layer of a louder take. |
| The set is too big for my card | `size = "1GB"` (or the card's size). `fourier build --dry-run` shows the size per category first. |
| Builds are slow | `fourier build -j 4` builds categories in parallel. The first build's analysis is the long part, and it runs once. |
| One pack fills a whole category | With `vendors = "first-folder"`, a library sorted by sound type has one "vendor" per type folder. Use `vendors = "auto"`. |
| A render cut my folder names | The device isn't in `devices`, so the master's names weren't sized for it. Add it and build again. |
