# Fourier Samples curation reference

The rules `fourier build` follows, from the analyzed library to the master, its device renders
and releases. Users start with the [README](../README.md); the reasons behind the rules are in
[design-history.md](design-history.md#curation-decisions).

Each rule's exceptions live in the code and its tests; `fourier why <name>` shows which rule
applied to a file. Settings are in `src/fourier/packs/curate_config.py` (`fourier config explain
<setting>` says what one resolved to), the pipeline in `curate.py` and its neighbors. Where this
page and the code disagree, the code wins. Numbers are the code's defaults, preset `balanced`'s;
`breaks-acid`, the style the goldens build, differs in its budgets, its 85-180 BPM `tempo`, the
drum loops' style exclusions and having no surplus round.

**Sections:** [1 The master](#1-the-master) · [2 Classifiers](#2-classifiers-and-providers) ·
[3 Build pipeline](#3-build-pipeline) · [4 Categories](#4-category-rules) ·
[5 Naming](#5-naming) · [6 Export DSP](#6-export-dsp-chain) · [7 Ratings](#7-ratings) ·
[8 Renders](#8-device-renders) · [9 Sets](#9-derived-sets) ·
[10 Build safety](#10-build-safety-and-history) · [11 Additive builds](#11-additive-builds) ·
[12 Verify](#12-verify) · [13 Limitations](#13-known-limitations)

## 1. The master

The master is a local folder: `[output] master` in `fourier.toml`, or `$FOURIER_CURATED_DIR`,
which wins (default `~/Music/FourierCurated`). Keep it out of cloud-synced folders: a build
rewrites many files at once.

| Path | What |
|---|---|
| `<CATEGORY>/<family>/<file>.wav` | curated files, one folder level per family |
| `<CATEGORY>/_manifest.json` | per folder: sources, CLAP phrase, band, traits, tempo, base note, pool size |
| `KITS/`, `SLICE/` | derived sets (section 9) |
| `manifest.json` | the build manifest (below) |
| `loops.csv`, `phrases.csv` | every drum loop (tempo, bars, swing, slice readiness) and phrase (tempo, the key its pack states) |
| `CHANGELOG.md` | what changed since the previous archived build, with counts per reason |
| `_REVIEW/` | the review queue (hard links; never published or rendered) |

### 1.1 Categories, in play order

Renders number the category folders in this order (`CATEGORY_ORDER`); the master keeps plain
names. Derived sets render as `00_KITS` and `00_SLICE`.

| # | Category | Kind | Holds |
|---|---|---|---|
| 01 | KICKS | oneshot | kicks |
| 02 | SNARES | oneshot | snares, rims, rimshots |
| 03 | CLAPS | oneshot | claps, snaps |
| 04 | HATS | oneshot | hats, shakers, tambourines; bands closed / open |
| 05 | CYMBALS | oneshot | bands ride / crash / cymbal |
| 06 | TOMS | oneshot | toms |
| 07 | PERC | oneshot | hand and metal percussion |
| 08 | DRUMLOOPS | loop | breaks and drum loops; bands classic / full / tops |
| 09 | PHRASES | loop | musical loops: basslines, chords, leads, live instruments |
| 10 | SUB | oneshot | bass one-shots |
| 11 | SYNTH | oneshot | leads, synth keys, synth bells and mallets |
| 12 | STABS | oneshot | named stabs and chord stabs only |
| 13 | PADS | oneshot | pads, textures |
| 14 | PIANO | instrument | piano, e-piano, clav, organ; bands note / chord |
| 15 | ACOUSTIC | instrument | acoustic instruments; bands string / wind / plucked / mallet |
| 16 | WAVES | waves | single cycles and wavetable frames; bands cycle / table |
| 17 | FX | oneshot | transitions, impacts, noise, foley, scratches; 10 bands |
| 18 | BLIPS | oneshot | blips, zaps, bleeps |
| 19 | VOX | oneshot | vocal shots (choirs capped) |

Categories an overlay adds are numbered from 20 in the order it adds them, so adding or removing
one never renumbers another's device folder ([Adding a category](#adding-a-category)).

No category takes reverb impulse responses, preset and kit previews, or wavetables longer than
`WAVE_MAX_DUR` (1 s), Keeps included. Retired names (BELLS, ORCHESTRAL, MALLETS, SCRATCHES) map
to their new homes through `RENAMED_CATEGORIES`, so old ratings still land.

`manifest.json` records what the build read (`seed`, `git_sha`, `config_hash`, `code_hash`,
`clap_model`) and each category's budget and entries (`family`, `out`, `src` relative to its
library folder, `out_md5`, band, labels, loop tempo, DSP fields). Readers go through
`packs/manifests.py`.

## 2. Classifiers and providers

A build reads labels through providers (`src/fourier/metadata/providers.py`). Sononym is
required and Ableton Live is optional; `fourier.toml` can name the providers, and the list
must include sononym (`providers = ["sononym"]` leaves Live's tags out). CLAP embeds each
file's first 10 seconds.

### 2.1 Classifier and tags

- **Classifier**: Sononym's class and category when the library has its data. Otherwise the
  `path` provider reads generic words in names (`config/providers/path.yaml`) and the `audio`
  provider calls one-shot or loop from Fourier's own measurements.
- **Folder walk**: without Sononym (or with `fourier tools scan --walk`) the scan walks the
  library folders; a file the last walk didn't find is marked missing and is no candidate.
- **Live's tags**: each auto-tag votes for its category (`ABLETON_TAG_CATEGORY`: Kick for KICKS,
  Pad for PADS, Drum Loop for DRUMLOOPS) as the classifier's equal. Without Live, words in the
  name and folder stand in (`NAME_TAGS`).
- **Path words**: names split on separators, digits and camelCase; `path.yaml` knows common
  abbreviations (BD, SD, CH, OH), and the `words` knob adds yours (`words = { KICKS = ["bombo"] }`).

### 2.2 Routing without Sononym

- **Drum loops need drums**: a loop votes DRUMLOOPS only with a drum tag, a drum word in its
  path, or percussive audio (harmonicity at most DRUMLOOPS' `har_max`).
- **Held sounds are one-shots**: mostly harmonic with slow onsets (`SUSTAINED_HPR` 0.8,
  `SUSTAINED_MAX_HZ` 2 a second), however long.
- **Sound model** (2.3): a sample no name rule recognized goes to its category at
  `SOUND_MODEL_MIN` (0.70) or more, and one only a pack name or weak word describes at
  `SOUND_MODEL_OVERRIDE_MIN` (0.90). It places only one-shot categories and DRUMLOOPS.
- **CLAP fallback**: what's left goes to the category whose CLAP prompts it sits closest to, when
  it clears that gate (`CLAP_FALLBACK_MIN` 0.30) by `CLAP_FALLBACK_MARGIN` (0.02).
- **Re-homing by sound**: a "phrase" that sounds like drums moves to DRUMLOOPS, and the reverse,
  when CLAP is clear by `CLAP_REHOME_MARGIN` (0.10).
- **Unrecognized**: the rest stay out; `fourier why --unrecognized` lists them. Add your word
  with `words`, or send a pack with `sources = { home = { "Acme Pads" = "PADS" } }`.

### 2.3 The sound model

A small classifier trained on your library (`src/fourier/metadata/sound.py`, `train.py`) over
CLAP embeddings and Fourier's own measurements. It gives each sample a category and one-shot or
loop, with probabilities.

- It learns from pack makers' file and folder names and your ratings, never from Sononym's or
  Live's data (`sound.FORBIDDEN`, `tests/test_sound_model.py`).
- Without Sononym it trains on the first build once names label `SOUND_TRAIN_MIN_LABELS` (1,000)
  samples across `SOUND_TRAIN_MIN_PACKS` (8) packs, and retrains after 25% growth. It's kept only
  if it agrees with the names on held-out packs `SOUND_KEEP_MIN_ACCURACY` (80%) of the time.
- Weights go to `<home>/sound_model.npz` and never ship. `fourier tools train` trains now;
  `SOUND_TRAIN = false` (`fourier setup --no-sound-model`) or `$FOURIER_SOUND_MODEL=off` stops it.
- With Sononym it routes nothing, and `fourier why` shows its call as a report. It never places
  the instrument, waves, stabs or phrases categories, where it's weakest.

### 2.4 Sources and resolution

Every stored value has one source (`src/fourier/db/models.py`): `sononym`, `fourier:audio`
(Fourier's own analysis), `fourier:name` (the path provider), `fourier:sound`, or `acid` /
`chunk` (a WAV's own chunks). The resolver (`src/fourier/metadata/resolve.py`) picks each value
and records its source:

- **Loop tempo**: the filename's when the length agrees, else the classifier's, else Fourier's
  own ([Drum-loop tempo](#drum-loop-tempo)).
- **One-shot or loop**: Sononym's class, else the path provider's, else the audio's.
- **Root**: Sononym's base note when it's sure, else the WAV's root chunk ([Retune](#retune)).

`fourier tools db-stats --disagreements` lists where Sononym and Fourier's own analysis differ.

## 3. Build pipeline

Homes are computed once (`compute_homes`, 3.1). Then per category: fetch its rows
(`_fetch_rows`), select (`_select_records`, 3.2), cluster (PCA, then KMeans per band; clusters
closer than `MERGE_COS` 0.80 merge), shape folders (3.3), allocate and pick (3.4), name (section
5) and export (section 6). Builds are deterministic on one machine, and `--jobs N` builds
categories in parallel, each matching a serial build.

### 3.1 Homes and routing precedence

First match wins. `fourier why --rules` prints this list and `fourier why <name>` replays it for
one file (`packs/why.py`).

1. **drop**: rated Drop, out of every category.
2. **pin**: rated Keep in a category, or Move-`<CAT>`, goes there whatever follows.
3. **mirror**: a copy in a mirror folder (`MIRROR_ROOT_RE`) is left out; the original counts.
4. **ir_preview**: impulse responses, previews and long wavetables are left out.
5. **pack_home**: a pack sent to one category (`PACK_HOME`, the `sources.home` knob).
6. **inst_pack**: an instrument-routed pack (`INST_ROUTED_PACKS`) goes to its instrument category.
7. **phrase**: a producer-marked musical phrase in whole bars goes to PHRASES.
8. **acoustic**: an acoustic instrument by tag, name or orchestra folder goes to ACOUSTIC.
9. **organ**: a named organ one-shot goes to PIANO.
10. **override**: a `NAME_OVERRIDES` word (kalimba, cowbell) sends a file to its category.
11. **sound**: the sound model's confident call, without Sononym (2.2).
12. **keys**: keys (by name, or CLAP's piano anchor) never go to SYNTH, SUB, FX, STABS or drums.
13. **scratch**: FX takes a named scratch.
14. **fx_transition**: FX takes a named riser, downlifter or sweep.
15. **drum_name**: named as exactly one kind of drum (`DRUM_NAME_RULES`) goes to that drum.
16. **drum_folder**: an unnamed hit in a drum-hit folder that a classifier files with a drum.
17. **perc_source**: PERC takes a SYNTH candidate from a percussion folder or pack.
18. **stab**: a short stab- or chord-named one-shot goes to STABS.
19. **misfiled**: never the category it was rated Misfiled in.
20. **reserved**: a `NAME_RESERVED` word keeps a file to one category.
21. **votes**: the classifier and Live's tags vote; most votes wins, the closest CLAP anchor
    breaks ties.
22. **clap**: without Sononym, nothing above matched: the CLAP fallback (2.2).

Before the votes, Live's tag family (drum, tonal, vocal, fx) vetoes a candidate from another
family, and a category's `noise` filename filter vetoes its own. Byte-identical copies share one
home.

### 3.2 Selection gates

`_select_records` checks each candidate in this order; the first gate it fails drops it.

1. The category's `noise` filter, mirror copies and `path_exclude` (for DRUMLOOPS,
   `DRUMLOOP_STYLE_EXCLUDE`; `breaks-acid` adds dubstep, trap and future bass folders).
2. A soft velocity layer: peak under -19 dBFS while a sibling peaks 6 dB louder.
3. Impulse responses, previews, long wavetables, clipped sources, files over 60 s, and Drops.
4. Files already in the base release (additive builds).
5. Rated Misfiled here, name-reserved elsewhere, or a phrase outside PHRASES (and vice versa).
6. **Keep, Move or name override**: taken, skipping the gates below. An override is still held
   to WAVES, the length cap and the silence rule.
7. Home filter: the sample's home must be this category.
8. Pitch window (`NOTE_WINDOW`): SUB C0-E4, SYNTH and STABS C1-C7, PADS C1-A6, VOX C2-C7, PIANO
   A0-E7, ACOUSTIC C1-E7.
9. Mislabeled loops: KICKS, SNARES, HATS and CLAPS drop a file Live tags as a loop or with 7+
   onsets at a reliable tempo; TOMS, PERC and CYMBALS need both.
10. Sample chains: several sounds laid end to end, or a slice-grid folder in a loop category.
11. DRUMLOOPS needs drum evidence; demo folders (`DEMO_PATH`) are out; waves only in WAVES.
12. A file over 4 s from a loop folder is out of SUB, SYNTH, PADS, STABS and VOX.
13. Length caps (`DUR_CAP`, section 4); a tempo in the name keeps a file out of the one-shot
    categories but FX; key and pedal noises are out of the tonal categories.
14. Instrument categories: single-note and chord tests, `dur_max`, pack and name exclusions.
15. `exclude_phrases`: a category an added category carves from leaves out its sounds.
16. CLAP gate (DRUMLOOPS, PHRASES, and any category with `anti` prompts): closer to its prompts
    than its anti-prompts and at least `break_min`, in its duration window, harmonicity at most
    `har_max`, a tempo in range.
17. Dedup by byte hash, then by pack, name stem and duration.

When gate 16 would leave a category under its folder minimum, the best loops that failed only
it come back up to the minimum (`_readmit_gated`). Then the pool caps, each keeping a CLAP-spread
subset:

| Cap | Rule |
|---|---|
| Name override | each `NAME_OVERRIDES` rule at most 10% of the pool (`OVERRIDE_MAX_SHARE`) |
| VOX choirs | at most 25% of the VOX budget (`VOX_CHOIR_SHARE`) |
| PHRASES folder | at most 30 candidates from one source folder (`dir_cap`) |
| Instrument packs | in PIANO and ACOUSTIC, each pack at most 20% (`INSTRUMENT_PACK_MAX_SHARE`) |
| Vendor | one vendor at most 40% (`VENDOR_MAX_SHARE`, the `sources.vendor_max` knob) |
| Near-duplicates | CLAP cosine over 0.985 (`NEAR_DUP_COS`), the better one kept |
| Routed rows | rows routed in from another bucket at most 35% (`ROUTED_MAX_SHARE`) |

No cap or prune takes a category below its folder minimum; a category whose pool still ends
under it is left empty, and the build says what each step took. Every rule that leaves a file
out writes its reason to the why log (`$FOURIER_HOME/why/`, `packs/why_log.py`).

#### Vendor cap

The vendor comes from `packs/vendors.py`. With `vendors = "auto"` (the default) each library
folder's layout decides: vendor/pack folders give the top folder, an umbrella of packs the one
below, sound-type or flat folders none. `"first-folder"` always takes the top folder. A pool
from fewer than three vendors isn't capped.

#### Identity

`packs/identity.py` says what counts as the same sound. A **recording** is the same audio (byte
hash, or cross-correlation of 0.99 or more, `COPY_XCORR`). An **edition** is one recording
released twice, told by names within a pack. A **set** is one instrument in one folder whose
names differ only by note, velocity or round robin. A **series** is a numbered batch of
different sounds ("Hit 01" to "Hit 24") and never a set.

#### Near-duplicate prune

The CLAP prune skips WAVES, never pairs loops more than `SAME_TEMPO_BPM` (2 BPM) apart, and in
PIANO and ACOUSTIC removes only true copies. After the picks, one recording picked twice stays
once (`_drop_copies`, the Keep or the longer sound), across categories too (`_cross_copies`,
`_dup_winner`: the earlier category in play order unless a Keep or its name says otherwise).
Copies that leave aren't refilled.

### 3.3 Families, bands and folder shaping

A category gets at most `FOLDER_MAX` (12) folders (DRUMLOOPS 32) of 15 to 120 files
(`FOLDER_MIN_FILES`, `MAX_PER_FAMILY`; tempo-banded folders from 6), and a small one about one
folder per 45 files (`FOLDER_TARGET_FILES`). Cluster counts per category live in `CATEGORIES`.

- **Bands** cluster alone, so a folder never mixes bands; bands get folders by `band_share`.
- **Merges and splits**: a folder under 15 files merges into its nearest same-band folder; one
  filled to 120 from a pool of 240 or more splits in two while there's room.
- **Sibling cap**: at most 3 files of one set per folder (FX 2, `SIBLING_CAP_BY_CAT`), C notes
  first, spread across MIDI 24-96; round-robin twins count once.
- **One note per C**: two notes of a set that retune onto one C are one sound; the smaller
  shift stays.
- **Sets kept together** in one folder, outside `SET_TOGETHER_SKIP` (DRUMLOOPS, PHRASES, PIANO,
  ACOUSTIC, WAVES).

### 3.4 Budgets and allocation

`BUDGETS` (`balanced`): KICKS 660, SNARES 600, CLAPS 360, HATS 600, CYMBALS 300, TOMS 340, PERC
600, DRUMLOOPS 1140, PHRASES 720, SUB 630, SYNTH 800, STABS 390, PADS 720, PIANO 455, ACOUSTIC
455, WAVES 350, FX 660, BLIPS 270, VOX 488. `breaks-acid` raises DRUMLOOPS to 1900, SYNTH to 1000,
SUB to 900, KICKS to 825 and SNARES and HATS to 750, and lowers PHRASES and PADS to 600, VOX to
375, PIANO and ACOUSTIC to 350, STABS to 325 and BLIPS to 225. The other genre presets weight
`breaks-acid`'s budgets.

`categories` weights or switches off a category (`categories = { BLIPS = "off", PADS = 1.5 }`),
`files = N` sets the total, and `size = "4GB"` fits a card. `size = "auto"` (`balanced`'s) fits
half the smallest device's storage and moves what a short pool can't fill to the categories that
filled theirs (`POOL_SURPLUS`).

`_allocate_budget` spreads the budget over folders by cluster size. Each folder picks the file
nearest each sub-cluster's center, nudged by votes, quality (`QUAL_WEIGHT`) and favored sources
(`sources.favor`), with pins first. **Stable picks**: files the latest archived build kept stay
while still in the pool, and folders start from the previous build's, so a rule change moves
only the files it touches (`FOURIER_NO_STICKY=1` builds fresh).

### 3.5 Library scale

`scale = "library"` (the default, `LIBRARY_SCALE`) sizes the master to the library
(`packs/scale.py`):

    f = min(1, samples / (LIBRARY_PER_MASTER x budgets' total))

`samples` counts samples with a CLAP embedding; `LIBRARY_PER_MASTER` is 8. Below f = 1, a
category with a usable pool of n gets the scaled budget or `keep(n)` (every file up to
`SCALED_KEEP_ALL`, 24, plus one in 8 beyond), whichever is larger. `SCALED_MIN_FILES` (2) files
build a category, folders hold about `SCALED_FOLDER_FILES` (24) files and at least 3, and there's
no surplus round. `files = N` or `scale = "off"` turns scaling off; additive builds never scale.

## 4. Category rules

### DRUMLOOPS

- **Gate**: drum evidence, CLAP nearer its break-loop prompts (`BREAK_PHRASES`) than to their
  anti-prompts and at least `DRUMLOOP_BREAK_MIN` (0.30), and harmonicity at most
  `DRUMLOOP_HAR_MAX` (0.68; `hiphop-lofi` 0.78, `trap` and `ambient-cinematic` 0.75).
- **Length**: 1 s to `DRUMLOOP_DUR_MAX` (16 s; `hiphop-lofi` 28 s), with a whole-bar tempo.
- **Silence**: a loop more than 45% silence (`LOOP_SILENT_SHARE_MAX`) is left out, in PHRASES too.
- **Tempo bands** (`TEMPO_BANDS`): 5 BPM wide across the `tempo` range, coarse outside it, and
  wider for tops (`TOPS_TEMPO_BANDS`). A band under 40 candidates (`TEMPO_BAND_MIN`) merges into
  its smaller neighbor, and a band gets one folder per 110 files.
- **Folder names** lead with the tempo (`124bpm-...`), or a range (`090-095bpm-...`) when files
  differ by more than 2 BPM.

#### Drum-loop tempo

`_resolve_tempo` takes the first that fits:

1. A tempo in the filename ("92bpm") when the loop is then whole beats within 10 ms
   (`NAME_TEMPO_TOL_MS`), lead-in silence aside.
2. A tempo a parent folder states with "BPM", then a bare number in the name at whole bars.
3. A named tempo the length misses by up to 3%, snapped to the length.
4. Sononym's, then librosa's tempo, at x1, x2 or x0.5, at 1 to 16 bars, snapped.
5. A bare number snapped like (3).

Without Sononym a WAV's ACID chunk comes before the estimate, and the length at 1 to 16 bars is
the last resort (`bpm_src` "length"). A loop nothing gives a tempo is left out.

#### Tempo folding

Tempos fold by octaves into the top octave of the `tempo` range (`TEMPO_FOLD`: [90, 180) for
`balanced` and `breaks-acid`), so half- and double-time loops file at the tempo they'd play at.
A filename tempo never folds, except a half-time break from a jungle, dnb or break path
(`FOLD_ANYWAY_RE`) doubles. A slow loop from a hip-hop, downtempo or dub path (`NO_FOLD_RE`)
stays slow, a fold never leaves a narrow range (`house-techno` keeps a 174 at 174), and
`fold = "off"` folds nothing.

#### Drum-loop bands

`classic` holds loops named or foldered as classic breaks (`CLASSIC_BREAK_RE`,
`CLASSIC_BREAK_PATH_RE`, extended by an overlay) in one folder over every tempo, all kept.
`tops` holds hat, shaker, perc, conga and ride loops; `full` everything else.

### PHRASES

A phrase (`_is_phrase`) is a loop its producer marked (a tempo in the name, or a loop folder),
1-20 s, in whole bars, with no drum, FX or vocal word or tag. Its gate is CLAP only. Roles
(`_phrase_role`) take shares of the budget (`PHRASE_ROLE_SHARE`): `acid` 10% (303, TB-3 and an
overlay's `MACHINE_ALIASES`), `bass` 15%, `chords` 30%, `lead` 25%, `live` 20%. Tempo bands are
60-90, 90-120, 120-140 and 140-201 (`PHRASE_TEMPO_BANDS`), and folders read role then tempo
(`chords-120-135bpm-deep-house-chords`).

### FX

Ten bands by share (`FX_BAND_SHARE`): riser 15%, downlifter 6%, sweep 8%, impact 19%, noise
14%, synth 14%, foley 10%, ambience 5%, whoosh 5%, scratch 4%. Scratch, riser and downlifter
come from names, the rest from Sononym's label, then Live's tag; a pitched sound with no FX label
is `synth`, and anything left goes to the nearest band by CLAP. A short band spills its share.

### Other categories

| Category | Rule |
|---|---|
| HATS | `open` or `closed` by name, then folder, else open when it rings 0.35 s or longer (`HAT_OPEN_MIN_S`) |
| CYMBALS | `ride`, `crash` or `cymbal` by name, then Sononym's label, then Live's tag |
| STABS | only stab- or chord-named files (`STAB_NAME_RE`, `STAB_CHORD_NAME_RE`); vocal chords stay in VOX, keys chords in PIANO |
| PIANO | keys notes, chord stabs and named organs; at most 2 onsets and 30 s; bands `note` and `chord` |
| ACOUSTIC | acoustic instruments by Live's tag, name, orchestra folder or `ORCH_PACKS`; synth emulations out |
| WAVES | 256 samples to 1 s (`WAVE_MAX_DUR`) under a wavetable or single-cycle folder; never trimmed or pruned |
| VOX | choirs and synth voices (`VOX_CHOIR_RE`) at most 25% of the budget |

`DUR_CAP` in seconds: KICKS 4, SNARES 3, CLAPS 3, HATS 4, TOMS 5, PERC 4, CYMBALS 12, SUB 8,
SYNTH 10, STABS 4, PADS 20, VOX 20, BLIPS 3, FX 30; PIANO and ACOUSTIC use `dur_max` 30.
`NAME_OVERRIDES` sends kalimba, marimba, vibraphone, steel drum and similar to ACOUSTIC, cowbell
and agogo to PERC, clavinet to PIANO, and "ah vox" to VOX.

### Adding a category

A library overlay (or any config layer) can add whole categories with an `add_categories` table,
for sounds only its library holds. The build treats one exactly like the code's
(`curate_config.ADDED_CATEGORIES`, `taxonomy.with_added`, `layers.resolve`):

```yaml
# my-library.yaml (fourier.toml: overlay = "my-library.yaml")
add_categories:
  FIELD:
    after: BLIPS                 # built right after BLIPS (default: last); its folder is 20_FIELD
    kind: gated                  # oneshot | loop | gated | instrument | waves
    labels: [fx.nature]          # canonical labels that make a file a candidate
    noun: field                  # left out of its folder names
    roles: [no_sets]             # kit | melodic | tonal | note_lead | no_sets
    prompts: [rain on a roof, street noise, room tone]   # CLAP anchor and naming
    anti: [synth pad, drum hit]  # what it must sound less like
    engine: {dims: [[br, [dark, bright]]], break_min: 0.3, dur_max: 30.0, trim_lead_db: -30.0}
    carve_from: {FX: 0.25}       # keep its sounds out of FX (FX's exclude_phrases)
    budget: 60                   # BUDGETS
    avg_file_mb: 2.0             # AVG_FILE_MB (the size knobs)
    rms_ceiling_db: -18.0        # ONESHOT_RMS_CEIL_DB
    folder_words: [field]        # NOUN_DROP
    name_words: {rain: rain|drizzle}   # INSTRUMENT_WORDS: words its folder names may carry
    family: fx                   # the review queue's mix (drum, tonal, vocal, fx)
    presets: {balanced: "off"}   # what a preset in use says about it (off, on, a weight)
```

| Key | Rule |
|---|---|
| Name | capitals, and not one of the code's categories |
| Folder number | after the code's categories, in the order the layers add them |
| `after` | its place in the build order; default last |
| Taxonomy | `kind` and `noun` required; `labels`, `roles`, `prompts`, `anti` as in `config/taxonomy.yaml` |
| `engine` | engine settings (`dims`, `noise`, `break_min`, `dur_min`, `dur_max`, `no_vendor_cap`, `trim_lead_db`) |
| Per-category values | `budget`, `avg_file_mb`, `rms_ceiling_db`, `folder_words` and `name_words` join those settings; an explicit override of the setting wins |
| `carve_from` | {CATEGORY: min}: that category leaves out files closer to these prompts than to the anti prompts (needs `anti`) |
| `presets` | {preset: off, on or a weight}, applied as the `categories` knob when that preset is in use |
| Knobs | later knobs see it: `categories = { FIELD = "off" }`, `files`, `size`, `devices` |

A later layer's entry of the same name replaces an earlier one. `fourier config show --all` lists
`ADDED_CATEGORIES` with the layer that set it.

## 5. Naming

### 5.1 Folders

A folder name is **lead + body + traits** (`naming.py`), at most 5 units and 44 characters
(`FAMILY_NAME_MAX`); a device with a tighter path limit (the `devices` knob) lowers it.

| Part | Rule |
|---|---|
| Lead | tempo for loops, role and tempo for PHRASES, the band for HATS, CYMBALS, FX and WAVES, band and note for ACOUSTIC, `chord` or note for PIANO; none elsewhere |
| Body | the CLAP phrase that stands out for the folder, in the top 3 for 40% of its files (`NAME_SUPPORT_MIN`); a genre, machine or instrument word needs 30% of the paths behind it (`GENRE_SUPPORT_MIN`) |
| Machine | a drum folder half from one machine (909, 808, SP-1200: `DRUM_MACHINES`, `MACHINE_SHARE`) takes its name, as a SUB or SYNTH folder half 303 does |
| Noun | dropped (`NOUN_DROP`: `tight-punchy-gritty`); PIANO, ACOUSTIC and WAVES keep theirs |
| Traits | measured character z-scored within the category (dark/bright, clean/gritty, snappy/soft), one word per dimension in a fixed order |
| Clashes | folders that would share a name take the trait that tells them apart, else `-2` |
| Sticky | a folder keeps its previous name when half its files came from that folder (`STICKY_SHARE`), its lead is unchanged and the name is still true |

### 5.2 Files

A file's name is decided once, in the master (`exporter.canonical_stem`): pack boilerplate
stripped (`NAME_BOILERPLATE`), FAT-safe, cut in the middle to 46 characters (`STEM_MAX`), with
`_2`, `_3` on clashes. `names = "keep"` keeps the source names. A file retuned to C says C
(`Pad_A2` +3 becomes `Pad_C3`). A file the previous build kept claims its old name first, and
every render copies the name unchanged.

`STEM_MAX` and `FAMILY_NAME_MAX` fit the M8's 127-character path: `/Samples/Fourier/` +
`08_DRUMLOOPS/` + family + `/` + name + `_2` + `.wav`.

## 6. Export DSP chain

One-shots and instruments are trimmed and peak-normalized to -1 dBFS. Loops keep their bar
length and go to -20 dBFS RMS under a -1 dBFS peak. WAVES are never trimmed. `_process_audio`,
in order:

1. **Retune** tonal one-shots to C ([Retune](#retune)).
2. **Mono**: KICKS and SUB always (`MONO_CATS`), and stereo whose side sits 30 dB under its mid
   (`NEAR_MONO_SIDE_DB`); the `stereo` knob picks `keep`, `fold-near-mono` or `mono`.
3. **DC** removed when a channel's mean exceeds 1.5% of peak (`DC_FIX`).
4. **Trim** the lead at -50 dB of peak (KICKS, SNARES, CLAPS, TOMS at -40 dB,
   `HIT_LEAD_FLOOR_DB`) and the tail at -50 dB (instruments -60 dB).
5. **Fades**: 10 ms on a one-shot that ends loud, 0.5 ms on a file that starts loud.
6. **Normalize**, gain capped at +18 dB (`MAX_GAIN_DB`). Loops may have up to 3 dB of peaks
   limited (`LOOP_LIMIT_DB`; the `loudness` knob: `gentle` 0, `standard` 3, `hot` 6).

Then:

| Stage | Rule |
|---|---|
| Too quiet | a one-shot under -38 dBFS RMS after normalizing is skipped (`QUIET_RMS_DB`; Keeps exempt) |
| RMS ceiling | a one-shot's RMS is capped, gain down only (`ONESHOT_RMS_CEIL_DB`: KICKS -6 to CYMBALS -16 dBFS) |
| Format | integer PCM depth kept; float sources become 24-bit |
| Fallback | a file whose processing throws is copied verbatim as `dsp_fallback`, which fails verify |
| Phase | stereo that cancels in mono (L/R correlation under -0.8, or 10 dB lost) keeps its louder channel; drums at -0.3 or 4.5 dB |
| Leveling | in melodic folders (`LEVEL_CATS`) a file more than 3 dB off the median moves toward it (up at most 6 dB); in drum folders loud hits only come down |
| Rotation | drum loops and late-starting phrases ([Rotation](#rotation)) |

### Retune

Tonal one-shots in `RETUNE_CATS` are resampled tape-style to the nearest C, at most 6 semitones,
or 3 in VOX, PIANO and ACOUSTIC (`RETUNE_MAX_SEMIS`). The root is the note in the filename, else
a chord root, else the detected pitch in SYNTH, PIANO and VOX (`RETUNE_DETECT_CATS`). A file is
retuned only when two readings (name, Sononym, pYIN) agree within half a semitone, or one has
nothing against it; a named note pYIN contradicts keeps its pitch (`pitch_conflict`). The
`retune` knob: `detect` (default), `named` (by the name only) or `off`.

### Rotation

A drum loop whose on-beat hits sit consistently 12-45 ms late (`ROTATE_MIN_MS`, `ROTATE_MAX_MS`)
is rotated onto the grid, keeping its length (`rotate_ms`); fills, swung loops and loops mostly
on the grid keep their feel. A loop or phrase that opens on 12-45 ms of silence moves to its
first sound, by a cut when that leaves it whole beats (`trim_ms`).

### Audio cache

Processed files are cached in `~/.fourier/cache/audio` (`audiocache.py`), keyed by source,
arguments and a fingerprint of the DSP code, and hardlinked into the master. Unused entries go
after 14 days; `FOURIER_NO_AUDIO_CACHE=1` turns it off.

## 7. Ratings

Rate with `fourier review rate` (or `fourier review import`), or tag files in Live's browser with
a "Fourier" tag group (`Fourier|Keep`). Builds without ratings run the same.

| Rating | Effect on the next build |
|---|---|
| Keep | pinned in the rated category, restored after caps, picked first |
| Drop | out of every category, with its byte copies and editions |
| Misfiled | never back in that category, with its copies, editions and set; it re-homes to its next candidate |
| Move-`<CAT>` | Misfiled where rated, pinned in `<CAT>` |
| `--set` | the rating covers the whole set (`fourier review rate <file> drop --set`) |

Drop beats Misfiled beats Keep, and a Keep on the file itself beats a sibling's Misfiled. A file
in Live's Favorites with no Fourier tag counts as Keep.

Ratings live in `~/.fourier/ratings.json` and follow a file that moved. Each build first
harvests Live's tags from the master's sidecars (a failed harvest stops it) and, with Live in
use, writes ratings back afterwards, changing only `Fourier|` keywords. `fourier review score`
prints the scorecard, `fourier review queue` links about 40 files to check into `_REVIEW/`, and
`fourier review misfiles` marks files whose CLAP vector sits closer to another category by more
than 0.4 (`AUTO_MISFILE_MARGIN`), which act as Misfiled until you rate them.

## 8. Device renders

`fourier render <id>` renders the master (or `--release vN`) into `[output] renders`, by default
`FourierRenders/<id>` beside the master. Converted files are cached in `~/.fourier/cache/render`
(`FOURIER_NO_RENDER_CACHE=1` turns it off).

| | Dirtywave M8 | Digitakt 2 |
|---|---|---|
| Format | 44.1 kHz, 16-bit, the file's channels | 48 kHz, 16-bit, the file's channels |
| Card folder | `/Samples/Fourier` | a folder you make on the +Drive |
| Layout | `NN_CATEGORY/family/name.wav`, 128 files a folder | same |
| Path limit | 127 characters (manual p.74) | none stated |
| Loading | `fourier sync m8_tracker /Volumes/M8 --delete` | Elektron Transfer, which never overwrites a file of the same name: delete the old folder first |

Names are the same on every device the master is sized for (`devices`); elsewhere an over-long
folder gets a shorter name, and a path that can't fit stops the render. WAVES are relabeled and
never resampled, so the Digitakt plays them 1.47 semitones above the M8. A render is written
beside its folder and moves in only when every file converted.

**Path locks**: rendering a release records each file's device path in
`<publish root>/devices/<id>.lock.json`. Later builds keep locked paths and their audio, and
retired files stay on the card; `fourier render <id> --dry-run` says whether an update is SAFE.
`fourier sync <id> <volume>` copies a finished render file by file and keeps a file the device
changed since (the M8 writes slice markers) unless `--overwrite-changed`.

## 9. Derived sets

Built after every build from the manifest (`sets.py`) unless `sets = "off"`. Set files are
hardlinks to the curated files, except leveled kit files.

**SLICE** (`00_SLICE`) holds drum loops of 1, 2 or 4 whole bars (`SLICE_BARS`) where 80% of the
16th slices start on a hit or hold none (`SLICE_READY`), one in eight starts on a hit
(`SLICE_MIN_HITS`), and swing is under 56% (`SWING_FLAG`, MPC-style, 50 = straight). The grid is
at most `SLICE_MAX` (64) slices, lowered by the `devices` knob.

### Kits

Up to 24 kits (`KIT_COUNT`): acoustic kit packs first (`KIT_ACOUSTIC_PACKS`, at most 10), then up
to 10 drum machines (`KIT_MACHINE_MAX`), then the most complete packs. Slots (`KIT_ROLES`) are
kick, snare, clap, closed hat, open hat, cymbal, two toms and two percs, picked by name; a kit
needs kick, snare and both hats (`KIT_REQUIRED`) and 6 of the 8 roles. Each slot is turned down
to its role's loudness (`KIT_LEVEL_DB`: kick -9, snare -13, closed hat -16 dBFS), so kits swap
without a jump, and a pick more than 6 dB under it (`KIT_UNDER_DB`) gives way to a louder one.

## 10. Build safety and history

`fourier build --all`:

1. Harvests ratings, then builds every category into `<master>.next`.
2. Any failed category exits 1 with the master untouched.
3. Builds sets, writes back tags, prints the scorecard, runs verify and writes `CHANGELOG.md`.
4. A verify FAIL exits 1 and leaves the new build in `.next`.
5. Syncs in place: snapshots the master as `<master>.prev`, leaves identical files untouched and
   replaces changed ones atomically, so Live's indexer sees only the changes. The manifest is
   archived to `~/.fourier/builds/<stamp>.json`.

A single-category build writes straight into the master. `CHANGELOG.md` (`builddiff.py`) lists
folders renamed, new and gone and files added, removed or moved, with counts per reason; the
full list goes to `~/.fourier/builds/<stamp>.changes.csv`. `fourier diff [OLD] [NEW]` compares
any two masters or archived builds.

`fourier publish` refuses while the releases folder has problems, runs verify, stages a copy,
checks every file's `out_md5`, then moves it to `<publish root>/releases/v<N>` in one rename and
moves `LATEST.txt` forward. Releases never change; `--force` can't replace a version a device
lock serves. `fourier publish --dry-run [--base vN]` says whether re-transferring is safe.

## 11. Additive builds

`fourier build --base vN [--only-pack "<pack>"] [--since YYYY-MM-DD]` builds a strict superset of
a release. It copies the release verbatim and adds new samples, at most `ADD_ALLOWANCE` (15%) of
each category's budget. A new folder joins an existing one whose CLAP centroid is within cosine
0.80 (`ADD_ROUTE_MIN`) when there's room, else it becomes a new folder; existing paths never
move. Verify allows the extra, so publish needs no `--no-verify`. Cut a fresh full build between
projects, when names or pruning need to change.

## 12. Verify

`fourier verify` runs after every build and before every publish, with the build's config; any
FAIL fails it. `--quick` runs only the quick invariants, `--no-db` skips database checks,
`--no-audio` skips audio, and `--render <device>` checks a scratch render. Checks FAIL unless
marked WARN, and each lists the first 10 files it catches.

| Group | Checks |
|---|---|
| Structure | manifest matches disk and every `out_md5`; kits complete and leveled; SLICE holds only clean loops on a straight grid |
| Budgets, folders | no category over budget, no folder over 120, folder counts within the cap; small folders WARN |
| Naming | the naming rules hold; names unique and within 44 and 46 characters; no retired category folders |
| Ratings | no Drop or its copies; no Misfiled file back where it was rated; every Keep present |
| Copies, pitch | every file left out as a copy has its keeper in the master; one note of a set per C; retuned files play their C |
| Routing | the routing rules replayed: one category per source, keys and organs only in PIANO, waves only in WAVES, phrases only in PHRASES, loops whole beats at their tempo, no sample chains |
| Bands | each banded folder holds one band; shares near target (WARN) |
| Audio | readable, DC-free, trimmed, within loudness bounds, stereo only where real, no `dsp_fallback`, no mostly silent or late-starting loops |
| Renders | device format, card paths within the limit, folders within 128 files |

## 13. Known limitations

- **Gain and dither copies**: CLAP hears a level change plus a little noise as a different sound,
  so the near-duplicate prune keeps both. Byte-identical and same-named copies still collapse.
- **Harmonicity without Sononym** reads a drum loop with a bassline under it as tonal, so such
  loops fail `har_max` and return only through the readmission floor (3.2).
- **Keys from audio**: a phrase's key in `phrases.csv` is only ever the one its pack states
  (`packs/keys.py`), since detected keys were too unreliable
  ([design-history.md](design-history.md#key-detection)). The `key` analysis step still stores
  its reading, which nothing curates by.
