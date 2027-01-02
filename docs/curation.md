# Fourier Samples curation reference

The rules `fourier build` follows, from the analyzed library to the master, its renders and
releases. The numbers are constants in `src/fourier/packs/curate_config.py` and `packs/sets.py`;
where this page and the code disagree, the code wins. `fourier why <name>` shows which rule
applied to a file, and [acceptance.md](acceptance.md) lists what the tests prove.

**Sections:** [1 The master](#1-the-master) · [2 Classifiers](#2-classifiers-and-providers) ·
[3 Build pipeline](#3-build-pipeline) · [4 Categories](#4-category-rules) ·
[5 Naming](#5-naming) · [6 Export DSP](#6-export-dsp-chain) · [7 Ratings](#7-ratings) ·
[8 Renders and locks](#8-renders-and-locks) · [9 Sets](#9-derived-sets) ·
[10 Swap and publish](#10-swap-and-publish) · [11 Verify](#11-verify) ·
[12 Limitations](#12-known-limitations)

## 1. The master

The master is `[output] master` in `fourier.toml`, or `$FOURIER_CURATED_DIR`, which wins
(default `~/Music/FourierCurated`). Keep it out of cloud-synced folders: a build rewrites many
files at once, and a sync client can leave conflict copies.

| Path | What |
|---|---|
| `<CATEGORY>/<family>/<file>.wav` | curated files, one folder level per family |
| `<CATEGORY>/_manifest.json` | per folder: sources, CLAP phrase, band, traits, tempo, base note, pool size |
| `KITS/` | the drum kits, a derived set (section 9) |
| `manifest.json` | what the build read (`config_hash`, `code_hash`, `clap_model`, ...) and every entry's source, `out_md5`, band, tempo and DSP fields (`packs/manifests.py`) |
| `loops.csv`, `phrases.csv` | every drum loop (tempo, bars, swing, and `slice_clean`, the share of its equal 16th slices, at most 64, that start on a hit or hold none) and phrase (tempo, the key its pack states) |
| `CHANGELOG.md` | what changed since the previous archived build, with counts per reason |

### 1.1 Categories, in play order

Renders number the category folders in this order (`CATEGORY_ORDER`); the master keeps plain
names. The kits render as `00_KITS`.

| # | Category | Kind | Holds |
|---|---|---|---|
| 01 | KICKS | oneshot | kicks |
| 02 | SNARES | oneshot | snares, rims, rimshots |
| 03 | CLAPS | oneshot | claps, snaps |
| 04 | HATS | oneshot | hats; bands closed / open |
| 05 | CYMBALS | oneshot | bands ride / crash / cymbal |
| 06 | TOMS | oneshot | toms |
| 07 | PERC | oneshot | hand and metal percussion |
| 08 | DRUMLOOPS | loop | breaks and drum loops; bands classic / full / tops / fills |
| 09 | PHRASES | loop | musical loops: basslines, chords, leads, live instruments |
| 10 | SUB | oneshot | bass one-shots |
| 11 | SYNTH | oneshot | leads, synth keys, synth bells and mallets |
| 12 | STABS | oneshot | named stabs and chord stabs only |
| 13 | PADS | oneshot | pads, textures |
| 14 | PIANO | instrument | piano, e-piano, clav, organ; bands note / chord / electric / organ / clav |
| 15 | ACOUSTIC | instrument | acoustic instruments; bands string / wind / plucked / mallet |
| 16 | WAVES | waves | single cycles and wavetable frames; bands cycle / table |
| 17 | FX | oneshot | transitions, impacts, noise, foley, scratches; 10 bands |
| 18 | BLIPS | oneshot | blips, zaps, bleeps |
| 19 | VOX | oneshot | vocal shots (choirs capped) |

Categories an overlay adds are numbered from 20 in the order it adds them, so adding or removing
one never renumbers another's device folder. No category takes reverb impulse responses, preset
and kit previews, or wavetables longer than `WAVE_MAX_DUR` (1 s), 4s included.
`RENAMED_CATEGORIES` maps the old names BELLS, ORCHESTRAL, MALLETS and SCRATCHES to their homes,
so ratings given under them still land.

## 2. Classifiers and providers

Labels come from Sononym's class and category for every file, and Live's auto-tags when Live is
there (`metadata/providers.py` says whether it is), each voting for its category
(`ABLETON_TAG_CATEGORY`) as Sononym's equal. Without Live, words in the name and folder stand in
(`NAME_TAGS`; abbreviations such as BD and CH in `config/providers/path.yaml`). CLAP embeds each file's first 10 seconds, since
its feature extractor crops a longer clip at a random offset.

### Sources and resolution

Curation reads each sample as one row (`metadata/rows.py`), straight from where it's stored:
`samples` (the file, its tags from Live), `sononym_meta` (Sononym's classes, categories and
measurements, with the classes and categories mapped to canonical labels through
`config/providers/sononym.yaml`) and `sample_features` (Fourier's own analysis). A value's source
is `sononym`, `fourier:audio`, `fourier:name`, `fourier:folder`, `rex` (the pack's REX2 file), or `acid` / `chunk` (a WAV's own
chunks, not read by the build). The resolver (`metadata/resolve.py`) records which it used: a
loop's tempo from the filename when the length agrees, else Sononym's, else Fourier's own, else, for
a drum loop, its length's when its hits sit on the 16ths of whole bars (`tempo._length_tempo`);
one-shot or loop from Sononym's class; the root from Sononym's base note when it's sure.

## 3. Build pipeline

Homes are computed once (`compute_homes`, 3.1). Then per category: select (`_select_records`,
3.2), cluster (PCA, then KMeans per band; clusters closer than `MERGE_COS` 0.80 merge), shape
folders (3.3), allocate and pick (3.4), name (5) and export (6). Builds are deterministic, and
`--jobs N` matches a serial build. The code is in `packs/curate/`, one module per stage:
`homes.py` (3.1), `gate.py` and `guards.py` (3.2), `families.py` (3.3, 3.4), `category.py` (the
steps in order) and `audio.py` (6).

### 3.1 Homes and routing precedence

A 4, a 1 and a name override act first, in each category's selection. Then routing
(`compute_homes`) gives each sample one home, or none, and its first rule to decide wins.
`route_rows` runs its steps in the order of `ROUTE_STEPS` (`packs/why.py`): two read the row
and its votes, and the rest are the rules below, in this order. The drum rules act twice, so
they're listed twice. The build records which rule decided each sample's home and which
earlier ones changed its candidates (`_routes.json` beside the why log), and `fourier why
<name>` reads that record and numbers each step by this list: it never runs the rules itself.
`fourier why --rules` prints this list.

1. **rated_1**: rated 1, out of every category.
2. **pin**: rated 4 in a category, or Misfiled for it, goes there whatever follows. A row of your packs table beats the
    category of a 4, and the steps below home it.
3. **override**: a `NAME_OVERRIDES` word (kalimba, cowbell) sends a file to its category.
4. **not_analyzed**: no CLAP embedding yet, so no home until it's analyzed.
5. **mirror**: a copy in a folder your packs table calls copies is left out; the original counts.
6. **claimed**: a file a category of your overlay claims (section 4, "Adding a category") goes there.
7. **inst_pack**: a pack of a piano or an orchestra (your packs table) goes to its instrument category.
8. **ir_preview**: impulse responses, previews and long wavetables are left out.
9. **phrase**: a producer-marked musical phrase in whole bars goes to PHRASES.
10. **acoustic**: an acoustic instrument by tag, name or orchestra folder goes to ACOUSTIC,
   unless a classifier agrees with a drum name or a drum-hit folder.
11. **organ**: a named organ one-shot goes to PIANO, with the same exception.
12. **drum_name**, first act: a file named as exactly one kind of drum (`DRUM_NAME_RULES`) that
    a classifier also files with that drum isn't taken by the acoustic or organ rule.
13. **drum_folder**, first act: the same for an unnamed hit in a drum-hit folder.
14. **unvoted**: no classifier votes for a category that takes files by home: no home.
15. **family**: Live's tag family (drum, tonal, vocal, fx) vetoes a candidate of another family.
16. **noise**: a category's `noise` filename filter vetoes it.
17. The **fx_drum_leak** rule: a drum by Sononym whose only FX evidence is Live's "Sound FX" isn't an FX sound.
18. An FX folder's sound the classifier hears as FX only isn't a pad (**fx_folder**).
19. **keys**: keys (by name, or CLAP's piano anchor) never go to SYNTH, SUB, FX or STABS; a keys
    chord one-shot may go to STABS.
20. **scratch**: FX takes a named scratch.
21. **fx_transition**: FX takes a named riser, downlifter or sweep.
22. **drum_name**, second act: named as exactly one kind of drum goes to that drum.
23. **drum_folder**, second act: an unnamed hit in a drum-hit folder that a classifier files with
    a drum goes to that drum, when drum_name didn't take it.
24. **perc_source**: PERC takes a SYNTH candidate from a percussion folder or pack.
25. **keys_named**: a file named as keys is no drum.
26. **stabs_named**: STABS holds sounds named, or in a folder named, as chords or stabs.
27. **stab**: a short stab- or chord-named one-shot goes to STABS.
28. **folder_named**: a one-shot in a folder that names one kind of sound (Bass, Chords, Percussion,
    Vocals) goes to that category when the folder rules out the one the votes give (`folders.py`).
29. **never_in**: never a category your overlay's `NEVER_IN` keeps it out of; the next best one gets it. A regex
    under `"*"` keeps a file out of all of them.
30. **misfiled**: never the category it was rated Misfiled in.
31. **votes**: Sononym and Live's tags vote; most votes wins.
32. **clap**: a tie in votes goes to the category whose CLAP anchor is closest.
33. **twin**: byte-identical copies share one home (PHRASES if either is a phrase).
34. **filed**: a sound you said is filed right stays in that category, whatever the rules above say.
35. **pack_home**: a pack your packs table puts `in` one category is out of every other.
36. **scope**: PIANO, ACOUSTIC and WAVES (and a CLAP-gated category) take files by their own
    rules (3.2), whatever their home.

### 3.2 Selection gates

`_select_records` checks each candidate in this order; the first gate it fails drops it.

1. The category's `noise` filter, mirror copies and `path_exclude` (for DRUMLOOPS,
   `DRUMLOOP_STYLE_EXCLUDE`: folders with no drum loops, and the styles your overlay's
   `DRUMLOOP_STYLES_OUT` names).
2. A soft velocity layer: peak under -19 dBFS while a sibling peaks 6 dB louder.
3. Impulse responses, previews, long wavetables, clipped sources (DRUMLOOPS takes them), files over 60 s (an added category with `cut_to` takes any length), and 1s.
4. Rated Misfiled here, filed right elsewhere, kept out by your overlay's `NEVER_IN`, or a phrase
   outside PHRASES (and vice versa).
5. **A 4, a Misfiled for this category, or a name override**: taken, skipping the gates below. An override is still held
   to WAVES, the length cap and the silence rule.
6. Home filter: the sample's home must be this category.
7. Pitch window (`NOTE_WINDOW`): SUB C0-E4, SYNTH and STABS C1-C7, PADS C1-A6, VOX C2-C7, PIANO
   A0-E7, ACOUSTIC C1-E7.
8. Mislabeled loops: KICKS, SNARES, HATS and CLAPS drop a file Live tags as a loop or with 7+
   onsets at a reliable tempo; TOMS, PERC and CYMBALS need both.
9. Sample chains: several sounds laid end to end, or a slice-grid folder in a loop category.
10. DRUMLOOPS needs drum evidence; demo folders (`DEMO_PATH`) are out; waves only in WAVES.
11. A file over 4 s from a loop folder is out of SUB, SYNTH, PADS, STABS and VOX.
12. Length caps (`DUR_CAP`, section 4); a tempo in the name keeps a file out of the one-shot
    categories but FX; key and pedal noises are out of the tonal categories.
13. Instrument categories: single-note and chord tests, `dur_max`, pack and name exclusions.
14. `exclude_phrases`: a category an added category carves from leaves out its sounds.
15. CLAP gate (DRUMLOOPS, PHRASES, and any category with `anti` prompts): closer to its prompts
    than its anti-prompts and at least `break_min`, in its duration window, harmonicity at most
    `har_max`, a tempo in range.
16. Dedup by byte hash, then by pack, name stem and duration.

When gate 15 would leave a category under its folder minimum, the best loops that failed only
it come back (`_readmit_gated`). Then the pool is listened to (below), and the pool caps follow, each
keeping a CLAP-spread subset:

| Cap | Rule |
|---|---|
| Name override | each `NAME_OVERRIDES` rule at most 10% of the pool (`OVERRIDE_MAX_SHARE`) |
| VOX choirs | at most 25% of the VOX budget (`VOX_CHOIR_SHARE`) |
| PHRASES folder | at most 30 candidates from one source folder (`dir_cap`) |
| Instrument packs | in PIANO and ACOUSTIC, each pack at most 20% (`INSTRUMENT_PACK_MAX_SHARE`) |
| Vendor | one vendor at most 40% (`VENDOR_MAX_SHARE`); a pool from fewer than three vendors isn't capped |
| Near-duplicates | CLAP cosine over 0.985 (`NEAR_DUP_COS`), the better one kept |
| Routed rows | rows routed in from another bucket at most 35% (`ROUTED_MAX_SHARE`) |

No cap or prune takes a category below its folder minimum; a pool still under it leaves the
category empty. Every rule that leaves a file out writes its reason to the why log
(`packs/why_log.py`). The vendor is the first folder of the library path (`packs/vendors.py`).

#### Listening

Names and tags can be wrong, and a pool holds far more files than its category needs. So once a pool
is settled, every category but the drum loops, phrases and waves is listened to (`listen.py`).

**The ear** (`ear.py`) is two small models over CLAP, one for drums and one for tones. Your own library
teaches them: only files whose name says exactly one kind of sound ("Kick 01"), at most 60 a pack. Your
ratings never do. Each is tested on packs it never saw (`TEACH_PASS`). A library too small to teach
both, or with names that say too little, builds without this step. What they heard is kept in
`~/.fourier/cache/ear` until the library changes.

**Drum hits**: good ones are alike, so the surest come first. Everything at 0.9 or more for its category
passes; 0.7, 0.5 and the rest only fill a pool that holds under three budgets (`DRUM_POOL`). A tom needs
0.5. In SNARES the ear says what is a rim shot. Shakers, tambourines and cowbells are no hats.
A kick with another drum in it (treble still over -45 dB of its low end 50 to 400 ms in, `TREBLE_DB`)
fills the pool after every other kick, doubtful ones included; a 4, a kit's own kick or a pick of
the last build is exempt.

The surest hits are far more than a category holds, and crowded: a drum machine sampled 500 ways is 500
of them. So the picks are **spread evenly** (`even.py`): each is the hit that brings the most sounds
closer to a pick, the sounds being every hit at 0.5 or more with at most 40 counted from one source
folder (`FOLDER_SEEN`). 4s come first, then the previous build's (what you'd
rate 4 or 3 ahead of the rest, so a category over its budget gives up the others first), then tier by tier, no vendor taken
past its share. The vendor cap keeps these ahead of its draw, a folder gets places by how many of them
it holds, and it picks them in order. A category with no more hits than places takes them all.
`UNUSUAL_SHARE`, a library rule, sets part of a category's places aside for hits at 0.5 to 0.9, spread
the same way, where the surest already fill the pool. (TOMS takes those as they come: its mark is 0.5.)
`KIT_ACOUSTIC_SHARE`, another library rule, keeps a least share for the acoustic kit packs, which drum
machines' many files would crowd out. Shakers and
tambourines take as many of PERC's places as the spread gives them, or at most `SHAKEN_SHARE`, a library rule. A
library-scaled build spreads nothing.

`NEAR_COPY_COS`, a library rule too, takes **one of a machine's near copies**: `{KICKS: 0.95}` turns away a
new kick that sounds that close to a pick when both are of one drum machine, or of one pack that doesn't say they are
of two (`machines.py`). An 808 and a 606 that sound alike are two choices. 4s and the
previous build's picks that hold their places stay, so `FOURIER_REPICK` is what clears a category that has
them already. A category with few other hits can end up under its budget. `NEAR_COPY_MACHINES_EXTRA` names more
machines, or your packs' other names for the ones the code knows.

`most`, in your packs table, sets the most files a pack may give, all categories together. Each category's share of that goes by its budget, the
surest hits first. Set some yourself where a pack has nothing for one and plenty for another (`of: {DRUMLOOPS: 0, SNARES: 30}`), and the
rest share what's left. Your 4s and 3s always stay, and take the pack's places first. Files an MPC program adds on top don't count. It's for a big
pack you haven't rated yet.

A pack your table calls `driven` has clipping for its sound, like 8-bit samples. It never counts against it.

**Melodic sounds**: good ones differ from each other, so nothing ranks them by how typical they sound.

- Only the wrong kind goes: by name first, then by Live's tag with the ear's say. SUB takes a sound that
  neither its name nor its folder calls a bass only at 0.7. A chord over 4 s is a pad and a shorter one
  a stab (`STAB_MAX_S`). FX takes no short hits. PIANO takes real keyboards (piano, electric piano,
  organ, clav), judged a patch at a time: a synth's "Organ 2" is a synth. SYNTH takes no loop: one Live
  tags so whose name says it's an arp, a pattern or a lick, or that Sononym calls a loop too, with no
  note in its name, hit more than once and stopped while it still sounds. Live's tag alone isn't enough.
- A folder that names one kind of sound (Bass, Chords, Percussion, Bass Drum, Pianos, Vocals, Loops)
  is believed over the file's name, its tag and the ear. Vendor and pack names don't count, and vague
  folders (FX, One Shots, Kits) have no say.
- **One file a patch** (`packs/patches.py`) in SUB, SYNTH, STABS, PADS, PIANO and ACOUSTIC: a synth
  sampled at 60 keys is one sound. The file is your 4 or 3, else the previous build's, else the key
  nearest the middle (C1 in SUB, C3 elsewhere), a C first. In SUB and SYNTH a run of 24 or more numbered
  files is one patch and gives three. Where names state no key ("Zorbl 04") the notes the files play say it,
  when at least half of them are sure and none is a chord. The last build's picks all stay, however far from it
  they are. `names`, in your packs table, says what a pack's names mean where they
  don't follow the rest: `one` (a closing number is a take of one sound), `each`
  (every file is its own sound), `chords` (another kind of chord is another sound) or `versions` (a hit and
  its processed versions are one sound, however far apart they sound).
- **Basses and synths that move come first** (`motion.py`): 3 dB of level or 0.3 octaves of brightness
  between a file's first and last moments. Still ones fill the pool up to 1.6 budgets (`STILL_POOL`). The last build's
  picks stay whether they move or not.

4s always pass. A pick of the previous build may be 0.1 past a mark (`SLACK`), so picks don't
flicker as the library grows. A category never goes below its minimum. `fourier why` gives each file's
reason.

#### Identity

`packs/identity.py`: a **recording** is the same audio (byte hash, or cross-correlation of 0.99
or more, `COPY_XCORR`; CLAP alone can't tell two chords of one pack apart). An **edition** is one
recording released twice, told by names within a pack. A **set** is one instrument in one folder
whose names differ only by note, velocity or round robin. A **series** ("Hit 01" to "Hit 24") is
never a set.

#### Near-duplicate prune

The CLAP prune skips WAVES, never pairs loops more than `SAME_TEMPO_BPM` (2 BPM) apart, and in
PIANO and ACOUSTIC removes only true copies, since a multisample's notes sit above 0.985. After
the picks, one recording picked twice stays once, as the last build's pick (`_drop_copies`), across categories too
(`_cross_copies`, `_dup_winner`: where the last build had it, else the earlier category in play order unless a
4 or its name says otherwise). Copies that leave aren't refilled.

### 3.3 Families, bands and folder shaping

A category gets at most `FOLDER_MAX` (12) folders (DRUMLOOPS 32) of 15 to 120 files
(`FOLDER_MIN_FILES`, `MAX_PER_FAMILY`; tempo-banded folders from 6), about one per 45 files
(`FOLDER_TARGET_FILES`). 120 stays under both devices' 128-file browsing limit.

- **Bands** cluster alone and get folders by `band_share`. `BAND_SHARES`, a library rule, changes the parts:
  `{PHRASES: {bass: 30, lead: 10}}`. Name two or more; the
  ones you leave out keep theirs. A band always keeps a small folder, whatever its number. SNARES' `rim` and PIANO's `electric`,
  `organ` and `clav` need 15 files, or they join the rest (`band_whole`).
- **Merges and splits**: a folder under 15 files merges into its nearest same-band folder; one
  filled to 120 from a pool of 240 or more splits in two while there's room.
- **Sibling cap**: at most 3 files of one set per folder (FX 2, `SIBLING_CAP_BY_CAT`), C notes
  first; round-robin twins count once.
- **One note per C**: two notes of a set that tune onto one C keep the smaller shift. It runs
  again after the pitch checks, without refilling.
- **Sets stay together** in one folder, except in DRUMLOOPS, PHRASES, PIANO, ACOUSTIC and WAVES.

### 3.4 Budgets and allocation

`BUDGETS`, a library rule: KICKS 660, SNARES 600, CLAPS 360, HATS 600, CYMBALS 300, TOMS 340, PERC 600,
DRUMLOOPS 1140, PHRASES 720, SUB 630, SYNTH 800, STABS 390, PADS 720, PIANO 200, ACOUSTIC 150,
WAVES 350, FX 660, BLIPS 270, VOX 488. They go by how much a large library has to choose from, not by style. A small library scales them
down (3.5).

`_allocate_budget` spreads the budget over folders by cluster size (a drum category's by the evenly
spread hits in each: "Listening"). Each folder picks the file
nearest each sub-cluster's center, nudged by votes and quality (`QUAL_WEIGHT`), with pins first.

**A build starts from the last one** (`settle.py`, and `notes._stays`). A pick stays, in its folder and under its name,
until you ask for a change:

- A new rating. A 4 gets a place, and at most one pick you haven't rated leaves for it. A 3 asks for nobody's place:
  it stays if it's in, and wins a close call. A 2 leaves at the first build where another sound can take its place, and stays if none can (nor when its replacement would come out near-silent, or repeats a pick of another category). A 1 or a Misfiled
  leaves.
- A rule that calls a pick wrong for its category (not its kind, a copy, broken), or a source that's gone.
  Rules that only say there are better sounds or enough of a kind (`sticky.SHARES`) turn new files away and
  leave the picks. `FOURIER_SWEEP=SYNTH:static` applies the ones you name to the picks too.
- `FOURIER_REPICK=KICKS` picks a category afresh around the sounds you rated 4 or 3, folders and names included.
  `FOURIER_NO_STICKY=1` does the whole master.
- A raised `SLOW_LOOP_SHARE`. The build swaps in as many slow loops as it takes, once, and the ones that left say so
  in `fourier why` and `fourier diff --record`.

**An improvement round** (`rounds.py`, `fourier trial NAME --round`) is the way in for a better sound nobody asked for. Once the
picks are made, it measures how near each sound the category is for is to its nearest pick (CLAP; a library folder counts as
40 sounds at most). Those sounds are its candidates, the ones the vendor cap left out too, and for a drum every hit the ear
gives it. The candidate that brings them nearest comes in, and out goes the pick of its band that is missed
least, as long as its folder keeps its minimum and, for a loop, holds the newcomer's tempo. Then it measures again.

- It stops when the best swap left adds less than half of what the category's middle pick adds (`LINE`). In ten simulated
  rounds with new packs, that line saved a fifth of the swaps and covered as much as taking every gain, and far fewer swaps undid an earlier
  round's.
- A 2 counts for nothing, so it is the first to go. A 4, a 3, a hold and a program kit's file never go, nor does
  an unrated hit of the last build's kits, and a 2 or a 1 never comes in. Being filed right protects nothing here.
- In `DRUMLOOPS` both sides count by their chance of a 3 or 4, and a loop never takes the place of a likelier one.
- At most the share asked for changes, and at most 10% with what your answers changed (`limits.ROUND_MOST`), less one in a hundred
  for what later steps drop. `fourier trial` refuses a build past 10%. A category of under 25 files has no swap in its 4%.
- What counts is how much nearer the sounds get, so a newcomer may be the nearest pick to fewer of them than the one that left:
  it reaches sounds nothing else was near, where the other's have another pick nearly as near.
- Its reason is counted once the round is done. Two sounds are much like each other at a CLAP cosine of 0.85 or more
  (`CLOSE`). What stands in for the one that left is of its band and, for a loop, near its tempo, or nothing does.
- Where a later step drops a newcomer after all (two categories brought in one recording), the pick that left comes back
  with its file from the last master (`give_back`), so no place ends empty.
- A candidate a later step would drop (a copy, a note its set already plays, near-silent) is passed over. Every other rule has already
  had its say: only what this build could pick comes in, and a vendor at its share only swaps its own files.

**A pick you rated 4 or 3, or agreed to keep, never leaves to make room** (`notes._held`). It stays beside a new 4 that is
its near copy, plays its C or fills its set, and in a category where you like every pick, a new 4 adds a file. Nothing
new in one category takes a pick out of another, with one exception: where a new 4 would play exactly what it does. A
4 whose band has filled its folders, in a category with all 12, takes the place of an unrated pick of that band.

**Files with exactly the same samples are one sound** (`same_sound.py`), whatever their names, folders or headers. An answer on
any of them counts as if you had given it on the pick: the last rating stands, a 1 takes the sound out, and after a
Misfiled no copy comes back in that category until you move or file one there. Stars never move a pick, even when you gave them on a copy in another category.
Only a Misfiled that names a category moves it; one out of a category the pick isn't in speaks of that copy alone. With no
pick, a 4 brings in the file you rated. verify reads your ratings the same way.

A category keeps its number of files. It grows when its budget does, or when the last build ran out of files to fill it
(`filled` in the manifest) and the library has more now. An empty place goes to a pick that lost its own on the way, then to a new file. A new file joins the folder of the
picks around it. A pick changes folder only when its band or tempo no longer fits the folder, and a new file
gets a folder of its own only when no old one can take it.

**A 3 wins a close call, and a 2 never comes in new.** Where a build has no other reason to choose between two files
(the same tier of sureness, near-copies, a near-tie for a folder's place or for a pack's share of the loops, `LEAN_WEIGHT`),
it takes a 3. A 2 that isn't in stays out, whatever room there is (`gate._low_and_new`). Like a 1, either covers
its file's copies and the same recording in another format, and nothing else (`reach._leans`). Every gate still applies to both.

**Room follows your ratings** (`taste.py`), for the drum loops. Once 60 of them are rated
(`MIN_RATED`), at least 15 of those 4 or 3 and 15 of them 2 or 1, builds learn from the ratings; with
fewer, nothing here acts.

- Each loop gets a chance of being rated 3 or 4: from the ratings near its tempo, then its vendor's,
  then its pack's, each step starting from the one before until it has a few ratings of its own.
- Its sound counts as much: a small model of what you liked (over CLAP) adds to the chance in
  log-odds, or takes away. It speaks for packs you haven't rated and tells a pack's loops apart. Each
  rated loop is first scored by a model that never saw its pack, and the sound sits out unless that
  ranks 60% of close-tempo pairs right (`MODEL_PASS`).
- The tempo ranges share the budget by the sum of their loops' chances to the power 1.5
  (`ROOM_POWER`: many unlikely loops don't add up to a range you like), in place of their size
  (`_share_ranges`). What a range's
  folders can't hold goes to folders with room elsewhere (`_hand_on`). `SLOW_LOOP_SHARE`, a library
  rule, keeps a least share for the loops under 110 BPM: ratings of one tempo say little about another. It
  counts by tempo range, and a library-scaled build or one with too few ratings doesn't use it.
- A folder picks its unrated loops, spread by sound, from its likeliest 1.5 a place (`SHORTLIST`) and
  any as likely as the last of them.
- All of this is for the loops a build picks anew: the last build's loops stay. The sound check (CLAP's score)
  can't refuse one you rated 4 or 3 or agreed to keep (`hold`), so a break it hears wrong can stay.
- Two sounds you like, rated 4 or 3 or agreed to, never knock each other out as near twins, in any category.
  They have to be one recording, or two editions of it, and even then a pick you like stays beside a new 4.
- No pack gives more than 20% of the budget (`INSTRUMENT_PACK_MAX_SHARE`), so one you like can't crowd
  out the rest. It gives its likeliest. The limit rises where the other packs can't fill the budget, and
  4s and the classic breaks can pass it. `fourier why` says `over the per-pack share`.

The build says so in a line or two. Nothing is stored or shared: each build learns from your own
ratings. Every gate still applies.

### 3.5 Library scale

The master is sized to the library (`packs/scale.py`):

    f = min(1, samples / (LIBRARY_PER_MASTER x budgets' total))

`samples` counts samples with a CLAP embedding; `LIBRARY_PER_MASTER` is 8. Below f = 1, a
category with a usable pool of n gets the scaled budget or `keep(n)` (every file up to
`SCALED_KEEP_ALL`, 24, plus one in 8 beyond), whichever is larger. `SCALED_MIN_FILES` (2) files
build a category; folders hold about `SCALED_FOLDER_FILES` (24). The golden and the demo
turn it off (`LIBRARY_SCALE`).

## 4. Category rules

### DRUMLOOPS

- **Gate**: drum evidence, CLAP nearer its break-loop prompts (`BREAK_PHRASES`) than to their
  anti-prompts and at least `DRUMLOOP_BREAK_MIN` (0.30), and harmonicity at most
  `DRUMLOOP_HAR_MAX` (0.68).
- **Length**: 1 s to `DRUMLOOP_DUR_MAX` (16 s), with a whole-bar tempo.
- **Silence**: a loop more than 45% silence (`LOOP_SILENT_SHARE_MAX`) is left out, in PHRASES too.
- **Tempo bands** (`TEMPO_BANDS`): 5 BPM wide from 85 to 180 BPM, coarse outside
  that, and wider for tops and fills (`TOPS_TEMPO_BANDS`). A band under 40 candidates (`TEMPO_BAND_MIN`)
  merges into its smaller neighbor, and a band gets one folder per 110 files.
- **Folder names** lead with the tempo (`124bpm-...`), or a range (`090-095bpm-...`) when files
  differ by more than 2 BPM. Tops and fills say so first (`tops-120-125bpm-...`, `fills-085-180bpm`), so a
  device lists them together, by tempo, after the full loops.

#### Drum-loop tempo

`_resolve_tempo` takes the first that fits:

1. A tempo in the filename ("92bpm") when the loop is then whole beats within 10 ms
   (`NAME_TEMPO_TOL_MS`), or within 9 with its lead-in's silence aside.
2. A tempo a parent folder states, with "BPM" or with decimals ("Zorbl 166.5"), then the one in the header of the pack's REX2 file of
   the same name and length (`ingest/rex.py`, read by the scan), then a bare number in the name at whole bars (a
   take number fits whole beats by chance far more often).
3. A named tempo the length misses by up to 3%, snapped to the length, then the REX2 file's likewise.
4. Sononym's, then librosa's tempo, at x1, x2 or x0.5, at 1 to 16 bars, snapped.
5. A bare number snapped like (3).
6. For a drum loop, the tempo at which its length is 1, 2, 4 or 8 bars, from 90 up to 180, when its hits
   say so: they sit on the 16ths of those bars (`_length_tempo`), closer the fewer they are.

A drum loop none of these gives a tempo is left out.

#### Tempo folding

A detected tempo (Sononym's or librosa's) folds by octaves into one octave (`TEMPO_FOLD`:
[90, 180)), which bounds a detector's half or double misread. A tempo the
file, its folder or its REX2 file states never folds: an "83bpm" break is filed at 83 on any path. A slow
detected tempo from a hip-hop, downtempo or dub path (`NO_FOLD_RE`) stays slow unless the path
also says jungle, dnb, break, rave, amen or hardcore (`FOLD_ANYWAY_RE`).

#### Drum-loop bands

`classic` holds loops named or foldered as classic breaks (`CLASSIC_BREAK_RE`, and
packs your table calls `classic breaks`) in one folder over every tempo, all kept. The
band is a label for what the user calls classic, and says nothing about a loop's origin or
license. `CLASSIC_BREAK_TEMPOS`, a library
rule, splits it by tempo: `[110, 130]` makes `classic-breaks-090-110bpm`, `classic-breaks-110-130bpm` and
`classic-breaks-130-175bpm`.

`tops` holds the loops with no kick or low end, to play over another: hats, shakers, percussion. `full` holds
everything else. Two things decide, the sound first:

| Energy from 40 to 120 Hz, of all above 40 | The loop is |
|---|---|
| under 1% (`LOOP_LOW_TOPS`) | a top, whatever its name says |
| 1 to 20% | what its name says ("top", "no kick", hat, shaker, perc, conga, ride), or a folder of tops it's in, else Live's tags |
| over 20% (`LOOP_LOW_FULL`) | full: a break named for its ride or shaker, or a top with low toms |

The numbers were set on loops whose makers call them full or top, and checked on other makers' packs. The sound alone
finds 57% of the tops there and calls 1% of the full ones tops. With the names it finds 86%, and the rest have a low
end. An old break with a thin kick is mostly between 1 and 20%, which is why the first line is so low.

`fills` holds the loops named a fill, or in a folder of fills. Measuring them didn't work: hits that get denser, halves
that differ and a short length found 13% of the named fills at 2% false alarms. One that's also called a top is a top.

What you say wins over all of it: `fourier review rate NAME right --band tops` (or `full`, `fills`).

`style: garage`, in your packs table, gives a style a band and folder the same way: it puts that
pack's drum loops in `garage-beats` whatever their tempo and keeps all of them, away from breaks of the same tempo.
One named for its hats or percussion stays with the tops, and one you rated 2 never comes in new.

### PHRASES

A phrase (`_is_phrase`) is a loop its producer marked (a tempo in the name, or a loop folder),
1-20 s, in whole bars, with no drum, FX or vocal word or tag. Its gate is CLAP only. Roles
(`_phrase_role`) take equal shares of the budget (`PHRASE_ROLE_SHARE`), or what `BAND_SHARES` says: `acid` (303, TB-3 and an
overlay's `MACHINE_ALIASES`), `bass`, `chords`, `lead` and `live`. Tempo bands are
60-90, 90-120, 120-140 and 140-201 (`PHRASE_TEMPO_BANDS`), and folders read role then tempo
(`chords-120-135bpm-deep-house-chords`).

### FX

Ten bands with equal shares (`FX_BAND_SHARE`), or what `BAND_SHARES` says: riser, downlifter, sweep, impact, noise,
synth, foley, ambience, whoosh and scratch. Scratch, riser and downlifter
come from names, the rest from Sononym's label, then Live's tag; a pitched sound with no FX label
is `synth`, and anything left goes to the nearest band by CLAP. A short band spills its share.

### Other categories

| Category | Rule |
|---|---|
| HATS | `open` or `closed` by name, then folder, else open when it rings 0.35 s or longer (`HAT_OPEN_MIN_S`) |
| CYMBALS | `ride`, `crash` or `cymbal` by name, then Sononym's label, then Live's tag |
| STABS | only stab- or chord-named files (`STAB_NAME_RE`, `STAB_CHORD_NAME_RE`) and ones in a folder of them; vocal chords stay in VOX, keys chords in PIANO |
| PIANO | keys notes, chord stabs and named organs; at most 2 onsets (a keyboard whose name gives its note is one) and 30 s; bands `note`, `chord`, `electric`, `organ` and `clav` |
| ACOUSTIC | acoustic instruments by Live's tag, name, orchestra folder or a pack of them; at most 2.5 onsets, unless the name gives one note and it, the folder or the pack says the instrument; synth emulations out |
| WAVES | 256 samples to 1 s (`WAVE_MAX_DUR`) under a wavetable or single-cycle folder; never trimmed or pruned |
| VOX | choirs and synth voices (`VOX_CHOIR_RE`) at most 25% of the budget |

`DUR_CAP` in seconds: KICKS 4, SNARES 3, CLAPS 3, HATS 4, TOMS 5, PERC 4, CYMBALS 12, SUB 8,
SYNTH 10, STABS 4, PADS 20, VOX 20, BLIPS 3, FX 30; PIANO and ACOUSTIC use `dur_max` 30.
`NAME_OVERRIDES` sends kalimba, marimba, vibraphone, steel drum and similar to ACOUSTIC, cowbell
and agogo to PERC, and clavinet to PIANO.

### Adding a category

A library overlay can add whole categories with an `add_categories` table, for sounds only its
library holds. The build treats one exactly like the code's (`curate_config.ADDED_CATEGORIES`,
`taxonomy.with_added`, `layers.resolve`):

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
    avg_file_mb: 2.0             # its file size, for the dry run
    rms_ceiling_db: -18.0        # ONESHOT_RMS_CEIL_DB
    folder_words: [field]        # NOUN_DROP
    name_words: {rain: rain|drizzle}   # INSTRUMENT_WORDS: words its folder names may carry
```

Four `engine` settings are for sounds no label finds:

- `claims: {match: <regex>, unless: <regex>, min_s: 20, max_s: 60}` gives a `oneshot` category the files it
  matches (or that your packs table puts `in` it) and their byte copies, ahead of the votes and of a name override, and only those: leave out
  `labels`. No other category takes them, PIANO and ACOUSTIC included, even when this one ends up with too few
  files to build; turned off, it claims nothing. The regexes read the library path, then Live's tags in
  brackets ("Acme/Hums/Qzv 01.wav [Pad]"), as `NEVER_IN`'s do. Phrases, previews, impulse responses, and
  files of a pack that's `in` another category are never claimed.
- `cut_to: 30` takes files of any length and exports at most that many seconds: the stretch whose level moves
  least, faded in and out (`audio.read_steadiest`). The original is never touched.
- `patch_key: 60` takes one file a patch, the one nearest that key, a C first.
- `parts` (with `patch_key`) shares the category out by kind: a list of `{match, keys, most}`. A patch belongs to
  the first part whose `match` (a regex on the path) fits one of its files. `keys: [60, 72]` takes a file of the
  patch at each of those keys. A file counts for the key it is nearest to, within an octave of it, and the ones
  taken are 7 semitones or more apart. `most: 10` keeps
  that many files, spread over the part's sounds; ones you rated 4 always stay, and a category short of its
  minimum takes some back.

The name is in capitals and new. `kind` and `noun` are required; the rest work as in
`config/taxonomy.yaml`, and `carve_from` needs `anti`. `fourier config show --all` lists it.

### Your packs

What a pack is can't always be heard, or read from its names. A private overlay says it in a table, one row a folder:

```yaml
packs:
  - {folder: Acme/Zorbl Grand, is: piano, why: one grand note by note, agreed: 2000-01-01}
  - {folder: Acme/Plim Console, is: [synth, driven]}
  - {folder: Acme/Qzv Loops, never: [PHRASES], names: each}
```

A row speaks for every file under its folder, a path from the library's top, in any case. With `word` it speaks only for
the files whose name has that word. The deeper folder's row wins, field by field, and a row with a `word` wins over its folder's own, so a row that
bars one more category lists the wider row's too. A folder has one row (and one for each `word`). A build stops when a row can't be
read or speaks for no file, and names it. `fourier config show` lists the rows. `why` and `agreed` are notes for you: the reason, and the day you said yes.

| Field | What it says |
|---|---|
| `is` | what the pack is, one word or a list (below) |
| `in` | the one category its files go to. An added category that claims files still turns down what its `unless` and lengths do |
| `never` | the categories they never go to, or `all`. Only a place you gave a sound yourself beats it (7) |
| `names` | what its numbers mean: `one`, `each`, `chords` or `versions` (3.2, "Melodic sounds") |
| `most`, `of` | the most files it may give, and how many of those a category gets |
| `style` | a style of drum loop with a folder of its own ("Drum-loop bands") |

`is` takes: `piano` or `orchestra` (sampled note by note: its own category, and a spread of its notes), `instrument` (the
spread alone), `strings`, `brass` or `woodwinds` (that section's folder, a folder an instrument), `struck` (ACOUSTIC's mallet
band), `synth` (never ACOUSTIC's, whatever its patches are named for), `percussion` (PERC's where the votes say SYNTH),
`acoustic kit`, `classic breaks`, `driven`, `copies` (of files that are elsewhere too), `maker` (a folder of packs, each one
a pack of its own), `instruments` (a maker of instruments, which PIANO and ACOUSTIC look through), and `named` (its name may lead a folder's).

The table is for facts about a folder. Where one sound belongs is an answer (`fourier review rate NAME misfiled --to PERC`), and words that
mean the same in any pack are `NEVER_IN`'s.

## 5. Naming

### 5.1 Folders

A folder name is **lead + body + traits** (`naming.py`), at most 5 units and 44 characters
(`FAMILY_NAME_MAX`); a device with a tighter path limit in `devices` lowers it.

| Part | Rule |
|---|---|
| Lead | tempo for loops, role and tempo for PHRASES, the band for HATS, CYMBALS, FX and WAVES, `rim` for SNARES, band and note for ACOUSTIC, `chord`, `electric`, `organ`, `clav` or note for PIANO; none elsewhere |
| Body | the CLAP phrase that stands out for the folder, in the top 3 for 40% of its files (`NAME_SUPPORT_MIN`); a genre, machine or instrument word needs 30% of the paths behind it (`GENRE_SUPPORT_MIN`), and an instrument in a category named for them (STABS, ACOUSTIC and the ones a library adds to `INSTRUMENT_NAMED_EXTRA`) needs half |
| Machine | a drum folder half from one machine (909, 808, SP-1200: `DRUM_MACHINES`, `MACHINE_SHARE`) takes its name, as a SUB or SYNTH folder half 303 does |
| Noun | dropped (`NOUN_DROP`: `tight-punchy-gritty`); PIANO, ACOUSTIC and WAVES keep theirs |
| Traits | measured character z-scored within the category (dark/bright, clean/gritty, snappy/soft), one word per dimension in a fixed order |
| Clashes | folders that would share a name take the trait that tells them apart, else `-2` |
| Later builds | a folder keeps its name while a pick of the last build is in it (`settle.old_folders`) |

### 5.2 Files

A file's name is decided once, in the master (`exporter.canonical_stem`): pack boilerplate
stripped (`NAME_BOILERPLATE`), FAT-safe, cut in the middle to 46 characters (`STEM_MAX`), with
`_2`, `_3` on clashes. A file tuned to C says C (`Pad_A2` +3 becomes `Pad_C3`). A file the
previous build kept claims its old name first, and every render copies the name unchanged.
`STEM_MAX` and `FAMILY_NAME_MAX` fit the M8's 127-character path: `/Samples/Fourier/` +
`08_DRUMLOOPS/` + family + `/` + name + `_2` + `.wav`.

## 6. Export DSP chain

One-shots and instruments are trimmed and peak-normalized to -1 dBFS. Loops keep their bar
length and go to -20 dBFS RMS under a -1 dBFS peak. WAVES are never trimmed. `_process_audio`,
in order:

1. **Tune** tonal one-shots to C ([Tuning](#tuning)).
2. **Mono**: KICKS and SUB always (`MONO_CATS`), and stereo whose side sits 30 dB under its mid
   (`NEAR_MONO_SIDE_DB`), which has no audible width and doubles Digitakt RAM.
3. **DC** removed when a channel's mean exceeds 1.5% of peak (`DC_FIX`).
4. **Trim** the lead at -50 dB of peak (KICKS, SNARES, CLAPS, TOMS at -40 dB,
   `HIT_LEAD_FLOOR_DB`) and the tail at -50 dB (instruments -60 dB).
5. **Fades**: 10 ms on a one-shot that ends loud, 0.5 ms on a file that starts loud.
6. **Normalize**, gain capped at +18 dB (`MAX_GAIN_DB`). Loops may have up to 3 dB of peaks
   limited (`LOOP_LIMIT_DB`).

Then:

| Stage | Rule |
|---|---|
| Too quiet | a one-shot under -38 dBFS RMS after normalizing is skipped (`QUIET_RMS_DB`; 4s exempt) |
| RMS ceiling | a one-shot's RMS is capped, gain down only (`ONESHOT_RMS_CEIL_DB`: KICKS -6 to CYMBALS -16 dBFS) |
| Format | integer PCM depth kept; float sources become 24-bit; more than two channels fold to stereo |
| Fallback | a file whose processing throws is copied verbatim as `dsp_fallback`, which fails verify |
| Phase | stereo that cancels in mono (L/R correlation under -0.8, or 10 dB lost) keeps its louder channel; drums at -0.3 or 4.5 dB. Partly out of phase is a listening call, so verify only warns |
| Leveling | in melodic folders (`LEVEL_CATS`) a file more than 3 dB off the median moves toward it (up at most 6 dB); in drum folders loud hits only come down. The manifest saves the level (`levels`) and later builds use it, so a file that comes or goes changes no other's audio |
| Rotation | drum loops and late-starting phrases ([Rotation](#rotation)) |

Processed files are cached in `~/.fourier/cache/audio` (`audiocache.py`), keyed by source,
arguments and the DSP code, and hardlinked into the master; `FOURIER_NO_AUDIO_CACHE=1` turns the
cache off. What a build reads from a loop's audio (its silence, the tempo its length gives, its onsets) is
kept beside them in `loopread.sqlite` (`loopread.py`), and read again when the file, that code or a library
it uses changes.

### Tuning

Tonal one-shots in `RETUNE_CATS` are resampled tape-style to the nearest C, at most 6 semitones,
or 3 in VOX, PIANO and ACOUSTIC (`RETUNE_MAX_SEMIS`), where further sounds chipmunk or synthetic.
The root is the note in the filename, else a chord root, else the detected pitch in SYNTH, PIANO
and VOX (`RETUNE_DETECT_CATS`). A file is tuned only when two readings (name, Sononym, pYIN)
agree within half a semitone, or one has nothing against it. A named note pYIN contradicts keeps
its pitch (`pitch_conflict`); a pYIN reading a fifth over the named note is usually its third
harmonic. A file tuned by its sound alone gets a second opinion, the YIN reading verify takes of the
finished file (`played_pitch.py`): where that puts the tuned note nowhere near a C, the sound has no
one pitch (a bell, a metal hit) and keeps its own.

### Rotation

A drum loop whose on-beat hits sit consistently 12-45 ms late (`ROTATE_MIN_MS`, `ROTATE_MAX_MS`)
is rotated onto the grid, keeping its length (`rotate_ms`); fills, swung loops and loops mostly
on the grid keep their feel. A loop or phrase that opens on 12-45 ms of silence moves to its
first sound, by a cut when that leaves it whole beats (`trim_ms`). A loop that is whole beats only
without the digital silence at its end keeps that end silent, whatever the export does to its level.

## 7. Ratings

| Rating | Effect on the next build |
|---|---|
| 4 | in, and stays: pinned in the rated category, restored after caps, picked first; on a file outside the master, in its home or the category named |
| 1 | out of every category, with its copies and the same recording in another format |
| Misfiled | never back in that category, with its copies, editions and set; it re-homes to its next candidate |
| Misfiled, for a category | also pinned in that category |
| 3 | stays if it's in, and wins when two sounds are close ([3.4](#34-budgets-and-allocation)) |
| 2 | never comes in new, nor does a copy of it, and leaves when something good can replace it |
| Filed right | no build puts it in another category, and no check of what kind of sound it is keeps it out of its own; its quality, length, notes or the room there still can |

The stars alone say what happens, whoever wrote the answer, whenever and where: each sound has one entry, its last stars and the
category you gave them in. An answer log or a ratings file from an older version reads the same way.
Stars cover the sound you rated: its exact copies, and the same recording in another format. Another version of it, like one with
"Dirty" at the end of its name, is a sound of its own, and so is another key of its patch or another note of its set.

**Where a sound belongs is another thing than how you like it.** A move, a misfiled or filed right says where, the stars say in or out, and
the last of each stands. Neither takes the other's place: stars you give a sound you moved count where you moved it, and a sound you moved
and rated 2 is a 2 there, with no place of its own. Stars given with another kind of sound say both at once: a 4 and "a snare" on a hat is a
4 in SNARES, and out of HATS. The category is the one whose kinds start with it (the log's `kinds` line). A kind no category has takes the
sound out of the one you heard it in, and the stars count wherever it homes.

A file outside the master is rated through `packs/library_ratings.py`: a byte copy of a file the
master holds, or of a rated one, rates that file. Two 4s on one recording (two editions, or two
names) both stay. Verify lets a 4 given since the build wait for the next one, and a 4 on an impulse response, a preview, a long wavetable, a file
over a minute (unless the category cuts its files), one the category's style leaves out or one for a category the master leaves empty is
refused, since no build would follow it.

**Who says where a sound goes**, the first that speaks: what you said of its place (filed right, a move, misfiled for a category); the
`never` of a packs row; the category you heard it in when you rated it 4; the rules. So a 4 in a category a row bars stays in and
goes where the rules home it. When no category takes it, verify names it and the build stops.

**Filed right** is `right` in `fourier review rate`, and an answer a listening app can send (`"rating": "right"`, for the category in `shown`). The latest
filing wins: a later Misfiled there, or one that names a category, ends it, and it ends an earlier move. Stars never move the
sound, and a filing takes the place of no star. A row's `undoes` takes back the answer it names, whatever it was, so a star must never
name a filing there, nor a filing a star. Routing still works out where the rules would put it. When that's another category, the build saves the disagreement
without a word, in `_second_opinions.json` beside the master's why logs (`~/.fourier/why/<master key>/`,
`why_log.read(master, "_second_opinions")`). It has one entry a sound, strongest first: `sound`, `out` (its place in the master, or
null), `filed`, `wants`, `rule` (an id from 3.1, or `detector` for a guess of the misfile detector, below) and `margin`, which
is how much closer CLAP hears it to the other category's sounds than to its own's (under 0: closer to its own).

A 1 beats a Misfiled, which beats a 4, and a 4 on the file itself beats a sibling's Misfiled. Every rating is
a line in the [answer log](usage.md#listening-and-rating). Live rates nothing: a build leaves old `Fourier|` keywords behind. Your own
keywords in Live, colors and the Live tags you hid follow each file to its new folder or name, matched
by its source (a file the build leaves out takes them with it). A folder's own color, keywords
and hidden tags, which Live keeps in the folder's own `Ableton Folder Info` sidecar, stay while
the build keeps the folder.
A one-category build touches only that category's folders and the sets. A sidecar with a field
Fourier doesn't read goes back whole only when every file it names is the same file at the same
path; otherwise the build names it and keeps a copy in `~/.fourier/live-tags-kept`.
Older versions had a detector that marked files CLAP heard as much closer to another category. Its stored guesses
(`answers/guesses.json`) act as Misfiled until you answer for the sound. Nothing adds to them now.

## 8. Renders and locks

`fourier render <id>` converts the master or a release to the profile's format and layout
([usage](usage.md#devices)), cached in `~/.fourier/cache/render` (`FOURIER_NO_RENDER_CACHE=1`
turns it off). A render's files share their audio with the cache, so both are read-only: save
an edit to a copy. Names are the same on every device in `devices`; elsewhere an over-long folder
gets a shorter name. WAVES are relabeled and never resampled, so the Digitakt plays them 1.47
semitones above the M8. A render moves in only when every file converted.

Rendering a release records each device path in `<publish root>/devices/<id>.lock.json`. Later
builds keep locked paths and their audio, retired files stay on the card, and a retired path is
never reused. The lock is saved right after the render moves in, so a render that fails or is
stopped leaves it as it was. A stop between those two steps leaves the lock in the render's
`.fourier-lock.json`: the next render or sync of that folder saves it first, or stops if the
lock changed since.

## 9. Derived sets

Built after every build from the manifest (`sets.py`). Set files are hardlinks to the curated
files, except leveled kit files.

**Kits.** Up to 24 kits (`KIT_COUNT`, MPC program kits aside): acoustic kit packs first (your packs table, at most
10), then up to 10 drum machines (`KIT_MACHINE_MAX`), then the most complete packs. Slots
(`KIT_ROLES`) are kick, snare, clap, closed hat, open hat, cymbal, two toms and two percs,
picked by name; a kit needs kick, snare and both hats (`KIT_REQUIRED`) and 6 of the 8 roles.
Each slot is turned down to its role's loudness (`KIT_LEVEL_DB`: kick -9, snare -13, closed hat
-16 dBFS), so kits swap without a jump, and a pick more than 6 dB under it (`KIT_UNDER_DB`) gives
way to a louder one.

**MPC program kits.** An acoustic kit pack that holds MPC drum programs (`.xpm`, `mpc.py`) gets
one of them as its kit: of the programs with a pad for each required role (a pad's role by its
hit's name), the one with the most recorded takes on its snare and closed hat. A pad's hit is
the first layer of its largest group of one dynamic (`mf`, `mf1`, `mf2`; names without a
dynamic are one group), and its takes are the rest of that group, 3 at most (`KIT_TAKES` 4 with
the hit). A program changes nothing curation decides: the pack's files get the pins any
acoustic pack gets, and its hits (`program`, `program_role`, `kit_takes` in the manifest) and
the snare's and closed hat's takes in their hit's category go through the pool as any file
does. A program's file is the pool's by its path, else by its audio: a byte copy in another
folder that took its place as a twin stands for it, in the program's kit. One the category's
length cap leaves out (`too_long`, as for any file) is kept to ride all the same, cut to the
cap with a short fade-out by the export (the why log's `cut`). The ones the folders don't pick then ride on top of a folder's picks (`rider`): a hit
in the folder it was clustered into, else the one that sounds most like it; a take with its
hit, and only then a take (`take_of`). A rider holds no seat, is named after the other new
files (a name the last build gave it stays) and stays out of the folder's level median, so
every other file is what it is without the program; one with no folder, or a full one, is
left out (`kit_unseated`). In `00_KITS` the kits are the ones a master without programs gets,
and each program pack's kit takes its pack kit's place, else follows them in pack order (it
doesn't count toward `KIT_COUNT`; 10 program kits at most, `KIT_ACOUSTIC_MAX`): its slots
take the program's hit for each role, else a pick by name, with the takes beside their hits
at the hit's level. A rider no kit copied (its pack got no program kit, or the kit has no
slot for it) leaves the master again (`kit_unused`). Only a render whose profile sets
`paths.takes` holds takes (the Squid's). A program that can't be read is skipped; a pack
without a program keeps the pick above.

## 10. Swap and publish

`fourier build --all` builds every category into `<master>.next`, then the sets, verify and
`CHANGELOG.md` (`builddiff.py`). A failed category or a verify FAIL exits 1 and leaves the master
untouched. Otherwise the master is kept as `<master>.prev` and synced in place, replacing only
changed files, so Live's indexer sees only the changes. The manifest is archived to
`~/.fourier/builds/<stamp>.json`, with the change list in `<stamp>.changes.csv`.

`fourier publish` runs verify, stages a copy, checks every `out_md5`, then renames it to
`<publish root>/releases/v<N>` and moves `LATEST.txt` forward.

### Why a sound changed

A sound stays from build to build unless changing it has a clear benefit. `fourier diff OLD NEW --record`
(`changes.py`) reads two finished builds and gives every change one reason with its evidence. It changes nothing.

| Reason | Evidence |
|---|---|
| Liked, held | your rating and its date, or the date you held it |
| Disliked | a 2 or a 1 with its date |
| Misfiled, broken, duplicate, source gone | your Misfiled rating, or what the new build's why log says. A duplicate's other copy has to be in both builds |
| Filed right | it moved to, or away for, the category you said is right, with the date |
| Decided | your own list, `--decisions`: a date, what (`in`, `out`, `rename`, `larger`, `smaller`), a category, a path or folder, and why, tab-separated |
| Fills a gap | farther from every pick of the old build than 95% of them are from each other (`GAP_SHARE`) |
| Improvement round | how many sounds had no pick much like them and now have one, the pick most like the one that left, and for a drum loop how likely you are to like each |

A sound that comes in for one of these takes the place of one that left for one, or of the pick most like it. What is
left over is a side effect: it is listed under "Put back" with what came in instead. A folder's name goes
the same way, and is only untrue when an instrument or tempo in it no longer fits. A sound you rated 4 or 3, held or decided is always put back. A category with more than 5
to put back (`MAX_BACK`, `--most-back`) exits 1.

`--summary` counts what changed by category, for builds too far apart to trace each sound.

## 11. Verify

`fourier verify` runs after every build and before every publish. It checks outcomes on the
finished master, and its own code imports none of the build's rules, so a bug in a build
helper can't pass both. It reads ratings through the shared ratings reader (`packs/ratings.py`,
which knows retired category names); `tests/test_verify_boundary.py` holds it to both. It
reads the master's audio and manifests, the why logs, ratings and the database's sample rows,
and measures the audio itself:

- the manifest against the disk and every `out_md5`, one category a source, no two files alike
  (two files in one category with the same audio only warn: two packs' copies of one cycle);
- at most 120 files a folder (4s too) and 12 folders a category (the loop categories' tempo
  ranges aside), and names and folders within the lengths the build recorded;
- KITS copies of curated files, every kit with a kick, a snare and both hats;
- no 1 and no Misfiled file where it was rated out, every 4 where it was rated, every move where you said, and every sound rated 4 in the master,
  itself or as a file with the same audio, whatever else you said of it (one given since the build waits for the next), and no
  sound rated 2 that the build before didn't have;
- every copy or note the why logs left out left for one the master holds;
- no peak over -1 dBFS, no DC, no file that cancels in mono (the drums at the drum limits), no
  click at a one-shot's edges or a loop's seam, no near-silent one-shot, every file within its
  category's length cap (4s aside) and 60 s, WAVES as long as their sources and 256 samples
  to 1 s;
- loops whole beats at their tempo and their folder's, inside the folder's range;
- tuning within its cap, and each tuned one-shot's pitch re-detected (YIN): one tuned by its
  sound fails 1.5 semitones or more off C on no harmonic interval, and a smaller miss or a
  harmonic (YIN and the build's pYIN differ on some timbres) only warns;
- few sounds left untuned because the build's reading and this one disagree (`UNTUNED_MOST`).

With `--render DEVICE` it renders into a scratch folder with the device's lock and checks the
device's format, length, path and folder limits, clipping, and every locked path with its
audio. The numbers both sides use are in `packs/limits.py`. A rule only the build's own logic
can judge (routing, naming, selection) is pinned by unit tests instead. Checks FAIL unless
marked WARN, and each lists the first 10 files (`--detail`: all of them).

## 12. Known limitations

- **Gain and dither copies**: CLAP hears a level change plus a little noise as a different sound,
  so the near-duplicate prune keeps both. Byte-identical and same-named copies still collapse.
- **Keys from audio**: a phrase's key in `phrases.csv` is only ever the one its pack states
  (`packs/keys.py`), since detected keys were too unreliable
  ([design-history.md](design-history.md#key-detection)).
