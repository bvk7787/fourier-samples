# Changelog

All notable changes to Fourier Samples are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) (before 1.0, a minor version may
change the CLI or the config).

## [Unreleased]

### Breaking changes

- **Your picks stay put.** A build after the first keeps every sound, folder and name until you ask for a change. A new 4 gets a place, and at most one sound you haven't rated leaves for it. A new 3 teaches and takes only an open place. A 2 leaves when another sound can take its place, a 1 leaves, and a sound you rated 3 or 4 never leaves to make room. One new rating of a drum loop used to move many others. New packs only fill empty places. Rules that say there are better sounds turn new files away, and `FOURIER_SWEEP` applies one to the picks you have. Files with exactly the same audio are one sound: your last rating of any of them counts for all, and the one already picked stays. [Curation](docs/curation.md#34-budgets-and-allocation)
- **The Squid Salmple's bank sets are new.** Every set uses one channel layout that follows the module's output pairs (1-2 breaks, 3-4 a kit's snare and hats, 5 its kick and 6 vox, all drum bus material; 7 texture and 8 tonal, the melodic pair) and one CV map (CV 1 the cue set of channels 1 and 2, CV 4 the fill macro, CV 2 and 3 free). The sets are `F-Scene` (16 complete scenes over three tempo bands), and the parts bins `F-Brk` (breaks from 80 to 152 BPM, two of one tempo and length a bank), `F-DnB` (the same from 153 to 185 BPM), `F-Kit` (a kit on 3-5), `F-Drum` (a full kit, one drum a channel) and `F-Tone` (vox, texture and tonal). `F-Jungle`, `F-Melody` and `F-Brk5` are retired, and `F-Kit` keeps channels 3-5 with the kick moved from 3 to 5. On a stick synced with 0.2.0, `fourier sync squid_salmple <stick> --delete` removes the retired sets; a bank the module saved inside one stays whole, and so does its set. Without `--delete` they stay beside the new ones. A templates file of your own keeps working; to use the layout, start a copy from the package's again.

### Removed

- **`fourier setup` is gone.** The [README](README.md#your-library) has what it did: two commands that install CLAP, and a `fourier.toml` of two lines. A config you already have works as before, and `fourier doctor` still says what's missing.
- **`fourier open` and `fourier config edit`,** with the beginner's guide. Your folders are in the README's table, `fourier.toml` is a text file, and `fourier why` explains one sound.
- **The `providers` setting.** Builds use Live's tags whenever the database holds them.
- **Messages for settings that went in earlier versions** (`preset`, `retune`, `loudness` and others). In `fourier.toml` such a line is ignored with a warning, and in `[advanced]` it stops with one line, as any unknown name does. Curly quotes in a config aren't read as straight ones any more.
- **The settings `size`, `tempo`, `categories`, `vendors` and `sources`.** Builds always use one set of values: the budgets scaled down for a small library, loop folders from 85 to 180 BPM, every category, the first folder under the library as the maker, and at most 40% of a category from one maker. `devices` stays, and so do an overlay's `advanced:` rules, `PACK_HOME` and `FAVORED_SOURCES` among them. A line for a removed setting is ignored, with a warning. A library whose first folders aren't makers is capped by those folders now. [Settings](docs/usage.md#settings)
- **The `generic_sd_card` and `generic_folder` profiles are gone,** with the guide to making your own. The profiles left are the four devices Fourier is used with. Overriding one in `~/.config/fourier/devices` works as before. A `fourier.toml` that names a removed profile stops with one line. [Device profiles](docs/device-profiles.md)
- **The `00_SLICE` folder.** It held copies of drum loops already in `08_DRUMLOOPS`, and every device can slice those itself. No other folder's number changes. The next build takes `SLICE` out of the master, a render of an older release leaves it out too, and `fourier sync --delete` removes it from a card. Paths a device's lock already has stay, as every locked path does. `loops.csv` still says how cleanly each loop slices (`slice_clean`, now always on at most 64 slices); its `slice_ready` column is gone. So are the setting `SLICE_MAX` and a device profile's `audio.max_slices`: take them out of a config or profile of your own. [Curation](docs/curation.md#9-derived-sets)

### Added

- **A folder keeps its loudness from build to build.** One sound coming or going used to shift the folder's median and change its neighbors' audio. The manifest now holds each folder's level. [Curation](docs/curation.md)
- **One log of every answer.** `~/.fourier/answers/log.jsonl` holds each rating, misfile, hold and undo as a line that is never changed. `fourier review log` takes in the listening apps' new answers, names them, and compares the store it works out with `ratings.json`, field by field. Builds still read `ratings.json`. [Usage](docs/usage.md#listening-and-rating)
- **`paths.pool_prepare`** in a device profile fits sounds to the device as they're rendered: only tuned subs, long recordings clipped or looped, single cycles built into wavetables. The Squid's Pool can hold every category this way. The master doesn't change. [Device profiles](docs/device-profiles.md)
- **`fourier sync` loads your frozen sets with the render.** An export in `<renders>/<device>-sets` goes to `Fourier-Sets` beside the card folder. Files the device changed are kept, `--delete` leaves the sets alone, and an export of another version than your list or recipe is frozen to stops the sync before it copies anything. `--no-sets` leaves them out. [Usage](docs/usage.md#loading-a-device)
- **`fourier sets export`** writes frozen scenes and kits as folders of stereo, full-length WAVs for a sampler or a DAW, at the tempo, tuning and balance they were chosen with. [Usage](docs/usage.md#frozen-sets)
- **Frozen sets.** `fourier sets freeze` copies every sound your Squid scenes or Samples II kits use into a folder of its own, with your list or recipe and each sound's hash, library file and release. `frozen: my-scenes/v1` renders it without the release or the library. `fourier sets update` makes the next version and shows what changes. [Usage](docs/usage.md#frozen-sets)
- **A Squid Salmple bank set can be your own list of scenes.** A template with `list: squid_scenes.yaml` writes a bank for each scene, with the sounds you name, from the release you name. Breaks are stretched to the bar, sounds are leveled by kind and held voices loop while the gate is high. [Usage](docs/usage.md#the-squid-salmple)
- **`fourier diff OLD NEW --record` says why each sound changed.** A sound stays unless changing it has a clear benefit: you rated, held or decided it, it was misfiled, broken or a copy, or the new one fills a gap. The rest are listed to put back, and more than 5 in a category fails. [Curation](docs/curation.md#why-a-sound-changed)
- **`fourier review hold LIST`** keeps picks you agreed to without rating them. New packs can't push one out, a low CLAP score can't refuse it, and it teaches nothing. A 2 on another key of its patch doesn't count against it. `--release` lets them go. [Curation](docs/curation.md#listening)
- **Two sounds you like never knock each other out.** Two takes that sound almost alike both stay when you rated them 4 or 3 or hold them, unless they're one recording. [Curation](docs/curation.md#listening)
- **Sounds you rated 4 or 3 stay when the library grows.** New packs bring new candidates, and a synth or a loop you like could lose its place to them. Now it's the last to go. A rule can still take one out. [Curation](docs/curation.md#listening)
- **`PACK_MOST` sets the most files a pack may give**, all categories together, for a big pack you haven't rated yet. You can set some categories' share yourself. A library rule. [Curation](docs/curation.md#listening)
- **`LOOP_STYLES` gives a style of drum loop its own folder**, like garage, at any tempo and with every loop kept. A library rule. [Curation](docs/curation.md#drum-loop-bands)
- **`CLASSIC_BREAK_TEMPOS` splits the classic breaks by tempo**, with the range in each folder name. A library rule. [Curation](docs/curation.md#drum-loop-bands)
- **A file name an unzip scrambled is put right in the build**, like a hard space that came out as two odd characters.
- **`BAND_SHARES` sets how a category divides over its bands**, like fewer live phrases or FX sweeps. A library rule. [Curation](docs/curation.md)
- **`NEVER_PICK` names files never to pick**, such as other copies of a recording you rated low. Your ratings of them still count. A library rule. [Curation](docs/curation.md)
- **`DRIVEN_RE` names packs whose clipping is their sound**, like 8-bit samples, so it doesn't leave them out. A library rule. [Curation](docs/curation.md#listening)
- **`NEVER_IN` takes `"*"`** for folders no category should use, like whole CD tracks you also have in pieces.
- **A break's own slice points reach the device.** A drum loop whose file has cue markers keeps them on the Squid Salmple, in place of one marker an 8th note. The bank sets keep the 8ths, so a bank's two breaks stay in step on CV 1. A Pool break you already have with such points gets them at the next render, so its cue set numbers change once.
- **A patch is taken at a useful note.** One file a patch in the melodic categories already came nearest a middle key, when its name stated one. Numbered files now go by the notes they play, and an earlier pick far from that key gives way to a nearer one, unless you like it. Velocities are read however a name writes them ("V30", "vel90", "FFF", a hex pair), so a patch sampled at eight levels is one. [Curation](docs/curation.md#listening)
- **`PATCH_NAMING` says what a pack's names mean**, a library rule for packs whose numbers, chords or processed versions don't follow the rest. [Curation](docs/curation.md#listening)
- **A sound `NEVER_IN` keeps out of a category is offered to its next best one**, where it used to go nowhere, and a name in `NAME_RESERVED` goes to its category whatever the votes say. `fourier why` says so.
- **Of two copies of one sound, the one you rated best stays.** Before, the longer one did.
- **A sound tuned by ear is checked at the pitch it will play too.** A rough sound with no steady pitch could read as one once tuned, and stop the build.
- **`SLOW_LOOP_SHARE` keeps a least share of the drum loops for the ones under 110 BPM.** A library rule. Room follows your ratings by tempo, and ratings of breaks left slow grooves almost none. [Curation](docs/curation.md)
- **`NEAR_COPY_COS` takes one of a drum machine's near copies.** A library rule, `{KICKS: 0.95}`: a new hit that sounds that close to a pick stays out when both are of one machine or one pack. `NEAR_COPY_MACHINES_EXTRA` names more machines. [Curation](docs/curation.md)
- **`parts` shares an added category out by kind:** a list of `{match, keys, most}` in its `engine` table, which takes a kind's patches at more than one key and sets the most of a kind. [Adding a category](docs/curation.md#adding-a-category)
- **Fourier listens before it picks.** A build used to spread its picks over everything a name or a tag let in. Now two small models, taught by your own library's clearly named files, hear every candidate. Drum hits: the surest come first and doubtful ones only fill. Basses, synths, stabs, pads, keys and acoustic sounds: the wrong kind goes, each patch gets one file instead of one a key, and basses and synths that move come before ones that sit still. A folder that names a kind of sound (Bass, Chords, Percussion) is believed over a file's name or tag. Loops and phrases stay out of SYNTH, and a kick with another drum in it is taken last. Rim shots get folders of their own in SNARES, and electric pianos, organs and clavs in PIANO. `fourier why` gives the reason for every file left out. A library too small to teach the models builds as before, and nothing is shipped or shared. docs/curation.md, "Listening".
- **Drum picks spread evenly over your library's sounds.** The surest hits are crowded (one drum machine can be hundreds of files), and the picks used to be as crowded as the files. Now each pick is the hit that brings the most sounds closer to one, no source folder counting for more than 40, with every other rule as before. `UNUSUAL_SHARE`, a rule for an overlay's `advanced:` table, sets part of a drum category aside for hits Fourier is less sure of. docs/curation.md, "Listening".
- **`fourier review import --teach`** gives builds your taste without choosing for them: drum loops learn from the ratings, every category breaks ties by them, and no 4 is kept in, no 1 left out. A 2 counts against the other keys and takes of its patch too.
- **`fourier review unpin`** turns the 4s, 3s and 2s you already gave into ratings that only teach, and takes the category off each Misfiled that named one. The store as it was is saved first. The tags Live still shows come off, and one a build carries over never pins the sound again; a tag you give after that counts.
- **An added category can claim files, cut long ones and take one a patch.** Three `engine` settings for an overlay's `add_categories`: `claims` (regexes on the path and Live's tags, and a length), for sounds no label finds, like drones or real orchestral instruments (no other category takes them); `cut_to`, which takes a file of any length and exports its steadiest seconds, faded; and `patch_key`, one file a patch, nearest that key. docs/curation.md, "Adding a category".
- **`NEVER_IN`, a library rule** for an overlay's `advanced:` table: what a category never takes, by a regex on the path and Live's tags.
- **SoundForce Samples II kits.** `fourier render samples_ii` builds the kits in your recipe, `~/.config/fourier/samples_ii_kits.yaml`: one folder a kit, five channels (kick, snare, closed hat, open hat, ride) of recorded takes for the module's `multi_sample_locked` mode. Takes come straight from the library, by file pattern or cut from one long recording, and are matched in level, tone and pitch, since the module plays every hit at full level; doubled hits, copies and half-open hats stay out, long kicks and snares are shortened, and kits play at one loudness. `samples_ii.kits.json` beside the device path locks keeps each kit's takes when the library grows. The render also writes the stick's `settings.txt` (firmware 2.0), so no setting has to be made by hand. The master, builds and other devices are the same as before. docs/usage.md, "Samples II kits", has the recipe and how to load them.
- **Samples II kits from packs with one hit a strength.** `level: {snare: 3, hat: 3}` in a kit's recipe takes that many of a drum's hardest hits and turns each up to the hardest one's level, for packs made for velocity, which have no matching takes. Kits without it keep their takes and sound.
- **Three more Squid channel roles for a templates file of your own.** `shadow` plays the bank's first break again with a cue set per 8th (per beat in a long loop) that stops at the next one, so with `cue_random` it drops short pieces of the break under itself. `shots` lays vocal one-shots and impacts end to end, a cue set each. `atmos` takes pads and FX with no note in their name or tuning, without risers and impacts, to loop under a tune. A scenes set takes all three; a shadow follows its scene's break and is never locked. The package's templates don't use them, so its bank sets are the same as before.
- **A loop's tempo from its REX2 file.** Packs that ship each loop as a WAV and a REX2 file often name neither with a tempo, and an analyzer's guess can be half, double or plain wrong. The scan reads the tempo and length in each `.rx2` header and gives the tempo to the pack's sound file of the same name and length. The loop is filed at it, never folded, unless its name or folder states one; Sononym's and Fourier's own readings come after. Nothing in a library without REX2 files changes.
- **The scan says when Live hasn't seen a pack.** With Live in use a drum loop needs Live's tag, so packs added since Live last indexed the library were left out without a word. The scan now names the packs whose files all lack tags and how to get them.
- **Room follows your ratings.** Once 60 drum loops are rated, with 15 liked (4 or 3) and 15 not, the tempo ranges share the drum loop budget by how likely you are to like their loops, read from your ratings by tempo, vendor, pack and sound, in place of how many loops they hold. Each folder picks from a shortlist of its likeliest loops, spread by sound, and a loop of the last build that your ratings speak against gives its place up. The sound, a small model of what you liked, counts when it ranks your ratings well on packs it never saw, and no pack gives more than 20% while others can fill the rest. Nothing to set, nothing stored, and with fewer ratings a build is the same as before.
- **Ratings from 4 to 1, with notes.** `fourier review rate` and `review import` take 4, 3, 2 and 1 (or keep, good, fine and drop). 4 and 1 are the Keep and Drop there were. A 3 goes ahead of the unrated sounds in its folder, the previous build's included, and a 2 is taken only where they leave room; neither passes a quality check or changes a category. `--note` (a `notes` column in a CSV) stores a few words with the rating, and `fourier why` shows both. `review score` counts 4s and 3s as kept, and says when a category's Keeps pass a quarter of it. A master built with no 3s or 2s is the same as before.
- **Rate any scanned file, in the master or not.** `fourier review rate` and `review import` look through the library when no file of the master matches: a Keep joins the next build in the category the last one filed it under, or the one `--to` (in a CSV, `category`) names, and a Drop stays out of every build. A byte copy of a file the master holds rates that file. A Keep no build could follow (an impulse response, a preview, a file over a minute) is refused with the reason, and `fourier why` says a Keep given since the build is waiting for the next one.
- **Squid scenes keep their picks across releases.** A release render saves `squid_salmple.scenes.json` beside the device path locks: each scene bank's files by source. The next release keeps them, refills only a channel whose file left the master (from the same role and tempo band, else leaves it empty with a WARNING), and only adds new scenes after the locked ones. A file `--max-mb` leaves out of the Pool, a lowered `banks` or a changed layout doesn't lose a pick: the first two keep it in the lock for the next release with room, and a channel whose role changed is refilled. It's saved with the render, once it's in place; a render of the master reads it and never writes it, and `render squid_salmple --release vN --dry-run` says how many scenes it would keep, refill and add.
- **MPC program kits.** An acoustic kit pack (`KIT_ACOUSTIC_PACKS`) that holds MPC drum programs (`.xpm`) gets the kit of the program with the most recorded takes on its snare and closed hat, in place of the kit picked from its files, under the same name. The master is the one a library without programs gets, plus the program's hits and the snare's and closed hat's takes (a pad's other layers of the hit's dynamic, 3 at most) that its folders didn't pick, which ride on top of a folder's picks and take no other file's place. The kit fills each slot with the program's hit for that role (a role the master lacks a hit for is picked by name as before) and doesn't count toward the 24 kits: it takes its pack's kit's place, else comes after them (10 program kits at most). A program's file too long for its category rides cut to the category's length cap with a short fade. A take's manifest entry names its hit (`take_of`), and `00_KITS` holds the takes beside their hits at the hit's level. Every other kit is the one it would be without programs, and a riding file no kit uses (its pack's program kit isn't made, or has no slot for it) leaves the master again. A program that can't be read is skipped, and a pack without one is built as before.
- **`paths.takes` in a device profile.** Only a render whose profile sets it holds a kit hit's takes; the Squid Salmple's does, so its kit channels can play them. Every other profile leaves them out of the render and its path lock, and renders as before.

### Changed

- **Taking a `Fourier` tag off in Live no longer clears the rating.** A tag that's gone looks the same as a lost sidecar, and a build after one could clear every rating Live showed. Now the rating stays, the build says how many files lost their tag, and it writes the tags again. To clear a rating, run `fourier review rate "<name>" clear`: it now works on a rating given in Live too, and takes the tag off. A new tag or a different one still counts, and a rating you gave with `fourier review` keeps its date, category and `--set` when its tag only repeats it. [Curation](docs/curation.md#7-ratings)
- **A rating follows its file to a new name in a library scanned long ago.** Fourier used to know most files in such a library by their first 8 KB, which another file can share. A scan now reads in full every file you rated, taught with, hold or bar, and every pick in the master, once each, so the first scan after this update takes longer. No rating or analysis changes. And when another file takes a rated file's old path, the rating goes with the sound, if one other file still holds it.
- **`sources.favor` (`FAVORED_SOURCES`) nudges the melodic categories only** (the note categories, VOX and PHRASES). A pack you like for its synths no longer gets a head start in the drums.
- **Sounds that were lost before they were heard.** Shakers, tambourines, cabasas and maracas named so, or in a folder named so, go to PERC (HATS took them, then refused them by ear), where they get 15% of the places at most. A bass, chord, drum or vocal the classifiers file as something its folder rules out is offered to the category the folder names. A keyboard whose name gives its one note is no phrase, however much it wobbles, nor is an acoustic instrument's. Clipping alone no longer keeps a drum loop out. A drum loop nothing gives a tempo takes the one its length makes, when its hits sit on the 16ths of whole bars. And `KIT_ACOUSTIC_SHARE`, a rule for an overlay's `advanced:` table, keeps a least share of a drum category for acoustic kit packs. docs/curation.md.
- **A sound with no one pitch keeps its own.** A bell or a metal hit gives two pitch readings two different notes; the build tuned it by one, and verify, reading the other, then stopped the build. It now asks for the second reading first and leaves such a sound untuned.
- **An MPC program kit's open hat rides in an open-hat folder,** where it could land among closed ones that sounded closer and stop the build at verify. With no open-hat folder it's left out, and `fourier why` says so.
- **verify fails a build that gave up tuning more than a quarter of a category's sounds that it tunes by ear.** A few bells are normal; many mean the tuning went wrong.
- **Smaller PIANO and ACOUSTIC budgets** (200 and 150, from 350 each), now that a patch counts once. The vendor cap's draw goes by file name, so a vendor's other files keep their places when some come or go.
- **A loop's stated tempo is never folded.** A tempo the file or its folder states (an "83bpm" break, a "Breaks 73 BPM" folder) is where the loop is filed, with its bars counted at that tempo, on any path; drum loops and phrases alike. A slow break from a jungle, dnb or breaks path used to be doubled (83 to 166), and a folder's tempo folded like a detected one. Folding by octaves now only bounds a detected tempo's half or double misread; a bare number in a name ("_087", maybe a take number) still folds as before. On the maintainer's v3 master this files about 80 loops at their stated tempo, mostly in the 60-85 BPM drum-loop folders, where they sat in the 145-175 BPM ones. A device lock keeps their paths on a synced card, while their slices and Squid markers follow the stated tempo. A Squid scenes lock written before this keeps a scene whose break is one of them, so that scene's two breaks can then count bars at different tempos until it's refilled.
- **Squid kit channels vary the hit instead of swapping the drum.** The snare and hat channels hold the kit's hit and up to 3 recorded takes of it (an MPC program kit's round robins, below), and the random cue set picks among those, the way a round-robin kit plays; a hit without takes plays alone. They used to hold the kit's claps, toms and percs or its open hat and cymbal too, which random cue sets played as often as the hit. Those stay in the Pool. A locked scene keeps its hit and takes its takes as the master has them. docs/usage.md shows a module-side patch for per-hit variation on kits without takes.
- `fourier verify` on a Squid stick lists a cue chunk after the audio as INFO, where it warned: ALM's own downloadable banks put it there in loops with markers.
- The Squid profile's 64 cue sets are no longer marked unverified: firmware v88, v125 and v141 and SquidManager all give 64.
- `fourier tools squid-check` and the sync's 256-entry check count macOS's `._` WAV files in a Pool folder, since whether the module lists them is unknown.
- **Squid bank channel files are named for what they hold:** role letter, channel and a break's tempo, then the Pool name (`B1_174_Amen.wav`), so the 8 characters the module shows tell a bank's channels apart.
- **A Squid break bank's two choked loops have one length.** Its breaks share a tempo and a bar count (the bars a cut loop keeps), so CV 1's cue set lands on the same beat of both; tops loops stay out of break channels, where a choke cut them against the break. Scenes pair their breaks the same way.
- **Squid tone channels go round the library.** `F-Tone` and the scenes take vox, texture (PADS and FX, two pads to each FX file) and tonal (SYNTH, STABS and PIANO) one family at a time, where the master's order spent the 99 banks on the first two or three families and left FX, stabs and keys out. A tonal channel takes the one-shots that play within C2 to C5 first, the range its V/Oct tracks. The render says how many files of each role didn't fit.
- **A Squid kit channel holds one drum.** A cue set only ever holds a take of the channel's own drum (an MPC program's round robins) or, on a break channel, a slice of its break; a hit without takes plays alone and keeps the random cue. Picking a snare or a tom by CV on one channel isn't a friendly way to play, so another drum gets its own gate in `F-Drum` (below). A scenes lock from an earlier render whose kit channel held several drums keeps its first and is refilled once.
- **`F-Drum`, a full kit one drum per gate:** 1 clap, 2 tom, 3 snare, 4 closed hat (choking the open hat), 5 kick, 6 open hat, 7 crash or ride, 8 perc, each with its takes. Snare, closed hat and kick sit on the scenes' channels, so a gate means the same in every bank. It has its own CV map: CV 4 decay on the hits, CV 2 the tom's tuning.
- **The Squid draws on more kits.** Its kit channels take the 00_KITS kits, then the kits the build's kit plan makes past its count from packs with a kick, a snare and a closed and an open hat, up to a set's 99 banks, leaving out a kit whose files are mostly an earlier kit's (the plan can name a 00_KITS kit another way). Those play at their pack's level, where 00_KITS turns each slot to its role's.
- **`F-Kit` is retired and `F-Keys` is new.** `F-Kit` held `F-Drum`'s channels 3 to 5 again, bank for bank. `F-Keys` puts a keys one-shot on 6, a pad that loops while its gate is high on 7 and a synth one-shot on 8, each tuned to C and chromatic, so V/Oct plays them in key. Templates take the roles `keys`, `pad` and `synth`. Without `--delete`, a stick synced before keeps its `Set F-Kit` beside the new sets.
- **A Squid kit gate never holds a hit named for another drum** (a "perc_zorbl" filed under toms, a "tom_qzv" under perc): the master filed it there, but a gate holds one drum, so it stays off and the gate is empty. A shaker or tambourine still plays as perc.
- **Two `F-Drum` banks never read alike:** a kit name another bank of the set shows tries the name's last word, then a digit (a second `acmew` reads `mixta`).
- A template takes `{kit}` once, and a scenes template takes no `keys`, `pad` or `synth` channel (a scene has no picks for them). A profile's `paths.pool_family_max` names only categories its `pool_categories` keeps.
- **`F-Drum` banks are named for their kit** (`909 07`, `{kit}` in a template's `bank`), and the kits filling the most gates come first. A gate a kit has nothing for is logged as such, where the line said the master had nothing for it.
- **A Squid bank channel's name gives 6 of the 8 characters the module shows to what it holds:** its role's letter and channel, then the Pool name (`B1amen_b`), where a break's spent 4 more on `_174_`, which the bank's name already says.
- **`F-Brk` and `F-DnB` reach more of the library:** within a tempo, banks with a break rated Keep come first, then the tempo's families in turn, where they took the master's order and spent a tempo's banks on its first family or two.
- **Scene kits follow the scene's tempo.** A new scene takes the kit the fewest new scenes have, and among those one whose packs' loops sit in its band first, so a pack made for house doesn't land in a jungle scene while another kit is free. A kit whose packs have too few loops takes its tempo from the scenes template's `kit_tempos`, a pattern on its name (the package's: drum machines for house and techno, the sampling drum machines for hip-hop).
- **Squid breaks are sliced in 8th notes,** where it was one slice a beat (every 2nd past 63, so an 8-bar loop still gets one a beat), and **a bank's slices play through to the loop's end:** a trigger plays on from its slice until the next trigger or the choke, the way a start-point retrigger does, so one channel is both the loop and its chops.
- **Squid sampler bins:** `F-Wave` (wavetables built from WAVES folders, 64 cycles of 337 samples so a quantized channel plays C3 at 0 V; two gate-looped note channels and one running free, ALM's own recipe), `F-Chop` (vocal one-shots packed for a random pick, a VOX loop cut at its onsets for CV to pick the word, a sung note tuned to C), `F-Rise` (a riser that E-Triggers its impact as it ends, its cue sets every length ending on the drop, and a reversed crash swelling into its own hit) and `F-Rec` (one bank of empty channels set up to record into: a resample buffer, a gate looper and a takes channel). Templates take the channel keys `loop`, `xfade`, `reverse`, `level`, `attack`, `decay` and `e_trig`; a scenes template takes none of the sampler roles.
- **The Squid's Pool is curated for a 4 GB stick** (`paths.pool_categories` and `paths.pool_family_max`, new in device profiles): the drums, breaks, stabs, pads, synths, keys, vox and FX a channel takes on the fly, 24 files a family folder (breaks keep every loop), the ones rated Keep first and then each pack in turn. Wavetables, and what a cap leaves out, are still rendered for the bank sets, which keep their own copies, and leave the Pool; the SLICE set (the Digitakt's slice grid: the Squid's breaks carry their own markers), SUB, PHRASES, ACOUSTIC and BIRDS aren't rendered for the Squid at all. On a real library the render drops from about 3.5 GB to about 1.9 GB, with the Pool at 1.2 GB. `verify --render` expects only what the Pool keeps.
- `fourier tools squid-check` calls a file of up to 524,288 frames (11.89 s) near-11-s (WARN), where it was too-long (ERROR) past SquidManager's 524,287: the stick that ships with the module holds 16 such files, and the module loads them.
- **Squid Pool names are lower case** (`paths.lowercase_names`, new in device profiles): the Pool lists a folder alphabetically and where case puts a name is unknown, so family folders and file names are lower case and list in the order Fourier expects. Category folders keep theirs.
- **A loop cut to the Squid's 11 s keeps a power of two of its bars** (an 8-bar loop at 170 BPM keeps 4, where it kept 7), so it lines up with a 16-step pattern when it loops. Its Pool file changes on the next sync.
- The Squid scenes' middle tempo band is 118 to 140 BPM (it was 125 to 140), so house tempos count in it.

### Fixed

- **A build stops when it can't read what it starts from.** With a damaged copy of the previous build it carried on without it, and picks could change with no word. Damaged ratings, and a database error part way, could be passed over too, and with them the Keep on a file you had moved. Now it stops and names the file. A home with none of them yet builds as before.
- **A build that is killed leaves no worker processes behind.** They stayed, each holding its memory, until you ended them by hand. Now they end within seconds, a forced kill included.
- **A sound whose name changes only in how an accent is stored stays in the master.** On a Mac's disk "é" as one character and as "e" plus an accent are one name, as "ß" and "ss" are, so putting a new build in place could delete the file. Names that differ only that way, or only in case, are renamed instead.
- **A render keeps a file's level unless it would clip.** Resampling for a device can lift a flat-topped file past its own peak, and the render turned every such file down to it, headroom or not. Now only a file that would clip is turned down. A render made again has some files louder than the last one, on locked paths too.
- **A folder named for an instrument holds it.** The name check knew "sax" and not "saxophone", nor tremolo, spiccato or pizzicato, so a folder of mixed strings and brass could be called "saxophone note". In STABS, ACOUSTIC and the categories you add to `INSTRUMENT_NAMED_EXTRA`, an instrument in the name now has to be at least half the files. [Curation](docs/curation.md#51-folders)
- **A drum category over its budget gives up the hits you'd rate 4 or 3 last.** A rebuild gave places to the previous build's hits without looking at those ratings first.
- **Kicks, hats and claps from a drum machine called TOM are no longer taken for toms.** The noise words of those categories, and a kit's kick, matched "tom" in any case; now TOM in capitals counts only after a size ("LOW TOM 3") or when the name doesn't say the category's own drum. "Tom" beside a number or an underscore ("Kick_Tom_01") counts too, as in the drum names; it used to slip by. And `fourier why` gives the reason for every file a noise word turns away.
- **Loops filed a few BPM off.** A folder's decimal tempo ("Zorbl 166.5") counts now, as a file name's does. An analyzer's guess 3 to 4% off on a one-bar loop is snapped to the loop's length like any other; it used to stay, and `verify` stopped the build when such a loop was picked.
- **A bank or patch number after a D minor is no chord:** "707 Dm1 Cabasa" read as a D minor chord, so a tonal file named so was retuned 2 semitones down by its name, with no pitch check. A minor chord's number is 6, 7, 9, 11 or 13; any other after the m is a bank or patch number.
- **`fourier releases` says when LATEST.txt is behind the newest release** (a publish whose LATEST write timed out on a cloud-synced folder left v3 in place and LATEST at v2, and nothing said so), and publish writes it whole (a failed write keeps the old one) and tries again before saying how to finish it.
- `fourier build` renames a master folder whose name changed only in case. On a disk that ignores case (APFS, FAT) it reused the old folder and then deleted the new build's files in it.
- A setting of the wrong kind ends in one plain line that says what to change, where some crashed with a bug-report file: `size = "5GB"` with every category off or weighted 0, a number in `sources.favor`, a `sources.home` that isn't a table, an infinite weight. `vendor_max = true` and a category weight above 1000 now stop, and so does a blank pattern in `sources.favor` (`[""]`, `" "`), which favored nearly every file. `size = "auto"` stops on a device profile that doesn't load, where it sized the master for the other devices.
- The Squid's break banks covered the tempos in the master's order, so the 99-bank cap could leave out the 170s, and a tempo's odd break was dropped without a word. A break set gives each tempo banks in proportion to the loops it has (one bank a tempo had given most of the 99 to tempos with a loop or two), numbers its banks in tempo order, puts an odd break with a near tempo of its length or alone, and says how many breaks didn't fit.
- `fourier sync` stops, before it copies anything, when a folder on the card it would write into is a link to a folder elsewhere: it wrote through the link and replaced files off the card.
- `fourier build` keeps the dot folders and dot files you keep in the master, such as `.git`, `.stfolder` or `.gitignore`: putting a new build in place deleted them. It still clears the `.DS_Store` and `._` files macOS leaves.
- `fourier publish` stops, before it copies anything, when the record of published releases (`releases.json` in the Fourier home) is damaged: it replaced the record with one listing only the new release, so the guards no longer knew the others. A release publish can't record is never put in place.
- A device profile that sets `paths.root` with `folder_depth` 1 stops with a line saying to raise it: the render put its files one folder deeper than the profile allows.
- A render for a device with a path limit and `files_per_folder` no longer stops when a full folder sends a file to its numbered sibling (`fam-2`): the file's name is cut to keep the longer path within the limit.
- A relative `[output]` folder in `fourier.toml` (`master = "Curated"`) stops with a line saying to give the whole path or one starting with `~/`, and `fourier doctor` lists it as a FAIL (renders included): it was taken from the folder fourier ran in, so each run could use another master. A value that isn't text stops the same way.
- `fourier tools squid-check` stopped with an error on a WAV with no marker before its 11 s (or no audio at all); it now reports the markers and goes on.
- `squid-check` called a cue or marker between 11 s and 524,287 frames an ERROR; where the module cuts there is unknown, so it's a WARN, and an ERROR only past that or past the audio.
- Reading a WAV's markers read past a cue chunk shorter than its count says, or failed; it reads the points the chunk holds.
- `render squid_salmple --release vN --dry-run` missed the pending scenes lock of a render stopped while it was moved into place; it reads that render as the next render recovers it.
- A parts bin template with break and kit channels left the kit channels empty; the kits now fill them in turn, one a bank. One with only stab channels wrote no banks.
- The Squid templates file accepted a set name a FAT32 stick can't hold (`:`, `*`, `?`, a trailing dot and the like) and `true` or `false` as a channel, choke, filter frequency or CV input; it refuses them.
- `squid-check`'s sources for markers and hidden Pool files say what firmware v108 and the manual actually state.

## [0.2.0] - 2026-12-04

Upgrading from 0.1.2: run `fourier doctor` after the upgrade. A config line that no longer works stops with one line saying what to do.

### Breaking changes

- **More removals:** `fourier tools analyze --only bpm-fix` and `--only key` are gone, with the steps that stored a folded Sononym tempo and a detected key nothing read. `$FOURIER_RATINGS`, `$FOURIER_AUDIO_CACHE`, `$FOURIER_PITCH_CACHE`, `$FOURIER_CLAP_INDEX`, `$FOURIER_CLAP_TEXT_CACHE` and `$FOURIER_TRACEBACK` are gone: `FOURIER_HOME` places the ratings, every cache and the CLAP index, and `fourier -v` shows tracebacks. An added category's `presets:` stops with one line naming the `categories` setting that does the same.
- **Sononym is required.** Without a readable Sononym database, `fourier tools scan` and `fourier build` stop before writing anything and `fourier doctor` FAILs. Add your library in Sononym, let it finish analyzing, then run `fourier setup`, which finds `sononym.db` or asks for it (`--sononym`) and writes `sononym_db`. A `providers` list must include `sononym`.
- **Presets are gone.** Fourier builds one style, breaks-acid's. `preset = "breaks-acid"` loads with a warning; any other `preset`, including the `balanced` setup used to write, stops: delete the line and use `tempo` and `categories`. An overlay's `extends` and `setup --preset` are gone.
- **Six settings.** `devices`, `categories`, `tempo`, `size`, `vendors` and `sources`. The knobs `loudness`, `retune`, `stereo`, `names`, `sets`, `fold`, `words`, `scale` and `files` are retired: set to what builds now always do, they warn; any other value stops. Delete them.
- **`[advanced]` takes only library rules.** It and an overlay's `advanced:` accept the library rules and nothing else; an overlay's `add_categories` table still adds categories. `--set` is gone. Each manifest's `tunables_hash` changes once.
- **`size = "library"` is the default, and `size = "fixed"` builds the full budgets** whatever the library's size. A config that set `"fixed"` on a small library now gets a bigger master: delete the line to keep the old size. `[advanced] LIBRARY_SCALE` is retired (`false` stops: use `size = "fixed"`).
- **SQLite only.** A home with a DuckDB database (`library.duckdb`) stops with one line: move it aside and run `fourier build`, which analyzes the library again.
- **Removed commands:** `fourier search`, `tools train`, `tools dedup`, `tools resolve`, `tools import-folder`, `devices new` and `open report`. For a device of your own, copy a package profile into `~/.config/fourier/devices`.
- **Removed flags:** `publish --force`, `--no-verify` and `--as-version`, `render --no-lock`, `build --no-loudness`, `--no-transcode`, `--per-family`, `--clap-z` and `--describe`, `why --unrecognized`, `tools analyze --only sound`, `setup --preset`, `--llm`, `--sound-model`, `--processing`, `--to`, `--master`, `--renders`, `--publish` and `--build`, and `tools db-stats --shadow`; also `$FOURIER_NO_PITCH_CHECK`, `$FOURIER_SOUND_MODEL` and `$FOURIER_DESCRIBE_CACHE`. A release is never overwritten, is cut only from a master that passes verify, and always locks its paths.
- **The fallbacks are gone:** the path and audio routing used without Sononym, the sound model (delete `~/.fourier/sound_model.npz`) and local-LLM folder descriptions (the manifest's `desc` is now empty). Builds with Sononym pick the same files.
- **The library walk is gone** (`tools scan --walk`, `--only files`, `build --allow-missing`). A build, `--no-scan` included, and doctor stop on a linked folder whose drive isn't plugged in. To build without it, plug the drive in, or remove the link and run `fourier tools scan --prune`, which forgets that pack's analysis.
- **Additive builds are gone** (`build --base`, `--only-pack`, `--since`, `--allowance`). A device keeps every file it holds through later releases by its path lock alone: `fourier render DEVICE --release vN --dry-run` shows any break, and a locked file whose release copy is missing now stops the render.
- **Databases older than schema 3** stop with one line: move it aside and run `fourier build`. Releases are read from `releases/vN`; `publish --notes` goes in the release's manifest.json, and `fourier releases recorded` and `releases import` are gone.
- **macOS and Linux only.** Windows support and the `generic_44k` and `generic_48k` profiles are gone; use `generic_sd_card` or `generic_folder`. `review import` reads UTF-8 CSV only.

### Added

- **The ALM Squid Salmple** (`squid_salmple`): every category in its Pool, mono and at most 11 s (loops cut to whole bars, breaks with beat-grid cue markers), and four template bank sets (Jungle, Kit, Melodic, Breaks 5) with cue sets, chokes and CV assignments. A sync writes only into `Pool/Fourier` and the bank sets and banks it made, and keeps a bank saved on the module whole. Pool breaks get a cue marker at sample 0, every bank has all 8 channels (an unused one holds an empty file the module loads as silence), names are plain ASCII, and a sync stops before a Pool folder would pass the module's 256 entries.
- `fourier tools squid-check <path>` reports what an ALM Squid Salmple would load from a stick, its ALM022 folder, a render or one WAV, each problem with the manual page or firmware note it comes from. It exits 1 on any ERROR and writes nothing.
- `fourier.devices.squid_meta` reads and writes the ALM Squid Salmple's per-channel settings (the `busy` chunk in each WAV). It is a port of SquidManager's MIT-licensed metadata code, byte-identical to its writer on 41 fixtures in `tests/data/squid/`.
- [docs/acceptance.md](docs/acceptance.md) lists 27 lines a release must meet, the music included, each checked on every pull request; [docs/principles.md](docs/principles.md) and [docs/review.md](docs/review.md) say what every change keeps and how it's reviewed.
- `fourier review rate <file> drop --set` (and `misfiled --set`, or a `scope` column in `review import`) rates a whole multisample set (#63).
- `phrases.csv` lists each phrase's tempo and the key its pack states (#43, #50). The why log gives a reason for every file left out, and each build lists its leavers and joiners in `<stamp>.changes.csv` (#61).
- `fourier verify` fails a master that breaks a build rule: copies left in, two notes on one C, oversized retunes, loop bar math, kit slots, ratings (#52, #69).
- `fourier sync --preview`. Syncing a master preview to a device that locks its paths warns, and `--delete` from one refuses unless `--preview` is given.
- `scripts/real_card_check.sh` (macOS) runs the card-sync scenarios on real FAT32 and exFAT disk images; run it before merging a sync change.
- Your own Squid templates: `~/.config/fourier/squid_templates.yaml` comes before the package's copy, and `fourier devices show squid_salmple` and each render name the file in use.

### Changed

- The librosa and derived analysis steps compute only what the build reads; earlier analysis is kept, and pitch readings an older version kept as files move into the readings table once.
- Setup asks only for the library, Sononym's database, devices and size, installs CLAP, and writes the config Fourier reads. Doctor gives a first build's time in one line; learned timings and the report page are gone.
- The `loop-trim` analysis step (`tools analyze --only loop-trim`) is gone: it never ran without `--all-classes`, and nothing used its result.
- One definition of "the same sound" (recording, edition, set, series) drives copies, set caps, one note per C and kits, and a Drop or Misfiled reaches every copy and edition (#62, #63, #71).
- Tuning to C goes the shorter way, at most 6 semitones, and needs two readings to agree (#49, #64). A loop takes a named tempo only when it plays whole beats at it (#50, #65).
- Hats are banded by how long they ring (#55); wavetables over 1 s (#53) and mostly silent loops (#57) are left out; FX keeps at most 2 notes of a set per folder (#54).
- `fourier demo` scans a stand-in Sononym database and builds what CI's golden builds. The analysis runs one worker per CPU, up to 6 (#92).
- CI gates a pull request on three checks and runs five more jobs after merge; the CLI snapshot is gone. The docs are about half as long.
- `fourier publish --dry-run` exits 0 whenever it can show the plan, moves and removals included, which a rebuild nearly always makes. It exits non-zero only without a master, on a master that fails verify, on a releases folder that needs fixing or a `--base` that isn't there. `fourier render DEVICE --release vN --dry-run` stays the check for a device.
- `fourier verify` checks outcomes: it measures the master's audio itself, and its own code imports none of the build's rules (it reads ratings through the shared ratings reader); `--quick` replaces validate and reads the master's records only; `--render` checks locked paths.
- `fourier doctor`'s `classifier` line is now `providers`, listing Sononym and, when its tags are in use, Live. One check in `metadata/providers.py` (`live`) says whether Live's tags are in use.
- Only `fourier setup` downloads the CLAP model. A build stops with one line pointing to setup only when it can't run without the model; otherwise it says how many new samples won't get CLAP readings and carries on. `fourier doctor` uses the same rule.
- `fourier demo` names its config `demo.toml`, so commands run inside the demo folder never read it as `./fourier.toml`. An older demo folder's `fourier.toml` is skipped with a note to rerun `fourier demo`.
- `fourier setup --force` saves the old config as `.bak` (then `.bak.2` and on) and carries over `[output]` and every key it doesn't ask about. With `--yes`, the size and Sononym database you don't give carry over too.
- Routing runs as named steps in one order, which `fourier why` also reads. Picks and routes don't change. `fourier why` numbers each rule where it acts, so drum_name and drum_folder appear in the order they run.
- librosa 0.10.2 or later is required: 0.10.0 and 0.10.1 failed every conversion. The next build reads pitch again only for files cached as having no clear pitch.
- CI installs from uv.lock (`uv sync --locked`) with a pinned uv and checks builds with a pinned twine. A release runs the fast tests before it publishes. A weekly job tests the dependency floors and the newest releases with `[clap]`, and Python 3.13 is tested.
- README and sync's hints say `fourier render <device> --release vN` for devices that lock paths.

### Fixed

- A sync to a card that ignores case or lists names decomposed (FAT or exFAT on a Mac) pairs a card file with the render's only when the card says both names are the same file. A file the user or the device made under a near-alike name (`Kiß` beside `Kiss`, `бас` beside `Бас`) is never written over, and a file the device edited under an accented name is kept.
- A Ctrl-C during a build before curation, or after the new master is in place, says what it left: it ended with a bare "Stopped (Ctrl-C)." there.
- `render --release` saves the device lock once the render is in place. A render that fails or is stopped leaves the lock as it was, and a stop between the two is finished by the next render or sync of that folder. A discarded render no longer prints DONE.
- Build, render, sync and publish lock the places they write and share a lock on the places they only read, so renders of one release run together while a build can't replace a master a render is reading, even from another `FOURIER_HOME`.
- Render files linked to the render cache are read-only, so saving into one no longer changes the cache.
- `fourier sync` compares card files by content (md5). It no longer leaves old audio on the card when a render puts other audio at a path with the same size and second, and it never replaces or deletes a card file changed in place. On a card an older version synced, files that differ from its record are listed in red until `--overwrite-changed`, which replaces only files the render still has. Each sync ends with one line on what it copied, replaced, deleted and left.
- `fourier sync --delete` removes only the folders its own deletes left empty. Your own folders, empty ones included, stay.
- `fourier sync` works for a profile with `paths.root`: with no `--from` it syncs from the folder render wrote to, and finishes a render that stopped mid-rename.
- `fourier why` reads the routing the build recorded, so it names the rule that really decided a file's home (it skipped the family, noise, FX-leak, keys and named-stab rules), says what a rating given since the build will do, and says when the master's build recorded no routing.
- The pitch cache, audio cache, archived builds and scorecards stay in the home when the ratings file lived elsewhere.
- A home, or a Sononym or Live database, in a folder whose name holds `#`, `?` or `%` now opens the right file: `build --dry-run` reads it read-only, `-j 2` works, and no database or stray file lands elsewhere.
- `fourier doctor` in a shell pointed at the demo checks what the demo needs and passes after a demo build; a demo whose database is missing or empty says to run the demo again. A `--config` file that isn't there points at `fourier --config <path> setup`. `config explain` prints what each library rule does, and `--detail` its default, its current value and where it's set; regexes and bracketed names print as they are. `devices show` prints the profile's file.
- A build no longer leaves two notes of a set on one C, misses a loop named by tempo and key (`Qzv_130_D#`), or drops a copy's keeper in a later round. Picks change where it did.
- `fourier releases` shows the notes of releases published before notes moved into manifest.json, read from the database's old `release` table.
- Verify no longer fails three things the build does on purpose (organ-named wavetable frames, retuned loop-folder files past 4 s, octave-misread set notes).
- Device safety: an interrupted master swap or publish is finished or cleaned up by the next run, render and publish refuse folders that overlap the master or a release, a failed render keeps the previous one, and `fourier sync` copies only finished renders and keeps files the device changed (#100, #101, #102).
- Sources with more than two channels fold to stereo (#99); routing, copies and sets follow the audio more closely (#44 to #76).
- First builds estimate time better and encode CLAP prompts about 5x faster, Ctrl-C stops quickly, and `build -j 2` no longer hangs on Linux (#92, #93, #107). Smaller fixes in #85 to #90 and #103.
- `--help` on any command prints the help even when fourier.toml has a mistake; the config error shows when a command runs.
- A scan or build stops with one line when Sononym's database holds no files under the library folder (another machine's database, or a library that moved), naming the database, its asset count and the folder, where it used to import nothing and build an empty or stale master.
- A file marked missing that is back at its path is unmarked at the start of the next scan or build. Before, only a file Sononym analyzed again was.
- Help for `publish --from`, `tools audit --from`, `diff`, `render --card-dir` and `devices list` names the places Fourier actually reads.
- The build spinner shows "checking and finishing" through verify instead of "0 of N categories".
- A librosa that can't import part of itself no longer caches "no clear pitch", marks files unreadable or stores partial features: the step stops with one line. If you ran librosa 0.10.0 or 0.10.1, run `fourier tools analyze --only own --force` once.
- A build keeps your own Live keywords and colors on master files and folders, following a file to its new folder or name. Writing a rating into a folder you colored or tagged in Live no longer drops the folder's color and tags. A stopped build keeps them for the next one in your home folder, and a tag file Fourier can't merge is set aside under `live-tags-kept/` with a warning.
- A rating saved with `review rate` while a build reads Live's tags is no longer lost.
- Audio cache entries, and the master files linked to them, are read-only, so an edit saved into a master file no longer carries into later builds.
- `render --max-mb` counts the Squid's bank sets: banks past the budget are left out, with a line saying so.
- `fourier sync` to an exFAT card no longer stops on a file with an accented name. It also removes the AppleDouble "._" files macOS leaves beside the folders it writes on a FAT or exFAT card (only real AppleDouble files beside Fourier's own files and folders), and never treats two render files as one because their names look alike.
- A device lock holding two names a card opens as one file stops the render with both paths and the lock entries to drop, where the sync used to refuse every time.
- A squid_salmple profile of your own that changes `max_duration_s` or `shown_name_length` now applies to the bank sets and to `fourier tools squid-check`.
- A bad Squid templates file stops `render` and `verify --render` with one line naming the file and line.
- `fourier verify --render squid_salmple` no longer stops on every render: it checks each bank's info.txt as its name.

## [0.1.2] - 2026-10-07

### Added

- The sound model's training report gives each category's precision at every confidence
  threshold, so a weak category (often SYNTH, PADS or FX) shows where its placements stop being
  trustworthy ([#3](https://github.com/bvk7787/fourier-samples/issues/3)).

### Changed

- Without Sononym, the count of samples the library's names label (which decides whether to
  train the sound model) is kept between builds and redone only when the samples, ratings,
  settings or naming rules change: about a minute saved per build on a large library
  ([#4](https://github.com/bvk7787/fourier-samples/issues/4)).
- `vendors = "auto"` is the default, as `fourier setup` already wrote it: a config without a
  `vendors` line now detects each library folder's layout instead of always taking the first
  folder as the vendor. A config that relied on the old default and wants to keep it says
  `vendors = "first-folder"`.
- The master's `manifest.json` (format 3) records each source path relative to its library
  folder, and the library folders once, with the home folder written as `~`: a manifest no
  longer repeats your home folder in every entry, so it can be shared. Fourier reads format 1
  and 2 manifests (absolute paths) as before, and builds are unchanged.

### Fixed

- Audio is read through soundfile only: a file it can't open is reported as unreadable instead
  of falling back to audioread, which is slow, decodes differently and warns about modules
  Python 3.13 removed. Every file soundfile opens decodes exactly as before
  ([#7](https://github.com/bvk7787/fourier-samples/issues/7)).
- With one worker (`--workers 1`), the pitch and event analysis steps run in this process
  instead of a one-process pool, so no worker can die under them.
- `fourier --help` lists `tools train` with the other power tools.

## [0.1.1] - 2026-10-06

### Changed

- Documentation rewritten to be shorter and plainer, with consistent numbers and American
  spelling.
- Diagrams in the README (library to device), the guide (releases and path locks) and
  docs/curation.md (the build pipeline), drawn by GitHub from Mermaid text. The README's
  terminal capture shows the demo alone.
- CI runs on Python 3.11 to 3.14 (3.14 on Linux and macOS), measures test coverage on one job,
  and type-checks the source with mypy (lenient settings for now, in pyproject.toml; the lines
  it first flagged are marked in the code).
- The workflows pin each action to a commit and check out without keeping credentials. An
  OpenSSF Scorecard workflow scores the repository's security practices weekly.
- transformers 5.10.1 in uv.lock (Dependabot): its advisories are on no path Fourier uses, and
  CLAP embeds identically with it (400 library samples and every category phrase, compared with
  5.3.0).
- Windows left the CI matrix because it doesn't work yet (fourier.toml paths, rsync, SQLite file
  locks; [#9](https://github.com/bvk7787/fourier-samples/issues/9)). The `Windows` workflow runs
  the suite there by hand.

### Fixed

- Drums and drum loops whose stereo channels partly cancel are written mono (their louder
  channel) from a correlation of -0.3 or 4.5 dB lost summed to mono, where other categories
  still need -0.8 or 10 dB. A hat or snare no longer thins out on a mono system; ordinary
  wide stereo stays stereo.
- CLAP embedded a file over 10 seconds differently on every run, because its feature extractor
  crops a longer clip at a random offset. It now hears and decodes only the first 10 seconds, so
  the same file always gets the same embedding. A library analyzed with 0.1.0 keeps its earlier
  embeddings until `fourier tools analyze --only clap --force` redoes them.
- Saving ratings to a bare file name (`FOURIER_RATINGS=ratings.json`) failed; it saves in the
  current folder now ([#22](https://github.com/bvk7787/fourier-samples/issues/22)).

## [0.1.0] - 2026-10-04

The first public release.

### Added

- `fourier build` curates a sample library into one master of `CATEGORY/family/file.wav`
  folders: 19 categories in play order (an overlay can add more), families clustered from CLAP
  embeddings and named for how they sound, drum kits (`KITS`), slice-ready loops (`SLICE`), and
  a manifest recording where each file came from and why it's there.
- Builds are deterministic, stable (a rule change moves only the files it touches) and
  resumable (`--resume`), swap in only when every category built and verify passed, and size
  the master to the library (`scale = "library"`; `files = N` and `scale = "off"` keep fixed
  budgets, `size` caps them for a device).
- The export fixes DC offset, phase-flipped stereo, clicks at the end, hot starts, long tails,
  per-folder loudness and notes a few cents off.
- Any library layout works, with or without Sononym and Ableton Live: built-in `path` and
  `audio` classifiers, your own `words` and `vendors = "auto"` stand in, cloud-only files are
  counted and downloaded when a build picks them, and the library's files are never changed.
- A sound model trained on your own library's file and folder names and your ratings (never on
  Sononym's or Live's analysis) places what no name rule recognizes, alongside CLAP's prompts;
  `fourier tools train` trains it any time, and Fourier ships no weights.
- `fourier setup` is a step-by-step wizard (or `--yes` with flags) that asks for the sample
  folders, devices and style, installs the CLAP model, can add a local LLM through Ollama, and
  runs doctor's checks and the first build; `fourier demo` runs the whole pipeline
  on a generated library.
- `fourier --help` lists 17 commands in sections, with the steps underneath in `fourier tools`;
  `doctor`, `verify`, `why`, `diff`, `search` and a report page (`fourier open report`) show
  what a build will do or did.
- Ratings (Keep, Drop, Misfiled) from `fourier review rate`, `review import` (a CSV, which the
  report page exports) or tags in Ableton Live's browser steer every build, and `fourier review`
  queues the files whose rating teaches the most.
- `fourier publish` cuts immutable releases, `fourier render` converts one for a device and
  locks its paths there, and `fourier sync` copies a render to an SD card; device profiles for
  the Elektron Digitakt 2 and Dirtywave M8 cite their manuals, with generic profiles and
  `fourier devices new` for others.
- Style presets, fifteen knobs, overlays and `--set` layer over the code's defaults (`fourier
  config show|explain|edit`); a second config can share the Fourier home; preparer plug-ins
  (`fourier.preparers`) add open formats.
- Commands that write or delete refuse folders they didn't make, and a first run's usual errors
  are one line saying what to run.
- Documentation (README, `docs/start.md` for people new to Terminal, `docs/guide.md`,
  `docs/usage.md`, `docs/curation.md`) and a skill for coding assistants
  (`skills/fourier/SKILL.md`); `fourier --version` and `python -m fourier`; Python 3.11 to 3.13
  on macOS and Linux, with Windows experimental.

The [README](README.md) has the full tour.

[Unreleased]: https://github.com/bvk7787/fourier-samples/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/bvk7787/fourier-samples/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/bvk7787/fourier-samples/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/bvk7787/fourier-samples/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/bvk7787/fourier-samples/releases/tag/v0.1.0
