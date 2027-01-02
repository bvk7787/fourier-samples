# What goes in each category

One short entry a category, for people and agents who check where a sound belongs.
[curation.md](curation.md) has the rules the build follows. This page says what the rules are for, so
where a build disagrees with it, the build, this page or both need a look.

Each line has a name (`TOMS.2`) to cite, and a mark for where it comes from: **said**, the maintainer's
words or answers about sounds; **code**, what the build does now; **guess**, not confirmed by anyone.
Categories a library adds, and its own exceptions, go in a private page beside its overlay.

## For every category

- `ALL.1` Judge by what it sounds like. A name, a folder or a tag is a hint, and the sound wins. `ALL.8` is the
  exception. (said)
- `ALL.2` Where two categories fit, it goes where you'd look for it while making a track: what would you
  use it as? (guess)
- `ALL.3` How good it is has nothing to do with where it goes. A dull snare is a snare. (said)
- `ALL.4` A hit with another drum under it stays with the drum that leads. A kick with a shaker on it is a
  kick. If the other drum is the louder one, it goes there. (said)
- `ALL.5` Processing doesn't move a sound: reversed, driven, long or wet, a clap is a clap. When only the
  effect is left to hear, it's FX. (said; the second half is a guess)
- `ALL.6` A flam, a roll or an echo is still one shot. A drum one-shot with a separate second hit isn't: if it
  fills whole bars it's a loop, and if it doesn't, no new one comes in. (said; flams and rolls are a guess)
- `ALL.7` Source quality counts only in a category that promises a real player, such as an orchestra a library
  adds. If you notice the sampler before the instrument (8 bits, no highs, a short buzzing loop), it's a synth
  sound there. Elsewhere grit is welcome, in `PIANO` and `ACOUSTIC` too. (said)
- `ALL.8` Where an instrument came from counts. `PIANO`, `ACOUSTIC` and an orchestra are for the real thing: wood,
  strings, reeds, tines, tone wheels. A synth's version is `SYNTH`, or `PADS` if it's slow, however well it fools
  you. A recording of the real one stays real in an old sampler, and `ALL.7` still applies. (said; a keyboard's
  built-in recording counting as a recording is a guess)

## Drums

**KICKS**: the low drum on the beat.
- `KICKS.1` Between a kick and a tom, it's a kick, unless a note is still there after the hit. Then it's a tom. (said)
- `KICKS.2` A low note you could play a bass line with is `SUB`, even with a click in front. A long synth kick
  is still a kick if its pitch falls. (said)

**SNARES**: snares, rim shots and side sticks.
- `SNARES.1` A rim is in `SNARES`, whether or not the snare rings with it, and also when it sounds like a wood
  block. (said)
- `SNARES.2` A dry wooden or metal tick with no drum in it is `PERC`: a clave, a wood block. When it
  could be a rim, `SNARES.1` wins. (said)
- `SNARES.3` Snare and clap together: the one you'd miss if it went. Can't tell: leave it. (guess)

**CLAPS**: hands, finger snaps and drum machine claps.
- `CLAPS.1` One clean tick is a wood block (`PERC`) or a rim (`SNARES`), whatever it's called. (said)
- `CLAPS.2` A burst of noise with no hands in it is a snare if it has body, or FX. (said)

**HATS**: closed, open and pedal hi-hats.
- `HATS.1` Shakers, tambourines, cabasas and guiros are `PERC`. (said)
- `HATS.2` An open hat that rings on like a crash or a ride is `CYMBALS`. Length alone doesn't show it. (said, one
  answer each way)

**CYMBALS**: rides, crashes, splashes and chinas, reversed ones too.
- `CYMBALS.1` A long metal ring with a clear note isn't a cymbal: `PERC` if you'd hit it on a beat, `FX` if it's a
  wash. (said, one answer; the second half is a guess)

**TOMS**: tuned drums with a skin, acoustic or electronic.
- `TOMS.1` You hear the hit first. A steady note with no hit in it is `SYNTH`, or `SUB` when it's low, even from a
  drum machine's tom folder. A real tom that rings for two seconds is a tom. (said)
- `TOMS.2` If you'd put it on the beat as the low drum, it's a kick. (said)

**PERC**: everything else you hit, shake or scrape.
- `PERC.1` Congas, bongos, tablas, cowbells, claves, wood blocks, shakers, tambourines, guiros, found
  objects. (said of shakers, guiros and wood blocks; the rest is code)
- `PERC.2` A short hit with no note you could name is `PERC`, even one sold as a stab. (said)

## Loops

**DRUMLOOPS**: whole bars of drums.
- `DRUMLOOPS.1` Drums lead. A bass line, chords or a full mix over drums is `PHRASES`. A stray chime or stab in
  a drum loop makes it a worse drum loop, and it stays. (said)
- `DRUMLOOPS.2` Tops (no kick or snare) and fills each have folders of their own. (said)

**PHRASES**: notes in time: a bass line, a riff, chords that change. Whole bars, but for riffs.
- `PHRASES.1` Several notes in time are a phrase, also when the file sits with the bass or synth one-shots. (said)
- `PHRASES.2` One note that moves (an echo, a slow sweep, a wobble) is `SYNTH` or `PADS`. (guess)
- `PHRASES.3` **Riffs** have a folder of their own. A riff is a tune by itself: one note after another, above the
  bass. A hook, a lick, an arp, a synth lead line. It needn't fill whole bars, so a riff as short as a one-shot goes
  there too, and not to `SYNTH`. (said; the definition is a guess)
- `PHRASES.4` It isn't a riff when it's low enough to be the bass line (**bass**, and **acid** for a 303), when notes
  sound together and change (**chords**), or when someone plays it on a real instrument (**live**). (guess)

## Notes and chords

**SUB**: one bass note, of any kind.
- `SUB.1` It's low and you'd play the bass line with it. A low note of a keyboard counts when you hear a bass
  before you hear the keyboard. (said, one answer)

**SYNTH**: one synth note, or a synth's idea of another instrument.
- `SYNTH.1` A lead, pluck, bell or key. A synth "trumpet" is `SYNTH`, or `PADS` if it's slow. (said)
- `SYNTH.2` So are a synth's organ, clav and electric piano, and the FM electric pianos of the DX7 kind, even when you
  can't tell them from the real one (`ALL.8`). (said; the FM ones follow from it)

**STABS**: a short chord or pitched hit, struck once.
- `STABS.1` It needs a pitch. Without one it's `PERC`. (said)
- `STABS.2` Up to about 4 s it's a stab, slow start or not. One that swells, or was made as a pad, is `PADS` even
  if it's shorter. (said)
- `STABS.3` A chord on keys is `PIANO` while you still hear the keys. Worked on until it's a synth, it's a stab.
  Can't tell: leave it. (said)
- `STABS.4` One note, not a chord, that isn't called a stab is `SYNTH`. (code)

**PADS**: held, soft at the front, made to sit under other things.
- `PADS.1` If you can hear a note or a chord in an atmosphere it's a pad. Air, weather, machinery and rooms with none
  are `FX`, however long and calm. (said)
- `PADS.2` A choir or vocal sound that you'd use as a pad is `PADS`. If you hear a mouth, it's `VOX`. (said; the
  second half is a guess)

**PIANO**: real keyboards, notes and chords: pianos, and the electric ones with moving parts (Rhodes, Wurlitzer,
Clavinet, Hammond, pipe and reed organs).
- `PIANO.1` A cheap, old or 8-bit recording of one belongs here. (said)
- `PIANO.2` A synth's organ, clav or electric piano is `SYNTH`. (said)

**ACOUSTIC**: real strings, winds, plucked strings and tuned mallets, one note or stroke.
- `ACOUSTIC.1` Sampled, processed and lo-fi instruments are fine. A synth's version is `SYNTH` (`ALL.8`). (said)
- `ACOUSTIC.2` Knocks, scrapes and breath with no note are `PERC` or `FX`. (guess)

## The rest

**WAVES**: single cycles and wavetables, for a sampler to loop. Nothing you'd play as it is. (code)

**FX**: what joins, colors or decorates: risers, impacts, sweeps, noise, foley, ambience, scratches.
- `FX.1` If you could play a tune with it, it isn't FX: a synth note is `SYNTH`, a held one `PADS`. (said)
- `FX.2` One clean drum hit is its drum, even from an effects folder. (code)
- `FX.3` Animals, weather and crowds are `FX`, not `VOX`. (said)

**BLIPS**: very short electronic sounds: zaps, bleeps, clicks with a pitch.
- `BLIPS.1` Under about a second and electronic. If it does a drum's job it's that drum, or `PERC`. (guess)

**VOX**: a human voice, or one through a machine: words, shouts, breaths, choirs, vocoders.
- `VOX.1` A vocoder or robot voice is `VOX`. (said)
- `VOX.2` A ringing or airy synth note that a tag calls a voice is `SYNTH` or `PADS`. (said)

## Where the build disagrees

Those that would move the most sounds first, going by one large library.

| Line | What the build does |
|---|---|
| `PHRASES.3` | There's no riff folder. Most riffs are in the `lead` role, with a full share of `PHRASES`, and one that is as short as a one-shot goes to `SYNTH`, `STABS` or `SUB` |
| `PADS.1` | Live's Atmosphere tag votes for `PADS`, and nothing asks whether there's a note in a pad or in an FX ambience |
| `PIANO.2`, `SYNTH.2` | An organ, clav or electric piano named so goes to `PIANO`, a synth's too. `synth` in the packs table bars `ACOUSTIC` alone |
| `DRUMLOOPS.2` | Tops have folders, by name only, and fills have none |
| `HATS.1` | Live's Shaker and Tambourine tags vote for `HATS` (`ABLETON_TAG_CATEGORY`), and both words are among its CLAP prompts. Only a name or folder that says shaker puts it right |
| `ALL.6` | A one-shot needs 7 onsets to be called a loop. Two separate hits pass |
| `ACOUSTIC.1`, `ALL.8` | A synth's version is barred by the packs table or by a word in the name. Other packs get through |
| `ALL.7` | No rule reads the sample rate or how much of the sound is missing. Only an overlay's packs table can say it |
| `KICKS.1`, `TOMS.1` | No rule looks for a note after the hit |
| `STABS.2` | A chord is a stab up to 4 s (`STAB_MAX_S`), even one that swells |
| `STABS.1` | A name with "stab", "hit" or a chord in it is enough. Nothing asks for a pitch |
| `SYNTH` | Its CLAP prompts include pads, stabs, a piano note and an organ stab, which belong elsewhere here |
