# 007 Make it yours

Key: `YOURS` · Status: draft · Principles: 5, 6, 7

A user shapes the master to their music and their sampler with a style, a few plain settings,
their own words for things and, if they need it, their own device profile.

## User stories

### Story 1: pick a style and a size (P1)

As a producer of one kind of music, I want to pick a style and a size, so that the budgets fit
what I make and what my card holds.

Checked on its own by: each preset builds the synthetic library and passes verify.

#### YOURS-1.1 Every preset builds and passes verify

Check: untested T05 (readiness/tasks.md)

Given any shipped preset, when the synthetic library builds with it, then verify passes.

#### YOURS-1.2 A size fits the card

Check: untested T11 (readiness/tasks.md)

Given `size = "4GB"`, when the user builds, then the master fits in 4 GB.

### Story 2: change a setting and know what it did (P1)

As a user who isn't a developer, I want plain settings with plain help, so that I can change one
without reading the code.

Checked on its own by: `fourier config explain` has plain help for every knob.

#### YOURS-2.1 Every setting has plain help

Given any knob, when the user runs `fourier config explain <knob>`, then it gives a plain line
on what it does and an example.

#### YOURS-2.2 Config show says what's in effect and where from

Given a config, a preset and `--set` values, when the user runs `fourier config show`, then each
setting in effect is shown with the layer it came from.

#### YOURS-2.3 A broken config says how to fix it

Given a config with a mistake, when any command loads it, then one line names the file, the line
and the mistake, and `fourier config edit` still opens it.

### Story 3: teach it my library's words (P2)

As a user whose packs name things their own way, I want to add a word or home a pack, so that a
thin category fills.

Checked on its own by: without Sononym, a word added with `words` labels the files it names.

#### YOURS-3.1 A word labels the files it names

Given a library without Sononym and `words = { KICKS = ["bombo"] }`, when Fourier reads the
names, then files named with that word are labelled kicks.

#### YOURS-3.2 An overlay adds a category to the config

Given an overlay that adds a category, when the config resolves, then the category has its
budget, order and names, and the curation modules see it.

#### YOURS-3.3 The build fills an added category

Check: untested T16 (readiness/tasks.md)

Given an overlay that adds a category, when the user builds, then the build fills it from the
samples it names, as it does a built-in one.

### Story 4: add my device (P2)

As the owner of a sampler Fourier doesn't list, I want to make a profile for it, so that renders
fit it.

Checked on its own by: `fourier devices new` writes a profile that `fourier devices list` shows.

#### YOURS-4.1 Devices new writes a profile that loads

Given the answers to `fourier devices new`, asked or given as options, when it finishes, then
the profile loads beside the shipped ones and `fourier devices list` names it.

#### YOURS-4.2 A profile's impossible values are refused

Given a profile with an out-of-range limit or a mistyped key, when it loads, then one line names
the file and the value.

## Requirements

- **YOURS-FR-01** Settings resolve in one order: defaults, preset, overlay, `[advanced]`, `--set`
  (YOURS-2.2).
- **YOURS-FR-02** Rules for particular packs live only in a user's overlay (YOURS-3.2).

## Success criteria

- **YOURS-SC-01** Every knob in `fourier config explain` has help a non-developer can follow
  (checked by reading, at each release).

## Edge cases

- A config typed with smart quotes loads.
- A profile whose limits leave names no room: doctor FAILs and the build stops.

## Open questions

- None.
