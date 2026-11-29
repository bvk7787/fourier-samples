# 005 Release and load

Key: `LOAD` · Status: draft · Principles: 2, 4

A user saves a master as a release, renders it for their sampler and loads it, and later
releases never break a project made with an earlier one.

## User stories

### Story 1: save a release (P1)

As a producer about to make music with a set, I want to save it as a release that never changes,
so that I can always go back to exactly what's on my device.

Checked on its own by: `fourier publish` writes releases/v1, and a second publish never
overwrites it.

#### LOAD-1.1 Publish saves a verified master as the next release

Given a master that passed verify, when the user runs `fourier publish --notes "..."`, then it's
copied to `releases/vN`, and `fourier releases` lists it as latest.

#### LOAD-1.2 A release never changes

Check: untested T08 (readiness/tasks.md)

Given a published release, when the user publishes again, builds or renders, then that release's
files are unchanged; only `--force` overwrites one, and never one a device uses.

#### LOAD-1.3 A dry run says what the next release changes

Given a new master and a latest release, when the user runs `fourier publish --dry-run`, then it
counts what would be added, moved, changed or removed, and exits non-zero when the plan
isn't only additions (LOAD-1.4 covers each kind).

#### LOAD-1.4 A dry run catches a removed or changed released file

Check: untested T16 (readiness/tasks.md)

Given a master that dropped one released file, changed another's audio, moved a third and has
one it can't compare, when the user runs `fourier publish --dry-run`, then it counts each,
names the move, and exits non-zero.

### Story 2: render for a device (P1)

As a Digitakt 2 or M8 owner, I want the set converted to what my device reads, so that it loads
without errors and every name fits its screen and path limits.

Checked on its own by: a render of a release for each launch device passes the device's limits.

#### LOAD-2.1 A render meets the device's format and path rules

Given a release and a device profile, when the user runs `fourier render <device> --release vN`,
then every file has the profile's sample rate, bit depth and channels, and every path fits its
length and depth limits.

#### LOAD-2.2 Names are the same on the Digitakt 2 and the M8

Given a master rendered for the Digitakt 2 and the M8, with no path lock on either or locks from
the same releases, when the user compares the renders, then each sample has the same file name
on both, because the master's names are cut once to fit the M8's path limit.

#### LOAD-2.3 A failed or stopped render leaves the previous one

Given a render that fails, runs out of room or is stopped, when the user looks, then the
previous render is as it was, and the next render or sync finishes a swap that was cut off.

#### LOAD-2.4 It loads on a Digitakt 2 through Transfer

Check: manual each release: a release's render dragged into Elektron Transfer loads on a Digitakt 2, and a project made with it plays after the next release loads

Given a render for `digitakt_2`, when the user drags its category folders into Transfer, then
the Digitakt 2 shows and plays every folder.

#### LOAD-2.5 It loads on an M8 through sync

Check: manual each release: a release synced to an M8 card plays in a song, and the song still finds its samples after the next release syncs

Given a render for `m8_tracker`, when the user runs `fourier sync m8_tracker /Volumes/M8`, then
the M8 finds the files under `/Samples/Fourier`.

### Story 3: keep projects working across releases (P1)

As a producer with songs on my sampler, I want later releases to keep every path an earlier one
put there, with its audio, so that no song loses a sample.

Checked on its own by: render v1, build and publish v2, render v2: every v1 path is in v2 with
the same audio.

#### LOAD-3.1 A rendered release locks its paths

Given a release rendered for a device, when later builds and releases happen, then every path in
that render stays, with the same audio, and a retired path is never reused.

#### LOAD-3.2 A render dry run catches anything that would break a lock

Given a render that would leave a locked path without its audio, would copy locked audio again
under a new name, or uses a profile whose format or card folder changed, when the user runs
`fourier render <device> --dry-run`, then it says so with counts and the first paths, and exits
non-zero. A locked file the master moved, changed or dropped is kept from its release, so it's
safe.

#### LOAD-3.3 New-only copies just what the release added

Given v2 rendered with `--new-only`, when the user opens `<render>-new-in-v2`, then it holds only
the files v2 added, in the same folders, ready for Transfer.

#### LOAD-3.4 Renamed library folders keep their locked paths

Given a pack folder renamed or the library moved, when the user builds and renders, then locked
files keep their paths and new files get new ones.

### Story 4: sync an SD card safely (P1)

As an M8 owner, I want sync to copy only what changed and never delete what isn't Fourier's, so
that my songs and the M8's own edits survive.

Checked on its own by: sync to a card with a song and an edited sample keeps both.

#### LOAD-4.1 Sync copies a finished render only

Given a render that didn't finish, when the user runs `fourier sync`, then it refuses; given one
that did, it copies only what changed, without `._` files.

#### LOAD-4.2 Sync keeps files the device changed

Given a file the M8 changed on the card (saved slice points), when the user syncs, then it's
kept and listed, unless `--overwrite-changed`.

#### LOAD-4.3 Delete removes only Fourier's unchanged files

Given `fourier sync --delete`, when files on the card weren't put there by Fourier or were
changed, then they stay, and anything unexpected stops the sync.

## Requirements

- **LOAD-FR-01** Every device value comes from the profile, and every profile value cites its
  manual or says it's a convention or unverified (LOAD-2.1).
- **LOAD-FR-02** A lock records each path with its audio's hash and format (LOAD-3.1,
  LOAD-3.2).
- **LOAD-FR-03** A render swaps into place by rename, and a card holds a `.fourier-card` marker
  that sync checks (LOAD-2.3, LOAD-4.1).

## Success criteria

- **LOAD-SC-01** Zero locked paths change between consecutive releases on the maintainer's
  devices.
- **LOAD-SC-02** A render of a full release for the Digitakt 2 takes under 15 minutes on an
  Apple Silicon Mac.

## Edge cases

- Transfer never overwrites a file of the same name (Digitakt 2 manual, pp. 10-11), so a
  replaced load means deleting the folder in Transfer first.
- A path that differs only by letter case is the same path on the device.
- A device the master wasn't sized for gets names cut per folder.

## Open questions

- [NEEDS CLARIFICATION] How many characters of a name the Digitakt 2's browser shows (open
  hardware check in the maintainer's notes); until then LOAD-2.1 checks only the manual's limits.
