# 004 Listen and rate

Key: `RATE` · Status: draft · Principles: 3, 6, 7

A user listens to the master, asks why a file is where it is, and rates files so the next build
does better. Ableton Live is optional.

## User stories

### Story 1: listen and see why (P1)

As a producer checking a new master, I want to hear each file and see where it came from and why
the build chose it, so that I can trust the set or spot what's wrong.

Checked on its own by: `fourier open report` writes a page listing every file with a player.

#### RATE-1.1 The report lists every file with a player

Given a built master, when the user runs `fourier open report`, then a page in their browser
lists every category and family in play order, with a player and where each file came from.

#### RATE-1.2 The report is written outside the master

Check: untested T09 (readiness/tasks.md)

Given the report is written, when the user looks for it, then it's in `<home>/reports`, and the
master holds only what a build made.

#### RATE-1.3 `fourier why` answers in one sentence

Check: untested T09 (readiness/tasks.md)

Given a file name or part of one, when the user runs `fourier why "<name>"`, then one sentence
says where it landed and which rule put it there, or why the last build left it out, and
`--detail` gives the rest.

#### RATE-1.4 Readings that disagree are shown

Given Sononym's reading and Fourier's own differ for a file, when the user asks why, then both
readings are shown with their sources.

### Story 2: rate without Live (P1)

As a user without Ableton Live, I want to rate files from the report or the command line, so
that my ratings shape the next build.

Checked on its own by: a rating given with `fourier review rate` changes the next build.

#### RATE-2.1 The report's buttons export a CSV that imports

Given ratings made with the report's Keep, Drop and Misfiled buttons, when the user exports them
and runs `fourier review import ratings.csv`, then each rating is stored as if given by hand.

#### RATE-2.2 `review rate` takes a name and asks when several match

Given a name that matches several files, when the user rates it, then they're asked which, and a
name that matches none is refused with what was looked for.

#### RATE-2.3 Curation follows the ratings

Given a Keep, a Drop and a Misfiled to another category, when curation runs, then the Keep
stays (even if flagged clipped), the Drop is left out and the Misfiled file goes to the named
category.

#### RATE-2.6 A rating changes the next build end to end

Check: untested T16 (readiness/tasks.md)

Given a first build, when the user rates one file Drop and another Misfiled `--to` a category
with `fourier review rate` and builds again, then the master no longer has the first and has
the second in that category.

#### RATE-2.4 A rating covers every edition of its recording

Given a file rated Drop, when the library holds byte copies, other formats or the L and R files of
the same note, then the build treats them as rated too.

#### RATE-2.5 A rated file that changed is named

Given a rated file replaced by other audio, when the user builds, then the summary says once
that rated files changed since they were rated.

### Story 3: rate in Live (P3)

As a Live user, I want to tag files in Live's browser, so that I can rate while I listen there.

Checked on its own by: Live tags harvested by `fourier review ratings` become ratings.

#### RATE-3.1 Live's tags are harvested

Given files tagged `Fourier|Keep`, `Fourier|Drop` or `Fourier|Misfiled` in Live, when the user
runs `fourier review ratings`, then those ratings are stored, and a rating given in Fourier shows
up as a tag in Live.

## Requirements

- **RATE-FR-01** Ratings live in the Fourier home, keyed by content, so a moved or renamed file
  keeps its rating (RATE-2.3, RATE-2.4).
- **RATE-FR-02** The report and the why log are never written into the master or its manifest
  (RATE-1.2).

## Success criteria

- **RATE-SC-01** Rating 50 files from the report and importing them takes under 10 minutes.

## Edge cases

- A Keep whose file is gone warns and can be cleared with `review rate --clear`.
- A CSV saved by Excel or Numbers (BOM, Windows-1252, UTF-16) imports.
- Two rows for one file that disagree: the import refuses and names them.

## Open questions

- None.
