# 001 Install and demo

Key: `DEMO` · Status: draft · Principles: 6, 7, 8

Someone who has never used Fourier, on a Mac or a Linux computer, installs it and sees what it
does in a few minutes, before they point it at their own library or download anything large.

## User stories

### Story 1: install it (P1)

As a producer who can paste commands into Terminal, I want to install Fourier with one command,
so that I can try it without setting up Python myself.

Checked on its own by: a clean machine runs `fourier --version` after the README's install
commands.

#### DEMO-1.1 The wheel installs and runs

Check: ci package / Run the installed command

Given a clean virtual environment, when the user installs the package from its wheel, then
`fourier --version`, `python -m fourier --help`, `fourier devices list`, `fourier doctor` and
`fourier demo` run without a traceback.

#### DEMO-1.2 uv and pipx installs work on macOS and Linux

Check: gap T02 (readiness/tasks.md)

Given a Mac or a Linux computer with only uv (or pipx) installed, when the user runs `uv tool
install fourier-samples` (or `pipx install fourier-samples`), then `fourier --version` runs from
a new Terminal window.

#### DEMO-1.3 Help and doctor create nothing

Given a new machine, when the user runs `fourier --help` or `fourier doctor`, then no database,
home folder or config is created.

#### DEMO-1.4 What PyPI installs is what the README describes

Check: gap T01 (readiness/tasks.md)

Given the latest release on PyPI, when the user follows README.md and docs/start.md, then every
command and option they name exists in that release.

### Story 2: see it work (P1)

As someone deciding whether Fourier is for them, I want a demo that needs no library and no
download, so that I can see a build, a verify and device renders before committing hours to a
real build.

Checked on its own by: `fourier demo` in an empty folder finishes and says what to try next.

#### DEMO-2.1 The demo builds, verifies and renders on its own

Given a fresh install with no library, no CLAP model and no config, when the user runs `fourier
demo`, then it generates a synthetic library, builds a master, passes verify and renders it for
the Digitakt 2 and the M8, all inside `./fourier-demo`.

#### DEMO-2.2 The demo stays in its folder

Given the user's own home holds a config, a Fourier home and a master, when they run `fourier
demo`, then none of those is read or changed, and the environment the demo set up is put back
when it ends.

#### DEMO-2.3 The demo never takes over a folder of the user's

Given a `--dir` that holds files the demo didn't make, when the user runs `fourier demo --dir`
there, then it refuses and changes nothing. Run again in its own folder, it replaces only the
previous demo.

#### DEMO-2.4 The demo sounds like something

Check: gap T03 (readiness/tasks.md)

Given the demo finished, when the user plays its kicks, snares and drum loops, then they sound
like those instruments, from an openly licensed pack (issue #11).

#### DEMO-2.5 The demo ends with the next step

Given the demo finished, when the user reads its last lines, then they say where the master and
renders are and which commands to try next on their own library.

## Requirements

- **DEMO-FR-01** The package installs with its declared dependencies alone; the CLAP software is
  an extra that `fourier setup` installs (DEMO-1.1, DEMO-1.2).
- **DEMO-FR-02** The root command opens nothing until a command needs the database (DEMO-1.3).
- **DEMO-FR-03** The demo runs in a sandbox: its own home, config and outputs inside its folder,
  a stand-in for CLAP, and a marker file that later runs check before replacing anything
  (DEMO-2.1, DEMO-2.2, DEMO-2.3).

## Success criteria

- **DEMO-SC-01** From a new Terminal window to the demo's last line in under 10 minutes on a
  recent Mac, install included.
- **DEMO-SC-02** The demo itself finishes in under 3 minutes on a CI runner.
- **DEMO-SC-03** No network request after the install, during `fourier demo`.

## Edge cases

- Windows isn't supported yet (#9). The README says so and the specs don't cover it.
- Intel Macs are untested. The README says so.
- A shell left pointed at a demo folder (`FOURIER_CONFIG` set) gets the demo's stand-in, and
  `fourier setup` stops and says to run it from another folder (SETUP spec).

## Open questions

- [NEEDS CLARIFICATION] Which openly licensed drum pack the demo uses (T03), and whether it's
  bundled in the wheel or downloaded on first `fourier demo` (the second breaks DEMO-SC-03).
