# 002 Setup and doctor

Key: `SETUP` · Status: draft · Principles: 6, 7, 8

A new user tells Fourier where their samples are, which devices they have and what style they
want, gets the CLAP software installed, and learns from doctor whether a build will work and
how long it will take.

## User stories

### Story 1: answer a few questions (P1)

As a producer who's new to Terminal, I want setup to ask one plain question at a time, so that I
end up with a working config without editing a file.

Checked on its own by: `fourier setup` with a dragged-in folder and a device number writes a
config that `fourier doctor` accepts.

#### SETUP-1.1 A dragged-in folder and a device number are enough

Given a library folder dragged in from Finder (quoted, escaped or with a trailing space), when
the user answers setup's questions with it and a device's number or name, then setup writes a
config naming that folder and device.

#### SETUP-1.2 Every question can be answered up front

Given `fourier setup --yes --library ~/Samples --device digitakt_2`, when it runs, then it asks
nothing and writes a config with those answers.

#### SETUP-1.3 A wrong answer is asked again

Given an answer setup can't use (a folder that isn't there, a device it doesn't know), when the
user gives it, then setup says why in one line and asks again.

#### SETUP-1.4 Setup keeps a config it already wrote

Given a config from an earlier setup, when the user runs `fourier setup` again and says to
keep it (or passes `--yes` without `--force`), then the config is unchanged.

#### SETUP-1.6 Setup replaces a config only when told to

Check: untested T16 (readiness/tasks.md)

Given a config from an earlier setup, when the user declines to keep it, says yes to replacing
it, or passes `--force`, then setup writes the new answers, and in no other case.

#### SETUP-1.5 Setup refuses a folder where it would do harm

Given a shell pointed at the demo, or a folder that holds another `fourier.toml`, when the user
runs `fourier setup`, then it stops and says where to run it instead.

### Story 2: get the CLAP software (P1)

As a user whose first build needs the CLAP model, I want setup to install it the right way for
my computer, so that I don't have to know what PyTorch is.

Checked on its own by: setup on a uv tool install ends with the CLAP extra installed and the
model downloaded.

#### SETUP-2.1 In a uv tool, CLAP survives an upgrade

Given Fourier installed as a uv tool, when setup installs CLAP, then it reinstalls the tool with
the CLAP extra, so a later `uv tool upgrade` keeps it. Installed any other way, setup installs
CLAP into the Python that runs Fourier.

#### SETUP-2.2 Linux without an NVIDIA GPU gets the CPU build

Given Linux with no NVIDIA GPU, when setup installs PyTorch, then it installs the CPU build (in a
uv tool, pinned so an upgrade keeps it), and doctor warns if a CUDA build is there anyway.

#### SETUP-2.3 Setup says what it downloads before it does

Given setup is about to install, when it asks, then it names what it downloads and about how
big, and leaves out what's already there.

#### SETUP-2.6 Declining the install downloads nothing

Check: untested T16 (readiness/tasks.md)

Given setup asks to install CLAP, when the user says no, then nothing is installed or
downloaded, and doctor says the first build needs it.

#### SETUP-2.7 Under pipx, CLAP survives an upgrade

Check: untested T15 (readiness/tasks.md)

Given Fourier installed with `pipx install fourier-samples`, when setup installs CLAP and the
user later runs `pipx upgrade fourier-samples`, then CLAP is still installed.

#### SETUP-2.4 A failed install says what to do next

Given the installer fails, when setup reports it, then the user sees the installer's own error
and one next step.

#### SETUP-2.5 A reinstall that dropped CLAP is named

Given `uv tool install --reinstall` removed the CLAP extra, when the user runs `fourier doctor`,
then it says the reinstall removed it and that `fourier setup` puts it back.

### Story 3: know before building (P1)

As a user about to start a build that can take hours, I want doctor to tell me what's ready,
what the build will do itself and how long it should take, so that I don't start something that
fails an hour in.

Checked on its own by: doctor on a fresh setup exits 0 with NEXT lines and an estimate.

#### SETUP-3.1 Doctor sorts every check

Given any machine, when the user runs `fourier doctor`, then every check is OK, WARN, NEXT, FAIL
or INFO with what to do, and it exits 1 only when a line is FAIL.

#### SETUP-3.2 A fresh install passes, and what blocks a build fails

Given a fresh setup with a library and CLAP, when doctor runs, then it has no FAIL; without a
library, without CLAP or with an unreadable folder, it FAILs that line.

#### SETUP-3.3 Doctor and the build estimate the first build

Given a library not yet analyzed, when the user runs `fourier doctor`, then it says how many
files and about how long the first build takes; `fourier build --dry-run` says the files and
disk space per category; and `fourier build` gives its estimate before it starts.

#### SETUP-3.4 Cloud-only files are named

Given a library in iCloud or Dropbox with files not downloaded, when setup or doctor runs, then
it says how many and how to keep them downloaded.

## Requirements

- **SETUP-FR-01** Setup writes only its config, the Fourier home's `install.json` and the CLAP
  install (SETUP-1.1, SETUP-2.1).
- **SETUP-FR-02** Doctor reads only; on a new machine it creates nothing (SETUP-3.1, DEMO-1.3).
- **SETUP-FR-03** Every setup answer has a flag, and `--yes` never updates uv (SETUP-1.2,
  SETUP-2.3).

## Success criteria

- **SETUP-SC-01** Someone new to Terminal finishes setup in under 10 minutes, the downloads
  aside, following docs/start.md alone.
- **SETUP-SC-02** Doctor's estimate of the first build is within a factor of two of the real
  time on the maintainer's machine.

## Edge cases

- A home on a drive that isn't plugged in stops with a plain line (SAFE spec).
- A config typed in a text editor with smart quotes still loads.
- Ollama installed but not running: setup says so and carries on without folder descriptions.

## Open questions

- [NEEDS CLARIFICATION] Is SETUP-SC-02's factor of two the right bar, and is it checked at each
  release (manual) or left as a target?
