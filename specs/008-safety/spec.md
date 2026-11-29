# 008 Safety

Key: `SAFE` · Status: draft · Principles: 1, 2, 8

What Fourier never does to a user's files or privacy, whatever command they run.

## User stories

### Story 1: my library is never changed (P1)

As someone whose library is years of collecting, I want Fourier to only ever read it, so that I
can point it at my only copy.

Checked on its own by: a first run and the synthetic build end with the library byte for byte as
it started.

#### SAFE-1.1 A whole journey leaves the library unchanged

Given a library, when the user runs setup, doctor, scan, build, verify, why, publish and render, then
every library file has the same bytes, name and time as before.

#### SAFE-1.2 Nothing builds into a library, release or home

Given a master folder set to a library, a release, the Fourier home, the home folder or a drive's
root, when the user builds, then it refuses before writing.

### Story 2: nothing I rely on is replaced until the new one passes (P1)

As a user with a master on my sampler, I want a failed build or render to leave the old one, so
that a bad run never costs me a working set.

Checked on its own by: a build that fails verify leaves the master unchanged.

#### SAFE-2.1 The master is replaced only after verify passes

Check: untested T06 (readiness/tasks.md)

Given a build whose verify fails or that stops, when it ends, then the master is unchanged and
the previous one is in `<master>.prev` only after a successful swap.

#### SAFE-2.2 A swap cut off part way is finished next time

Given a build stopped while it put the new master in place, when the user builds again, then it
finishes that swap first.

#### SAFE-2.3 A master holds only what Fourier made

Given a master folder holding a file Fourier didn't make, when the user builds, then it stops
and lists that file.

### Story 3: one writer at a time (P2)

As a user who might start a second build by mistake, I want the second to wait or stop, so that
two runs don't write the same home.

Checked on its own by: a second writing command on the same home stops and names the first.

#### SAFE-3.1 A second writing run stops and names the first

Given a build running, when the user starts another command that writes the same home, then it
stops and says which run holds it, and a lock left by a killed run doesn't block the next.

### Story 4: nothing leaves my computer (P1)

As a user with a private library, I want no telemetry and no network use I didn't agree to, so
that my library stays mine.

Checked on its own by: builds and analysis with the model downloaded make no network request.

#### SAFE-4.1 The model loads offline once downloaded

Given the CLAP model downloaded, when the user analyzes, builds or searches, then it loads from
its folder with Hugging Face offline.

#### SAFE-4.2 The local opener ignores proxies

Given proxy settings in the environment, when Fourier opens a connection to a local service, then
it goes direct.

#### SAFE-4.3 The local LLM is reached only on localhost

Check: untested T16 (readiness/tasks.md)

Given folder descriptions turned on, when Fourier asks Ollama, then the request goes to
`localhost` through the local opener.

### Story 5: a crash is one plain line (P2)

As a user who can't read a stack trace, I want an unexpected error to say one thing and keep the
detail for a bug report, so that I know what to send.

Checked on its own by: an unhandled exception prints one line and writes a traceback file.

#### SAFE-5.1 An unhandled error is one line and a file

Check: untested T07 (readiness/tasks.md)

Given an error no command handles, when it happens, then the user sees one plain line naming a
traceback file in `<home>/logs/`, and `fourier -v` shows the traceback.

#### SAFE-5.2 Ctrl-C says what it left

Given a build or analysis stopped with Ctrl-C, when it ends, then it says what was kept and how
to carry on.

## Requirements

- **SAFE-FR-01** Every write goes to a place README.md's "Safety and trust" table lists, and
  each guard fails closed (SAFE-1.2, SAFE-2.3).
- **SAFE-FR-02** The suite never reads the machine it runs on, and checks the library is
  unchanged after a first run and the synthetic build (SAFE-1.1).

## Success criteria

- **SAFE-SC-01** Zero reports of a changed library file.
- **SAFE-SC-02** No network request during the suite.

## Edge cases

- A home on a drive that isn't plugged in, or a mount point left behind, stops with a plain
  line.
- A library folder on a case-insensitive disk: places compare as the disk does.

## Open questions

- [NEEDS CLARIFICATION] Should SAFE-SC-02 become a test (a socket guard in conftest.py that
  fails any test opening a connection)?
