# Readiness tasks

The work between today and the launch bar: a stranger on macOS or Linux, comfortable pasting
commands into Terminal, gets from `uv tool install fourier-samples` to a loaded Digitakt 2 or M8
using only the README. Each task names the scenarios it closes. A task is done when its
scenarios' `Check:` lines come off (or become `manual` with a named check) and
`pytest tests/test_specs.py` passes.

Order: tests for promises already kept first (they're cheap and may turn up gaps), then the
gaps, then the release.

## Tests for promises already kept

- [ ] **T05** CI builds the synthetic library with every shipped preset and checks verify
  passes, beside the two it runs now (YOURS-1.1).
- [ ] **T06** A test where verify fails after every category built: the master is unchanged and
  no `.prev` is written (SAFE-2.1).
- [ ] **T07** A test where a command raises an exception it doesn't handle: one plain line
  naming `<home>/logs/error-*.txt`, and `fourier -v` shows the traceback (SAFE-5.1).
- [ ] **T08** A test that `fourier publish` won't overwrite a release without `--force`, and
  refuses one a device lock uses even with it (LOAD-1.2).
- [ ] **T09** Tests that `fourier open report` writes under `<home>/reports` and leaves the
  master as it was, and that `fourier why "<name>"` without `--detail` prints one sentence
  (RATE-1.2, RATE-1.3).
- [ ] **T10** A test that building twice with nothing changed gives the same manifest, file for
  file (UPDATE-1.1).
- [ ] **T11** A test that `size = "4GB"` gives a master under 4 GB on the synthetic library
  (YOURS-1.2).
- [ ] **T15** A test that CLAP installed by setup under pipx survives `pipx upgrade`, or a fix
  so it does (SETUP-2.7).
- [ ] **T16** End-to-end tests where today's tests prove only part of a promise: a rating then
  a build (RATE-2.6), declining the CLAP install (SETUP-2.6), each way setup replaces a config
  (SETUP-1.6), a publish dry run against a real
  removal and change (LOAD-1.4), a pack added to an analyzed library (UPDATE-1.5), an additive
  build on a release (UPDATE-3.1), an overlay's category built (YOURS-3.3), and the Ollama calls
  going through the local opener (SAFE-4.3).

## Gaps

- [ ] **T01** Release 0.1.3, so what PyPI installs matches README.md and docs/start.md
  (DEMO-1.4). On the maintainer's go-ahead.
- [ ] **T02** A CI job on macOS and Linux that installs the built wheel with `uv tool install`
  and with `pipx install`, then runs `fourier --version` and `fourier demo` (DEMO-1.2).
- [ ] **T03** The demo builds from an openly licensed drum pack, so it sounds like something
  (#11, DEMO-2.4). Needs the maintainer's choice of pack and of bundling or downloading
  (001's open question).
- [ ] **T04** A small library's verify: no WARN that only says the library is small, and one
  line saying what a bigger library adds (#84, BUILD-2.3).

## Before launch

- [ ] **T12** A release checklist in CONTRIBUTING.md, "Releases": every `Check: manual`
  scenario, with how to check it (LOAD-2.4, LOAD-2.5, UPDATE-1.2, UPDATE-4.1, UPDATE-4.3).
- [ ] **T13** A stranger test: someone who hasn't used Fourier follows docs/start.md on a fresh
  Mac, and what they got stuck on becomes issues (DEMO-SC-01, SETUP-SC-01).
- [ ] **T14** Triage #83 (ideas from the usability review) against these specs: each idea
  either changes a spec or is closed with a reason.
