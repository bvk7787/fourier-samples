# How a change is reviewed

Fourier Samples has one maintainer, and coding agents write and review most of its changes.
This page is how a change gets to `main` and who has to agree. CONTRIBUTING.md, "How a change
is made", has the steps; this is the review part in detail.

## Every change is a pull request

Nothing is pushed to `main` directly, the maintainer's changes included. A change is a branch
and a pull request, and it merges only when CI's three required checks pass: `gate` (ruff, mypy, the
fast tests, the synthetic golden), `acceptance` (every line of [acceptance.md](acceptance.md))
and `package` (the wheel installs and runs). No admin bypass. Auto-merge goes on only after the
review its tier asks for: from then on CI alone decides.

`macos` (the disk-sensitive tests on APFS) runs too but isn't required, since GitHub often has no
Mac free. So before auto-merge goes on for a change that touches what those tests rest on
(`scripts/ci_changes.py` says `disk=true`), `scripts/disk_tests.sh` passes on a Mac at the pull
request's last commit, and its output goes in the pull request. A new commit, or a `macos` that
failed rather than being dropped, turns auto-merge off until the script passes again. After such a
merge, use the new main on a real library or card once its own `macos` is green. A release needs
that too.

The pull request body says what changed and why, the lines added and removed, how it was
tested (the commands and their output), the risk, and how to revert it.

## Review matches the risk

| Tier | What it touches | Review |
|------|-----------------|--------|
| Sensitive | sync and `--delete` (`cli/releases.py`, `guards.py`, `card.py`, `cardrecord.py`, `syncplan.py`), the master swap through `.next` and `.prev` (`cli/build.py`), device and home locks (`packs/device_lock.py`, `homelock.py`), database migrations (`db/migrations.py`), publish and releases (`packs/releases.py`), verify (`packs/verify/`), CI (`.github/workflows/`, `.github/actions/`) | three fresh-context reviewers; merges on 2 of 3 approvals, and the maintainer reads the evidence |
| Code | everything else under `src/` and `scripts/` | one fresh-context review |
| Docs, tests, dependencies | Markdown, tests only, lock file updates | merges once CI is green, and `scripts/disk_tests.sh` if `disk=true` (above) |

A change that touches one sensitive file is sensitive as a whole. The sensitive paths are the
ones where a bug costs something that can't be rebuilt: a device's audio, a release, the
user's master, or the database's analysis. A change to verify, which gates the swap and
publish, is proven by `tests/test_verify_boundary.py` and `tests/test_verify_mutations.py`.
Before a change to sync merges, `scripts/real_card_check.sh` runs its scenarios on real FAT32
and exFAT disk images on a Mac, and its output goes in the pull request. CI's `macos` check
covers APFS only.

## Finders and verifiers

A reviewer is an agent with a fresh context: it hasn't seen the conversation that wrote the
change. It gets the spec, the plan and the diff, with the whole repo to read, and one lens:

- **Correctness.** Does the diff do what the spec says, and does anything that calls the
  changed code now behave differently?
- **Product and docs.** Does what a user sees match the docs, the principles and the
  acceptance lines, and is the writing plain?
- **The maintainer's setup.** A large Sononym-analyzed library, a Digitakt 2, an M8 and a Squid
  Salmple, on Mac and Linux. Do picks, names and locked device paths hold for it?
- **Tests.** Would the new tests fail on `main`, and do they prove the claim the pull request
  makes?

Review takes one of two forms:

- **A pull request** gets three fresh-context reviewers (one for code off the sensitive paths),
  each with a different lens picked by what it touches. Each reports a verdict, approve or
  request changes, and its findings.
- **A review of the whole repo** runs several finders in parallel, each listing suspected
  problems with a file, a line and the input that breaks it. Separate verifier agents then try
  to refute each finding, with a test, a command or a trace through the code. Only a finding
  that survives is reported.

Findings are ranked Important, Nit or Pre-existing. Pre-existing bugs are noted and not held
against the change. A sensitive change merges when 2 of 3 approve and every requested change
is made or answered with a reason. After about three rounds a reviewer reads only the new diff;
a change that still isn't converging goes back to its plan.

An approval never stands in for the evidence. The test output, the golden and the harness
report are in the pull request for anyone to read.

[review-record.md](review-record.md) lists what each review round found and what it led to.

## Curation changes: the harness

No one's taste in sounds is a rule here, and no sample, pack or maker is named: that belongs in ratings, in the answer log or in an overlay.

The synthetic golden (`tests/golden/synthetic_build.py --check`) runs in CI on 280 generated
samples. It catches a change in picks, but it can't show how a rule plays on a real library.

The sorting test, `tests/test_decisions.py`, covers the rules that sort: which category each of its
invented sounds goes to and why. It can't see which candidates are picked, pack limits (but for one
oversized pack of loops), copies across categories, what a changed budget does, or anything that
needs audio; those still need the harness. A failure lists what moved, in groups. The reviewer checks that the pull request
gives a reason for each group, and quotes the counts from the private run on real sounds: what it
fixed and what it broke among the ones the maintainer has judged.

So a change to curation also runs `scripts/golden_harness.py` on the maintainer's library. It
freezes his database, caches, ratings and device locks into a scratch folder, rebuilds there
and compares the result with a reference build, usually the latest release. Its report either
says the picks are identical, or lists what differs, entry by entry and field by field, and
`fourier diff` against the reference gives each move's reason from the why logs. The pull
request quotes both. A refactor must come back identical; a rule change explains each move.

## Specs for implementer agents

An agent that writes a change works from a spec: the goal, what to keep, what to check, and
what to report. Specs can name the maintainer's library, so they live outside the repo. The
pull request body summarizes the spec, and the reviewers get it in full.
