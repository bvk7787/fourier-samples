# Review record

What the review rounds described in [review.md](review.md) found, round by round. The counts
are as recorded at the time.

## How a round runs

Finders with a fresh context list suspected problems. Verifiers try to reproduce each one with
a failing test or a command, and only what they reproduce is fixed, each fix with a regression
test. Sensitive paths get extra rounds and the maintainer's read. Before merge, checks outside
the unit tests run too: the golden harness rebuilds the maintainer's library from frozen copies,
sync runs on real FAT32 and exFAT disk images, and the disk-sensitive tests run on macOS.

## Rounds

| Date | Scope | Reviewers | Confirmed findings | Outcome |
|------|-------|-----------|--------------------|---------|
| 2026-10-21 | Outside-user review, first batch | several finders and verifiers | 26 | 25 fixed in 17 PRs (#90, #92 to #107) |
| 2026-11 | Rounds 7 to 10, on the second batch of fixes (curation, robustness, speed) | 4 fresh-context reviews | round 7 alone: 3 important, 3 nits, 1 pre-existing | 33 PRs (#109 to #148) |
| 2026-11-30 | Whole repo, round 1 | finders and verifiers | 18 | all fixed; the next round found them still fixed |
| 2026-12-03 | Whole repo, round 2: data safety, new-user path, code health, CI and packaging | 4 finders, 2 verifiers | about 24, some only in part | #207 to #213; real FAT32 and exFAT images found 3 more before merge |
| 2026-12-06 | Squid scenes, round 1 | 1 | 5 | fixed before the PR |
| 2026-12-06 | Squid scenes, round 2: locks and sync | 1 finder and verifier | 4, plus 2 more fixed | all with regression tests (#217) |
| 2026-12-07 | Round 3: Squid device code, Squid render and sync, the rest of the repo, web research | 4 | 4, 4 and 6; 2 of them important data-safety bugs | a verifier round on the fixes found 5 more, a real FAT check 1 more (#218) |
| 2026-12-10 | MPC program kits | 4 rounds | 4, then 3, 3 and 2 | harness builds of the real library found 3 more (#219) |
| 2026-12-11 | Blind whole-repo review | 1 | 2 reproduced bugs, 5 design issues | led to #220 and #221 |
| 2026-12-11 | Verifiers on #220 and #221 | 2 | #220: 2 regressions in the fixes; #221: no behaviour difference in about 6,800 differential runs, 1 nit | the first macOS CI run found 24 tests that assumed a case-sensitive temp disk |

## What it shows

In every round the verifiers rejected or downgraded some of the finders' claims. A finder's
list is a set of leads, and only what a verifier reproduces gets fixed.

The checks outside the unit tests keep finding what the tests missed. In round 3, sync could
write through a linked folder on a card and a build could delete a dot folder in the master,
and a real FAT card showed that the Pool count left out macOS's `._` twins. The harness builds
for program kits found 1,400 files changing between builds, twin copies and open hats longer
than their cap. That is why review.md asks for the real-card check on sync changes and the
harness on curation changes.
