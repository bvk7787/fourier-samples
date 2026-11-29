# Specs

What Fourier Samples promises the people who use it, written so each promise can be checked.
The pattern follows GitHub's [Spec Kit](https://github.github.com/spec-kit/): a constitution,
then a spec per journey with user stories and acceptance scenarios, then tasks, then tests that
prove the scenarios. The files are plain Markdown and the check is one pytest module, so nothing
else needs installing.

- [constitution.md](constitution.md): the principles every change keeps. A spec that needs one
  broken changes the constitution first, in its own pull request.
- `NNN-name/spec.md`: one journey or guarantee, from the user's side. These are living
  contracts: a pull request that changes what a user sees changes the spec in the same pull
  request.
- [readiness/tasks.md](readiness/tasks.md): the work that closes the scenarios still marked
  `gap`.
- [template/spec.md](template/spec.md): a new spec starts from this.

| Spec | What it covers |
|------|----------------|
| [001 Install and demo](001-install-and-demo/spec.md) | From nothing to `fourier demo` finishing |
| [002 Setup and doctor](002-setup-and-doctor/spec.md) | `fourier setup`, the CLAP install and `fourier doctor` |
| [003 First build](003-first-build/spec.md) | Building a master from your own library |
| [004 Listen and rate](004-listen-and-rate/spec.md) | The report, `fourier why` and ratings |
| [005 Release and load](005-release-and-load/spec.md) | Releases, renders, path locks, Transfer and sync |
| [006 Rebuild and update](006-rebuild-and-update/spec.md) | Later builds, added packs and upgrades |
| [007 Make it yours](007-make-it-yours/spec.md) | Styles, knobs, overlays and your own device |
| [008 Safety](008-safety/spec.md) | What Fourier never does to your files |

## What a spec holds

- **User stories**, by priority (P1 first). Each says who, what and why, and how to check it
  on its own.
- **Acceptance scenarios** under each story: *Given* a starting point, *when* the user does
  one thing, *then* what they see. Each has an ID, `KEY-story.n` (`BUILD-1.3` is story 1's third
  scenario of the first-build spec).
- **Requirements** (`KEY-FR-nn`): what the code must do, each tied to the scenarios that show it.
- **Success criteria** (`KEY-SC-nn`): measurable outcomes, such as how long a step takes.
- **Edge cases** and **open questions**. An open question is marked `[NEEDS CLARIFICATION]` and
  is the maintainer's call; a spec with one isn't finished.

## How a scenario is checked

Every scenario is checked one of five ways. The heading's next line says which, when it isn't a
test:

- **A test** (the default, no line needed). A test that proves it carries the scenario's ID:

  ```python
  @pytest.mark.spec("BUILD-1.3")
  def test_a_stopped_build_resumes(...):
  ```

  A test may prove several (`@pytest.mark.spec("BUILD-1.3", "SAFE-2.1")`).
- **`Check: ci <job> / <step>`**: a CI step proves it, such as the package job installing the
  wheel into a clean venv.
- **`Check: manual <what and when>`**: a person checks it, on hardware or a fresh machine, at
  each release (CONTRIBUTING.md, "Releases").
- **`Check: untested <task>`**: true as far as anyone knows, but no test proves it yet. The task
  writes the test; if the test fails, the scenario becomes a gap.
- **`Check: gap <task>`**: not true yet. The task in readiness/tasks.md that closes it is named.
  Its tests are written first and marked `xfail(strict=True)`, so they fail the suite the moment
  they pass: then the `gap` line comes off.

`tests/test_specs.py` holds this together. It fails when:

- a test names a scenario no spec has;
- a scenario without a `Check:` line has no test;
- a `ci` check names a step ci.yml doesn't have;
- a `gap` or `untested` names no task in readiness/tasks.md;
- an `untested` scenario has a test (take the line off);
- a gap's test isn't a strict xfail, or another scenario's test is one.

`python tests/test_specs.py --report` prints every scenario with how it's checked and by which
tests.

## Writing or changing a spec

1. Start from [template/spec.md](template/spec.md), or edit the spec the change touches.
   Describe what the user does and sees. How the code does it goes in the pull request and
   CLAUDE.md.
2. Mark anything undecided `[NEEDS CLARIFICATION]` and get the maintainer's answer before
   writing code.
3. Write the scenario's test first. It fails against main, then passes with the change.
4. Run `pytest -q tests/test_specs.py` and the usual checks (CONTRIBUTING.md).

Specs name no real sample pack, vendor or person, like the rest of the repository.
