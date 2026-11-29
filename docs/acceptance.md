# Acceptance

What a release of Fourier Samples has to do. Each line is checked by the tests marked with its
ID (`@pytest.mark.acceptance("A4")`) or by the CI step named. Run them all with:

```bash
pytest -q -n auto -m acceptance tests
```

CI runs them on every pull request. `tests/test_acceptance.py` fails if a line here has no
check, or a test names a line that isn't here. A change users will notice adds or edits a line
in the same pull request, with its test written first.

| ID | A user can rely on this | Checked by |
|----|------------------------|------------|
| A1 | The package installs into a clean environment, and `fourier --version`, `doctor` and `demo` run. | CI: package / Run the installed command |
| A2 | `fourier demo` builds, verifies and renders inside its own folder, from a stand-in library and Sononym database (no Sononym install, no Live, no download), and leaves the user's home alone. | tests |
| A3 | `fourier --help` and `fourier doctor` on a new machine create nothing. | tests |
| A4 | With Sononym, without Live, `fourier setup` takes a dragged-in folder and a device, and writes a config `fourier doctor` passes. | tests |
| A5 | With Sononym, without Live, a build fills every category the library has sounds for and passes verify. | tests |
| A6 | A small library gets a master in proportion to it. | tests |
| A7 | A build that stops picks up with `--resume`, and a resumed build equals an uninterrupted one. | CI: full / An interrupted build resumes to the same result |
| A8 | A build that fails or stops leaves the master as it was. | tests |
| A9 | Rebuilding with nothing changed moves no file. | tests |
| A10 | A Drop rating removes the file at the next build, and a Misfiled one moves it to the category named. | tests |
| A11 | `fourier why <name>` says where a file landed and which rule put it there. | tests |
| A12 | The library's files are byte for byte the same after every command. | tests |
| A13 | Fourier never builds into a library, a release, or a folder holding files it didn't make. | tests |
| A14 | `fourier publish` makes a release that's never overwritten without `--force`, and never one a device uses. | tests |
| A15 | A render meets its device's sample rate, bit depth, channels and path limits. | tests |
| A16 | A rendered release locks its paths on the device; later builds keep them with their audio, and `render --dry-run` exits non-zero on anything that would break one. | tests |
| A17 | `fourier sync` copies only a finished render, keeps files the device changed, and `--delete` removes only unchanged files it put there. | tests |
| A18 | Once downloaded, the CLAP model loads with no network. | tests |
| A19 | Without a readable Sononym database, scan, build and doctor stop before writing anything, with one line on how to point at it. | tests |
