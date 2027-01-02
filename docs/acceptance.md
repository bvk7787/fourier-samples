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
| A4 | With Sononym, without Live, the README's config, a folder and a device, passes `fourier doctor`. | tests |
| A5 | With Sononym, without Live, a build fills every category the library has sounds for and passes verify. | tests |
| A6 | A small library gets a master in proportion to it. | tests |
| A7 | A build that stops picks up with `--resume`, and a resumed build equals an uninterrupted one. | CI: full / An interrupted build resumes to the same result |
| A8 | A build that fails or stops leaves the master as it was, and one that can't read the previous build, your ratings or the database stops and names it. | tests |
| A9 | Rebuilding with nothing changed moves no file. | tests |
| A10 | A 1 removes the file at the next build, and a Misfiled one moves it to the category named. | tests |
| A11 | `fourier why <name>` says where a file landed and which rule put it there. | tests |
| A12 | The library's files are byte for byte the same after every command. | tests |
| A13 | Fourier never builds into a library, a release, or a folder holding files it didn't make. | tests |
| A14 | `fourier publish` releases only a master that passes verify, and never overwrites a release. | tests |
| A15 | A render meets its device's sample rate, bit depth, channels and path limits, and a file is turned down for it only when it would clip. | tests |
| A16 | A rendered release locks its paths on the device; later builds keep them with their audio, and `render --dry-run` exits non-zero on anything that would break one. | tests |
| A17 | `fourier sync` copies only a finished render, keeps files the device changed, and `--delete` removes only unchanged files it put there. | tests |
| A18 | Once downloaded, the CLAP model loads with no network. | tests |
| A19 | Without a readable Sononym database, scan, build and doctor stop before writing anything, with one line on how to point at it. | tests |

## The music

What a musician hears, or can check, in the curated set. The numbers are the code's own limits.

| ID | A musician can rely on this | Checked by |
|----|-----------------------------|------------|
| A20 | When a category picks one recording twice (two editions, or a shorter cut), the last build's pick stays, then the longer one, then the 24-bit one over the 16-bit, and the copy left out names its keeper, which stays in the master. | tests |
| A21 | A tonal one-shot tuned to C lands within 5 cents of C where Fourier's own pitch reading backs its note, and a note in its name that Sononym and that reading both contradict never sets its tuning. | tests |
| A22 | Tuning moves a one-shot at most a tritone, and vocals, piano and acoustic sounds at most 3 semitones plus fine tuning, so one of those further from C keeps its own pitch. | tests |
| A23 | Of a multisample set's notes that tuning would put on the same C, one stays (the last build's pick, then the one moved least, with its velocity layers), within a category and across categories. | tests |
| A24 | A loop is filed at a tempo only when it plays whole beats at that tempo, within 10 ms over the loop with its silent ends aside, and a drum loop that fits no tempo is left out. | tests |
| A25 | A loop is brought up to -20 dBFS RMS where it can be: raised by at most 18 dB, limited by at most 3 dB, never over -1 dBFS. | tests |
| A26 | No folder holds more than 120 files, and a category keeps to 12 folders, apart from the drum loops and phrases, which take a folder per tempo range. | tests |
| A27 | A file rated 4 stays where it was rated at every build, even as a copy (files with exactly the same audio are one sound, so an answer on any of them counts as if given on the pick, which stays where it is), a second note of its set on one C or past its folder's share; only the hard limits in principle 4 override it. The 120-file folder cap is a hard limit too: verify fails a folder over it, 4s included. | tests |
| A28 | A sound the last build left out can be rated: a 4 brings it into the next build, in the category its routing gave it or the one you name, and a 1 keeps it out. A 4 no build could follow is refused when it is given. | tests |
| A29 | A sound you newly rate 4 gets a place, and at most one sound you haven't rated leaves for it. A sound you rated 3 or 4 never leaves to make room. A 3 stays if it's in and asks for nobody's place. A sound rated 2, or a copy of it, never comes in new, and leaves when another can take its place. A rebuild with the same ratings picks the same files. | tests |
| A30 | Once enough drum loops are rated, the tempo ranges of the ones a build picks anew share the room by how likely you are to rate their loops 3 or 4, no pack gives more than 20% of it while others can fill it (4s aside), and a rebuild with the same ratings picks the same files. With fewer ratings a build is what it was. | tests |
| A31 | A Samples II kit from your recipe is a folder the module can play, with the `settings.txt` it needs beside it, the library is only read, and a kit keeps the takes you know when the library grows. A drum the recipe asks to `level` plays its hardest hits at one level. | tests |
| A32 | Once the library's own clear names can teach it, a build takes the drum hits it is surest of first, one file for each patch in the melodic categories, and nothing its folder or its sound says is another kind. A 4 always passes, and so does a 3 that's already in, `fourier why` says why a file was left out, and a library too small to teach it builds as before. | tests |
| A33 | What a rating does follows from its stars alone, whoever wrote it, whenever and however. Where a sound belongs is a separate answer, and neither cancels the other. Stars reach a sound's exact copies and the same recording in another format, and nothing else. A 3 pins nothing: it settles picks that are otherwise equal (and, of a drum category's earlier picks, which go when they are over its budget) and a rebuild with the same ratings picks the same files. | tests |
| A34 | Drum picks lie evenly across the sounds a library has: a drum machine sampled hundreds of ways gets no more places than its sounds need, the surest hits still come first, and no vendor is taken past its share (a few files that fill a small folder aside). | tests |
| A35 | A Squid Salmple bank set made from your own list of scenes holds exactly those scenes, in the list's order, from the release it names. A file it can't find stops the render before it writes anything, and the last render stays. | tests |
| A36 | A frozen set of Squid scenes or Samples II kits renders the same files with the release and the library gone. A sound of it that's missing or changed stops the render and is named, and the last render stays. | tests |
| A37 | A frozen version never changes: an update is a new version, made when you ask, that says what's different and takes the sounds it keeps from the last one. | tests |
| A38 | An export of frozen sets has every scene and kit in a folder of its own, stereo and full length, at the scene's tempo, tuning and level balance, with nothing clipped or limited. | tests |
| A39 | `fourier sync` loads a device's export of your frozen sets with its render, keeps the files of it the device changed, never deletes one, and copies nothing while the export is unfinished or another version than your list or recipe is frozen to. | tests |
| A40 | Every answer is a line in one log that is only added to, and the ratings worked out from it are the same after an undo as before the answer. Builds and commands read the ratings worked out from it, new answers included, and nothing but a new line changes them. Ratings another version worked out are worked out again. A damaged or lost line, a missing library and an answer that can't be used are each named, and a copy of the log brings lost lines back. | tests |
| A41 | A build after the first changes only what you ask for: with nothing new, every sound, folder, name and level stays, and a rating moves the sound you rated and at most the one whose place it takes. Nothing new in one category takes a pick out of another, unless a new 4 would play exactly what it does. | tests |
| A42 | `fourier trial` builds in a copy of the home and changes nothing in the real one, and its report names every sound rated 4 or 3 that left, every answer that wasn't used and every setting that did nothing. | tests |
| A43 | `fourier trial accept` puts a trial in place whole or not at all, whenever it's cut off, and the next build starts from it. `undo` brings back every byte, and answers given meanwhile are kept. A trial that loses a like, or that started from files that have changed since, is refused. | tests |
| A44 | An improvement round runs only in a trial and gives each swap's reason. It changes at most 10% of a category, leaves no place empty, never takes out a sound you rated 4 or 3, moved or hold, never trades a drum loop for one you're less likely to like, and stops when no swap is worth it. | tests |
