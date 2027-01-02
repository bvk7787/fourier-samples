---
name: category-review
description: Check a Fourier build, or what changed between two builds, for sounds in the wrong category, against docs/categories.md and the library's private page. Use when someone asks for a category review, says sounds like one they name are in the wrong place, or wants a build checked before a release.
---

# Category review

Finds sounds whose category doesn't match [docs/categories.md](../../docs/categories.md), and proposes where
each belongs. It proposes and changes nothing.

**You can't hear.** You have a name, a folder, tags, measurements and a small model's guess (the ear). Each is
often wrong, and the people who made the pack wrote the name. So a row is a question or a proposal, never a
finding. Write "looks like", and never say what a sound sounds like.

## 1. Read

- `docs/categories.md`, all of it. Cite its lines by name (`TOMS.1`).
- The library's private page, if it has one, beside its overlay (`notes/categories.md`). It adds categories and
  exceptions, and wins over the public page.
- The packs table: `fourier config show`. A pack with a row for this has been dealt with.

## 2. Gather

```bash
python skills/category-review/scripts/candidates.py MASTER                      # a whole build
python skills/category-review/scripts/candidates.py MASTER --before OLD.json    # what changed since an older manifest.json
```

It only reads. `--lofi REGEX` names packs the table calls `driven`, and `--real ACOUSTIC,NAME` the categories
that promise a real player (`ALL.7`): name them when the private page does. It leaves out every sound that has an answer: misfiled, filed right, or rated in its category. Don't
put one back, and never ask about a 4.

| Column | How far to trust it |
|---|---|
| `doubt` | 1 is most doubtful: how little the ear thinks the category fits. It orders the list and proves nothing |
| `signs` | `ear`: it fits under 0.1. `hits`: 3 or more onsets in a one-shot. `lo-fi`: a low sample rate, or a driven pack, in a category that promises a real player |
| `drum_ear`, `tone_ear` | the ear's three best kinds. Good at drums, half right at tones. It has no kind for mallets, blips, waves or drones, and it learned from names, so a wrong name in a big pack fools it |
| `tags`, `sononym` | two classifiers. Both against the category is worth more than one |
| `seconds`, `note` | measured. `note` is empty when it isn't sure of one, and for most chords |
| `onsets` | nearly always 1, for loops too. 3 or more means something, 1 doesn't |

For the 30 or so you may report, run `fourier why "<name>"`: it says which rule put the sound there.

## 3. Judge

Look for a **definition line the evidence breaks**. No line, no row.

- Two independent signs at least, such as the ear and a tag, or a measurement and the folder. The name and its folder
  count as one. A strange name alone is nothing.
- A name that agrees with the category isn't proof. Most misfiled sounds have one.
- A pack whose sounds all show the same oddity is one row about the pack.
- **sure** is `high` (three signs agree, none against), `medium` (two, none against) or `low` (the rest). Report a `low`
  only when the page calls it a borderline.
- For a keyboard, a string, a wind or a mallet, first ask what made it (`ALL.8`). The pack or a model name usually says,
  and here they count for more than the ear. When nothing says, leave it.
- If you can't say where it should go, write `?`.

What the last test found about each category is in section 6. Follow it.

## 4. Report

At most **30 rows**, the surest and worst first. Say how many you looked at and how many more you would have listed.

| sound | in | should be | line | sure | evidence | fix |
|---|---|---|---|---|---|---|
| `Acme/Zorbl/Tom 12.wav` | TOMS | SYNTH | `TOMS.1` | medium | ear tone 0.9, 2.1 s, note 48 | ask |

**fix** is one of three:

- `pack`: a whole folder is wrong for a category. Propose the packs table row in full, with `agreed: not confirmed`.
- `ask`: one sound. It goes on the map's review list, where the owner hears it in its category and can say misfiled and
  where to. Nothing moves before that.
- `rule`: three packs or more break one line the same way. Say which step of `fourier why --rules` does it and what it
  would take. It's a proposal for a pull request, with the harness run that goes with one.

## 5. Ask

Show the table first. After a yes, write the `ask` rows to a file, one a line: the library path, a tab, a question of a
few words, a tab, the category it's in. Queue them on the library's review list (for the maintainer's library,
`local/tools/map/review.py add category-review-DATE FILE --title "Where does this belong?" --why "..." --by NAME --open`).
Look at the lists already waiting first, and leave out what they hold.

Never edit a rating, the answer log, the overlay or a build yourself. A "no, it's fine" is an answer: `filed right`.

## 6. How good it is

Tested once, on one large library: two runs judged the same sounds blind, half of them called misfiled by the owner and
half rated in place. The counts are in that library's private page.

- It caught about half of the misfiled sounds and doubted about one right one in twelve. The ear alone, doubting as many
  right ones, caught under a fifth. When it caught one, its "should be" was right three times in five.
- **Few sounds in a real build are misfiled, so most rows will be fine where they are.** At one in forty misfiled, about one
  row in seven is right. Say so above the table.
- `high` rows were right no more often than `medium` ones. Use the word for order only.
- The two runs agreed on nearly every sound. They were the same model with the same evidence, so that shows it's steady,
  and says nothing about being right.

| Category | In the test | So |
|---|---|---|
| SNARES, CLAPS, PIANO, SYNTH | better than guessing | report |
| KICKS | better than guessing, no better than the ear alone | report what the ear doubts |
| HATS, SUB, ACOUSTIC | better, on two or three misfiled sounds each | report, and say it's barely tested |
| FX, CYMBALS, BLIPS, STABS, TOMS, VOX | no better than guessing, on one to three each | no rows for single sounds, only for packs |
| PADS, PERC, DRUMLOOPS, PHRASES, WAVES, a library's own | not tested | say "not tested" beside each row |

The definitions have changed since, so today's wording is untested. A test on new answers replaces this section. Never reuse sounds a definition line was written from.
