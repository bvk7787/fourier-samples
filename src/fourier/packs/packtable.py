"""What your library's packs are: the overlay's `packs:` table, one row a folder, and the one place that reads it.

    packs:
      - {folder: Acme/Zorbl Grand, is: piano, why: every note of one grand, agreed: 2000-01-01}
      - {folder: Acme/Qzv Calls, in: FIELD}
      - {folder: Acme/Qzv Loops, never: [PHRASES], names: each}
      - {folder: Acme/Qzv Kits, word: hum, never: [SYNTH]}

A row speaks for every file under its folder (a path from the library's top, in any case), or with `word` for the
ones whose name has that word. It says any of:

  is      what the pack is, a word or a list of IS
  in      the one category its files go to (an added category that claims files still turns down what its `unless`
          and its lengths do, and those go by the other rules)
  never   the categories they never go to, or all
  names   what the numbers and chords in its names are: one (a closing number is a take of one sound), each (every
          file is a sound of its own), chords (another kind of chord is another sound), versions (a hit and its
          processed versions are one sound)
  most    the most files it may give, all categories together, and `of: {CATEGORY: files}` for some of them
  style   a style of drum loop with a folder of its own, at any tempo, and every loop kept (garage)

`why` and `agreed` are for people. The deeper folder's row wins, field by field, and a row with a `word` over its folder's
own; so a row that bars one more category lists the wider row's too. This module names no pack.
"""
from __future__ import annotations

import re
from functools import lru_cache

from ..settings import ConfigError, for_module

# the first four say what the top folder holds, so they're read there (top_is)
IS = {
    "maker": "a folder of packs, a folder each", "instruments": "...of instruments, which PIANO and ACOUSTIC all look through",
    "named": "its name, or its packs', may lead a folder's name",
    "copies": "copies of files that are elsewhere too: one with a twin is left out",
    "piano": "a sampled keyboard, note by note: PIANO's alone, and capped",
    "orchestra": "a sampled orchestral instrument, note by note: ACOUSTIC's alone, and capped",
    "synth": "a synth or a drum machine, whatever instrument its patches are named for: never ACOUSTIC's",
    "instrument": "another instrument sampled note by note: capped",
    "struck": "struck objects: ACOUSTIC's, in its mallet band",
    "percussion": "acoustic percussion: a sound the votes give SYNTH is PERC's",
    "strings": "an orchestra's strings, a folder an instrument: ACOUSTIC's", "brass": "...its brass", "woodwinds": "...its woodwinds",
    "acoustic kit": "recorded drum kits, whose kits come first in 00_KITS",
    "driven": "its clipping is its sound", "classic breaks": "its drum loops are classic breaks",
}
APART = {"piano", "orchestra", "synth"}         # a pack is one of these at most
NAMES = ("one", "each", "chords", "versions")
FIELDS = {"folder", "word", "is", "in", "never", "names", "most", "of", "style", "why", "agreed"}

PACKS = for_module("packtable")("PACKS", [],
    "What your packs are, one row a folder (an overlay's packs table; docs/curation.md, \"Your packs\").")


def listed(v) -> tuple:
    return () if v is None else tuple(v) if isinstance(v, (list, tuple, set)) else (v,)


def check(rows) -> None:
    """Stops at the first row that can't be read, in one line."""
    seen = set()
    for row in rows:
        folder = row.get("folder") if isinstance(row, dict) else None

        def stop(says, name=folder):
            raise ConfigError(f"packs: {name}: {says}")
        if not isinstance(folder, str) or not folder.strip("/ "):
            raise ConfigError(f"packs: {row}: each row names its folder, a path from the library's top")
        if odd := sorted(set(row) - FIELDS):
            stop(f"{odd[0]!r} isn't one of {', '.join(sorted(FIELDS))}")
        if not all(isinstance(row.get(f, ""), str) and row.get(f, "x").strip() for f in ("word", "in", "names", "style")):
            stop("word, in, names and style are each one word or name")
        if not all(isinstance(x, str) for f in ("is", "never") for x in listed(row.get(f))) or isinstance(row.get("is"), dict):
            stop("is and never are each a word or a list of them")
        kinds, never = listed(row.get("is")), listed(row.get("never"))
        if odd := [x for x in kinds if x not in IS]:
            stop(f"is {odd[0]!r}: one of {', '.join(IS)}")
        if len(APART & set(kinds)) > 1:
            stop(f"it can't be {' and '.join(sorted(APART & set(kinds)))}")
        if row.get("in") == "all":
            stop("in is one category")
        if row.get("in") and {row["in"], "all"} & set(never):
            stop(f"it can't be in {row['in']} and never there")
        most, of = row.get("most"), row.get("of") or {}
        if (most is None and of) or not isinstance(of, dict) or any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in (most or 0, *of.values())) \
                or sum(of.values()) > (most or 0) or {*of} & {*never}:
            stop("most is a number of files, and of divides it over categories it may go to")
        if row.get("names") not in (None, *NAMES):
            stop(f"names {row['names']!r}: one of {', '.join(NAMES)}")
        if (style := row.get("style")) is not None and (not re.fullmatch(r"[a-z]{2,12}", style) or style in ("classic", "full", "tops", "fills")):
            stop(f"style {style!r}: one word of 2 to 12 small letters, and not classic, full, tops or fills")
        if (key := (folder.strip("/ ").lower(), (row.get("word") or "").lower())) in seen:
            stop("it has two rows: make them one")
        seen.add(key)


def read(packs) -> list:
    """[(the folder's prefix, its word as a regex or None, the row)], the deepest folders first, and a row with a word before its folder's own."""
    return [(row["folder"].strip("/ ").lower() + "/", re.compile(rf"(?<![a-z]){re.escape(row['word'])}(?![a-z])", re.I) if row.get("word") else None, row)
            for row in sorted(packs, key=lambda r: (-r["folder"].strip("/ ").count("/"), not r.get("word")))]


check(PACKS)
_ROWS = read(PACKS)


@lru_cache(maxsize=65536)
def _of_folder(folder) -> tuple:
    return tuple((word, row) for top, word, row in _ROWS if folder.startswith(top))


def rows(rel) -> list:
    """The rows that speak for a file (its path from the library's top), the one that wins first."""
    folder, _, name = (rel or "").lower().rpartition("/")
    return [row for word, row in _of_folder(folder + "/") if word is None or word.search(name)]


def says(rel, field):
    """What the rows say of a file in this field, or None."""
    return next((row[field] for row in rows(rel) if row.get(field) is not None), None)


def is_a(rel, *kinds) -> bool:
    """Whether a file's pack is one of these (IS)."""
    return any(k in kinds for k in listed(says(rel, "is")))


def top_is(rel, *kinds) -> bool:
    """Whether a file's top folder is one of these: a maker, a folder of instruments or of copies, or one named."""
    return is_a((rel or "").split("/")[0] + "/", *kinds)


def never(rel) -> set:
    """The categories a file's rows keep it out of, or {"all"}; never the one a deeper row puts it in."""
    return {*listed(says(rel, "never"))} - {says(rel, "in")}


def folders(*kinds) -> list:
    """The folders of the packs that are one of these, as the table spells them."""
    return [row["folder"].strip("/ ") for row in PACKS if set(kinds) & set(listed(row.get("is")))]


def misfits(rels) -> list:
    """What's wrong with the table beside these files, a line each: a row that speaks for none of them, and two rows of one
    folder whose words are both in a name and say different things."""
    used, out = set(), {}
    for rel in rels if PACKS else ():
        got = rows(rel)
        used.update(map(id, got))
        for a, b in zip(got, got[1:]):
            if a.get("word") and b.get("word") and a["folder"].lower() == b["folder"].lower():
                for f in {*a, *b} - {"folder", "word", "why", "agreed"}:
                    if f in a and f in b and a[f] != b[f]:
                        out[f"packs: {a['folder']}: its words {a['word']!r} and {b['word']!r} say different things of {rel}"] = True
    return [*(f"packs: {row['folder']}: no file of the library is in it" + (f" with the word {row['word']!r}" if row.get("word") else "")
              for row in PACKS if id(row) not in used), *out]
