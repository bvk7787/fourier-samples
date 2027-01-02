"""What your library's packs are: the overlay's `packs:` table, one row a folder, and the one place that reads it.

    packs:
      - {folder: Acme/Zorbl Grand, is: piano, why: every note of one grand, agreed: 2000-01-01}
      - {folder: Acme/Qzv Calls, in: FIELD}
      - {folder: Acme/Qzv Loops, never: [PHRASES], names: each}
      - {folder: Acme/Qzv Kits, word: hum, never: [SYNTH]}

A row speaks for every file under its folder (a path from the library's top, in any case), or with `word` for the
ones whose name has that word. It says any of:

  is      what the pack is, a word or a list of IS
  in      the one category its files go to         never   the categories they never go to, or all
  names   what the numbers and chords in its names are: one (a closing number is a take of one sound), each (every
          file is a sound of its own), chords (another kind of chord is another sound), versions (a hit and its
          processed versions are one sound)
  most    the most files it may give, all categories together, and `of: {CATEGORY: files}` for some of them
  style   a style of drum loop with a folder of its own, at any tempo, and every loop kept (garage)

`why` and `agreed` are for people. Where rows of two folders disagree the deeper folder wins. This module names no pack.
"""
from __future__ import annotations

import re
from functools import lru_cache

from ..settings import ConfigError, for_module

IS = {
    "piano": "a sampled keyboard, note by note: PIANO's alone, and capped",
    "orchestra": "a sampled orchestral instrument, note by note: ACOUSTIC's alone, and capped",
    "instrument": "another instrument sampled note by note: capped",
    "struck": "struck objects: ACOUSTIC's, in its mallet band",
    "synth": "a synth or a drum machine, whatever instrument its patches are named for: never ACOUSTIC's",
    "percussion": "acoustic percussion: a sound the votes give SYNTH is PERC's",
    "strings": "an orchestra's strings, a folder an instrument: ACOUSTIC's", "brass": "...its brass", "woodwinds": "...its woodwinds",
    "acoustic kit": "recorded drum kits, whose kits come first in 00_KITS",
    "driven": "its clipping is its sound", "classic breaks": "its drum loops are classic breaks",
    "copies": "copies of files that are elsewhere too: one with a twin is left out",
    "maker": "a folder of packs, a folder each", "instruments": "...of instruments, which PIANO and ACOUSTIC all look through",
    "named": "its name, or its packs', may lead a folder's name", "favored": "a nudge in the melodic categories",
}
NAMES = ("one", "each", "chords", "versions")
FIELDS = {"folder", "word", "is", "in", "never", "names", "most", "of", "style", "why", "agreed"}

PACKS = for_module("packtable")("PACKS", [],
    "What your packs are, one row a folder (an overlay's packs table; docs/curation.md, \"Your packs\").")


def listed(v) -> tuple:
    return () if v is None else tuple(v) if isinstance(v, (list, tuple, set)) else (v,)


def check(rows) -> None:
    """Stops at the first row that can't be read, in one line."""
    for row in rows:
        what = f"packs: {row.get('folder') if isinstance(row, dict) else row!r}"
        if not isinstance(row, dict) or not isinstance(row.get("folder"), str) or not row["folder"].strip("/ "):
            raise ConfigError(f"{what}: each row names its folder, a path from the library's top")
        if odd := sorted(set(row) - FIELDS):
            raise ConfigError(f"{what}: {odd[0]!r} isn't one of {', '.join(sorted(FIELDS))}")
        if odd := [x for x in listed(row.get("is")) if x not in IS]:
            raise ConfigError(f"{what}: is {odd[0]!r}: one of {', '.join(IS)}")
        if row.get("names") not in (None, *NAMES):
            raise ConfigError(f"{what}: names {row['names']!r}: one of {', '.join(NAMES)}")
        counts = [*listed(row.get("most")), *(row.get("of") or {}).values()]
        if any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in counts) or sum(counts[1:]) > sum(counts[:1]):
            raise ConfigError(f"{what}: most is a number of files, and of divides it over categories")
        if (style := row.get("style")) is not None and (not re.fullmatch(r"[a-z]{2,12}", str(style)) or style in ("classic", "full", "tops")):
            raise ConfigError(f"{what}: style {style!r}: one word of 2 to 12 small letters, and not classic, full or tops")


def read(packs) -> list:
    """[(the folder's prefix, its word as a regex or None, the row)], the deepest folders first."""
    return [(row["folder"].strip("/ ").lower() + "/", re.compile(rf"(?<![a-z]){re.escape(row['word'])}(?![a-z])", re.I) if row.get("word") else None, row)
            for row in sorted(packs, key=lambda r: -r["folder"].strip("/ ").count("/"))]


check(PACKS)
_ROWS = read(PACKS)


@lru_cache(maxsize=65536)
def _of_folder(folder) -> tuple:
    return tuple((word, row) for top, word, row in _ROWS if folder.startswith(top))


def rows(rel) -> list:
    """The rows that speak for a file (its path from the library's top), the deepest folder's first."""
    folder, _, name = (rel or "").lower().rpartition("/")
    return [row for word, row in _of_folder(folder + "/") if word is None or word.search(name)]


def is_a(rel, *kinds) -> bool:
    """Whether a file's pack is one of these (IS)."""
    return any(k in listed(row.get("is")) for row in rows(rel) for k in kinds)


def says(rel, field):
    """What the deepest folder's row says of a file in this field, or None."""
    return next((row[field] for row in rows(rel) if row.get(field) is not None), None)


def never(rel) -> set:
    """The categories a file's rows keep it out of, or {"all"}."""
    return {c for row in rows(rel) for c in listed(row.get("never"))}


def folders(*kinds) -> list:
    """The folders of the packs that are one of these, as the table spells them."""
    return [row["folder"].strip("/ ") for row in PACKS if set(kinds) & set(listed(row.get("is")))]


def having(field) -> list:
    """The rows that say something in this field."""
    return [row for row in PACKS if row.get(field) is not None]
