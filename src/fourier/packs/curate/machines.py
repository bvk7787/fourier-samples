"""Which drum machine a hit is of, and whether two hits that sound almost alike are one drum: takes
or settings of one pack, or one machine sold in two packs. Two machines that happen to sound alike
aren't, and stay two choices (NEAR_COPY_COS, even.py).

The names are finer than the folder labels' (DRUM_MACHINES): a folder may call an LM-1 a LinnDrum.
"""
from __future__ import annotations

import os
import re
from collections import defaultdict
from functools import lru_cache

from ...places import library_rel
from ..curate_config import DRUM_MACHINES, DRUM_MACHINES_EXTRA, NEAR_COPY_MACHINES_EXTRA
from .notes import _pack_key2

# what a folder label joins, apart
_FINER = {
    "707": {"707": r"(?<![0-9])707(?![0-9])", "727": r"(?<![0-9])727(?![0-9])"},
    "linndrum": {"linndrum": r"(?<!lm1 )(?<!lm-1 )linn(?![ _-]*lm[ -]?1)|lindrum", "lm1": r"(?<![a-z])(?:linn[ _-]*)?lm[ -]?1(?![0-9])"},
}
# a sampler that others' machines are heard through: it names a hit only when no machine does
SAMPLERS = {"sp1200", "mpc60", "mpc3000"}


def _patterns() -> dict:
    by = defaultdict(list)
    extra = {tuple(x) for x in DRUM_MACHINES_EXTRA}
    for label, rx in DRUM_MACHINES:
        for name, finer in ({} if (label, rx) in extra else _FINER).get(label, {label: rx}).items():
            by[name].append(finer)
    for label, rx in NEAR_COPY_MACHINES_EXTRA:          # (one the code knows: another name for it)
        by[str(label)].append(rx)
    return {name: re.compile("|".join(f"(?:{rx})" for rx in rxs), re.I) for name, rxs in by.items()}


_RX = _patterns()


@lru_cache(maxsize=65536)
def machines(path: str) -> frozenset:
    """The machines a hit's file name says, or its folders where the name says none."""
    rel = library_rel(path or "")
    for text in (os.path.basename(rel), os.path.dirname(rel)):
        got = {name for name, rx in _RX.items() if rx.search(text)}
        if got:
            return frozenset(got - SAMPLERS or got)
    return frozenset()


def one_drum(a: str, b: str) -> bool:
    """Whether two hits that sound almost alike are of one machine, or of one pack that doesn't say they
    are of two."""
    m, n = machines(a), machines(b)
    return bool(m & n) or (_pack_key2(a) == _pack_key2(b) and not (m and n))
