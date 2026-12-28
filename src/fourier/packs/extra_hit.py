"""Loops cut out of a longer recording at its silences: many run one hit past their last bar.

A sample CD plays a break for a few bars and stops on the next downbeat, so a piece cut at the
silences either side holds the loop and that hit. Its length still fits some tempo, only not its
own. For the packs EXTRA_HIT_RE names, loop_cut finds where the loop starts over: a hit near the
end that sounds like the first one, a whole number of bars in by the other hits.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

from . import tempo as _tempo
from .curate_config import EXTRA_HIT_RE
from ..places import library_rel

CUT_GRID_MIN = 0.6          # how closely the hits before a cut sit on the 16ths (_on_grid)
WHOLE_GRID_MIN = 0.8        # ...and those of a loop kept whole: an odd hit at its end throws them off less than this
CUT_LIKE_MIN = 0.9          # how like the first hit the extra one sounds (a correlation of their spectra)
CUT_BEATS_MAX = 0.6         # the most of a beat that goes: more is part of the loop, or another loop
CUT_NEAR = 0.05             # among the lengths about as close to the grid as the best, the longest cut wins
_LOOK_S = 0.06              # what of a hit is compared


def _spectrum(y, sr, at):
    w = int(_LOOK_S * sr)
    z = y[max(0, int(at * sr)):][:w]
    if len(z) < w / 3:
        return None
    s = np.log1p(50 * np.abs(np.fft.rfft(np.pad(z, (0, w - len(z))) * np.hanning(2 * w)[w:])))
    return np.array([b.mean() for b in np.array_split(s, 40)])


def _alike(a, b) -> float:
    if a is None or b is None or not a.std() or not b.std():
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _starts_over(y, sr, near) -> float:
    """The time within 20 ms of `near` from which the sound rises as it does from its start."""
    hop = max(1, sr // 1000)

    def rise(at):
        z = np.abs(y[int(at * sr):int((at + _LOOK_S) * sr)])
        n = len(z) // hop
        return np.log1p(50 * z[:n * hop].reshape(n, hop).mean(1))
    first, best = rise(0.0), (0.0, near)
    for k in range(-20, 21):
        at = near + k / 1000
        here = rise(at) if at > 0 else first[:0]
        n = min(len(first), len(here))
        if n >= 25:
            like = _alike(first[:n], here[:n])
            if like > best[0]:
                best = (like, at)
    return best[1]


def find_cut(y, sr) -> tuple[float, int] | None:
    """(the seconds a loop's audio is whole bars for, how many bars): its whole length, or up to
    the extra hit at its end. None when neither is whole bars by its hits. y: mono."""
    dur = len(y) / sr
    times, strengths = _tempo._hits(y, sr)
    if len(times) < _tempo.LENGTH_HITS_MIN:
        return None
    lead = float(times[0]) if times[0] < 0.05 else 0.0
    first, found = _spectrum(y, sr, lead), []
    lo, hi = _tempo.LENGTH_TEMPO
    for at in [None, *(float(t) for t in times[1:])]:
        length = dur if at is None else at - lead
        bars = next((n for n in _tempo.LENGTH_BARS if lo <= 240.0 * n / length < hi), None)
        if bars is None or dur - length > CUT_BEATS_MAX * length / (4 * bars):
            continue
        if at is not None and _alike(first, _spectrum(y, sr, at)) < CUT_LIKE_MIN:
            continue
        inside = times - lead < length - 0.02
        if inside.sum() < _tempo.LENGTH_HITS_MIN:
            continue
        need = max(WHOLE_GRID_MIN if at is None else CUT_GRID_MIN, (_tempo.LENGTH_LUCK / inside.sum()) ** 0.5)
        # (the 16ths only: triplets over four bars are the 16ths of three, and 8ths forgive an odd hit at the end)
        fit = _tempo._on_grid(times[inside] - lead, strengths[inside], length, 16 * bars)
        if fit >= need:
            found.append((fit, at is not None, length, bars))
    if not found:
        return None
    top = max(f[0] for f in found)
    _fit, cut, length, bars = max((f for f in found if f[0] >= top - CUT_NEAR), key=lambda f: f[1:3])
    return (round(_starts_over(y, sr, length), 3) if cut else dur), bars


@lru_cache(maxsize=8192)
def _cut_of(path, _stamp):
    try:
        import soundfile as sf
        y, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        return None
    return find_cut(np.nan_to_num(y.mean(1)), sr)


def named(path) -> bool:
    """Whether a file's pack is one EXTRA_HIT_RE names."""
    return bool(path) and bool(EXTRA_HIT_RE.search(library_rel(str(path))))


def loop_cut(path) -> tuple[float, int] | None:
    """find_cut for a file, or None when it can't be read here or is a cloud drive's placeholder."""
    from .. import platforms
    try:
        st = os.stat(path)
    except (OSError, TypeError, ValueError):
        return None
    return None if platforms.cloud_only(path) else _cut_of(str(path), (st.st_size, st.st_mtime_ns))
