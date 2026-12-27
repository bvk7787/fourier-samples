"""Whether a sound moves while it plays: how far its level and its brightness travel.

A bass or a synth that sits still is one cycle held; one that moves has a filter, an envelope or
a detune doing something. Curation takes the moving ones first (listen.py). Measured once a file
and kept under ~/.fourier/cache/ear until the file changes.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

LEVEL_DB, BRIGHT_OCT = 3.0, 0.3     # it moves when either travels at least this far
READ_S = 60                         # the most of a file that is read
_THREADS = 4


def measure(path) -> tuple | None:
    """(level spread in dB, brightness spread in octaves or None) between a file's first and last
    audible moment, or None when it can't be read. One too short or too quiet to say sits still."""
    import soundfile as sf
    try:
        with sf.SoundFile(path) as f:
            sr = f.samplerate
            y = f.read(frames=int(READ_S * sr), dtype="float32", always_2d=True).mean(1)
    except Exception:
        return None
    hop = max(1, int(0.05 * sr))
    if len(y) < 2 * hop or not np.isfinite(y).all():
        return 0.0, None
    level = np.array([np.sqrt(np.mean(y[a:a + hop] ** 2)) for a in range(0, len(y) - hop, hop)]) + 1e-9
    heard = np.flatnonzero(level > level.max() * 0.01)
    a, b = heard[0], heard[-1] + 1
    db = 20 * np.log10(level[a:b] / level.max())
    db = db[1:-1] if len(db) > 4 else db            # (the first and last step hold the attack and the end)
    travel = float(np.percentile(db, 95) - np.percentile(db, 5))
    s, win = y[a * hop:b * hop], 4096
    centers = []
    for i in range(0, len(s) - win + 1, max(win // 2, len(s) // 40)):
        w = s[i:i + win]
        if np.sqrt(np.mean(w ** 2)) <= level.max() * 0.03:
            continue
        spec = np.abs(np.fft.rfft(w * np.hanning(win)))
        centers.append(float((spec * np.fft.rfftfreq(win, 1 / sr)).sum() / max(spec.sum(), 1e-12)))
    if len(centers) < 3:
        return travel, None
    lo, hi = np.percentile(centers, 5), np.percentile(centers, 95)
    return travel, float(np.log2(max(hi, 1.0) / max(lo, 1.0)))


def moves(got) -> bool:
    """Whether a measured sound moves. One that couldn't be read doesn't count as moving."""
    return bool(got) and (got[0] >= LEVEL_DB or (got[1] is not None and got[1] >= BRIGHT_OCT))


def _stamp(path):
    try:
        st = os.stat(path)
    except OSError:
        return None
    return [st.st_size, st.st_mtime_ns]


def moving(paths, category) -> set:
    """The paths of the sounds that move. A file still in the cloud isn't downloaded for this:
    it counts as still until it's here."""
    from ...platforms import cloud_only
    from ...paths import home_path
    f = home_path("cache", "ear", f"motion-{category}.json")
    try:
        kept = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        kept = {}
    stamps = {p: _stamp(p) for p in paths}
    todo = [p for p, st in stamps.items() if st and (kept.get(p) or [None])[0] != st and not cloud_only(p)]
    if todo:
        with ThreadPoolExecutor(_THREADS) as ex:
            # (one that couldn't be read isn't kept: a cloud drive's read can fail once)
            kept.update({p: [stamps[p], got] for p, got in zip(todo, ex.map(measure, todo)) if got})
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_name(f".{f.name}.{os.getpid()}")
            tmp.write_text(json.dumps(kept), encoding="utf-8")
            os.replace(tmp, f)
        except OSError:
            pass                    # (measured again next time)
    return {p for p, st in stamps.items() if st and p in kept and kept[p][0] == st and moves(kept[p][1])}
