"""What a file does over time: whether a sound moves while it plays (how far its level and its
brightness travel), whether a kick has another drum in it, and whether a file stops mid-sound.

A bass or a synth that sits still is one cycle held; one that moves has a filter, an envelope or
a detune doing something. Curation takes the moving ones first (listen.py). Everything is
measured once a file and kept under ~/.fourier/cache/ear until the file changes.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

LEVEL_DB, BRIGHT_OCT = 3.0, 0.3     # it moves when either travels at least this far
TREBLE_DB = -45.0                   # a kick with more late treble than this has another drum in it
QUIET_DB = -120.0                   # what a file too short to have any late treble measures
END_LEVEL = 0.05                    # a file at this share of its loudest when it stops is still going
HIT_DB = 6.0                        # a rise this fast and big is a new hit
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


def _measured(paths, name, fn, fits) -> dict:
    """{path: fn(path)} of the files it could read, each measured once and kept in
    ~/.fourier/cache/ear/<name>.json until it changes. A file still in the cloud isn't downloaded for
    this: it has no measure until it's here. fits: whether a kept measure is one fn gives; one that
    isn't (another version's, a damaged file's) is taken again."""
    from ...platforms import cloud_only
    from ...paths import home_path
    f = home_path("cache", "ear", f"{name}.json")
    try:
        kept = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        kept = {}
    kept = {p: e for p, e in kept.items() if isinstance(e, list) and len(e) == 2 and fits(e[1])} \
        if isinstance(kept, dict) else {}
    stamps = {p: _stamp(p) for p in paths}
    todo = [p for p, st in stamps.items() if st and (p not in kept or kept[p][0] != st) and not cloud_only(p)]
    if todo:
        with ThreadPoolExecutor(_THREADS) as ex:
            # (one that couldn't be read isn't kept: a cloud drive's read can fail once)
            kept.update({p: [stamps[p], got] for p, got in zip(todo, ex.map(fn, todo)) if got is not None})
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_name(f".{f.name}.{os.getpid()}")
            tmp.write_text(json.dumps(kept), encoding="utf-8")
            os.replace(tmp, f)
        except OSError:
            pass                    # (measured again next time)
    return {p: kept[p][1] for p, st in stamps.items() if st and p in kept and kept[p][0] == st}


def _number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _pair(x) -> bool:
    return isinstance(x, (list, tuple)) and len(x) == 2 and _number(x[0]) and (x[1] is None or _number(x[1]))


def moving(paths, category) -> set:
    """The paths of the sounds that move. One that couldn't be read counts as still."""
    return {p for p, got in _measured(paths, f"motion-{category}", measure, _pair).items() if moves(got)}


def _start(path, seconds):
    """(samples, rate) of a file's first `seconds` from the moment it sounds, or None."""
    import soundfile as sf
    try:
        with sf.SoundFile(path) as f:
            sr = f.samplerate
            y = f.read(frames=int(READ_S * sr), dtype="float32", always_2d=True).mean(1)
    except Exception:
        return None
    if not len(y) or not np.isfinite(y).all() or not np.abs(y).max():
        return np.zeros(0, np.float32), sr
    a = np.abs(y)
    return y[int(np.argmax(a > 0.1 * a.max())):][:int(seconds * sr)], sr


def late_treble(path) -> float | None:
    """How much treble (over 4 kHz) a kick still has 50 to 400 ms in, in dB against the peak of its own
    low end (under 250 Hz). A kick's click is over by then, so what is left is another drum."""
    got = _start(path, 0.5)
    if got is None:
        return None
    y, sr = got
    hop, win = int(0.01 * sr), 1024
    at = range(0, len(y) - win + 1, max(1, hop))        # (a step every 10 ms)
    late = list(range(5, min(40, len(at))))
    if not late or sr < 12000:
        return QUIET_DB
    power = np.abs(np.fft.rfft(np.stack([y[i:i + win] for i in at]) * np.hanning(win), axis=1)) ** 2
    hz = np.fft.rfftfreq(win, 1 / sr)
    low, high = power[:, hz < 250].sum(1).max(), power[late][:, hz > 4000].sum(1)
    return float(max(QUIET_DB, np.percentile(10 * np.log10((high + 1e-12) / (low + 1e-12)), 75)))


def with_another_drum(paths) -> set:
    """The paths of the kicks that have another drum in them. One that couldn't be read has none."""
    return {p for p, db in _measured(paths, "treble-KICKS", late_treble, _number).items() if db > TREBLE_DB}


def ending(path) -> tuple | None:
    """(how loud a file still is over its last quarter second against its loudest, 0 to 1; how many
    times it is hit): after the first hit's peak, a hit is a rise of HIT_DB inside 80 ms that gets
    within 24 dB of the loudest."""
    got = _start(path, READ_S)
    if got is None:
        return None
    y, sr = got
    hop, win = int(0.01 * sr), int(0.03 * sr)
    if not hop or len(y) < 0.2 * sr:
        return 0.0, 1
    level = np.array([np.sqrt(np.mean(y[a:a + win] ** 2)) for a in range(0, len(y) - win + 1, hop)])
    level = level / max(level.max(), 1e-9)
    db = 20 * np.log10(level + 1e-6)
    first = next((k for k in range(len(db)) if db[k] > -24 and db[k] >= db[k:k + 9].max() - 0.5), 0)   # (its attack is over)
    hits, rising = 1, False
    for k in range(first + 1, len(db)):
        up = db[k] - db[max(first, k - 8):k].min() >= HIT_DB
        if up and not rising and db[k] > -24:
            hits, rising = hits + 1, True
        elif not up:
            rising = False
    return float(level[-25:].mean()), int(hits)


def looping(paths) -> set:
    """The paths of the files that play as a loop: hit more than once, and stopped while they still
    sound. One held or fading hit isn't a loop, nor is one that couldn't be read."""
    return {p for p, (level, hits) in _measured(paths, "hits-SYNTH", ending, _pair).items() if level >= END_LEVEL and hits > 1}
