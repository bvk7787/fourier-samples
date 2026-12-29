"""Sounds fitted to a device whose memory and loops they weren't cut for (a profile's
paths.pool_prepare: {CATEGORY: how}). Only the render changes: the master and the releases don't.

  tuned  only sounds the build tuned to C; one with no known note, or from a loop, stays out
  note   a sound past audio.max_duration_s stays out; one with a known note is tuned to C
  clip   the longest stretch that fits and is at least half sound, with a short fade at both ends
  loop   a steady stretch that fits, its end crossfaded into the sound just before its start, so
         it loops with no click; one with a known note is tuned to C, and one that decays so far
         that its loop would jump over JUMP_DB stays out
  table  the single cycles of each library folder as one wavetable of 64 cycles at C, one marker
         each (squid.wavetable_audio)

A stretch at least half silence never goes in, nor does a sound whose best stretch is. A note is
known when the file's name gives it and pYIN doesn't contradict it (a chord's or key's name: pYIN
hears its root, third or fifth), or when pYIN and YIN hear the same one. A note in a tuned file's
name becomes the C it plays.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..digest import md5_file
from . import manifests

HOW = ("tuned", "note", "clip", "loop", "table")
MAX_SEMIS = 6.0
CHORD = (0, 3, 4, 7)            # semitones over its root pYIN may hear in a chord
LOOP_MIN_S = 1.0
FADE_IN_S, FADE_OUT_S = .02, .1
CROSS_S = 2.0                   # a loop's crossfade, a quarter of a short sound at most
JUMP_DB = 6.0
FRAME_S = .25
CLIPS_S = (8.0, 6.0, 4.0, 3.0, 2.0, 1.5, 1.0, .5)      # shorter stretches tried where the longest is mostly silence
SILENT_DB, SILENT_BELOW = -60.0, 30.0       # a frame this quiet, or this far under the loudest, is silence


@dataclass
class Plan:
    skip: dict[str, str] = field(default_factory=dict)      # master path -> why it stays out
    how: dict[str, dict] = field(default_factory=dict)      # master path -> convert's prepare
    names: dict[str, str] = field(default_factory=dict)     # master path -> its new stem


_PLANS: dict[tuple, Plan] = {}


@lru_cache(maxsize=1)
def _code() -> str:
    """Part of a prepared file's cache key: the code that makes its audio."""
    from . import squid
    from .curate import audio
    parts = [inspect.getsource(x) for x in (sys.modules[__name__], squid.wavetable_audio, squid._cycle, squid._frames,
                                           squid._repeats, audio._repitch)]
    parts.append(repr((squid.CYCLE, squid.WT_FRAMES, squid.WT_PEAK, squid.SINGLE_MAX)))
    return hashlib.sha256("".join(parts).encode()).hexdigest()[:16]


def known_shift(path, name: str) -> tuple[float, float | None] | None:
    """(semitones to the nearest C, the pitch heard) of a sound whose note is known, else None."""
    from .curate import notes as N
    if N._name_multi_note(name):
        return None
    pc, heard = N._name_root_pc(name), N._detect_pitch(str(path))
    if pc is not None:
        if heard is not None:
            tones = (0,) if N._name_root_midi(name) is not None else CHORD
            if not any(N._pitches_agree(heard, pc + t) for t in tones):
                return None
        off = N._pc_off(heard, pc) if heard is not None and N._pitches_agree(heard, pc) else 0.0
        return round(-N._pc_off(pc + off, 0), 3), None
    if heard is None or not N._pitches_agree(heard, N._second_reading(str(path))):
        return None
    return round(-N._pc_off(heard, 0), 3), heard


def _tuned_name(stem: str, shift: float, heard: float | None) -> str:
    from .curate import notes as N
    return N._retuned_stem(stem, shift) if heard is None else N._renamed_detected_note(stem, shift, heard)


def plan(master_dir, device) -> Plan:
    """What the profile's pool_prepare does to each file of the master."""
    want = getattr(device, "pool_prepare", None) or {}
    mf = Path(master_dir) / "manifest.json"
    if not want or not mf.is_file():
        return Plan()
    max_s = float(device.max_duration_s or 0) or None
    key = (str(master_dir), mf.stat().st_mtime_ns, json.dumps(want, sort_keys=True), max_s)
    if key not in _PLANS:
        _PLANS[key] = _plan(Path(master_dir), want, max_s)
    return _PLANS[key]


def _fit(path: Path, e: dict, how: str, max_s: float | None) -> tuple[dict | None, str | None]:
    """(what convert does to a sound, why it stays out): note, clip and loop."""
    import soundfile as sf

    from .curate.audio import _repitch
    do: dict = dict(how=how, v=_code(), max_s=max_s)
    long = sf.info(str(path)).duration
    if how == "note" and max_s and long > max_s:
        return None, f"over {max_s:g} s"
    if how != "clip" and e.get("retune") is None and not e.get("pitch_conflict") and not (how == "note" and e.get("loop_row")):
        shift = known_shift(path, e["out"])
        if shift and .01 <= abs(shift[0]) <= MAX_SEMIS and not (
                how == "note" and max_s and long * 2 ** (-shift[0] / 12) > max_s):     # tuned down past max_s: as it is
            do.update(semis=shift[0], heard=shift[1])
    if how == "note":
        return (do if "semis" in do else None), None
    x, sr = sf.read(str(path), always_2d=True)
    y = _repitch(x.mean(1), sr, do.get("semis", 0))
    if how == "loop":
        if len(y) < LOOP_MIN_S * sr:
            return None, "too short to loop"
        z, share = loop(y, sr, max_s or len(y) / sr)
        if share >= .5 and jump(z, sr) > JUMP_DB:
            return None, "decays too far to loop"
    else:
        share = clip(y, sr, max_s or len(y) / sr)[1]
    return (None, "mostly silence") if share < .5 else (do, None)


def _plan(master: Path, want: dict[str, str], max_s: float | None) -> Plan:
    from . import squid
    man, p = manifests.read(master / "manifest.json"), Plan()
    for cat, how in want.items():
        es = ((man.get("categories") or {}).get(cat) or {}).get("entries", [])
        if how == "table":
            hints = squid.wave_hints(man)
            by = {f"{cat}/{e['out']}": e for e in es}
            for group in squid.wave_tables(man, set(by)):
                first = group[0]
                p.how[first] = dict(how=how, v=_code(), files=[str(master / g) for g in group],
                                    md5=[by[g].get("out_md5") or md5_file(master / g) for g in group], hints=[hints[g] for g in group])
                p.skip.update({g: "in its folder's table" for g in group[1:]})
                if len(group) > 1:
                    folder = os.path.basename(os.path.dirname(by[first].get("src") or ""))
                    p.names[first] = re.sub(r"[^\w.+-]+", "_", folder).strip("_") or Path(first).stem
            continue
        for e in es:
            rel = f"{cat}/{e['out']}"
            if how == "tuned":
                if not squid._tuned(e):
                    p.skip[rel] = "no known note"
                continue
            try:
                do, why = _fit(master / rel, e, how, max_s)
            except (OSError, RuntimeError):     # unreadable: its conversion says so
                continue
            if why:
                p.skip[rel] = why
            elif do:
                heard = do.pop("heard", None)
                p.how[rel] = do
                stem = _tuned_name(Path(e["out"]).stem, do.get("semis", 0), heard) if "semis" in do else None
                if stem and stem != Path(e["out"]).stem:
                    p.names[rel] = stem
    return p


def _db(x) -> np.ndarray:
    return 20 * np.log10(np.maximum(x, 1e-9))


def _frames(y: np.ndarray, sr: int, s: float) -> np.ndarray:
    n = max(1, int(s * sr))
    k = max(1, len(y) // n)
    return _db(np.sqrt((y[:k * n].reshape(k, -1) ** 2).mean(1)) if len(y) >= n else np.array([np.sqrt((y ** 2).mean())]))


def _windows(y: np.ndarray, sr: int, n: int, first: int = 0) -> list[tuple[float, int]]:
    """(the share of a window of n that isn't silence, where it starts), every quarter second."""
    lev = _frames(y, sr, FRAME_S)
    on, step = lev > max(SILENT_DB, lev.max() - SILENT_BELOW), int(FRAME_S * sr)
    out = []
    for s in range(first, max(first, len(y) - n) + 1, step):
        part = on[s // step:max(s // step + 1, (s + n) // step)]
        out.append((round(float(part.mean()), 2) if len(part) else 0.0, s))
    return out


def clip(y: np.ndarray, sr: int, max_s: float) -> tuple[np.ndarray, float]:
    """The longest stretch that is at least half sound (or the best there is), faded, and its share of sound."""
    best = (-1.0, 0, 0)
    for n in [min(len(y), int(s * sr)) for s in (max_s, *(c for c in CLIPS_S if c < max_s))]:
        share, s = max(_windows(y, sr, n), key=lambda w: (w[0], -w[1]))
        if share > best[0]:
            best = (share, s, n)
        if share >= .5:
            break
    y = y[best[1]:best[1] + best[2]].copy()
    a, b = min(int(FADE_IN_S * sr), len(y) // 4), min(int(FADE_OUT_S * sr), len(y) // 4)
    y[:a] *= np.linspace(0, 1, a)
    y[len(y) - b:] *= np.linspace(1, 0, b)
    return y, max(best[0], 0.0)


def loop(y: np.ndarray, sr: int, max_s: float) -> tuple[np.ndarray, float]:
    """y's steadiest stretch, looped: its last CROSS_S fade into the CROSS_S before its start, so
    the end runs into the start as the recording did. The end moves up to half a second to where
    the two match best, and the fade keeps their joint level, however alike they are. The loop and
    its share of sound."""
    from scipy.signal import correlate
    x = min(int(CROSS_S * sr), len(y) // 4)
    n = min(int(max_s * sr), len(y) - x)
    ws = _windows(y, sr, n, x)
    full = max(w[0] for w in ws)

    def rough(s: int) -> float:
        lev = _frames(y[s:s + n], sr, .5)
        return float(lev.std() + abs(_frames(y[s - x:s], sr, x / sr)[0] - _frames(y[s + n - x:s + n], sr, x / sr)[0]))
    s = min((s for w, s in ws if w >= full - .05), key=rough)
    pre, room = y[s - x:s], min(sr // 2, n // 8)
    span = y[s + n - x - room:s + n]
    hits = correlate(span, pre, "valid", "fft")
    total = np.concatenate([[0.0], np.cumsum(span ** 2)])
    power = np.maximum(total[x:] - total[:-x], 0)
    at = int(np.argmax(hits / np.sqrt(power * (pre ** 2).sum() + 1e-12)))
    n -= room - at
    out = y[s:s + n].copy()
    end = out[n - x:]
    r = float(np.clip((end * pre).sum() / np.sqrt((end ** 2).sum() * (pre ** 2).sum() + 1e-12), 0, 1))
    t = np.linspace(0, np.pi / 2, x)
    a, b = np.cos(t), np.sin(t)
    out[n - x:] = (end * a + pre * b) / np.sqrt(1 + 2 * r * a * b)
    return out, full


def jump(z: np.ndarray, sr: int) -> float:
    """How far a loop's level climbs or drops (dB) from just before its crossfade to its start."""
    x = min(int(CROSS_S * sr), len(z) // 4)
    return float(abs(_frames(z[:x], sr, x / sr)[0] - _frames(z[len(z) - 2 * x:len(z) - x], sr, x / sr)[0]))


def prepare(y: np.ndarray, sr: int, do: dict) -> np.ndarray:
    """One mono sound (float) as pool_prepare wants it."""
    if do.get("semis"):
        from .curate.audio import _repitch
        peak = float(np.abs(y).max(initial=0))
        y = _repitch(y, sr, do["semis"])
        y = y * min(1.0, peak / max(float(np.abs(y).max(initial=0)), 1e-9))
    if do["how"] in ("clip", "loop"):
        y = (clip if do["how"] == "clip" else loop)(y, sr, do["max_s"])[0]
    peak = float(np.abs(y).max(initial=0))
    return y * (.99 / peak) if peak > .99 else y


def table(do: dict) -> tuple[np.ndarray, list[int]]:
    """(16-bit samples, a marker per cycle) of a folder's wavetable. Cycles are read sample for
    sample, whatever rate their file claims."""
    import soundfile as sf

    from . import squid
    ys = [sf.read(f, always_2d=True)[0].mean(1) for f in do["files"]]
    samples, sets = squid.wavetable_audio(ys, [(int(z), bool(s)) for z, s in do["hints"]])
    return samples, [c.start // 2 for c in sets]
