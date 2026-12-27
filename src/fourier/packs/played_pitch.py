"""The pitch a finished one-shot plays, read by YIN, and what a tuning that lands off C is worth.

verify reads every tuned file of the master with it. The build asks it first (curate/notes.py
_second_opinion), of the source: its own roots come from Sononym and pYIN, and a bell or a metal hit
has no one pitch for two readings to agree on.
"""
from __future__ import annotations

import math

import numpy as np

STEADY = 0.6                 # share of a sound's frames within half a semitone of its pitch
PITCH_FAIL = 1.5             # a sound-rooted tuning this far from C (semitones) fails...
HARMONICS = (3, 4, 5, 7, 12)  # ...unless it's within HARMONIC_TOL of one of these steps (semitones)
HARMONIC_TOL = 0.35
FMIN, FMAX = 30.0, 2000.0    # the pitch range read, as the build's pYIN reads it
RAIL = 1.02                  # a median within 2% of either end is the tracker's rail, no reading


def pc_off(midi: float) -> float:
    """Semitones from the nearest C, octaves ignored: -6 to under 6."""
    return (float(midi) + 6.0) % 12.0 - 6.0


def pitch(x, sr) -> float | None:
    """The MIDI pitch a one-shot holds past its attack (YIN, its first 3 s), or None when no
    pitch holds steady over most of its sounding frames, or it sits on FMIN or FMAX."""
    import librosa
    y = x.mean(axis=1)[: int(sr * 3)]
    a = np.abs(y)
    if not a.size or a.max() <= 0:
        return None
    y = y[int(np.argmax(a > 0.1 * a.max())) + int(0.05 * sr):]
    n = 1 << math.ceil(math.log2(2.2 * sr / FMIN))          # two periods of FMIN a frame
    if len(y) < max(n, int(0.15 * sr)):
        return None
    f0 = librosa.yin(y, fmin=FMIN, fmax=FMAX, sr=sr, frame_length=n)
    rms = librosa.feature.rms(y=y, frame_length=n, hop_length=n // 4)[0]
    k = min(len(f0), len(rms))
    f0, rms = f0[:k], rms[:k]
    loud = rms > rms.max() * 10 ** (-30 / 20)
    if loud.sum() < 3:
        return None
    hz = float(np.median(f0[loud]))
    if hz < FMIN * RAIL or hz > FMAX / RAIL:
        return None
    midi = librosa.hz_to_midi(f0[loud])
    mid = float(np.median(midi))
    return mid if float(np.mean(np.abs(midi - mid) <= 0.5)) >= STEADY else None


def pitch_level(off: float, sound_rooted: bool) -> str | None:
    """FAIL, WARN or None for a tuned one-shot whose re-detected pitch is `off` semitones from
    C. YIN here and the build's pYIN read complex timbres differently, so only a sound-rooted
    tuning far off C (PITCH_FAIL) and on no harmonic interval fails; the rest is a listening call."""
    if abs(off) < 0.5:
        return None
    harmonic = any(abs(pc_off(off - s * h)) <= HARMONIC_TOL for h in HARMONICS for s in (1, -1))
    return "FAIL" if sound_rooted and abs(off) >= PITCH_FAIL and not harmonic else "WARN"
