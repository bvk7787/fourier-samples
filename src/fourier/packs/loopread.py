"""What a build reads from a loop's audio: the silence at its ends, its silent share, its low end, the tempo its length gives and
its onsets. Reading them is most of a build's work, so each answer is kept in ~/.fourier/cache/loopread.sqlite.

An answer is keyed by the file as it stands (or, for onsets, by the audio itself), by the library versions and by this
file's own bytes: any edit here, a comment too, reads every loop again. So nothing here may use other fourier code,
except to find the home folder (tests/test_loopread.py). FOURIER_NO_AUDIO_CACHE=1 keeps nothing."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
import time
from contextlib import suppress
from functools import lru_cache
from pathlib import Path

import numpy as np

_SOURCE = Path(__file__).read_bytes()       # as this process loaded it: an edit during a build changes nothing
_DB: dict = {}                              # {(process, store): its connection, or None to do without}

LOOP_QUIET_DB = -60.0       # a lead-in is under this, from the peak
LOOP_PAD_DBFS = -90.0       # a pad at the end is under this: zeros or 16-bit dither
LOOP_SILENT_DB = -40.0      # a loop's silent share is counted from this, from the peak
LOW_HZ = (40.0, 120.0)      # a kick's body; under it is rumble
ONSET_MIN_RISE_DB = 3.0     # an onset's envelope rises at least this much within 2 ms

# A drum loop no name, folder, REX2 file or analyzer gives a tempo is often one or two bars, too short
# for an analyzer. Its length alone says nothing (one, two, four or eight bars of any length fit some
# tempo), so its hits have to agree: they sit on the 16ths of the bars its length makes. Over 259 loops
# whose name or folder states the tempo, 0.55 keeps about 95% of them whole and 1% of them cut short.
# Few hits line up by luck far more often, so they have to sit closer: n random ones pass
# LENGTH_LUCK / n (squared) about 1 time in 50.
LENGTH_BARS = (1, 2, 4, 8)
LENGTH_TEMPO = (90.0, 180.0)    # one of those counts lands in this octave, whatever the length
LENGTH_GRID_MIN = 0.55          # how closely its hits sit on the grid: 1 on it, 0 anywhere
LENGTH_LUCK = 4.6
LENGTH_HITS_MIN = 6


@lru_cache(maxsize=1)
def _code() -> str:
    import librosa
    import numba
    import scipy
    import soundfile as sf
    v = [m.__version__ for m in (np, scipy, librosa, numba, sf)] + [sf.__libsndfile_version__, sys.version]
    return hashlib.sha256(_SOURCE + repr(v).encode()).hexdigest()


def _open():
    """This process's connection to the store, or None to do without. A damaged store is deleted and started
    again: it holds nothing a build can't work out."""
    from ..paths import home_path
    p = home_path("cache", "loopread.sqlite")
    k = os.getpid(), str(p)
    for _ in range(2):
        if k in _DB:
            break
        try:
            _DB[k] = _connect(p)
        except sqlite3.OperationalError:        # busy, full or read-only
            _DB[k] = None
        except (sqlite3.DatabaseError, OSError):
            for x in ("", "-wal", "-shm"):
                with suppress(OSError):
                    os.unlink(str(p) + x)
    return _DB.setdefault(k, None)


def _connect(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(p, timeout=60, isolation_level=None, check_same_thread=False)
    for _ in range(20):             # two workers switching a new store at once: SQLite doesn't wait for this
        try:
            c.execute("PRAGMA journal_mode=WAL")
            break
        except sqlite3.OperationalError:
            time.sleep(0.05)
    c.execute("CREATE TABLE IF NOT EXISTS kept (key TEXT PRIMARY KEY, answer TEXT) WITHOUT ROWID")
    c.execute("SELECT key, answer FROM kept LIMIT 1").fetchone()
    return c


def _kept(what, work):
    """work(), or what it gave before for the same key and code. An error is raised, never kept. The checksum covers
    the key too: a store deleted while others have it open can give one key's row for another's."""
    if os.environ.get("FOURIER_NO_AUDIO_CACHE", "") in ("1", "true", "yes"):
        return work()
    k = hashlib.sha256(repr((_code(), what)).encode()).hexdigest()
    c = _open()
    try:
        row = c and c.execute("SELECT answer FROM kept WHERE key = ?", (k,)).fetchone()
        if row and (a := str(row[0]))[:16] == _sum(k + a[16:]):
            return json.loads(a[16:])
    except sqlite3.DatabaseError:
        c = None
    got = work()
    try:
        if c:
            a = json.dumps(got)
            c.execute("INSERT OR REPLACE INTO kept VALUES (?, ?)", (k, _sum(k + a) + a))
    except sqlite3.Error:
        pass
    return got


def _sum(a) -> str:
    return hashlib.sha256(a.encode()).hexdigest()[:16]


def look(path, st):
    """((lead, tail) silence in seconds, silent share, low share) of a loop, st its os.stat: all nothing when it can't be
    read, and asked again by the next build. ctime is in the key: an edit or a swap that puts size and mtime back
    still moves it."""
    return _ask("ends", str(path), (st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)) or ((0.0, 0.0), 0.0, None)


def length_tempo(path, st):
    """The tempo a drum loop's length gives it (LENGTH_BARS, above), or None; st as in look."""
    return _ask("length", str(path), (st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino))


@lru_cache(maxsize=65536)
def _ask(what, path, stamp):
    try:
        return _kept((what, path, stamp), lambda: (_silence if what == "ends" else _length_tempo)(path))
    except Exception:
        return None


def _silence(path):
    import soundfile as sf
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    return _ends(y, sr), silent_share_audio(y, sr), low_share(y, sr)


def _ends(y, sr):
    a = np.abs(y).max(axis=1)
    pk = _peak(a)
    if not pk:
        return 0.0, 0.0
    on = np.nonzero(a > pk * 10 ** (LOOP_QUIET_DB / 20.0))[0]
    snd = np.nonzero(a > 10 ** (LOOP_PAD_DBFS / 20.0))[0]
    return float(on[0]) / sr, float(len(a) - 1 - snd[-1]) / sr


def _peak(a) -> float:
    """The peak of a loop's levels, or 0 when it has no sound to measure: all of it under LOOP_PAD_DBFS, or a value
    in it that isn't a number."""
    pk = float(a.max()) if len(a) else 0.0
    return pk if 10 ** (LOOP_PAD_DBFS / 20.0) < pk < np.inf else 0.0


def low_share(y, sr):
    """The share of a loop's energy (frames x channels) at LOW_HZ, of all of it above, or None for one with no sound."""
    if not _peak(np.abs(y).max(axis=1)):
        return None
    power = (np.abs(np.fft.rfft(y - y.mean(axis=0), axis=0)) ** 2).sum(axis=1)
    lo, hi = (int(np.ceil(f * len(y) / sr)) for f in LOW_HZ)
    return float(power[lo:hi].sum() / power[lo:].sum())


def silent_share_audio(y, sr):
    """The silent share of a loop (frames x channels)."""
    y = np.asarray(y, dtype="float32")
    if y.ndim == 1:
        y = y[:, None]
    a = np.abs(y).max(axis=1)
    pk = _peak(a)
    if not pk:
        return 1.0
    on = np.nonzero(a >= pk * 10 ** (LOOP_SILENT_DB / 20.0))[0]
    ends = int(on[0]) + (len(a) - 1 - int(on[-1]))
    fl = max(1, int(sr * 0.02))
    n = len(a) // fl
    gap = 0
    if n >= 3:
        pw = np.square(y[:n * fl].astype("float64")).mean(axis=1).reshape(n, fl).mean(axis=1)
        db = 10.0 * np.log10(pw / pk ** 2 + 1e-30)
        loud = np.nonzero(db >= LOOP_SILENT_DB + 10.0)[0]
        if len(loud) >= 2:
            q = np.concatenate(([0], (db[loud[0]:loud[-1] + 1] < LOOP_SILENT_DB - 10.0).astype(int), [0]))
            d = np.diff(q)
            runs = np.nonzero(d == -1)[0] - np.nonzero(d == 1)[0]
            gap = int(runs.max()) * fl if len(runs) else 0
    return min(1.0, (ends + gap) / len(a))


def _hits(y, sr):
    """(times in seconds, strengths) of the hits in mono audio: peaks of its spectral flux."""
    hop, win = max(1, int(sr * 0.005)), int(sr * 0.02)
    n = (len(y) - win) // hop
    if n < 8:
        return np.zeros(0), np.zeros(0)
    frames = np.lib.stride_tricks.sliding_window_view(y, win)[::hop][:n] * np.hanning(win)
    spec = np.abs(np.fft.rfft(frames, 1024 if win <= 1024 else win, axis=1))
    loud = np.log1p(100 * spec / (spec.max() + 1e-9))
    flux = np.maximum(np.diff(loud, axis=0, prepend=np.zeros((1, loud.shape[1]))), 0).sum(1)
    top = flux.max()
    at = [i for i in range(n) if flux[i] > 0.12 * top and flux[i] >= flux[max(0, i - 6):i + 7].max()]
    return np.array(at) * hop / sr, flux[at]


def _on_grid(times, strengths, dur, steps) -> float:
    """How closely hits sit on `steps` even steps of a loop, 0 to 1."""
    turns = np.exp(2j * np.pi * times * steps / dur)
    return float(abs((strengths * turns).sum()) / strengths.sum())


def _length_tempo(path):
    import soundfile as sf
    info = sf.info(path)
    dur = info.frames / info.samplerate
    bars = next((n for n in LENGTH_BARS if dur and LENGTH_TEMPO[0] <= 240.0 * n / dur < LENGTH_TEMPO[1]), None)
    if bars is None:
        return None
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    times, strengths = _hits(y.mean(1), sr)
    if len(times) < LENGTH_HITS_MIN:
        return None
    need = max(LENGTH_GRID_MIN, (LENGTH_LUCK / len(times)) ** 0.5)
    fit = max(_on_grid(times, strengths, dur, k * bars) for k in (16, 8))
    return round(240.0 * bars / dur, 2) if fit >= need else None


def onsets(y, sr):
    """_onsets, kept by the audio itself (slicing and the grid ask it of the same loop)."""
    y = np.ascontiguousarray(y)
    k = hashlib.sha256(y.tobytes()).hexdigest(), y.shape, y.dtype.str, sr
    return np.array(_kept(k, lambda: _onsets(y, sr).tolist()))


def _onsets(y, sr):
    """Attack times (s): librosa onsets refined to the steepest rise of the 0.5 ms envelope
    near each (the point 30% of the way up that rise), plus a hit at 0 when the file opens
    loud and the detector missed it. Refining by the rise, not by the first sample at 30% of
    the window's peak, keeps a hit over a ringing ride or cymbal from reading 25-35 ms early
    (which would rotate a ride loop or a break that is on its grid)."""
    import librosa
    hop = 64
    env = librosa.onset.onset_strength(y=y.astype("float32"), sr=sr, hop_length=hop, center=False)
    fr = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=hop, units="frames")
    w = max(1, int(sr * 0.0005))
    k = max(1, int(sr * 0.002))
    lev = np.sqrt(np.convolve(y * y, np.ones(w) / w, "same"))
    ldb = 20 * np.log10(lev + 1e-7)
    out = []
    for f in fr:
        s0, s1 = max(k, int((f - 12) * hop)), min(len(y), int((f + 12) * hop) + 2048)
        if s1 - s0 < 2:
            continue
        rise = ldb[s0:s1] - ldb[s0 - k:s1 - k]
        i = s0 + int(np.argmax(rise))                                 # end of the steepest 2 ms rise
        if rise[i - s0] < ONSET_MIN_RISE_DB:                          # no attack to place here
            continue
        lo, hi = float(lev[i - k]), float(lev[i])
        j = i - k + int(np.argmax(lev[i - k:i + 1] >= lo + 0.3 * (hi - lo)))
        out.append(j / sr)
    out = sorted(out)
    out = [t for n, t in enumerate(out) if n == 0 or t - out[n - 1] > 0.005]   # one per hit
    w = max(1, int(sr * 0.01))
    if len(y) > w and (not out or out[0] > 0.015):
        head = float(np.sqrt(np.mean(y[:w] ** 2)))
        body = float(np.sqrt(np.mean(y ** 2)))
        if body > 0 and head >= body * 10 ** (-12 / 20):
            out.insert(0, 0.0)
    return np.array(sorted(out))
