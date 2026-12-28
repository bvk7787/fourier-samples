"""Loop tempo: the tempo a loop is filed at, and the silence it's judged by.

_resolve_tempo reads a loop's tempo from its filename, its folder or the analysis, kept only
when the loop is whole bars at it (_bar_fit); _fold_tempo folds it into TEMPO_FOLD_RANGE when
that keeps whole beats. The loop silence checks (_quiet_ends, _mostly_silent) live here too.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache

import numpy as np

from .curate_config import TEMPO_FOLD_RANGE, BPM_NAME_RE, BPM_KEY_NAME_RE
from .limits import NAME_TEMPO_TOL_MS   # (verify's too)
from ..places import library_rel


# ---------------------------------------------------------------------------
# Loop tempo resolution
# ---------------------------------------------------------------------------
TEMPO_MIN, TEMPO_MAX = 60.0, 200.0
BAR_COUNTS = (1, 2, 4, 8, 16)
BAR_TOL_BEATS = 0.15            # a loop "fits" a tempo if it lands within this of whole bars
_BPM_WORD = re.compile(r"(\d{2,3}(?:\.\d+)?)\s*bpm", re.I)
_BPM_TOKEN = re.compile(r"(?:^|[_\s(\-])(\d{2,3})(?=[_\s)\-]|$)")
# a tempo written with decimals ("Lead 126.0 F"): a take number never is, so it is explicit
_BPM_DECIMAL = re.compile(r"(?:^|[_\s(\-])(\d{2,3}\.\d{1,2})(?=[_\s)\-]|$)")


def _filename_bpms(filename):
    """Tempos stated in the filename, 60-200, most explicit first: '75bpm' forms, then bare
    numbers ('_100_', '(100)') in order. A model number can come first ('X-78 Beat 120'),
    so callers try each rather than trusting the first."""
    stem = os.path.splitext(os.path.basename(filename or ""))[0]
    out = []
    for g in [m.group(1) for m in _BPM_WORD.finditer(stem)] + _BPM_TOKEN.findall(stem):
        v = float(g)
        if TEMPO_MIN <= v <= TEMPO_MAX and v not in out:
            out.append(v)
    return out


def _filename_tempos(filename):
    """[(tempo, explicit)] stated in the filename, 60-200: explicit '75bpm' and '120.0' forms
    first, then bare numbers ('_100_', '(100)'), which may be take numbers ("Loop 072")."""
    stem = os.path.splitext(os.path.basename(filename or ""))[0]
    out, seen = [], set()
    for explicit, gs in ((True, [m.group(1) for m in _BPM_WORD.finditer(stem)] + _BPM_DECIMAL.findall(stem)),
                         (False, _BPM_TOKEN.findall(stem))):
        for g in gs:
            v = float(g)
            if TEMPO_MIN <= v <= TEMPO_MAX and v not in seen:
                seen.add(v)
                out.append((v, explicit))
    return out


def _stated_in_name(filename, bpm):
    """True if the filename states this tempo explicitly ('83bpm', '120.0'), or one it was
    snapped from (within TEMPO_DERIVE_TOL). A bare number ('_087') isn't a statement: it may be
    a take number, so a tempo read from one still folds like a detected one."""
    if not bpm:
        return False
    return any(explicit and abs(v - bpm) <= TEMPO_DERIVE_TOL * v for v, explicit in _filename_tempos(filename))


NAMED_BAR_COUNTS = (1, 2, 4, 6, 8, 12, 16, 32)


# A tempo a name states is taken only when the loop's length agrees: a whole number of beats
# (explicit "92bpm"; a 2-beat fill or a 3/4 loop is still whole beats) within BAR_TOL_BEATS
# and NAME_TEMPO_TOL_MS milliseconds over the whole loop (sets.SLICE_TOL_S's 10 ms, the grid's
# own "on a hit"), so a take number ("Loop_072" for a 128 loop) or a wrong label ("100bpm"
# on 16 beats at 110) falls through to the rest of the chain.
# (NAME_TEMPO_TOL_MS, 10 ms: limits.py)
# Silence isn't the loop's length: a name's tempo the whole file misses is judged again from
# the first sound (a lead-in under LOOP_QUIET_DB from the peak), with a pad of digital
# silence at the end (under LOOP_PAD_DBFS: zeros or 16-bit dither) free to hold the bar line
# (_quiet_ends). A quiet decay isn't a pad: a break's last hit dies away inside its bar, so
# a 1%-long break still takes its length's tempo.
LOOP_QUIET_DB = -60.0
EDGE_MS = 1.0                   # ...and levelling a loop can move its first sound this much
LOOP_PAD_DBFS = -90.0
# A loop that is mostly silence (an ending take, a fill that stops after a bar, a 4-bar loop
# whose last bar is empty, one note and then nothing) plays that silence on a sampler, and
# its 00_SLICE copy is empty slices. Its silent share: the time before its first and after
# its last sample within LOOP_SILENT_DB of its peak, plus its longest run of 20 ms frames
# 10 dB further down between frames 10 dB above it. Over LOOP_SILENT_SHARE_MAX of its length,
# it is left out (_silent_share; `fourier why`: mostly_silent). A sparse groove's rests (an
# offbeat hat's eighth before the first hit, a half-time break's space) stay well under it.
LOOP_SILENT_SHARE_MAX = 0.45
LOOP_SILENT_DB = -40.0


def _beats_off(dur, bpm):
    """(whole beats, how far off them in beats) a loop of `dur` seconds is at `bpm`."""
    beats = dur * bpm / 60.0
    n = int(round(beats))
    return n, abs(beats - n)


def _whole_beats(dur, bpm, ms=None):
    """True if a loop is 1 or more whole beats at bpm, within BAR_TOL_BEATS (and `ms`
    milliseconds over its length, when given)."""
    if not dur or not bpm:
        return False
    n, off = _beats_off(dur, bpm)
    return n >= 1 and off <= BAR_TOL_BEATS and (ms is None or off * 60000.0 / bpm <= ms)


def _beats_in(lo, hi, bpm, tol_beats, ms=None, bars=False):
    """True if a whole number of beats (1 or more; whole NAMED_BAR_COUNTS bars with `bars`) at
    bpm lasts from lo to hi seconds, give or take tol_beats (and `ms` milliseconds)."""
    if not bpm or hi <= 0:
        return False
    tol = tol_beats * 60.0 / bpm
    if ms is not None:
        tol = min(tol, ms / 1000.0)
    b = 60.0 / bpm
    for n in range(max(1, int((lo - tol) / b)), int((hi + tol) / b) + 1):
        if lo - tol <= n * b <= hi + tol and (not bars or any(n == 4 * k for k in NAMED_BAR_COUNTS)):
            return True
    return False


@lru_cache(maxsize=4096)
def _quiet_ends_of(path, _stamp):
    try:
        import soundfile as sf
        y, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        return 0.0, 0.0
    a = np.abs(y).max(axis=1)
    pk = float(a.max()) if len(a) else 0.0
    if pk <= 0:
        return 0.0, 0.0
    on = np.nonzero(a > pk * 10 ** (LOOP_QUIET_DB / 20.0))[0]
    snd = np.nonzero(a > 10 ** (LOOP_PAD_DBFS / 20.0))[0]
    return float(on[0]) / sr, float(len(a) - 1 - snd[-1]) / sr


def _quiet_ends(path):
    """(seconds of silence before the first sound, seconds of digital silence after the last
    sample above it) of an audio file (LOOP_QUIET_DB, LOOP_PAD_DBFS); (0, 0) when it can't be
    read here or is a cloud drive's placeholder (never downloaded for this)."""
    from .. import platforms
    try:
        st = os.stat(path)
    except (OSError, TypeError, ValueError):
        return 0.0, 0.0
    if platforms.cloud_only(path):
        return 0.0, 0.0
    return _quiet_ends_of(str(path), (st.st_size, st.st_mtime_ns))


@lru_cache(maxsize=65536)
def _silent_share_of(path, _stamp):
    try:
        import soundfile as sf
        y, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        return 0.0
    return silent_share_audio(y, sr)


def silent_share_audio(y, sr):
    """_silent_share of audio already read (frames x channels)."""
    y = np.asarray(y, dtype="float32")
    if y.ndim == 1:
        y = y[:, None]
    a = np.abs(y).max(axis=1)
    pk = float(a.max()) if len(a) else 0.0
    if pk <= 0:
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


def _silent_share(path):
    """The share of a loop that is silence (LOOP_SILENT_DB): before its first and after its last
    sound, and its longest silent stretch inside. 0.0 when it can't be read here or is a cloud
    drive's placeholder (never downloaded for this)."""
    from .. import platforms
    try:
        st = os.stat(path)
    except (OSError, TypeError, ValueError):
        return 0.0
    if platforms.cloud_only(path):
        return 0.0
    return _silent_share_of(str(path), (st.st_size, st.st_mtime_ns))


def _mostly_silent(r, cfg):
    """[silent share, LOOP_SILENT_SHARE_MAX] for a loop category's candidate that is more
    silence than LOOP_SILENT_SHARE_MAX allows (_silent_share), else None."""
    if cfg.get("kind") != "loop" or not getattr(r, "path", None):
        return None
    s = _silent_share(r.path)
    return [round(s, 3), LOOP_SILENT_SHARE_MAX] if s > LOOP_SILENT_SHARE_MAX else None


def _sounding_span(dur, path, pad=True):
    """(least, most) the loop may last, from its first sound: without a silent lead-in,
    and that less a pad of digital silence at its end (with `pad`). (dur, dur) without path."""
    if not path or not dur:
        return dur, dur
    lead, tail = _quiet_ends(path)
    hi = max(0.0, dur - lead)
    return max(0.0, hi - (tail if pad else 0.0)), hi


def _name_tempo_fits(dur, bpm, explicit, path=None, pad=True, heard=()):
    """True if the loop's length agrees with a tempo its name (or folder) states: whole beats
    within NAME_TEMPO_TOL_MS (and BAR_TOL_BEATS), whatever the bar count (5 bars at a
    "126bpm" is 126; `fourier why --detail` says when the bars are odd). With the file's path
    its silence aside (_sounding_span: a loop cut 50 ms before its downbeat, or padded with
    zeros, is still the name's tempo). A bare number ("_120_", maybe a take number) needs
    whole NAMED_BAR_COUNTS bars, or another whole number of beats when an analyzer's tempo in
    `heard` (or its double or half) is within TEMPO_DERIVE_TOL of it: a take number fits
    whole beats by chance far more often than whole bars ("Groove_075" is 5 beats at 75
    of a 2-bar loop at 120), and a padded end's span of lengths more often still."""
    if not dur or not bpm:
        return False
    lo, hi = _sounding_span(dur, path, pad) if path else (dur, dur)
    spans = [(dur, dur, 0.0)] + ([(lo, hi, EDGE_MS)] if (lo, hi) != (dur, dur) else [])
    if any(_beats_in(a, b, bpm, BAR_TOL_BEATS, NAME_TEMPO_TOL_MS - ms, bars=not explicit) for a, b, ms in spans):
        return True
    if explicit or not any(v and abs(v * m - bpm) <= TEMPO_DERIVE_TOL * bpm
                           for v in heard for m in (1, 2, 0.5)):
        return False
    return any(_beats_in(x, x, bpm, BAR_TOL_BEATS, NAME_TEMPO_TOL_MS - ms)
               for x, ms in ((dur, 0.0), (hi, 0.0 if hi == dur else EDGE_MS)))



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


@lru_cache(maxsize=4096)
def _length_tempo_of(path, _stamp):
    try:
        import soundfile as sf
        info = sf.info(path)
        dur = info.frames / info.samplerate
        bars = next((n for n in LENGTH_BARS if dur and LENGTH_TEMPO[0] <= 240.0 * n / dur < LENGTH_TEMPO[1]), None)
        if bars is None:
            return None
        y, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        return None
    times, strengths = _hits(y.mean(1), sr)
    if len(times) < LENGTH_HITS_MIN:
        return None
    need = max(LENGTH_GRID_MIN, (LENGTH_LUCK / len(times)) ** 0.5)
    fit = max(_on_grid(times, strengths, dur, k * bars) for k in (16, 8))
    return round(240.0 * bars / dur, 2) if fit >= need else None


def _length_tempo(path):
    """The tempo a drum loop's length gives it, when its hits agree that it is whole bars
    (LENGTH_GRID_MIN), else None. None too when it can't be read here or is a cloud drive's
    placeholder (never downloaded for this)."""
    from .. import platforms
    try:
        st = os.stat(path)
    except (OSError, TypeError, ValueError):
        return None
    if platforms.cloud_only(path):
        return None
    return _length_tempo_of(str(path), (st.st_size, st.st_mtime_ns))


def _fold_keeps_beats(dur, bpm, folded):
    """True if folding a loop's tempo leaves it whole beats: doubling always does, halving
    only an even count (3 beats at 180 are 1.5 at 90)."""
    if not dur or not bpm or not folded or folded == bpm:
        return True
    n, _off = _beats_off(dur, bpm)
    k = n * folded / bpm
    return k >= 1 and abs(k - round(k)) < 1e-6


def _bpm_named(filename, dur):
    """True when a filename marks a loop by its tempo: BPM_NAME_RE, or a tempo then a bare key
    (BPM_KEY_NAME_RE) on a file whose length is whole bars at a tempo its name states, since
    multisampled one-shots are named that way too ("Keys 126 Eb")."""
    fn = filename or ""
    if BPM_NAME_RE.search(fn):
        return True
    return bool(BPM_KEY_NAME_RE.search(fn)) and any(_bar_fit(dur, t) for t in _filename_bpms(fn))


def _bar_fit(dur, bpm):
    """True if a loop of `dur` seconds is a whole number of 4/4 bars at `bpm`."""
    if not dur or not bpm:
        return False
    beats = dur * bpm / 60.0
    return any(abs(beats - 4 * n) <= BAR_TOL_BEATS for n in BAR_COUNTS)


def _resolve_tempo(filename, dur, sononym_bpm, librosa_bpm, path=None, rex_bpm=None):
    """(bpm, source) for a loop, or (None, None). The filename is the producer's intent
    and wins as written when the loop's length agrees (_name_tempo_fits: whole beats within
    NAME_TEMPO_TOL_MS, whatever the bar count): an explicit '92bpm' or '120.0', then a
    folder's "126_BPM" (_folder_tempos), then the pack's REX2 file of the same loop (rex_bpm,
    ingest/rex.py), then a bare number ('_126_').
    Else an explicit one snapped to the length when it is then whole bars within
    TEMPO_DERIVE_TOL (_named_snap: a "96bpm" break cut 1% long is 95.07), and the REX2 file's
    likewise. Otherwise Sononym,
    then librosa, each also tried at x2 / x0.5 (octave errors), accepted only when the loop
    is then 1-16 whole bars, snapped to the length; then a bare number snapped likewise (it
    may be a take number, so the analyzers come first).
    `path`: the file, whose silent lead-in and padded end a name's tempo may discount
    (_name_tempo_fits; the end only when the whole file isn't exactly whole bars at the
    analyzers' tempo: a take number's loop ending on a rest); without it only its length."""
    # exactly whole bars at the analyzers' tempo: the silence at its end is a rest, not a pad
    pad = not (path and any(TEMPO_MIN <= v * m <= TEMPO_MAX
                            and _beats_in(dur, dur, v * m, BAR_TOL_BEATS, NAME_TEMPO_TOL_MS, bars=True)
                            for v in (sononym_bpm, librosa_bpm) if v for m in (1, 2, 0.5)))
    return _resolve_tempo_chain(filename, dur, sononym_bpm, librosa_bpm, path, pad, rex_bpm)


# a stated tempo and an analyzer's (or a loop's length) agree within this share:
# _name_tempo_fits, _named_snap
TEMPO_DERIVE_TOL = 0.03


# a folder that states a tempo with "BPM" ("126_BPM", "Loops (126BPM)", "BPM 96") or with decimals
# ("Zorbl 166.5", as _BPM_DECIMAL reads a name), and isn't a range ("70 - 95 bpm", "120-130 BPM"),
# states each loop's in it: explicit, as a name's
_FOLDER_BPM_WORD = re.compile(r"(?<![\d.])(\d{2,3}(?:\.\d+)?)\s*[_-]?\s*bpm(?![a-z])"
                              r"|(?<![a-z])bpm\s*[_-]?\s*(\d{2,3}(?:\.\d+)?)(?![\d.])", re.I)
_FOLDER_RANGE = re.compile(r"(?<![\d.])(\d{2,3}(?:\.\d+)?)\s*(?:-|\u2013|to|~)\s*(\d{2,3}(?:\.\d+)?)(?![\d.])", re.I)
RANGE_ENDS = 40.0, 300.0        # both ends of one are tempos ("01 - 166.5" is a number and a tempo)
# a folder's decimals that are a sample rate or a frequency ("Loops 88.2 kHz", "24bit 88.2", "97.9 FM")
_FOLDER_RATE = re.compile(r"(?<![\d.])(?:\d{2,3}\.\d{1,2}\s*(?:k?hz|fm)(?![a-z])|(?:88\.2|176\.4)(?!\d|\s*[_-]?\s*bpm))", re.I)


def _folder_tempos(path) -> list:
    """Tempos the folders above a file state (_FOLDER_BPM_WORD, _BPM_DECIMAL), nearest first."""
    out: list = []
    rel = library_rel(path or "") if path else ""
    for seg in reversed([x for x in rel.split("/")[:-1] if x]):
        if any(RANGE_ENDS[0] <= float(x) <= RANGE_ENDS[1] and RANGE_ENDS[0] <= float(y) <= RANGE_ENDS[1]
               for x, y in _FOLDER_RANGE.findall(seg)):
            continue
        for g in [m.group(1) or m.group(2) for m in _FOLDER_BPM_WORD.finditer(seg)] \
                + _BPM_DECIMAL.findall(_FOLDER_RATE.sub("/", seg)):
            v = float(g)
            if TEMPO_MIN <= v <= TEMPO_MAX and v not in out:
                out.append(v)
    return out


def _resolve_tempo_chain(filename, dur, sononym_bpm, librosa_bpm, path=None, pad=True, rex_bpm=None):
    named = _filename_tempos(filename)
    for nb, explicit in named:
        if explicit and _name_tempo_fits(dur, nb, True, path, pad):
            return nb, "name"
    for fb in _folder_tempos(path):
        if _name_tempo_fits(dur, fb, True, path, pad):
            return fb, "folder"
    rex = rex_bpm if rex_bpm and TEMPO_MIN <= rex_bpm <= TEMPO_MAX else None
    if rex and _name_tempo_fits(dur, rex, True, path, pad):
        return rex, "rex"
    for nb, explicit in named:
        if not explicit and _name_tempo_fits(dur, nb, False, path, pad, (sononym_bpm, librosa_bpm)):
            return nb, "name"
    for nb, explicit in named:
        got = _named_snap(dur, nb) if explicit else None
        if got:
            return got, "name"
    got = _named_snap(dur, rex)
    if got:
        return got, "rex"
    for src, v in (("sononym", sononym_bpm), ("librosa", librosa_bpm)):
        if not v:
            continue
        for mul in (1, 2, 0.5):
            t = v * mul
            if TEMPO_MIN <= t <= TEMPO_MAX and _bar_fit(dur, t):
                return _snap_tempo(dur, round(t, 2)), src
    for nb, explicit in named:
        got = _named_snap(dur, nb) if not explicit else None
        if got:
            return got, "name"          # a bare number near whole bars, when nothing else fits
    return None, None


def _named_snap(dur, bpm):
    """The tempo at which a loop is NAMED_BAR_COUNTS whole bars within TEMPO_DERIVE_TOL of
    the explicit tempo its name states (the nearest), or None: the name's tempo snapped to
    the length, as _snap_tempo does an analyzer's (a "96bpm" break cut 1% long is 95.07).
    The whole file's length: a silent lead-in that explains the difference was already
    discounted (_name_tempo_fits), and one that doesn't would only nudge a mislabel into 3%."""
    if not dur or not bpm:
        return None
    got = min(((abs(n * 240.0 / dur - bpm), n * 240.0 / dur) for n in NAMED_BAR_COUNTS), default=None)
    return round(got[1], 2) if got and got[0] <= TEMPO_DERIVE_TOL * bpm else None


# whole bars within BAR_TOL_BEATS (_bar_fit) are off by at most this share, on a one-bar loop
SNAP_TOL = BAR_TOL_BEATS / (4 - BAR_TOL_BEATS)


def _snap_tempo(dur, bpm, tol=SNAP_TOL):
    """The tempo the loop's length says, when within tol of bpm (every tempo _bar_fit takes): a 13.714 s loop that
    Sononym calls 140.5 is 32 beats at 140.0 (an analyzer's tempo is often a little off).
    Whole bars, so the snapped tempo keeps the loop a whole number of bars."""
    if not dur or not bpm:
        return bpm
    bars = round(dur * bpm / 240.0)
    if bars <= 0:
        return bpm
    t = bars * 240.0 / dur
    return round(t, 2) if abs(t - bpm) <= tol * bpm else bpm


def _fold_tempo(bpm, window):
    """Fold a tempo by octaves into [lo, hi) (half/double time are equivalent)."""
    if not bpm or not window:
        return bpm
    lo, hi = window
    t = round(float(bpm), 2)  # round before folding so the result stays inside [lo, hi)
    if t <= 0:
        return bpm
    while t < lo:
        t *= 2
    while t >= hi:
        t /= 2
    return t


def _fold_in_range(bpm, folded):
    """The folded tempo, or the loop's own when the fold would leave the style's tempo range
    (TEMPO_FOLD_RANGE, set by the tempo knob for a range narrower than its top octave; None:
    every fold stands)."""
    if TEMPO_FOLD_RANGE and bpm and folded and not (TEMPO_FOLD_RANGE[0] <= folded <= TEMPO_FOLD_RANGE[1]):
        return bpm
    return folded
