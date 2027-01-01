"""Export DSP: what happens to a file's audio on its way into the master.

_process_audio trims, removes DC, folds near-mono stereo, retunes, normalizes, limits and fades
one file (packs/audiocache.py fingerprints this module's code). After export, _fix_phase and
_level_folder work on a folder, and _rotate_and_slice puts a loop's downbeat first.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ...digest import md5_file
from ..curate_config import (
    LOOP_LIMIT_DB, NEAR_MONO_SIDE_DB, ONESHOT_RMS_CEIL_DB, END_HOT_DB, END_FADE_MS, EDGE_HOT_DB,
    EDGE_FADE_MS, LIMIT_MS, ONESHOT_TAIL_RMS)
from ..limits import NAME_TEMPO_TOL_MS, PEAK_CEILING_DB   # (verify's too)

from ..tempo import BAR_TOL_BEATS, LOOP_QUIET_DB, _beats_in, _quiet_ends, _sounding_span, _whole_beats


TRIM_FLOOR_DB = -50.0     # silence floor (dBFS below peak) for edge trimming
TRIM_PAD_MS = 3.0         # lead-in kept before the first non-silent sample (avoids clicks)
# PEAK_CEILING_DB (-1 dBFS, limits.py): the one-shot / instrument peak-normalization target
LOOP_RMS_DB = -20.0       # loop RMS target (dBFS), plain gain under the -1 dBFS peak ceiling.
                          # A target most loops can reach under the peak cap, so swapping
                          # breaks doesn't drop the level (LOOP_LIMIT_DB helps the rest)
MAX_GAIN_DB = 18.0        # never amplify a quiet sample by more than this
DC_FIX = 0.015            # remove DC offset when |mean| exceeds this share of the peak
                          # (under verify's 2%, so a file can't hover at the line)
DC_HPF_HZ = 5.0           # ...with a zero-phase high-pass this low (keeps an 808's sub)
INSTR_TAIL_FLOOR_DB = -60.0   # instrument release tails are trimmed only below this (of the envelope's max)
TAIL_PEAK_FLOOR_DB = -50.0    # ...and a tail is never kept under this, relative to the sample peak
TAIL_FADE_MS = 5.0            # ...with a short fade (the cut is at -60 dB: 5 ms is click-free)


def _level_mono(y):
    """A (samples, channels) file as one channel at the level it plays: the level-keeping
    mono downmix (devices/exporter._mono_downmix), so a wide stereo file reads about its
    channels' own level, where the plain L+R average reads it up to 3 dB quiet (more as the
    channels cancel)."""
    y = np.asarray(y)
    if y.ndim == 1 or y.shape[1] == 1:
        return y.reshape(-1)
    from ...devices.exporter import _mono_downmix
    return np.asarray(_mono_downmix(y.T, keep_level=True))


def _short_term_db(y, sr, win_ms=None):
    """Loudness as the loudest LEVEL_WINDOW_MS RMS window (dBFS), hop a third of it, of the
    level-keeping mono downmix (_level_mono)."""
    from ..curate_config import LEVEL_WINDOW_MS
    m = _level_mono(y)
    w = max(1, int(sr * (win_ms or LEVEL_WINDOW_MS) / 1000.0))
    if len(m) <= w:
        return _rms_db(m)
    sq = np.concatenate([[0.0], np.cumsum(m.astype("float64") ** 2)])
    hop = max(1, w // 3)
    starts = np.arange(0, len(m) - w + 1, hop)
    ms = (sq[starts + w] - sq[starts]) / w
    top = float(ms.max())
    return 10 * np.log10(top) if top > 0 else float("-inf")


def phase_stats(y):
    """(L/R correlation, dB lost summed to mono) of a stereo array, or (None, 0.0)."""
    if y.ndim != 2 or y.shape[1] != 2 or not y.size:
        return None, 0.0
    l, r = y[:, 0].astype("float64"), y[:, 1].astype("float64")
    den = float(np.sqrt(np.sum(l * l) * np.sum(r * r)))
    corr = float(np.sum(l * r) / den) if den > 0 else None
    ch = float(np.mean((l * l + r * r) / 2))
    m = float(np.mean(((l + r) / 2) ** 2))
    loss = -10 * np.log10(m / ch) if ch > 0 and m > 0 else (99.0 if ch > 0 else 0.0)
    return corr, loss


def _fix_phase(kroot, entries, kind="oneshot", category=None):
    """A stereo file whose channels nearly cancel (correlation under PHASE_FIX_CORR, or
    PHASE_FIX_LOSS_DB lost summed to mono; drums and drum loops under the stricter
    PHASE_FIX_DRUM_CORR / PHASE_FIX_DRUM_LOSS_DB) keeps its louder channel, as a forced mono
    file does: a clap that vanishes in mono isn't a width choice.
    Written anew; the entry records `phase_fix`. Returns files."""
    import soundfile as sf
    from ..curate_config import phase_fix_limits
    max_corr, max_loss = phase_fix_limits(category)
    n = 0
    for e in entries:
        p = Path(kroot) / e["out"]
        try:
            if sf.info(str(p)).channels != 2:
                continue
            y, sr = sf.read(str(p), always_2d=True)
        except Exception:
            continue
        corr, loss = phase_stats(y)
        if not ((corr is not None and corr < max_corr) or loss > max_loss):
            continue
        k = int(np.argmax(np.mean(np.square(y), axis=0)))
        y1 = y[:, k]
        if kind not in ("loop", "waves"):
            # the tail was trimmed on both channels: judge it again on the one kept
            # (it can hold on to a quiet stretch under its new peak)
            y1 = _trim_edges(y1, sr, False, True,
                             tail_floor_db=INSTR_TAIL_FLOOR_DB if kind == "instrument" else TRIM_FLOOR_DB,
                             fade_ms=TAIL_FADE_MS)
            # the file was peak-normalized on both channels: the one kept goes back to that
            # peak (a loop's louder channel is already at its RMS target or over it)
            pk, pk1 = float(np.abs(y).max()), float(np.abs(y1).max()) if y1.size else 0.0
            if pk1 > 0 and pk > pk1:
                y1 = np.clip(y1 * (pk / pk1), -1.0, 1.0)
            # ...but never over the category's RMS ceiling, which the file was held to before
            y1 = _clamp_rms(y1, ONESHOT_RMS_CEIL_DB.get(category))
        info = sf.info(str(p))
        tmp = p.with_name(p.name + ".tmp.wav")
        sf.write(str(tmp), y1, sr, subtype=info.subtype if info.subtype.startswith("PCM") else "PCM_24")
        os.replace(tmp, p)
        e["phase_fix"] = "left" if k == 0 else "right"
        e["out_md5"] = md5_file(p)
        n += 1
    return n


def _level_folder(kroot, entries, tol_db=None, rms_ceil_db=None, up=True, levels=None):
    """Bring a melodic folder's files within tol_db (LEVEL_TOL_DB) of its median
    short-term loudness: down freely, up only to the -1 dBFS peak ceiling (not at all with
    up=False: drum folders, DRUM_LEVEL_CATS, only turn their loudest hits down). A changed file
    is written anew (never in place: it may be a hardlink into the audio cache); its entry
    gets level_db and a fresh out_md5. The median is the folder's files but an MPC program
    kit's riders (`rider`), which follow it, so they move no other file. levels: {folder: the level the
    last build used}, used in place of the median, so a file that comes or goes changes no other's
    audio; a folder not in it is added. Returns files changed."""
    import soundfile as sf
    from ..curate_config import LEVEL_TOL_DB
    tol = LEVEL_TOL_DB if tol_db is None else tol_db
    loud = {}
    for e in entries:
        if e.get("dsp_fallback"):
            continue
        try:
            y, sr = sf.read(str(Path(kroot) / e["out"]), always_2d=False)
        except Exception:
            continue
        v = _short_term_db(np.asarray(y, dtype="float64"), sr)
        if np.isfinite(v):
            loud[e["out"]] = v
    ref = [v for e in entries if not e.get("rider") and (v := loud.get(e["out"])) is not None]
    levels, folder = {} if levels is None else levels, entries[0].get("family") if entries else None
    if folder not in levels:
        if len(ref) < 3:
            return 0
        levels[folder] = float(np.median(ref))
    med = levels[folder]
    ceiling = _amp_from_db(PEAK_CEILING_DB)
    n = 0
    for e in entries:
        v = loud.get(e["out"])
        if v is None or abs(v - med) <= tol or (not up and v < med):
            continue
        p = Path(kroot) / e["out"]
        info = sf.info(str(p))
        y, sr = sf.read(str(p), always_2d=False)
        y = np.asarray(y, dtype="float64")
        gain = (med - tol) - v if v < med else (med + tol) - v
        peak = float(np.abs(y).max()) if y.size else 0.0
        if gain > 0 and peak > 0:
            from ..curate_config import LEVEL_MAX_UP_DB
            gain = min(gain, 20 * np.log10(ceiling / peak), LEVEL_MAX_UP_DB)
            if rms_ceil_db is not None:          # and no hotter than the category allows
                gain = min(gain, rms_ceil_db - _rms_db(y))
        if abs(gain) < 0.1:
            continue
        y = np.clip(y * _amp_from_db(gain), -1.0, 1.0)
        tmp = p.with_name(p.name + ".tmp.wav")
        sf.write(str(tmp), y, sr, subtype=info.subtype if info.subtype.startswith("PCM") else "PCM_24")
        os.replace(tmp, p)
        e["level_db"] = round(float(gain), 1)
        e["out_md5"] = md5_file(p)
        n += 1
    return n


def _grid_offset(y, sr, bpm, head_only=False):
    """Seconds a loop's hits sit off its 16th grid (+ late, - early), when they agree
    (ROTATE_AGREE of them within ROTATE_TOL_MS) and it's ROTATE_MIN_MS-ROTATE_MAX_MS;
    else 0.0. Only the even 16ths count, so swing can't read as an offset. `head_only`: only
    a quiet lead-in before the downbeat counts (a swung loop or a fill, whose hits off the
    grid are its feel)."""
    from ..curate_config import (ROTATE_AGREE, ROTATE_MAX_MS, ROTATE_MAX_SIXTEENTH, ROTATE_MIN_MS,
                                ROTATE_ON_GRID_MAX, ROTATE_PREROLL_MS, ROTATE_TOL_MS)
    from ..sets import _onsets
    if not bpm:
        return 0.0
    m = y if y.ndim == 1 else y.mean(axis=1)
    on = _onsets(m, sr)
    # an "onset" before the first sound (its 1 ms level over LOOP_QUIET_DB from the peak)
    # isn't a hit: digital silence turning into a faint floor ahead of a soft downbeat is the
    # steepest rise in the detector's window, so it stands in for that downbeat and the loop
    # reads as starting on time. The first sound is the downbeat's onset instead.
    w = max(1, int(sr * 0.001))
    env = np.sqrt(np.convolve(m * m, np.ones(w) / w, "same"))
    pk = float(env.max()) if len(env) else 0.0
    snd = np.nonzero(env > pk * 10 ** (LOOP_QUIET_DB / 20.0))[0] if pk > 0 else []
    if len(snd) and len(on) and on[0] < snd[0] / sr - 0.001:
        t = snd[0] / sr
        on = np.concatenate(([t], on[on > t + 0.005]))
    six = 60.0 / bpm / 4
    tol = ROTATE_TOL_MS / 1000
    if len(on) and on[0] > tol:
        # silence, then the downbeat: the loop was cut early, so it rotates to the attack
        # whatever the other hits do (a long silent lead-in is over the 16th cap but
        # still a cut, not feel), however few hits it has (a sparse fill)
        a = _attack_start(m, sr, on[0])
        lead = a - ROTATE_PREROLL_MS / 1000
        if ROTATE_MIN_MS / 1000 <= lead <= ROTATE_MAX_MS / 1000 and _quiet_head(m, sr, a):
            return lead
    if head_only or len(on) < 6:
        return 0.0
    idx = np.round(on / six).astype(int)
    dev = on - idx * six
    ev = dev[idx % 2 == 0]
    if len(ev) < 4:
        return 0.0
    # a loop that opens on a hit is cut on its downbeat: hits off the grid are its feel
    # (rotating a break played ahead of the beat would move its downbeat too), and so is
    # a loop where many hits sit on the grid and many don't
    if on[0] <= tol or np.mean(np.abs(ev) <= tol) >= ROTATE_ON_GRID_MAX:
        return 0.0
    off = float(np.median(ev))
    if not (ROTATE_MIN_MS / 1000 <= abs(off) <= min(ROTATE_MAX_MS / 1000, ROTATE_MAX_SIXTEENTH * six)):
        return 0.0
    if np.mean(np.abs(ev - off) <= ROTATE_TOL_MS / 1000) < ROTATE_AGREE:
        return 0.0
    if off > 0:
        # a late start is rotated to the downbeat's attack and never past it: the median of
        # the hits can overshoot the first one and move the front of the downbeat to the end
        off = min(off, _attack_start(m, sr, on[0]) - ROTATE_PREROLL_MS / 1000)
        if off < ROTATE_MIN_MS / 1000:
            return 0.0
    return off


def _silent_lead(y, sr):
    """Seconds of silence before a loop's first sound (its 1 ms level, loudest channel, over
    LOOP_QUIET_DB from the peak: the lead-in the tempo rule sets aside), less
    ROTATE_PREROLL_MS, when that is ROTATE_MIN_MS-ROTATE_MAX_MS; else 0.0. At 60-200 BPM that
    is under a 16th, so not a pickup or an offbeat start: a late cut."""
    from ..curate_config import ROTATE_MAX_MS, ROTATE_MIN_MS, ROTATE_PREROLL_MS
    a = np.square(y) if y.ndim == 1 else np.square(y).max(axis=1)
    w = max(1, int(sr * 0.001))
    env = np.sqrt(np.convolve(a, np.ones(w) / w, "same"))
    pk = float(env.max()) if len(env) else 0.0
    snd = np.nonzero(env > pk * 10 ** (LOOP_QUIET_DB / 20.0))[0] if pk > 0 else []
    if not len(snd):
        return 0.0
    lead = snd[0] / sr - ROTATE_PREROLL_MS / 1000
    return float(lead) if ROTATE_MIN_MS / 1000 <= lead <= ROTATE_MAX_MS / 1000 else 0.0


def _quiet_head(m, sr, a):
    """True when everything before the attack at `a` (s) is ROTATE_QUIET_HEAD_DB under the
    hit's first 10 ms: a lead-in of silence or room tone, not a pickup or a ringing tail."""
    from ..curate_config import ROTATE_QUIET_HEAD_DB
    i = int(a * sr)
    if i < 2:
        return False
    head = float(np.sqrt(np.mean(np.square(m[:i]))))
    hit = float(np.sqrt(np.mean(np.square(m[i:i + int(0.01 * sr)])))) if i < len(m) else 0.0
    return hit > 0 and (head == 0 or 20 * np.log10(hit / head) >= ROTATE_QUIET_HEAD_DB)


def _attack_start(m, sr, t0):
    """Seconds where the hit detected at t0 starts to rise: walking back from it, the first
    point where its 0.5 ms envelope is under ATTACK_START_FRAC of the hit's peak. Walking
    back keeps room tone or vinyl noise ahead of the hit from counting as its attack."""
    from ..curate_config import ATTACK_START_FRAC
    w = max(1, int(sr * 0.0005))
    i0 = min(int(t0 * sr), len(m) - 1)
    seg = m[:i0 + int(0.02 * sr)]
    env = np.sqrt(np.convolve(seg * seg, np.ones(w) / w, "same"))
    pk = float(env[i0:].max()) if len(env) > i0 else 0.0
    if pk <= 0:
        return t0
    below = np.nonzero(env[:i0 + 1] < ATTACK_START_FRAC * pk)[0]
    return (int(below[-1]) + 1) / sr if len(below) else 0.0


def _loop_tempo(r):
    """The tempo a drum loop is filed, sliced and gridded at: its folder tempo."""
    return r.get("bpm_fold") or r.get("bpm")


def _gridded(path, bpm, m0):
    """True if an exported loop is whole beats at bpm within SLICE_BAR_ERR, as is or its
    silence aside (_sounding_span)."""
    from ..sets import SLICE_BAR_ERR
    if (m0.get("bar_err") or 0.0) <= SLICE_BAR_ERR:
        return True
    try:
        import soundfile as sf
        dur = sf.info(str(path)).duration
    except Exception:
        return True
    lo, hi = _sounding_span(dur, str(path))
    return _beats_in(lo, hi, bpm, SLICE_BAR_ERR)


def _fits(path, dur, bpm):
    """True if a loop is whole beats at bpm, its silent ends aside (_sounding_span)."""
    return _beats_in(*_sounding_span(dur, str(path)), bpm, BAR_TOL_BEATS, NAME_TEMPO_TOL_MS)


def _silence_pad(path, src, *tempos):
    """Keeps the end of an exported loop silent when a tempo it's filed at needs that end left out
    (_sounding_span). Taking out a DC offset, or turning up faint dither, lifts it over LOOP_PAD_DBFS:
    the loop would then be that much too long. Every other loop stays as it is."""
    import soundfile as sf
    info, was = sf.info(str(path)), sf.info(str(src))
    n = round(_quiet_ends(str(src))[1] * was.samplerate)
    if not n or (info.frames, info.samplerate) != (was.frames, was.samplerate) or not any(
            t and not _whole_beats(info.duration, t, NAME_TEMPO_TOL_MS) and _fits(src, was.duration, t)
            and not _fits(path, info.duration, t) for t in tempos):
        return
    y, sr = sf.read(str(path), always_2d=True)
    y[-n:] = 0.0
    tmp = Path(str(path) + ".tmp.wav")          # (never in place: it may be a hardlink into the audio cache)
    sf.write(str(tmp), y, sr, subtype=info.subtype)
    os.replace(tmp, path)


def _rotate_and_slice(path, bpm, src, phrase=False):
    """Rotate an off-grid drum loop onto its grid (_grid_offset; not loops more than
    SLICE_BAR_ERR beats off whole beats, and of fills, rolls and swung loops only a quiet
    lead-in), then its slice metrics. A rotated file is written anew (it may be a cache
    hardlink) and keeps its length, but a quiet lead-in the loop is whole beats without (and
    not with) is cut. Returns the manifest fields. `phrase` (a musical loop): only silence
    before its first sound moves (_silent_lead: a pickup or a swung start that sounds stays
    where it is), and no slice metrics."""
    import soundfile as sf
    from ..curate_config import ROTATE_SKIP_RE
    from ..sets import SWING_FLAG
    out = {}
    try:
        m0 = {} if phrase else _slice_fields(path, bpm)
        # (a loop that isn't whole beats at its tempo, its silent ends aside, has no grid to
        # rotate onto; a fill's or a swung loop's hits off the grid are its feel, but silence
        # before its downbeat is a late cut all the same)
        if bpm and (phrase or _gridded(path, bpm, m0)):
            feel = bool(ROTATE_SKIP_RE.search(os.path.basename(src or ""))) \
                or (m0.get("swing") or 50.0) >= SWING_FLAG
            info = sf.info(str(path))
            y, sr = sf.read(str(path), always_2d=False)
            off = (_silent_lead(np.asarray(y), sr) if phrase
                   else _grid_offset(np.asarray(y, dtype="float64"), sr, bpm, head_only=feel))
            sh = int(round(off * sr))
            # (a silent pad at its end is no longer its end once a lead-in that isn't silence follows it)
            pad = _quiet_ends(str(path))[1] if off > 0 and np.any(y[:sh]) else 0.0
            whole = _whole_beats(len(y) / sr, bpm, NAME_TEMPO_TOL_MS)
            if off > 0 and not whole and _beats_in((len(y) - sh) / sr - pad, (len(y) - sh) / sr, bpm,
                                                   BAR_TOL_BEATS, NAME_TEMPO_TOL_MS):
                # whole beats without its lead-in only (and the pad): rotated, the loop would stay
                # that much long; cut, it is whole beats from its downbeat
                y2 = _edge_fades(np.asarray(y[sh:], dtype="float64"), sr, loop=True)
                tmp = Path(str(path) + ".tmp.wav")
                sf.write(str(tmp), y2, sr, subtype=info.subtype if info.subtype.startswith("PCM") else "PCM_24")
                os.replace(tmp, path)
                out["trim_ms"] = round(off * 1000, 1)
                m0 = {} if phrase else _slice_fields(path, bpm)
            elif off and (whole or not pad):     # (rotated, a loop that needs its pad left out would lose it)
                from ..curate_config import ROTATE_SEAM_MS
                y2 = np.roll(y, -sh, axis=0)
                # the file's old start/end join now sits inside the loop: dip through zero
                # there so a hard cut can't click
                seam = (len(y) - sh) % len(y)
                k = max(1, int(sr * ROTATE_SEAM_MS / 1000))
                ramp = np.linspace(1.0, 0.0, k)
                if seam - k >= 0 and seam + k <= len(y):
                    fo = ramp if y2.ndim == 1 else ramp[:, None]
                    y2 = y2.copy()
                    y2[seam - k:seam] *= fo
                    y2[seam:seam + k] *= fo[::-1]
                y2 = _edge_fades(y2, sr, loop=True)     # the new start is a cut mid-waveform
                tmp = Path(str(path) + ".tmp.wav")
                sf.write(str(tmp), y2, sr, subtype=info.subtype if info.subtype.startswith("PCM") else "PCM_24")
                os.replace(tmp, path)
                out["rotate_ms"] = round(off * 1000, 1)
                m0 = {} if phrase else _slice_fields(path, bpm)
        out.update(m0)
    except Exception:
        return {} if phrase else _slice_fields(path, bpm)
    return out


CUTS_MIN = 3                    # a loop's own slices: this many of them at least, past its start (two are a loop's ends)...
CUT_GAP_S = 0.01                # ...each this far from the last one and from the end


def _cue_points(path) -> tuple[list[int], int]:
    """(the sample positions in a WAV's `cue ` chunk, its sample rate); ([], rate) for a file without one."""
    points, rate = [], 0
    with open(path, "rb") as f:
        if f.read(4) != b"RIFF" or f.read(8)[4:] != b"WAVE":
            return [], 0
        while len(head := f.read(8)) == 8:
            size = int.from_bytes(head[4:], "little")
            if head[:4] in (b"fmt ", b"cue ") and size < 1 << 20:
                body = f.read(size + (size & 1))
                if head[:4] == b"fmt ":
                    rate = int.from_bytes(body[4:8], "little")
                else:
                    n = min(int.from_bytes(body[:4], "little"), (len(body) - 4) // 24)
                    points = [int.from_bytes(body[4 + 24 * i + 20:4 + 24 * i + 24], "little") for i in range(n)]
            elif head[:4] == b"data" and not size:                  # (a recording never closed: what follows is sound)
                break
            else:
                f.seek(size + (size & 1), 1)
    return points, rate


def _own_cuts(src, seconds, said) -> dict:
    """{"cuts": [seconds]} of a loop whose source brings its own slice points (a WAV's cue markers), where they
    fall in the exported file: a lead-in cut off (trim_ms) or a rotation (rotate_ms) moves them. {} without."""
    if os.path.splitext(src or "")[1].lower() != ".wav" or not seconds:
        return {}
    try:
        points, rate = _cue_points(src)
    except OSError:
        return {}
    if not rate:
        return {}
    lead, turn = (said.get("trim_ms") or 0.0) / 1000, (said.get("rotate_ms") or 0.0) / 1000
    out = [0.0]
    for t in sorted((p / rate - turn) % seconds if turn else p / rate - lead for p in points):
        if t - out[-1] >= CUT_GAP_S and seconds - t >= CUT_GAP_S:
            out.append(round(t, 5))
    return {"cuts": out} if len(out) > CUTS_MIN else {}


def _slice_fields(path, bpm):
    """bars / slice_clean / swing for an exported drum loop (packs/sets.py); {} on failure."""
    try:
        from ..sets import slice_metrics
        return slice_metrics(path, bpm)
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Loudness / trim export pass (per-kind, deterministic)
# ---------------------------------------------------------------------------
def _amp_from_db(db):
    return float(10.0 ** (db / 20.0))


def _trim_edges(y, sr, trim_lead, trim_tail, floor_db=TRIM_FLOOR_DB, pad_ms=TRIM_PAD_MS,
                tail_floor_db=None, fade_ms=0.0, lead_floor_db=None):
    """Trim leading/trailing silence below floor_db (relative to peak), keeping a
    small pad before the first non-silent sample. Loops are never trimmed (the
    caller passes trim_lead=trim_tail=False) so bar-length is preserved.
    tail_floor_db (default floor_db) sets a separate, lower floor for the tail, and
    fade_ms fades out the last stretch of a trimmed tail."""
    if not (trim_lead or trim_tail):
        return y
    mono = np.abs(y if y.ndim == 1 else np.abs(y).mean(axis=1))
    if mono.size == 0:
        return y
    peak = float(mono.max())
    if peak <= 0:
        return y
    nz = np.where(mono > peak * _amp_from_db(floor_db))[0]
    if nz.size == 0:
        return y
    if tail_floor_db is None:
        nzt = nz
    else:
        # a release tail is judged on a 10 ms RMS envelope, so a stray click near the end
        # of the file can't hold on to the silence before it
        env = _rms_env(mono, sr)
        # ...and never kept below TAIL_PEAK_FLOOR_DB of the sample peak: a decay's last
        # seconds under -50 dB are inaudible and cost card streaming (a long decay can spend
        # most of its length there)
        # (the sample peak across channels, not the channel-mean's)
        rel = max(_amp_from_db(tail_floor_db),
                  float(np.abs(y).max()) * _amp_from_db(TAIL_PEAK_FLOOR_DB) / max(float(env.max()), 1e-12))
        nzt = _sustained_above(env, rel, int(sr * 0.02))
        if nzt.size == 0:
            nzt = nz
    pad = int(sr * pad_ms / 1000.0)
    lead = int(nz[0])
    if lead_floor_db is not None:
        # a field recording's room sits above floor_db: find the lead on a 10 ms RMS
        # envelope against a higher floor, so a stray noise spike can't hold it
        env = _rms_env(mono, sr)
        nzl = np.where(env > float(env.max()) * _amp_from_db(lead_floor_db))[0]
        if nzl.size:
            lead = max(lead, int(nzl[0]))
    a = max(0, lead - pad) if trim_lead else 0
    b = min(len(mono) - 1, int(nzt[-1]) + pad) if trim_tail else len(mono) - 1
    out = y[a:b + 1]
    if trim_tail and fade_ms and b < len(mono) - 1:
        nf = min(len(out), int(sr * fade_ms / 1000.0))
        if nf > 1:
            ramp = np.linspace(1.0, 0.0, nf)
            out = out.copy()
            out[-nf:] = out[-nf:] * (ramp if out.ndim == 1 else ramp[:, None])
    return out


def _sustained_above(env, rel, min_run):
    """Indices of env above rel x its max, ending at the last run at least min_run long:
    a short blip after the decay (a click, a release thump) doesn't extend the tail."""
    above = env > float(env.max()) * rel
    idx = np.where(above)[0]
    if idx.size == 0:
        return idx
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    long_ = np.where(ends - starts + 1 >= min_run)[0]
    last_end = ends[long_[-1]] if long_.size else ends[-1]
    return idx[idx <= last_end]


def _rms_env(mono, sr, ms=10.0):
    """Centered moving RMS of a mono magnitude signal (window ms)."""
    w = max(1, int(sr * ms / 1000.0))
    if w <= 1 or mono.size < w:
        return np.asarray(mono, dtype="float64")
    k = np.ones(w) / w
    return np.sqrt(np.convolve(np.square(np.asarray(mono, dtype="float64")), k, mode="same"))


def _remove_dc(y, sr, exact=False, thr=DC_FIX, hz=DC_HPF_HZ):
    """Remove a DC offset from each channel when it exceeds thr of the file's peak
    (relative, because peak normalization scales DC up with everything else).

    exact=True (a single-cycle waveform: it loops, has no ends) always subtracts the
    mean. A long file gets a zero-phase high-pass at hz, which adds no step at the
    start or end of a decaying hit and keeps an 808's sub. A file too short for that
    filter to settle (under 3 periods of hz) has its mean subtracted, with 2 ms / 5 ms
    fades so the shifted ends can't click."""
    if y.size == 0:
        return y
    yy = y if y.ndim == 2 else y[:, None]
    means = yy.mean(axis=0)
    peak = float(np.abs(yy).max())
    if exact:
        out = yy - means
    elif peak <= 0 or not np.any(np.abs(means) > thr * peak):
        return y
    elif len(yy) < 3 * sr / hz:
        out = _subtract_mean(yy, sr)
    else:
        from scipy.signal import butter, sosfiltfilt
        sos = butter(2, hz, btype="highpass", fs=sr, output="sos")
        out = sosfiltfilt(sos, yy, axis=0)
        # a hit whose energy sits in its first moments keeps a whole-file mean the
        # filter can't see as DC: fall back to the mean
        pk = float(np.abs(out).max())
        if pk > 0 and np.any(np.abs(out.mean(axis=0)) > thr * pk):
            out = _subtract_mean(out, sr)
    return out if y.ndim == 2 else out[:, 0]


def _subtract_mean(yy, sr):
    """Per-channel offset removed, with 2 ms / 5 ms fades so the shifted ends can't click.
    The offset is the fade-weighted mean, so the faded result itself has zero mean: on a
    click a few ms long the fades cover most of the file, and subtracting the plain mean
    before fading would leave an offset behind."""
    n = len(yy)
    w = np.ones(n)
    fi, fo = min(n // 2, int(sr * 0.002)), min(n // 2, int(sr * 0.005))
    if fi > 1:
        w[:fi] = np.linspace(0.0, 1.0, fi)
    if fo > 1:
        w[-fo:] = np.minimum(w[-fo:], np.linspace(1.0, 0.0, fo))
    c = (w[:, None] * yy).sum(axis=0) / max(float(w.sum()), 1e-12)
    return (yy - c) * w[:, None]


def _rms_db(y):
    """RMS level in dBFS (-inf for silence)."""
    if y.size == 0:
        return float("-inf")
    r = float(np.sqrt(np.mean(np.square(y))))
    return 20 * np.log10(r) if r > 0 else float("-inf")


def _clamp_rms(y, ceil_db):
    """Turn a file down so its RMS is at most ceil_db (ONESHOT_RMS_CEIL_DB); never up."""
    if ceil_db is None or y.size == 0:
        return y
    r = _rms_db(y)
    if not np.isfinite(r) or r <= ceil_db:
        return y
    return y * _amp_from_db(ceil_db - r)


def _repitch(y, sr, semitones):
    """Resample so the file plays `semitones` higher (tape-style: length changes too)."""
    if not semitones or abs(semitones) < 0.01 or y.size == 0:
        return y
    from fractions import Fraction
    from scipy.signal import resample_poly
    f = Fraction(2 ** (-semitones / 12)).limit_denominator(1000)
    return resample_poly(y, f.numerator, f.denominator, axis=0)


def _to_mono(y, force=False, side_db=NEAR_MONO_SIDE_DB, judge=None):
    """Stereo to mono when forced (MONO_CATS) or when the sides are under side_db of the
    middle. A forced file whose channels cancel (phase-inverted) keeps its left channel
    instead of summing to near silence. Mono and waves pass through. judge: the signal
    the width is measured on (the DC-free one), when not y itself."""
    if y.ndim != 2 or y.shape[1] != 2:
        return y
    mid = (y[:, 0] + y[:, 1]) / 2
    side = (y[:, 0] - y[:, 1]) / 2
    rm, rs = float(np.sqrt(np.mean(mid ** 2))), float(np.sqrt(np.mean(side ** 2)))
    if rm <= 0 and rs <= 0:
        return y[:, 0]
    jm, js = rm, rs
    if judge is not None:
        jm = float(np.sqrt(np.mean(((judge[:, 0] + judge[:, 1]) / 2) ** 2)))
        js = float(np.sqrt(np.mean(((judge[:, 0] - judge[:, 1]) / 2) ** 2)))
    if not force and js > jm * _amp_from_db(side_db):
        return y                                     # real stereo: keep it
    if rm < rs * _amp_from_db(-6.0):
        return y[:, 0]                               # the channels cancel: keep one
    return mid


def _process_audio(y, sr, kind, trim_lead, trim_tail, norm_mode, lead_floor_db=None, mono=False,
                   retune=None, dur_cap=None):
    """Export DSP: mono or stereo -> DC -> trim -> DC again -> normalize. The second DC pass judges the
    file's final extent: trimming a long quiet tail concentrates the mean, so a source
    just under the threshold can end over it once trimmed."""
    exact = kind == "waves"
    if retune and not exact:
        y = _repitch(y, sr, retune)          # root to C (RETUNE_CATS)
    if dur_cap and not exact and len(y) > int(dur_cap * sr):
        # retuning down lengthens a file (tape-style), and a sustained instrument note may
        # ring past its category's cap: hold the cap with a fade, so a pad that fit before
        # still fits (DUR_CAP) and a long piano note keeps its first dur_max seconds
        y = y[:int(dur_cap * sr)].copy()
        nf = min(len(y) // 10, int(0.25 * sr))
        if nf > 1:
            ramp = np.linspace(1.0, 0.0, nf)
            y[-nf:] = y[-nf:] * (ramp if y.ndim == 1 else ramp[:, None])
    if not exact:
        # judged on the DC-free signal: a channel-to-channel DC difference reads as stereo
        # width, so a file whose only "width" was DC would keep two channels and come out
        # near-mono (the mix itself is unchanged: mono first, then the DC pass)
        judge = _remove_dc(y, sr) if (y.ndim == 2 and y.shape[1] == 2) else None
        y = _to_mono(y, force=mono, judge=judge)
    y = _remove_dc(y, sr, exact=exact)
    if kind == "instrument":
        y = _trim_edges(y, sr, trim_lead, trim_tail, tail_floor_db=INSTR_TAIL_FLOOR_DB,
                        fade_ms=TAIL_FADE_MS)
    else:
        # the tail on a 10 ms RMS envelope (ONESHOT_TAIL_RMS): a noise floor's spikes
        # can't hold on to near-silence
        y = _trim_edges(y, sr, trim_lead, trim_tail, lead_floor_db=lead_floor_db,
                        tail_floor_db=TRIM_FLOOR_DB if ONESHOT_TAIL_RMS else None,
                        fade_ms=TAIL_FADE_MS if ONESHOT_TAIL_RMS else 0.0)
    if trim_tail:
        # before the DC pass: fading a short kick cut mid-cycle shifts its mean, which
        # the DC pass then removes (after it, the shift would stay as DC)
        y = _end_fade(y, sr)
    if not exact:
        y = _remove_dc(y, sr)
    if lead_floor_db is not None and trim_lead:
        # judge a field recording's lead again once the DC / rumble pass has run: the
        # high-pass can lower a room's level below the floor that held the first trim
        y = _trim_edges(y, sr, True, False, lead_floor_db=lead_floor_db)
    if trim_tail:
        # ...and after it: the high-pass lifts a faded end off zero when the file carried
        # DC
        yf = _end_fade(y, sr)
        if yf is not y and not exact:
            # the fade can move the mean of a low, square-ish tone: take it back with the
            # fade-weighted mean, which keeps the end at zero
            yy = yf if yf.ndim == 2 else yf[:, None]
            pk = float(np.abs(yy).max())
            if pk > 0 and np.any(np.abs(yy.mean(axis=0)) > DC_FIX * pk):
                yy = _subtract_mean(yy, sr)
                yf = yy if yf.ndim == 2 else yy[:, 0]
        y = yf
    # a single cycle (waves) has no noise floor for the gain cap to protect: to the ceiling
    y = _normalize(y, norm_mode, sr=sr, max_gain_db=None if exact else MAX_GAIN_DB)
    # last: a limited loop's peak comes down, so ends that were quiet beside it may not be
    return y if exact else _edge_fades(y, sr, loop=kind == "loop")


CUT_FRAME_S, CUT_FADE_IN_S, CUT_FADE_OUT_S = 0.25, 0.25, 1.0


def _steady_at(level, k) -> int:
    """Where the k frames of a sound start whose level (dB) moves least. A stretch more than 6 dB under
    the loudest one of that length counts as less steady, so silence never wins."""
    c1, c2 = (np.concatenate([[0.0], np.cumsum(v)]) for v in (level, level ** 2))
    mean = (c1[k:] - c1[:-k]) / k
    moves = np.sqrt(np.maximum((c2[k:] - c2[:-k]) / k - mean ** 2, 0.0))
    return int(np.argmin(np.round(moves + np.maximum(mean.max() - 6.0 - mean, 0.0), 3)))


def read_steadiest(path, seconds):
    """(audio, sample rate) of a file: whole when it's no longer than `seconds`, else the `seconds` of it
    whose level moves least, with a fade at each end. Read a block at a time, so a long one costs no memory."""
    import soundfile as sf
    with sf.SoundFile(str(path)) as f:
        sr, want = f.samplerate, int(seconds * f.samplerate)
        if f.frames <= want:
            return f.read(), sr
        hop = max(1, int(CUT_FRAME_S * sr))
        power = [float(np.mean(np.square(np.nan_to_num(x)))) for x in f.blocks(blocksize=hop, always_2d=True) if len(x) == hop]
        k = min(want // hop, len(power))
        at = _steady_at(10 * np.log10(np.asarray(power) + 1e-9), k) * hop if 0 < k < len(power) else 0
        f.seek(at)
        y = np.nan_to_num(f.read(want))
    for nf, part, ramp in ((int(CUT_FADE_IN_S * sr), slice(None, int(CUT_FADE_IN_S * sr)), (0.0, 1.0)),
                           (int(CUT_FADE_OUT_S * sr), slice(-int(CUT_FADE_OUT_S * sr), None), (1.0, 0.0))):
        if 1 < nf < len(y):
            r = np.linspace(*ramp, nf)
            y[part] *= r if y.ndim == 1 else r[:, None]
    return y, sr


def _edge_fades(y, sr, loop=False):
    """A file that starts on an audible sample clicks when triggered: fade its first
    EDGE_FADE_MS in (half a millisecond keeps the transient). A loop's end is its loop
    point, so it fades out the same way when either end is hot, and FWDLOOP joins through
    zero (a hard start, or a jump at the loop point, clicks)."""
    if y.size == 0 or len(y) < 8:
        return y
    a = np.abs(y) if y.ndim == 1 else np.abs(y).max(axis=1)
    peak = float(a.max())
    if peak <= 0:
        return y
    hot = peak * _amp_from_db(EDGE_HOT_DB)
    nf = max(2, min(len(y) // 4, int(round(sr * EDGE_FADE_MS / 1000.0))))
    head, tail = a[0] > hot, a[-1] > hot
    if not (head or (loop and tail)):
        return y
    out = y.astype("float64", copy=True)
    ramp = np.linspace(0.0, 1.0, nf, endpoint=False)
    r = ramp if out.ndim == 1 else ramp[:, None]
    if head or loop:
        out[:nf] *= r
    if loop:
        out[-nf:] *= r[::-1]
    return out


def _end_fade(y, sr, hot_db=END_HOT_DB, fade_ms=END_FADE_MS):
    """Fade out the last fade_ms of a one-shot whose last millisecond still rises above
    hot_db (relative to peak): a sound cut off while audible clicks."""
    if y.size == 0:
        return y
    mono = np.abs(y if y.ndim == 1 else np.abs(y).max(axis=1))
    peak = float(mono.max())
    # the last millisecond, or the last eighth of a very short hit (short files click
    # too)
    n1 = max(1, min(int(sr * 0.001), len(mono) // 8))
    if peak <= 0 or len(mono) < 16:
        return y
    if float(mono[-n1:].max()) <= peak * _amp_from_db(hot_db):
        return y
    # a squared ramp reaches silence faster at the end; very short hits fade over their last
    # half (a fade of a few samples still ends audibly)
    nf = min(len(y) // 2, max(2, int(sr * fade_ms / 1000.0)))
    ramp = np.linspace(1.0, 0.0, nf) ** 2
    out = y.copy()
    out[-nf:] = out[-nf:] * (ramp if out.ndim == 1 else ramp[:, None])
    return out


def _normalize(y, mode, max_gain_db=MAX_GAIN_DB, sr=44100):
    """Peak- or RMS-normalize, capping amplification (so near-silent junk isn't
    blown up; max_gain_db None: no cap) and holding the true peak at PEAK_CEILING_DB for RMS
    mode."""
    if mode is None or y.size == 0:
        return y
    peak = float(np.abs(y).max())
    if peak <= 0:
        return y
    ceiling = _amp_from_db(PEAK_CEILING_DB)
    if mode == "peak":
        gain = ceiling / peak
    else:  # rms
        rms = float(np.sqrt(np.mean(np.square(y))))
        if rms <= 0:
            return y
        # a loop whose peak stops it short of LOOP_RMS_DB may have up to LOOP_LIMIT_DB of its
        # peaks limited (a peaky loop would otherwise sit well under the target)
        gain = min(_amp_from_db(LOOP_RMS_DB) / rms, ceiling / peak * _amp_from_db(LOOP_LIMIT_DB))
        if max_gain_db is not None:
            gain = min(gain, _amp_from_db(max_gain_db))
        if gain * peak > ceiling:
            return np.clip(_limit(y * gain, ceiling, sr), -1.0, 1.0)
    if max_gain_db is not None:
        gain = min(gain, _amp_from_db(max_gain_db))
    return np.clip(y * gain, -1.0, 1.0)


def _limit(y, ceiling, sr, ms=LIMIT_MS):
    """Hold every sample under `ceiling` with a smooth gain: the needed gain (ceiling / |x|,
    at most 1) min-filtered over 2*ms around each sample, then averaged over the same
    width. Every sample of the average at t comes from a window holding t, so the gain at
    t never exceeds what t needs; attack and release are each about `ms`."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    a = np.abs(y) if y.ndim == 1 else np.abs(y).max(axis=1)
    need = np.minimum(1.0, ceiling / np.maximum(a, 1e-12))
    w = max(1, int(sr * ms / 1000.0)) * 2 + 1
    g = uniform_filter1d(minimum_filter1d(need, w, mode="nearest"), w, mode="nearest")
    g = np.minimum(g, need)                      # (float rounding at the edges)
    return y * (g if y.ndim == 1 else g[:, None])


def _export_policy(kind):
    """(norm_mode, (trim_lead, trim_tail)) per category kind."""
    if kind == "loop":
        return "rms", (False, False)        # preserve loop length; even out level
    if kind == "instrument":
        return "peak", (True, True)          # align the onset; tail trimmed only below -60 dB
    if kind == "waves":
        return "peak", (False, False)        # a single cycle loops: never cut a sample
    return "peak", (True, True)              # oneshot / gated drum hits
