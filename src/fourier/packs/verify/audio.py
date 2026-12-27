"""verify's checks on the master's audio, measured here: peak, DC, mono cancellation, edge
clicks, lengths, WAVES frames, whole-beat loops and SLICE copies, and the pitch of tuned
one-shots."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from .. import limits
from ..played_pitch import PITCH_FAIL, pc_off, pitch, pitch_level
from . import FAIL, WARN, judged
from .master import SOUND_ROOTS, WAVES, Master

DC_MAX_SHARE = 0.02          # |mean| / peak (the build removes DC over 1.5%)
WAVES_DC_MAX = 0.002         # a single cycle's |mean|: it loops
UNTUNED_MOST = 0.25          # share of a category's sounds tuned by ear alone that the build may give up on...
UNTUNED_FEW = 5              # ...with this many always allowed (a kit of bells)
LOOP_QUIET_DB = -60.0        # a loop's lead-in under this, relative to its peak, isn't its length...
LOOP_PAD_DBFS = -90.0        # ...nor is a pad of digital silence at its end


def _db(x: float) -> float:
    return 20 * math.log10(x) if x > 0 else -120.0


def beats(x, sr, bpm, ends=True) -> int | None:
    """How many whole beats (one or more) the loop lasts at bpm, within NAME_TEMPO_TOL_MS, or
    None: its whole length or, with ends, its length from its first sound with its end's
    digital silence aside (a loop cut just before its downbeat, or padded, still holds the
    tempo its name or folder states; an analyzer's tempo fits the whole length)."""
    a = np.abs(x).max(axis=1)
    pk = float(a.max()) if a.size else 0.0
    if pk <= 0 or not bpm:
        return None
    dur = len(a) / sr
    lead = int(np.argmax(a > pk * 10 ** (LOOP_QUIET_DB / 20))) / sr
    pad = (len(a) - 1 - int(np.nonzero(a > 10 ** (LOOP_PAD_DBFS / 20))[0][-1])) / sr
    beat, tol = 60.0 / bpm, limits.NAME_TEMPO_TOL_MS / 1000
    for lo, hi in ((dur, dur), (dur - lead - pad, dur - lead))[: 2 if ends else 1]:
        n = max(1, math.ceil((lo - tol) / beat))
        if n <= math.floor((hi + tol) / beat):
            return n
    return None


def whole_beats(x, sr, bpm, ends=True) -> bool:
    return beats(x, sr, bpm, ends) is not None


def _source_frames(m: Master, src) -> int | None:
    """A source's length in samples: its file's, else the database's (Sononym's duration may
    be off by a sample)."""
    import soundfile as sf
    try:
        return int(sf.info(src).frames)
    except Exception:
        return (m.rows or {}).get(src, (None, None))[1]


def check_audio(m: Master):
    """Every category file read once and measured here."""
    import soundfile as sf
    bad = {k: [] for k in ("read", "peak", "dc", "phase", "start", "end", "quiet", "long", "seam", "waves",
                           "beats", "pitch", "near", "heard", "partly")}
    ceiling = 10 ** ((limits.PEAK_CEILING_DB + 0.01) / 20)
    for c, e in m.entries:
        where = f"{c}/{e['out']}"
        if not m.path(c, e).is_file():
            continue                # (the manifest check names it)
        try:
            x, sr = sf.read(str(m.path(c, e)), always_2d=True)
        except Exception as ex:
            bad["read"].append((where, str(ex)))
            continue
        if not x.size:
            bad["read"].append((where, "no audio"))
            continue
        a = np.abs(x).max(axis=1)
        pk, mean = float(a.max()), float(x.mean())
        if pk > ceiling:
            bad["peak"].append((where, f"{_db(pk):+.2f} dBFS"))
        if abs(mean) > (WAVES_DC_MAX if c == WAVES else DC_MAX_SHARE * pk):
            bad["dc"].append((where, round(mean, 4)))
        if x.shape[1] == 2 and c != WAVES:
            l, r = x[:, 0], x[:, 1]
            den = math.sqrt(float(np.sum(l * l) * np.sum(r * r)))
            corr = float(np.sum(l * r)) / den if den > 0 else 1.0
            mid, both = float(np.mean(((l + r) / 2) ** 2)), float(np.mean((l * l + r * r) / 2))
            loss = -10 * math.log10(mid / both) if mid > 0 and both > 0 else 99.0
            drums = c in limits.PHASE_FIX_DRUM_CATS
            if corr < (limits.PHASE_FIX_DRUM_CORR if drums else limits.PHASE_FIX_CORR) \
                    or loss > (limits.PHASE_FIX_DRUM_LOSS_DB if drums else limits.PHASE_FIX_LOSS_DB):
                bad["phase"].append((where, f"correlation {corr:.2f}, {loss:.1f} dB lost"))
            elif corr < limits.PHASE_WARN_CORR:
                bad["partly"].append((where, f"correlation {corr:.2f}, {loss:.1f} dB lost"))
        secs, cap = len(x) / sr, limits.DUR_CAP.get(c)
        if secs > limits.MAX_SECONDS + limits.DUR_CAP_SLACK_S \
                or (cap and secs > cap + limits.DUR_CAP_SLACK_S and not m.kept(c, e)):
            bad["long"].append((where, f"{secs:.2f} s"))
        edge, end = pk * 10 ** (limits.EDGE_HOT_DB / 20), pk * 10 ** (limits.END_HOT_DB / 20)
        if c in m.loops:
            if max(a[0], a[-1]) > edge:
                bad["seam"].append(where)
            stated = e.get("bpm_src") in ("name", "folder", "rex")
            missed = sorted(t for t in {e.get("bpm"), e.get("bpm_fold")} - {None} if not whole_beats(x, sr, t, stated))
            if missed and not m.kept(c, e) and e.get("bpm_src") != "acid":     # (an ACID chunk's tempo is as stated)
                bad["beats"].append((where, f"{len(x) / sr:.3f} s at {' and '.join(f'{t:g}' for t in missed)} BPM"))
        elif c == WAVES:
            want = _source_frames(m, e["src"])
            if want and want != len(x):
                bad["waves"].append((where, f"{len(x)} samples, source {want}"))
            elif not limits.WAVE_MIN_SAMPLES <= len(x) <= limits.WAVE_MAX_DUR * sr + 1:
                bad["waves"].append((where, f"{len(x)} samples"))
        elif not m.kept(c, e):
            if a[0] > edge:
                bad["start"].append(where)
            if a[-4:].max() > end:
                bad["end"].append(where)
            rms = _db(math.sqrt(float(np.mean(np.square(x)))))
            if rms < limits.QUIET_RMS_DB - 0.5:
                bad["quiet"].append((where, f"{rms:.1f} dBFS RMS"))
        if e.get("retune") is not None and not e.get("loop_row") and c not in m.loops and c != WAVES:
            got = pitch(x, sr)
            off = None if got is None else pc_off(got)
            sound = e.get("root_src") in SOUND_ROOTS
            level = None if off is None else pitch_level(off, sound)
            if level:
                bad["pitch" if level == FAIL else "near" if sound else "heard"].append(
                    (where, f"plays {got:.2f}, {off:+.2f} from C"))
    yield judged("every file readable", bad["read"])
    yield judged(f"no file over {limits.PEAK_CEILING_DB:g} dBFS", bad["peak"])
    yield judged(f"no DC offset (under {DC_MAX_SHARE:.0%} of peak; WAVES {WAVES_DC_MAX:g})", bad["dc"])
    yield judged("no stereo file cancels in mono", bad["phase"])
    yield judged("stereo files partly out of phase (check by ear)", bad["partly"], level=WARN)
    yield judged("one-shots start and end quietly (faded, no click)",
                 [(w, "start") for w in bad["start"]] + [(w, "end") for w in bad["end"]])
    yield judged(f"no near-silent one-shots (RMS under {limits.QUIET_RMS_DB:g} dBFS)", bad["quiet"])
    yield judged(f"length caps hold ({limits.MAX_SECONDS:g} s; the category's cap, Keeps aside)", bad["long"])
    yield judged("loops start and end quietly (no click at the loop point)", bad["seam"])
    yield judged(f"WAVES as long as their sources, sample for sample, {limits.WAVE_MIN_SAMPLES} samples to "
                 f"{limits.WAVE_MAX_DUR:g} s", bad["waves"])
    yield judged(f"loops are whole beats at their tempo and their folder's (within "
                 f"{limits.NAME_TEMPO_TOL_MS:g} ms)", bad["beats"])
    yield judged(f"tuned one-shots tuned by their sound play C (re-detected: none {PITCH_FAIL:g} semitones "
                 f"off on no harmonic interval)", bad["pitch"])
    # the build asks for this reading itself and leaves alone what it can't agree on (no_one_pitch). A few
    # bells do that. Many would be a tuning gone wrong that no file shows any more
    gave_up, tuned = defaultdict(list), Counter(
        c for c, e in m.entries if e.get("root_src") in SOUND_ROOTS and e.get("retune") is not None)
    for c, e in m.entries:
        if e.get("no_one_pitch"):
            gave_up[c].append(f"{c}/{e['out']}")
    yield judged(f"few sounds left untuned because two readings disagree (up to {UNTUNED_MOST:.0%} of a category's)",
                 [w for c, ws in gave_up.items() if len(ws) > max(UNTUNED_FEW, UNTUNED_MOST * (tuned[c] + len(ws))) for w in ws])
    yield judged("tuned one-shots tuned by their sound that read a little off C or on a harmonic (YIN and "
                 "pYIN differ on some timbres: check by ear)", bad["near"], level=WARN)
    yield judged("tuned one-shots tuned by name or chunk that read off C (check by ear)", bad["heard"],
                 level=WARN)


def check_slices(m: Master):
    """Every SLICE copy is whole beats at its loop's tempo, and 1, 2 or 4 bars (SLICE_BARS)."""
    import soundfile as sf
    ent = {f"{c}/{e['out']}": e for c, e in m.entries}
    slices = [(e, ent.get(e.get("came_from") or "")) for s, e in m.sets if s == "SLICE"]
    # (at the tempo the build counted its bars at: bpm_bars, a half-time loop's folded one)
    if not slices:
        return
    bad, want = [], {4 * b for b in limits.SLICE_BARS}
    for e, loop in slices:
        p = m.root / "SLICE" / e["out"]
        bpm = loop and (loop.get("bpm_bars") or loop.get("bpm_fold") or loop.get("bpm"))
        if loop is None or not bpm or not p.is_file():
            bad.append((f"SLICE/{e['out']}", "no loop with a tempo behind it"))
            continue
        x, sr = sf.read(str(p), always_2d=True)
        n = beats(x, sr, bpm, loop.get("bpm_src") in ("name", "folder", "rex"))
        if n not in want:
            bad.append((f"SLICE/{e['out']}", f"{n or 'no whole'} beats at {bpm:g} BPM"))
    yield judged("SLICE loops are 1, 2 or 4 bars at their tempo", bad)


CHECKS = (check_audio, check_slices)
