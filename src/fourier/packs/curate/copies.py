"""Copies: one recording kept once.

Content keys (_content_key), the near-duplicate prune (_prune_near_dups), the audio test for
one recording (_same_recording, cross-correlation), copies within a category's picks
(_drop_copies) and copies across categories (_cross_copies).
"""
from __future__ import annotations

import os
import re
from collections import defaultdict
from functools import lru_cache

import numpy as np
from sqlalchemy import select

from ...db.models import Sample
from ..curate_config import ORCH_PACKS, KEYBOARD_NAME_RE
from ...places import library_rel
from .. import identity as _id   # what counts as the same sound (four tiers)
from ..patches import one_version
from ..rules import pack_of, acoustic_reserved, stab_named

from .prompts import load_index
from .audio import TRIM_FLOOR_DB
from .families import _limit_threads
from .notes import _claim, _held, _rating_rank, _stays, _tie
from .sticky import _previous_picks


# one recording picked by two categories under two names (a pack shipped twice, renamed):
# picks this close in CLAP, in different categories, are compared as audio, and one copy stays.
# Both are loose prefilters: CLAP puts one recording's editions (mono and stereo, 44.1 and
# 48 kHz, 16 and 24 bit) as low as 0.966, so the audio decides
CROSS_COPY_COS = 0.88
# two sources are one recording when their normalized cross-correlation at the best lag, over
# their first COPY_SECONDS, reaches COPY_XCORR (copies sit at 1.0, two chords of one pack near
# 0.1, two notes of a multisample or two takes of one note well under 0.99); the shorter's
# sound is matched against the longer's, so a shorter cut of one hit counts too
COPY_XCORR = 0.99
COPY_SECONDS = 10.0
# ...when the stretch compared (the longer's sound up to where the shorter's ends) holds at
# least this share of the longer's energy: a cut keeps most of its hit, while a click can
# match a sliver of any sound
COPY_SHARE = 0.5
# one recording picked twice by one category (a pack's 16- and 24-bit editions, or a long
# and a short cut of each hit): picks this close in CLAP are compared as audio
# (editions and cuts sat at 0.77 to 0.98, under NEAR_DUP_COS), first by a quick look at their
# first COPY_GATE_SECONDS at COPY_GATE_RATE Hz (COPY_GATE_XCORR), then as above
CATEGORY_COPY_COS = 0.75
# two editions by name (identity.edition_pairs: "Hit 87" / "Hit 87 Dirty") are one recording
# only when CLAP hears them this close: a processed edition (a drive, a mastering chain) that
# moved the sound this far is its own sound
EDITION_COPY_COS = 0.85
COPY_GATE_XCORR = 0.9
COPY_GATE_SECONDS = 1.0
COPY_GATE_RATE = 8000


_EDITION_RE = re.compile(r"[\s_-]*(?:\(?\d{2}\s?-?bits?\)?|\(?\d{2}(?:\.\d)?\s?khz\)?|mono|stereo|wav|aiff?)(?![a-z])",
                         re.I)


def _content_key(pack: str, filename: str, dur):
    """(pack minus edition words, name stem, duration): two editions of one pack
    (a pack and its "- 16bit" copy, or its stereo and mono WAV editions) are one
    sound, and one of them is enough."""
    stem = re.sub(r"[ _-]+$", "", os.path.splitext(filename or "")[0].lower())
    return (_EDITION_RE.sub("", pack or "").strip(" -_()").lower(), stem,
            round(dur, 2) if dur is not None else None)


def _tempo_apart(a, b) -> bool:
    """Two loops filed at tempos further apart than one tempo folder holds (naming's
    SAME_TEMPO_BPM): the same groove at another tempo is no copy."""
    ta, tb = a.get("bpm_fold") or a.get("bpm"), b.get("bpm_fold") or b.get("bpm")
    from ..naming import SAME_TEMPO_BPM
    return bool(ta and tb and abs(float(ta) - float(tb)) > SAME_TEMPO_BPM)


# two loops whose onset envelopes correlate under this play different patterns: CLAP hears
# one kit, a producer hears two grooves (_grooves_apart)
GROOVE_SAME_MIN = 0.9
GROOVE_MAX_S = 32.0     # the seconds of each loop compared
# the envelopes are compared at their best alignment within this much: a copy cut at another
# start (lead silence) is the same groove; under a 16th at 200 BPM, so a pattern pushed a 16th isn't
GROOVE_MAX_LAG_S = 0.07
GROOVE_HOP = 128       # the envelope's hop, in samples at 22,050 Hz
GROOVE_PAD = 2048      # silence before the file, in samples


@lru_cache(maxsize=4096)
def _onset_env_of(path, _stamp):
    """A file's onset strength envelope (librosa, 22,050 Hz, GROOVE_HOP-sample hops, averaged
    over 2 hops so a hit between two hops reads alike) over its first GROOVE_MAX_S seconds,
    after GROOVE_PAD samples of silence so a hit at the file's very start counts as one; None
    when it can't be read."""
    try:
        import librosa
        from ...audioio import load as load_audio
        y, sr = load_audio(path, sr=22050, mono=True, duration=GROOVE_MAX_S)
        y = np.concatenate([np.zeros(GROOVE_PAD, dtype=y.dtype), y])
        env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=GROOVE_HOP)
        return np.convolve(env, np.ones(2) / 2.0, mode="same")
    except ImportError:          # a broken install: never cached as a file that can't be read
        raise
    except Exception:
        return None


def _onset_env(path):
    from ... import platforms
    try:
        st = os.stat(path)
    except (OSError, TypeError, ValueError):
        return None
    if platforms.cloud_only(path):
        return None
    return _onset_env_of(str(path), (st.st_size, st.st_mtime_ns))


def _grooves_apart(a, b) -> bool:
    """Two loops (records) whose onset envelopes, over their common length and at their best
    alignment within GROOVE_MAX_LAG_S, correlate under GROOVE_SAME_MIN: different patterns,
    so neither is the other's near-duplicate however alike their sound. False when either
    can't be read."""
    ea, eb = _onset_env(a.get("path")), _onset_env(b.get("path"))
    if ea is None or eb is None:
        return False
    lag = int(round(GROOVE_MAX_LAG_S * 22050 / GROOVE_HOP))
    best = None
    for k in range(-lag, lag + 1):
        x, y = (ea[k:], eb) if k >= 0 else (ea, eb[-k:])
        n = min(len(x), len(y))
        if n < 4:
            continue
        x, y = x[:n], y[:n]
        if float(x.std()) == 0.0 or float(y.std()) == 0.0:
            continue
        c = float(np.corrcoef(x, y)[0, 1])
        best = c if best is None else max(best, c)
    return best is not None and best < GROOVE_SAME_MIN


def _prune_near_dups(rec, emb_n, thr, keep=0, partners=None, apart=None):
    """Drop CLAP near-identical samples, keeping the higher-quality one of each
    group. Deterministic: candidates are visited in (quality desc, id asc) order and
    a sample is dropped when its CLAP cosine to any already-kept sample exceeds thr.
    Survivors keep their original (id) ordering for downstream determinism.

    The prune never takes a pool below `keep` (the category's minimum): the dropped samples
    least like the kept ones come back, one at a time, up to it. `partners`, a dict, gets
    {dropped id: id of the kept sample it duplicates}. `apart(a, b)` (records), when given:
    two samples it calls apart are never each other's duplicate (loops at different tempos)."""
    if len(rec) < 2 or thr >= 1.0:
        return rec, 0
    # one BLAS thread: each product is one kept matrix by one vector, too small to share out
    # (threads spin-waiting on them cost more than the work)
    with _limit_threads():
        return _prune_near_dups_in(rec, emb_n, thr, keep, partners, apart)


def _prune_near_dups_in(rec, emb_n, thr, keep, partners, apart):
    # (a pick of the last build you like is only another such pick's copy, not a new Keep's)
    order = sorted(range(len(rec)), key=lambda i: (_claim(rec[i]), not _held(rec[i]), _rating_rank(rec[i]),
                                                   rec[i].get("even") is None, _tie(rec[i]), -rec[i]["qual"], rec[i]["id"]))
    keep_idx, dropped = [], []
    # the kept vectors, one row each, in a matrix made once: building it from a list for
    # every candidate copied every kept vector each time (quadratic in the pool)
    K = np.empty((len(rec), emb_n.shape[1]), dtype=emb_n.dtype)
    for i in order:
        v = emb_n[rec[i]["row"]]
        if keep_idx:
            sims = K[:len(keep_idx)] @ v
            if apart is not None:
                # asked only of the pairs over thr: the only ones it can change
                for k in np.flatnonzero(sims > thr):
                    if apart(rec[i], rec[keep_idx[int(k)]]):
                        sims[k] = -1.0
            like = keep_idx[int(np.argmax(sims))]
            if float(np.max(sims)) > thr and (not _held(rec[i]) or _held(rec[like])):
                dropped.append((i, like))
                continue
        K[len(keep_idx)] = v
        keep_idx.append(i)
    if dropped and len(keep_idx) < keep:
        left = [i for i, _j in dropped]
        while left and len(keep_idx) < keep:
            Kk = K[:len(keep_idx)]
            far = min(left, key=lambda i: (float(np.max(Kk @ emb_n[rec[i]["row"]])), i))
            left.remove(far)
            K[len(keep_idx)] = emb_n[rec[far]["row"]]
            keep_idx.append(far)
    keep_set = set(keep_idx)
    if partners is not None:
        partners.update({rec[i]["id"]: rec[j]["id"] for i, j in dropped if i not in keep_set})
    pruned = len(rec) - len(keep_set)
    return [r for j, r in enumerate(rec) if j in keep_set], pruned



@lru_cache(maxsize=64)
def _copy_signal(path):
    """(float32 frames x channels of a source's first COPY_SECONDS, its rate) for _same_recording."""
    import soundfile as sf
    sr = int(sf.info(path).samplerate)
    y, _ = sf.read(path, frames=int(COPY_SECONDS * sr), always_2d=True, dtype="float32")
    return y, sr


def _copy_views(y, other_channels):
    """The signals of y (frames x channels) _same_recording compares: its mono mix, then, when
    the other source has fewer channels (a mono edition, which may be one side of the stereo
    rather than its sum), each channel."""
    views = [y.mean(axis=1)]
    if y.shape[1] > other_channels:
        views += [y[:, k] for k in range(y.shape[1])]
    return views


def _sounding(u):
    """u from its first to its last sample within TRIM_FLOOR_DB of its peak: the sound, without
    the silence one edition pads it with and another doesn't."""
    a = np.abs(u)
    pk = float(a.max()) if len(a) else 0.0
    if not pk:
        return u[:0]
    on = np.flatnonzero(a >= pk * 10 ** (TRIM_FLOOR_DB / 20))
    return u[on[0]:on[-1] + 1]


def _xcorr_peak(u, v):
    """The normalized cross-correlation at the best lag (either polarity) of the shorter of u's
    and v's sound (_sounding) against the other's from its start to where the shorter ends:
    1.0 for one recording at any gain, and for a shorter cut of it (the same start, less
    tail), whose match a whole-file measure would lower by the tail it lacks. A sound that
    starts elsewhere in the other (a fragment, or one sweep's later part) is held to all of
    the other's sound before it, and the stretch compared must hold at least COPY_SHARE of the
    longer's energy. None when either is silent."""
    u, v = _sounding(u), _sounding(v)
    if len(u) > len(v):
        u, v = v, u
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if not nu or not nv:
        return None
    from scipy.signal import fftconvolve
    c = fftconvolve(v, u[::-1], mode="full")          # c[k]: u starting at v[k - len(u) + 1]
    e = np.concatenate(([0.0], np.cumsum(np.square(v, dtype="float64"))))
    w2 = e[np.minimum(np.arange(1, len(c) + 1), len(v))]   # v from its start to u's end
    ok = (w2 > 0) & (w2 >= COPY_SHARE * nv * nv)
    return float(np.max(np.abs(c[ok]) / (nu * np.sqrt(w2[ok])))) if ok.any() else 0.0


def _views_match(x, y, thr):
    """True when any of _copy_views' pairs of x and y (frames x channels, one rate) reaches thr
    (_xcorr_peak); False when none does; None when every view is silent."""
    heard = False
    for u in _copy_views(x, y.shape[1]):
        for v in _copy_views(y, x.shape[1]):
            r = _xcorr_peak(u, v)
            if r is None:
                continue
            heard = True
            if r >= thr:
                return True
    return False if heard else None


def _same_recording(a, b):
    """True when sources a and b hold one recording, or one holds a shorter cut of the other:
    their normalized cross-correlation at the best lag (either polarity, _xcorr_peak), over
    their first COPY_SECONDS at the lower of their two rates, reaches COPY_XCORR (mono mixes,
    or a mono edition against the other's mix or either side). False when it doesn't; None
    when either can't be read or is silent. Reads the sources (never the exports, which a
    retune or trim has changed)."""
    if a == b:
        return True
    try:
        (x, sx), (y, sy) = _copy_signal(a), _copy_signal(b)
    except Exception:
        return None
    from scipy.signal import resample_poly
    if sx > sy:
        x = resample_poly(x, sy, sx, axis=0)
    elif sy > sx:
        y = resample_poly(y, sx, sy, axis=0)
    return _views_match(x, y, COPY_XCORR)


def _gate_signal(path):
    """A source's first COPY_GATE_SECONDS of sound (from its first sample within TRIM_FLOOR_DB
    of its peak) at COPY_GATE_RATE, frames x channels: the copy check's quick look. None when
    it can't be read or is silent."""
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly
    try:
        sr = int(sf.info(path).samplerate)
        y, _ = sf.read(path, frames=int(2 * COPY_GATE_SECONDS * sr), always_2d=True, dtype="float32")
    except Exception:
        return None
    rate = int(COPY_GATE_RATE)
    g = gcd(sr, rate)
    if len(y) and sr != rate:
        y = resample_poly(y, rate // g, sr // g, axis=0).astype("float32")
    a = np.abs(y).max(axis=1) if len(y) else y[:, 0]
    pk = float(a.max()) if len(a) else 0.0
    if not pk:
        return None
    t0 = int(np.flatnonzero(a >= pk * 10 ** (TRIM_FLOOR_DB / 20))[0])
    return y[t0:t0 + int(COPY_GATE_SECONDS * rate)]


def _copies_within(srcs, V, apart=None, new=None, sigs=None, cos=None, durs=None, audio=True):
    """[(i, j)] index pairs (i < j) of srcs, sources in one category, that hold one recording
    or a shorter cut of it: two editions by their names (identity.edition_pairs; durs, their
    lengths) that CLAP hears within EDITION_COPY_COS (synthetic single cycles: by names
    alone), or CLAP cosine (rows of V, unit vectors) at least cos (CATEGORY_COPY_COS), not
    apart(i, j) (loops at other tempos), the quick look (_gate_signal, COPY_GATE_XCORR), then
    _same_recording. new: only pairs with at least one of these indices; sigs: a dict the
    quick look's signals are kept in between calls; audio False (synthetic single cycles,
    identity.comparable): editions only."""
    cos = CATEGORY_COPY_COS if cos is None else cos
    if cos >= 1.0 or len(srcs) < 2:
        return []
    sigs = {} if sigs is None else sigs
    named = {(i, j) for i, j in _id.edition_pairs(srcs, durs)
             if not (new is not None and i not in new and j not in new) and srcs[i] != srcs[j]
             and not (apart is not None and apart(i, j))}
    if not audio:
        return sorted(named)
    V = np.asarray(V, dtype="float32")
    # (an edition processed into another sound stays: EDITION_COPY_COS; not where the library says otherwise)
    named = {(i, j) for i, j in named if float(V[i] @ V[j]) >= EDITION_COPY_COS or all(one_version(library_rel(srcs[k])) for k in (i, j))}

    def sig(i):
        if srcs[i] not in sigs:
            sigs[srcs[i]] = _gate_signal(srcs[i])
        return sigs[srcs[i]]
    S = V @ V.T
    pairs = []
    for i, j in zip(*np.nonzero(np.triu(S >= cos, 1))):
        i, j = int(i), int(j)
        if (new is not None and i not in new and j not in new) or srcs[i] == srcs[j] \
                or (apart is not None and apart(i, j)) or (i, j) in named:
            continue
        x, y = sig(i), sig(j)
        if x is None or y is None or not _views_match(x, y, COPY_GATE_XCORR):
            continue
        if _same_recording(srcs[i], srcs[j]) is True:
            pairs.append((i, j))
    return sorted(set(pairs) | named)


_BITS = {"PCM_S8": 8, "PCM_U8": 8, "PCM_16": 16, "PCM_24": 24, "PCM_32": 32, "FLOAT": 32, "DOUBLE": 64}


def _copy_measure(path):
    """(seconds of sound in its first COPY_SECONDS, bits per sample) of a source: which of one
    recording's copies is the fuller one."""
    import soundfile as sf
    try:
        y, sr = _copy_signal(path)
        bits = _BITS.get(sf.info(path).subtype, 16)
    except Exception:
        return 0.0, 0
    return len(_sounding(np.abs(y).max(axis=1))) / sr, bits


def _copy_keepers(group, rec):
    """Which of one recording's picks in a category (indices into rec) stay: every Keep (two
    Keeps stay, as rated) and every pick of the previous build that you like, else one: by its claim
    (_claim), then the one you rated best, then the longest sound (a shorter cut loses; within 5%, one
    edition's padding), then the deeper bit depth, then a kit's pin, the previous build's
    file, the higher quality, the lower id."""
    liked = {i for i in group if _held(rec[i]) or rec[i].get("heard") and (rec[i].get("level") == "good" or _tie(rec[i]) < 0)}
    keeps = {i for i in group if rec[i].get("pin") is True or i in liked and _stays(rec[i])}
    if keeps:
        return keeps
    said = {i: (_claim(rec[i]), _rating_rank(rec[i]), i not in liked, _tie(rec[i])) for i in group}
    group = [i for i in group if said[i] == min(said.values())]
    m = {i: _copy_measure(rec[i]["path"]) for i in group}
    longest = max(m[i][0] for i in group)
    full = [i for i in group if m[i][0] >= 0.95 * longest]
    return {min(full, key=lambda i: (-m[i][1], not rec[i].get("pin"), not rec[i].get("incumbent"),
                                     -float(rec[i].get("qual") or 0.0), rec[i]["id"]))}


def _drop_copies(clusters, allocs, rec, emb_n, cfg, pick, stats, why=None, log=print, hold=None):
    """One recording a category picked twice under two names (two editions of a pack, or a
    shorter cut of it) stays once (_copies_within, _copy_keepers); the near-duplicate prune
    can't see these (CLAP 0.77 to 0.98). A folder that lost a copy picks again without it
    (pick(idxs, want)), and its new picks are checked in turn. As in the instrument
    categories' prune, a copy never comes back to fill a minimum (and verify fails one whose
    keeper left). Each copy goes into why as "copy" (the id of the pick it repeats) and is counted
    in stats. A copy's keeper stays through its folder's new picks, in later rounds and calls
    too: `hold`, a set the build shares with _one_note_per_c_picked, gets each keeper and
    loses one left out in turn. Synthetic single cycles (identity.comparable) are told apart
    by their names only. Returns how many picks were cloud-only (downloaded before the first
    read, guards.ensure_local)."""
    from ...guards import ensure_local
    loop = cfg.get("kind") == "loop"
    audio = _id.comparable(cfg.get("kind"))
    sigs: dict = {}
    gone: dict = {}
    n_cloud, new = 0, None
    hold = set() if hold is None else hold
    while CATEGORY_COPY_COS < 1.0:
        picked = sorted({i for c in clusters for i in c["_pick"]})
        n_cloud += ensure_local([rec[i]["path"] for i in picked], log=log)
        pos = {i: q for q, i in enumerate(picked)}
        pairs = _copies_within(
            [rec[i]["path"] for i in picked], emb_n[[rec[i]["row"] for i in picked]],
            # a copy plays at its recording's tempo: loops further apart aren't compared
            apart=(lambda a, b: _tempo_apart(rec[picked[a]], rec[picked[b]])) if loop else None,
            new=None if new is None else {pos[i] for i in new if i in pos}, sigs=sigs,
            durs=[rec[i].get("dur") for i in picked], audio=audio)
        if not pairs:
            break
        parent = {i: i for p in pairs for i in p}

        def root(k):
            while parent[k] != k:
                parent[k] = parent[parent[k]]
                k = parent[k]
            return k
        for a, b in pairs:
            parent[root(a)] = root(b)
        groups = defaultdict(list)
        for k in sorted(parent):
            groups[root(k)].append(picked[k])
        lost = {}
        for g in groups.values():
            keep = _copy_keepers(g, rec)
            stay = min(keep, key=lambda i: rec[i]["id"])
            lost.update({i: stay for i in g if i not in keep})
        if not lost:
            break
        gone.update({rec[i]["id"]: rec[k]["id"] for i, k in lost.items()})
        hold -= set(lost)
        hold |= set(lost.values())
        new = set()
        for c, want in zip(clusters, allocs):
            if any(i in lost for i in c["idxs"]):
                c["idxs"] = [i for i in c["idxs"] if i not in lost]
                if any(i in lost for i in c["_pick"]):
                    before = set(c["_pick"])
                    got = pick(c["idxs"], want)
                    # a keeper this folder picked stays picked (else its copies left for nothing)
                    held = [i for i in c["_pick"] if i in hold]
                    c["_pick"] = held + [i for i in got if i not in held][:max(0, want - len(held))]
                    new |= set(c["_pick"]) - before
    if gone:
        stats["copy"] = stats.get("copy", 0) + len(gone)
        if why is not None:
            # (a keeper a later round or call left out as a copy in turn: its copies point at
            # the copy that stayed)
            _chain_ends(why.setdefault("copy", {}), gone)
        log(f"{len(gone)} pick(s) repeating another's recording (another edition or a shorter cut) "
            f"left out (CATEGORY_COPY_COS, COPY_XCORR)")
    return n_cloud


def _chain_ends(left, new):
    """Merge new {left out: keeper} pairs into left and point every entry at the end of its
    chain: a keeper that a later round or call left out in turn hands its entries on to its
    own keeper ("3 -> 2" then "2 -> 1" is "3 -> 1"). Returns left."""
    left.update(new)
    for sid in list(left):
        k, seen = left[sid], {sid}
        while k in left and k not in seen:
            seen.add(k)
            k = left[k]
        left[sid] = k
    return left


def _settle_keepers(why, note_ids, rec, picked, stats):
    """Point each file the copy prune or one note per C left out at the pick it left for,
    after both have run their rounds (_drop_copies twice, _one_note_per_c_picked between): a
    keeper the other step left out in turn hands its files on. A copy of a note that left for
    another note of its set leaves as that note did (one_note_per_c: the same recording plays
    the same C), and a note that left for a pick later left as a copy points at the copy that
    stayed. note_ids: one_note_per_c's {sample id: the kept note's id}; picked: the sample ids
    the category holds. An entry whose chain ends outside the picks stays as it was."""
    copy, notes = why.get("copy") or {}, why.get("one_note_per_c") or {}
    if not note_ids:
        return
    by_id = {r["id"]: r for r in rec}
    nxt = {**{s: (k, None) for s, k in copy.items()},
           **{s: (k, (notes.get(s) or [None, None])[1]) for s, k in note_ids.items() if s in notes}}

    def end(k):
        seen, c = set(), None
        while k not in picked and k in nxt and k not in seen:
            seen.add(k)
            k, step_c = nxt[k]
            c = c if c is not None else step_c
        return k, c
    moved = {}
    for sid, k0 in list(copy.items()):
        k, c = end(k0)
        if k in picked and k != k0:
            if c is None:
                copy[sid] = k
            else:
                moved[sid] = [os.path.basename(by_id[k]["path"] or ""), c]
    for sid, k0 in note_ids.items():
        k, _c = end(k0)
        if sid in notes and k in picked and k != k0:
            notes[sid] = [os.path.basename(by_id[k]["path"] or ""), notes[sid][1]]
    for sid, det in moved.items():
        del copy[sid]
        notes[sid] = det
    if moved:
        why["one_note_per_c"] = notes
        stats["copy"] = stats.get("copy", 0) - len(moved)


def _both_liked(a, b) -> bool:
    """For _prune_near_dups and even._Spread: two sounds you like (a Keep, a 3, a 4 or a 3 that only teaches, or one you agreed to
    keep) are copies only when they're one recording, however alike they sound."""
    def liked(d):
        return not (_tie(d) > 0 or d.get("level") == "fine") and bool(
            d.get("pin") is True or d.get("level") == "good" or d.get("agreed") or d.get("heard") and _tie(d) < 0)
    return liked(a) and liked(b) and _same_recording(a["path"], b["path"]) is False


def _recordings_apart(a, b):
    """For _prune_near_dups: two candidates are copies only when the audio says so; CLAP's
    loose prefilter (INSTRUMENT_COPY_COS) also passes a multisample's notes and two chords of
    one pack. One that can't be read stays, as nothing confirms it's a copy."""
    return _same_recording(a["path"], b["path"]) is not True


def _copy_vectors(srcs):
    """{source path: (sample id, unit CLAP vector)} for these sources; {} without a database
    or an index."""
    from ...db.session import db_exists, session_scope
    want = set(srcs)
    if not want or not db_exists():
        return {}
    try:
        ids, emb = load_index()
    except (RuntimeError, OSError, ValueError):
        return {}
    row = {int(i): r for r, i in enumerate(ids)}
    out = {}
    with session_scope() as s:
        for sid, path in s.execute(select(Sample.id, Sample.path)):
            if path in want and int(sid) in row:
                v = np.asarray(emb[row[int(sid)]], dtype="float32")
                out[path] = (int(sid), v / (np.linalg.norm(v) + 1e-9))
    return out


def _cross_copy_pairs(members, vecs, cos=None):
    """[(i, j)] index pairs of members ((category, source) in two categories, two sources) that
    are one recording: CLAP cosine at least cos (CROSS_COPY_COS),
    then _same_recording. vecs is _copy_vectors' {source: (id, vector)}."""
    cos = CROSS_COPY_COS if cos is None else cos
    if cos >= 1.0:
        return []
    have = [k for k, (_c, src) in enumerate(members) if src in vecs]
    if len(have) < 2:
        return []
    V = np.stack([vecs[members[k][1]][1] for k in have]).astype("float32")
    pairs = []
    for i0 in range(0, len(have), 1024):
        S = V[i0:i0 + 1024] @ V.T
        for a, b in zip(*np.nonzero(S >= cos)):
            i, j = have[i0 + int(a)], have[int(b)]
            (ci, si), (cj, sj) = members[i], members[j]
            if i < j and ci != cj and si != sj and _same_recording(si, sj) is True:
                pairs.append((i, j))
    return pairs


def _copy_winner(group, pins=None, liked=frozenset(), sits=frozenset()):
    """Which (category, source) of one recording's copies stays: a Keep where it was rated,
    else a pick of the previous build (sits), else one in the category that claims it (an added one), else the file you rated 4 or 3 or agreed to keep (liked), else the one its own name gives it (_named_home: keys-named -> PIANO, stab- or
    chord-named -> STABS, acoustic -> ACOUSTIC), else the earliest category in play order."""
    from ..curate_config import CATEGORIES, CATEGORY_ORDER
    order = {c: i for i, c in enumerate(CATEGORY_ORDER)}
    key = lambda m: (order.get(m[0], 99), m[0], m[1])      # noqa: E731
    pinned = [m for m in group if pins and pins.get(m[1]) == m[0]]
    claimed = [m for m in group if CATEGORIES.get(m[0], {}).get("claims")]
    if pinned or not sits and claimed:
        return min(pinned or claimed, key=key)
    group = [m for m in group if m in sits] or group
    group = [m for m in group if m[1] in liked] or group
    cats = sorted({c for c, _ in group})
    named = [m for m in group if _named_home(m[1], cats) == m[0]]
    return min(named or group, key=key)


def _cross_copies(results, skip=(), pins=None):
    """({category: {source dropped: (category kept, source kept)}}, the vectors read): one
    recording that two categories picked under two names stays in one (_cross_copy_pairs,
    _copy_winner), and in any other where that file is rated Keep or is the previous build's pick. (Such a pick goes only
    when the Keep plays exactly what it does: that sound you want there.) skip: (category, source) pairs already on their way out."""
    from ..ratings import keepers
    liked = keepers()
    members = sorted({(c, e["src"]) for c, _s, es in results for e in es or []
                      if e.get("src") and (c, e["src"]) not in skip})
    if CROSS_COPY_COS >= 1.0 or len(members) < 2:
        return {}, {}
    vecs = _copy_vectors({src for _c, src in members})
    pairs = _cross_copy_pairs(members, vecs)
    parent = list(range(len(members)))

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    for i, j in pairs:
        parent[root(i)] = root(j)
    groups = defaultdict(list)
    for k in {k for p in pairs for k in p}:
        groups[root(k)].append(members[k])
    out, plays = {}, {(c, e["src"]): e.get("out_md5") for c, _s, es in results for e in es or [] if e.get("src")}
    for g in groups.values():
        sits = {m for m in g if m[1] in _previous_picks(m[0])}
        win = _copy_winner(g, pins, liked, sits)
        for c, src in g:
            if (c, src) != win and (pins or {}).get(src) != c and ((c, src) not in sits or win not in sits and plays[c, src] == plays[win]):
                out.setdefault(c, {})[src] = win
    return out, vecs


def _named_home(src, cats):
    """The category of cats a source's own name or pack gives it (keys-named -> PIANO, stab- or
    chord-named -> STABS, an acoustic instrument -> ACOUSTIC), or None."""
    fn = os.path.basename(src or "")
    rel = library_rel(src or "")
    for c, ok in (("PIANO", bool(KEYBOARD_NAME_RE.search(fn))),
                  ("STABS", stab_named(fn)),
                  ("ACOUSTIC", bool(ORCH_PACKS.search(pack_of(rel, src)) or acoustic_reserved(fn, (), rel)))):
        if ok and c in cats:
            return c
    return None
