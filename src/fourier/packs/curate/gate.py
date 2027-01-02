"""Selection: which candidates a category accepts.

_select_records runs every candidate through the gate's steps in order (_Gate: the file, its
rating or reservation, a 4 or override, its home or a guard, scope, instrument, CLAP, demo,
silence), makes its record (_mkrec), then settles the pool (_settle_pool), listens to it
(listen.py), caps it (_cap_pool) and readmits what the floor needs (_readmit_gated). The guards it applies are in guards.py.
"""
from __future__ import annotations

import copy
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..curate_config import taxonomy_view as _tax   # config/taxonomy.yaml + an overlay's added categories
from ..curate_config import (
    PACK_HOME, INSTRUMENT_ROOTS, FX_FOLDER_NOT, VOX_CHOIR_RE, VOX_CHOIR_SHARE, RETUNE_CATS,
    MONO_CATS, FOLD_ANYWAY_RE, WAVE_MAX_DUR, DUR_CAP, BPM_NAME_GUARD, PHRASES_CATEGORY,
    KEYBOARD_BANDS, KEYBOARD_NAME_RE, ROUTED_MAX_SHARE, CATEGORIES, INSTRUMENT_PACKS, INSTRUMENT_CAP,
    LOOP_DIR_ONESHOT_CATS, LOOP_DIR_ONESHOT_MAX_S, SCRATCH_HOME, DRUM_NAME_FROM,
    SOFT_LAYER_PEAK_DB, SOFT_LAYER_GAP_DB, FX_TRANSITION_FROM, KEY_NOISE_CATS, DEMO_PATH,
    DRIVEN_RE, NEVER_PICK, INST_ROUTED_PACKS, SAMPLE_CHAIN_PATH_RE, VENDOR_MAX_SHARE, BUDGETS,
    FAVORED_SOURCES, OVERRIDE_MAX_SHARE, INSTRUMENT_PACK_MAX_SHARE, ORCH_PACK_EXCLUDE)
from ..limits import DUR_CAP_SLACK_S   # (verify's too)
from ...places import library_rel
from ...metadata import resolve as _resolve   # which source each value the build uses came from
from .. import patches, why_log
from .. import vendors as _vendors
from ..naming import MELODIC_CATS
from ..rules import (
    has_any_tag, pack_of, is_nameable_vendor, as_list, canonical_of, is_wave,
    is_long_wavetable, is_fx_transition, wave_source, hat_seconds, acoustic_tagged,
    is_synth_tagged, is_organ_named, is_wind_named, orch_path, acoustic_reserved, is_chord,
    is_stab, stab_named, scratch_named, drum_named_in, drum_name_wins, drum_folder_wins,
    barred_from, key_noise_named, never_here, not_drum_loop, style_excluded, fx_folder_veto, fx_transition_shaped,
    is_ir, is_preview, name_reserved, is_loop_row, longest)
# the seconds of a file the librosa analysis reads (its onset rate is theirs)
from ...analysis.librosa_features import _MAX_DURATION_S as ANALYSIS_SECONDS

from . import prompts
from ..tempo import _bpm_named, _fold_keeps_beats, _fold_tempo, _mostly_silent, _stated_in_name
from .notes import _held, _name_root_pc, _pack_key2, _rating_rank, _retune_shift, _sibling_key, _stays, _tie
from .audio import _export_policy, _process_audio
from .fetch import _name_override_rule, _phrase_named
from .reach import _leans, _misfiled_index, _patch_leans, _rating_reach
from .guards import (
    _chain_guard_mode, _folder_note_rms, _is_mislabeled_loop, _is_sample_chain, _loop_guard_mode,
    _note_window, _quiet_release, _window_note)
from .homes import (
    KIT_CATS, _acoustic_name_label, _band_of, _has_drum_tag, _in_loop_folder, _is_phrase)
from .families import LEAN_WEIGHT, NEAR_DUP_COS, _by_rating, _spread_keep
from .folders import folder_kind
from .listen import _PHRASE, draw, listen, settle_bands, spoken
from .copies import _both_liked, _content_key, _grooves_apart, _prune_near_dups, _recordings_apart
from .sticky import _previous_families, _previous_picks, _round_share, _swept


# the instrument categories (PIANO, ACOUSTIC) skip that prune, since a multisample's notes sit
# above it; pairs above this are compared as audio (COPY_XCORR), and one recording under two
# names (a pack shipped twice) drops its copy. No copy comes back to fill a minimum.
INSTRUMENT_COPY_COS = 0.95


def _g(v, dv):
    return dv if v is None else v


def _quality(r):
    """A defect-avoidance score in [0, 1] from measured features: clipping, an
    audible DC offset, and near-silence pull it down. Used only to break near-ties
    in selection and to keep the better of two near-duplicates -- it never overrides
    CLAP spread."""
    q = 1.0
    if r.get("clip"):
        q -= 0.5
    dc = r.get("dc") or 0.0
    if dc > 0.02:
        q -= min(0.35, (dc - 0.02) * 12.0)
    rms = r.get("rms")
    if rms is not None and rms < 0.004:   # ~ -48 dBFS mean: near-silent / dropout
        q -= 0.35
    return max(0.0, q)


# ---------------------------------------------------------------------------
# WAVES: single-cycle waveforms / wavetable frames -- see curate_config WAVE_*
# ---------------------------------------------------------------------------
WAVES_CATEGORY = _tax.home("waves")


def _not_here_as_wave(r, rel, category, wave_hashes=None):
    """True if the row can't be in this category as far as waves go: a wave anywhere but
    WAVES, a non-wave in WAVES, or (outside WAVES) a byte-identical copy of a wave that
    sits outside a wave folder, which would put the same audio in two categories."""
    wave = is_wave(rel, r.duration_s)
    if category == WAVES_CATEGORY:
        return not wave
    return wave or bool(wave_hashes and r.file_hash and r.file_hash in wave_hashes)


def _cap_instrument_packs(rec, emb_n, pattern=INSTRUMENT_PACKS, cap=INSTRUMENT_CAP):
    """Cap acoustic/orchestral multisample libraries to `cap` CLAP-spread samples
    per pack (KMeans medoids), so chromatic multisamples don't flood a category."""
    from collections import defaultdict
    by_pack = defaultdict(list)
    for r in rec:
        by_pack[r["pack"]].append(r)
    out = []
    for pack, recs in by_pack.items():
        if pattern.search(pack) and len(recs) > cap:
            out.extend(recs[p] for p in sorted(_spread_cap(recs, emb_n, cap)))
        else:
            out.extend(recs)
    return out


def _spread_cap(recs, emb_n, cap, ties=False):
    """Positions of `cap` CLAP-spread records: the ones rated 2 last, each with the
    previous build's files first. ties: a near-tie goes by the 3s and 2s (LEAN_WEIGHT)."""
    def pick(ids, n):
        P = np.stack([emb_n[recs[p]["row"]] for p in ids])
        cost = (lambda q, centre: float(np.linalg.norm(P[q] - centre)) + LEAN_WEIGHT * _tie(recs[ids[q]])) if ties else None
        return [ids[q] for q in _spread_keep(P, n, [_stays(recs[p]) if ties else bool(recs[p].get("incumbent")) for p in ids], cost,
                                             must=[_held(recs[p]) for p in ids])]
    return _by_rating(list(range(len(recs))), cap, recs, pick)


def _even_rank(d):
    """Where a record comes in its category's even spread (even.py), last when it isn't in it."""
    return float("inf") if d.get("even") is None else d["even"]


def _cap_vendor_share(rec, emb_n, max_share, min_vendors=3, keep=0):
    """Cap ANY single vendor (source folder, e.g. Ableton or a third-party vendor) to at
    most max_share of the pool, so no one vendor's aesthetic dominates a category. At
    most one vendor can exceed 50%, so per-vendor targeting against the rest is exact
    at max_share=0.5. Deterministic subsample -- the final per-family medoid pass
    restores CLAP spread, so a fixed draw here is enough (and KMeans with k in
    the thousands would be infeasible). The draw is by name, so a vendor's other files keep
    their places when some come or go.

    A pool from fewer than `min_vendors` vendors isn't capped: one vendor's share of it is
    all of it, and two can't both stay under max_share, so the cap would only empty the
    category. And the cap never takes a pool below `keep` (the category's minimum): the
    best of what it removed (the previous build's files, then quality) come back up to it."""
    n = len(rec)
    groups = _by_vendor(rec)
    if n == 0 or len(groups) < min_vendors or all(len(g) <= max_share * n for g in groups.values()):
        return rec
    out = []
    for v, rs in groups.items():
        target = int(round(max_share / (1.0 - max_share) * (n - len(rs))))
        if len(rs) <= max(1, target):
            out.extend(rs)
        else:
            # the ones spread evenly first (even.py), then the previous build's, then the draw
            order = sorted(range(len(rs)), key=lambda q: (_rating_rank(rs[q]), _even_rank(rs[q]),
                                                          not rs[q].get("incumbent"), _tie(rs[q]),
                                                          draw(library_rel(rs[q].get("path") or "")), q))
            out.extend(rs[i] for i in sorted(order[:max(1, target)]))
    if len(out) < keep:
        return _keep_best(rec, out, keep)
    return out


def _keep_best(rec, kept, keep):
    """`kept` (a subset of rec) topped up to `keep` records with the best of the rest (the
    previous build's files first, then quality, then id), in rec's order."""
    have = {id(r) for r in kept}
    rest = sorted((r for r in rec if id(r) not in have),
                  key=lambda r: (_rating_rank(r), not r.get("incumbent"), -r["qual"], r["id"]))
    have |= {id(r) for r in rest[:keep - len(kept)]}
    return [r for r in rec if id(r) in have]


def _by_vendor(rec):
    g = defaultdict(list)
    for r in rec:
        g[r.get("vendor", "?")].append(r)
    return g


def _cap_group_spread(rec, emb_n, keyfn, cap):
    """Keep at most `cap` CLAP-spread records (KMeans medoids) per group key.
    Records whose key is None are never capped. Preserves input order."""
    groups = defaultdict(list)
    for j, r in enumerate(rec):
        k = keyfn(r)
        if k is not None:
            groups[k].append(j)
    drop = set()
    for idx in groups.values():
        if len(idx) <= cap:
            continue
        keep = {idx[p] for p in _spread_cap([rec[j] for j in idx], emb_n, cap)}
        drop.update(j for j in idx if j not in keep)
    return [r for j, r in enumerate(rec) if j not in drop]


def _row_override(r):
    """NAME_OVERRIDES rule for a candidate row. Overrides target single instrument
    sounds, so loops are exempt (a 'kalimba' drum loop is not a tine), and so are synth
    patches named for an instrument: a synth / drum-machine pack's (an FM "Marimba"
    patch) or one Ableton tags as a synth voice ("Synth Mallets")."""
    if is_loop_row(r) or is_synth_tagged(as_list(getattr(r, "ableton_tags", None))) \
            or ORCH_PACK_EXCLUDE.search(pack_of(getattr(r, "rel_path", None), getattr(r, "path", None) or "")):
        return None, None
    return _name_override_rule(r.filename or "")


_DUR_CAP_SLACK_S = DUR_CAP_SLACK_S   # an allowance over DUR_CAP (rounding, fades)


def _exported_seconds(path, category):
    """How long a file comes out of the export DSP for `category` (its trims), in seconds;
    the source's length when it can't be read."""
    import soundfile as sf
    from ..curate_config import CATEGORIES as _CATS
    cfg = _CATS[category]
    from ...guards import ensure_local
    ensure_local([path])                 # a cloud-only file is downloaded before it's read
    try:
        data, sr = sf.read(path, always_2d=False)
    except Exception:
        try:
            return sf.info(path).duration
        except Exception:
            return 0.0
    norm_mode, (trim_lead, trim_tail) = _export_policy(cfg["kind"])
    y = _process_audio(np.asarray(data, dtype="float64"), sr, cfg["kind"], trim_lead, trim_tail,
                       norm_mode, lead_floor_db=cfg.get("trim_lead_db"), mono=category in MONO_CATS)
    return len(y) / sr


def _kit_source_pins(rec, category):
    """Pin one file a kit role (two toms, two percs) from each acoustic kit pack
    (sets.KIT_ACOUSTIC_PACKS) into this category, so the kit can be built from the curated files.
    Chosen as sets._kits chooses: files whose names say the role, spread by name."""
    from ..sets import KIT_ACOUSTIC_PACKS, KIT_PER_ROLE, _role, _slot_candidates, _spread_pick
    by = defaultdict(list)
    for j, d in enumerate(rec):
        pk = _pack_key2(d["path"])
        r = _role(category, d) if KIT_ACOUSTIC_PACKS.search(pk) else None
        if r:
            by[(pk, r)].append(j)
    n = 0
    for (pk, r), js in sorted(by.items()):
        k = KIT_PER_ROLE.get(r, 1) - sum(1 for j in js if rec[j].get("pin"))
        if k <= 0:
            continue
        c = _slot_candidates(r, [(category, dict(src=rec[j]["path"], j=j)) for j in js
                                 if not rec[j].get("pin")])
        c = sorted(c, key=lambda ce: (os.path.basename(ce[1]["src"]).lower(), ce[1]["src"]))
        for ce in _spread_pick(c, k):
            rec[ce[1]["j"]]["pin"] = "kit"   # a selection pin only; export gates still apply
            n += 1
    return n


def _program_kits(paths):
    """[(pack, mpc.ProgramKit)]: the program kit of each acoustic kit pack among these
    library paths (sets.KIT_ACOUSTIC_PACKS), in pack order."""
    from ..mpc import pack_folder, pack_kit
    from ..sets import KIT_ACOUSTIC_PACKS
    packs: dict = {}
    for p in paths:
        pk = _pack_key2(p)
        if pk not in packs and KIT_ACOUSTIC_PACKS.search(pk):
            packs[pk] = pack_folder(p)
    out = []
    for pk, folder in sorted(packs.items()):
        kit = pack_kit(folder) if folder else None
        if kit is not None:
            out.append((pk, kit))
    return out


def _program_file_keys(rows):
    """(path keys, content hashes) of the category's rows' program kits' hits and takes: a row
    is one of their files by its path, or by its audio (a byte copy in another folder)."""
    from ..mpc import content_hash, path_key
    rows = list(rows)
    row_hash = {path_key(r.path): r.file_hash for r in rows if r.path and getattr(r, "file_hash", None)}
    paths, hashes = set(), set()
    for _pk, kit in _program_kits([r.path for r in rows if r.path]):
        for f in [h for hs in kit.hits.values() for h in hs] + [t for ts in kit.takes.values() for t in ts]:
            k = path_key(f)
            paths.add(k)
            h = row_hash.get(k) or content_hash(f)
            if h:
                hashes.add(h)
    return paths, hashes


def _program_kit_files(rec, category, rows=()):
    """Each acoustic kit pack's MPC program kit (mpc.pack_kit), as its files in this pool:
    a hit gets `program` (the program's library path), `program_role` (its role there) and
    `kit_takes` (its recorded takes' paths in the pool); a take of a hit in this pool gets
    `kit_take` (the hit's path in the pool). A program's file is found in the pool by its path,
    else by its audio: the pool's file with its content hash (a byte copy in another folder,
    which took its place as a twin). The packs are the acoustic ones among the pool's and the
    category's rows (`rows`, whose hashes these are). No pin: the pool treats them as it would
    without the program, and the ones it leaves out ride on top of their family
    (category._seat_kit_files). Returns them, in the pool's order."""
    from ..mpc import content_hash, path_key
    rows = list(rows)
    row_hash = {path_key(r.path): r.file_hash for r in rows if r.path and getattr(r, "file_hash", None)}
    hash_of = {r.id: r.file_hash for r in rows if getattr(r, "file_hash", None)}
    by_path = {path_key(d["path"]): d for d in rec}
    by_hash: dict = {}
    for d in rec:
        if hash_of.get(d.get("id")):
            by_hash.setdefault(hash_of[d["id"]], d)

    kits = _program_kits([d["path"] for d in rec] + [r.path for r in rows if r.path])
    # every program's own files by path first, then by their audio what's left, so a byte
    # copy never takes another program's own file
    got: dict = {}
    claimed: set = set()
    for by_audio in (False, True):
        for pk, kit in kits:
            files = [h for hs in kit.hits.values() for h in hs] + [t for ts in kit.takes.values() for t in ts]
            for f in files:
                if (pk, f) in got:
                    continue
                d = by_path.get(path_key(f))
                if by_audio and d is None:
                    h = row_hash.get(path_key(f)) or content_hash(f)
                    d = by_hash.get(h) if h else None
                elif by_audio:
                    d = None                     # (its own file was taken by path already)
                if d is not None and id(d) not in claimed:
                    got[(pk, f)] = d
                    claimed.add(id(d))
    for pk, kit in kits:
        hits = {}
        for r, hs in kit.hits.items():
            for h in hs:
                d = got.get((pk, h))
                if d is not None:
                    d["program"], d["program_role"], d["kit_takes"] = f"{pk}/{kit.rel}", r, []
                    hits[h] = d
        for h, ts in kit.takes.items():
            for t in ts if h in hits else ():
                d = got.get((pk, t))
                if d is not None:
                    d["kit_take"] = hits[h]["path"]
                    hits[h]["kit_takes"].append(d["path"])
    return [d for d in rec if "program" in d or "kit_take" in d]


def _restore_pins(rec, pinned):
    """Re-add pinned records that a cap or dedup pass removed (a 4 is a human call)."""
    have = {d["id"] for d in rec}
    return rec + [d for d in pinned if d["id"] not in have]


def _mkrec(r, pack, rel, category, support, id2row):
    # the root note, tempo and their sources come from the resolver (metadata/resolve.py):
    # Sononym's base note when sure
    tune = _resolve.root(r).value
    if CATEGORIES.get(category, {}).get("kind") == "loop":
        _bpm, _bsrc = _resolve.loop_tempo(r, by_length=bool(CATEGORIES[category].get("require_tempo")))
        _bpm = _bpm.value
        _fold = _fold_tempo(_bpm, CATEGORIES[category].get("tempo_fold"))
        _nf = CATEGORIES[category].get("no_fold")
        if _nf and _bpm and _fold and _fold > _bpm and _nf.search(rel) and not FOLD_ANYWAY_RE.search(rel):
            _fold = _bpm                  # a slow groove from a non-breakbeat style stays slow
        stated = _bsrc in ("folder", "rex") or (_bsrc == "name" and _stated_in_name(rel, _bpm))
        if _bpm and _fold and _fold != _bpm and (stated or (_bsrc == "name" and not (
                _fold > _bpm and FOLD_ANYWAY_RE.search(rel)))):
            # a tempo the file, its folder or its REX2 file states is where the loop goes: folding only
            # bounds a detected tempo's half or double misread. A "182bpm" dnb loop isn't
            # halved to 91, and an "83bpm" break isn't doubled to 166, whatever its path says.
            # A bare number ("_087", maybe a take) keeps the old rule: it doubles only on a
            # jungle / dnb / breaks path (86 -> 172)
            _fold = _bpm
        if not _fold_keeps_beats(r.duration_s, _bpm, _fold):
            _fold = _bpm                  # halving an odd beat count leaves half a beat over
    else:
        _fold = None
        _bpm, _bsrc = _resolve.oneshot_tempo(r).value, None
    d = dict(
        id=r.id, path=r.path, fhash=r.file_hash, pack=pack, fmt=(r.file_format or "").lower(),
        clip=int(_clipped(r, category)),
        br=_g(r.brightness, .5), atk=_g(r.attack_time_ms, 20.), dec=_g(r.decay_time_ms, 350.),
        sub=_g(r.sub_weight, 0.), noi=_g(r.noisiness, .3), har=_g(r.harmonicity, .7),
        cr=_g(r.crest_factor, 4.3), tune=tune, dur=r.duration_s,
        own_root=getattr(r, "own_root_midi", None),      # pYIN's root (Fourier's own analysis)
        dc=_g(r.dc_offset_ratio, 0.), rms=r.rms_mean, flat=_g(r.spectral_flatness_mean, .5),
        bpm=_bpm, bpm_src=_bsrc, bpm_fold=_fold,
        is_ab=any(rel.startswith(f"{root}/") for root in INSTRUMENT_ROOTS),
        vendor=_vendors.vendor_of(rel),
        sup=(support.get((r.id, category), 1) if support else 1),
        ab=as_list(r.ableton_tags),
        labels=sorted(canonical_of(r)),
        fav=int((category in MELODIC_CATS or category == "PHRASES") and bool(FAVORED_SOURCES.search(r.path or ""))),
        row=id2row[r.id],
    )
    if category in RETUNE_CATS:
        d["name_pc"] = _name_root_pc(r.filename)
        d["retune"], d["root_src"] = _retune_shift(category, r.filename, tune)
    if is_loop_row(r):
        d["loop_row"] = True        # exempt from name overrides (_row_override); recorded for why
        d["loop_first"] = (as_list(getattr(r, "classes", None)) or [""])[0] == "Loop"
    _cfg = CATEGORIES.get(category, {})
    if _cfg.get("kind") == "waves":
        d["wave_src"] = wave_source(rel)
    if _cfg.get("band"):
        # a hat's band goes by how long it sounds, not by the silence its file carries after it
        _bd = hat_seconds(r.duration_s, getattr(r, "attack_time_ms", None), getattr(r, "decay_time_ms", None)) \
            if _cfg["band"] == "hat" else r.duration_s
        d["band"] = _band_of(_cfg["band"], r.filename, _bd, getattr(r, "sample_rate", None),
                             as_list(getattr(r, "categories", None)), as_list(r.ableton_tags),
                             getattr(r, "chroma_concentration", None), getattr(r, "harmonicity", None),
                             _cfg.get("min_chroma", 1.6), pack=pack, rel=rel)
        if _cfg["band"] == "keys":      # the band it takes when its own is too small for a folder
            d["band_else"] = _band_of("chord", r.filename, chroma=getattr(r, "chroma_concentration", None),
                                      harmonicity=getattr(r, "harmonicity", None),
                                      min_chroma=_cfg.get("min_chroma", 1.6))
    if CATEGORIES.get(category, {}).get("name_any") and not is_synth_tagged(d["ab"]):
        # the name's instrument word (plucked, tuned percussion, wind, string) names a
        # folder ahead of Ableton's catch-all tags (acoustic_label)
        d["plk"] = _acoustic_name_label(r.filename)

    d["qual"] = _quality(d)
    return d


def _after_gate(r, cfg):
    """A gated category's checks after its CLAP gate: (reason, detail) for the first that
    fails, None when all pass: "too_harmonic" ([harmonicity, har_max]), "tempo_range" ([lo,
    hi, tempo]) or "no_tempo" (no whole-bar tempo)."""
    _h = _g(r.harmonicity, .7)
    if cfg.get("har_max") is not None and _h > cfg["har_max"]:
        return "too_harmonic", [round(float(_h), 3), cfg["har_max"]]
    _t = _resolve.loop_tempo(r, by_length=bool(cfg.get("require_tempo")))[0].value
    if cfg.get("bpm_min") and _t and not (cfg["bpm_min"] <= _t <= cfg["bpm_max"]):
        return "tempo_range", [cfg["bpm_min"], cfg["bpm_max"], _t]
    if cfg.get("require_tempo") and not _t:
        return "no_tempo", None              # no whole-bar tempo: can't sync
    return None


# the checks after a CLAP gate whose failures the minimum floor may readmit (_readmit_gated):
# harmonicity, a measurement that reads some real drum loops as tonal. Never a loop with no
# whole-bar tempo (it can't sync) or outside the tempo range.
_READMIT_AFTER_GATE = ("too_harmonic",)


def _clap_sane(sb, sa) -> bool:
    """A CLAP-gated candidate the floor may readmit: it scores at least 0 for the category's
    prompts and more than for its anti-prompts (it fails only the gate's minimum). One that
    sounds more like the anti-prompts (a drum loop's score for PHRASES) never comes back."""
    return sb >= 0.0 and sb > sa


def _gate_belongs(r, cfg) -> bool:
    """A loop category's gated candidate that its own name or folder (names.shape_labels)
    or its audio (names.audio_class) calls a loop: one the floor may readmit."""
    from ...metadata.names import audio_class, shape_labels
    if cfg["kind"] != "loop":
        return False
    return ("class.loop" in shape_labels(r.rel_path or r.path or "")
            or audio_class(r.duration_s, getattr(r, "n_events", None),
                           getattr(r, "onset_rate_hz", None)) == "class.loop")


class _Seen(dict):
    """The byte hashes a category's selection has taken: {file hash: the sample id that took
    it}, so a byte-identical copy met later names the file it repeats (_twin)."""

    def add(self, h, sid=None):
        self.setdefault(h, sid)


def _twin(r, seen_hash, stats, out) -> None:
    """A byte-identical copy of a file the category already took: counted with the twins and
    recorded for `fourier why` (the why log's "twins", the id of the file it repeats)."""
    stats["twins"] += 1
    out(r, "twins", seen_hash.get(r.file_hash))     # (None: a base release's file took it)


def _readmit_gated(rec, held, floor, category, support, id2row, seen_hash, seen_ck, fm, stats,
                   why, gate):
    """The gates' floor: a category its CLAP gate (or a check after it, _READMIT_AFTER_GATE)
    would leave below its minimum (TooFewSamples, so a library with enough of these sounds
    never gets here) takes back its best-scoring gated loops (score less anti score), up to
    the minimum, deduplicated as the rest. Each failed one gate only (held only when it
    passes every other check, _after_gate), and a CLAP-gated one sounds more like the
    category than its anti-prompts (_clap_sane)."""
    for _m, r, pack, rel, reason in sorted(held, key=lambda x: (-x[0], x[1].id)):
        if len(rec) >= floor:
            break
        if r.file_hash and r.file_hash in seen_hash:
            continue
        if _mostly_silent(r, CATEGORIES.get(category, {})):
            continue                     # never back past the silence check either
        ck = _content_key(pack, r.filename, r.duration_s)
        if ck in seen_ck:
            continue
        seen_ck.add(ck)
        if r.file_hash:
            seen_hash.add(r.file_hash, r.id)
        if is_nameable_vendor(r.rel_path, r.path):
            fm.add(pack)
        rec.append(_mkrec(r, pack, rel, category, support, id2row))
        stats[reason] -= 1
        _key = "clap_readmitted" if reason == "gated_out" else f"{reason}_readmitted"
        stats[_key] = stats.get(_key, 0) + 1
        if why is not None:
            got = why.get(reason, {}).pop(r.id, None)
            if reason != "gated_out":       # for `fourier why`: what it was readmitted past
                why.setdefault(why_log.READMITTED, {})[r.id] = [reason, got]
        if gate is not None and r.id in gate and reason == "gated_out":
            gate[r.id] = gate[r.id][:2] + [1]


@dataclass
class _Gate:
    """What _select_records' steps share: the category's settings, its gates' anchors and the
    ratings (set once by _gate_setup), and the pool so far (rec, the copies seen, the loops
    held for the floor, stats)."""
    # the inputs (_select_records' arguments, passed in this order)
    rows: list                  # the candidate rows (4s here first, once _gate_setup sorts them)
    cfg: dict                   # CATEGORIES[category]
    emb_n: Any                  # unit CLAP embeddings, one row per indexed sample
    id2row: dict                # sample id -> its row in emb_n
    homes: Any                  # sample id -> home category (compute_homes), or None
    support: Any
    category: Any
    routed_ids: Any             # ids routed in from another classifier bucket (capped share)
    wave_hashes: Any
    mirrors: Any                # paths of copies in a mirror folder
    floor: int                  # the category's minimum
    why: dict | None            # {reason: {sample id: detail}}, filled as rows are left out
    gate_scores: dict | None    # the `gate` argument: {sample id: [score, anti score, ...]}
    prev: set | None            # the previous build's sources here
    ear: Any                    # the library's Ear (ear.py), or None
    places: Any = None          # how many files the category will take, or None
    # set by _gate_setup
    noise: Any = None           # the category's noise-name regex
    stats: Any = None           # {stat key: count}, returned to build_taxonomy
    use_home: bool = False      # the home filter applies (oneshot or loop, with homes)
    nmin: Any = None            # the note window (MIDI), or None
    nmax: Any = None
    guard_mode: Any = None      # the mislabeled-loop guard's mode
    chain_mode: Any = None      # the sample-chain guard's mode
    gated: bool = False         # a CLAP-gated category (it has anti prompts)
    break_anchor: Any = None    # ...its prompts' unit mean
    anti_anchor: Any = None     # ...and its anti prompts'
    excl: bool = False          # the category has exclude_phrases
    ex_anchor: Any = None       # ...their unit mean
    ex_anti: Any = None         # ...and their anti prompts'
    clsrc: bool = False         # CLAP may place a file with the instrument (clap_source)
    pia_anchor: Any = None      # ...the instrument prompts' unit mean
    pia_anti: Any = None        # ...and its clap_anti prompts'
    pins: Any = None            # path -> the category a 4 pins it to
    reach: Any = None           # where each rating reaches (identity.Reach)
    misfiled: Any = None        # rated and detected Misfileds (_misfiled_index)
    lean: Any = None            # how the 3s and 2s reach a file (_leans)
    filed: Any = None           # path -> the category you said it's filed right in
    prev_here: Any = None       # the previous build's files in this category
    liked_here: Any = frozenset()       # ...the ones you rated 4 or 3 or agreed to keep
    phrases_on: bool = False    # PHRASES is a category
    note_rms: Any = None        # folder -> its notes' median RMS (_quiet_release)
    soft: bool = False          # the soft-layer rule applies
    set_peak: Any = None        # multisample set -> its loudest peak (dBFS)
    # the pool so far
    rec: Any = None             # the admitted candidates (_mkrec dicts)
    seen_hash: Any = None       # byte hashes admitted (_Seen)
    seen_ck: Any = None         # content keys admitted (pack, stem, duration)
    same: Any = None            # a file of a sound you rated -> every file with exactly its audio, and
    seen_same: Any = None       # ...{path: id} of those admitted
    fm: Any = None              # nameable vendors' packs in the pool (may name a folder)
    held: Any = None            # loops only the CLAP gate kept out, for the floor
    agreed: Any = None          # paths you agreed to keep and haven't rated low since (_agreed_here)
    unpicked: Any = None        # the files on your list of those not to pick (NEVER_PICK): path, fhash, dur
    # set by _settle_pool
    pinned: Any = None          # the pool's 4s, restored after the caps
    kit_files: Any = None       # MPC program kit files in the pool (_program_kit_files)
    kit_keys: Any = None        # (path keys, hashes) of the rows' program kit files
    kit_long: Any = None        # program kit files the length cap alone left out (records)
    spare: Any = ()             # in an improvement round, what the vendor cap left out (rounds.py)
    heard: Any = ()             # ...and every drum hit the ear gives the category, sure enough to pick or not
    lift_cap: bool = False      # a probe of one (_kit_file_too_long): the length cap is lifted

    def is_right(self, r) -> bool:
        """Whether you said r is filed right here. No check of what kind of sound it is can refuse it then; one of its quality,
        length or notes still can."""
        return bool(self.filed) and self.category is not None and self.filed.get(r.path) == self.category

    def out(self, r, reason, detail=None):
        if self.why is not None:
            self.why.setdefault(reason, {})[r.id] = detail

    def out_prev(self, r, reason, detail=None):
        if self.prev and r.path in self.prev:
            self.out(r, reason, detail)

    def gone(self, before, after, reason, detail=None):
        """What is left when a share rule takes `after` of `before`: those, and the previous build's picks."""
        if reason not in _swept(self.category) and any(d.get("incumbent") for d in before):
            took = {d["id"] for d in after}
            after = [d for d in before if d["id"] in took or d.get("incumbent")]
        if self.why is not None:
            kept = {d["id"] for d in after}
            for d in before:
                if d["id"] not in kept:
                    self.why.setdefault(reason, {})[d["id"]] = detail(d) if callable(detail) else detail
        return after


def _select_records(rows, cfg, emb_n, id2row, homes=None, support=None, category=None,
                    routed_ids=None, wave_hashes=None, mirrors=None, floor=0, why=None, gate=None, prev=None, ear=None,
                    places=None):
    """Home filter, noise filter, byte-hash + content-twin dedup, CLAP gates,
    acoustic near-duplicate prune.

    When `homes` is provided (the two-classifier resolution), oneshot/loop
    candidates not homed to `category` are dropped; without it, behaviour is the
    pre-union single-classifier selection. `floor`, the category's minimum: the vendor cap
    and the near-duplicate prune never take the pool below it, and when the CLAP gate alone
    would leave it below (TooFewSamples), the best-scoring gated loops are readmitted up to
    it (_readmit_gated). `why`, a dict, gets the reason each of this
    category's candidates was left out: {reason: {sample id: detail}}, and under
    why_log.ADMITTED the 4 or name override that took one in. `gate`, a dict, gets
    each CLAP-gated candidate's scores: {sample id: [score, anti score(, 1 if readmitted)]}.
    `prev`: the previous build's sources here (paths as they are now); a row that only
    routing or the category's own scope keeps out (homed_elsewhere, not_instrument, ...) is
    recorded in `why` for these only, which is what a build's changelog explains (`fourier
    why` reads the routes the build recorded for the rest), so the why log stays small.
    `ear`: what the library's own names taught it to hear (ear.py), for the listening step.
    `places`: how many files the category will take, so that its drum hits can be spread over the sounds it
    has (even.py); None (a scaled build, whose budget follows its pool) spreads nothing.

    Each row passes the steps below in order, and the first that leaves it out says why."""
    g = _Gate(rows, cfg, emb_n, id2row, homes, support, category, routed_ids, wave_hashes,
              mirrors, floor, why, gate, prev, ear, places)
    _gate_setup(g)
    for r in g.rows:
        if _out_as_file(g, r) or _out_by_rating_or_reservation(g, r):
            continue
        if _homed_by_rating_or_override(g, r):
            continue
        if _out_by_home_or_guard(g, r):
            continue
        rel = r.rel_path or (r.path or "")
        if _out_as_demo(g, r, rel):
            continue
        pack = pack_of(r.rel_path, r.path)
        if _out_of_scope(g, r, rel, pack) or _out_of_instrument(g, r, rel, pack):
            continue
        g.stats["total"] += 1
        if _out_by_clap(g, r, rel, pack) or _out_as_silent(g, r):
            continue
        if _copy_of_seen(g, r, pack):
            continue
        g.rec.append(_mkrec(r, pack, rel, category, support, id2row))
    _settle_pool(g)
    listen(g)
    _cap_pool(g)
    rec = _restore_pins(g.rec, g.pinned)
    # a program kit's files the pool left out come back last, as riders (category._seat_kit_files)
    held = {d["id"] for d in rec}
    for d in g.kit_files or ():
        if d["id"] not in held:
            d["rider"] = True
            rec.append(d)
            held.add(d["id"])
    spare = {d["id"] for d in g.spare}
    for d in {d["id"]: d for d in (*g.spare, *g.heard)}.values():
        if d["id"] not in held:
            d["spare"] = d["id"] in spare           # (False: it's only there to be near, and can't come in)
            rec.append(d)
    if cfg.get("band_whole"):
        settle_bands(rec, cfg["band_whole"])
    if why is not None:            # a restored 4 isn't out
        for d in g.pinned:
            for reason, got in why.items():
                if reason != why_log.ADMITTED:
                    got.pop(d["id"], None)
    return rec, g.fm, g.stats


def _gate_setup(g: _Gate) -> None:
    """Sets the category's gates (note window, loop and chain guards, the CLAP anchors), reads
    the ratings, and puts this category's 4s first."""
    cfg, category, rows = g.cfg, g.category, g.rows
    g.noise = re.compile(cfg["noise"], re.I)
    g.stats = dict(twins=0, gated_out=0, total=0, near_dup=0, note_gated=0, loop_gated=0,
                   nondrum_gated=0)
    g.use_home = cfg["kind"] in ("oneshot", "loop") and g.homes is not None
    # the program kits' files, known before any gate runs (_kit_file_too_long)
    g.kit_keys = _program_file_keys(rows) if category in KIT_CATS else (set(), set())
    g.kit_long = []
    g.nmin, g.nmax = _note_window(category, cfg)
    g.guard_mode = _loop_guard_mode(category, cfg)
    g.chain_mode = _chain_guard_mode(category, cfg)

    g.gated = bool(cfg.get("anti"))
    if g.gated:
        Tb = np.stack([prompts.embed_text(p) for p in cfg["phrases"]])
        Ta = np.stack([prompts.embed_text(p) for p in cfg["anti"]])
        break_anchor = Tb.mean(0); break_anchor /= np.linalg.norm(break_anchor) + 1e-9
        anti_anchor = Ta.mean(0); anti_anchor /= np.linalg.norm(anti_anchor) + 1e-9
        g.break_anchor, g.anti_anchor = break_anchor, anti_anchor

    g.excl = bool(cfg.get("exclude_phrases"))
    if g.excl:
        Te = np.stack([prompts.embed_text(p) for p in cfg["exclude_phrases"]])
        Tx = np.stack([prompts.embed_text(p) for p in cfg["exclude_anti"]])
        ex_anchor = Te.mean(0); ex_anchor /= np.linalg.norm(ex_anchor) + 1e-9
        ex_anti = Tx.mean(0); ex_anti /= np.linalg.norm(ex_anti) + 1e-9
        g.ex_anchor, g.ex_anti = ex_anchor, ex_anti

    g.clsrc = bool(cfg.get("clap_source"))
    if g.clsrc:
        Tp = np.stack([prompts.embed_text(p) for p in cfg["phrases"]])
        Tpa = np.stack([prompts.embed_text(p) for p in cfg["clap_anti"]])
        pia_anchor = Tp.mean(0); pia_anchor /= np.linalg.norm(pia_anchor) + 1e-9
        pia_anti = Tpa.mean(0); pia_anti /= np.linalg.norm(pia_anti) + 1e-9
        g.pia_anchor, g.pia_anti = pia_anchor, pia_anti

    from ..ratings import agreed, filed, pinned, keepers, misfiled_map, one_sounds
    pins = g.pins = pinned()
    g.agreed = agreed() & keepers()
    # a rating reaches its file's byte copies and editions (and a set-wide one its set); a
    # dropped note's slot never refills from its own set (identity.Reach)
    g.reach = _rating_reach()
    g.lean = _leans()
    g.misfiled = _misfiled_index(misfiled_map(), g.emb_n, g.id2row)
    g.misfiled.filed = g.filed = filed()
    g.prev_here = _previous_picks(category) if category else set()
    g.liked_here = g.prev_here & keepers()
    g.rec, g.seen_hash, g.seen_ck, g.fm, g.unpicked = [], _Seen(), set(), set(), []
    g.same, g.seen_same = one_sounds(), {}
    g.held = []                  # (score margin, row, pack, rel): gated by CLAP alone (the floor)
    g.phrases_on = PHRASES_CATEGORY in CATEGORIES
    # 4s pinned here go first, so an unpinned byte-identical or content twin can't
    # claim the dedup slot and knock the pinned file out (stable: order otherwise kept); then the
    # previous build's picks, so a new pack's copy of one is the copy
    if category:
        rows = g.rows = sorted(rows, key=lambda r: (pins.get(r.path) != category, r.path not in g.prev_here))
    # each folder's median level of its notes (no release word), for the release-take rule
    g.note_rms = _folder_note_rms(rows) if category in KEY_NOISE_CATS else {}
    # the loudest source peak of each multisample set, for the soft-layer rule
    g.soft = cfg["kind"] in ("oneshot", "gated", "instrument")
    set_peak = g.set_peak = {}
    if g.soft:
        for r in rows:
            pk = getattr(r, "peak_db", None)
            k = _sibling_key(r.path) if pk is not None else None
            if k is not None and pk > set_peak.get(k, -1e9):
                set_peak[k] = pk


def _clipped(r, category) -> bool:
    """Whether clipping counts against a file: many breaks are driven on purpose, and some packs are (DRIVEN_RE)."""
    return bool(r.is_clipped) and category != "DRUMLOOPS" and not DRIVEN_RE.search(r.rel_path or library_rel(r.path or ""))


def _out_as_file(g: _Gate, r) -> bool:
    """Leaves out a file that is no sample to play here: noise by name, a mirror copy, off
    style, a soft layer, an impulse response, a preview, a long wavetable, clipped or too long."""
    cfg, category, pins, stats, prev = g.cfg, g.category, g.pins, g.stats, g.prev
    _out, _out_prev = g.out, g.out_prev
    if r.id not in g.id2row or not r.path or (g.noise.search(r.filename or "")
                                              and pins.get(r.path) != category and not g.is_right(r)):
        if r.id not in g.id2row:
            _out_prev(r, "not_analyzed")
        elif not g.use_home or g.homes.get(r.id) == category:
            _out(r, "noise_named")       # (a file homed elsewhere has its reason there)
        else:
            _out_prev(r, "noise_named")
        return True
    if g.mirrors and r.path in g.mirrors:
        stats["mirror_copies"] = stats.get("mirror_copies", 0) + 1
        _out(r, "mirror_copies")
        return True                      # a copy in a mirror folder
    _sx = style_excluded(r.rel_path or r.path, cfg["path_exclude"]) if cfg.get("path_exclude") else None
    if _sx:
        stats["style_excluded"] = stats.get("style_excluded", 0) + 1
        _out(r, "style_excluded", _sx)
        return True
    _pk = getattr(r, "peak_db", None)
    if g.soft and _pk is not None and _pk < SOFT_LAYER_PEAK_DB and pins.get(r.path) != category:
        _k = _sibling_key(r.path)
        if _k is not None and g.set_peak.get(_k, -1e9) >= max(SOFT_LAYER_PEAK_DB, _pk + SOFT_LAYER_GAP_DB):
            stats["soft_layers"] = stats.get("soft_layers", 0) + 1
            _out(r, "soft_layers", round(float(_pk), 1))
            return True                  # too quiet to normalize, and a louder take exists
    if is_ir(r.rel_path, r.path):
        stats["impulse_responses"] = stats.get("impulse_responses", 0) + 1
        _out(r, "ir_preview", "impulse response")
        return True                      # a reverb impulse response: never a sample to play
    if is_preview(r.rel_path, r.path):
        stats["previews"] = stats.get("previews", 0) + 1
        _out(r, "ir_preview", "preview")
        return True                      # a preset / kit preview render: a demo, not a sample
    if is_long_wavetable(r.rel_path or library_rel(r.path or ""), r.duration_s):
        stats["long_wavetables"] = stats.get("long_wavetables", 0) + 1
        _out(r, "long_wavetable", [round(float(r.duration_s), 2), WAVE_MAX_DUR])
        return True                      # a wavetable for a wavetable synth: never a sample to play
    # hygiene: drop clipped samples and corrupt multi-minute files (said in the why log of
    # the category the file is homed in, and of one the previous build had it in). A 4
    # in this category wins over the clipping flag: you listened to it there (a file
    # clipped and then normalized, which the flat-top rule now flags, may sound as meant). A
    # drum loop is often driven into clipping on purpose: that alone never leaves one out
    _longest = longest(category)
    _clip = _clipped(r, category)
    _kept_clipped = _clip and not (r.duration_s and r.duration_s > _longest) \
        and pins.get(r.path) == category
    if _kept_clipped:
        stats["kept_clipped"] = stats.get("kept_clipped", 0) + 1
    elif _clip or (r.duration_s and r.duration_s > _longest):
        if not g.use_home or g.homes.get(r.id) == category or (prev and r.path in prev):
            _out(r, "hygiene", "clipped" if _clip else "over 60 s")
        return True
    return False


def _kept_out(g: _Gate, r, category) -> bool:
    """Whether r can't live in category, whatever its name says: rated Misfiled there, barred by a rule
    (NEVER_IN), or its name reserved to another. Routing asks the same (homes._Route.kept_out)."""
    return name_reserved(r.filename or "") not in (None, category) \
        or category in g.misfiled.categories(r.path, file_hash=r.file_hash, dur=r.duration_s) \
        or category in barred_from(r.rel_path or library_rel(r.path), as_list(getattr(r, "ableton_tags", None)))


def _out_by_rating_or_reservation(g: _Gate, r) -> bool:
    """Leaves out a 1 (or its copy, or its set's refill), a file rated Misfiled here, a
    file whose name reserves it to another category, and a phrase outside PHRASES (or a
    non-phrase in it)."""
    category, pins, stats, misfiled, reach = g.category, g.pins, g.stats, g.misfiled, g.reach
    _out, _out_prev = g.out, g.out_prev
    if r.path in g.reach.ones:
        stats["dropped"] = stats.get("dropped", 0) + 1
        _out(r, "rated_drop")
        return True                      # a 1: out of every category
    _dsrc = reach.dropped(r.path, r.file_hash, r.duration_s) if pins.get(r.path) != category else None
    if _dsrc:
        stats["dropped"] = stats.get("dropped", 0) + 1
        _out(r, "rated_drop", os.path.basename(_dsrc))
        return True                      # a copy or edition of a 1, or in a set-wide 1's set
    if g.prev_here and r.path not in g.prev_here and pins.get(r.path) != category:
        _dsrc = reach.refill_of(r.path, category)
        if _dsrc:
            stats["drop_set_refills"] = stats.get("drop_set_refills", 0) + 1
            _out(r, "drop_set_refill", os.path.basename(_dsrc))
            return True                  # would refill a dropped note's slot from its own set
    _at = g.filed.get(r.path)
    if category and _at not in (None, category):
        _out_prev(r, "homed_elsewhere", _at)
        return True                      # you said it's filed right in another category
    # rated Misfiled here (itself or a sibling, by you or the detector): never back in
    # this folder. A 4 on the file itself wins over a sibling's rating.
    if category and pins.get(r.path) != category \
            and category in misfiled.categories(r.path, file_hash=r.file_hash, dur=r.duration_s):
        stats["misfiled_out"] = stats.get("misfiled_out", 0) + 1
        _out(r, "rated_misfiled", misfiled.rated_by(r.path, category, r.file_hash, r.duration_s))
        return True
    _rv = name_reserved(r.filename or "")
    if category and _rv and _rv != category and pins.get(r.path) != category and not g.is_right(r):
        _out_prev(r, "homed_elsewhere", _rv)
        return True                      # reserved to another category by name
    _cl = g.homes.get(r.id) if g.homes else None
    if category and _cl != category and CATEGORIES.get(_cl, {}).get("claims") and pins.get(r.path) != category:
        _out_prev(r, "homed_elsewhere", _cl)
        return True                      # an added category claims it (an instrument reads every file)
    if category and pins.get(r.path) != category and not g.is_right(r) and never_here(
            category, r.rel_path or library_rel(r.path), as_list(getattr(r, "ableton_tags", None))):
        stats["never_here"] = stats.get("never_here", 0) + 1
        _out(r, "never_here")
        return True                      # your own rule keeps it out of this category
    # phrases live in PHRASES only, and PHRASES holds phrases only (a 4 wins; a phrase
    # rated Misfiled in PHRASES may go back to a one-shot home)
    if category and g.phrases_on and pins.get(r.path) != category and not g.is_right(r):
        _ph = _is_phrase(r) and not _kept_out(g, r, PHRASES_CATEGORY)
        if _ph != (category == PHRASES_CATEGORY):
            stats["phrase_out" if _ph else "not_phrase"] = \
                stats.get("phrase_out" if _ph else "not_phrase", 0) + 1
            if _ph:
                _out_prev(r, "homed_elsewhere", PHRASES_CATEGORY)
            else:
                _out_prev(r, "not_phrase")
            return True
    return False


def _homed_by_rating_or_override(g: _Gate, r) -> bool:
    """A 4 or a name override decides the row's home: elsewhere it is out; here it
    passes only the wave, length, silence, many-onset and copy checks, and joins the pool."""
    cfg, category, stats = g.cfg, g.category, g.stats
    _out, _out_prev = g.out, g.out_prev
    _ovi, _ov = _row_override(r)
    if cfg.get("claims") and g.homes and g.homes.get(r.id) == category:
        _ovi = _ov = None                # (a claim beats a name override)
    if g.filed.get(r.path, _ov) != _ov:
        _ovi = _ov = None                # (and so does what you said is filed right)
    # a 4 pins the file to the category it was rated in (wins over overrides)
    _pin = g.pins.get(r.path)
    _home = _pin or _ov
    if _home is not None and _home != category:
        _out_prev(r, "homed_elsewhere", _home)
        return True
    if _home != category:
        return False
    rel = r.rel_path or (r.path or "")
    pack = pack_of(r.rel_path, r.path)
    # a name override still can't put a wave outside WAVES (a "gamelan" wavetable
    # frame); only a 4 or your saying it's filed right there overrides that
    if not _pin and not g.is_right(r) and _not_here_as_wave(r, rel, category, g.wave_hashes):
        stats["wave_out"] = stats.get("wave_out", 0) + 1
        _out(r, "wave_out")
        return True
    # ...nor past the category's length cap, judged on the length it exports at (a
    # cowbell's long quiet tail is trimmed; a 15 s field recording of cowbells isn't one)
    _cap = DUR_CAP.get(category)
    if not _pin and _cap and r.duration_s and r.duration_s > _cap + _DUR_CAP_SLACK_S \
            and _exported_seconds(r.path, category) > _cap + _DUR_CAP_SLACK_S:
        stats["too_long"] = stats.get("too_long", 0) + 1
        _out(r, "too_long", _cap)
        _kit_file_too_long(g, r, rel, pack, _cap, lambda p, r, _rel, pack: bool(
            _mostly_silent(r, p.cfg)) or _copy_of_seen(p, r, pack))
        return True
    # ...nor a loop that is mostly silence
    _ms = None if _pin else _mostly_silent(r, cfg)
    if _ms:
        stats["mostly_silent"] = stats.get("mostly_silent", 0) + 1
        _out(r, "mostly_silent", _ms)
        return True
    # ...nor, in ACOUSTIC, a phrase its name or folder states (_phrase_named) that plays
    # many notes: the override names the instrument, the onsets say how many notes
    _onc = (r.onset_rate_hz or 0.0) * (r.duration_s or 0.0)
    if not _pin and category == "ACOUSTIC" and cfg.get("max_onsets") is not None \
            and _onc > cfg["max_onsets"] and _phrase_named(rel):
        stats["many_onsets"] = stats.get("many_onsets", 0) + 1
        _out(r, "many_onsets", [round(_onc, 1), cfg["max_onsets"]])
        return True
    if _copy_of_seen(g, r, pack):
        return True
    stats["total"] += 1
    _d = _mkrec(r, pack, rel, category, g.support, g.id2row)
    _d["ov"] = None if _pin else _ovi
    _d["pin"] = bool(_pin)
    g.rec.append(_d)
    if g.why is not None:            # for `fourier why`: what took it in, whatever its home
        g.why.setdefault(why_log.ADMITTED, {})[r.id] = ["pin", None] if _pin else ["override", _ovi]
    return True


def _out_by_home_or_guard(g: _Gate, r) -> bool:
    """Leaves out a row the classifiers home elsewhere, a note outside the category's window,
    a loop or sample chain in a one-shot folder, and a drum-loop candidate with no drum
    evidence."""
    cfg, category, stats, homes = g.cfg, g.category, g.stats, g.homes
    nmin, nmax, guard_mode, chain_mode = g.nmin, g.nmax, g.guard_mode, g.chain_mode
    _out, _out_prev = g.out, g.out_prev
    if g.use_home and homes.get(r.id) != category:
        # (an FX folder's file the classifier hears as FX only: never PADS, fx_folder_veto)
        if category in FX_FOLDER_NOT and not fx_folder_veto(
                {category}, canonical_of(r), r.rel_path or library_rel(r.path or "")):
            _out(r, "fx_folder", homes.get(r.id))
        else:
            _out_prev(r, "homed_elsewhere", homes.get(r.id))
        return True
    # pitch window: drop a confidently-detected note outside [nmin, nmax] for
    # pitched categories (keeps out piercing top-octave notes / sub-sonic mislabels);
    # where Sononym isn't sure, pYIN's root (Fourier's own analysis) is the note
    _wn = _window_note(r)
    if (nmin is not None or nmax is not None) and _wn is not None:
        if (nmin is not None and _wn < nmin) or \
           (nmax is not None and _wn > nmax):
            stats["note_gated"] += 1
            _out(r, "note_gated", [nmin, nmax])
            return True
    # mislabeled-loop guard: a loop that leaked into a percussion hit folder.
    # Real loops are Sononym Loop class and route to DRUMLOOPS, so never reach here.
    if guard_mode and not g.is_right(r):
        oc = round((r.onset_rate_hz or 0.0) * (r.duration_s or 0.0))
        if _is_mislabeled_loop(guard_mode, as_list(r.ableton_tags), oc,
                               _resolve.tempo_reliable(r).value):
            stats["loop_gated"] += 1
            _out(r, "loop_gated")
            return True
    # sample-chain guard: several sounds laid end to end in one "one-shot"
    if chain_mode and _is_sample_chain(chain_mode, getattr(r, "n_events", None),
                                       getattr(r, "event_regularity", None),
                                       getattr(r, "event_echo", None)):
        stats["chain_gated"] = stats.get("chain_gated", 0) + 1
        _out(r, "chain_gated")
        return True
    # a loop category: a sample chain by its folder or name (a grid of evenly spaced
    # one-shots made for slicing, SAMPLE_CHAIN_PATH_RE) is no groove or phrase
    if cfg["kind"] == "loop" and SAMPLE_CHAIN_PATH_RE.search(r.rel_path or r.path or ""):
        stats["chain_gated"] = stats.get("chain_gated", 0) + 1
        _out(r, "chain_gated")
        return True
    # drum-loop categories: require Ableton drum evidence (drops bassline/lead/
    # vocal/FX loops that Sononym only calls a generic "Loop"), and never a bass, music
    # or FX loop Live tags "Drum Loop" (not_drum_loop)
    if cfg.get("drum_tag_required") and not g.is_right(r) and (not_drum_loop(r.rel_path or library_rel(r.path or ""))
                                         or not _has_drum_tag(as_list(r.ableton_tags))):
        stats["nondrum_gated"] += 1
        _out(r, "nondrum_gated")
        return True
    return False


def _kit_file_too_long(g: _Gate, r, rel, pack, cap, rest) -> None:
    """A program kit's file the length cap left out (as it leaves out any file: the pool and
    its counts are as without the program) is kept aside to ride (category._seat_kit_files),
    cut to the cap with a fade by the export (`dur_cap`, audio._process_audio), when it passes
    the checks after the cap, `rest(probe, r, rel, pack)` (True: out), with the cap lifted. The
    probe is a copy of the gate whose counts, reasons and seen copies are its own, so the
    pool's are as they'd be without the program."""
    from ..mpc import path_key
    paths, hashes = g.kit_keys or (set(), set())
    if not ((path_key(r.path or "") in paths or (r.file_hash and r.file_hash in hashes))
            and r.id in g.id2row):
        return
    p = copy.copy(g)
    p.stats, p.why, p.gate_scores, p.lift_cap = dict(g.stats), None, {}, True
    p.rec, p.held, p.kit_long, p.unpicked = [], list(g.held or ()), [], []
    p.seen_hash, p.seen_ck, p.fm, p.seen_same = _Seen(g.seen_hash), set(g.seen_ck), set(g.fm), dict(g.seen_same or {})
    if rest(p, r, rel, pack):
        return
    d = _mkrec(r, pack, rel, g.category, g.support, g.id2row)
    d["dur_cap"] = cap
    g.kit_long.append(d)


def _out_after_home(g: _Gate, r, rel, pack) -> bool:
    """The selection's checks from the category's scope on (_select_records' order): True
    when one leaves the row out."""
    if _out_of_scope(g, r, rel, pack) or _out_of_instrument(g, r, rel, pack):
        return True
    if _out_by_clap(g, r, rel, pack) or _out_as_silent(g, r):
        return True
    return _copy_of_seen(g, r, pack)


def _out_of_scope(g: _Gate, r, rel, pack) -> bool:
    """Leaves out what the category's own scope rules keep out: a pack homed elsewhere, a wave
    outside WAVES, a long file from a loop folder, the length cap, bpm-named phrases, key
    noise, the stab and scratch names, and a file named as another drum or as an FX
    transition."""
    cfg, category, stats = g.cfg, g.category, g.stats
    _out, _out_prev = g.out, g.out_prev
    _right = g.is_right(r)
    if PACK_HOME.get(pack, category) != category and not _right:
        stats["pack_homed"] = stats.get("pack_homed", 0) + 1
        _out(r, "pack_homed", PACK_HOME.get(pack))
        return True
    # waves live only in WAVES (and everything in WAVES must be a wave)
    if not _right and _not_here_as_wave(r, rel, category, g.wave_hashes):
        if category != WAVES_CATEGORY:
            stats["wave_out"] = stats.get("wave_out", 0) + 1
            _out(r, "wave_out")
        else:
            _out_prev(r, "not_wave")
        return True
    # a long file from a loop folder isn't a one-shot pad / bass / synth / stab / vox
    # (unless it's a phrase you rated Misfiled in PHRASES: that one may come back)
    if category in LOOP_DIR_ONESHOT_CATS and (r.duration_s or 0) > LOOP_DIR_ONESHOT_MAX_S \
            and _in_loop_folder(rel) and not _kept_out(g, r, PHRASES_CATEGORY):
        stats["loop_folder"] = stats.get("loop_folder", 0) + 1
        _out(r, "loop_folder")
        return True
    # length cap and bpm-named phrases (a 4 above still wins over both)
    _cap = DUR_CAP.get(category)
    if _cap and r.duration_s and r.duration_s > _cap and not g.lift_cap:
        stats["too_long"] = stats.get("too_long", 0) + 1
        _out(r, "too_long", _cap)
        _kit_file_too_long(g, r, rel, pack, _cap, _out_after_home)
        return True
    if category in BPM_NAME_GUARD and not _right and _bpm_named(r.filename, r.duration_s):
        stats["bpm_named"] = stats.get("bpm_named", 0) + 1
        _out(r, "bpm_named")
        return True
    # a key or pedal noise recorded beside an instrument's notes is no note (KEY_NOISE_NAME_RE,
    # a release take in a "Releases" folder, or one far quieter than its folder's notes)
    if category in KEY_NOISE_CATS and (key_noise_named(r.filename, rel) or _quiet_release(r, g.note_rms, rel)):
        stats["key_noise"] = stats.get("key_noise", 0) + 1
        _out(r, "key_noise")
        return True
    if cfg.get("stab_names") and not _right and not stab_named(r.filename) and folder_kind(rel) != "chord":
        stats["not_stab_named"] = stats.get("not_stab_named", 0) + 1
        _out(r, "not_stab_named")
        return True
    if cfg.get("scratch_names") and not _right and not scratch_named(r.filename, rel):
        stats["not_scratch_named"] = stats.get("not_scratch_named", 0) + 1
        _out(r, "not_scratch_named")
        return True
    # named as another drum, or as a scratch: it belongs there (unless rated Misfiled there)
    if category in DRUM_NAME_FROM and cfg["kind"] == "oneshot":
        _dn = SCRATCH_HOME if scratch_named(r.filename, rel) else drum_named_in(
            r.filename, rel, canonical_of(r), as_list(r.ableton_tags))
        if _dn and _dn != category and not _kept_out(g, r, _dn):
            stats["named_elsewhere"] = stats.get("named_elsewhere", 0) + 1
            _out(r, "named_elsewhere", _dn)
            return True
    # ...and a drum-named one-shot the drum rule takes ahead of the acoustic and organ
    # reservations (drum_name_wins, as compute_homes has it) isn't an instrument's
    elif cfg["kind"] == "instrument" and any("OneShot" in c for c in as_list(getattr(r, "classes", None))) \
            and not any("Loop" in c for c in as_list(getattr(r, "classes", None))):
        _dn = drum_name_wins(r.filename, canonical_of(r), as_list(r.ableton_tags), rel)
        if _dn and not _kept_out(g, r, _dn):
            stats["named_elsewhere"] = stats.get("named_elsewhere", 0) + 1
            _out(r, "named_elsewhere", _dn)
            return True
        # (or one only its drum-hit folder names: drum_folder_wins)
        _dn = None if _dn else drum_folder_wins(r.filename, canonical_of(r), as_list(r.ableton_tags), rel)
        if _dn and not _kept_out(g, r, _dn):
            stats["drum_folder"] = stats.get("drum_folder", 0) + 1
            _out(r, "drum_folder", _dn)
            return True
    # ...and a named riser / downlifter / sweep is FX's (compute_homes' transition rule)
    if cfg["kind"] == "instrument" and category in FX_TRANSITION_FROM and "FX" in CATEGORIES:
        _cl = as_list(getattr(r, "classes", None))
        if fx_transition_shaped(any("OneShot" in c for c in _cl), any("Loop" in c for c in _cl)) \
                and is_fx_transition(r.filename, rel) and not _kept_out(g, r, "FX"):
            stats["named_elsewhere"] = stats.get("named_elsewhere", 0) + 1
            _out(r, "named_elsewhere", "FX")
            return True
    return False


_PLAYED = re.compile(r"(?<![a-z])(?:(?:loop|groove|progression|prog|solo|sequence|seq|melody|run|scale)s?|melodies|melodic)(?![a-z])", re.I)


def _one_note(r, rel, category, pack) -> bool:
    """A sample whose name gives the one note it plays, and says it's a keyboard (PIANO) or an
    acoustic instrument, or whose pack does (ACOUSTIC): Live's tag alone isn't enough, since every synth
    patch is offered to both, and an arp's name gives a note too."""
    name = spoken(r.filename)
    if patches.note(rel) is None or _phrase_named(rel) or _PHRASE.search(name) or _PLAYED.search(name) or is_loop_row(r):
        return False
    if category == "ACOUSTIC":
        return bool(CATEGORIES[category]["pack_re"].search(pack)) or acoustic_reserved(r.filename or "", as_list(r.ableton_tags), rel)
    return bool(KEYBOARD_NAME_RE.search(name)) or any(rx.search(name) for _b, rx in KEYBOARD_BANDS)


def _out_of_instrument(g: _Gate, r, rel, pack) -> bool:
    """In an instrument category, leaves out phrases, chords that aren't stabs, files of no
    one pitch, over-long ones, and what isn't this instrument by pack, name, tags or CLAP;
    elsewhere, a file from an instrument-routed pack."""
    cfg, category, stats = g.cfg, g.category, g.stats
    _out, _out_prev = g.out, g.out_prev
    if cfg["kind"] == "instrument":
        _pin = g.pins.get(r.path)
        dur = r.duration_s
        # single-note guard: a single note (short or long-sustained) has ~1
        # onset; phrases/arps/loops have many. Drops phrases, keeps notes.
        # (the analysis reads a file's first ANALYSIS_SECONDS: its onset rate is theirs)
        onc = (r.onset_rate_hz or 0.0) * min(dur or 0.0, ANALYSIS_SECONDS)
        # (a name that gives its one note is believed: a tremolo or a wobble counts as onsets)
        one = _one_note(r, rel, category, pack)
        if cfg.get("max_onsets") is not None and onc > cfg["max_onsets"] and not one:
            stats["many_onsets"] = stats.get("many_onsets", 0) + 1
            _out(r, "many_onsets", [round(onc, 1), cfg["max_onsets"]])
            return True
        if cfg.get("chord_band") and is_chord(r.filename, r.chroma_concentration,
                                               cfg.get("min_chroma", 1.6), r.harmonicity):
            # a chord: welcome if it's a stab (one hit, short, not a bpm phrase)
            if not is_stab(r.filename, dur, (getattr(r, "n_events", None) or 1) <= 1):
                stats["chord_not_stab"] = stats.get("chord_not_stab", 0) + 1
                _out(r, "chord_not_stab")
                return True
        elif cfg.get("min_chroma") is not None and (r.chroma_concentration or 0.0) < cfg["min_chroma"]:
            stats["not_one_pitch"] = stats.get("not_one_pitch", 0) + 1
            _out(r, "not_one_pitch")
            return True
        # past the length cap: a single sustained note is cut to it at export (with a
        # fade, _process_audio's dur_cap), anything else is left out
        if cfg.get("dur_max") and dur and dur > cfg["dur_max"] and not one and not (
                (getattr(r, "n_events", None) or 1) <= 1
                and (cfg.get("max_onsets") is None or onc <= cfg["max_onsets"])):
            stats["too_long"] = stats.get("too_long", 0) + 1
            _out(r, "too_long", cfg["dur_max"])
            return True
        if g.is_right(r):               # (the rest ask whether it's this instrument)
            return False
        _abt = as_list(r.ableton_tags)
        if cfg.get("pack_exclude") and cfg["pack_exclude"].search(pack):
            _out_prev(r, "not_instrument", "pack")
            return True
        if cfg.get("name_exclude") and cfg["name_exclude"].search(r.filename or ""):
            _out_prev(r, "not_instrument", "name")
            return True
        # a named wind / brass one-shot or an orchestra-folder file is ACOUSTIC's, as
        # compute_homes has it for the other categories (without Live's tags to say
        # otherwise, a horn patch could reach PIANO)
        if category != "ACOUSTIC" and not _pin and not ORCH_PACK_EXCLUDE.search(pack) and (
                is_wind_named(r.filename, _abt) or orch_path(r.rel_path) is not None):
            _out_prev(r, "homed_elsewhere", "ACOUSTIC")
            return True
        # keep foreign instruments out (e.g. classical guitar / strings out of PIANO),
        # unless the filename names this instrument (an auto-tag can misname a piano)
        if cfg.get("ableton_exclude") and has_any_tag(_abt, cfg["ableton_exclude"]) and not (
                cfg.get("ableton_exclude_unless_name")
                and (cfg["ableton_exclude_unless_name"].search(r.filename or "")
                     or (cfg.get("chord_band") and is_organ_named(r.filename)))):
            _out_prev(r, "not_instrument", "tags")
            return True
        in_pack = bool(cfg["pack_re"].search(pack)) or (
            bool(cfg.get("ableton_any")) and acoustic_tagged(_abt, r.filename, pack, cfg["ableton_any"])) or (
            bool(cfg.get("name_any")) and acoustic_reserved(r.filename or "", _abt, rel))
        if g.clsrc:
            # named as keys, from a keys pack, or placed with the instrument by CLAP
            ok = in_pack or bool(cfg.get("chord_band") and (KEYBOARD_NAME_RE.search(r.filename or "")
                                                             or is_organ_named(r.filename)))
            if not ok:
                v = g.emb_n[g.id2row[r.id]]
                if float(v @ g.pia_anchor) > float(v @ g.pia_anti) and \
                   float(v @ g.pia_anchor) >= cfg.get("clap_min", 0.28):
                    ok = True
            if not ok:
                _out_prev(r, "not_instrument", "sound")
                return True
        elif not in_pack:
            _out_prev(r, "not_instrument", "pack")
            return True
    elif INST_ROUTED_PACKS.search(pack) and not g.is_right(r) and not (cfg.get("claims") and g.homes and g.homes.get(r.id) == category):
        _out_prev(r, "homed_elsewhere", "an instrument category")
        return True
    return False


def _agreed_here(g: _Gate, r) -> bool:
    """A sound you agreed to keep (`review hold`) that this category is home to, or said is filed right here: CLAP's score is a
    guess at what it is, so it can't refuse it. Every other rule still can."""
    return g.is_right(r) or r.path in (g.agreed or ()) and (g.homes is None or g.homes.get(r.id) == g.category)


def _out_by_clap(g: _Gate, r, rel, pack) -> bool:
    """Leaves out what CLAP hears as the category's exclusions, and in a gated category what
    is out of its length range or fails the CLAP gate (or its after-gate checks); those that
    only the gate keeps out are held for the floor (_readmit_gated)."""
    cfg, stats, gate, floor = g.cfg, g.stats, g.gate_scores, g.floor
    _out = g.out
    if g.excl and not g.is_right(r):
        _v = g.emb_n[g.id2row[r.id]]
        if float(_v @ g.ex_anchor) > float(_v @ g.ex_anti) and float(_v @ g.ex_anchor) >= cfg.get("exclude_min", 0.30):
            stats["excluded"] = stats.get("excluded", 0) + 1
            _out(r, "excluded")
            return True
    if g.gated:
        dur = r.duration_s
        if cfg.get("dur_min") is not None and dur is not None and (dur < cfg["dur_min"] or dur > cfg["dur_max"]):
            stats["duration"] = stats.get("duration", 0) + 1
            _out(r, "duration", [cfg["dur_min"], cfg["dur_max"]])
            return True
        v = g.emb_n[g.id2row[r.id]]
        sb = float(v @ g.break_anchor); sa = float(v @ g.anti_anchor)
        if gate is not None:
            gate[r.id] = [round(sb, 4), round(sa, 4)]
        _af = _after_gate(r, {**cfg, "har_max": None} if g.is_right(r) else cfg)       # (some real drum loops read as tonal)
        heard = sb > sa and sb >= cfg.get("break_min", 0.30)
        if not heard and _agreed_here(g, r):
            if gate is not None:
                gate[r.id].append(2)            # (why_log.gate_result: let in by hand)
        elif not heard:
            stats["gated_out"] += 1
            _out(r, "gated_out", "clap")
            # held for the floor: a loop by its own name, folder or audio that only the
            # CLAP gate keeps out, and that sounds more like the category than its anti-
            # prompts (_clap_sane; _readmit_gated)
            if floor and _af is None and _clap_sane(sb, sa) \
                    and _gate_belongs(r, cfg):
                g.held.append((sb - sa, r, pack, rel, "gated_out"))
            return True
        if _af is not None:
            reason, detail = _af
            stats[reason] = stats.get(reason, 0) + 1
            _out(r, reason, detail)
            # held for the floor too: one that passed the CLAP gate and only its
            # harmonicity keeps out (_READMIT_AFTER_GATE)
            if floor and heard and reason in _READMIT_AFTER_GATE \
                    and _gate_belongs(r, cfg):
                g.held.append((sb - sa, r, pack, rel, reason))
            return True
    return False


def _out_as_demo(g: _Gate, r, rel) -> bool:
    """Leaves out a file from a demo folder (DEMO_PATH), outside the instrument categories."""
    if g.cfg["kind"] != "instrument" and DEMO_PATH.search(rel):
        g.out_prev(r, "ir_preview", "demo")
        return True
    return False


def _out_as_silent(g: _Gate, r) -> bool:
    """Leaves out a loop that is mostly silence (an ending take, a fill that stops, an empty
    last bar)."""
    _ms = _mostly_silent(r, g.cfg)
    if _ms:
        g.stats["mostly_silent"] = g.stats.get("mostly_silent", 0) + 1
        g.out(r, "mostly_silent", _ms)
        return True
    return False


def _not_to_pick(g: _Gate, r) -> bool:
    """Whether r is on your list of files never to pick (NEVER_PICK) and has no 4."""
    return r.path not in (g.pins or {}) and bool(NEVER_PICK.search(r.rel_path or library_rel(r.path or "")))


def _low_and_new(g: _Gate, r) -> bool:
    """Whether you rated r 2 (or a file it's a copy or edition of) and the last build didn't have it: it never comes in new."""
    return bool(g.lean) and r.path not in (g.pins or {}) and r.path not in g.prev_here and g.lean(r.path, r.file_hash, r.duration_s) == -1


def _copy_of_seen(g: _Gate, r, pack) -> bool:
    """A file you listed as never to pick, or a new one you rated 2, is out here, where every file on its way into the pool passes. A
    byte copy or content twin of a row already in the pool is out; otherwise the row's
    hash and content key are marked seen (and its pack, if a nameable vendor's). A file rated
    4 here is never out as a copy, nor is a pick of the last build you like: two on one recording both stay."""
    stats, seen_hash, seen_ck = g.stats, g.seen_hash, g.seen_ck
    if _not_to_pick(g, r):              # (past every gate: it would have joined the pool here)
        stats["never_pick"] = stats.get("never_pick", 0) + 1
        if r.file_hash not in seen_hash and _content_key(pack, r.filename, r.duration_s) not in seen_ck:
            g.unpicked.append(dict(path=r.path, fhash=r.file_hash, dur=r.duration_s))
        g.out(r, "never_pick")
        return True
    if _low_and_new(g, r):
        stats["low_new"] = stats.get("low_new", 0) + 1
        g.out(r, "rated_low")
        return True
    kept = g.category is not None and (g.pins or {}).get(r.path) == g.category or r.path in g.liked_here
    if r.file_hash and r.file_hash in seen_hash and not kept:
        _twin(r, seen_hash, stats, g.out)
        return True
    same = [g.seen_same[p] for p in (g.same or {}).get(r.path, ()) if p in g.seen_same]
    if same and not kept:               # (the last build's pick went before it: _gate_setup)
        stats["twins"] += 1
        g.out(r, "twins", same[0])
        return True
    ck = _content_key(pack, r.filename, r.duration_s)
    if ck in seen_ck and not kept:
        stats["twins"] += 1
        g.out(r, "twins")
        return True
    seen_ck.add(ck)
    if g.same and r.path in g.same:
        g.seen_same[r.path] = r.id
    if r.file_hash:
        seen_hash.add(r.file_hash, r.id)
    if is_nameable_vendor(r.rel_path, r.path):
        g.fm.add(pack)
    return False


def _settle_pool(g: _Gate) -> None:
    """Readmits held loops up to the floor, then marks the 4s, the kit pins and the
    previous build's files (which win the spread caps and near-dup ties)."""
    category, stats, rec = g.category, g.stats, g.rec
    if g.held and len(rec) < g.floor:
        _readmit_gated(rec, [h for h in g.held if not _not_to_pick(g, h[1]) and not _low_and_new(g, h[1])], g.floor, category, g.support, g.id2row, g.seen_hash, g.seen_ck, g.fm,
                       stats, g.why, g.gate_scores)
    if category in KIT_CATS:
        stats["kit_pins"] = _kit_source_pins(rec, category)
    # an MPC program kit's files: marked, not pinned (the pool is what it is without them)
    # (with the files only the length cap left out, which can only ride: they're no pool's)
    g.kit_files = _program_kit_files(rec + list(g.kit_long or ()), category, g.rows) \
        if category in KIT_CATS else []
    g.pinned = [d for d in rec if d.get("pin")]
    stats["pinned"] = len(g.pinned)
    # the previous build's files win the spread caps and near-dup ties (_spread_keep)
    _prev = _previous_families(category) if category else {}
    _prev_fam = {src: fam for fam, srcs in _prev.items() for src in srcs}
    from ..ratings import agreed, leans
    lean = g.lean
    heard, kept = leans(), agreed()
    for d in rec:
        d["lean"] = lean(d["path"], d.get("fhash"), d.get("dur")) if lean else None
        d["heard"] = d["path"] in heard             # (rated itself: a rating reaches a file's editions too)
        d["agreed"] = d["path"] in kept
        d["incumbent"] = d["path"] in _prev_fam
        d["low"] = d["lean"] == -1                  # (not by another key of its patch, below)
        d["prev_family"] = _prev_fam.get(d["path"])
    for d in g.unpicked or ():        # (a file on your list of those not to pick still says what you like)
        d["lean"] = lean(d["path"], d["fhash"], d["dur"]) if lean else None
    of_patch = _patch_leans(rec + (g.unpicked or []), category)
    for d in rec:
        # (a sound you hold is marked down by a rating of its own, not by one of another key of its patch)
        d["lean"] = d["lean"] or (None if d["agreed"] else of_patch.get(d["path"]))


def _cap_pool(g: _Gate) -> None:
    """Caps each override rule's, choir's, folder's, pack's, vendor's and routed share of the
    pool, and prunes near-duplicates (never below the floor)."""
    cfg, category, stats, emb_n, why, floor = g.cfg, g.category, g.stats, g.emb_n, g.why, g.floor
    rec, _gone, routed_ids = g.rec, g.gone, g.routed_ids
    # overrides fix routing, never grant priority: each NAME_OVERRIDES rule may make
    # up at most OVERRIDE_MAX_SHARE of the candidate pool, and in pack/name-selected
    # instrument categories (no vendor cap) each vendor/pack at most
    # INSTRUMENT_PACK_MAX_SHARE. Pool share tracks output share (like the vendor cap).
    _pool = len(rec)
    rec = _gone(rec, _cap_group_spread(rec, emb_n, lambda d: d.get("ov"),
                                       max(1, int(np.ceil(OVERRIDE_MAX_SHARE * _pool)))),
                "override_capped")
    stats["override_capped"] = _pool - len(rec)
    if category == "VOX":
        # choirs and synth voices at most VOX_CHOIR_SHARE of the budget (CLAP-spread)
        _bc = len(rec)
        _vb = int(cfg.get("budget") or BUDGETS.get(category, 200))
        rec = _gone(rec, _cap_group_spread(rec, emb_n, lambda d: "choir" if VOX_CHOIR_RE.search(
            library_rel(d["path"] or "")) else None, max(1, int(np.ceil(VOX_CHOIR_SHARE * _vb)))),
            "choir_capped")
        stats["choir_capped"] = _bc - len(rec)
    if cfg.get("dir_cap"):
        _bd = len(rec)
        rec = _gone(rec, _cap_group_spread(rec, emb_n, lambda d: os.path.dirname(d["path"] or ""),
                                           int(cfg["dir_cap"])), "dir_capped", int(cfg["dir_cap"]))
        stats["dir_capped"] = _bd - len(rec)
    if cfg["kind"] == "instrument":
        _b0 = len(rec)
        rec = _gone(rec, _cap_group_spread(rec, emb_n, lambda d: _vendors.pack_key(d["path"]),
                                           max(1, int(np.ceil(INSTRUMENT_PACK_MAX_SHARE * _pool)))),
                    "pack_capped", lambda d: _vendors.pack_key(d["path"]))
        stats["pack_capped"] = _b0 - len(rec)
        _copies = {} if why is not None else None
        rec, stats["near_dup"] = _prune_near_dups(rec, emb_n, INSTRUMENT_COPY_COS, keep=0,
                                                  partners=_copies, apart=_recordings_apart)
        if why is not None and _copies:
            why.setdefault("near_dup", {}).update(_copies)
    if cfg["kind"] != "instrument":
        _before = len(rec)
        if not cfg.get("claims"):        # (it named the packs it wants)
            rec = _gone(rec, _cap_instrument_packs(rec, emb_n), "instr_capped", lambda d: d["pack"])
        stats["instr_capped"] = _before - len(rec)
        _b2 = len(rec)
        if not cfg.get("no_vendor_cap"):
            all_, rec = rec, _gone(rec, _cap_vendor_share(rec, emb_n, VENDOR_MAX_SHARE, keep=floor),
                                   "vendor_capped", lambda d: d["vendor"])
            if _round_share():
                took = {d["id"] for d in rec}
                g.spare = [d for d in all_ if d["id"] not in took]
        stats["vendor_capped"] = _b2 - len(rec)
        _partners = {} if why is not None else None
        rec, pruned = _prune_near_dups(rec, emb_n, cfg.get("near_dup_cos", NEAR_DUP_COS), keep=floor,
                                       partners=_partners,
                                       apart=lambda x, y: _both_liked(x, y) or (cfg["kind"] == "loop" and _grooves_apart(x, y)))
        if why is not None and _partners:
            why.setdefault("near_dup", {}).update(_partners)
        stats["near_dup"] = pruned
    if routed_ids:
        # routed in from another classifier bucket (keys chords): capped share of the pool
        _b3 = len(rec)
        rec = _gone(rec, _cap_group_spread(rec, emb_n, lambda d: "routed" if d["id"] in routed_ids else None,
                                           max(1, int(np.ceil(ROUTED_MAX_SHARE * _b3)))), "routed_capped")
        stats["routed_capped"] = _b3 - len(rec)
    g.rec = rec
