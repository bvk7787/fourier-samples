"""One category's build.

build_taxonomy runs a category's named steps (_Category): budget, CLAP, pool, families,
folders, names, picks and export, then writes its manifest (update_build_manifest) and why
log (left_out_doc).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..curate_config import (
    NAME_PHRASES, NAME_EXCLUDE_WORDS, NAME_SUPPORT_FULL, FOLDER_MAX, SET_TOGETHER_SKIP, LEVEL_CATS,
    DRUM_LEVEL_CATS, DRUM_LEVEL_OVER_DB, RETUNE_CATS, MONO_CATS, DUR_CAP, PHRASES_CATEGORY,
    KEYBOARD_NAME_RE, KEYS_EXCLUDE, CATEGORIES, NAMEABLE_EXTRA, NAME_SUPPORT_MIN,
    GENRE_SUPPORT_MIN, SLOW_LOOP_BPM, SLOW_LOOP_SHARE, LOOP_STYLES, INSTRUMENT_NAMED, INSTRUMENT_NAMED_AFTER,
    INSTRUMENT_NAMED_MIN, SIBLING_CAP_CATS, SIBLING_SETS_ONLY, SET_SPREAD_RANGE,
    sibling_cap, SCRATCH_HOME, QUIET_RMS_DB, ONESHOT_RMS_CEIL_DB, FOLDER_MIN_FILES, MIRROR_ROOT_RE,
    MACHINE_SHARE, DRUM_MACHINE_CATS, SYNTH_MACHINE_CATS, CURATION_SEED, BUDGETS,
    TEMPO_BAND_MIN)
from ..limits import MAX_PER_FAMILY   # (verify's too)
from ...digest import md5_file
from ...places import library_rel
from ...metadata import resolve as _resolve   # which source each value the build uses came from
from ...devices.exporter import FOLD_VERSION, fold_sides, fold_to_stereo
from .. import identity as _id   # what counts as the same sound (four tiers)
from .. import manifests
from .. import why_log
from ..naming import CATEGORY_NOUN, rank_traits as _rank_traits, naming_dims, name_families
from ..rules import (
    as_list, canonical_of, mallet_label, stab_named, scratch_named, drum_named_in,
    acoustic_label)

from . import even, prompts
from .prompts import index_stale, load_index, unit_rows
from .notes import (
    _check_detected_roots, _check_name_pitches, _fill_roots, _folder_number_roots,
    _folder_played_note, _gather_sets, _number_items, _number_root, _one_note_per_c_checked,
    _one_note_per_c_picked, _one_per_round_robin, _renamed_detected_note, _renoted_stem, _second_opinion,
    _held, _retuned_stem, _stays, _tie)
from .audio import (
    _clamp_rms, _export_policy, _fix_phase, _level_folder, _loop_tempo, _process_audio, read_steadiest,
    _own_cuts, _rms_db, _rotate_and_slice, _silence_pad, _slice_fields)
from .fetch import _fetch_rows, _fetch_rows_by_id, _mirror_dups, _sort_rows, _wave_hashes
from .ear import hear
from .listen import LISTENS
from .homes import (
    BAND_ORDER, _SYNTH_MACHINE_RX, _band_phrase_ok, _get_homes, _keys_phrase_cols,
    _keys_phrase_mask, _machine_label, _resolve_misc_fx)
from .families import (
    MIN_PER_FAMILY, NAME_SHARE, _allocate_banded, _allocate_budget, _allocs_for_incumbents,
    _cap_folders, _cap_siblings, _cluster, _cluster_by_tempo, _divide_range, _hand_on, _family_kmin, _folder_kmax,
    _backed, _genre_backers, _instrument_label, _limit_threads, _merge_small_groups,
    _phrase_inst_label, _phrase_support, _share_ranges, _split_capped_groups, _stable_pick, _tempo_band_groups,
    genre_evidence)
from .copies import _drop_copies, _settle_keepers
from .taste import pack_limit, pack_supply, rated_records, read_ratings, seat_packs
from .sticky import (
    _apply_sticky_names, _choose_outname, _naming_order, _previous_families, _previous_levels, _previous_outnames,
    _previous_ratings, _previous_sources, _spelled_right, _why_prev)
from .gate import WAVES_CATEGORY, _select_records


# manifest.json format (manifests.FORMAT): 2 added each entry's canonical classifier labels
# ("labels"), 3 the library-relative source paths
_MANIFEST_VERSION = manifests.FORMAT


def _with_pins(idxs, want, pinned, pick):
    """Pinned indices are always selected; `pick(rest, n)` fills the remaining slots."""
    pins = [i for i in idxs if i in pinned]
    rest = [i for i in idxs if i not in pinned]
    need = want - len(pins)
    return pins + (pick(rest, need) if rest and need > 0 else [])


def _now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _build_meta():
    """Reproducibility stamp: seed, git sha, config hash, CLAP model."""
    import subprocess
    from .. import curate_config as cc
    repo = str(Path(__file__).resolve().parents[4])
    try:
        sha = subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True).stdout.strip() or None
    except Exception:
        sha = None
    try:
        cfg_repr = json.dumps(cc.CATEGORIES, sort_keys=True,
                              default=lambda o: getattr(o, "pattern", str(o)))
        cfg_hash = hashlib.sha256(cfg_repr.encode()).hexdigest()[:16]
    except Exception:
        cfg_hash = None
    # everything else a build depends on: BUDGETS and the other constants, the code and
    # the ratings, not CATEGORIES alone
    h = hashlib.sha256()
    here = Path(__file__).resolve().parents[1]
    for f in ("curate_config.py", *sorted(f"curate/{p.name}" for p in (here / "curate").glob("*.py")),
              "naming.py"):
        try:
            h.update((here / f).read_bytes())
        except OSError:
            pass
    code_hash = h.hexdigest()[:16]
    try:
        from ..ratings import default_store
        ratings_hash = hashlib.sha256(Path(default_store()).read_bytes()).hexdigest()[:16]
    except OSError:
        ratings_hash = None
    # every setting's value in use (defaults plus any resolved config), and the overrides
    # themselves, so a manifest says exactly which settings built it (fourier/settings.py)
    try:
        from ... import settings
        tunables_hash = settings.tunables_hash()
        overrides = {k: settings.encode(v) for k, v in sorted(settings.overrides().items())}
    except Exception:
        tunables_hash, overrides = None, None
    try:        # the metadata providers the build used (metadata/providers.py)
        from ...db.session import session_scope
        from ...metadata.providers import names
        with session_scope() as s:
            providers = list(names(s))
    except Exception:
        providers = None
    try:        # an installed copy has no git sha: its version says what built it
        from importlib.metadata import version
        fourier_version = version("fourier-samples")
    except Exception:
        fourier_version = None
    try:        # the library it read: a build into this master from another library stops
        from ...places import library_record
        library = library_record()
    except Exception:
        library = None
    return dict(seed=cc.CURATION_SEED, git_sha=sha, fourier_version=fourier_version,
                config_hash=cfg_hash, code_hash=code_hash,
                ratings_hash=ratings_hash, clap_model="laion/clap-htsat-unfused",
                tunables_hash=tunables_hash, overrides=overrides, providers=providers,
                library=library,
                # the longest file stem and folder name the build allows (one name per file on
                # every device): verify holds the master to them
                name_limits={"stem": int(cc.STEM_MAX), "family": int(cc.FAMILY_NAME_MAX)})


def update_build_manifest(out_dir, category, summary, file_entries):
    """Read-modify-write the build's top-level manifest.json, replacing this
    category's entry and refreshing the reproducibility stamp. Preserves other
    categories so both single-category and --all builds stay coherent."""
    mpath = Path(out_dir) / "manifest.json"
    try:
        doc = manifests.read(mpath) if mpath.exists() else {}
    except Exception:
        doc = {}
    doc["fourier_manifest"] = _MANIFEST_VERSION
    doc.update(_build_meta())
    doc["generated"] = _now_iso()
    cats = doc.setdefault("categories", {})
    cats[category] = dict(
        families=summary["families"], files=summary["files"],
        source_samples=summary["source_samples"],
        note_gated=summary.get("note_gated", 0), loop_gated=summary.get("loop_gated", 0),
        chain_gated=summary.get("chain_gated", 0),
        **{k: summary[k] for k in ("budget", "ratings", "pool", "levels") if k in summary},
        entries=file_entries,
    )
    if summary.get("scale"):
        doc["scale"] = summary["scale"]
    manifests.write(mpath, doc)
    why_log.stamp_routes(out_dir, doc["generated"])   # the routes are this build's


def merge_manifest(out_dir, results):
    """Write the top-level manifest for a batch of category builds in one shot.
    Parallel builds each return their file entries; the parent merges here to avoid
    a write race on the shared manifest. Categories already present from an earlier
    (or serial) build are preserved."""
    mpath = Path(out_dir) / "manifest.json"
    try:
        doc = manifests.read(mpath) if mpath.exists() else {}
    except Exception:
        doc = {}
    doc["fourier_manifest"] = _MANIFEST_VERSION
    doc.update(_build_meta())
    doc["generated"] = _now_iso()
    cats = doc.setdefault("categories", {})
    for category, summary, entries in results:
        if summary is None:
            continue
        cats[category] = dict(
            built=_now_iso(), families=summary["families"], files=summary["files"],
            source_samples=summary["source_samples"],
            note_gated=summary.get("note_gated", 0), loop_gated=summary.get("loop_gated", 0),
            chain_gated=summary.get("chain_gated", 0),
            **{k: summary[k] for k in ("budget", "ratings", "pool", "levels") if k in summary},
            entries=entries,
        )
    # a library-scaled build records its scale (the minimum and folder sizes)
    scaled = [s["scale"] for _c, s, _e in results if s is not None and s.get("scale")]
    if scaled:
        doc["scale"] = scaled[0]
    else:
        doc.pop("scale", None)
    manifests.write(mpath, doc)
    why_log.stamp_routes(out_dir, doc["generated"])   # the routes are this build's


def _scale_doc(scale) -> dict:
    """What a library-scaled build records in its manifest ("scale"): the factor, the library's
    usable samples and the scaled sizes."""
    from ..curate_config import (LIBRARY_PER_MASTER, SCALED_FOLDER_FILES, SCALED_FOLDER_MIN_FILES,
                                SCALED_KEEP_ALL, SCALED_MIN_FILES)
    return dict(factor=round(float(scale["factor"]), 6), samples=int(scale.get("samples") or 0),
                per_master=LIBRARY_PER_MASTER, keep_all=SCALED_KEEP_ALL, min_files=SCALED_MIN_FILES,
                folder_files=SCALED_FOLDER_FILES, folder_min_files=SCALED_FOLDER_MIN_FILES)


class TooFewSamples(RuntimeError):
    """A category whose candidates can't fill one folder (fewer than its folder floor after
    the filters): a whole build leaves it out, as a library without those sounds would."""


def left_out_doc(category, status, n, floor, stats, why, **extra) -> dict:
    """What `fourier why` reads for one category (packs/why_log.py): how many candidates it
    found and kept, its minimum, and why each candidate it left out was left out. A reason
    the selection's stats don't count (a set's cap, one note per C, ...) counts its files."""
    readmitted = why.get(why_log.READMITTED) or {}
    admitted = why.get(why_log.ADMITTED) or {}
    cut = why.get(why_log.CUT) or {}
    marks = (why_log.READMITTED, why_log.ADMITTED, why_log.CUT)
    counts = {k: int(v) for k, v in stats.items() if isinstance(v, int) and v}
    counts.update({k: len(ids) for k, ids in why.items()
                   if ids and k not in counts and k not in marks})
    return dict(category=category, status=status, kept=n, need=floor,
                found=int(stats.get("total", 0)),
                counts=counts,
                out={reason: {str(k): v for k, v in ids.items()} for reason, ids in why.items()
                     if ids and reason not in marks},
                **({"readmitted": {str(k): v for k, v in readmitted.items()}} if readmitted else {}),
                **({"admitted": {str(k): v for k, v in admitted.items()}} if admitted else {}),
                **({"cut": {str(k): v for k, v in cut.items()}} if cut else {}),
                **extra)


def too_few_line(doc) -> str:
    """'6 found; 5 near-duplicates, 0 over the per-vendor share; need 6': what took a
    category's candidates below its minimum."""
    c = doc.get("counts") or {}
    if not doc.get("found"):
        return f"none found; need {doc.get('need')}"
    parts = [f"{c.get('near_dup', 0)} near-duplicates", f"{c.get('vendor_capped', 0)} over the per-vendor share"]
    parts += [f"{c[k]} {what.format(cat=doc.get('category', '?'))}" for k, what in why_log.FILTER_WORDS.items()
              if k not in ("near_dup", "vendor_capped") and c.get(k)]
    return f"{doc.get('found', 0)} found; {', '.join(parts)}; need {doc.get('need')}"


@dataclass
class _Category:
    """What build_taxonomy's steps share: the category's settings and budget, the CLAP index,
    the pool (rec), its folders (groups, then clusters with their picks), and what the export
    wrote."""
    # the inputs
    session: Any
    category: str
    out_dir: Any
    loudness: bool
    scale: Any                  # {"factor": f, "samples": n} for a library-scaled build, or None
    log: Any
    t0: float                   # perf_counter at the start, for the summary's seconds
    # set by _set_budget
    cfg: Any = None             # CATEGORIES[category]
    budget: Any = None          # files to pick (scaled to the pool by _select_pool)
    floor: Any = None           # the category's minimum
    alloc_floor: Any = None     # the fewest files a folder is allocated
    ceil: Any = None            # the most files a folder holds
    f: Any = None               # the library-scale factor, or None
    fmin: Any = None            # the smallest folder kept apart (FOLDER_MIN_FILES)
    bmf: Any = None             # folders a band keeps at least (band_min_folders)
    style_budget: Any = None    # the unscaled budget, for the log
    # set by _load_clap
    emb_n: Any = None           # unit CLAP embeddings
    emb: Any = None             # the raw embeddings (float32), for PCA
    id2row: Any = None          # sample id -> its row in emb and emb_n
    ear: Any = None             # what the library's own names taught it to hear (ear.py)
    homes: Any = None           # sample id -> home category
    support: Any = None
    votes: Any = None           # sample id -> the classifiers' votes, for the manifest
    # set by _select_pool
    rows: Any = None            # the candidate rows, routed-in ones included
    why: Any = None             # {reason: {sample id: detail}}
    prev_all: Any = None        # the previous build's files here
    rec: Any = None             # the pool (_mkrec dicts); every index below is into it
    fm: Any = None              # nameable vendors' packs in the pool
    stats: Any = None           # _select_records' counts, then the later steps'
    n: Any = None               # the pool's size
    gate_doc: Any = None        # the CLAP gate's scores, for the why log
    prev_srcs: Any = None       # the previous build's files, as sources
    taste: bool = False         # the category has enough ratings to follow (_read_ratings)
    ratings: str | None = None  # a hash of the ratings it followed, and
    pool: str | None = None     # ...of the category's candidates, before any gate, for the next build
    settled: bool = False       # the last build followed the same ratings over the same files
    over_pack: Any = frozenset()        # ids a pack over its limit can't give (_share_room)
    shares: Any = None          # {(band, tempo range): files}, when room follows your ratings
    riders: Any = None          # MPC program kit files the pool left out (_seat_kit_files)
    # set by _cluster_families
    P: Any = None               # the pool's PCA coordinates (from CLAP)
    fmax: Any = None            # the most folders
    groups: Any = None          # folders as lists of rec indexes (reshaped by _shape_folders)
    k0: Any = None              # folders the clustering made, before merges
    # set by _shape_folders
    nroots: Any = None          # numbered sets' other files in their folders
    scap: Any = None            # the most notes of one set in a folder (sibling_cap)
    ckey: Any = None            # path -> the set cap's group key
    spread: Any = None          # a pitched set's register spread, or None
    n_sib: int = 0              # set notes left out by the set cap
    # set by _describe_folders
    clusters: Any = None        # one dict a folder: idxs, traits, source, then picks and name
    dims: Any = None            # the trait vocabulary (naming_dims)
    # set by _score_name_phrases
    primary: Any = None         # the category's own phrases
    phrases: Any = None         # ...and its naming-only ones
    T: Any = None               # the phrases' unit CLAP vectors
    Zp: Any = None              # folder x phrase z-scores; -inf where a phrase can't name it
    # set by _allocate_files
    sizes: Any = None           # each folder's pool size
    allocs: Any = None          # files each folder will hold
    # set by _pick_files
    note_ids: Any = None        # one note per C: left-out id -> its keeper
    n_cloud: int = 0            # files downloaded from a cloud drive
    # set by _ready_picks
    kroot: Any = None           # out_dir/CATEGORY
    # set by _export_folders
    norm_mode: Any = None       # the export's policy (_export_policy)
    trim_lead: Any = None
    trim_tail: Any = None
    cache_hits: int = 0         # processed-audio cache hits (the summary's)
    manifest: Any = None        # the category's _manifest.json, a folder an entry
    file_entries: Any = None    # the build manifest's entries
    total: int = 0              # files written
    conv: int = 0               # files transcoded
    failed: int = 0
    n_quiet: int = 0            # picks skipped as near-silent
    quiet_ids: Any = None
    dsp_fallback: Any = None    # outputs copied verbatim after a DSP failure
    prev_names: Any = None      # source -> its file name in the previous build
    levels: Any = None          # folder -> the loudness its files are brought to (_level_folder)

    def medoid_pick(self, idxs, want):
        idxs = [i for i in idxs if self.rec[i]["id"] not in self.over_pack] if self.over_pack else idxs
        _pz = {i for i in idxs if self.rec[i].get("pin")}
        if _pz:
            return _with_pins(list(idxs), want, _pz, self.medoid_pick)
        return _stable_pick(idxs, want, self.rec, self.P)


def build_taxonomy(session, category, out_dir, rebuild_index=False, homes=None, support=None, votes=None,
                   loudness=True, return_entries=False, budget_override=None,
                   scale=None, log=print):
    """Build one CATEGORY/family/file tree under out_dir.

    loudness=False copies each pick as it is, with none of the export's audio processing.
    Only tests pass it, for fixtures that aren't real audio.
    scale: {"factor": f, "samples": n} for a library-scaled build (packs/scale.py), only ever
    given when f < 1; without it (f = 1) nothing below
    changes. Returns a summary dict, or (summary, file_entries) when return_entries is True
    (parallel builds collect entries so the parent writes the manifest once).

    The steps below run in order, each on the state the ones before it left in a _Category."""
    import time as _time
    b = _Category(session, category, out_dir, loudness, scale, log, _time.perf_counter())
    _set_budget(b, budget_override)
    _load_clap(b, rebuild_index, homes, support, votes)
    _select_pool(b)
    _read_ratings(b)
    _cluster_families(b)
    _shape_folders(b)
    _describe_folders(b)
    _score_name_phrases(b)
    _allocate_files(b)
    _pick_files(b)
    _name_folders(b)
    _seat_kit_files(b)
    _ready_picks(b)
    _export_folders(b)
    return _finish_category(b, return_entries)


def _set_budget(b: _Category, budget_override) -> None:
    """Decides the category's budget, folder minimum and ceiling (smaller at library scale)."""
    scale = b.scale
    category = b.category = b.category.upper()
    if category not in CATEGORIES:
        raise ValueError(f"unknown category {category!r}; known: {', '.join(CATEGORIES)}")
    cfg = b.cfg = CATEGORIES[category]
    budget = int(cfg.get("budget") or BUDGETS.get(category, 200))
    if budget_override is not None:          # the budget the caller worked out (library scale)
        budget = int(budget_override)
    floor = int(cfg.get("min_per_family", MIN_PER_FAMILY))
    # a folder is allocated at least FOLDER_MIN_FILES when its pool has them (a band's
    # folder minimum can keep a small folder apart)
    alloc_floor = floor if cfg.get("tempo_bands") else max(floor, FOLDER_MIN_FILES)
    ceil = int(cfg.get("max_per_family", MAX_PER_FAMILY))
    # a library-scaled build (packs/scale.py): a smaller minimum (the gates' and caps' floors
    # follow it), smaller folders and fewer of them; the budget follows the pool, below
    _f = float(scale["factor"]) if scale and float(scale.get("factor", 1)) < 1 else None
    _fmin, _bmf = FOLDER_MIN_FILES, int(cfg.get("band_min_folders", 1))
    if _f is not None:
        from ..curate_config import SCALED_FOLDER_MIN_FILES, SCALED_MIN_FILES
        b.style_budget = budget
        floor = min(floor, SCALED_MIN_FILES)
        _fmin, _bmf = SCALED_FOLDER_MIN_FILES, 1
        alloc_floor = floor if cfg.get("tempo_bands") else max(floor, _fmin)
    b.budget, b.floor, b.alloc_floor, b.ceil = budget, floor, alloc_floor, ceil
    b.f, b.fmin, b.bmf = _f, _fmin, _bmf


def _load_clap(b: _Category, rebuild_index, homes, support, votes) -> None:
    """Loads the CLAP index (rebuilt first when stale or asked) and the classifiers' homes."""
    session, log = b.session, b.log
    # Auto-refresh a stale CLAP index (embeddings added since it was built), or force
    # a rebuild when asked. Parallel --all refreshes once in the parent, so workers
    # arrive here with a fresh index and this is a no-op.
    stale, idx_n, db_n = index_stale(session)
    if stale or rebuild_index:
        from ...analysis.clap_features import build_index
        log(f"CLAP index {'stale' if stale else 'rebuild forced'} "
            f"({idx_n} indexed vs {db_n} in DB); rebuilding index...")
        build_index(session)

    ids, emb = load_index()
    # read where they are: the index stays memory-mapped and its unit rows are shared with
    # the other workers (clap_features.unit_rows), where each worker copied both
    b.emb_n = emb_n = unit_rows(emb)
    b.emb = np.asarray(emb, dtype=np.float32)
    b.id2row = id2row = {int(i): r for r, i in enumerate(ids)}

    if homes is None or support is None:
        homes, support, votes = _get_homes(session, emb_n, id2row, log, b.out_dir)
    b.votes = votes or {}
    b.homes, b.support = homes, support
    if b.category in LISTENS:            # (a parallel build's parent heard it already)
        b.ear = hear(session, emb_n, id2row, log)


def _select_pool(b: _Category) -> None:
    """Fetches the category's candidates and runs _select_records; under the minimum it writes
    the why log and raises TooFewSamples."""
    session, category, cfg, homes, floor, log = b.session, b.category, b.cfg, b.homes, b.floor, b.log
    rows = b.rows = _fetch_rows(session, cfg, category)
    _why, _gate = {}, {}
    b.why = _why
    if cfg["kind"] in ("oneshot", "loop") and homes:
        # samples routed here from another classifier bucket (keys chords -> STABS)
        _have = {r.id for r in rows}
        _extra = sorted(sid for sid, h in homes.items() if h == category and sid not in _have)
        if _extra:
            rows = b.rows = _sort_rows(rows + _fetch_rows_by_id(session, _extra))
    else:
        _extra = []
    _xs = set(_extra)
    # the previous build's files here, whose leaving the why log explains (sticky or not)
    _prev_all = b.prev_all = _previous_sources(category)
    rec, fm, stats = _select_records(rows, cfg, b.emb_n, b.id2row, homes, b.support, category,
                                     # (chord stabs are STABS' own, not a routed share)
                                     routed_ids={r.id for r in rows if r.id in _xs and not cfg.get("claims") and not (
                                         (category == "STABS" and stab_named(r.filename))
                                         or (category == SCRATCH_HOME and scratch_named(r.filename, r.rel_path))
                                         or drum_named_in(r.filename, r.rel_path or r.path, canonical_of(r),
                                                           as_list(r.ableton_tags)) == category)},
                                     wave_hashes=_wave_hashes(session),
                                     mirrors=_mirror_dups(session),
                                     floor=floor, why=_why, gate=_gate, prev=set(_prev_all.values()),
                                     ear=b.ear, places=None if b.f is not None else b.budget)
    # a program kit's files the pool left out wait until its picks are made (_seat_kit_files)
    b.riders = [d for d in rec if d.get("rider")]
    rec = [d for d in rec if not d.get("rider")] if b.riders else rec
    b.rec, b.fm, b.stats = rec, fm, stats
    n = b.n = len(rec)
    # each CLAP-gated candidate's scores, for `fourier why` (a gated category only)
    _gate_doc = b.gate_doc = dict(gate={str(k): v for k, v in _gate.items()},
                                  gate_min=cfg.get("break_min", 0.30)) if _gate else {}
    if n < floor:
        _prev_ids = _why_prev(session, category, _prev_all, rows, _why, homes)
        _why_doc = left_out_doc(category, "too_few", n, floor, stats, _why, **_gate_doc,
                                **({"prev": _prev_ids} if _prev_ids else {}))
        why_log.write(b.out_dir, category, _why_doc)
        raise TooFewSamples(f"{category}: {too_few_line(_why_doc)}")
    if b.f is not None:
        from ..scale import category_budget
        b.budget = category_budget(b.budget, b.f, n)
    # files the previous build kept here stay while they're still in the pool (_stable_pick)
    _prev_srcs = b.prev_srcs = set().union(*_previous_families(category).values()) \
        if _previous_families(category) else set()
    for r in rec:
        r["incumbent"] = r["path"] in _prev_srcs or bool(r.get("in_for"))      # (listen._hand_over)
    log(f"{category}: {n} samples ({stats['twins']} twins collapsed, "
        f"{stats.get('near_dup', 0)} near-dups pruned"
        + (f", {stats['note_gated']} out-of-range notes dropped" if stats.get('note_gated') else "")
        + (f", {stats['loop_gated']} mislabeled loops dropped" if stats.get('loop_gated') else "")
        + (f", {stats['chain_gated']} sample chains dropped" if stats.get('chain_gated') else "")
        + (f", {stats['nondrum_gated']} non-drum loops dropped" if stats.get('nondrum_gated') else "")
        + (f", {stats['phrase_out']} phrases left to {PHRASES_CATEGORY}" if stats.get('phrase_out') else "")
        + (f", {stats['not_phrase']} non-phrases dropped" if stats.get('not_phrase') else "")
        + (f", {stats['pinned']} pinned Keeps" if stats.get('pinned') else "")
        + (f", {stats['mirror_copies']} mirror copies" if stats.get('mirror_copies') else "")
        + (f", {stats['style_excluded']} off-style loops" if stats.get('style_excluded') else "")
        + (f", {stats['soft_layers']} soft layers" if stats.get('soft_layers') else "")
        + (f", {stats['gated_out']} loops gated out" if cfg["kind"] == "loop" else "")
        + (f", {stats['too_harmonic']} too harmonic" if stats.get("too_harmonic") else "")
        + (f", {stats['clap_readmitted']} gated loops readmitted to reach the minimum of {floor}"
           if stats.get("clap_readmitted") else "")
        + (f", {stats['too_harmonic_readmitted']} too-harmonic loops readmitted to reach the minimum "
           f"of {floor}" if stats.get("too_harmonic_readmitted") else "") + ")")

    if cfg.get("tempo_bands"):
        _ts = Counter(r.get("bpm_src") or "unknown" for r in rec)
        log(f"{category} tempo: " + ", ".join(f"{k} {v}" for k, v in _ts.most_common()))


def _read_ratings(b: _Category) -> None:
    """Works out what your ratings say about the pool's other files (taste.py): each one's
    chance of a 3 or 4, which the tempo ranges' shares and the picks follow. Drum loops only: a
    loop's tempo range stays put from build to build, where a folder's edges move."""
    if not b.cfg.get("tempo_bands") or b.cfg.get("band_share"):
        return
    rated, stars = rated_records(b.session, b.category, b.homes, b.support, b.id2row)
    if not rated:
        return
    # the last build's files answer to new ratings once. With the same ones they all stay, and over
    # the same candidates, slow share and styles (before any gate: which near-copy stands for a pair follows the last
    # build) a rebuild moves nothing
    _hash = lambda x: hashlib.sha256(repr(sorted(x)).encode()).hexdigest()[:16]  # noqa: E731
    said_so = ([f"slow {SLOW_LOOP_SHARE}"] if SLOW_LOOP_SHARE else []) + ([f"styles {sorted(LOOP_STYLES.items())}"] if LOOP_STYLES else [])
    ratings, pool = _hash(zip((r["path"] for r in rated), map(int, stars))), _hash([r.path for r in b.rows] + said_so)
    was = _previous_ratings(b.category)
    if was.get("ratings") == ratings:
        b.settled = was.get("pool") == pool
        for r in b.rec:
            r["settled"] = r["incumbent"]
        if b.settled and b.f is not None and was.get("budget"):
            b.budget = int(was["budget"])       # (a scaled one follows the gated pool's size)
    said = read_ratings(b.rec, rated, stars, b.emb_n, b.budget)
    b.taste = said is not None
    if said:
        b.ratings, b.pool = ratings, pool
        b.log(f"{b.category}: {said}")


def _share_room(b: _Category, band_min) -> None:
    """When room follows your ratings, before the folders are made: puts each loop in its tempo
    range (`zone`), marks the loops a pack over its limit can't give (b.over_pack,
    taste.seat_packs) and shares the budget by range (b.shares)."""
    cfg, rec = b.cfg, b.rec
    whole, zones = set(cfg.get("keep_all_bands") or ()), {}
    for band in BAND_ORDER[cfg["band"]]:
        idx = [i for i, r in enumerate(rec) if r.get("band") == band]
        got = _tempo_band_groups([rec[i].get("bpm_fold") or rec[i]["bpm"] for i in idx], _edges(cfg, band), band_min(idx))
        for z, members in enumerate(got if idx else ()):
            zones[(band, z)] = [idx[q] for q in members]
            for q in members:
                rec[idx[q]]["zone"] = (band, z)
    limit = pack_limit(pack_supply(rec), b.budget)
    over = b.why["pack_capped"] = seat_packs(rec, b.emb_n, limit, whole)
    b.over_pack, b.stats["pack_capped"] = set(over), len(over)
    if over:
        packs = sorted(set(over.values()))
        b.log(f"{b.category}: at most {limit} files a pack, so {len(over)} loops of {', '.join(packs[:3])}"
              + (f" and {len(packs) - 3} more" if len(packs) > 3 else "") + " sit out")
    can = {z: _open(b, m) for z, m in zones.items()}
    floor = 1 if b.f is not None else b.alloc_floor
    room, weights = {z: len(m) for z, m in can.items()}, {z: sum(rec[i]["weight"] for i in m) for z, m in zones.items()}
    least = {z: max(floor, sum(bool(rec[i].get("pin")) or _held(rec[i]) for i in m)) for z, m in can.items()}
    if SLOW_LOOP_SHARE and b.f is None:
        least = _slow_least(rec, zones, can, least, {z for z in zones if z[0] in whole}, b.budget)
    b.shares = _share_ranges(room, weights, least, {z for z in zones if z[0] in whole}, b.budget)


def _slow_least(rec, zones, can, least, whole, budget) -> dict:
    """The least places of each tempo range, the slow ones' raised to SLOW_LOOP_SHARE of the budget together:
    first the places the previous build's loops there hold. A range is slow when half its loops are."""
    bpm = lambda z: [rec[i].get("bpm_fold") or rec[i].get("bpm") for i in zones[z]]    # noqa: E731
    slow = sorted((z for z in zones if z not in whole and can[z] and None not in bpm(z) and np.median(bpm(z)) < SLOW_LOOP_BPM), key=str)
    free = budget - sum(len(can[z]) for z in zones if z in whole)
    others = sum(min(least[z], len(can[z])) for z in zones if z not in whole and z not in slow)
    want = max(0, min(int(round(min(1.0, SLOW_LOOP_SHARE) * free)), free - others))
    held = [max(least[z], sum(bool(_stays(rec[i])) for i in can[z])) for z in slow]
    got = _divide_range(want, [len(can[z]) for z in slow], held, [least[z] for z in slow], 0, budget)
    return {**least, **{z: max(least[z], n) for z, n in zip(slow, got)}}


def _edges(cfg, band):
    return cfg.get("band_tempo", {}).get(band, cfg["tempo_bands"])


def _cluster_families(b: _Category) -> None:
    """Clusters the pool into folders by sound (PCA of CLAP): per band, per tempo band, or
    whole, seeded with the previous build's folders."""
    from sklearn.decomposition import PCA
    category, cfg, rec, budget, floor, ceil, _f = b.category, b.cfg, b.rec, b.budget, b.floor, b.ceil, b.f
    _bmf = b.bmf
    R = np.array([r["row"] for r in rec])
    ncomp = min(50, max(2, len(R) - 1), b.emb.shape[1])
    with _limit_threads():
        P = b.P = PCA(n_components=ncomp, svd_solver="full", random_state=CURATION_SEED).fit_transform(b.emb[R])
    fmax = int(cfg.get("folder_max", FOLDER_MAX))
    kmax = min(int(cfg.get("kmax", 30)), fmax)
    if _f is None:
        kmax = _folder_kmax(kmax, budget, len(rec))
        kmin = _family_kmin(budget, ceil, int(cfg.get("kmin", 8)), kmax, n=len(rec), floor=floor)
    else:
        from ..scale import family_count, tempo_band_min
        kmax = kmin = fmax = family_count(budget, len(rec), kmax)
        b.log(f"{category}: budget {budget} (the style's {b.style_budget} at library scale "
              f"{_f:.2g}), minimum {floor}, {kmax} folder{'s' if kmax != 1 else ''}")
    b.fmax = fmax
    if cfg.get("band") == "fx":
        _resolve_misc_fx(rec, b.emb_n)
    _pos_of = {r["path"]: i for i, r in enumerate(rec)}
    _prev_members = [[_pos_of[s_] for s_ in srcs if s_ in _pos_of]
                     for _, srcs in sorted(_previous_families(category).items())]

    def _seeds(idx):
        """(centroids, folder per position of idx or -1) of the previous build's folders that
        sit (mostly) within idx, or None."""
        pos = {i: q for q, i in enumerate(idx)}
        cs, fixed = [], np.full(len(idx), -1)
        for mem in _prev_members:
            m = [i for i in mem if i in pos]
            if len(m) >= 3 and len(m) >= 0.5 * len(mem):
                for i in m:
                    fixed[pos[i]] = len(cs)
                cs.append(P[m].mean(0))
        return (np.array(cs), fixed) if cs else None
    # (a scaled build's tempo ranges hold fewer loops)
    # (a band kept whole that is told where to split splits there, with room for every file of it)
    _split = {z for z in cfg.get("keep_all_bands") or () if len(_edges(cfg, z)) > 2}

    def _band_min(idx):
        if not idx:
            return TEMPO_BAND_MIN
        band = rec[idx[0]].get("band")
        least = TEMPO_BAND_MIN if _f is None else tempo_band_min(
            len(idx), budget * (cfg.get("band_share") or {}).get(band, len(idx) / len(rec)))
        return min(least, b.fmin) if band in _split else least
    if b.taste:
        _share_room(b, _band_min)
    if cfg.get("band"):
        # bands used differently on the device (closed vs open hats, impacts vs foley,
        # full breaks vs tops, notes vs chords, single cycles vs tables) are clustered
        # on their own, so a folder is one or the other: CLAP alone groups by timbre
        groups, gkeys, k0 = [], [], 0
        for band in BAND_ORDER[cfg["band"]]:
            idx = [i for i, r in enumerate(rec) if r.get("band") == band]
            if not idx:
                continue
            share = len(idx) / len(rec)
            if cfg.get("band_share"):
                # fixed shares: folders (and files, below) follow what the band is for,
                # not how big its pool happens to be
                share = cfg["band_share"].get(band, share)
            if band in _split:          # by tempo alone, no folder over the ceiling: every file keeps its place
                bpm = lambda i: float(rec[i].get("bpm_fold") or rec[i]["bpm"] or 0)     # noqa: E731
                for g in _tempo_band_groups([rec[i].get("bpm_fold") or rec[i]["bpm"] for i in idx], _edges(cfg, band), _band_min(idx)):
                    some = sorted((idx[q] for q in g), key=lambda i: (bpm(i), i))
                    parts = int(np.ceil(len(some) / max(ceil, 1)))
                    groups.extend(sorted(int(i) for i in part) for part in np.array_split(some, parts))
                    gkeys.extend([None] * parts); k0 += parts
                continue
            if cfg.get("tempo_bands"):
                sub, k = _cluster_by_tempo(P[idx], [rec[i].get("bpm_fold") or rec[i]["bpm"] for i in idx],
                                           _edges(cfg, band), floor,
                                           kmax=max(1, int(round(kmax * share))),
                                           kmin=max(1, int(round(kmin * share))),
                                           kdiv=cfg.get("kdiv", 800),
                                           files=budget * share if cfg.get("tempo_folder_files") else None,
                                           per_folder=cfg.get("tempo_folder_files"),
                                           shares=[n for z, n in sorted(b.shares.items(), key=lambda x: x[0][1])
                                                   if z[0] == band] if b.taste else None,
                                           seedfn=lambda loc, idx=idx: _seeds([idx[q] for q in loc]),
                                           band_min=_band_min(idx))
                groups.extend([[idx[i] for i in g] for g in sub]); k0 += k
                gkeys.extend([None] * len(sub))       # tempo folders: never merged across tempos
                continue
            kb = max(1, min(max(int(round(kmax * share)), _bmf),
                            len(idx) // max(floor, 1)))
            if kb <= 1:
                groups.append(idx); gkeys.append(band); k0 += 1
                continue
            sub, k = _cluster(P[idx], kmax=kb, kmin=min(kb, max(1, int(round(kmin * share)))),
                              kdiv=cfg.get("kdiv", 800), init=_seeds(idx))
            groups.extend([[idx[i] for i in g] for g in sub]); gkeys.extend([band] * len(sub)); k0 += k
        # per-band rounding (at least one folder a band) can overshoot the cap
        groups = _cap_folders(groups, gkeys, P, fmax, _bmf)
    elif cfg.get("tempo_bands"):
        groups, k0 = _cluster_by_tempo(P, [r.get("bpm_fold") or r["bpm"] for r in rec],
                                       cfg["tempo_bands"], floor,
                                       kmax=kmax, kmin=kmin, kdiv=cfg.get("kdiv", 800), seedfn=_seeds,
                                       band_min=None if _f is None else tempo_band_min(len(rec), budget))
    else:
        groups, k0 = _cluster(P, kmax=kmax, kmin=kmin, kdiv=cfg.get("kdiv", 800),
                              init=_seeds(list(range(len(rec)))))
    b.groups, b.k0 = groups, k0


def _shape_folders(b: _Category) -> None:
    """Leaves out repeated round robins and a set's extra notes, merges folders too small to
    keep, and splits one the budget would fill to the ceiling from a far bigger pool."""
    category, cfg, rec, groups, P, log = b.category, b.cfg, b.rec, b.groups, b.P, b.log
    budget, alloc_floor, ceil, _fmin, _bmf = b.budget, b.alloc_floor, b.ceil, b.fmin, b.bmf
    # a numbered set's other files in its folder (identity.number_sets reads the whole folder)
    _nroots = b.nroots = _folder_number_roots(b.session, [r["path"] for r in rec]) \
        if category in RETUNE_CATS or category in SIBLING_SETS_ONLY else {}
    groups, _n_rr = _one_per_round_robin(groups, rec)
    if _n_rr:
        log(f"{category}: {_n_rr} round robins of a note and velocity already here left out")
    _scap = b.scap = sibling_cap(category)
    # the set cap's groups (identity.cap_key: true sets only in the drum categories)
    _numbered = _id.number_sets(_number_items([(r["path"], _number_root(r)) for r in rec], _nroots)) \
        if category in SIBLING_SETS_ONLY else {}
    _ckey = b.ckey = lambda p: _id.cap_key(p, category, _numbered)  # noqa: E731
    _spread = b.spread = SET_SPREAD_RANGE if category in RETUNE_CATS else None     # a pitched sample's register
    n_sib = 0
    if category in SIBLING_CAP_CATS:
        _before = sum(map(len, groups))
        groups = [_cap_siblings(g, rec, cap=_scap, key=_ckey, spread=_spread, why=b.why.setdefault("sibling_capped", {}))
                  for g in groups]
        n_sib = _before - sum(map(len, groups))
    b.n_sib = n_sib
    if not cfg.get("tempo_bands"):
        # a folder under FOLDER_MIN_FILES merges into the nearest folder of its band
        _gb = [Counter(rec[i].get("band") for i in g).most_common(1)[0][0] if g else None for g in groups]
        _ng = len(groups)
        groups = _merge_small_groups(groups, _gb, P, _fmin, _bmf)

        # ...and so does one the budget would give fewer files than that (its pool may
        # clear the bar while its allocation doesn't)
        def _planned(gs, bs):
            sz = [len([i for i in g if rec[i]["clip"] == 0]) or len(g) for g in gs]
            spread = even.places(rec, gs, bs, category, budget, alloc_floor, ceil, sz)
            if spread is not None:
                return spread
            if cfg.get("band_share"):
                return _allocate_banded(sz, bs, cfg["band_share"], budget, alloc_floor, ceil)
            return _allocate_budget(sz, budget, alloc_floor, ceil)
        _gb = [Counter(rec[i].get("band") for i in g).most_common(1)[0][0] if g else None for g in groups]
        groups = _merge_small_groups(groups, _gb, P, _fmin, _bmf, measure=_planned)
        # a folder the budget fills to the ceiling from a pool far bigger splits in two
        # (rather than sitting at the cap next to much smaller siblings)
        groups = _split_capped_groups(groups, P, _planned, ceil, b.fmax, rec)
        if len(groups) < _ng:
            log(f"{category}: {_ng - len(groups)} folder(s) under {_fmin} files merged into a neighbor")
    b.groups = groups


def _describe_folders(b: _Category) -> None:
    """Re-applies the set cap in each folder (its notes left out count in n_sib), then measures
    each folder for its name: mean traits, tune, tempo, the main pack, instrument or band, and
    ranks the traits across folders."""
    category, cfg, rec, fm = b.category, b.cfg, b.rec, b.fm
    dims = naming_dims(category, cfg)
    clusters = b.clusters = []
    for idxs in b.groups:
        if category in SIBLING_CAP_CATS:
            _before = len(idxs)
            idxs = _cap_siblings(idxs, rec, cap=b.scap, key=b.ckey, spread=b.spread, why=b.why["sibling_capped"])
            b.n_sib += _before - len(idxs)
        c = dict(idxs=idxs)
        for key in ["br", "atk", "dec", "sub", "noi", "har", "cr"]:
            c[key] = float(np.mean([rec[i][key] for i in idxs]))
        tv = [rec[i]["tune"] for i in idxs if rec[i]["tune"] is not None]
        c["tune"] = float(np.median(tv)) if len(tv) >= 5 else None
        # medians for the envelope words' absolute gates (naming.TRAIT_GATES)
        _dv = [rec[i].get("dur") for i in idxs if rec[i].get("dur") is not None]
        c["med"] = dict(atk=float(np.median([rec[i]["atk"] for i in idxs])),
                        dur=float(np.median(_dv)) if _dv else None)
        bpms = [rec[i].get("bpm_fold") or rec[i]["bpm"] for i in idxs if rec[i]["bpm"] is not None]
        c["bpm"] = float(np.median(bpms)) if len(bpms) >= (1 if cfg.get("tempo_bands") else 4) else None
        c["bpm_range"] = [int(round(min(bpms))), int(round(max(bpms)))] if bpms else None
        c["free_tempo"] = bool(cfg.get("tempo_bands")) and not bpms
        c["band"] = None
        cnt = Counter(rec[i]["pack"] for i in idxs); topp, tv2 = cnt.most_common(1)[0]
        c["share"] = tv2 / len(idxs)
        c["source"] = topp if (c["share"] >= NAME_SHARE and (topp in fm or topp in NAMEABLE_EXTRA)) else None
        if cfg["kind"] == "instrument" and not cfg.get("clap_source"):
            if cfg.get("ableton_any"):
                # name each family by its dominant orchestral instrument (violin, cello,
                # classical-guitar, ...) rather than the pack it came from
                lab, ln = _top_instrument([rec[i] for i in idxs], cfg)
                c["source"] = _instrument_label(topp) if lab is None else lab if ln / len(idxs) >= INSTRUMENT_NAMED_MIN else None
            else:
                c["source"] = _instrument_label(topp)
        if cfg.get("name_instruments"):
            _lab = _phrase_inst_label if cfg["name_instruments"] == "phrase" else mallet_label
            ic = Counter(_lab(os.path.basename(rec[i]["path"] or ""), rec[i].get("ab"))
                         for i in idxs)
            lab, ln = max(((k, v) for k, v in ic.items() if k), key=lambda kv: (kv[1], kv[0]),
                          default=(None, 0))
            c["inst"] = lab if ln / len(idxs) >= 0.5 else None
        if cfg.get("band"):
            c["band"] = Counter(rec[i].get("band") for i in idxs).most_common(1)[0][0]
            c["band_type"] = cfg["band"]
        if cfg["kind"] == "waves":
            srcs = Counter(rec[i].get("wave_src") for i in idxs)
            s0, sn = srcs.most_common(1)[0]
            c["source"] = s0 if s0 and sn / len(idxs) >= 0.5 else None
        if cfg.get("clap_source"):
            c["source"] = None
        clusters.append(c)
    if b.n_sib:
        b.log(f"{category}: {b.n_sib} extra notes of multisample sets left out (at most {b.scap} a set a folder)")
    _rank_traits(clusters, dims, cfg["kind"])
    b.dims = dims


def _top_instrument(files, cfg) -> tuple[str | None, int]:
    """(the orchestral instrument most of these files are, as a folder name says it, how many are), or (None, 0)."""
    tc = Counter(re.sub(r"[^a-z0-9]+", "-", lab.lower()).strip("-") for lab in (acoustic_label(d, cfg["ableton_any"]) for d in files) if lab)
    return max(tc.items(), key=lambda kv: kv[1], default=(None, 0))


def _score_name_phrases(b: _Category) -> None:
    """Scores each folder against the category's CLAP phrases (z-scored across folders), and
    rules out the phrases that don't fit a folder's band, keys or excluded words."""
    category, cfg, rec, clusters, emb_n = b.category, b.cfg, b.rec, b.clusters, b.emb_n
    # CLAP distinctive-phrase anchoring (z-scored across clusters). The category's
    # gating/anchor phrases plus naming-only ones (NAME_PHRASES never affect selection).
    primary = b.primary = list(dict.fromkeys(cfg["phrases"]))
    phrases = b.phrases = primary + [p for p in NAME_PHRASES.get(category, []) if p not in primary]
    T = np.stack([prompts.embed_text(p) for p in phrases])
    T = b.T = T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-9)
    cents = np.array([emb_n[[rec[i]["row"] for i in c["idxs"]]].mean(0) for c in clusters])
    cents = cents / (np.linalg.norm(cents, axis=1, keepdims=True) + 1e-9)
    S = cents @ T.T
    Zp = b.Zp = (S - S.mean(0)) / (S.std(0) + 1e-9)
    _ks = [np.mean([bool(KEYBOARD_NAME_RE.search(os.path.basename(rec[i]["path"] or "")))
                    for i in c["idxs"]]) for c in clusters]
    Zp[_keys_phrase_mask(_ks, phrases)] = -np.inf
    if cfg.get("band"):
        # a band's folders are only named by phrases that fit the band
        for j, c in enumerate(clusters):
            Zp[j, [not _band_phrase_ok(cfg["band"], c.get("band"), p) for p in phrases]] = -np.inf
    if category in KEYS_EXCLUDE:
        # keys can't live here, so a keys phrase would mislabel (a piano phrase on a
        # folder of basic waveforms)
        Zp[:, _keys_phrase_cols(phrases)] = -np.inf
    if NAME_EXCLUDE_WORDS.get(category):
        _xw = NAME_EXCLUDE_WORDS[category]
        Zp[:, [bool(set(re.split(r"[^a-z0-9]+", p.lower())) & _xw) for p in phrases]] = -np.inf


def _open(b: _Category, idxs) -> list:
    """The files among idxs a pick can take when room follows your ratings: no pack's over its
    limit (b.over_pack) and none clipped, Keeps aside."""
    return [i for i in idxs if b.rec[i]["id"] not in b.over_pack and (b.rec[i]["clip"] == 0 or b.rec[i].get("pin"))]


def _places_by_range(b: _Category) -> list:
    """Each folder's places when room follows your ratings: the tempo ranges divide their shares
    (_share_room) among their folders, and hand on what those can't hold. Loops rated 2 get only
    the places the others leave empty. With nothing new since the last build, its places."""
    rec, ceil, total = b.rec, b.ceil, sum(b.shares.values())
    all_ = [_open(b, c["idxs"]) for c in b.clusters]
    some = [[i for i in x if rec[i].get("level") != "fine"] for x in all_]
    count = lambda xs, key: [sum(bool(rec[i].get(key)) for i in x) for x in xs]
    weigh = lambda xs: [sum(rec[i]["weight"] for i in x) for x in xs]
    if b.settled:
        held = count(all_, "incumbent")
        return _divide_range(total, [max(len(x), h) for x, h in zip(some, held)], held, count(all_, "pin"), 0, ceil)
    held, pins, out = count(some, "incumbent"), count(some, "pin"), [0] * len(some)
    mine = [sum(_held(rec[i]) for i in x) for x in some]
    for z, want in b.shares.items():
        js = [j for j, c in enumerate(b.clusters) if rec[c["idxs"][0]]["zone"] == z]
        got = _divide_range(want, [len(some[j]) for j in js], [held[j] for j in js], [pins[j] for j in js],
                            1 if b.f is not None else b.alloc_floor, ceil, [mine[j] for j in js])
        for j, x in zip(js, got):
            out[j] = x
    for xs in (some, all_):
        out = _hand_on(out, total, [min(ceil, len(x)) for x in xs], count(xs, "incumbent"), weigh(xs))
    return out


def _allocate_files(b: _Category) -> None:
    """Splits the category's budget across its folders by size (or band share), keeping bands
    whole where asked and leaving room for the previous build's files."""
    cfg, rec, clusters, budget, alloc_floor, ceil, floor = b.cfg, b.rec, b.clusters, b.budget, b.alloc_floor, \
        b.ceil, b.floor
    # budget distribution: split the category budget across families by cluster size
    _sizes = b.sizes = [len([i for i in c["idxs"] if rec[i]["clip"] == 0]) or len(c["idxs"]) for c in clusters]
    _spread = None if b.taste else even.places(rec, [c["idxs"] for c in clusters], [c.get("band") for c in clusters], b.category,
                                               budget, alloc_floor, ceil, _sizes)
    if b.taste:
        _allocs = _places_by_range(b)
    elif _spread is not None:
        _allocs = _spread
    elif cfg.get("band_share"):
        _inc = ([sum(1 for i in c["idxs"] if rec[i].get("incumbent") and rec[i]["clip"] == 0) for c in clusters]
                if b.prev_srcs else None)
        _allocs = _allocate_banded(_sizes, [c.get("band") for c in clusters], cfg["band_share"],
                                   budget, alloc_floor, ceil, prefer=_inc)
    else:
        _allocs = _allocate_budget(_sizes, budget, alloc_floor, ceil)
    if cfg.get("keep_all_bands") and not b.taste:
        # a band kept whole (DRUMLOOPS' classic breaks): every file of it, the rest of the
        # budget shrinking to match, largest folders first
        keep_b = set(cfg["keep_all_bands"])
        for j, c in enumerate(clusters):
            if c.get("band") in keep_b:
                _allocs[j] = min(_sizes[j], ceil)
        others = [j for j, c in enumerate(clusters) if c.get("band") not in keep_b]
        while sum(_allocs) > budget and others:
            j = max(others, key=lambda j: (_allocs[j], -j))
            if _allocs[j] <= floor:
                break
            _allocs[j] -= 1
    if b.f is not None:
        # a scaled budget can be smaller than its folders' floors add up to (a band keeps its
        # folder): the largest folders give way, never below a file
        while sum(_allocs) > budget:
            j = max(range(len(_allocs)), key=lambda j: (_allocs[j], -j))
            if _allocs[j] <= 1:
                break
            _allocs[j] -= 1

    if b.prev_srcs and not b.taste and _spread is None:    # (a spread counts them already)
        _allocs = _allocs_for_incumbents(_allocs, clusters, rec, _sizes, alloc_floor, ceil,
                                         keep_bands=set(cfg.get("keep_all_bands") or ()))
    b.allocs = _allocs


def _pick_files(b: _Category) -> None:
    """Picks each folder's files (medoids, Keeps first), then leaves out copies and, in a
    retuned set, a second note on one C, picking again until nothing moves."""
    category, cfg, rec, clusters, _allocs, emb_n, stats = b.category, b.cfg, b.rec, b.clusters, b.allocs, \
        b.emb_n, b.stats
    _why, log, medoid_pick = b.why, b.log, b.medoid_pick
    # the files each folder will hold; its name is judged on these (what you'll browse)
    for c, want in zip(clusters, _allocs):
        c["_pick"] = medoid_pick(c["idxs"], want)
    # every keeper either step names stays picked through the other's and later rounds' new picks
    _hold: set = set()
    _n_cloud = _drop_copies(clusters, _allocs, rec, emb_n, cfg, medoid_pick, stats, _why,
                            log=lambda m: log(f"{category}: {m}"), hold=_hold)
    _note_ids: dict = {}
    if category in SIBLING_CAP_CATS and category in RETUNE_CATS:
        # one note per set and C among the picks, so a note leaves only for one that ships; the
        # folders that picked again are checked for copies in turn, and their new picks for notes
        for _ in range(5):
            _n_rt = _one_note_per_c_picked(clusters, _allocs, rec, medoid_pick,
                                           why=_why.setdefault("one_note_per_c", {}), roots=b.nroots,
                                           ids=_note_ids, hold=_hold)
            if not _n_rt:
                break
            log(f"{category}: {_n_rt} notes of multisample sets left out (retuned onto a C the set already plays)")
            _before = {i for c in clusters for i in c["_pick"]}
            _n_cloud += _drop_copies(clusters, _allocs, rec, emb_n, cfg, medoid_pick, stats, _why,
                                     log=lambda m: log(f"{category}: {m}"), hold=_hold)
            if {i for c in clusters for i in c["_pick"]} == _before:
                break
        # (each left-out file points at the pick its keepers' chain ends on)
        _settle_keepers(_why, _note_ids, rec, {rec[i]["id"] for c in clusters for i in c["_pick"]}, stats)
    b.n_cloud, b.note_ids = _n_cloud, _note_ids
    if b.prev_srcs:
        _kept = sum(1 for c in clusters for i in c["_pick"] if rec[i]["incumbent"])
        _avail = sum(1 for r in rec if r["incumbent"])
        _infold = sum(1 for c in clusters for i in c["idxs"] if rec[i]["incumbent"])
        _slots = sum(min(a, sum(1 for i in c["idxs"] if rec[i]["incumbent"])) for c, a in zip(clusters, _allocs))
        log(f"{category}: kept {_kept} of the previous build's {len(b.prev_srcs)} files "
            f"({_avail} still in the pool, {_infold} in folders, {_slots} with a slot)")


def _name_folders(b: _Category) -> None:
    """Gathers sets into one folder, then names each folder: its drum or synth machine, the
    phrases its picks support, its played note, and a previous build's name where it sticks."""
    category, cfg, rec, clusters, emb_n, log = b.category, b.cfg, b.rec, b.clusters, b.emb_n, b.log
    T, Zp, phrases = b.T, b.Zp, b.phrases
    if category not in SET_TOGETHER_SKIP:
        # (one named patch's takes too, in the drum categories: a superset of the cap's groups,
        # so a move never puts a set over its cap)
        _n_set = _gather_sets(clusters, rec, b.ceil, min_left=b.fmin,
                              set_cap=sibling_cap(category) if category in SIBLING_CAP_CATS else None)
        if _n_set:
            log(f"{category}: {_n_set} set member(s) moved to their set's folder")
    # a drum folder is named for its drum machine when most of its files come from one
    if category in DRUM_MACHINE_CATS:
        for c in clusters:
            _pk = c["_pick"] or c["idxs"]
            _ml = Counter(_machine_label(rec[i]["path"]) for i in _pk)
            _ml.pop(None, None)
            if _ml:
                lab, n_ = max(_ml.items(), key=lambda kv: (kv[1], kv[0]))
                if n_ / len(_pk) >= MACHINE_SHARE:
                    c["inst"] = f"{lab} {CATEGORY_NOUN.get(category, category.lower())}"
    if category in SYNTH_MACHINE_CATS:
        for c in clusters:
            _pk = c["_pick"] or c["idxs"]
            for lab, _rx in _SYNTH_MACHINE_RX:
                if sum(bool(_rx.search(rec[i]["path"] or "")) for i in _pk) / len(_pk) >= MACHINE_SHARE:
                    c["inst"] = lab
                    break
    if category in INSTRUMENT_NAMED and cfg["kind"] == "instrument" and cfg.get("ableton_any") and not cfg.get("clap_source"):
        for c in clusters:              # (what its picks are, where its pool can be something else)
            _pk = c["_pick"] or c["idxs"]
            lab, n_ = _top_instrument([rec[i] for i in _pk], cfg)
            if lab or _top_instrument([rec[i] for i in c["idxs"]], cfg)[0]:
                c["source"] = lab if n_ / len(_pk) >= INSTRUMENT_NAMED_MIN else None
    if category in INSTRUMENT_NAMED:
        for c in clusters:              # (a folder of violins and cellos is "strings", whatever its sound is like)
            files = [library_rel(rec[i]["path"] or "") + " | " + " ".join(rec[i].get("ab") or []) for i in c["_pick"] or c["idxs"]]
            if not c.get("source") and not c.get("inst"):
                c["mostly"] = next((w for w in INSTRUMENT_NAMED_AFTER if w != c.get("band") and _backed(w, files, category)), None)
    # a phrase names a folder only if it describes most of its files, and a genre or
    # drum-machine word only if the files' paths say so too (curate_config NAME_SUPPORT_MIN)
    for j, c in enumerate(clusters):
        V = emb_n[[rec[i]["row"] for i in c["_pick"] or c["idxs"]]]
        sup = _phrase_support(V, T, np.ones(len(phrases), bool) if category in NAME_SUPPORT_FULL
                              else np.isfinite(Zp[j]))
        c["_support"] = sup
        rels = [genre_evidence(category, library_rel(rec[i]["path"] or ""),
                               rec[i].get("bpm_fold") or rec[i].get("bpm"), rec[i].get("band"))
                for i in c["_pick"] or c["idxs"]]
        texts = [library_rel(rec[i]["path"] or "") + " | " + " ".join(rec[i].get("ab") or [])
                 for i in c["_pick"] or c["idxs"]]
        for q, share in sup.items():
            if share < NAME_SUPPORT_MIN or any(
                    np.mean([bool(rx.search(r)) for r in rels]) < GENRE_SUPPORT_MIN
                    for rx in _genre_backers(phrases[q])) or not _backed(phrases[q], texts, category):
                Zp[j, q] = -np.inf
    if category in RETUNE_CATS:
        for c in clusters:
            c["tune"] = _folder_played_note([rec[i] for i in c["_pick"] or c["idxs"]])
    name_families(clusters, category, cfg, Zp, phrases, dims=b.dims,
                  n_primary=len(b.primary))
    n_sticky = _apply_sticky_names(clusters, category, rec, cfg)
    if n_sticky:
        log(f"{category}: {n_sticky} folder name(s) kept from the previous build")
    for c in clusters:
        _q = phrases.index(c["clap_phrase"]) if c.get("clap_phrase") else None
        c["clap_support"] = round(c["_support"].get(_q, 0.0), 2) if _q is not None else None


def _seat_kit_files(b: _Category) -> None:
    """Puts an MPC program kit's files (curate/gate.py _program_kit_files) the folders didn't
    pick on top of a folder's picks, as riders: they hold no seat, cap or budget, are named
    last and stay out of the folder's level median, so the folders' other files are what
    they'd be without the program. A hit rides in the folder its pool file was clustered
    into, else the one of its band whose picks sound most like it (CLAP); a take rides with its hit, and
    is a take (`take_of`) only then: a take the folders picked is an ordinary file. One only
    the length cap left out (curate/gate.py _kit_file_too_long, `dur_cap`) is exported cut to
    the cap (why: cut). A file with no such folder, or whose folder is full (MAX_PER_FAMILY),
    is left out (why: kit_unseated)."""
    from ..mpc import path_key
    rec, clusters = b.rec, b.clusters
    kit = [i for i, d in enumerate(rec) if d.get("program") or d.get("kit_take")]
    if not kit and not b.riders:
        return
    picked = {i for c in clusters for i in c["_pick"]}
    home = {i: c for c in clusters for i in c["idxs"]}
    out = b.why.setdefault("kit_unseated", {})
    live = [c for c in clusters if c["_pick"]]
    cent = None

    def nearest(d):
        nonlocal cent
        if not live:
            return None
        if cent is None:
            cent = np.stack([b.emb_n[[rec[i]["row"] for i in c["_pick"]]].mean(axis=0) for c in live])
        sims = cent @ b.emb_n[d["row"]]
        mine = [j for j, c in enumerate(live) if c.get("band") == d.get("band")]     # (an open hat never rides with closed ones)
        if not mine and b.cfg.get("band_whole"):        # (its band is too small for a folder: with the main one)
            mine = [j for j, c in enumerate(live) if c.get("band") in b.cfg["band_whole"]]
        return live[max(mine, key=lambda j: (sims[j], -j))] if mine else None

    def seat(d, i, c):
        if c is None or len(c["_pick"]) >= MAX_PER_FAMILY:
            out[d["id"]] = None
            return False
        if i is None:
            rec.append(d)
            i = len(rec) - 1
        d["rider"] = True
        c["_pick"].append(i)
        for reason, got in b.why.items():          # in the master: left out for nothing
            if reason != why_log.ADMITTED and isinstance(got, dict):
                got.pop(d["id"], None)
        if d.get("dur_cap"):                       # too long for the category: cut to its cap
            b.why.setdefault(why_log.CUT, {})[d["id"]] = d["dur_cap"]
        return True

    todo = [(rec[i], i) for i in kit if i not in picked] + [(d, None) for d in b.riders or ()]
    for d, i in todo:                                  # hits first
        if d.get("program"):
            c = home.get(i) if i is not None else None
            seat(d, i, c if c is not None and any(c is x for x in live) else nearest(d))
    where = {path_key(rec[i]["path"]): c for c in clusters for i in c["_pick"]}
    for d, i in todo:                                  # then the takes of hits the folders hold
        if d.get("kit_take") and not d.get("program"):
            c = where.get(path_key(d["kit_take"]))
            if seat(d, i, c):
                d["take_of"] = d["kit_take"]


def _ready_picks(b: _Category) -> None:
    """Brings every pick onto this machine, clears the category's folder, and checks the
    picks' pitches (one note per C again after them, in a retuned set)."""
    category, rec, clusters, log = b.category, b.rec, b.clusters, b.log
    _why, _note_ids, _nroots, stats = b.why, b.note_ids, b.nroots, b.stats
    # export (the category's folder is cleared once its picks are known to be on this
    # machine, below)
    kroot = b.kroot = Path(b.out_dir) / category
    # every pick is on this machine before the first read of a source (pitch checks,
    # export): a read that starts a cloud drive's download can fail and fall back to a
    # verbatim copy or skip a check, so two builds of one library could differ. A pick
    # that won't download stops the build before anything is written.
    from ...guards import ensure_local
    b.n_cloud += ensure_local([rec[i]["path"] for c in clusters for i in c["_pick"]],
                              log=lambda m: log(f"{category}: {m}"))
    if kroot.is_dir():
        shutil.rmtree(kroot)
    if category in RETUNE_CATS:
        _nc = _check_name_pitches([i for c in clusters for i in c["_pick"]], rec, category)
        if _nc:
            log(f"{category}: {_nc} file(s) whose named note the audio contradicts keep their pitch (or follow "
                "pYIN where Sononym agrees with it)")
        _nd = _check_detected_roots([i for c in clusters for i in c["_pick"]], rec)
        if _nd:
            log(f"{category}: {_nd} file(s) with a detected root no steady pYIN pitch confirms keep their pitch")
        _nf = _fill_roots(category, [i for c in clusters for i in c["_pick"]], rec, roots=_nroots)
        if _nf:
            log(f"{category}: {_nf} file(s) with no named or Sononym root retuned by their pYIN pitch")
        _n2 = _second_opinion([i for c in clusters for i in c["_pick"]], rec)
        if _n2:
            log(f"{category}: {_n2} file(s) with no one pitch (two readings disagree) keep their pitch")
        if category in SIBLING_CAP_CATS:
            # the checks can move a pick onto a C its set already plays: one note per C again
            _had = [bool(c["_pick"]) for c in clusters]
            _n_late = _one_note_per_c_checked(clusters, rec, why=_why.setdefault("one_note_per_c", {}),
                                              ids=_note_ids, roots=_nroots)
            if _n_late:
                log(f"{category}: {_n_late} notes of multisample sets left out after the pitch checks "
                    "(retuned onto a C the set already plays)")
                _settle_keepers(_why, _note_ids, rec, {rec[i]["id"] for c in clusters for i in c["_pick"]}, stats)
                # (a folder whose only note left isn't written)
                _keep = [j for j, c in enumerate(clusters) if c["_pick"] or not _had[j]]
                b.clusters, b.allocs = [clusters[j] for j in _keep], [b.allocs[j] for j in _keep]


def _export_one(b: _Category, src, dest, pinned=False, retune=None, root_src=None, prev_name=None,
                root_midi=None, renote=None, cap=None):
    """Writes one pick into its folder under its one name, processed (trim, level, retune,
    fold) through the audio cache; None when it comes out near-silent."""
    import soundfile as sf
    cfg, category, loudness = b.cfg, b.category, b.loudness
    norm_mode, trim_lead, trim_tail = b.norm_mode, b.trim_lead, b.trim_tail
    base = os.path.basename(src); stem, ext = os.path.splitext(base)
    stem = _spelled_right(stem)
    if renote is not None:
        stem = _renoted_stem(stem, renote)     # a mislabelled note says the one it plays
    elif root_src == "name":
        stem = _retuned_stem(stem, retune)   # the name says the note it now plays
    elif retune is not None and root_midi is not None:
        stem = _renamed_detected_note(stem, retune, root_midi)
    # the one name this file carries in the build and on every device
    taken = {p.name.lower() for p in dest.iterdir()} if dest.exists() else set()
    out = dest / _choose_outname(stem, taken, prev_name)

    try:
        _nch = sf.info(src).channels           # more than 2: folded to stereo (exporter.fold_to_stereo)
    except Exception:
        _nch = 0
    _wide = _nch > 2
    _sides = fold_sides(src, _nch)              # by the speakers the file states, if any

    def _verbatim():
        if _wide:
            data, sr = sf.read(src, always_2d=True)
            try:
                sub = sf.info(src).subtype
            except Exception:
                sub = None
            sf.write(str(out), fold_to_stereo(data, channels_first=False, sides=_sides), sr,
                     subtype=sub if sub in ("PCM_16", "PCM_24", "PCM_32") else "PCM_24")
        elif ext.lower() == ".wav":
            shutil.copy2(src, out)
        else:
            data, sr = sf.read(src)
            sf.write(str(out), data, sr, subtype="PCM_16")

    if not loudness:
        _verbatim()
        return out
    from .. import audiocache
    ck = audiocache.key(src, v=audiocache.EXPORT_VERSION, kind=cfg["kind"], trim=(trim_lead, trim_tail),
                        norm=norm_mode, lead=cfg.get("trim_lead_db"), mono=category in MONO_CATS,
                        retune=retune, pinned=pinned, quiet=QUIET_RMS_DB,
                        ceil=ONESHOT_RMS_CEIL_DB.get(category),
                        dur_cap=cap or (DUR_CAP.get(category) if retune else None),
                        **({"cut_to": cfg["cut_to"]} if cfg.get("cut_to") else {}),
                        **({"fold": FOLD_VERSION} if _wide else {}),
                        **({"fold_sides": _sides} if _sides else {}))
    got = audiocache.lookup(ck, out)
    if got == "hit":
        b.cache_hits += 1
        return out
    if got == "quiet":
        return None
    try:
        data, sr = read_steadiest(src, cfg["cut_to"]) if cfg.get("cut_to") else sf.read(src, always_2d=False)
        data = fold_to_stereo(data, channels_first=False, sides=_sides)   # more than two channels
        try:
            sub = sf.SoundFile(src).subtype
        except Exception:
            sub = None
        y = _process_audio(np.asarray(data, dtype="float64"), sr, cfg["kind"],
                           trim_lead, trim_tail, norm_mode, lead_floor_db=cfg.get("trim_lead_db"),
                           mono=category in MONO_CATS, retune=retune,
                           dur_cap=cap or (DUR_CAP.get(category) if retune else None))
        if norm_mode == "peak" and cfg["kind"] != "waves" and not pinned and _rms_db(y) < QUIET_RMS_DB:
            audiocache.store(ck, None)
            return None                  # mostly silence: not worth a slot
        if norm_mode == "peak":
            y = _clamp_rms(y, ONESHOT_RMS_CEIL_DB.get(category))   # no outlier hotter than its neighbors
        # Preserve integer PCM depth; render FLOAT/DOUBLE (and anything else) to
        # PCM_24. This keeps the build device-appropriate (Digitakt/M8 want PCM)
        # AND deterministic: libsndfile stamps a float WAV's PEAK chunk with a
        # creation time, so preserving FLOAT would make byte-identical audio hash
        # differently run-to-run. PCM carries no PEAK chunk.
        subtype = sub if sub in ("PCM_16", "PCM_24", "PCM_32") else "PCM_24"
        sf.write(str(out), y, sr, subtype=subtype)
        audiocache.store(ck, out)
    except Exception:
        # never fail a file on a DSP/read hiccup -- fall back to verbatim/transcode, and
        # record it (verify fails a build with unprocessed files)
        if out.exists():
            try:
                out.unlink()
            except Exception:
                pass
        _verbatim()
        b.dsp_fallback.add(str(out))
    return out


def _export_folders(b: _Category) -> None:
    """Exports each folder's picks, fixes their phase and levels the folder, and writes the
    category's _manifest.json."""
    b.norm_mode, (b.trim_lead, b.trim_tail) = _export_policy(b.cfg["kind"])
    b.manifest, b.file_entries, b.total, b.conv, b.failed, b.n_quiet = [], [], 0, 0, 0, 0
    b.quiet_ids = set()          # picks skipped at export as near-silent (`fourier why`: too quiet)
    b.dsp_fallback = set()
    b.prev_names, b.levels = _previous_outnames(b.category), _previous_levels(b.category)
    # (an import failure stops the build here, rather than failing every pick in turn)
    import soundfile  # noqa: F401
    for c, want in zip(b.clusters, b.allocs):
        _export_folder(b, c)
    (b.kroot / "_manifest.json").write_text(json.dumps(b.manifest, indent=2))


def _export_order(picks, rec, prev_names):
    """The order a folder's picks are exported and named in: _naming_order (the files the
    last build named first, so a path never starts holding a different sample), but a new
    rider of a program kit (_seat_kit_files) after the other new files, so its name never
    moves theirs."""
    return sorted(_naming_order(picks, rec, prev_names),
                  key=lambda i: rec[i]["path"] not in prev_names and bool(rec[i].get("rider")))


def _export_folder(b: _Category, c) -> None:
    """Exports one folder's picks in naming order, then fixes their phase and levels them."""
    category, cfg, rec, kroot, loudness = b.category, b.cfg, b.rec, b.kroot, b.loudness
    file_entries, _prev_names = b.file_entries, b.prev_names
    dest = kroot / c["name"]; dest.mkdir(parents=True, exist_ok=True)
    cop = 0
    for i in _export_order(c["_pick"], rec, _prev_names):
        src = rec[i]["path"]
        try:
            outp = _export_one(b, src, dest, pinned=rec[i].get("pin") is True, retune=rec[i].get("retune"),
                               root_src=rec[i].get("root_src"), prev_name=_prev_names.get(src),
                               root_midi=rec[i].get("root_midi") if rec[i].get("root_midi") is not None
                               else rec[i].get("tune"),
                               renote=rec[i].get("renote"),
                               # a sustained note past the instrument's length cap: cut to it
                               cap=cfg["dur_max"] if cfg["kind"] == "instrument" and cfg.get("dur_max")
                               and (rec[i].get("dur") or 0) > cfg["dur_max"]
                               # a program kit's file cut to the length cap (_seat_kit_files)
                               else rec[i].get("dur_cap"))
            if outp is None:
                b.n_quiet += 1
                b.quiet_ids.add(rec[i]["id"])
                continue
            cop += 1
            if not src.lower().endswith(".wav"):
                b.conv += 1
            if cfg["kind"] == "loop" and loudness:
                _silence_pad(outp, src, rec[i].get("bpm"), rec[i].get("bpm_fold"))
            file_entries.append(_file_entry(b, c, rec[i], src, outp))
            if category == "DRUMLOOPS":
                import soundfile as sf
                file_entries[-1].update(_own_cuts(src, sf.info(str(outp)).duration, file_entries[-1]))
            if file_entries[-1].get("rotate_ms") or file_entries[-1].get("trim_ms"):
                file_entries[-1]["out_md5"] = md5_file(outp)      # rotated or cut after its hash
        except Exception:
            b.failed += 1
    if category != WAVES_CATEGORY:
        _fix_phase(kroot, [e for e in file_entries if e["family"] == c["name"]], kind=cfg["kind"],
                   category=category)
    if category in LEVEL_CATS and loudness:
        _level_folder(kroot, [e for e in file_entries if e["family"] == c["name"]],
                      rms_ceil_db=ONESHOT_RMS_CEIL_DB.get(category), levels=b.levels)
    elif category in DRUM_LEVEL_CATS and loudness:
        # a drum folder's loudest hits come down to its median + DRUM_LEVEL_OVER_DB, so
        # browsing it doesn't jump in level
        _level_folder(kroot, [e for e in file_entries if e["family"] == c["name"]],
                      tol_db=DRUM_LEVEL_OVER_DB, up=False, levels=b.levels)
    b.total += cop
    b.manifest.append(dict(
        family=c["name"], desc="", source=c["source"],
        share=round(c["share"], 2), clap=c["clap_phrase"], clap_z=c.get("clap_z"),
        clap_support=c.get("clap_support"),
        band=c.get("band"),
        traits=c["traits"][:4],
        bpm=(round(c["bpm"]) if c["bpm"] else None), bpm_range=c.get("bpm_range"),
        base_note=(round(c["tune"]) if c["tune"] is not None else None),
        n=len(c["idxs"]), copied=cop,
    ))
    b.log(f"  {c['name']:<30} src:{c['source'] or 'mixed':<8} {int(c['share'] * 100):2d}%  "
          f"clap:{c['clap_phrase'] or '(feature-only)':<24} {', '.join(c['traits'][:4])}")


def _file_entry(b: _Category, c, r, src, outp) -> dict:
    """The build manifest's entry for one exported pick `r` (a loop's tempo, bars and slices,
    a retuned note's root, and how it was processed)."""
    category, cfg, kroot, loudness = b.category, b.cfg, b.kroot, b.loudness
    vt = b.votes.get(r["id"], {})
    return dict(
        family=c["name"], out=str(outp.relative_to(kroot)), src=src,
        out_md5=md5_file(outp), support=r["sup"], band=r.get("band"),
        **({"lean": -1} if _tie(r) > 0 else {}),          # (won its place with a 2 against it: sticky._stood)
        **({"loop_row": True} if r.get("loop_row") else {}),
        sononym=vt.get("son_labels", []), ableton=vt.get("ab_tags") or r.get("ab", []),
        son_cats=vt.get("son_cats", []), ab_cats=vt.get("ab_cats", []),
        labels=r.get("labels", []),       # canonical (manifest v2)
        **({"bpm": r["bpm"], "bpm_src": r.get("bpm_src"),
            "bpm_fold": r.get("bpm_fold")}
           if cfg["kind"] == "loop" else {}),
        # bars, slices and the grid at the folder's tempo: a break an analyzer read at
        # half time is counted at the doubled tempo it is filed at
        **({"bpm_bars": _loop_tempo(r)} if category == "DRUMLOOPS" and _loop_tempo(r) else {}),
        **(_rotate_and_slice(outp, _loop_tempo(r), src) if category == "DRUMLOOPS" and loudness
           else _slice_fields(outp, _loop_tempo(r)) if category == "DRUMLOOPS"
           # a phrase (any other loop category) loses only a silent late start
           else _rotate_and_slice(outp, _loop_tempo(r), src, phrase=True)
           if cfg["kind"] == "loop" and loudness else {}),
        **({"dsp_fallback": True} if str(outp) in b.dsp_fallback else {}),
        **({"retune": r["retune"], "root_src": r["root_src"]}
           if r.get("retune") is not None else {}),
        **({"root_midi": round(float(r.get("root_midi") if r.get("root_midi") is not None
                                     else r["tune"]), 2)}
           if r.get("retune") is not None and r.get("root_src") in ("pyin", "detect")
           and (r.get("root_midi") is not None or r.get("tune") is not None) else {}),
        **({"pitch_conflict": r["pitch_conflict"]} if r.get("pitch_conflict") else {}),
        **({"no_one_pitch": True} if r.get("no_one_pitch") else {}),       # (verify counts these)
        # a mirror-folder file here has no twin elsewhere (its twins were left out)
        **({"mirror_only": True} if MIRROR_ROOT_RE.search(library_rel(src)) else {}),
        # an MPC program kit's hit (its program, role and takes), a rider on top of the
        # folder's picks (_seat_kit_files), and a riding take's hit
        **({"program": r["program"], "program_role": r.get("program_role"),
            "kit_takes": r.get("kit_takes") or []} if r.get("program") else {}),
        **({"rider": True, "rider_id": r["id"]} if r.get("rider") else {}),
        **({"take_of": r["take_of"]} if r.get("take_of") else {}),
    )


def _finish_category(b: _Category, return_entries):
    """Writes the summary and the category's why log (over budget, too quiet, the previous
    build's files), and the build manifest unless the caller collects entries."""
    import time as _time
    category, stats, rec, n, file_entries, total = b.category, b.stats, b.rec, b.n, b.file_entries, b.total
    conv, failed, _why, _quiet_ids, log = b.conv, b.failed, b.why, b.quiet_ids, b.log
    kroot, clusters, k0, out_dir = b.kroot, b.clusters, b.k0, b.out_dir
    summary = dict(category=category, families=len(clusters), from_clusters=k0, files=total,
                   transcoded=conv, failed=failed, source_samples=n,
                   twins_collapsed=stats["twins"], near_dups_pruned=stats.get("near_dup", 0),
                   note_gated=stats.get("note_gated", 0), loop_gated=stats.get("loop_gated", 0),
                   chain_gated=stats.get("chain_gated", 0), mirror_copies=stats.get("mirror_copies", 0),
                   style_excluded=stats.get("style_excluded", 0), soft_layers=stats.get("soft_layers", 0),
                   out=str(kroot), seconds=round(_time.perf_counter() - b.t0, 1),
                   cache_hits=b.cache_hits)
    if b.n_cloud:
        summary["cloud_downloaded"] = b.n_cloud
    if b.f is not None:          # a scaled category's budget and folders, recorded
        summary["budget"] = int(b.budget)
        summary["scale"] = _scale_doc(b.scale)
    if b.ratings:                # the ratings its drum loops followed (_read_ratings)
        summary["ratings"], summary["pool"] = b.ratings, b.pool
    if levels := {c["name"]: b.levels[c["name"]] for c in clusters if c["name"] in b.levels}:
        summary["levels"] = levels
    log(f"DONE {category}: {len(clusters)} families (from {k0}), {total} files "
        f"({conv} transcoded, {failed} failed, {b.n_quiet} near-silent skipped), {n} sources, {stats['twins']} twins collapsed, "
        f"{stats.get('near_dup', 0)} near-dups pruned, {stats.get('loop_gated', 0)} loops dropped")
    # why each candidate that isn't in the master was left out, beside the build (not in it)
    _picked = {e["src"] for e in file_entries}
    # (a candidate a step after the selection left out has that step's reason: a set's cap,
    # one note per C, a copy; the rest the folders' picks passed over)
    _said = {i for k, got in _why.items() if k != why_log.ADMITTED for i in got}
    _why["over_budget"] = {r["id"]: None for r in rec if r["path"] not in _picked and r["id"] not in _quiet_ids
                           and r["id"] not in _said}
    if _quiet_ids:
        _why["too_quiet"] = {i: QUIET_RMS_DB for i in sorted(_quiet_ids)}
    _prev_ids = _why_prev(b.session, category, b.prev_all, b.rows, _why, b.homes, _picked)
    # the source of each picked file's tempo and root (metadata/resolve.py), for `fourier why`
    _src = {str(r["id"]): got for r in rec if r["path"] in _picked
            for got in [_resolve.recorded(r)] if got}
    # counts beside out: each reason's count, these two included
    _counts = dict(stats, over_budget=len(_why["over_budget"]), too_quiet=len(_quiet_ids))
    why_log.write(out_dir, category, left_out_doc(category, "built", n, b.floor, _counts, _why,
                                                  files=total, budget=b.budget, **b.gate_doc,
                                                  **({"prev": _prev_ids} if _prev_ids else {}),
                                                  **({"sources": _src} if _src else {})))
    if return_entries:
        return summary, file_entries
    try:
        update_build_manifest(out_dir, category, summary, file_entries)
    except Exception as e:
        log(f"  (manifest update skipped: {e})")
    return summary
