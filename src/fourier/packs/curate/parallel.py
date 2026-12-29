"""A whole build: the categories in workers, then the passes across categories.

build_all_parallel computes homes once, runs one category per worker (_worker_build), shares
the files short categories couldn't fill (surplus_budgets), then keeps each source in one
category (_dedupe_across: duplicates, copies, one note per C) and writes the why logs of
what it moved.
"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from ...db.models import Sample
from ..curate_config import RETUNE_CATS, POOL_SURPLUS, BUDGETS
from ...metadata.rows import fetch, sample_select
from ...metadata import resolve as _resolve   # which source each value the build uses came from
from .. import why_log
from .. import vendors as _vendors
from ..naming import note_name as _note_name

from .. import curate      # build_taxonomy, looked up when called (tests and scripts replace it)
from . import prompts
from .. import same_sound
from .prompts import (
    _WORKER, _worker_init, index_stale, load_index, prepare_prompts, text_prompts, unit_rows)
from .notes import _c_played, _folder_number_roots, _name_root_midi, _retune_conflicts
from .ear import hear
from .homes import compute_homes
from .copies import _cross_copies, _named_home
from .sticky import _previous_picks, _sample_ids
from .category import TooFewSamples, merge_manifest


def _entry_roots(paths):
    """{source: (the root the build retunes from, pYIN's root)} from the database, as _mkrec
    reads them (the resolver's root, own_root_midi); {} without one."""
    from ...db.session import db_exists, session_scope
    want = sorted(set(paths))
    if not want or not db_exists():
        return {}, {}
    try:
        with session_scope() as s:
            out = {}
            q0 = sample_select("path", "base_note", "base_note_confidence", "own_root_midi", session=s)
            for i in range(0, len(want), 500):
                for r in fetch(s, q0.where(Sample.path.in_(want[i:i + 500]))):
                    out[r.path] = (_resolve.root(r).value, getattr(r, "own_root_midi", None))
            return out, _folder_number_roots(s, want)
    except Exception:          # never a failed build: without roots, only the names' notes count
        return {}, {}


def _cross_one_note(results, skip=(), pins=None, roots=None, prev=None):
    """{category: {source dropped: (category kept, source kept, the C both play)}}: one note per
    set and C (_retune_conflicts) across categories. Each retuned category keeps one per set
    and C among its own picks (_one_note_per_c_picked), but categories are built apart, so two
    can pick two notes of one set onto one C (a SUB F#1 +6 and a SYNTH D#2 -3, both C2). The
    note _retune_conflicts keeps stays (a Keep where it was rated, else the smallest shift in
    whole semitones, then the category's previous build's pick, then the exact shift); the
    other leaves its category, which isn't refilled (as with the copies). Only true sets
    (identity.set_key, numbers that track the pitch), only notes retuned by a name's note or a
    numbered set, RETUNE_CATS with the set cap. skip: (category, source) already on their way
    out. roots: ({source: (root, pYIN root)}, the numbered files' folders' roots), from the
    database when None; prev: {category: the previous build's sources}, the latest archived
    build's when None."""
    from ..curate_config import SIBLING_CAP_CATS
    pins = pins or {}
    ents = [(c, e) for c, _s, es in results if c in RETUNE_CATS and c in SIBLING_CAP_CATS
            for e in es or [] if e.get("src") and (c, e["src"]) not in skip]
    if len({c for c, e in ents if e.get("retune") is not None}) < 2:
        return {}
    own, folder = roots if roots is not None else _entry_roots(e["src"] for _c, e in ents)
    from ..ratings import keepers
    liked = keepers()
    rec, groups = [], defaultdict(list)
    for c, e in ents:
        tune, pyin = own.get(e["src"], (None, None))
        old = prev.get(c, ()) if prev is not None else _previous_picks(c)
        groups[c].append(len(rec))
        # (a pYIN-rooted note plays the C its exported name states: the build's renote)
        on = _name_root_midi(os.path.basename(e.get("out") or "")) if e.get("root_src") == "pyin" else None
        rec.append(dict(path=e["src"], cat=c, retune=e.get("retune"), root_src=e.get("root_src"),
                        root_midi=e.get("root_midi"), tune=tune, own_root=pyin, renote=on,
                        pin=pins.get(e["src"]) == c, incumbent=e["src"] in old,
                        heard=e["src"] in liked, lean=int(e["src"] in liked)))
    out: dict = {}
    for i, b in _retune_conflicts(list(groups.values()), rec, folder).items():
        if rec[i]["cat"] == rec[b]["cat"] or rec[i]["incumbent"]:
            continue              # (within a category its own pass decided, and nothing takes the last build's pick out of another)
        p = _c_played(rec[b])
        out.setdefault(rec[i]["cat"], {})[rec[i]["path"]] = (
            rec[b]["cat"], rec[b]["path"], None if p is None else _note_name(12 * int(round(p / 12))))
    return out


# ---------------------------------------------------------------------------
# Parallel --all build: one process per category, homes computed once, manifest
# merged in the parent (avoids a shared-manifest write race). Per-category output
# is byte-identical to a serial build since each category is independently seeded.
# ---------------------------------------------------------------------------
def _worker_build(category, out_dir, budget=None):
    """(category, summary, entries, error, log lines): the category's log lines go back to
    the parent, which prints them, so a parallel build logs what a serial one does."""
    from ...db.session import session_scope
    from ...guards import UnsafePath
    lines: list[str] = []
    try:
        with session_scope() as session:
            summary, entries = curate.build_taxonomy(
                session, category, out_dir,
                homes=_WORKER["homes"], support=_WORKER["support"], votes=_WORKER["votes"],
                rebuild_index=False, return_entries=True, log=lines.append,
                budget_override=budget, **_WORKER["opts"])
        if prompts._TEXT_MISSES:
            lines.append(f"{category}: {len(prompts._TEXT_MISSES)} CLAP prompt(s) the parent didn't "
                         f"embed were embedded in a worker (text_prompts misses them)")
            prompts._TEXT_MISSES.clear()
        if budget is not None:
            summary["budget"] = int(budget)
        return (category, summary, entries, None, lines)
    except (UnsafePath, TooFewSamples) as e:     # stops the build / leaves the category out
        return (category, None, None, e, lines)
    except Exception as e:
        return (category, None, None, str(e), lines)


def _log_worker(log, category, lines):
    """A worker's log lines, each prefixed by its category (once: "KICKS: x" -> "[KICKS] x")."""
    for m in lines or ():
        log(f"[{category}] {str(m).removeprefix(category + ': ')}")


def _stop_on_unsafe(ex, err):
    """A worker's UnsafePath (cloud-only sources that won't download) stops the whole build:
    the error is raised, and leaving the pool (process_pool) cancels the categories not
    started and ends the running ones."""
    from ...guards import UnsafePath
    if isinstance(err, UnsafePath):
        raise err


def surplus_budgets(results, budgets=None) -> dict:
    """{category: raised budget} for one surplus round (POOL_SURPLUS): the files the
    categories that fell short of their budget didn't fill, shared among the categories
    that filled theirs in proportion to their budgets (largest remainders). {} when no
    category fell short or none filled its budget."""
    budgets = BUDGETS if budgets is None else budgets
    got = {c: s["files"] for c, s, _e in results if s is not None and c in budgets}
    short = sum(budgets[c] - n for c, n in got.items() if n < budgets[c])
    full = {c: budgets[c] for c, n in got.items() if n >= budgets[c]}
    if short <= 0 or not full:
        return {}
    total = sum(full.values())
    raw = {c: b * short / total for c, b in full.items()}
    add = {c: int(v) for c, v in raw.items()}
    for c in sorted(raw, key=lambda c: (raw[c] - add[c], c), reverse=True)[:short - sum(add.values())]:
        add[c] += 1
    return {c: full[c] + n for c, n in add.items() if n}


def _prompt_vectors() -> dict:
    """{prompt: vector} for every prompt a category build embeds (text_prompts), read here
    (prepare_prompts encoded them first) so that build workers never run the CLAP text
    encoder: torch's threads don't survive a fork, and a worker that starts fresh would
    load the model once per worker."""
    return {p: prompts.embed_text(p) for p in text_prompts()}


def build_all_parallel(db_path, categories, out_dir, jobs, opts, log=print, progress=None, done=None,
                       empty=None):
    """Build several categories concurrently. Homes are computed once here (and a
    stale index refreshed once) then shared to workers via the pool initializer, so
    workers neither recompute homes nor race on the index file. Manifests are merged
    in the parent. A category too few samples could fill (TooFewSamples) is left out of
    the results and, when given the list empty, named in it."""
    from concurrent.futures import as_completed
    from ...db.session import session_scope, shared_with_workers
    from ...platforms import process_pool
    from ..ratings import keep_pins

    prepare_prompts(log)                # the workers then find every prompt in the cache
    with session_scope() as session:
        stale, idx_n, db_n = index_stale(session)
        if stale:
            from ...analysis.clap_features import build_index
            log(f"CLAP index stale ({idx_n} vs {db_n}); rebuilding once before fan-out...")
            build_index(session)
        ids, emb = load_index()
        emb_n = unit_rows(emb)          # (written beside the index here, for the workers)
        id2row = {int(i): r for r, i in enumerate(ids)}
        routes: dict = {}
        homes, support, votes = compute_homes(session, emb_n, id2row, log, routes)
        _vendors.prepare(session)
        hear(session, emb_n, id2row, log)       # (kept in a file, which the workers read)
    why_log.write_routes(out_dir, routes)     # what `fourier why` says routed each sample
    del emb, emb_n, routes  # free ~0.5 GB in the parent before the workers start
    texts = _prompt_vectors()

    # a resumed build (packs/progress.py) keeps the categories it already finished
    results = [(c, *done[c]) for c in categories if done and c in done]
    keep_pins()                                      # (finds the files that are one sound, once for all the workers)
    with shared_with_workers(db_path), \
            process_pool(jobs, _worker_init, (db_path, homes, support, votes, opts, texts, same_sound._KNOWN)) as ex:
        # biggest budgets first, so a long category doesn't start last (results are sorted below)
        order = sorted((c for c in categories if not (done and c in done)),
                       key=lambda c: (-BUDGETS.get(c, 0), c))
        futs = {ex.submit(_worker_build, c, out_dir): c for c in order}
        for fut in as_completed(futs):
            category, summary, entries, err, lines = fut.result()
            _log_worker(log, category, lines)
            _stop_on_unsafe(ex, err)
            if isinstance(err, TooFewSamples):
                log(f"[{category}] left empty: {str(err).removeprefix(category + ': ')}")
                if empty is not None:
                    empty.append(category)
            elif err:
                log(f"[{category}] FAILED: {err}")
            else:
                log(f"[{category}] {summary['families']} families, {summary['files']} files"
                    + (f" (budget {summary['budget']})" if summary.get("scale") else "")
                    + (f", {summary['failed']} failed" if summary.get("failed") else "")
                    + f", {summary.get('near_dups_pruned', 0)} near-dups pruned"
                    + (f", {summary['note_gated']} out-of-range notes dropped"
                       if summary.get('note_gated') else "")
                    + (f", {summary['loop_gated']} mislabeled loops dropped"
                       if summary.get('loop_gated') else "")
                    + (f", {summary['chain_gated']} sample chains dropped"
                       if summary.get('chain_gated') else "")
                    + "".join(f", {summary[k]} {lab}" for k, lab in (
                        ("mirror_copies", "mirror copies"), ("style_excluded", "off-style loops"),
                        ("soft_layers", "soft layers"),
                        ("cloud_downloaded", "cloud-only sources downloaded first")) if summary.get(k)))
                results.append((category, summary, entries))
                if progress is not None:
                    progress.done(category, summary, entries)
        # (no surplus round in a library-scaled build: its budgets already follow the pools)
        raised = surplus_budgets(results) if POOL_SURPLUS and not opts.get("scale") else {}
        if raised:
            log(f"surplus: {sum(BUDGETS[c] - s['files'] for c, s, _e in results if s and s['files'] < BUDGETS.get(c, 0))} "
                f"files the short categories couldn't fill go to {len(raised)} others; rebuilding them")
            again = {c: ex.submit(_worker_build, c, out_dir, b) for c, b in sorted(raised.items())}
            redo = {}
            for c, fut in again.items():
                category, summary, entries, err, lines = fut.result()
                _log_worker(log, category, lines)
                _stop_on_unsafe(ex, err)
                if err:
                    log(f"[{category}] surplus rebuild FAILED: {err}")
                    results = [r for r in results if r[0] != category]
                else:
                    log(f"[{category}] {summary['files']} files (budget {summary['budget']})"
                        + (f", {summary['failed']} failed" if summary.get("failed") else ""))
                    redo[category] = (category, summary, entries)
            results = [redo.get(r[0], r) for r in results]
    results.sort(key=lambda r: r[0])   # stable order -> deterministic manifest
    n = _dedupe_across(out_dir, results, log=log)
    if n:
        log(f"{n} file(s) chosen by two categories kept in one (_dup_winner, _cross_copies)")
    merge_manifest(out_dir, results)
    return results


def _dup_winner(src, cats, pins=None):
    """The one category a source file chosen by several categories stays in: keys-named
    -> PIANO, stab / chord-named -> STABS, an acoustic instrument -> ACOUSTIC, else the
    first in CATEGORY_ORDER (else a file can be exported twice, typically a chord both
    PIANO and STABS want)."""
    from ..curate_config import CATEGORY_ORDER
    if pins and pins.get(src) in cats:
        return pins[src]                  # a Keep stays where it was rated
    cats = [c for c in cats if src in _previous_picks(c)] or cats       # (and a pick where the last build had it)
    named = _named_home(src, cats)
    if named:
        return named
    order = {c: i for i, c in enumerate(CATEGORY_ORDER)}
    return min(cats, key=lambda c: (order.get(c, 99), c))


def _dedupe_across(out_dir, results, log=None):
    """Keep a source file in one category only (_dup_winner), one recording under two names in
    one category only (_cross_copies) and one note of a set on each C across categories
    (_cross_one_note): drop the other exported copies, their manifest entries and their
    families' counts, and record each in its category's why log. Returns files dropped."""
    from ..ratings import keep_pins
    pins = keep_pins()
    where = defaultdict(list)
    for category, summary, entries in results:
        for e in entries or []:
            where[e["src"]].append(category)
    drop: dict = {}
    dups: dict = {}                       # {category: {source dropped: category kept}}
    for src, cats in where.items():
        if len(set(cats)) > 1:
            win = _dup_winner(src, sorted(set(cats)), pins)
            for c in set(cats) - {win}:
                drop.setdefault(c, set()).add(src)
                dups.setdefault(c, {})[src] = win
    copies, vecs = _cross_copies(results, {(c, s) for c, ss in drop.items() for s in ss}, pins)
    for c, gone in copies.items():
        drop.setdefault(c, set()).update(gone)
    # (on what stays, so a note leaves only for one the master holds)
    notes = _cross_one_note(results, {(c, s) for c, ss in drop.items() for s in ss}, pins)
    for c, gone in notes.items():
        drop.setdefault(c, set()).update(gone)
    # (a keeper a later step dropped in turn hands its files on to the one that stays)
    follow, dropped = _drop_chains(dups, copies, notes)
    dups, copies, notes = _settle_drops(follow, dropped)
    if dups:
        _why_dups(out_dir, dups)
    if copies:
        _why_copies(out_dir, copies, vecs)
        if log:
            log(f"{sum(map(len, copies.values()))} recording(s) picked by two categories under two "
                f"names kept in one (CROSS_COPY_COS, COPY_XCORR)")
    if notes:
        _why_notes(out_dir, notes)
        if log:
            log(f"{sum(map(len, notes.values()))} note(s) of multisample sets left out: another "
                f"category plays their set on the same C (one note per C across categories)")
    if drop:
        _why_keepers(out_dir, results, drop, follow)
    n = 0
    for category, summary, entries in results:
        gone = drop.get(category)
        if not gone:
            continue
        keep, lost = [], Counter()
        for e in entries:
            if e["src"] in gone:
                try:
                    (Path(out_dir) / category / e["out"]).unlink()
                except FileNotFoundError:
                    pass
                lost[e["family"]] += 1
                n += 1
            else:
                keep.append(e)
        entries[:] = keep
        summary["files"] = len(keep)
        fp = Path(out_dir) / category / "_manifest.json"
        try:
            fams = json.loads(fp.read_text())
            for f in fams:
                if f.get("family") in lost:
                    f["copied"] = f.get("copied", 0) - lost[f["family"]]
            fp.write_text(json.dumps(fams, indent=2))
        except (OSError, ValueError):
            pass
    return n



def _drop_chains(dups, copies, notes):
    """(follow, {(category, source): step}) for the files the cross-category dedupe dropped.
    follow(category, source) -> (how, category kept in, source kept, the C), else None: the end
    of the file's chain, as a keeper one step names can leave in a later step (a source two
    categories picked stays in one, which then drops it as a copy, or a copy's keeper leaves as
    a note). how: "note" if a step was a note, else "copy" if a step was a copy, else "dup";
    the C is the first note step's."""
    step = {}
    for c, gone in dups.items():
        step.update({(c, s): ("dup", win, s, None) for s, win in gone.items()})
    for c, gone in copies.items():
        step.update({(c, s): ("copy", kc, ks, None) for s, (kc, ks) in gone.items()})
    for c, gone in notes.items():
        step.update({(c, s): ("note", kc, ks, cn) for s, (kc, ks, cn) in gone.items()})
    rank = {"dup": 0, "copy": 1, "note": 2}

    def follow(c, s):
        if (c, s) not in step:
            return None
        how, cn, seen = "dup", None, set()
        while (c, s) in step and (c, s) not in seen:
            seen.add((c, s))
            h, c, s, n = step[(c, s)]
            how = max(how, h, key=rank.__getitem__)
            cn = cn if cn is not None else n
        return None if (c, s) in step else (how, c, s, cn)
    return follow, step


def _settle_drops(follow, dropped):
    """(dups, copies, notes) as _dedupe_across logs them, each drop pointed at the end of its
    chain (_drop_chains)."""
    dups: dict = {}
    copies: dict = {}
    notes: dict = {}
    for c, s in dropped:
        end = follow(c, s)
        if end is None:
            continue
        how, kc, ks, cn = end
        if how == "dup":
            dups.setdefault(c, {})[s] = kc
        elif how == "copy":
            copies.setdefault(c, {})[s] = (kc, ks)
        else:
            notes.setdefault(c, {})[s] = (kc, ks, cn)
    return dups, copies, notes


def _why_keepers(out_dir, results, drop, follow):
    """A category's own copy and one-note-per-C entries whose keeper the cross-category dedupe
    then dropped from it point at the file that stays: a copy of a source another category
    keeps, or of a copy kept elsewhere, becomes a cross_copy of that file; a copy or a note whose
    keeper left as a note becomes a cross_note of the note that stays (the same recording
    plays the same C). verify requires every keeper in the master (verify/master.py
    check_why)."""
    srcs = {s for ss in drop.values() for s in ss}
    ends = {(c, s): follow(c, s) for c, ss in drop.items() for s in ss}
    srcs |= {e[2] for e in ends.values() if e}
    sid = _sample_ids(srcs)
    if not sid:
        return
    src_of = {i: s for s, i in sid.items()}
    left = {c: {os.path.basename(e["src"]) for e in es or [] if e["src"] not in drop.get(c, ())}
            for c, _s, es in results}
    for c, gone in drop.items():
        doc = why_log.read(out_dir, c)
        if doc is None:
            continue
        out, counts = doc.setdefault("out", {}), doc.setdefault("counts", {})
        by_name = {os.path.basename(s): s for s in gone}
        moves = []
        for k, kp in list((out.get("copy") or {}).items()):
            ks = src_of.get(int(kp)) if isinstance(kp, int) or str(kp).isdigit() else None
            if ks in gone and (end := ends.get((c, ks))):
                moves.append(("copy", k, end, None))
        for k, det in list((out.get("one_note_per_c") or {}).items()):
            kn = det[0] if isinstance(det, list) and det else None
            if kn and kn not in left.get(c, ()) and kn in by_name and (end := ends.get((c, by_name[kn]))):
                moves.append(("one_note_per_c", k, end, det[1] if len(det) > 1 else None))
        for reason, k, (how, kc, ks, cn), own_c in moves:
            if how == "note" or reason == "one_note_per_c":
                to, val = "cross_note", [kc, os.path.basename(ks), own_c if own_c is not None else cn]
            elif ks in sid:
                to, val = "cross_copy", sid[ks]
            else:
                continue
            del out[reason][k]
            out.setdefault(to, {})[k] = val
            counts[reason] = max(0, int(counts.get(reason, 0)) - 1)
            counts[to] = int(counts.get(to, 0)) + 1
        if moves:
            why_log.write(out_dir, c, doc)


def _why_copies(out_dir, copies, vecs):
    """Add each copy _cross_copies dropped to its category's why log: reason "cross_copy", the
    kept copy's sample id."""
    sid = _sample_ids({x for gone in copies.values() for s, k in gone.items() for x in (s, k[1])
                       if x not in vecs})
    ids_of = {**sid, **{s: v[0] for s, v in vecs.items()}}
    for c, gone in copies.items():
        doc = why_log.read(out_dir, c)
        if doc is None:
            continue
        ids = {str(ids_of[s]): ids_of[k[1]] for s, k in gone.items() if s in ids_of and k[1] in ids_of}
        if not ids:
            continue
        _why_drop(out_dir, c, doc, "cross_copy", ids)


def _why_notes(out_dir, notes):
    """Add each note _cross_one_note took out of a category to its why log: reason "cross_note",
    [the category that kept its set's note, that note's name, the C both play]."""
    sid = _sample_ids({s for gone in notes.values() for s in gone})
    for c, gone in notes.items():
        doc = why_log.read(out_dir, c)
        if doc is None:
            continue
        ids = {str(sid[s]): [kc, os.path.basename(ks), cn] for s, (kc, ks, cn) in gone.items() if s in sid}
        if ids:
            _why_drop(out_dir, c, doc, "cross_note", ids)


def _why_dups(out_dir, dups):
    """Add each source _dup_winner took out of a category to its why log: reason "dup_source",
    the category that kept it."""
    srcs = {s for gone in dups.values() for s in gone}
    sid = _sample_ids(srcs)
    for c, gone in dups.items():
        doc = why_log.read(out_dir, c)
        if doc is None:
            continue
        ids = {str(sid[s]): win for s, win in gone.items() if s in sid}
        if ids:
            _why_drop(out_dir, c, doc, "dup_source", ids)


def _why_drop(out_dir, category, doc, reason, ids):
    """Record files the cross-category dedupe dropped after the category was built: under
    reason in out and counts, and out of files (the exported count). kept stays the candidate
    pool the category picked from, as everywhere else. A resumed build's second pass over a
    category it finished before counts nothing twice."""
    got = doc.setdefault("out", {}).setdefault(reason, {})
    new = {k: v for k, v in ids.items() if k not in got}
    got.update(ids)
    counts = doc.setdefault("counts", {})
    counts[reason] = int(counts.get(reason, 0)) + len(new)
    if "files" in doc:
        doc["files"] = max(0, int(doc["files"] or 0) - len(new))
    why_log.write(out_dir, category, doc)
