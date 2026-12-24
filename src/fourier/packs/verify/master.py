"""verify's checks on a master's records: the manifest against the disk, the limits, the
sets, ratings and the why logs. Audio checks are in audio.py."""
from __future__ import annotations

import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ... import taxonomy
from ...digest import md5_file
from .. import limits, manifests, why_log
from . import FAIL, WARN, Result, judged

WAVES = "WAVES"                          # single cycles and wavetables, sample-exact
SOUND_ROOTS = ("pyin", "detect")         # roots read from the audio (else from a name or a WAV chunk)


def pc_off(midi: float) -> float:
    """Semitones from the nearest C, octaves ignored: -6 to under 6."""
    return (float(midi) + 6.0) % 12.0 - 6.0


def loop_categories() -> set:
    """The taxonomy's loop categories (kind "loop"), a library overlay's added ones too: a
    folder per tempo range, so no FOLDER_MAX."""
    from ...settings import value
    t = taxonomy.with_added(value("curate_config.ADDED_CATEGORIES", {}))
    return {c for c in t.categories() if t.kind(c) == "loop"}


def retune_cap(category: str) -> float:
    """The most a one-shot of this category may be tuned (whole semitones plus fine tuning)."""
    cap = limits.RETUNE_MAX_SEMIS.get(category)
    return limits.RETUNE_MAX if cap is None else min(limits.RETUNE_MAX, cap + 0.5)


class Master:
    """A master as verify reads it: manifest, ratings and, with a session, the sample rows."""

    def __init__(self, master_dir, store_path=None, session=None):
        from .. import ratings
        self.root = Path(master_dir)
        self.man = manifests.read(self.root / "manifest.json")
        self.entries = [(c, e) for c, cd in (self.man.get("categories") or {}).items()
                        for e in cd.get("entries", [])]
        self.sets = [(s, e) for s, sd in (self.man.get("sets") or {}).items() for e in sd.get("entries", [])]
        self.pins = ratings.keep_pins(store_path)
        self.pending = ratings.pending_keeps(self.man.get("generated"), store_path)
        self.drops = ratings.drop_set(store_path)
        self.misfiled = ratings.misfiled_map(store_path)
        self.session = session
        self.loops = loop_categories()
        # {source path: (file hash, frames)} from the database, or None without one
        self.rows = _rows(session, {e["src"] for _c, e in self.entries} | self.drops) if session else None

    def sample_paths(self, ids) -> dict | None:
        """{sample id: source path} from the database, or None without one."""
        if self.session is None:
            return None
        from sqlalchemy import select

        from ...db.models import Sample
        return dict(self.session.execute(select(Sample.id, Sample.path).where(Sample.id.in_(sorted(ids)))).all())

    def path(self, c, e) -> Path:
        return self.root / c / e["out"]

    def kept(self, c, e) -> bool:
        return self.pins.get(e.get("src")) == c


def _rows(session, paths) -> dict:
    from sqlalchemy import select

    from ...db.models import Sample
    paths, out = sorted(p for p in paths if p), {}
    for i in range(0, len(paths), 900):
        for p, h, d, sr in session.execute(select(Sample.path, Sample.file_hash, Sample.duration_s,
                                                  Sample.sample_rate).where(Sample.path.in_(paths[i:i + 900]))):
            out[p] = (h, int(round(d * sr)) if d and sr else None)
    return out


def check_files(m: Master):
    """The manifest lists every file on disk, each with the audio its out_md5 records."""
    on_disk = {p.relative_to(m.root).as_posix() for p in m.root.rglob("*")
               if p.suffix.lower() == ".wav" and p.is_file()
               and not p.relative_to(m.root).parts[0].startswith(("_", "."))}
    listed = {f"{c}/{e['out']}" for c, e in m.entries + m.sets}
    yield judged("manifest matches disk", [(p, "missing") for p in sorted(listed - on_disk)]
                 + [(p, "not in the manifest") for p in sorted(on_disk - listed)], note=f"{len(listed)} files")
    yield judged("every file has an out_md5", [f"{c}/{e['out']}" for c, e in m.entries + m.sets if not e.get("out_md5")])
    yield judged("every file's audio matches its out_md5", [
        f"{c}/{e['out']}" for c, e in m.entries + m.sets
        if e.get("out_md5") and m.path(c, e).is_file() and md5_file(m.path(c, e)) != e["out_md5"]])


def check_copies(m: Master):
    """One category a source, and no two files with the same audio (or byte copies of one
    source, by the database's hashes), unless both are rated Keep."""
    cats = defaultdict(set)
    for c, e in m.entries:
        cats[e["src"]].add(c)
    yield judged("every source in one category", [(os.path.basename(s), "/".join(sorted(cs)))
                                                  for s, cs in cats.items() if len(cs) > 1])
    groups = defaultdict(list)
    for c, e in m.entries:
        if e.get("out_md5"):
            groups[("out", e["out_md5"])].append((c, e))
        h = (m.rows or {}).get(e["src"], (None,))[0]
        if h:
            groups[("src", h)].append((c, e))
    alike: dict = {FAIL: set(), WARN: set()}
    for (by, _k), g in groups.items():
        if len({e["src"] for _c, e in g}) > 1 and not all(m.kept(c, e) for c, e in g):
            # two packs' copies of one cycle at different levels are byte-identical once
            # normalized: within a category that's worth a look; byte copies of one source,
            # or one sound in two categories, aren't
            one = by == "out" and len({c for c, _e in g}) == 1
            alike[WARN if one else FAIL].add(" = ".join(sorted(f"{c}/{e['out']}" for c, e in g)))
    yield judged("no two files hold the same audio (byte copies of a source, or across categories)",
                 sorted(alike[FAIL]))
    yield judged("no two files in a category with byte-identical audio (check by ear)", sorted(alike[WARN]),
                 level=WARN)


def check_limits(m: Master):
    """At most MAX_PER_FAMILY files a folder (Keeps too) and FOLDER_MAX folders a category,
    apart from the loop categories' tempo ranges; no two folders differing only by case
    (they merge on the cards and on a Mac)."""
    big, many, case, too_long = [], [], [], []
    for c in sorted(m.man.get("categories") or {}):
        d = m.root / c
        fams = [f for f in d.iterdir() if f.is_dir() and not f.name.startswith((".", "_"))] if d.is_dir() else []
        big += [(f"{c}/{f.name}", n) for f in fams
                if (n := sum(1 for p in f.iterdir() if p.suffix.lower() == ".wav")) > limits.MAX_PER_FAMILY]
        if len(fams) > limits.FOLDER_MAX and c not in m.loops:
            many.append((c, len(fams)))
        case += [(c, n) for n, k in Counter(f.name.lower() for f in fams).items() if k > 1]
    yield judged(f"no folder over {limits.MAX_PER_FAMILY} files", big)
    yield judged(f"no category over {limits.FOLDER_MAX} folders (loops aside)", many)
    yield judged("no two folders differ only by letter case", case)
    names = m.man.get("name_limits")
    if names:       # (the build records them: one name per file on every device's path)
        for c, e in m.entries:
            stem = os.path.splitext(os.path.basename(e["out"]))[0]
            if len(e["family"]) > names["family"]:
                too_long.append((f"{c}/{e['family']}", f"folder {len(e['family'])}"))
            if len(re.sub(r"_\d+$", "", stem)) > names["stem"] or len(stem) > names["stem"] + 3:
                too_long.append((f"{c}/{e['out']}", f"name {len(stem)}"))
        yield judged(f"names within {names['stem']} characters, folders within {names['family']}",
                     sorted(set(too_long)))


def check_sets(m: Master):
    """KITS and SLICE files are copies of curated files (a kit file maybe turned down by its
    gain_db), and every kit has a kick, a snare, a closed and an open hat."""
    import soundfile as sf
    ent = {f"{c}/{e['out']}": (c, e) for c, e in m.entries}
    bad, roles = [], defaultdict(set)
    for s, e in m.sets:
        a, b = m.root / s / e["out"], m.root / (e.get("came_from") or "")
        g = e.get("gain_db") if s == "KITS" else None
        if not (a.is_file() and b.is_file() and e.get("came_from") in ent):
            bad.append(f"{s}/{e['out']}")
        elif not g and a.read_bytes() != b.read_bytes():
            bad.append(f"{s}/{e['out']}")
        elif g:
            (ya, sra), (yb, srb) = sf.read(str(a), always_2d=True), sf.read(str(b), always_2d=True)
            if sra != srb or ya.shape != yb.shape or (
                    ya.size and float(np.max(np.abs(ya - yb * 10 ** (g / 20.0)))) > 3.0 / 32768):
                bad.append(f"{s}/{e['out']}")
        if s == "KITS" and e.get("came_from") in ent and not e.get("take_of"):    # (a take: no role)
            c, ce = ent[e["came_from"]]
            roles[e["family"]].add(("HATS", ce.get("band") == "open") if c == "HATS" else c)
    yield judged("set files are copies of curated files (kit files maybe turned down)", bad)
    need = {"KICKS", "SNARES", ("HATS", False), ("HATS", True)}
    yield judged("every kit has a kick, a snare, a closed and an open hat",
                 [k for k, r in sorted(roles.items()) if not need <= r])


def check_ratings(m: Master):
    """No Drop (or, by the database, a byte copy of one) and no Misfiled file in the category
    it was rated out of; every Keep in the category it was rated in."""
    dropped = {(m.rows or {}).get(p, (None,))[0] for p in m.drops} - {None}
    leak = [f"{c}/{e['out']}" for c, e in m.entries if e["src"] in m.drops
            or (not m.kept(c, e) and (m.rows or {}).get(e["src"], (None,))[0] in dropped)]
    yield judged("no Drop in the master", leak)
    yield judged("no Misfiled file in the category it was rated out of",
                 [f"{c}/{e['out']}" for c, e in m.entries if m.misfiled.get(e["src"]) == c and not m.kept(c, e)])
    held = {(e["src"], c) for c, e in m.entries}
    lost = {p: c for p, c in m.pins.items() if (p, c) not in held}
    # (a Keep given since this build on a sound it left out waits for the next one)
    waiting = m.pending & set(lost)
    lost = {p: c for p, c in lost.items() if p not in waiting}
    # two Keeps on one recording: the master holds it once, by either
    same = _held_by_another_keep(m, lost, held) if lost else set()
    lost = {p: c for p, c in lost.items() if p not in same}
    gone = {}
    if lost:
        from ..ratings import missing_keeps
        gone = dict(missing_keeps(m.session, pins=lost))
    if m.pins:
        yield judged(f"every Keep in its category ({len(m.pins) - len(waiting)} keeps)",
                     [(os.path.basename(p), c) for p, c in sorted(lost.items()) if p not in gone])
    if gone:
        yield Result(WARN, "Keeps whose source is gone (moved or deleted; `fourier review rate <name> clear` "
                           "removes the rating)", "; ".join(os.path.basename(p) for p in sorted(gone)))


def _held_by_another_keep(m: Master, lost, held) -> set:
    """The lost Keeps this build left out as a copy of a file that is itself rated Keep and in
    its category: the why log says which file each repeats (why_log.repeats)."""
    if m.session is None:
        return set()
    from sqlalchemy import select

    from ...db.models import Sample
    ids = {p: i for i, p in m.session.execute(select(Sample.id, Sample.path).where(Sample.path.in_(sorted(lost))))}
    docs: dict = {}
    out = set()
    for src, cat in lost.items():
        sid, c = ids.get(src), cat
        for _step in range(5):                   # (a copy's keeper may be a copy in turn)
            if c not in docs:
                docs[c] = why_log.read(m.root, c) or {}
            sid = why_log.repeats(docs[c], sid) if sid is not None else None
            path = (m.sample_paths({sid}) or {}).get(sid) if sid is not None else None
            if path is None or path not in m.pins:
                break
            c = m.pins[path]
            if (path, c) in held:
                out.add(src)
                break
    return out


def check_why(m: Master):
    """What the why logs say left for another file left for one the master holds: a copy's
    keeper (by the database's sample ids), a note's set mate on its C; and every file that
    left since the previous build has a reason."""
    if not why_log.folder(m.root).is_dir():
        return
    docs = {c: (why_log.read(m.root, c) or {}).get("out") or {} for c in m.man.get("categories") or {}}
    names = defaultdict(set)
    for c, e in m.entries:
        names[c].add(os.path.basename(e["src"]))
    gone, n = [], 0
    for c, out in docs.items():
        for sid, det in (out.get("one_note_per_c") or {}).items():
            n += 1
            if isinstance(det, list) and det and det[0] not in names[c]:
                gone.append((f"{c}: sample {sid}", f"left for {det[0]}, which {c} doesn't hold"))
        for sid, det in (out.get("cross_note") or {}).items():
            n += 1
            if isinstance(det, list) and len(det) > 1 and det[1] not in names[det[0]]:
                gone.append((f"{c}: sample {sid}", f"left for {det[0]}'s {det[1]}, which it doesn't hold"))
    if n:
        yield judged(f"a note left out for another note of its set on its C left for one the master holds "
                     f"({n} left out)", gone)
    copies = [(c, reason, int(sid), int(k)) for c, out in docs.items() for reason in ("copy", "cross_copy")
              for sid, k in (out.get(reason) or {}).items() if str(sid).isdigit() and str(k).isdigit()]
    path = m.sample_paths({i for _c, _r, s, k in copies for i in (s, k)}) if copies else {}
    if path is None:
        yield Result(WARN, "every copy left out has its keeper in the master", "skipped (no database)")
    elif copies:
        where = defaultdict(set)
        for c, e in m.entries:
            where[e["src"]].add(c)
        yield judged("every copy left out has its keeper in the master", [
            (f"{c}/{os.path.basename(path.get(s, str(s)))}", f"keeper {os.path.basename(path.get(k, str(k)))} isn't")
            for c, reason, s, k in sorted(copies)
            if not (c in where.get(path.get(k), ()) if reason == "copy" else where.get(path.get(k)))])
    yield from _leavers(m)


def _leavers(m: Master):
    from ..builddiff import change_rows, previous_build
    try:
        prev = previous_build(m.man)
    except Exception:
        prev = None
    if prev is None:
        return
    rows = [r for r in change_rows(prev, m.man, m.root, pins=m.pins) if r["change"] == "left"]
    if not rows:
        return
    gone = sum(1 for r in rows if not r.get("to"))          # (not moved to another category)
    yield judged(f"every file that left since the previous build has a logged reason ({gone} left)",
                 [(r["category"], os.path.basename(r["src"] or "")) for r in rows if not r["reason"]], level=WARN)


TEMPO_RANGE = re.compile(r"(?:^|-)(\d{3})-(\d{3})bpm(?:-|$)")
ONE_TEMPO = re.compile(r"(?:^|-)(\d{3})bpm(?:-|$)")


def check_records(m: Master):
    """What the manifest records about each file holds: processed, loops with a tempo inside
    their folder's range, one band a folder, tuning within its cap and, by a root read from
    the audio, onto C."""
    yield judged("every file went through export processing (no verbatim fallbacks)",
                 [f"{c}/{e['out']}" for c, e in m.entries if e.get("dsp_fallback")])
    yield judged("every drum loop and phrase has a tempo (Keeps aside)",
                 [f"{c}/{e['out']}" for c, e in m.entries if c in m.loops and not e.get("bpm") and not m.kept(c, e)])
    band = []
    for c, e in m.entries:
        t = e.get("bpm_fold") or e.get("bpm")
        if c not in m.loops or not t:
            continue
        r, one = TEMPO_RANGE.search(e["family"]), ONE_TEMPO.search(e["family"])
        if (r and not int(r.group(1)) - 0.5 <= t <= int(r.group(2)) + 0.5) \
                or (not r and one and abs(t - int(one.group(1))) > 2.5):
            band.append((f"{c}/{e['out']}", f"{t:g} BPM"))
    yield judged("loops inside their folder's tempo range", band)
    bands = defaultdict(set)
    for c, e in m.entries:
        bands[(c, e["family"])].add(e.get("band"))
    yield judged("every folder holds one band (closed or open hats, one FX type, ...)",
                 [(f"{c}/{f}", "/".join(sorted(map(str, b)))) for (c, f), b in sorted(bands.items()) if len(b) > 1])
    tuned = [(c, e) for c, e in m.entries if e.get("retune") is not None and not e.get("loop_row")]
    yield judged("tuning moves a one-shot at most a tritone (VOX, PIANO and ACOUSTIC 3 semitones)",
                 [(f"{c}/{e['out']}", f"{e['retune']:+.2f}") for c, e in tuned if abs(e["retune"]) > retune_cap(c) + 1e-6])
    yield judged("a detected root plus its retune is a C", [
        (f"{c}/{e['out']}", f"{e['root_midi']:.2f} {e['retune']:+.2f}") for c, e in tuned
        if e.get("root_src") in (*SOUND_ROOTS, "chunk") and e.get("root_midi") is not None
        and abs(pc_off(e["root_midi"] + e["retune"])) >= 0.5])


CHECKS = (check_files, check_copies, check_limits, check_sets, check_ratings, check_why, check_records)
