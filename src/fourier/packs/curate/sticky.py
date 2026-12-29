"""The previous build: what a category had last time.

Its families and sources (_previous_families, _previous_sources, followed through moved
paths), the sticky names a family keeps (_apply_sticky_names, STICKY_SHARE), and the why log's
account of each file it had (_why_prev).
"""
from __future__ import annotations

import os
import re
import unicodedata
from collections import defaultdict

import numpy as np
from sqlalchemy import select, text

from ...db.models import Sample
from ..curate_config import STEM_MAX, FAMILY_NAME_MAX, NOTE_LEAD_CATS, GENRE_SUPPORT_MIN
from ...places import library_rel
from ...devices.exporter import canonical_stem
from .. import manifests

from .families import _GENRE_RX, _backed, genre_evidence


_PREV_FAMS: dict = {}
STICKY_SHARE = 0.5


def _repicked() -> frozenset:
    """The categories this build picks afresh while the others keep their picks (FOURIER_REPICK, their
    names with commas between). In those only the sounds you rated 4 or 3 hold the places they had."""
    from ..curate_config import CATEGORIES
    got = frozenset(c.strip().upper() for c in os.environ.get("FOURIER_REPICK", "").split(",") if c.strip())
    if wrong := sorted(got - set(CATEGORIES)):
        raise ValueError(f"FOURIER_REPICK: no category {', '.join(wrong)}")
    return got


def _liked() -> set:
    """The sources you rated 4 or 3, whether that pins them or only teaches, and the ones you agreed to keep."""
    from ..ratings import keep_pins, keepers
    return set(keep_pins()) | keepers()


def _previous_families(category):
    """{family: set(source path)} for a category in the latest archived build
    (builddiff.latest_archived), or {} with none: each source where it is now when an older
    version's library walk found it moved since (_moved_paths), so a renamed library folder
    keeps the same picks. Of a category picked afresh (_repicked), only the ones you rated 4 or 3.
    The archived build is read once a process."""
    if "doc" not in _PREV_FAMS:
        doc = None
        try:
            from ..builddiff import latest_archived
            last = None if os.environ.get("FOURIER_NO_STICKY") else latest_archived()
            if last is not None:
                doc = manifests.read(last)
        except Exception:
            doc = None
        _PREV_FAMS["doc"] = doc
        _PREV_FAMS["moves"] = _moved_paths() if doc else {}
    doc = _PREV_FAMS["doc"] or {}
    now = _PREV_FAMS.get("moves") or {}
    out = defaultdict(set)
    for e in ((doc.get("categories") or {}).get(category) or {}).get("entries", []):
        out[e["family"]].add(now.get(e["src"], e["src"]))
    if out and category in _repicked():
        if "liked" not in _PREV_FAMS:
            _PREV_FAMS["liked"] = _liked()
        liked = _PREV_FAMS["liked"]
        return defaultdict(set, {f: got for f, srcs in out.items() if (got := srcs & liked)})
    return out


def _stood(category) -> set:
    """The sources that won their place in the latest archived build with a teaching 2 or 1 against them."""
    _previous_families(category)                     # loads the archived build once
    now = _PREV_FAMS.get("moves") or {}
    was = (((_PREV_FAMS["doc"] or {}).get("categories") or {}).get(category) or {}).get("entries", [])
    return {now.get(e["src"], e["src"]) for e in was if (e.get("lean") or 0) < 0}


def _previous_ratings(category) -> dict:
    """The category in the latest archived build: its `ratings` and `pool`, the hashes of the
    ratings it followed and of the files they chose among, if it did, and a scaled `budget`."""
    _previous_families(category)                     # loads the archived build once
    if category in _repicked():
        return {}
    return ((_PREV_FAMS["doc"] or {}).get("categories") or {}).get(category) or {}


def _moved_paths() -> dict:
    """{old path: where it is now} for the samples an older version's library walk found
    moved (the missing_files rows' moved_to), a chain of moves followed to its end. Empty
    when no walk recorded a move."""
    try:
        from ...db.session import session_scope
        with session_scope() as s:
            pairs = dict(s.execute(text(  # type: ignore[arg-type]
                "SELECT path, moved_to FROM missing_files WHERE moved_to IS NOT NULL")).all())
    except Exception:
        return {}
    out = {}
    for old in pairs:
        cur, seen = old, {old}
        while cur in pairs and pairs[cur] not in seen:
            cur = pairs[cur]
            seen.add(cur)
        if cur != old:
            out[old] = cur
    return out


def _previous_sources(category) -> dict:
    """{source path in the latest archived build: where it is now} for a category, as
    _previous_families has them but also when the build isn't sticky (FOURIER_NO_STICKY):
    the files whose leaving the why log explains (prev) and the changelog lists."""
    _previous_families(category)                     # loads the archived build once
    doc, now = _PREV_FAMS.get("doc"), _PREV_FAMS.get("moves") or {}
    if doc is None and os.environ.get("FOURIER_NO_STICKY"):
        if "unsticky" not in _PREV_FAMS:
            try:
                from ..builddiff import latest_archived
                last = latest_archived()
                d = manifests.read(last) if last is not None else None
            except Exception:
                d = None
            _PREV_FAMS["unsticky"] = (d, _moved_paths() if d else {})
        doc, now = _PREV_FAMS["unsticky"]
    return {e["src"]: now.get(e["src"], e["src"])
            for e in (((doc or {}).get("categories") or {}).get(category) or {}).get("entries", [])}


def _missing_ids(session, ids) -> set:
    """The ones of these sample ids marked missing (missing_files)."""
    from ...metadata.rows import missing_marked
    ids = sorted({int(i) for i in ids})
    if not ids:
        return set()
    try:
        if not missing_marked(session):
            return set()
        got = set()
        for k in range(0, len(ids), 500):
            got |= {int(x) for (x,) in session.execute(text(
                "SELECT sample_id FROM missing_files WHERE sample_id IN (%s)"
                % ",".join(str(i) for i in ids[k:k + 500])))}
        return got
    except Exception:          # the why log is best effort, never a failed build
        return set()


def _why_prev(session, category, prev, rows, why, homes, picked=()):
    """The why log's record of the previous build's files (prev: {source path there: where it
    is now}): {source there: sample id or None}, for the changelog and `fourier verify`. Each
    one that wasn't among this category's candidates (`rows`) and that no step recorded gets
    the reason it wasn't: gone from the library or the database (missing), routed to another
    category (homed_elsewhere: a home, or a Keep there) or no longer offered to this one
    (not_candidate: its labels, tags or pack no longer say it is one)."""
    if not prev:
        return {}
    pid = {r.path: int(r.id) for r in rows}
    need = sorted({p for p in prev.values() if p not in pid})
    pid.update(_sample_ids(need) if need else {})
    out = {old: pid.get(now) for old, now in prev.items()}
    seen = {i for ids in why.values() for i in ids}
    fetched = {int(r.id) for r in rows}
    lost = [(now, out[old]) for old, now in sorted(prev.items())
            if now not in picked and (out[old] is None or (out[old] not in seen and out[old] not in fetched))]
    if not lost:
        return out
    gone = _missing_ids(session, [i for _p, i in lost if i is not None])
    from ..ratings import keep_pins
    pins = keep_pins()
    for now, i in lost:
        if i is None or i in gone:
            if i is not None:
                why.setdefault("missing", {})[i] = None
            continue
        home = pins.get(now) or (homes or {}).get(i)
        if home and home != category:
            why.setdefault("homed_elsewhere", {})[i] = home
        else:
            why.setdefault("not_candidate", {})[i] = None
    return out


def _previous_outnames(category):
    """{source path: file name} for a category in the latest archived build (stable picks),
    by where each source is now (_previous_families)."""
    _previous_families(category)                     # loads the archived build once
    doc = _PREV_FAMS.get("doc") or {}
    now = _PREV_FAMS.get("moves") or {}
    return {now.get(e["src"], e["src"]): os.path.basename(e["out"])
            for e in ((doc.get("categories") or {}).get(category) or {}).get("entries", [])}


def _previous_levels(category) -> dict:
    """{folder: the loudness (dB) the latest archived build brought its files to}; a category picked afresh has none."""
    _previous_families(category)                     # loads the archived build once
    was = ((_PREV_FAMS["doc"] or {}).get("categories") or {}).get(category) or {}
    return {} if category in _repicked() else dict(was.get("levels") or {})


def _own_names(stem, limit):
    """The names a file of this stem may carry: its canonical stem, or it with _2, _3 ..."""
    base = canonical_stem(stem, limit)
    return base, lambda k: f"{canonical_stem(stem, limit - len(str(k)) - 1)}_{k}"


def _naming_order(picks, rec, prev_names):
    """The order a folder's picks take their names in (_choose_outname): files the previous
    build named first, so a newcomer with the same stem gets the "_2" and a path never starts
    holding a different sample; newcomers by source path, so two of one name get the same
    names whatever order the picks came in."""
    def key(i):
        new = rec[i]["path"] not in prev_names
        return new, rec[i]["path"] if new else ""
    return sorted(picks, key=key)


def _spelled_right(stem):
    """A name an unzip read under the wrong code page (its UTF-8 bytes shown as cp437), as it
    was meant; any other name as it is."""
    if stem.isascii():
        return stem
    try:
        return " ".join(unicodedata.normalize("NFC", stem).encode("cp437").decode("utf-8").split())
    except UnicodeError:
        return stem


def _choose_outname(stem, taken, prev_name=None, limit=None):
    """A file's name in its folder (`taken`: the names already there, lowercased; APFS and
    FAT32 cards fold case). Its previous build's name when that is still one of its own names
    and free, else the canonical stem, else stem_2, stem_3 ...
    So a name is never given to a different sample while its owner is still in the folder."""
    limit = limit or STEM_MAX
    base, kth = _own_names(stem, limit)
    if prev_name and prev_name.lower() not in taken:
        pstem = os.path.splitext(prev_name)[0]
        m = re.search(r"_(\d+)$", pstem)
        if pstem == base or (m and int(m.group(1)) >= 2 and pstem == kth(int(m.group(1)))):
            return prev_name
    out, k = f"{base}.wav", 2
    while out.lower() in taken:
        out, k = f"{kth(k)}.wav", k + 1
    return out


def _name_still_true(name, c, rels, texts, category):
    """May a folder keep an older name: every envelope word still holds (TRAIT_GATES), every
    genre / machine / instrument word is backed by its files, no excluded word, short enough."""
    from ..naming import TRAIT_GATES, trait_ok
    from ..curate_config import NAME_EXCLUDE_WORDS
    if len(name) > FAMILY_NAME_MAX:
        return False
    toks = name.lower().split("-")
    joined = " ".join(toks)
    for w in TRAIT_GATES:
        if w in name.lower() and w in (joined.replace(" ", "-") if "-" in w else toks) and not trait_ok(w, c):
            return False
    if set(toks) & NAME_EXCLUDE_WORDS.get(category, set()):
        return False
    from ..naming import NOUN_DROP
    if set(toks) & NOUN_DROP.get(category, set()):
        return False                   # an older name still carrying the category noun
    for w, (word_rx, path_rx) in _GENRE_RX.items():
        if w != c.get("band") and word_rx.search(joined) and np.mean([bool(path_rx.search(r)) for r in rels]) < GENRE_SUPPORT_MIN:
            return False
    return _backed(joined, texts, category, c.get("band"))


_LEAD_RE = re.compile(r"^(?:(?:[a-z]+-)?(?:\d{3}(?:-\d{3})?bpm|freetempo)(?:-tops)?|classic-breaks(?:-\d{3}(?:-\d{3})?bpm)?|[a-z]+-[a-g]s?\d(?=-|$))")


def _name_lead(name):
    """A folder name's lead: role and tempo ("live-120-135bpm", "125-130bpm-tops"), band
    and note ("mallet-c5"), else its first word ("ride", "closed")."""
    m = _LEAD_RE.match(name or "")
    return m.group(0) if m else (name or "").split("-")[0]


def _same_lead(a, b, cfg) -> bool:
    """Whether two names lead alike: the same band, tempo or note. In SNARES only the rims are named
    for their band, so a snare folder's first word is a trait like any other."""
    if cfg.get("band") == "snare":
        return (_name_lead(a) == "rim") == (_name_lead(b) == "rim")
    return _name_lead(a) == _name_lead(b)


def _apply_sticky_names(clusters, category, rec, cfg):
    """Keep a folder's name from the previous build when at least STICKY_SHARE of its files
    came from that folder, the lead (tempo / band / note) is unchanged and the name is
    still true (_name_still_true) and unique: names stay put across rebuilds (dropping one
    folder can change the traits of many of the others)."""
    from ..naming import name_collides, twin_names
    prev = _previous_families(category)
    if not prev:
        return 0
    led = bool(cfg.get("band") or cfg.get("tempo_bands") or category in NOTE_LEAD_CATS
               or cfg.get("kind") == "instrument")
    cand = []
    for j, c in enumerate(clusters):
        srcs = {rec[i]["path"] for i in (c.get("_pick") or c["idxs"])}
        for fam, old in prev.items():
            sh = len(srcs & old) / max(1, len(srcs))
            if sh >= STICKY_SHARE and fam != c["name"]:
                cand.append((sh, j, fam))
    n = 0
    taken_old = set()
    for sh, j, fam in sorted(cand, key=lambda t: (-t[0], t[1], t[2])):
        c = clusters[j]
        if c.get("sticky") or fam in taken_old:
            continue
        if led and not _same_lead(fam, c["name"], cfg):
            continue                   # a different band, tempo or note: the name would lie
        others = [clusters[k]["name"].lower() for k in range(len(clusters)) if k != j]
        if name_collides(fam, others) or any(twin_names(fam, o) for o in others):
            continue                   # (a kept name one word off a sibling's reads as it)
        pk = c.get("_pick") or c["idxs"]
        paths = [library_rel(rec[i]["path"] or "") for i in pk]
        rels = [genre_evidence(category, r_, rec[i].get("bpm_fold") or rec[i].get("bpm"), rec[i].get("band"))
                for r_, i in zip(paths, pk)]
        texts = [r_ + " | " + " ".join(rec[i].get("ab") or []) for r_, i in zip(paths, pk)]
        if not _name_still_true(fam, c, rels, texts, category):
            continue
        c["name"], c["sticky"] = fam, True
        taken_old.add(fam)
        n += 1
    return n


def _sample_ids(srcs) -> dict:
    """{source path: sample id} for these sources; {} without a database."""
    from ...db.session import db_exists, session_scope
    want = sorted(set(srcs))
    if not want or not db_exists():
        return {}
    out = {}
    try:
        with session_scope() as s:
            for i in range(0, len(want), 500):
                for sid, path in s.execute(select(Sample.id, Sample.path)
                                           .where(Sample.path.in_(want[i:i + 500]))):
                    out[path] = int(sid)
    except Exception:          # the why log is best effort, never a failed build
        return {}
    return out
