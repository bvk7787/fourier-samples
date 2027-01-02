"""The previous build: what a category had last time.

Its families and sources (_previous_families, _previous_sources, followed through moved
paths), its folders, levels and settings, which of its categories and rules this build looks at
afresh (_repicked, _swept), and the why log's account of each file it had (_why_prev).
"""
from __future__ import annotations

import os
import re
import unicodedata
from collections import defaultdict

from sqlalchemy import select, text

from ...db.models import Sample
from ...paths import fourier_home
from ..curate_config import STEM_MAX
from ...devices.exporter import canonical_stem
from .. import manifests, state

_PREV_FAMS: dict = {}
# Rules that say there are better sounds, or enough of a kind. They turn new files away, and touch a pick of the
# last build only when a sweep names them (_swept)
SHARES = frozenset({"static", "less_sure", "another_drum", "one_drum", "shakers_full", "pack_most", "part_full", "override_capped",
                    "choir_capped", "dir_capped", "pack_capped", "instr_capped", "vendor_capped", "routed_capped"})


def _repicked() -> frozenset:
    """The categories this build picks afresh while the others keep their picks (FOURIER_REPICK, their
    names with commas between). In those only the sounds you rated 4 or 3 hold the places they had."""
    from ..curate_config import CATEGORIES
    got = frozenset(c.strip().upper() for c in os.environ.get("FOURIER_REPICK", "").split(",") if c.strip())
    if wrong := sorted(got - set(CATEGORIES)):
        raise ValueError(f"FOURIER_REPICK: no category {', '.join(wrong)}")
    return got


def _swept(category) -> frozenset:
    """The SHARES rules this build applies to a category's old picks too: FOURIER_SWEEP, like SYNTH:static, with
    commas between. What you rated 4 or 3 or agreed to keep stays."""
    from ..curate_config import CATEGORIES
    asked = [x.strip().partition(":") for x in os.environ.get("FOURIER_SWEEP", "").split(",") if x.strip()]
    if wrong := ["".join(x) for x in asked if x[0].upper() not in CATEGORIES or x[2] not in SHARES]:
        raise ValueError(f"FOURIER_SWEEP: no such category and rule: {', '.join(wrong)}")
    return frozenset(rule for cat, _, rule in asked if cat.upper() == category)


def _round_share() -> int:
    """The percent of each category an improvement round may swap in this build (FOURIER_ROUND), or 0. Only a trial's build may:
    you see its swaps before anything of yours changes."""
    share = int(os.environ.get("FOURIER_ROUND") or 0)
    if share and not fourier_home().with_name("trial.json").exists():
        raise ValueError("FOURIER_ROUND is for a trial's build: `fourier trial NAME --round` asks for an improvement round")
    return share


def _liked() -> set:
    """The sources you rated 4 or 3, whether that pins them or only teaches, and the ones you agreed to keep."""
    from ..ratings import keep_pins, keepers
    return set(keep_pins()) | keepers()


def _previous_families(category):
    """{family: set(source path)} for a category in the latest archived build
    (builddiff.latest_archived), or {} with none: each source where it is now when an older
    version's library walk found it moved since (_moved_paths), so a renamed library folder
    keeps the same picks. Of a category picked afresh (_repicked), only the ones you rated 4 or 3.
    The archived build is read once a process; one that can't be read stops the build (state.py)."""
    if "doc" not in _PREV_FAMS:
        doc = None if os.environ.get("FOURIER_NO_STICKY") else state.previous_build()
        _PREV_FAMS["doc"] = doc
        _PREV_FAMS["moves"] = _moved_paths() if doc else {}
    now = _PREV_FAMS.get("moves") or {}
    out = defaultdict(set)
    for e in _previous(category).get("entries", []):
        if not e.get("rider"):           # (a kit's rider sat on top of the budget: it holds no place)
            out[e["family"]].add(now.get(e["src"], e["src"]))
    if out and category in _repicked():
        if "liked" not in _PREV_FAMS:
            _PREV_FAMS["liked"] = _liked()
        liked = _PREV_FAMS["liked"]
        return defaultdict(set, {f: got for f, srcs in out.items() if (got := srcs & liked)})
    return out


def _previous_picks(category) -> set:
    """The sources of a category's picks in the latest archived build (_previous_families)."""
    return set().union(*_previous_families(category).values())


def _previous_folders(category) -> dict:
    """{source: (its folder, its band)} of a category's picks in the latest archived build."""
    _previous_families(category)                     # loads the archived build once
    now = _PREV_FAMS.get("moves") or {}
    return {now.get(e["src"], e["src"]): (e["family"], e.get("band")) for e in _previous(category).get("entries", ()) if not e.get("rider")}


def _in_kits() -> set:
    """The sources of the latest archived build's kits."""
    _previous_families(None)                         # loads the archived build once
    kits = ((_PREV_FAMS.get("doc") or {}).get("sets") or {}).get("KITS") or {}
    now = _PREV_FAMS.get("moves") or {}
    return {now.get(e.get("src"), e.get("src")) for e in kits.get("entries", ())}


def _previous(category) -> dict:
    """A category as the latest archived build's manifest has it."""
    return ((_PREV_FAMS.get("doc") or {}).get("categories") or {}).get(category) or {}


def _previous_places() -> dict:
    """{source: its category} of every pick in the latest archived build."""
    _previous_families(None)                         # loads the archived build once
    return {src: c for c in sorted((_PREV_FAMS.get("doc") or {}).get("categories") or {}) for src in _previous_folders(c)}


def _previous_setting(name, default):
    """What a curate_config setting was in the latest archived build."""
    return ((_PREV_FAMS.get("doc") or {}).get("overrides") or {}).get(f"curate_config.{name}", default)


def _previous_start(category) -> str | None:
    """When the latest archived build began this category."""
    _previous_families(category)                     # loads the archived build once
    return _previous(category).get("began") or (_PREV_FAMS.get("doc") or {}).get("generated")


def _moved_paths() -> dict:
    """{old path: where it is now} for the samples an older version's library walk found
    moved (the missing_files rows' moved_to), a chain of moves followed to its end. Empty
    when no walk recorded a move."""
    from ...db.session import db_exists, session_scope
    if not db_exists():
        return {}
    with state.database(), session_scope() as s:
        pairs = dict(s.execute(text(  # type: ignore[arg-type]
            "SELECT path, moved_to FROM missing_files WHERE moved_to IS NOT NULL")).all())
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
    now = _PREV_FAMS.get("moves") or {}
    return {now.get(e["src"], e["src"]): os.path.basename(e["out"])
            for e in _previous(category).get("entries", [])}


def _previous_levels(category) -> dict:
    """{folder: the loudness (dB) the latest archived build brought its files to}; a category picked afresh has none."""
    _previous_families(category)                     # loads the archived build once
    return {} if category in _repicked() else dict(_previous(category).get("levels") or {})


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
