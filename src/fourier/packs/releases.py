"""Releases on disk: what one holds, and the plan (diff) against one.

A *release* is a published immutable version (v1, v2, ...) under the releases folder, with
its manifest.json (what each file is and where it came from) and LATEST.txt naming the last.
read_release reads one from there, so `publish --dry-run --base v2` can diff the master
against a release before publishing and say which files it would add, move, change or
remove. What a device holds is protected by its lock (packs/device_lock.py): a render keeps
every locked path's audio whatever the master did.

Older databases hold `release` and `release_file` tables an earlier publish wrote; nothing
reads or writes them now, and they're left as they are.
"""
from __future__ import annotations

import os
from typing import NamedTuple

from sqlalchemy import select

from ..places import releases_root
from . import manifests

# Canonical releases live here: <[output] publish>/releases (fourier/places.py), read once
RELEASES_ROOT = releases_root()

def _md5_file(path):
    import hashlib

    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def manifest_counts(manifest: dict) -> dict:
    """What a master or release holds, counted the one way every command reports it:
    categories with files, the audio files in them (one per source), and the copies the
    kit and slice sets (KITS, SLICE) add."""
    cats = manifest.get("categories") or {}
    sets = manifest.get("sets") or {}
    n = {c: len(cd.get("entries") or ()) for c, cd in cats.items() if isinstance(cd, dict)}
    return {"categories": sum(1 for v in n.values() if v), "files": sum(n.values()),
            "set_files": sum(len(sd.get("entries") or ()) for sd in sets.values() if isinstance(sd, dict))}


def describe_counts(c: dict) -> str:
    """'7 categories, 66 audio files (+12 copies in the kit and slice sets)'."""
    out = (f"{c['categories']} categor{'y' if c['categories'] == 1 else 'ies'}, "
           f"{c['files']:,} audio files")
    if c.get("set_files"):
        out += f" (+{c['set_files']:,} copies in the kit and slice sets)"
    return out


def _path2id(session):
    from ..db.models import Sample
    return {p: i for i, p in session.execute(select(Sample.id, Sample.path)).all()}


class ReleaseFile(NamedTuple):
    """One audio file of a release (categories only; the kit and slice sets aren't here)."""
    category: str
    family: str | None
    out_path: str                 # CATEGORY/family/file.wav
    src_path: str | None
    src_sample_id: int | None     # the database's sample at src_path now
    out_md5: str | None
    support: int | None


def read_release(session, version, root=None) -> list[ReleaseFile] | None:
    """The files of release `version` under root (default: RELEASES_ROOT), from its
    manifest.json; for an older release without one, its WAVs with their MD5 (no sources).
    None when the release isn't there."""
    vdir = os.path.join(root or RELEASES_ROOT, version)
    mp = os.path.join(vdir, "manifest.json")
    if os.path.exists(mp):
        p2id = _path2id(session) if session is not None else {}
        return [ReleaseFile(cat, e.get("family"), f"{cat}/{e['out']}", e.get("src"),
                            p2id.get(e.get("src")), e.get("out_md5"), e.get("support"))
                for cat, cd in manifests.read(mp).get("categories", {}).items()
                for e in cd.get("entries", [])]
    if not os.path.isdir(vdir):
        return None
    out = []
    for dp, _, fs in os.walk(vdir):
        for f in sorted(fs):
            if f.lower().endswith(".wav"):
                rel = os.path.relpath(os.path.join(dp, f), vdir).replace(os.sep, "/")
                parts = rel.split("/")
                out.append(ReleaseFile(parts[0], parts[1] if len(parts) > 2 else "", rel, None, None,
                                       _md5_file(os.path.join(dp, f)), None))
    return out


def _master_entries(master_dir):
    """{out_path: entry} from a master's manifest.json."""
    man = manifests.read(os.path.join(master_dir, "manifest.json"))
    out = {}
    for cat, cd in man.get("categories", {}).items():
        for e in cd.get("entries", []):
            out[f"{cat}/{e['out']}"] = e
    return man, out


def plan(base_version, master_dir, log=print, root=None):
    """Diff the current master against a base release (under root, default RELEASES_ROOT).
    Reports adds / removes / content-changes / moves, and whether re-transferring would be
    additive (safe)."""
    base = read_release(None, base_version, root)
    if base is None:
        log(f"no release {base_version} at {os.path.join(root or RELEASES_ROOT, base_version)}")
        return None
    base_by_path = {r.out_path: r for r in base}
    base_md5 = {r.out_md5: r.out_path for r in base if r.out_md5}
    _, cur = _master_entries(master_dir)
    cur_paths, base_paths = set(cur), set(base_by_path)

    added = cur_paths - base_paths
    removed = base_paths - cur_paths
    unchanged, changed, unverified = 0, [], []
    for p in cur_paths & base_paths:
        bm, cm = base_by_path[p].out_md5, cur[p].get("out_md5")
        if not (bm and cm):
            unverified.append(p)      # no hash on one side: can't prove the audio is the same
        elif bm != cm:
            changed.append(p)
        else:
            unchanged += 1
    moved = [(base_md5[cur[p].get("out_md5")], p) for p in added
             if cur[p].get("out_md5") in base_md5 and base_md5[cur[p].get("out_md5")] in removed]
    moved_src = {a for a, _ in moved}
    moved_dst = {b for _, b in moved}
    pure_add = added - moved_dst
    pure_rem = removed - moved_src
    safe = not (pure_rem or changed or moved or unverified)

    log(f"plan: master vs {base_version}")
    log(f"  unchanged : {unchanged}")
    log(f"  ADDED     : {len(pure_add)}")
    log(f"  MOVED     : {len(moved)}   (the master renamed these; devices keep their locked paths)")
    log(f"  CHANGED   : {len(changed)}   (same path, different audio — breaks projects)")
    log(f"  REMOVED   : {len(pure_rem)}   (gone from the master; devices keep their copies)")
    if unverified:
        log(f"  UNVERIFIED: {len(unverified)}   (same path, no content hash to compare; "
            f"rebuild the manifest)")
    log("  => " + ("ADDITIVE — safe to re-transfer over the +Drive" if safe
                   else "NOT additive: a device keeps its locked paths when it renders the new "
                        "release (render DEVICE --release vN --dry-run shows any break)"))
    for a, b in list(moved)[:6]:
        log(f"       moved: {a}  ->  {b}")
    for p in sorted(pure_rem)[:6]:
        log(f"     removed: {p}")
    return dict(added=len(pure_add), moved=len(moved), changed=len(changed),
                removed=len(pure_rem), unchanged=unchanged, unverified=len(unverified), safe=safe)
