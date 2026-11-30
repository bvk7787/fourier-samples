"""DB-tracked releases and the plan (diff) against one.

A *release* is a published immutable version (v1, v2, ...). Its per-file manifest
is materialised into the DB (`release` / `release_file`), so `publish --dry-run --base v2`
can diff the master against a release before publishing and say which files it would
add, move, change or remove. What a device holds is protected by its lock
(packs/device_lock.py): a render keeps every locked path's audio whatever the master did.
"""
from __future__ import annotations

import os

from sqlalchemy import select, text

from ..places import releases_root
from . import manifests

# Canonical releases live here: <[output] publish>/releases (fourier/places.py), read once
RELEASES_ROOT = releases_root()

DDL = [
    """CREATE TABLE IF NOT EXISTS release (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        version TEXT UNIQUE,
        created_at TEXT, seed INTEGER, git_sha TEXT, config_hash TEXT,
        clap_model TEXT, n_files INTEGER, notes TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS release_file (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        release_id INTEGER, category TEXT, family TEXT,
        out_path TEXT, src_path TEXT, src_sample_id INTEGER,
        out_md5 TEXT, support INTEGER
    )""",
    "CREATE INDEX IF NOT EXISTS ix_relfile_rel ON release_file(release_id)",
    "CREATE INDEX IF NOT EXISTS ix_relfile_src ON release_file(src_sample_id)",
]


def _md5_file(path):
    import hashlib

    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _ddl(session):
    """The release tables."""
    for s in DDL:
        session.execute(text(s))
    session.commit()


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


def record_release(session, version, manifest, notes=""):
    """Insert a release + release_file rows from a build manifest dict (idempotent)."""
    _ddl(session)
    p2id = _path2id(session)
    rid = session.execute(text("SELECT id FROM release WHERE version=:v"), {"v": version}).scalar()
    if rid:
        session.execute(text("DELETE FROM release_file WHERE release_id=:r"), {"r": rid})
        session.execute(text("DELETE FROM release WHERE id=:r"), {"r": rid})
    cats = manifest.get("categories", {})
    nfiles = sum(len(c.get("entries", [])) for c in cats.values())
    session.execute(text(
        "INSERT INTO release(version,created_at,seed,git_sha,config_hash,clap_model,n_files,notes)"
        " VALUES(:v,:t,:s,:g,:c,:m,:n,:notes)"),
        dict(v=version, t=manifest.get("generated"), s=manifest.get("seed"),
             g=manifest.get("git_sha"), c=manifest.get("config_hash"),
             m=manifest.get("clap_model"), n=nfiles, notes=notes))
    rid = session.execute(text("SELECT id FROM release WHERE version=:v"), {"v": version}).scalar()
    for cat, cd in cats.items():
        for e in cd.get("entries", []):
            session.execute(text(
                "INSERT INTO release_file"
                "(release_id,category,family,out_path,src_path,src_sample_id,out_md5,support)"
                " VALUES(:r,:cat,:fam,:op,:sp,:sid,:md5,:sup)"),
                dict(r=rid, cat=cat, fam=e.get("family"), op=f"{cat}/{e['out']}",
                     sp=e.get("src"), sid=p2id.get(e.get("src")),
                     md5=e.get("out_md5"), sup=e.get("support")))
    session.commit()
    return dict(version=version, files=nfiles)


def import_version(session, version, root=RELEASES_ROOT, log=print):
    """Record a release from a published version's manifest.json, or scan its
    files when there is no manifest (an older release format: no source map)."""
    _ddl(session)
    vdir = os.path.join(root, version)
    mp = os.path.join(vdir, "manifest.json")
    if os.path.exists(mp):
        r = record_release(session, version, manifests.read(mp), notes="from manifest")
        log(f"{version}: recorded {r['files']} files from manifest")
        return r
    if not os.path.isdir(vdir):
        log(f"{version}: not found at {vdir}")
        return None
    session.execute(text("DELETE FROM release_file WHERE release_id IN "
                         "(SELECT id FROM release WHERE version=:v)"), {"v": version})
    session.execute(text("DELETE FROM release WHERE version=:v"), {"v": version})
    session.execute(text("INSERT INTO release(version,notes,n_files) VALUES(:v,:notes,0)"),
                    dict(v=version, notes="legacy scan (no source map)"))
    rid = session.execute(text("SELECT id FROM release WHERE version=:v"), {"v": version}).scalar()
    n = 0
    for dp, _, fs in os.walk(vdir):
        for f in fs:
            if f.lower().endswith(".wav"):
                rel = os.path.relpath(os.path.join(dp, f), vdir)
                parts = rel.split("/")
                session.execute(text(
                    "INSERT INTO release_file(release_id,category,family,out_path,out_md5) "
                    "VALUES(:r,:c,:f,:o,:m)"),
                    dict(r=rid, c=parts[0], f=(parts[1] if len(parts) > 2 else ""), o=rel,
                         m=_md5_file(os.path.join(dp, f))))
                n += 1
    session.execute(text("UPDATE release SET n_files=:n WHERE id=:r"), {"n": n, "r": rid})
    session.commit()
    log(f"{version}: recorded {n} files (legacy scan, no source map)")
    return dict(version=version, files=n)


def read_release(session, version):
    rid = session.execute(text("SELECT id FROM release WHERE version=:v"), {"v": version}).scalar()
    if not rid:
        return None
    return session.execute(text(
        "SELECT category,family,out_path,src_path,src_sample_id,out_md5,support "
        "FROM release_file WHERE release_id=:r"), {"r": rid}).all()


def list_releases(session):
    _ddl(session)
    return session.execute(text(
        "SELECT version,created_at,seed,git_sha,n_files,notes FROM release "
        "ORDER BY id")).all()


def _master_entries(master_dir):
    """{out_path: entry} from a master's manifest.json."""
    man = manifests.read(os.path.join(master_dir, "manifest.json"))
    out = {}
    for cat, cd in man.get("categories", {}).items():
        for e in cd.get("entries", []):
            out[f"{cat}/{e['out']}"] = e
    return man, out


def plan(session, base_version, master_dir, log=print):
    """Diff the current master against a base release. Reports adds / removes /
    content-changes / moves, and whether the release only adds files (safe)."""
    base = read_release(session, base_version)
    if base is None:
        log(f"no release {base_version} in the DB — run: fourier releases import {base_version}")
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
            f"re-import the release or rebuild the manifest)")
    log("  => " + ("ADDITIVE — safe to re-transfer over the +Drive" if safe
                   else "NOT additive: a device keeps its locked paths when it renders the new "
                        "release (render DEVICE --release vN --dry-run shows any break)"))
    for a, b in list(moved)[:6]:
        log(f"       moved: {a}  ->  {b}")
    for p in sorted(pure_rem)[:6]:
        log(f"     removed: {p}")
    return dict(added=len(pure_add), moved=len(moved), changed=len(changed),
                removed=len(pure_rem), unchanged=unchanged, unverified=len(unverified), safe=safe)
