"""Guards for the commands that delete or replace files: a folder Fourier may wipe or
overwrite has to be one it made, and never a library, a release, the home folder, a volume
root or another of Fourier's own places.

Places are compared by what they are on disk, not by how they're spelled: two paths are the
same folder when their nearest existing folders have the same (st_dev, st_ino) and the rest
of the path matches (ignoring case where the disk does, as APFS and FAT do by default). A
place that can't be looked up (a broken fourier.toml, say) stops the command: the guards
fail closed.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from pathlib import Path, PurePath


class UnsafePath(ValueError):
    pass


_NOT_WRITABLE = (13, 1, 30)            # EACCES, EPERM, EROFS


def unwritable_folder(e: BaseException) -> Path | None:
    """The folder a permission error (or a read-only drive) stopped Fourier writing in, or
    None when e is another error or names no absolute path. A file that's there and a folder
    that's writable name the file; otherwise the folder holding it (or the nearest one that
    exists), which is where a file couldn't be made, replaced or removed."""
    if not isinstance(e, OSError) or e.errno not in _NOT_WRITABLE or not e.filename:
        return None
    p = Path(os.fsdecode(e.filename))
    if not p.is_absolute():
        return None
    try:
        if p.is_file() and os.access(p.parent, os.W_OK):
            return p
        if p.is_dir() and not os.access(p, os.W_OK):
            return p
        p = p.parent
        while not p.exists() and p.parent != p:
            p = p.parent
    except OSError:
        return None
    return p


def unwritable(e: BaseException) -> tuple[str, str] | None:
    """For a permission error or a read-only drive (unwritable_folder): what happened and what
    to do, as two plain sentences without their full stops; None for any other error."""
    where = unwritable_folder(e)
    if where is None:
        return None
    if getattr(e, "errno", None) == 30:
        return (f"{where} is on a drive that's read-only",
                "Choose a folder on a drive Fourier can write to, or make that drive writable")
    return (f"Fourier can't write in {where}: you don't have permission",
            "Make it writable for you, or choose another folder")


def rmtree_own(path) -> None:
    """Remove a folder of Fourier's own (a snapshot, a build): a copy keeps the modes of what
    it copied, so its folders can be read-only, and they're made writable first."""
    import shutil
    try:
        shutil.rmtree(path)
        return
    except PermissionError:
        pass
    for root, dirs, _files in os.walk(path):
        for d in (root, *(os.path.join(root, x) for x in dirs)):
            if not os.path.islink(d):
                try:
                    os.chmod(d, os.stat(d).st_mode | 0o700)
                except OSError:
                    pass
    shutil.rmtree(path)


OFFLINE_HINT = ('make the library folder available offline (Finder: "Keep Downloaded"; '
                'OneDrive: "Always keep on this device")')


class CloudOnlySources(UnsafePath):
    """Source files a build needs whose content a cloud drive hasn't put on this machine."""

    def __init__(self, paths):
        self.paths = [str(p) for p in paths]
        shown = "\n  ".join(self.paths[:10])
        more = f"\n  ... and {len(self.paths) - 10:,} more" if len(self.paths) > 10 else ""
        super().__init__(f"{len(self.paths):,} source file(s) are cloud-only and couldn't be "
                         f"downloaded:\n  {shown}{more}\nTo build, {OFFLINE_HINT}.")

    def __reduce__(self):                 # crosses the build's process pool whole
        return (CloudOnlySources, (self.paths,))


def ensure_local(paths, log=None) -> int:
    """Before a build reads its sources: download the cloud-only ones among paths (one lstat
    each otherwise), and raise CloudOnlySources for any still not on this machine. Returns
    how many were cloud-only."""
    from . import platforms
    cloud = [p for p in dict.fromkeys(paths) if p and platforms.cloud_only(p)]
    if not cloud:
        return 0
    (log or (lambda m: None))(f"{len(cloud)} source file(s) are cloud-only; downloading them first")
    left = platforms.materialize(cloud, log)
    if left:
        raise CloudOnlySources(left)
    return len(cloud)


def _resolve(p) -> Path:
    return Path(os.path.expanduser(str(p))).resolve()


# ---------------------------------------------------------------------------
# identity: the same folder under another spelling (case, symlinks)
# ---------------------------------------------------------------------------
def _stat(p) -> tuple[int, int] | None:
    """(st_dev, st_ino) of an existing path, else None (also when the file system reports no
    inode numbers, so the comparison falls back to names)."""
    try:
        st = os.stat(p)
    except (OSError, ValueError):
        return None
    return (st.st_dev, st.st_ino) if st.st_ino else None


def _split(p: Path) -> tuple[Path, tuple[str, ...]]:
    """(nearest existing folder, the names below it that don't exist yet)."""
    tail: list[str] = []
    cur = p
    while _stat(cur) is None and cur.parent != cur:
        tail.append(cur.name)
        cur = cur.parent
    return cur, tuple(reversed(tail))


def _case_insensitive(d: Path) -> bool:
    """Whether names in folder d ignore case. Unknown (no name with letters to try): True,
    which makes the overlap checks refuse more, never less."""
    probes = [d]
    try:
        probes += [d / n for n in sorted(os.listdir(d))[:50]]
    except OSError:
        pass
    for x in probes:
        if x.name and x.name != x.name.swapcase():
            a, b = _stat(x), _stat(x.parent / x.name.swapcase())
            if a is not None:
                return a == b
    return True


def _norm(name: str, fold: bool) -> str:
    n = unicodedata.normalize("NFC", name)
    return n.casefold() if fold else n


def _contains(outer, inner) -> bool:
    """inner is outer, or inside it."""
    o0, to = _split(_resolve(outer))
    i0, ti = _split(_resolve(inner))
    oid = _stat(o0)
    if not to:                                    # outer exists: is it one of inner's folders?
        return oid is not None and oid in {_stat(x) for x in (i0, *i0.parents)}
    if oid is None or oid != _stat(i0) or len(ti) < len(to):
        return False
    fold = _case_insensitive(o0)
    return all(_norm(a, fold) == _norm(b, fold) for a, b in zip(to, ti))


def _overlaps(a, b) -> bool:
    return _contains(a, b) or _contains(b, a)


def _root_refused(r: PurePath) -> bool:
    """r is the file-system root."""
    return r == type(r)(r.anchor)


# ---------------------------------------------------------------------------
# Fourier's own places
# ---------------------------------------------------------------------------
def published_record() -> Path:
    """Where `fourier publish` records each release it cut (any publish root, --to included)."""
    from .paths import home_path
    return home_path("releases.json")


def published_releases() -> list[Path]:
    f = published_record()
    if not f.exists():
        return []
    try:
        return [Path(e["path"]) for e in json.loads(f.read_text()).get("releases", [])]
    except Exception as e:
        raise UnsafePath(f"can't read {f} ({e}), which lists the releases Fourier published: "
                         f"fix or restore it first") from None


def record_release_path(path, version: str) -> None:
    """Remember a published release's folder, so no build or sync ever writes into it."""
    f = published_record()
    try:
        doc = json.loads(f.read_text()) if f.exists() else {}
    except Exception:
        doc = {}
    p = str(_resolve(path))
    rels = [e for e in doc.get("releases", []) if e.get("path") != p]
    rels.append({"version": version, "path": p})
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps({"releases": rels}, indent=1))
    os.replace(tmp, f)


def _places(master: bool = False) -> list[tuple[str, Path]]:
    """(label, folder) for the library roots and Fourier's own folders, as configured: the
    Fourier home, the releases (the configured ones and every one publish recorded), the
    device locks, the renders (and the master, if asked). The library comes first, so a folder
    holding it and one of Fourier's own is refused for the library. Any lookup that fails
    raises UnsafePath: a guard that can't see a place doesn't pass."""
    try:
        from . import places as P
        from .paths import fourier_home
        out = [("a library folder", _resolve(r)) for r in P.library_roots()]
        out += [("the releases", _resolve(P.releases_root())), ("the device locks", _resolve(P.lock_dir())),
                ("the renders", _resolve(P.renders_dir()))]
        if master:
            out.append(("the master", _resolve(P.master_dir())))
        out.append(("the Fourier home", _resolve(fourier_home())))
    except UnsafePath:
        raise
    except Exception as e:
        raise UnsafePath(f"can't tell where Fourier's own folders are ({e}), so nothing is "
                         f"replaced or deleted: fix fourier.toml and run again") from None
    out += [("a release", _resolve(p)) for p in published_releases()]
    return out


def _library_names() -> tuple[str, ...]:
    try:
        from .places import library
        return library()[1]
    except Exception as e:
        raise UnsafePath(f"can't read the library setting ({e}): fix fourier.toml and run again") from None


def is_library_path(p) -> bool:
    """p is a library folder, inside one or holds one (bare library names included: p is or
    sits in a folder of that name)."""
    r = _resolve(p)
    if any(_overlaps(r, lib) for label, lib in _places() if label == "a library folder"):
        return True
    names = {_norm(n.strip("/"), True) for n in _library_names()}
    return any(_norm(part, True) in names for part in r.parts)


def check_not_personal(p, what: str) -> Path:
    """Refuse the filesystem root, the home folder and anything holding it."""
    r = _resolve(p)
    if _root_refused(r) or _contains(r, _resolve("~")):
        raise UnsafePath(f"{what} can't be {r}: pick a folder of its own")
    return r


_RELEASE_NAME = re.compile(r"v\d+(\.partial|\.replaced)?( \d+)?")


def _manifest(d: Path) -> dict | None:
    m = d / "manifest.json"
    if not m.is_file():
        return None
    try:
        from .packs import manifests
        doc = manifests.read(m)
    except Exception:
        return None
    return doc if isinstance(doc, dict) else None


def release_at(r: Path) -> Path | None:
    """The release r is, sits in or holds (one level down, or a publish root's releases/):
    a folder whose manifest says "release", or a vN folder beside a LATEST.txt."""
    for x in (r, *r.parents):
        if not x.exists():
            continue
        if "release" in (_manifest(x) or {}):
            return x
        if _RELEASE_NAME.fullmatch(x.name) and (x.parent / "LATEST.txt").exists():
            return x
    for x in (r, r / "releases"):
        if (x / "LATEST.txt").exists():
            return x
    return None


def check_clear(p, what: str, extra: tuple = (), master: bool = False) -> Path:
    """p is clear of the home folder, a root, Fourier's own places, the library and every
    release."""
    r = check_not_personal(p, what)
    for label, place in _places(master) + [(lbl, _resolve(x)) for lbl, x in extra if x]:
        if _overlaps(r, place):
            raise UnsafePath(f"{what} ({r}) can't be, hold or sit in {label} ({place})")
    if is_library_path(r):
        raise UnsafePath(f"{what} ({r}) can't be, hold or sit in a library folder")
    rel = release_at(r)
    if rel is not None:
        raise UnsafePath(f"{what} ({r}) can't be, hold or sit in a release ({rel}): releases "
                         f"never change. Build into the working master instead")
    return r


def check_output_place(p, what: str, kind: str, masters=()) -> Path:
    """An output folder that can't copy the master into itself, replace or write into one of
    Fourier's own places, or be read back as samples. kind "renders": a folder a render (or a
    --new-only copy) replaces; it can't be, hold or sit in the master, its .next or .prev,
    the Fourier home, the releases, a release or the device locks. kind "publish": a publish
    root; it can't be or sit in the master, .next, .prev or the Fourier home, and its
    releases folder can't be, hold or sit in any of them. A renders folder can't be or hold a
    library folder; a publish root can't be one, and its releases folder can't hold one.
    Either sits inside a library folder only within the configured renders or publish
    folder, which the library scan skips (importer.own_rel_prefixes). masters: other masters
    to check (publish --from)."""
    r = check_not_personal(p, what)
    try:
        from . import places as P
        from .paths import fourier_home
        ms = [P.master_dir(), *[str(m) for m in masters if m]]
        own = [(lbl, _resolve(f"{m.rstrip('/')}{suf}")) for m in ms
               for lbl, suf in (("the master", ""), ("the master's .next folder", ".next"),
                                ("the master's .prev folder", ".prev"))]
        home = _resolve(fourier_home())
        libs = [_resolve(x) for x in P.library_roots()]
        skipped = [_resolve(P.renders_dir()), _resolve(P.publish_root())]
        releases, locks = _resolve(P.releases_root()), _resolve(P.lock_dir())
    except UnsafePath:
        raise
    except Exception as e:
        raise UnsafePath(f"can't tell where Fourier's own folders are ({e}), so nothing is "
                         f"written: fix fourier.toml and run again") from None
    refuse = lambda label, place: UnsafePath(
        f"{what} ({r}) can't be, hold or sit in {label} ({place}): pick a folder of its own")
    if kind == "publish":
        rel = r / "releases"
        for label, place in own + [("the Fourier home", home)]:
            if _contains(place, r) or _overlaps(rel, place):
                raise refuse(label, place)
    else:
        places = own + [("the Fourier home", home), ("the releases", releases),
                        ("the device locks", locks)]
        places += [("a release", _resolve(x)) for x in published_releases()]
        for label, place in places:
            if _overlaps(r, place):
                raise refuse(label, place)
    for lib in libs:
        holds = (_contains(r, lib) and _contains(lib, r)) or _contains(r / "releases", lib) \
            if kind == "publish" else _contains(r, lib)
        if holds:
            raise UnsafePath(f"{what} ({r}) can't be or hold a library folder ({lib})")
        if _contains(lib, r) and not any(_contains(x, r) for x in skipped):
            key = "publish" if kind == "publish" else "renders"
            raise UnsafePath(f"{what} ({r}) is inside a library folder ({lib}), where the library "
                             f"scan would read it as samples: pick a folder outside the library, "
                             f"or set [output] {key} in fourier.toml to it (the scan skips that "
                             f"folder)")
    return r


def check_master_dir(out_dir, *, extra: tuple = ()) -> Path:
    """A folder a build may replace: new, empty, or a previous Fourier master (manifest.json
    with fourier_manifest); never a library, a release, the Fourier home, the home folder or
    a root."""
    r = check_clear(out_dir, "the master", extra)
    if r.exists() and not r.is_dir():
        raise UnsafePath(f"the master ({r}) is a file, not a folder: pick a folder")
    if r.exists() and any(r.iterdir()):
        if "fourier_manifest" not in (_manifest(r) or {}):
            raise UnsafePath(f"{r} isn't empty and isn't a Fourier master (no manifest.json): "
                             f"a build replaces its master's contents, so pick a new folder")
    return r


# ---------------------------------------------------------------------------
# what a build may remove from a master
# ---------------------------------------------------------------------------
LIVE_INFO = "Ableton Folder Info"       # Live's tag sidecars (packs/ratings.py writes them too)
REVIEW_DIR = "_REVIEW"                  # packs/review.py
REVIEW_INDEX = "_review.json"


def master_known_files(root) -> set[str]:
    """Every file Fourier made in a master (relative, "/"-separated): the manifest's entries
    and sets, the files a build writes beside them, and the review queue."""
    root = Path(root)
    man = _manifest(root)
    if man is None:
        raise UnsafePath(f"can't read {root / 'manifest.json'}, so there's no telling Fourier's "
                         f"files from yours: restore it, or move the folder aside")
    known = {"manifest.json", "CHANGELOG.md", "loops.csv", "phrases.csv"}
    for sect in ("categories", "sets"):
        for cat, cd in (man.get(sect) or {}).items():
            known.add(f"{cat}/_manifest.json")
            for e in (cd or {}).get("entries", []):
                if e.get("out"):
                    known.add(f"{cat}/{e['out']}")
    try:
        idx = json.loads((root / REVIEW_DIR / REVIEW_INDEX).read_text())
        known.add(f"{REVIEW_DIR}/{REVIEW_INDEX}")
        known |= {f"{REVIEW_DIR}/{n}" for n in idx.get("items", {})}
    except (OSError, ValueError, AttributeError):
        pass
    return known


def unknown_master_files(root, also=()) -> list[str]:
    """Files in a master that Fourier didn't make (a build would delete them). Live's own
    files are Fourier's to replace: "Ableton Folder Info" sidecars and a known file's .asd
    analysis; so are dotfiles (.DS_Store, AppleDouble) and the review queue being built.
    also: other builds whose files count as Fourier's too (a swap that stopped half way
    leaves the master holding files of the old build and the new one)."""
    root = Path(root)
    if not root.is_dir():
        return []
    fold = _case_insensitive(root)
    known = master_known_files(root)
    for other in also:
        if other and (Path(other) / "manifest.json").is_file():
            known |= master_known_files(other)
    known = {_norm(k, fold) for k in known}
    out = []
    for dp, dns, fns in os.walk(root):
        rel_dir = Path(dp).relative_to(root)
        dns[:] = [d for d in dns if not d.startswith(".") and d != LIVE_INFO
                  and not (rel_dir == Path(".") and d == REVIEW_DIR + ".new")]
        for f in fns:
            if f.startswith("."):
                continue
            rel = (rel_dir / f).as_posix()
            k = _norm(rel, fold)
            if k in known or (k.endswith(".asd") and k[:-4] in known):
                continue
            out.append(rel)
    return sorted(out)


def check_master_contents(root, show: int = 10, also=()) -> None:
    """Refuse to rebuild a master holding files Fourier didn't make: a build replaces the
    master's contents, and .prev (its only other copy) is replaced by the next build."""
    strange = unknown_master_files(root, also)
    if strange:
        more = f"\n  ... and {len(strange) - show} more" if len(strange) > show else ""
        raise UnsafePath(
            f"{root} holds {len(strange)} file(s) Fourier didn't make, and a build would delete "
            f"them:\n  " + "\n  ".join(strange[:show]) + more +
            "\nMove them out of the master (keep your own work in a folder of its own), then "
            "build again.")


# ---------------------------------------------------------------------------
# card sync
# ---------------------------------------------------------------------------
CARD_MARK = ".fourier-card"     # in the card folder: this card's id (sync skips dotfiles)
# 3: every md5 in a card's state is one known for the card file's bytes. Format 2 also
# recorded the render's md5 for card files it took as the same by size and time alone; its
# state is read as old_state, until a sync records each file anew.
CARD_RECORD = 3


def card_record(device_id: str) -> Path:
    """What earlier `fourier sync`s of a device copied, per card, in the Fourier home."""
    from .paths import home_path
    return home_path("cards", f"{device_id}.json")


def card_id(dest, create: bool = False) -> str | None:
    """The id Fourier wrote on this card (in <card folder>/.fourier-card); with create, one
    is written when there's none."""
    f = Path(dest) / CARD_MARK
    try:
        v = f.read_text().strip()
        if v:
            return v
    except OSError:
        pass
    if not create:
        return None
    import uuid
    v = uuid.uuid4().hex
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(v + "\n")
    return v


def _card_dir(dest, volume) -> str:
    try:
        return "/" + _resolve(dest).relative_to(_resolve(volume)).as_posix()
    except ValueError:
        return str(_resolve(dest))


def _load_cards(device_id: str) -> dict:
    try:
        doc = json.loads(card_record(device_id).read_text())
    except Exception:
        return {}
    cards = doc.get("cards") if isinstance(doc, dict) else None
    if not isinstance(cards, dict):
        return {}                                       # the old one-card format isn't trusted
    if doc.get("fourier_card_record") != CARD_RECORD:
        for e in cards.values():                        # format 2: its md5s may not be the card's
            if isinstance(e, dict):
                e["old_state"] = _states(e.pop("state", None))
    return cards


def _card_entry(device_id: str | None, dest=None, volume=None) -> dict:
    """What earlier syncs recorded for this card folder: trusted only for the same card (its
    id) and the same card folder; {} otherwise."""
    if not device_id or dest is None or volume is None:
        return {}
    cid = card_id(dest)
    e = _load_cards(device_id).get(cid) if cid else None
    if not isinstance(e, dict) or e.get("card_dir") != _card_dir(dest, volume):
        return {}
    return e


def synced_files(device_id: str | None, dest=None, volume=None) -> set[str]:
    """The files earlier syncs copied into this card folder: trusted only for the same card
    (its id) and the same card folder."""
    return set(_card_entry(device_id, dest, volume).get("files", []))


def _states(d) -> dict[str, list]:
    """{file: [size, mtime (whole seconds), md5]} from a record, leaving out malformed rows."""
    out = {}
    for rel, v in (d or {}).items() if isinstance(d, dict) else ():
        if isinstance(v, list) and len(v) == 3 and isinstance(v[0], int) and isinstance(v[2], str):
            out[rel] = v
    return out


def synced_state(device_id: str | None, dest=None, volume=None) -> tuple[dict, dict, dict]:
    """(state, pending, old) earlier syncs recorded for this card folder: what each file they
    wrote was when written ([size, mtime, md5]); what a sync about to copy expected to write (a
    copy that stops leaves either the old file or the new one in place); and the state format
    2 recorded, whose md5 can be the render's for a card file that held other audio."""
    e = _card_entry(device_id, dest, volume)
    return _states(e.get("state")), _states(e.get("pending")), _states(e.get("old_state"))


def record_card(device_id: str, render_dir, dest, volume, files, state: dict,
                pending: dict | None = None, old: dict | None = None) -> None:
    """Record what Fourier put in this card folder: the files it wrote (names) and, for each
    file whose contents it knows, [size, mtime, md5] as it left it."""
    cid = card_id(dest, create=True)
    cards = _load_cards(device_id)
    try:
        st_dev = os.stat(volume).st_dev
    except OSError:
        st_dev = None
    files = set(files)
    cards[cid] = {"dest": str(_resolve(dest)), "card_dir": _card_dir(dest, volume),
                  "volume": str(volume), "st_dev": st_dev, "render": str(render_dir),
                  "files": sorted(files),
                  "state": {k: state[k] for k in sorted(state) if k in files},
                  "pending": {k: v for k, v in sorted((pending or {}).items())},
                  "old_state": {k: v for k, v in sorted((old or {}).items()) if k in files}}
    f = card_record(device_id)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps({"fourier_card_record": CARD_RECORD, "cards": cards}, indent=0))
    os.replace(tmp, f)


# ---------------------------------------------------------------------------
# what a sync copies, keeps and removes
# ---------------------------------------------------------------------------
CARD_TMP = ".fourier-tmp"      # a file sync writes, then renames into place (".name.wav.fourier-tmp")


def _md5(p) -> str:
    import hashlib
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def card_files(dest) -> dict[str, Path]:
    """The files in a card folder outside dot folders and files (what a sync compares)."""
    out: dict[str, Path] = {}
    root = Path(dest)
    if not root.is_dir():
        return out
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if not d.startswith("."))
        for f in sorted(fns):
            if not f.startswith("."):
                p = Path(dp) / f
                out[p.relative_to(root).as_posix()] = p
    return out


class SyncPlan:
    """What a sync does with each file. copy: the render's to write (replaced: those that
    write over a card file); same: on the card with the render's contents; kept: changed on
    the card since a sync wrote it, the render's unchanged; conflicts: changed on the card and
    in the render; unknown: on the card, differing from the render, with no record of a sync
    writing it; differ: files of the render with a format 2 record whose size and time are
    the recorded ones and whose bytes are neither the render's nor the recorded ones (old
    audio an older sync left, or an edit on the device: left until overwrite_changed); with
    delete, delete: files the render doesn't have whose bytes are a sync's; kept_extra: such
    files whose bytes aren't, or have no record; locked: locked files the render couldn't
    hold. Neither of the last two is ever deleted, overwrite_changed or not. gone: files
    earlier syncs wrote that aren't on the card any more (a delete that stopped). It also holds what record_sync needs: what earlier syncs to this
    card recorded (known, state, pending, old) and the render's marker (rendered)."""

    def __init__(self, device_id: str, render_dir, dest, volume, rendered: dict, pruning: bool):
        self.device_id, self.volume = device_id, volume
        self.render_dir, self.dest = Path(render_dir), Path(dest)
        self.rendered = rendered               # the render's {file: [size, md5]}
        self.pruning = pruning                 # a --delete sync
        self.known = synced_files(device_id, dest, volume)
        self.state, self.pending, self.old = synced_state(device_id, dest, volume)
        self.copy: list[str] = []
        self.replaced: list[str] = []
        self.same: list[str] = []
        self.kept: list[str] = []
        self.conflicts: list[str] = []
        self.unknown: list[str] = []
        self.differ: list[str] = []
        self.delete: list[str] = []
        self.kept_extra: list[str] = []
        self.locked: list[str] = []
        self.gone: list[str] = []

    def summary(self) -> str:
        """One line: what the sync did, and what it left on the card and why."""
        line = (f"Copied {len(self.copy) - len(self.replaced)}, replaced {len(self.replaced)}, "
                f"deleted {len(self.delete)}")
        changed = len(self.kept) + len(self.conflicts) + len(self.kept_extra)
        for n, what in ((changed, "kept {} changed on the card"),
                        (len(self.differ), "kept {} that differ from an older Fourier's record"),
                        (len(self.unknown), "left {} that " + ("isn't" if len(self.unknown) == 1
                                                                else "aren't") + " Fourier's"),
                        (len(self.locked), "kept {} locked")):
            if n:
                line += "; " + what.format(n)
        return line


def ignores_case(dest, names) -> bool:
    """Whether the card folder's file system ignores case, read once: the first file in
    names (relative to dest) with a letter, under its swapped-case name, is the same file.
    False when there's no such file to look at."""
    for rel in names:
        other = rel.swapcase()
        if other != rel:
            try:
                return os.path.samefile(Path(dest) / rel, Path(dest) / other)
            except OSError:
                return False
    return False


def plan_sync(device_id: str, render_dir, rendered: dict, dest, volume, delete: bool = False,
              overwrite_changed: bool = False, protected=(), log=None) -> SyncPlan:
    """What syncing render_dir (rendered: its marker's {file: [size, md5]}) into the card
    folder dest does, given what earlier syncs to this card recorded (synced_state).

    A card file is the render's only when its contents are known to be: it was hashed in this
    sync, or a sync recorded [size, mtime, md5] for it, no copy that stopped may have replaced
    it since (pending), its size and mtime are still the recorded ones and that md5 is the
    render's. Size and time alone prove nothing: a render can hold another sound at a path
    with the same length and the same second. A card file is replaced or deleted only when
    its hash shows it's still what a sync wrote (or meant to write, for a copy that stopped);
    a file changed on the card since is kept (overwrite_changed replaces it), and never
    deleted. An unchanged render's re-sync hashes nothing.

    A format 2 record (old) is never proof of content: its md5 may be the render's for a card
    file that held other audio, and an edit on the device can keep a file's size and time.
    A file whose size and time are still the recorded ones is hashed: the render's bytes are
    the render's, the recorded bytes are a sync's, and anything else is left as it is: in
    differ until overwrite_changed replaces it, or, when the render dropped it, in kept_extra,
    never deleted. One whose size or time moved is a
    change on the card, as with any record. log says when that hashing starts and how far
    it got. A record is looked up under another case only when the card ignores case."""
    plan = SyncPlan(device_id, render_dir, dest, volume, rendered, delete)
    on_card = card_files(dest)
    # a card's file system usually ignores case: a render's "Kick.wav" is the card's "kick.wav",
    # and its record can be under either spelling
    fold = ignores_case(dest, on_card)
    folded = {k.casefold(): k for k in on_card} if fold else {}
    tables = [(t, {k.casefold(): v for k, v in t.items()} if fold else {})
              for t in (plan.state, plan.pending, plan.old)]
    sums: dict[str, str] = {}

    def recs(rel) -> list:
        """The state, pending and old records of a card file: [state, pending, old], or None each."""
        return [t[rel] if rel in t else ft.get(rel.casefold()) for t, ft in tables]

    def untouched(rec, st) -> bool:
        return rec is not None and (st.st_size, int(st.st_mtime)) == (rec[0], rec[1])

    old_set: set[str] = set()

    def card_md5(rel) -> str | None:
        """The card file's md5; None for a file whose one record is a format 2 one with its
        size or time moved: a change on the card, never read."""
        state, pend, old = recs(rel)
        if old is not None and state is None and pend is None and rel not in old_set:
            return None
        if rel not in sums:
            sums[rel] = _md5(on_card[rel])
        return sums[rel]

    def recorded_md5(rel, st) -> str | None:
        """The md5 a sync recorded for this card file, while its size and mtime are as
        recorded and no copy that stopped may have replaced it."""
        state, pend, _old = recs(rel)
        return state[2] if pend is None and untouched(state, st) else None

    def as_written(rel, st) -> bool:
        """Whether the card file is, by its hash, what a sync wrote or what a copy that stopped
        meant to write."""
        return any(r is not None and r[0] == st.st_size and card_md5(rel) == r[2] for r in recs(rel))

    pairs = []                                  # (render file, card file or None)
    for rel in sorted(rendered):
        crel = rel if rel in on_card else folded.get(rel.casefold())
        pairs.append((rel, crel))
    matched = {crel for _rel, crel in pairs if crel}
    extras = sorted(set(on_card) - set(rendered) - matched - set(protected)) if delete else []
    stats = {k: on_card[k].stat() for k in sorted(matched | set(extras))}
    old = [k for k in sorted(stats) if untouched(recs(k)[2], stats[k])]
    old_set.update(old)
    if old and log:
        log(f"Checking the {len(old):,} files an older Fourier recorded on this card")
    for i, k in enumerate(old, 1):              # hashed first, so the line above is true
        card_md5(k)
        if log and i % 500 == 0 and i < len(old):
            log(f"  {i:,}/{len(old):,}")

    for rel, crel in pairs:
        size, md5 = rendered[rel][0], rendered[rel][1]
        if crel is None:
            plan.copy.append(rel)
            continue
        st = stats[crel]
        if crel == rel and st.st_size == size and (recorded_md5(rel, st) == md5 or card_md5(rel) == md5):
            plan.same.append(rel)                  # the render's bytes, recorded or hashed
            continue
        if overwrite_changed or as_written(crel, st):
            plan.copy.append(rel)
            plan.replaced.append(rel)
            continue
        if crel in old_set:
            plan.differ.append(rel)
            continue
        found = [r for r in recs(crel) if r]
        if found:
            (plan.kept if any(r[2] == md5 for r in found) else plan.conflicts).append(rel)
        else:
            plan.unknown.append(rel)
    if delete:
        plan.locked = sorted((set(on_card) - set(rendered) - matched) & set(protected))
        for rel in extras:
            if as_written(rel, stats[rel]):
                plan.delete.append(rel)
            else:                                  # only a sync's own bytes are ever deleted
                plan.kept_extra.append(rel)
        plan.gone = sorted(k for k in plan.known if k not in on_card and k.casefold() not in folded)
    return plan


def record_sync(plan: SyncPlan, done: bool = False) -> None:
    """Record a sync on this card (record_card); the only place a sync's record is made.

    Before copying (done=False): every file earlier syncs wrote and every file of the render
    count as Fourier's, and each file about to be copied is pending with the render's [size,
    mtime, md5], so a copy that stops leaves each file known, and no record vouching for it.

    After (done=True): a file copied or found the same is recorded as it is on the card now,
    with the render's md5 (its bytes are the render's: hashed, vouched for by the record, or
    just copied; copy_file_whole raises unless the whole file was written), and its other
    records go, under any spelling. A file left alone keeps its earlier records, and a
    deleted one leaves them. Without --delete the files earlier syncs wrote stay Fourier's:
    they're still on the card."""
    p = plan
    if not done:
        mtime = lambda rel: int(os.stat(p.render_dir / rel).st_mtime)
        pending = {**p.pending, **{r: [p.rendered[r][0], mtime(r), p.rendered[r][1]] for r in p.copy}}
        record_card(p.device_id, p.render_dir, p.dest, p.volume, p.known | set(p.rendered),
                    p.state, pending=pending, old=p.old)
        return
    files = set(p.rendered) | set(p.kept_extra) | set(p.locked) | set(p.differ) \
        | (set() if p.pruning else p.known)
    files -= set(p.delete)
    finished = {k.casefold() for k in (*p.copy, *p.same, *p.delete)}
    left = lambda t: {k: v for k, v in t.items() if k in files and k.casefold() not in finished}
    state = left(p.state)
    for rel in p.copy + p.same:
        st = os.stat(p.dest / rel)
        state[rel] = [st.st_size, int(st.st_mtime), p.rendered[rel][1]]
    record_card(p.device_id, p.render_dir, p.dest, p.volume, files, state, pending=left(p.pending),
                old=left(p.old))


def empty_folders_left(dest, deleted) -> list[str]:
    """After a --delete sync: remove each folder that held a file in `deleted` (relative to
    the card folder dest: the files this sync deleted, and the ones an earlier sync wrote
    that are gone, as when a delete stopped before this sweep) and is empty now, and each
    folder above it that this left empty, up to dest. A folder that never held one, or holds
    anything (a folder of its own, even an empty one), stays. Returns the folders removed."""
    dest = Path(dest)
    todo = {PurePath(rel).parent for rel in deleted} - {PurePath(".")}
    gone = []
    while todo:
        d = max(todo, key=lambda x: (len(x.parts), x.as_posix()))     # the innermost first
        todo.discard(d)
        try:
            os.rmdir(dest / d)                     # only an empty folder goes
        except OSError:
            continue
        gone.append(d.as_posix())
        if d.parent != PurePath("."):
            todo.add(d.parent)
    return gone


def _no_card_folder(vol) -> UnsafePath:
    return UnsafePath("the device profile has no card folder (card_dir), so sync would copy "
                      f"into the volume root {vol}; sync is for devices with a card folder")


def _card_layout(d: PurePath, vol: PurePath) -> None:
    """The card folder is strictly inside the volume (by name; check_card_dest also compares
    them on disk)."""
    if d == vol:
        raise _no_card_folder(vol)
    if vol not in d.parents:
        raise UnsafePath(f"the card folder ({d}) isn't inside the card volume ({vol})")


def check_card_dest(dest, volume, render_dir, delete: bool, device_id: str | None = None) -> Path:
    """A card folder `fourier sync` may copy into (and prune with --delete): inside a volume
    that isn't the file-system root or the home folder, clear
    of Fourier's own places, the master, the releases and the library, and, for --delete,
    holding no file that isn't in this render or recorded by an earlier sync to this same
    card (card_record): anything else is someone's own and is never deleted. Folders are
    never refused here: --delete removes only the ones its own deletes left empty
    (empty_folders_left)."""
    vol = check_not_personal(volume, "the card volume")
    d = _resolve(dest)
    _card_layout(d, vol)
    if _contains(d, vol):
        raise _no_card_folder(vol)
    check_clear(d, "the card folder", master=True)
    if _overlaps(d, _resolve(render_dir)):
        raise UnsafePath("the card folder and the render overlap")
    if delete and d.exists():
        render = Path(render_dir)
        known = synced_files(device_id, d, vol)
        strange = []
        for p in d.rglob("*"):
            rel = p.relative_to(d)
            if p.is_dir() or any(part.startswith(".") for part in rel.parts):
                continue
            if not (render / rel).exists() and rel.as_posix() not in known:
                strange.append(rel.as_posix())
        if strange:
            strange.sort()
            raise UnsafePath(f"--delete would remove files neither this render nor an earlier sync "
                             f"to this card made, in {d}: {', '.join(strange[:10])}"
                             f"{' ...' if len(strange) > 10 else ''}. "
                             f"Move them off the card folder first, or sync without --delete")
    return d
