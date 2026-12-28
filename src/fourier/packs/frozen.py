"""Frozen sets: your Squid Salmple scenes or your Samples II kits with every sound they use, in a
folder of their own, <home>/sets/<name>/v1, v2, ... (home_path). A frozen set renders the same
whatever happens to the release or the library its sounds came from.

  sounds/<sha256>.wav   every input, once: for scenes the release's files, already trimmed,
                        leveled and tuned; for kits each take, as a copy of its library file or
                        of the stretch of it the take is (_cut)
  source.yaml           your list of scenes or recipe, as it was
  manifest.json         each sound's hash, library file and release; which sound each scene and
                        kit plays; and a fingerprint of what each one rendered to (`heard`)

`frozen: my-scenes/v1` in the list (packs/squid_list.py) or the recipe (packs/samples_ii.py)
renders that version, and nothing outside its folder is read for it. Every sound is found and
checked by its hash. One that's missing or changed stops the render, named, and nothing is put in
its place. The rest of the list or recipe is then only what the next version is made from, and a
render says when it has changes.

A version never changes. `fourier sets update` writes the next one beside it, takes every sound
the last one has from there, and says what's different; your list or recipe goes on naming the
version it names until you change it. A set's versions are its own, apart from the releases'.

`heard` is there because Fourier's own processing can change: a render that no longer sounds as
the set did when it was frozen says which scenes or kits.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import yaml

from ..paths import home_path

FORMAT = 1
MANIFEST, SOURCE, SOUNDS = "manifest.json", "source.yaml", "sounds"
NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
PIN = re.compile(rf"({NAME.pattern})/v([1-9]\d*)")
SCENES, KITS = "scenes", "kits"
EXACT = {"PCM_U8": "PCM_U8", "PCM_S8": "PCM_16", "PCM_16": "PCM_16", "PCM_24": "PCM_24",
         "PCM_32": "PCM_32", "FLOAT": "FLOAT", "DOUBLE": "DOUBLE"}     # what holds a file's samples


class FrozenError(ValueError):
    """A frozen set that can't be used or made as asked, in one line."""


def sets_dir() -> Path:
    return home_path("sets")


def _sha(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# --- reading one ----------------------------------------------------------------------------

@dataclass
class FrozenSet:
    """One version of a set. path is its folder."""
    path: Path
    doc: dict

    @property
    def label(self) -> str:
        return f"{self.doc['name']}/v{self.doc['version']}"

    @property
    def source(self) -> Path:
        return self.path / SOURCE

    def sound(self, sha: str) -> Path:
        return self.path / self.doc["sounds"][sha]["file"]

    def file(self, release: str, file: str) -> Path:
        """The sound a scene names by its release and its path in it."""
        sha = self.doc["files"].get(f"{release}/{file}")
        if sha is None:
            raise FrozenError(f"set {self.label} holds no {file} of {release}")
        return self.sound(sha)

    def users(self, sha: str) -> str:
        """The scenes or kits that play a sound."""
        names = [n for n, shas in self.doc["plays"].items() if sha in shas]
        return ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")

    def origin(self, sha: str) -> str:
        s = self.doc["sounds"][sha]
        at = f" @ {s['at']:.3f}" if s.get("length") else ""
        return f"{s.get('release_file') or s['library']}{at}"

    def problems(self) -> list[str]:
        """Every file of the set that's missing or isn't as it was frozen."""
        out = []
        for sha, s in self.doc["sounds"].items():
            who, p = f"{self.users(sha)}: {self.origin(sha)}", self.sound(sha)
            try:
                now = _sha(p)
            except OSError:
                out.append(f"{who} is missing ({s['file']})")
                continue
            if now != sha:
                out.append(f"{who} changed ({s['file']})")
        try:
            if _sha(self.source) != self.doc["source_sha256"]:
                out.append(f"{SOURCE} changed")
        except OSError:
            out.append(f"{SOURCE} is missing")
        return out

    def check(self) -> None:
        if bad := self.problems():
            more = f", and {len(bad) - 1} more" if len(bad) > 1 else ""
            raise FrozenError(f"set {self.label}: {bad[0]}{more}. Nothing was rendered: put "
                              f"{self.path} back from a backup")


def versions(name: str) -> list[int]:
    try:
        found = [p.name for p in (sets_dir() / name).iterdir() if p.is_dir()]
    except OSError:
        return []
    return sorted(int(n[1:]) for n in found if re.fullmatch(r"v[1-9]\d*", n))


def names() -> list[str]:
    try:
        return sorted(p.name for p in sets_dir().iterdir() if NAME.fullmatch(p.name) and versions(p.name))
    except OSError:
        return []


def open_set(pin: str, kind: str | None = None) -> FrozenSet:
    m = PIN.fullmatch(pin) if isinstance(pin, str) else None
    if not m:
        raise FrozenError(f"frozen: {pin!r}: a set and its version, such as my-scenes/v1")
    path = sets_dir() / m[1] / f"v{m[2]}"
    try:
        doc = json.loads((path / MANIFEST).read_text())
    except OSError:
        have = ", ".join(f"v{v}" for v in versions(m[1]))
        raise FrozenError(f"there's no set {pin} in {sets_dir()}"
                          + (f" ({m[1]} has {have})" if have else "")) from None
    except ValueError:
        doc = None
    if not isinstance(doc, dict) or doc.get("fourier_set") != FORMAT:
        raise FrozenError(f"{path / MANIFEST} isn't a set this Fourier reads")
    if kind and doc["kind"] != kind:
        raise FrozenError(f"set {pin} holds {doc['kind']}, not {kind}")
    return FrozenSet(path, doc)


def pinned(path, kind: str) -> tuple[FrozenSet | None, bool]:
    """(the set a list or recipe is frozen to, whether the rest of the file has changed since),
    or (None, False) for a file without `frozen`. A file that can't be read is its own reader's
    to report."""
    try:
        doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None, False
    if not isinstance(doc, dict) or "frozen" not in doc:
        return None, False
    try:
        held = open_set(doc["frozen"], kind)
    except FrozenError as e:
        raise FrozenError(f"{path}: {e}") from None
    mine = {k: v for k, v in doc.items() if k != "frozen"}
    try:
        then = yaml.safe_load(held.source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        raise FrozenError(f"{path}: set {held.label}: {SOURCE} is missing or changed. Put "
                          f"{held.path} back from a backup") from None
    return held, bool(mine) and mine != {k: v for k, v in then.items() if k != "frozen"}


def say_pinned(held: FrozenSet, changed: bool, path, log) -> None:
    log(f"  frozen set {held.label}: {held.path}")
    if changed:
        log(f"  {path} has changes {held.label} doesn't: `fourier sets update {held.doc['name']}` "
            f"makes the next version from them")


def say_heard(held: FrozenSet, heard: dict[str, str], log) -> None:
    """A warning for the scenes or kits that didn't render to what they did when frozen."""
    odd = [n for n, h in heard.items() if held.doc["heard"].get(n) not in (None, h)]
    if odd:
        log(f"  WARNING: {len(odd)} of {held.label} don't sound as they did when it was frozen, though "
            f"their files are the same: Fourier's own processing changed. {', '.join(odd[:8])}"
            + (f" and {len(odd) - 8} more" if len(odd) > 8 else ""))


def heard_kit(folder: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(folder.glob("*.wav")):
        h.update(p.name.encode() + sf.read(str(p), dtype="int16")[0].tobytes())
    return h.hexdigest()


# --- making one -----------------------------------------------------------------------------

class _Sounds:
    """The sounds of a version being made, in its folder."""

    def __init__(self, stage: Path, last: FrozenSet | None):
        self.stage, self.last = stage, last
        self.doc: dict[str, dict] = {}
        (stage / SOUNDS).mkdir()

    def put(self, path, **origin) -> str:
        """A copy of the file, under its hash."""
        sha = _sha(path)
        if sha not in self.doc:
            rel = f"{SOUNDS}/{sha}.wav"
            shutil.copyfile(path, self.stage / rel)
            if _sha(self.stage / rel) != sha:
                raise FrozenError(f"{path} changed while it was copied")
            self.doc[sha] = dict(file=rel, bytes=os.path.getsize(path), **origin)
        return sha

    def keep(self, sha: str) -> str:
        """A sound the last version has, from there."""
        assert self.last
        origin: dict = {k: v for k, v in self.last.doc["sounds"][sha].items() if k not in ("file", "bytes")}
        if self.put(self.last.sound(sha), **origin) != sha:
            raise FrozenError(f"set {self.last.label}: {self.last.origin(sha)} changed")
        return sha


def _cut(take, dest: Path) -> Path:
    """The file a take is read from: its library file, or the stretch of a long recording it is,
    sample for sample."""
    from .take_rules import _read
    if take.length is None and not take.at:
        return Path(take.path)
    with sf.SoundFile(take.path) as f:
        sub = EXACT.get(f.subtype, "DOUBLE")
        f.seek(int(max(0, take.at) * f.samplerate))
        x = f.read(int(take.length * f.samplerate) if take.length else -1,
                   dtype="int32" if f.subtype.startswith("PCM") else "float64", always_2d=True)
        sf.write(str(dest), x, f.samplerate, subtype=sub, format="WAV")
    if not np.array_equal(_read(str(dest)), _read(take.path, take.at, take.length)):
        raise FrozenError(f"{take.label} can't be cut out of {take.path} exactly")
    return dest


def _scenes(sounds: _Sounds, listed: dict) -> tuple[dict, dict]:
    """({release/file: sound}, {scene: its sounds}) of a list."""
    from .. import places
    from . import manifests
    from .squid_list import scene_files
    files: dict[str, str] = {}
    plays: dict[str, list] = {}
    about: dict[str, dict] = {}
    for s in listed["scenes"]:
        rel = s["release"]
        for f in scene_files(s):
            ref = f"{rel}/{f}"
            if ref in files:
                continue
            if sounds.last and ref in sounds.last.doc.get("files", {}):
                files[ref] = sounds.keep(sounds.last.doc["files"][ref])
                continue
            path = Path(places.releases_root()) / rel / f
            if not path.is_file():
                raise FrozenError(f"{s['name']}: {f} isn't in release {rel}"
                                  + (f" or set {sounds.last.label}" if sounds.last else ""))
            if rel not in about:
                try:
                    man = manifests.read(Path(places.releases_root()) / rel / "manifest.json")
                except (OSError, ValueError):
                    man = {}
                about[rel] = {f"{cat}/{e['out']}": e for sect in ("categories", "sets")
                              for cat, cd in (man.get(sect) or {}).items() for e in cd.get("entries", ())}
            e = about[rel].get(f, {})
            with open(path, "rb") as fh:
                if e.get("out_md5") not in (None, hashlib.file_digest(fh, "md5").hexdigest()):
                    raise FrozenError(f"{s['name']}: {f} isn't as release {rel} was published")
            files[ref] = sounds.put(path, release=rel, release_file=f,
                                    library=places.library_rel(e["src"]) if e.get("src") else None)
        plays[s["name"]] = sorted({files[f"{rel}/{f}"] for f in scene_files(s)})
    return files, plays


def _kits(sounds: _Sounds, kits: dict, lock: dict, scratch: Path) -> tuple[dict, dict]:
    """({kit: {piece: {source, side, takes: [sound]}}}, {kit: its sounds}). A piece the last version
    has, from the same source, keeps its takes; else the kits lock's; else they're picked."""
    from .. import places
    from . import samples_ii as S
    from .mpc import content_hash
    roots = [str(r) for r in places.library_roots()]
    had = {(p, r["source"]): r for k in (sounds.last.doc["kits"] if sounds.last else {}).values()
           for p, r in k.items()}
    out: dict[str, dict] = {}
    plays: dict[str, list] = {}
    bad: list[str] = []
    for name, kit in kits.items():
        out[name] = {}
        for piece in S.PIECES:
            sid = S._source_id(S._recipe(kit, piece))
            if rec := had.get((piece, sid)):
                out[name][piece] = dict(rec, takes=[sounds.keep(t) for t in rec["takes"]])
                continue
            known = lock.get(name, {}).get(piece)
            known = known if known and known["source"] == sid else None
            if known and (why := S._locked(known, S._recipe(kit, piece), roots)[1]):
                bad.append(f"{name}: {piece}: {why}")
                continue
            takes, side, why, _notes = S._piece(kit, piece, roots, known)
            if why:
                bad.append(f"{name}: {piece}: {why}")
                continue
            shas = []
            for i, t in enumerate(takes):
                cut = _cut(t, scratch / f"{name}-{piece}-{i}.wav")
                shas.append(sounds.put(cut, release=None, library=places.library_rel(t.path),
                                       library_hash=content_hash(t.path), at=t.at, length=t.length))
            out[name][piece] = dict(source=sid, side=side, takes=shas)
        plays[name] = sorted({t for r in out[name].values() for t in r["takes"]})
    if bad:
        raise FrozenError(f"{'; '.join(bad)}. Nothing was frozen")
    return out, plays


def _my_list(source: str | None):
    """(the template, its list's path) for the list a set of scenes is made from."""
    from .squid import load_templates
    mine = [t for t in load_templates() if t.listed and source in (None, t.listed["mine"].name)]
    if len(mine) != 1:
        raise FrozenError(f"{len(mine)} templates in squid_templates.yaml have `list: "
                          f"{source or '<file>'}`, and a set is made from one"
                          + ("" if source or not mine else ": name its file with --list"))
    listed = mine[0].listed
    assert listed
    return mine[0], listed["mine"]


def make(name: str, device, log, source: str | None = None, update: bool = False,
         dry_run: bool = False) -> tuple[FrozenSet | None, list[str], Path]:
    """The next version of a set, from your list of scenes or your recipe: (the version, or None
    when nothing would change or for a dry run; what changes; the file it was made from)."""
    from . import samples_ii as S
    from . import squid_list
    from .squid import max_frames
    if not NAME.fullmatch(name):
        raise FrozenError(f"set name {name!r}: small letters, digits and dashes, 40 at most")
    have = versions(name)
    if have and not update:
        raise FrozenError(f"there's a set {name} already: `fourier sets update {name}` makes v{have[-1] + 1}")
    last = open_set(f"{name}/v{have[-1]}") if have else None
    if last:
        last.check()
    template: Any = None
    if device.bank_sets:
        kind = SCENES
        template, path = _my_list(last.doc["source"] if last else source)
        listed = squid_list.load(path, template.by_role(), frozen=False)
    elif device.kit_folders:
        kind, path = KITS, S.recipe_path()
        kits = S.load_recipe(path)
    else:
        raise FrozenError(f"{device.device_id} has no scenes or kits to freeze")
    n = have[-1] + 1 if have else 1
    doc = dict(fourier_set=FORMAT, name=name, version=n, device=device.device_id, kind=kind,
               made=time.strftime("%Y-%m-%dT%H:%M:%S"), source=Path(path).name)
    home = sets_dir() / name
    home.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".v{n}-", dir=home))
    try:
        sounds = _Sounds(stage, last)
        shutil.copyfile(path, stage / SOURCE)
        doc["source_sha256"] = _sha(stage / SOURCE)
        new = FrozenSet(stage, doc)
        with tempfile.TemporaryDirectory() as tmp:
            if kind == SCENES:
                doc["files"], doc["plays"] = _scenes(sounds, listed)
                doc["sounds"] = sounds.doc
                room = max_frames(device)
                find = squid_list.check(dict(listed, frozen=new), room)
                doc["heard"] = {s["name"]: squid_list.heard(squid_list.bank(template, s, find, room))
                                for s in listed["scenes"]}
            else:
                doc["kits"], doc["plays"] = _kits(sounds, kits, S.load_lock(device.device_id), Path(tmp))
                doc["sounds"], doc["heard"] = sounds.doc, {}
                for kit, folder in S.folder_names(kits).items():
                    S.build_frozen(kit, kits[kit], new, Path(tmp) / folder)
                    doc["heard"][kit] = heard_kit(Path(tmp) / folder)
        changes = _changes(last, new) if last else []
        if last and not changes or dry_run:
            return None, changes, Path(path)
        (stage / MANIFEST).write_text(json.dumps(doc, indent=1, ensure_ascii=False))
        for p in stage.rglob("*"):
            if p.is_file():
                os.chmod(p, 0o444)
        os.chmod(stage, 0o755)
        os.rename(stage, home / f"v{n}")
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        if not versions(name):
            shutil.rmtree(home, ignore_errors=True)
    made = open_set(f"{name}/v{n}")
    made.check()
    log(f"set {made.label}: {len(doc['plays'])} {kind}, {len(doc['sounds'])} sounds, "
        f"{sum(s['bytes'] for s in doc['sounds'].values()) / 2 ** 20:.0f} MB -> {made.path}")
    return made, changes, Path(path)


# --- what an update changes -----------------------------------------------------------------

def _parts(s: FrozenSet) -> dict[str, dict]:
    """{scene or kit: {what: its value in words}}, to compare two versions by."""
    from .samples_ii import PIECES
    doc = yaml.safe_load(s.source.read_text(encoding="utf-8"))
    out = {}
    if s.doc["kind"] == KITS:
        for kit in doc["kits"]:
            rec = s.doc["kits"][kit["name"]]
            out[kit["name"]] = {p: [s.origin(t) for t in rec[p]["takes"]] for p in PIECES} | {
                k: kit[k] for k in ("beat", "level", "snare_rules") if k in kit}
        return out
    word = lambda v: (v if isinstance(v, str) else " ".join(
        [v["file"], *(f"{k} {v[k]:g}" if isinstance(v[k], (int, float)) else f"{k} {v[k]}"
                      for k in ("bars", "as", "tune") if k in v)]))
    for sc in doc["scenes"]:
        rel = sc.get("release", doc["release"])
        out[sc["name"]] = {"bpm": sc["bpm"], "release": rel, "atmosphere": sc.get("atmos"),
                           "shots": list(sc.get("shots") or [])} | {
            f"{what} {i}": word(v) for what, key in (("break", "breaks"), ("voice", "voices"))
            for i, v in enumerate(sc.get(key) or [], 1)}
    return out


def _changes(old: FrozenSet, new: FrozenSet) -> list[str]:
    a, b = _parts(old), _parts(new)
    out = [f"+ {n} (new)" for n in b if n not in a] + [f"- {n} (gone)" for n in a if n not in b]
    for n in (n for n in b if n in a):
        said = False
        for k in dict.fromkeys([*a[n], *b[n]]):
            x, y = a[n].get(k), b[n].get(k)
            if x == y:
                continue
            said = True
            if isinstance(x, list) and isinstance(y, list):
                gone, come = [v for v in x if v not in y], [v for v in y if v not in x]
                out.append(f"~ {n}: {k}: " + ("; ".join(
                    [*(["out " + ", ".join(gone)] if gone else []),
                     *(["in " + ", ".join(come)] if come else [])]) or "in another order"))
            else:
                out.append(f"~ {n}: {k}: {x} -> {y}")
        if not said and old.doc["heard"][n] != new.doc["heard"][n]:
            out.append(f"~ {n}: sounds different: Fourier's own processing changed")
    place = lambda d: {n: i for i, n in enumerate(d, 1)}
    was, now = place(a), place(b)
    for n in b:
        if n in a and was[n] != now[n]:
            out.append(f"~ {n}: number {was[n]} -> {now[n]}")
    return out
