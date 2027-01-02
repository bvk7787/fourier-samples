"""Small helpers only the tests use, kept out of src/: each builds on the code it tests, and
imports it when called, so importing this module imports no curation code."""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path


# --- WAV chunks (fourier.ingest.chunks reads them) ------------------------------------------

def acid_chunk(bpm: float | None, beats: int = 0, root: int | None = None, one_shot: bool = False) -> bytes:
    """An acid chunk (id, size and body) for these values."""
    flags = (0x01 if one_shot else 0) | (0x02 if root is not None else 0)
    body = struct.pack("<IHHfIHHf", flags, root or 0, 0x8000, 0.0, int(beats), 4, 4, float(bpm or 0.0))
    return b"acid" + struct.pack("<I", len(body)) + body


def smpl_chunk(unity: int) -> bytes:
    """A sampler chunk with this MIDI unity note and no loops."""
    body = struct.pack("<9I", 0, 0, 22676, int(unity), 0, 0, 0, 0, 0)
    return b"smpl" + struct.pack("<I", len(body)) + body


def add_chunks(path, *chunks: bytes) -> None:
    """Append chunks to a RIFF WAVE file and fix its RIFF size."""
    with open(path, "r+b") as f:
        data = f.read()
        if data[:4] != b"RIFF":
            raise ValueError(f"{path}: not a RIFF file")
        extra = b"".join(c + (b"\0" if len(c) & 1 else b"") for c in chunks)
        data = data + extra
        data = data[:4] + struct.pack("<I", len(data) - 8) + data[8:]
        f.seek(0)
        f.write(data)
        f.truncate()


# --- curation ---------------------------------------------------------------------------------

def name_override(name):
    """The category a file name's override sends it to, or None (fetch._name_override_rule)."""
    from fourier.packs.curate.fetch import _name_override_rule
    return _name_override_rule(name)[1]


def packs(monkeypatch, *rows) -> None:
    """These rows as the overlay's packs table (packs/packtable.py)."""
    from functools import lru_cache
    from fourier.packs import packtable as T
    T.check(rows)
    monkeypatch.setattr(T, "PACKS", list(rows))
    monkeypatch.setattr(T, "_ROWS", T.read(rows))
    monkeypatch.setattr(T, "_of_folder", lru_cache(T._of_folder.__wrapped__))


def medoids(idxs, want, rec, P):
    """`want` files spread over idxs, ignoring the previous build (families._stable_pick)."""
    from fourier.packs.curate import families
    return families._stable_pick(idxs, want, rec, P, stable=False)


# --- ratings ----------------------------------------------------------------------------------

def empty_library(home) -> None:
    """A library database with no samples in this home: an answer is only taken where there is one."""
    from sqlalchemy import create_engine
    from fourier.db import migrations
    from fourier.db.models import Base
    os.makedirs(home, exist_ok=True)
    engine = create_engine(f"sqlite:///{home}/library.db")
    migrations.check(engine, home)
    Base.metadata.create_all(engine)
    migrations.migrate(engine)
    engine.dispose()


def says(answer) -> dict:
    """What a stored rating holds for an answer: 4 to 1, or "misfiled"."""
    return {"misfiled": True} if answer == "misfiled" else {"stars": int(answer)}


def save_store(store, path=None) -> None:
    """These ratings in a file of their own, or as the ones $FOURIER_HOME has worked out from its answer log."""
    from fourier.packs import answers
    if path is None and not answers.on():
        answers.add("kinds", {}, {"right": {}, "names": {}})
    with open(path or answers.store_path(), "w") as f:
        json.dump(store, f)


def log_store(store) -> None:
    """These ratings as answers in $FOURIER_HOME's log, for what works them out again, and worked out already."""
    from fourier.packs import answers
    save_store({"taught": {}, "held": {}, **store})
    for path in {p for k in answers.SECTIONS for p in store.get(k, {})}:
        try:
            with open(path, "rb") as f:
                data = f.read()
            on = {"sound": answers.sha(data), "size": len(data), "path": path}
        except OSError:
            on = {"sound": answers.GONE + path, "size": 0, "path": path}
        answers.add("import", on, {k: store[k][path] for k in answers.SECTIONS if path in store.get(k, {})})


LIVE_USER_XMP = "dc66a3fa-0fe1-5352-91cf-3ec237e9ee90.xmp"       # the sidecar Live gives a folder you tag


def read_folder_items(master_dir, own=None) -> dict:
    """{path relative to master: {"keywords": [...], "colors": [...]}} for every file Live tagged or colored. own: a dict that
    takes each folder's own, by its path."""
    from fourier.packs import ratings
    out: dict = {}
    for x in sorted(Path(master_dir).rglob("Ableton Folder Info/*.xmp")):
        for name, it in ratings._parse_sidecar(str(x))[0].items():
            if name == ratings.OWN:
                if own is not None:
                    own[os.path.relpath(x.parent.parent, master_dir)] = it
            else:
                o = out.setdefault(os.path.relpath(x.parent.parent / name, master_dir), {"keywords": [], "colors": []})
                o["keywords"] += it["keywords"]
                o["colors"] += it["colors"]
    return out


def read_folder_tags(master_dir) -> dict:
    """{path relative to master: [keyword, ...]} for every file Live tagged."""
    return {rel: it["keywords"] for rel, it in read_folder_items(master_dir).items() if it["keywords"]}


def move_targets(store_path=None):
    """{source path: target category} for every Misfiled that names one."""
    from fourier.packs import ratings
    try:
        R = ratings.load_store(store_path)["ratings"]
    except (OSError, ValueError):
        return {}
    return {src: r["target"] for src, r in R.items()
            if r.get("target")}


# --- renders and locks ------------------------------------------------------------------------

def save_lock(lock, lock_dir=None):
    """Write a device lock, as a render's commit does."""
    from fourier.packs.device_lock import lock_text, write_lock_text
    return write_lock_text(lock.device, lock_text(lock), lock_dir)


def path_violations(master_dir, device, lock=None) -> list[tuple[str, int]]:
    """On-card paths longer than the device's max_path_length, longest first."""
    from fourier.packs.render import card_paths
    limit = device.max_path_length
    if not limit:
        return []
    bad = [(p, len(p)) for p in card_paths(master_dir, device, lock) if len(p) > limit]
    return sorted(bad, key=lambda x: -x[1])


def expected_subtype(device) -> str:
    """The soundfile subtype every rendered file has (PCM_16, PCM_24, PCM_U8 ...)."""
    from fourier.devices.convert import subtype
    from fourier.packs.render import _out_format
    return subtype(device.bit_depth, _out_format(device))


def publish_at(monkeypatch, folder):
    """Point [output] publish at folder with a fourier.toml of the test's own, written in it,
    so places.releases_root() is folder/releases (returned). Device locks stay at
    $FOURIER_LOCK_DIR, the worker's own (conftest.py); monkeypatch.setenv moves them."""
    from pathlib import Path
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cfg = folder / ".fourier-test.toml"
    cfg.write_text(f'[output]\npublish = "{folder}"\n')
    monkeypatch.setenv("FOURIER_CONFIG", str(cfg))
    return folder / "releases"


def teach(heard) -> int:
    """Ratings that only teach, whatever the stars: heard is [(source path, 4 to 1, category[, notes])]."""
    from fourier.packs.answers import record
    from fourier.packs.ratings import latest
    latest()
    record([("rate", src, {"stars": stars, "category": cat, "does": "teach", **({"notes": notes[0]} if notes else {})}, None)
            for src, stars, cat, *notes in heard])
    return len(heard)
