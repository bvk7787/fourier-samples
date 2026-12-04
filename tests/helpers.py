"""Small helpers only the tests use, kept out of src/: each builds on the code it tests, and
imports it when called, so importing this module imports no curation code."""
from __future__ import annotations

import struct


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


def medoids(idxs, want, rec, P):
    """`want` files spread over idxs, ignoring the previous build (families._stable_pick)."""
    from fourier.packs.curate import families
    return families._stable_pick(idxs, want, rec, P, stable=False)


# --- ratings ----------------------------------------------------------------------------------

def read_folder_tags(master_dir):
    """{path relative to master: [keyword, ...]} for every file Live tagged."""
    from fourier.packs import ratings
    return {rel: it["keywords"] for rel, it in ratings.read_folder_items(master_dir).items()
            if it["keywords"]}


def move_targets(store_path=None):
    """{source path: target category} for every Move-<CAT> rating."""
    from fourier.packs import ratings
    try:
        R = ratings.load_store(store_path)["ratings"]
    except (OSError, ValueError):
        return {}
    return {src: r["target"] for src, r in R.items()
            if r.get("verdict") == "misfiled" and r.get("target")}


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
