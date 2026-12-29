"""verify's checks on a device render: every master file there in the device's format and
limits, and every path its lock holds there with the audio it was locked with.

A render holds the categories (under the profile's first paths.roots folder, else at its top)
and, for a profile with paths.bank_sets (the Squid Salmple), bank sets beside them. Every
audio file is checked as audio; a bank's info.txt is checked as the bank's name; any other
file is reported, never read as audio."""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from .. import manifests
from ...devices import squid_facts as SF
from . import FAIL, PASS, WARN, Result, judged
from .master import WAVES

BITS = {"PCM_U8": 8, "PCM_S8": 8, "PCM_16": 16, "PCM_24": 24, "PCM_32": 32, "FLOAT": 32, "DOUBLE": 64}
AUDIO = (".wav", ".aif", ".aiff")  # what a render writes (loader.WRITABLE_FORMATS)
MARKER = ".fourier-render"          # a finished render's record of its files (packs/render.py)
SAME_CORR = 0.98                    # a locked file's audio against its release copy's


def _clipped(y, bit_depth) -> bool:
    """Whether a rendered file was clipped at full scale: 3 samples or more at the top code
    (16 bits and up). At 8 bits a peak within a code of full scale lands there without
    clipping: there it takes a run of 3 samples in a row at the top or bottom code."""
    hot = np.abs(y) >= 1.0 - 2.0 / (2 ** bit_depth)
    if bit_depth > 8:
        return int(hot.sum()) >= 3
    h = hot.astype(np.int8)
    return any(int((h[:-2, ch] & h[1:-1, ch] & h[2:, ch]).sum()) for ch in range(h.shape[1]) if len(h) >= 3)


def _same_audio(rendered: Path, original: Path) -> bool:
    """True when a rendered file plays the original's audio: as long (at the render's rate)
    and correlated over SAME_CORR, its channels folded to one."""
    import soundfile as sf
    from scipy.signal import resample_poly
    y, sr = sf.read(str(rendered), always_2d=True)
    x, sx = sf.read(str(original), always_2d=True)
    y, x = y.mean(axis=1), x.mean(axis=1)
    if sx != sr:
        g = math.gcd(sr, sx)
        x = resample_poly(x, sr // g, sx // g)
    if abs(len(x) - len(y)) > max(4, len(x) // 500):
        return False
    n = min(len(x), len(y))
    den = math.sqrt(float(np.dot(x[:n], x[:n]) * np.dot(y[:n], y[:n])))
    return den == 0 or float(np.dot(x[:n], y[:n])) / den >= SAME_CORR


def _locked(lock, base: Path, master: Path, missing: set, out_md5: dict):
    """Every locked path is in the render (or listed missing by it: kept on the card) and holds
    the audio it was locked with: its release copy's, else the master file with its md5."""
    from ...places import releases_root
    rel_root = Path(releases_root())               # read once: it reads the config
    absent, unsure, changed, gone = [], [], [], []
    for e in lock.files.values():
        p = base / e["path"]
        if not p.is_file():
            (gone if e["path"] in missing else absent).append(e["path"])
            continue
        orig = rel_root / (e.get("release") or "") / e.get("master", "")
        if not (e.get("release") and orig.is_file()):
            orig = out_md5.get(e.get("md5"))
        if orig is None:
            unsure.append(e["path"])
        elif not _same_audio(p, Path(orig)):
            changed.append(e["path"])
    yield judged(f"every locked path in the render ({len(lock.files)} locked)", absent)
    yield judged("every locked path keeps the audio it was locked with", changed)
    if gone or unsure:
        yield Result(WARN, "locked paths verify can't check (kept on the card without a release copy, or "
                           "no copy of their audio)", "; ".join((gone + unsure)[:10]))


def _bank_info(rel: Path) -> bool:
    """Whether rel is a bank's name file: <set>/Bank N/info.txt, or Bank N/info.txt."""
    parts = rel.parts
    return (len(parts) in (2, 3) and parts[-1].casefold() == SF.INFO_TXT
            and parts[-2].casefold().startswith(SF.BANK_PREFIX.casefold())
            and (len(parts) == 2 or parts[0].casefold().startswith(SF.SET_PREFIX.casefold())))


def _bad_name(p: Path) -> str | None:
    """What's wrong with a bank's info.txt, the name the Squid shows (manual p.22), or None."""
    line = p.read_bytes().splitlines()[:1]
    text = line[0] if line else b""
    if not text:
        return "empty"
    if not text.isascii():
        return f"{text!r} isn't ASCII"
    if len(text) > SF.INFO_CHARS:
        return f"'{text.decode()}' is {len(text)} characters"
    return None


def check_render(master_dir, render_out, device, lock=None):
    import soundfile as sf
    did, master = device.device_id, Path(master_dir)
    root = (device.root or "").strip("/")
    base = device.render_folder(render_out)
    try:
        man = manifests.read(master / "manifest.json")
    except (OSError, ValueError):
        man = {}
    # a kit hit's recorded takes are rendered only for a profile with paths.takes
    takes = set() if device.takes else {
        f"{c}/{e['out']}" for sect in ("categories", "sets") for c, cd in (man.get(sect) or {}).items()
        for e in cd.get("entries", []) if e.get("take_of")}
    mine = [p.relative_to(master) for p in master.rglob("*.wav")
            if not any(part.startswith((".", "_")) for part in p.relative_to(master).parts)
            and p.relative_to(master).as_posix() not in takes]
    from ..pool_prepare import plan
    from ..render import family_max, old_slices, pool_category
    old = old_slices(master, lock)              # an older master's SLICE copies, which no render adds
    mine = [p for p in mine if p.as_posix() not in old]
    out = plan(master, device).skip             # what the profile's pool_prepare leaves out
    fam = Counter((p.parts[0], p.parts[1] if len(p.parts) > 2 else "") for p in mine
                  if pool_category(device, p.parts[0]) and p.as_posix() not in out)
    have: Counter = Counter()       # a capped family counts its cap (paths.pool_family_max)
    for (c, _f), n in fam.items():
        cap = family_max(device, c)
        have[c] += n if cap is None else min(n, cap)
    try:
        marker = json.loads((base / MARKER).read_text())
    except (OSError, ValueError):
        marker = {}
    everything = sorted(p for p in base.rglob("*") if p.is_file() and not any(
        part.startswith(".") for part in p.relative_to(base).parts))
    files = [p for p in everything if p.suffix.lower() in AUDIO]
    names = [p for p in everything if device.bank_sets and _bank_info(p.relative_to(base))]
    known = set(files) | set(names)
    other = [p for p in everything if p not in known]
    yield judged(f"{did}: only files the device reads", [(p.relative_to(base).as_posix(), "not audio")
                                                         for p in other])
    if device.bank_sets:
        yield judged(f"{did}: bank names (info.txt) of {SF.INFO_CHARS} ASCII characters",
                     [(p.relative_to(base).as_posix(), why) for p in names if (why := _bad_name(p))])
    tree = base / device.roots[0].strip("/") if device.roots else base
    cats = [p.relative_to(tree) for p in files if tree in p.parents]
    got = Counter(re.sub(r"^\d+_", "", r.parts[0]) for r in cats if len(r.parts) > 1)
    yield judged(f"{did}: every master file rendered", [(c, f"{got[c]} of {n}") for c, n in sorted(have.items())
                                                        if got[c] < n], note=f"{sum(have.values())} expected")
    wrong, long_, clipped, waves = [], [], [], Counter()
    max_s = float(device.max_duration_s) if device.max_duration_s else None
    for p in files:
        rel = p.relative_to(base).as_posix()
        cat = re.sub(r"^\d+_", "", p.relative_to(tree).parts[0]) if tree in p.parents else ""
        try:
            info = sf.info(str(p))
        except (RuntimeError, OSError) as e:        # soundfile's LibsndfileError is a RuntimeError
            wrong.append((rel, f"unreadable: {e}"))
            continue
        if (info.samplerate != device.sample_rate or BITS.get(info.subtype) != device.bit_depth
                or info.channels > (1 if device.mono else 2)):
            wrong.append((rel, f"{info.samplerate} Hz, {info.subtype}, {info.channels} ch"))
        if cat == WAVES:
            waves[info.frames] += 1
            continue
        if max_s and info.frames > (max_s + 0.01) * info.samplerate:
            long_.append((rel, round(info.frames / info.samplerate, 2)))
        if _clipped(sf.read(str(p), always_2d=True)[0], device.bit_depth):
            clipped.append(rel)
    yield judged(f"{did}: device format {device.sample_rate} Hz / {device.bit_depth}-bit"
                 + (" / mono" if device.mono else ""), wrong)
    if max_s:
        yield judged(f"{did}: files within {max_s:g} s", long_)
    want = Counter(sf.info(str(master / p)).frames for p in mine
                   if p.parts[0] == WAVES and WAVES not in (device.pool_prepare or {}))
    yield judged(f"{did}: WAVES keep every sample", [(n, f"{k} short") for n, k in (want - waves).items()])
    yield judged(f"{did}: no clipped files (full-scale runs)", clipped)
    if device.max_path_length:
        prefix = "/".join(x for x in ((device.card_dir or "").rstrip("/"), root) if x)
        paths = [f"{prefix}/{p.relative_to(base).as_posix()}" if prefix else p.relative_to(base).as_posix()
                 for p in files]
        yield judged(f"{did}: card paths within {device.max_path_length} characters",
                     [(q, len(q)) for q in paths if len(q) > device.max_path_length])
    if device.files_per_folder:
        per = Counter(p.parent for p in files)
        yield judged(f"{did}: folders within {device.files_per_folder} files",
                     [(d.relative_to(base).as_posix(), n) for d, n in per.items() if n > device.files_per_folder])
    if lock is not None:
        out_md5 = {e.get("out_md5"): master / c / e["out"] for sect in ("categories", "sets")
                   for c, cd in (man.get(sect) or {}).items() for e in cd.get("entries", [])}
        yield from _locked(lock, base, master, set(marker.get("missing") or ()), out_md5)
    yield Result(PASS, f"{did}: image size", f"{sum(p.stat().st_size for p in files) / 1e6:,.0f} MB")


def render_scratch(master_dir, device_ids, keep_dir=None):
    """Render master_dir for each device into a scratch folder with the device's lock (read,
    never written) and check each render."""
    from ...devices.loader import DeviceLoader
    from ..device_lock import load_lock
    from ..render import render_master_to_device
    scratch = keep_dir or tempfile.mkdtemp(prefix="fourier-verify-")
    try:
        for did in device_ids:
            dev = DeviceLoader().load(did)
            if dev.kit_folders:                 # nothing of the master goes on it
                yield Result(PASS, f"{did}: its kits come from your recipe, checked when rendered")
                continue
            lock = load_lock(did)
            dst = os.path.join(scratch, did)
            try:
                s = render_master_to_device(master_dir, dev, dst, log=lambda *a: None, lock=lock)
            except RuntimeError as e:
                yield Result(FAIL, f"{did}: render", str(e))
                continue
            if s.get("failed"):
                yield Result(FAIL, f"{did}: render failures", str(s["failed"]))
            yield from check_render(master_dir, dst, dev, lock)
    finally:
        if not keep_dir:
            shutil.rmtree(scratch, ignore_errors=True)
