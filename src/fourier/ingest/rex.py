"""The tempo a REX2 file states, for the WAV of the same loop.

Many packs ship each loop twice: a WAV, whose name may say no tempo, and a REX2 (.rx2) cut from
it, whose header holds the tempo its maker set and the loop's length in bars and beats. The scan
finds the .rx2 files in the library folders, reads those numbers and stores the tempo on the
pack's sound file of the same name that is as long (samples.rex_bpm): a pack can hold many loops
named "Loop 01", and some makers leave the header at its defaults. Curation then files the loop at
it (packs/tempo.py). A REX2 file's audio is never decoded. The older .rex and .rcy files, which
have another layout, and folders reached only through a link are skipped.

    REX2 is big-endian chunks: "CAT " <size> <type> <chunks>. GLOB holds the slices (4 bytes), the
    bars (2), the beats over (1), the time signature (1 and 1) and, at byte 16, the tempo in
    thousandths of a BPM (4)
"""
from __future__ import annotations

import os
import struct
import unicodedata

from .. import platforms
from ..places import library

HEAD_BYTES = 1 << 16         # GLOB comes before the slices and the audio
TEMPO_MIN, TEMPO_MAX = 40.0, 300.0
LENGTH_TOL = 0.03            # a WAV this close to the header's length is its loop (packs/tempo.TEMPO_DERIVE_TOL)


def read_rex_header(path) -> tuple[float, float] | None:
    """(tempo, seconds) from a REX2 file's header, or None for anything else."""
    try:
        with open(path, "rb") as f:
            b = f.read(HEAD_BYTES)
    except OSError:
        return None
    if b[:4] != b"CAT " or b[8:12] != b"REX2":
        return None
    at = 12
    while at + 8 <= len(b):
        kind, size = b[at:at + 4], struct.unpack(">I", b[at + 4:at + 8])[0]
        if kind == b"GLOB" and size >= 20 and at + 28 <= len(b):
            _n, bars, over, beats, unit = struct.unpack(">IHBBB", b[at + 8:at + 17])
            bpm = struct.unpack(">I", b[at + 24:at + 28])[0] / 1000.0
            if not TEMPO_MIN <= bpm <= TEMPO_MAX or not unit or not bars * beats + over:
                return None
            return round(bpm, 3), (bars * beats + over) * 4 / unit * 60.0 / bpm
        at += 12 if kind == b"CAT " else 8 + size + (size & 1)
    return None


def _key(root: str, path: str) -> tuple:
    """(library folder, vendor/pack, name without its extension): what a loop's WAV and REX2
    share, whichever folders each sits in."""
    segs = unicodedata.normalize("NFC", path[len(root):].strip("/")).split("/")
    return root, "/".join(segs[:-1][:2]).lower(), os.path.splitext(segs[-1])[0].lower()


def find_rex(roots) -> tuple[dict, set]:
    """({key: [(tempo, seconds)]}, the keys of files a cloud drive keeps only online, which aren't
    downloaded for this) over the .rx2 files in these folders."""
    said: dict = {}
    online = set()
    for root in roots:
        for folder, _dirs, files in os.walk(root):
            for name in files:
                if not name.lower().endswith(".rx2") or name.startswith("._"):
                    continue
                path = os.path.join(folder, name)
                if platforms.cloud_only(path):
                    online.add(_key(root, path))
                    continue
                got = read_rex_header(path)
                if got:
                    said.setdefault(_key(root, path), []).append(got)
    return said, online


def _tempo_for(heads, seconds) -> float | None:
    """The one tempo of the headers whose loop is this long, or None (none is, or they differ)."""
    fits = {bpm for bpm, s in heads if seconds and abs(seconds / s - 1) <= LENGTH_TOL}
    return next(iter(fits)) if len(fits) == 1 else None


def import_rex_tempos(session, roots=None, log=print) -> dict:
    """Store the REX2 files' tempos on the samples of their loops in these library folders, and
    take back one whose REX2 file is gone. Returns {"files", "matched", "changed"}."""
    from sqlalchemy import select, update

    from ..db.models import Sample
    roots = [str(r).rstrip("/") for r in (library()[0] if roots is None else roots)]
    nothing = dict(files=0, matched=0, changed=0)
    if not roots or not all(os.path.isdir(r) for r in roots):      # a drive that isn't there says nothing
        return nothing
    heads, online = find_rex(roots)
    matched, changed = 0, []
    for sid, path, seconds, old in session.execute(
            select(Sample.id, Sample.path, Sample.duration_s, Sample.rex_bpm)):
        if old is None and not heads:
            continue
        root = next((r for r in roots if path.startswith(r + "/")), None)
        if root is None:                                           # another library's, in a shared database
            continue
        key = _key(root, path)
        new = _tempo_for(heads.get(key, ()), seconds)
        if new is None and key in online:                          # (what an earlier scan read stays)
            continue
        matched += new is not None
        if new != old:
            changed.append({"id": sid, "rex_bpm": new})
    for i in range(0, len(changed), 5000):
        session.execute(update(Sample), changed[i:i + 5000])
    n = sum(map(len, heads.values()))
    if n or changed:
        log(f"REX2 files: {n:,} read, giving {matched:,} library samples their tempo"
            + (f" ({len(changed):,} new or changed)" if changed else ""))
    return dict(files=n, matched=matched, changed=len(changed))
