"""The tempo a REX2 file states, for the WAV of the same loop.

Many packs ship each loop twice: a WAV, whose name may say no tempo, and a REX2 (.rx2) cut from
it, whose header holds the tempo its maker set. The scan finds the .rx2 files in the library
folders, reads that one number and stores it on the pack's sound file of the same name
(samples.rex_bpm). Curation takes it when the loop's length agrees (packs/tempo.py). A REX2 file's
audio is never decoded, and the older .rex and .rcy files, which have another layout, are skipped.

    REX2 is big-endian chunks: "CAT " <size> <type> <chunks>, and GLOB, whose bytes 16 to 19 are
    the tempo in thousandths of a BPM
"""
from __future__ import annotations

import os
import struct
import unicodedata

from .. import platforms
from ..places import library, library_rel

HEAD_BYTES = 1 << 16         # GLOB comes before the slices and the audio
TEMPO_MIN, TEMPO_MAX = 40.0, 300.0


def read_rex_tempo(path) -> float | None:
    """The tempo in a REX2 file's header, or None for anything else."""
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
            bpm = struct.unpack(">I", b[at + 24:at + 28])[0] / 1000.0
            return round(bpm, 3) if TEMPO_MIN <= bpm <= TEMPO_MAX else None
        at += 12 if kind == b"CAT " else 8 + size + (size & 1)
    return None


def _key(rel: str) -> tuple:
    """(vendor/pack, name without its extension) of a library path: what a loop's WAV and REX2
    share, whichever folders each sits in."""
    segs = unicodedata.normalize("NFC", rel).split("/")
    return "/".join(segs[:-1][:2]).lower(), os.path.splitext(segs[-1])[0].lower()


def find_rex_tempos(roots) -> tuple[dict, set]:
    """({key: tempo}, keys left as they are) over the .rx2 files in these folders. Two files of
    one name in a pack that disagree say nothing; one a cloud drive keeps only online isn't
    downloaded for this, and what an earlier scan read from it stays."""
    said: dict = {}
    online = set()
    for root in roots:
        for folder, _dirs, files in os.walk(root):
            for name in files:
                if not name.lower().endswith(".rx2") or name.startswith("._"):
                    continue
                path = os.path.join(folder, name)
                key = _key(library_rel(path))
                if platforms.cloud_only(path):
                    online.add(key)
                    continue
                bpm = read_rex_tempo(path)
                if bpm is not None:
                    said.setdefault(key, set()).add(bpm)
    return {k: next(iter(v)) for k, v in said.items() if len(v) == 1}, online


def import_rex_tempos(session, roots=None, log=print) -> dict:
    """Store each REX2 file's tempo on the samples of its name in its pack, and take back one
    whose REX2 file is gone. Returns {"files", "matched", "changed"}."""
    from sqlalchemy import select, update

    from ..db.models import Sample
    roots = library()[0] if roots is None else roots
    if not all(os.path.isdir(r) for r in roots):      # a drive that isn't there says nothing
        return dict(files=0, matched=0, changed=0)
    tempos, online = find_rex_tempos(roots)
    matched, changed = 0, []
    for sid, path, old in session.execute(select(Sample.id, Sample.path, Sample.rex_bpm)):
        if old is None and not tempos:
            continue
        key = _key(library_rel(path))
        if key in online and key not in tempos:
            continue
        new = tempos.get(key)
        matched += new is not None
        if new != old:
            changed.append({"id": sid, "rex_bpm": new})
    for i in range(0, len(changed), 5000):
        session.execute(update(Sample), changed[i:i + 5000])
    session.commit()
    if tempos or changed:
        log(f"REX2 files: {len(tempos):,} tempos, for {matched:,} library samples"
            + (f" ({len(changed):,} new or changed)" if changed else ""))
    return dict(files=len(tempos), matched=matched, changed=len(changed))
