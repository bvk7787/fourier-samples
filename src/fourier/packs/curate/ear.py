"""What each sound is by ear: a small model (CLAP) taught by the library's own clear file names.

A name or a tag can be wrong, and a folder can say more than either. The files whose names say
exactly one kind of sound ("Kick 01") teach two models, drums and tones; both then hear every file
of the index, whatever it's called. Curation reads what they say in listen.py.

Never taught by your ratings: this answers "is it a clap?", and taste.py "will you like it?".

A kind needs TEACH_MIN files from TEACH_PACKS packs, and a model must name TEACH_PASS of the files
of packs it never saw, or it isn't used: a small library, or one with few clear names, builds as
it would without this. Nothing is shipped: each library teaches its own, kept under
~/.fourier/cache/ear until the index, the names or this file change.
"""
from __future__ import annotations

import hashlib
import os
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from sqlalchemy import text

from ...places import library_rel
from .. import vendors as _vendors

TEACH_MIN, TEACH_PACKS, TEACH_KINDS = 40, 4, 5      # files and packs a kind needs, and kinds a model needs
TEACH_PER_PACK, TEACH_MOST = 60, 2500               # the most files of one pack, and of one kind
TEACH_PASS = 0.4        # right on packs it never saw, averaged over the kinds. A guess is 0.1; tones reach about 0.5, since
                        # their names overlap (a pluck is a lead, a key and a stab), and still hear a wrong kind well
VERSION = 1


def _w(words):
    return rf"(?<![a-z])(?:{words})(?![a-z])"


DRUMS = {
    "kick": r"(?<![a-z])(?:bd|kick|bass ?drum)",
    "snare": r"(?<![a-z])(?:sd|snare)",
    "rim": r"rim ?shot|(?<![a-z])rim|side ?stick|cross ?stick",
    "clap": r"(?<![a-z])clap",
    "hat": _w("hh|ch|oh|hi-?hat|hat"),
    "tom": r"(?<![a-z])toms?(?![a-z])",
    "cymbal": r"cymbal|crash|ride",
    "perc": r"conga|bongo|shaker|clave|cowbell|tamb|wood ?block|guiro|perc",
    "voice": r"vox|vocal|voice",
    "tone": _w("bass|sub|lead|pluck|synth"),
}
TONES = {
    "pad": _w("pads?"),
    "stab": _w("stabs?|chords?|hits?|orch(?:estral)? ?hit"),
    "voice": r"vox|vocal|voice|choir|(?<![a-z])(?:shout|sing|spoken)",
    "atmos": r"atmos|foley|ambien|field ?rec|texture|drone|noise",
    "bass": _w("bass|sub"),
    "lead": _w("leads?|plucks?|arp"),
    "keys": r"piano|rhodes|wurl|organ|clav|" + _w("keys?"),
    "wind": r"flute|clarinet|oboe|horn|trumpet|trombone|sax|brass|" + _w("winds?|reeds?"),
    "string": r"string|violin|cello|viola|(?<![a-z])harp",
    "fx": _w("fx|sfx|riser|sweep|whoosh|impact|zap|laser|downlifter|uplifter"),
}
DRUM_KINDS = tuple(k for k in DRUMS if k not in ("voice", "tone"))      # the drums among them
_LONGEST = {"drums": 3.0, "tones": 15.0}                    # seconds: what may teach each model
_LOOPS = re.compile(r"(?:^|/)[^/]*(?<![a-z])loops?(?![a-z])[^/]*/", re.I)


class Ear:
    """What the models heard: drums[row] and tones[row], each a probability a kind (None: that
    model wasn't taught)."""

    def __init__(self, drums, drum_kinds, tones, tone_kinds):
        self.drums, self.tones = drums, tones
        self.drum_kinds, self.tone_kinds = list(drum_kinds), list(tone_kinds)

    def __bool__(self):
        return self.drums is not None and self.tones is not None

    def drum(self, row) -> dict:
        return dict(zip(self.drum_kinds, map(float, self.drums[row])))

    def tone(self, row) -> dict:
        return dict(zip(self.tone_kinds, map(float, self.tones[row])))


def named(kinds, name) -> str | None:
    """The one kind a file's name says, or None (none, or more than one; a rim shot on a snare
    is a rim)."""
    got = [k for k, rx in kinds.items() if re.search(rx, name, re.I)]
    if "rim" in got and "snare" in got:
        got.remove("snare")
    return got[0] if len(got) == 1 else None


def _teachers(rows, kinds, longest, not_drums) -> dict:
    """{kind: [(row, pack)]} of the files that teach a model, the same ones at every build."""
    by: dict = defaultdict(lambda: defaultdict(list))
    for row, rel, dur in rows:
        if dur is None or dur > longest or _LOOPS.search(rel):
            continue
        name = os.path.splitext(os.path.basename(rel))[0].replace("_", " ")
        k = named(kinds, name)
        if k and not (not_drums and any(re.search(DRUMS[d], name, re.I) for d in DRUM_KINDS)):
            by[k][_vendors.pack_key(rel) or rel.split("/")[0]].append((_draw(rel), row))
    out = {}
    for k, packs in by.items():
        some = sorted((d, row, pk) for pk, got in packs.items() for d, row in sorted(got)[:TEACH_PER_PACK])
        if len(packs) >= TEACH_PACKS and len(some) >= TEACH_MIN:
            out[k] = [(row, pk) for _, row, pk in some[:TEACH_MOST]]
    return out


def _draw(rel) -> str:
    """A fixed draw: a file's place doesn't move when others come or go."""
    return hashlib.sha256(rel.encode("utf-8", "surrogatepass")).hexdigest()


def _fit(X, y):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=10, max_iter=600, class_weight="balanced").fit(X, y)


def _teach(emb_n, rows, kinds, longest, not_drums, log, what):
    """(probabilities of every index row, kinds) of one model, or (None, ()) when the library
    can't teach it."""
    from sklearn.model_selection import GroupKFold
    got = _teachers(rows, kinds, longest, not_drums)
    if len(got) < TEACH_KINDS:
        return None, ()
    X = np.asarray(emb_n[[r for k in got for r, _ in got[k]]], dtype=np.float32)
    y = np.array([k for k in got for _ in got[k]])
    packs = np.array([p for k in got for _, p in got[k]])
    right = np.zeros(len(y), bool)
    for tr, te in GroupKFold(min(3, len(set(packs)))).split(X, y, packs):
        right[te] = _fit(X[tr], y[tr]).predict(X[te]) == y[te]
    share = float(np.mean([right[y == k].mean() for k in got]))
    log(f"ear: {what} taught by {len(y)} clear names ({len(got)} kinds), right on {share:.0%} of packs it never saw"
        + ("" if share >= TEACH_PASS else ", so it sits out"))
    if share < TEACH_PASS:
        return None, ()
    m = _fit(X, y)
    P = np.concatenate([m.predict_proba(np.asarray(emb_n[a:a + 50000], dtype=np.float32))
                        for a in range(0, len(emb_n), 50000)])
    return P.astype(np.float32), tuple(map(str, m.classes_))


def _rows(session, id2row) -> list:
    out = [(id2row[i], library_rel(p), d) for i, p, d in session.execute(
        text("SELECT id, path, duration_s FROM samples")) if i in id2row and p]
    return sorted(out)


def _key(rows, emb_n) -> str:
    h = hashlib.sha256(repr((VERSION, _vendors.mode(), DRUMS, TONES, _LONGEST, TEACH_MIN, TEACH_PACKS, TEACH_KINDS, TEACH_PER_PACK,
                             TEACH_MOST, TEACH_PASS, emb_n.shape)).encode())
    for a in range(0, len(emb_n), 20000):           # (every row: a file edited in place counts)
        h.update(np.asarray(emb_n[a:a + 20000], dtype=np.float32).tobytes())
    for row, rel, dur in rows:
        h.update(f"{row}\t{rel}\t{dur}\n".encode("utf-8", "surrogatepass"))
    return h.hexdigest()[:20]


def _dir() -> Path:
    from ...paths import home_path
    return home_path("cache", "ear")


_HEARD: dict = {}


def hear(session, emb_n, id2row, log=print) -> Ear:
    """The library's Ear, from the cache or taught now. A build hears once, before its workers
    start (parallel.build_all_parallel); they read the same file."""
    if len(id2row) < TEACH_KINDS * TEACH_MIN:       # too few files to teach anything
        return Ear(None, (), None, ())
    if _HEARD.get("for") == (id(emb_n), len(id2row)):
        return _HEARD["ear"]
    from .families import _limit_threads
    rows = _rows(session, id2row)
    f = _dir() / f"{_key(rows, emb_n)}.npz"
    try:
        z = np.load(f, allow_pickle=False)
        ear = Ear(*[z[k] if z[k].size else None if k in ("drums", "tones") else [] for k in
                    ("drums", "drum_kinds", "tones", "tone_kinds")])
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):       # (none yet, or a damaged one)
        import sklearn.linear_model      # noqa: F401  (loaded before the limit, which only holds what's there)
        import sklearn.model_selection   # noqa: F401
        with _limit_threads():
            drums, dk = _teach(emb_n, rows, DRUMS, _LONGEST["drums"], False, log, "drums")
            tones, tk = _teach(emb_n, rows, TONES, _LONGEST["tones"], True, log, "tones") if dk else (None, ())
        ear = Ear(drums, dk, tones, tk)
        _keep(f, ear)
    _HEARD.update({"for": (id(emb_n), len(id2row)), "ear": ear})
    return ear


def _keep(f, ear) -> None:
    """Writes what was heard beside the last one, which goes."""
    none = np.zeros(0, np.float32)
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f".{f.stem}.{os.getpid()}.npz")
        np.savez(tmp, drums=none if ear.drums is None else ear.drums, drum_kinds=np.array(ear.drum_kinds, dtype=str),
                 tones=none if ear.tones is None else ear.tones, tone_kinds=np.array(ear.tone_kinds, dtype=str))
        os.replace(tmp, f)
        for old in f.parent.glob("*.npz"):
            if old != f:
                old.unlink(missing_ok=True)
    except OSError:
        pass                        # (a home that can't be written: heard again next time)
