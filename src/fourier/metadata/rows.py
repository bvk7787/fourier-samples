"""SampleRow: the one place that knows which tables a sample's metadata lives in.

Curation reads a sample as a row of named fields (id, rel_path, classes, categories,
brightness, tempo_bpm, ...). Everything that selects samples builds its query with
`sample_select(*fields)`, narrows it with `like_any(...)`, `.where()`, and runs it with
`fetch(session, query)`, which returns rows with exactly those fields, in sample id order.

Where the fields come from (docs/curation.md, "Sources and resolution"):
  samples            the file: id, path, rel_path, filename, duration, format, hash, and
                     the WAV's ACID tempo and beats and its root note (root_note)
  samples.ableton_tags  Live's auto-tags, as a list; None for a sample Live never tagged,
                     and for every sample when the build leaves Live out (providers.py)
  sononym_meta       Sononym's analysis: classes and categories as lists (["Perc Kicks"]),
                     its measurements in their own units (brightness, bpm, base_note, ...;
                     the sononym_* fields are the same columns under the names resolve.py
                     reads them by), and `canonical`: its classes and categories mapped
                     through config/providers/sononym.yaml (metadata/vocab.py), ordered by
                     their place in Sononym's lists, which is what the taxonomy reads
  sample_features    Fourier's own analysis (fourier tools analyze), and the two columns
                     computed from Sononym's (bpm_reliable, sub_weight)

A sample is a candidate only if Sononym analysed it (it has a sononym_meta row): an
`import scan` file nobody analysed never is. Features are optional. A sample marked missing
(unreadable, or not found by an older version's library walk: table missing_files) is no
candidate either.
"""
from __future__ import annotations

import os
from collections import namedtuple
from functools import lru_cache
from typing import Any, Protocol

from sqlalchemy import Select, literal, select, text

from ..db.models import MissingFile, Sample, SampleFeatures, SononymMeta
from .providers import ABLETON, SONONYM, active

_SAMPLE = {
    "id": Sample.id, "rel_path": Sample.rel_path, "path": Sample.path, "filename": Sample.filename,
    "file_hash": Sample.file_hash, "file_format": Sample.file_format, "duration_s": Sample.duration_s,
    "sample_rate": Sample.sample_rate, "acid_bpm": Sample.acid_bpm, "acid_beats": Sample.acid_beats,
    "root_note": Sample.root_note,
}
# list fields -> the JSON column they read (canonical reads both of Sononym's)
LIST_FIELDS = {"classes": "sononym_meta.classes", "categories": "sononym_meta.categories",
               "sononym_classes": "sononym_meta.classes", "ableton_tags": "samples.ableton_tags",
               "canonical": None}
_SONONYM = {
    "brightness": SononymMeta.brightness, "noisiness": SononymMeta.noisiness,
    "harmonicity": SononymMeta.harmonicity, "crest_factor": SononymMeta.crest_factor,
    "base_note": SononymMeta.base_note, "base_note_confidence": SononymMeta.base_note_confidence,
    "bpm": SononymMeta.bpm, "peak_db": SononymMeta.peak_db,
    # the same columns, by the names resolve.py reads them
    "sononym_bpm": SononymMeta.bpm, "sononym_harmonicity": SononymMeta.harmonicity,
    "sononym_pitch_confidence": SononymMeta.pitch_confidence,
    "sononym_base_note": SononymMeta.base_note,
    "sononym_base_note_confidence": SononymMeta.base_note_confidence,
}
_FEATURES = {
    "attack_time_ms": SampleFeatures.attack_time_ms, "decay_time_ms": SampleFeatures.decay_time_ms,
    "sub_weight": SampleFeatures.sub_weight, "is_clipped": SampleFeatures.is_clipped,
    "tempo_bpm": SampleFeatures.tempo_bpm, "bpm_reliable": SampleFeatures.bpm_reliable,
    "onset_rate_hz": SampleFeatures.onset_rate_hz,
    "chroma_concentration": SampleFeatures.chroma_concentration,
    "spectral_flatness_mean": SampleFeatures.spectral_flatness_mean, "rms_mean": SampleFeatures.rms_mean,
    "dc_offset_ratio": SampleFeatures.dc_offset_ratio, "n_events": SampleFeatures.n_events,
    "event_regularity": SampleFeatures.event_regularity, "event_echo": SampleFeatures.event_echo,
    "harmonic_percussive_ratio": SampleFeatures.harmonic_percussive_ratio,
    "own_root_midi": SampleFeatures.own_root_midi, "own_root_at": SampleFeatures.own_root_at,
    "detected_key": SampleFeatures.detected_key, "key_confidence": SampleFeatures.key_confidence,
}
FIELDS = (*_SAMPLE, *LIST_FIELDS, *_SONONYM, *_FEATURES)

# The field sets curation reads.
HOME_FIELDS = ("id", "rel_path", "path", "filename", "categories", "classes", "ableton_tags",
               "harmonicity", "chroma_concentration", "n_events", "duration_s", "file_hash",
               "bpm", "tempo_bpm", "onset_rate_hz", "canonical",
               "acid_bpm", "acid_beats", "own_root_midi")     # routing: compute_homes, fourier why
CANDIDATE_FIELDS = (
    "id", "rel_path", "path", "filename", "file_hash", "file_format", "duration_s", "ableton_tags",
    "sample_rate", "brightness", "noisiness", "harmonicity", "crest_factor", "base_note",
    "base_note_confidence", "bpm", "classes", "peak_db", "categories",
    "attack_time_ms", "decay_time_ms", "sub_weight", "is_clipped", "tempo_bpm", "bpm_reliable",
    "onset_rate_hz", "chroma_concentration", "spectral_flatness_mean", "rms_mean",
    "dc_offset_ratio", "n_events", "event_regularity", "event_echo", "canonical",
    "acid_bpm", "acid_beats", "root_note", "own_root_midi",
)                                                     # selection: a category's candidates

_RAW = "_raw_"              # + classes / categories / tags: the JSON lists fetch() reads


class SampleRow(Protocol):
    """What fetch() returns: a named tuple with one attribute per requested field (None when
    the source has no value), in the order the fields were asked."""
    id: int
    rel_path: str | None
    path: str
    filename: str | None
    classes: list              # e.g. ["OneShot"]
    categories: list           # Sononym's categories ([] for none)
    ableton_tags: list | None  # Live's auto-tags (None when never tagged)


def _live(session) -> bool:
    """Live's tags are in use: as the database and config say, or, with no session, yes."""
    return session is None or ABLETON in active(session).names


def sample_select(*fields: str, session=None) -> Select:
    """A select of these fields over every sample Sononym analysed, in id order; run it with
    fetch(), which follows the providers that database and config use (Live's tags or not)."""
    unknown = [f for f in fields if f not in FIELDS]
    if unknown:
        raise KeyError(f"unknown sample fields: {', '.join(unknown)}")
    cols: list[Any] = []
    raw: dict = {}
    for f in fields:
        if f in _SAMPLE:
            cols.append(_SAMPLE[f].label(f))
        elif f in _FEATURES:
            cols.append(_FEATURES[f].label(f))
        elif f in _SONONYM:
            cols.append(_SONONYM[f].label(f))
        else:                                            # a list: filled in by fetch()
            cols.append(literal(None).label(f))
            if f in ("classes", "sononym_classes", "canonical"):
                raw["classes"] = SononymMeta.classes
            if f in ("categories", "canonical"):
                raw["categories"] = SononymMeta.categories
            if f == "ableton_tags":
                raw["tags"] = Sample.ableton_tags
    cols += [c.label(_RAW + k) for k, c in raw.items()]
    q = (select(*cols).select_from(Sample)
         .join(SononymMeta, SononymMeta.sample_id == Sample.id))
    if any(f in _FEATURES for f in fields):
        q = q.outerjoin(SampleFeatures, SampleFeatures.sample_id == Sample.id)
    if session is not None and missing_marked(session):
        q = q.where(~select(MissingFile.sample_id).where(
            MissingFile.sample_id == Sample.id, MissingFile.path == Sample.path).exists())
    if session is not None:
        other = outside_library(session)
        if other:
            q = q.where(text(f"samples.id NOT IN ({_id_list(other)})"))
    return q.order_by(Sample.id)


def _id_list(ids) -> str:
    return ", ".join(str(int(i)) for i in sorted(ids))


# ---------------------------------------------------------------------------
# Other libraries in the same home
# ---------------------------------------------------------------------------

_OUTSIDE: dict = {}


def outside_library(session) -> frozenset:
    """Ids of the samples under none of the configured library folders: another library
    whose config (`fourier --config`) shares this home's database. Curation, the library
    scale, doctor and `build --dry-run` leave them out. Empty
    (nothing left out) unless the database holds samples under a configured folder and
    others under none: a database whose every sample is under the configured folders is
    read exactly as before, and so is one whose library isn't configured (no `library`).
    When none of its samples is under the configured folders, the library isn't scanned
    yet if one of those folders is on disk (library_unscanned: every sample is another
    library's, all left out); a configured folder that isn't there (an unmounted drive, a
    library that moved, a bare folder name) leaves nothing out, and the build's own checks
    say so.

    A sample is under a folder as places.library_rel reads it (the folder, its real path, a
    bare folder name anywhere in the path), or, failing that, the same folder on disk spelled
    another way (places.library_root_of). Worked out once per database, library and sample
    count in a process."""
    from .. import places
    try:
        roots, names = places.library()
    except Exception:
        return frozenset()
    if not roots and not names:
        return frozenset()
    try:
        total, top = session.execute(text("SELECT COUNT(*), MAX(id) FROM samples")).one()
    except Exception:
        return frozenset()
    if not total:
        return frozenset()
    key = (str(session.get_bind().url), roots, names, total, top)
    if key in _OUTSIDE:
        return _OUTSIDE[key]
    # the folders' spellings as LIKE patterns: any sample one matches is inside (LIKE's
    # wildcards and SQLite's case folding only ever count more samples in); the rest are
    # checked one by one
    pats = []
    for r in roots:
        pats.append(r.rstrip("/") + "/%")
    for _r, real in places._real_roots(roots):
        pats.append(real.rstrip("/") + "/%")
    for n in names:
        pats += [f"%/{n}/%", f"{n}/%"]
    params = {f"p{i}": v for i, v in enumerate(pats)}
    cond = " OR ".join(f"path LIKE :{k}" for k in params) or "1 = 0"
    rows = session.execute(text(f"SELECT id, path FROM samples WHERE NOT ({cond})"), params).all()
    out = frozenset()
    if rows and (len(rows) < total or _roots_on_disk(roots)):
        under: dict = {}

        def inside(path):
            if places.in_library(path):
                return True
            d = os.path.dirname(path or "")
            if d not in under:
                under[d] = places.library_root_of(path) is not None
            return under[d]
        out = frozenset(i for i, p in rows if not inside(p or ""))
        if len(out) >= total and not _roots_on_disk(roots):
            out = frozenset()                 # none inside, and no folder to scan: as before
    _OUTSIDE.clear()
    _OUTSIDE[key] = out
    return out


def _roots_on_disk(roots) -> bool:
    """Whether a configured library folder is on disk (a bare folder name can't be checked)."""
    return any(os.path.isdir(r) for r in roots)


def library_unscanned(session) -> bool:
    """Whether this config's library isn't scanned yet: its folders are on disk, the database
    holds samples, and none of them is under those folders (they're another config's,
    outside_library leaves them all out). The first scan (`fourier tools scan`, or a build)
    reads it."""
    other = outside_library(session)
    if not other:
        return False
    try:
        total = session.execute(text("SELECT COUNT(*) FROM samples")).scalar() or 0
    except Exception:
        return False
    return len(other) >= total


def outside_note(session) -> str | None:
    """The line a build, doctor and `build --dry-run` print when samples of other libraries
    are left out, else None."""
    n = len(outside_library(session))
    if not n:
        return None
    if library_unscanned(session):
        return (f"This config's library isn't scanned yet: the {n:,} sample{'' if n == 1 else 's'} in "
                f"this home's database {'is' if n == 1 else 'are'} another library's (under none of "
                f"this config's library folders), left out; the first scan reads this one")
    return (f"{n:,} sample{'' if n == 1 else 's'} from other libraries left out (in this home's "
            f"database but under none of this config's library folders)")


def usable_count(session) -> int:
    """Samples with a CLAP embedding (the ones a build can place), less the ones marked
    missing and those of other libraries (outside_library): what the library scale
    counts (packs/scale.py)."""
    if session is None:
        return 0
    n = session.execute(text("SELECT COUNT(*) FROM sample_features "
                             "WHERE clap_embedding IS NOT NULL")).scalar() or 0
    other = outside_library(session) if n else ()
    if other:
        n -= session.execute(text(
            f"SELECT COUNT(*) FROM sample_features WHERE clap_embedding IS NOT NULL "
            f"AND sample_id IN ({_id_list(other)})")).scalar() or 0
    if n and missing_marked(session):
        n -= session.execute(text(
            "SELECT COUNT(*) FROM sample_features f JOIN missing_files m ON m.sample_id = f.sample_id "
            "JOIN samples s ON s.id = m.sample_id AND s.path = m.path "
            "WHERE f.clap_embedding IS NOT NULL"
            + (f" AND f.sample_id NOT IN ({_id_list(other)})" if other else ""))).scalar() or 0
    return n


# the samples marked missing at their current path (a reused id never matches)
MISSING_IDS_SQL = ("SELECT mf.sample_id FROM missing_files mf "
                   "JOIN samples sx ON sx.id = mf.sample_id AND sx.path = mf.path")


def not_missing(id_col: str) -> str:
    """SQL: the sample id_col names isn't marked missing (what the analysis steps read: a
    file that isn't there can't be read)."""
    return f"{id_col} NOT IN ({MISSING_IDS_SQL})"


def missing_marked(session) -> bool:
    """Whether any sample is marked missing (missing_files: a file an analysis step couldn't
    read, or an older version's library walk didn't find). Only then does sample_select
    leave those samples out: a database with none marked is queried exactly as before."""
    try:
        return session.execute(text("SELECT 1 FROM missing_files LIMIT 1")).first() is not None
    except Exception:            # a database from before the table (read as it is)
        return False


_ROWTYPES: dict = {}


def _list(v) -> list:
    """A JSON list column as read: its items; no list (NULL) reads as []."""
    return list(v) if isinstance(v, list) else []


def canonical_labels(classes, categories) -> list:
    """Sononym's classes and categories in the canonical vocabulary: each canonical label
    once, ordered by the first place in its list a label mapping to it holds, then by name.
    Unmapped labels are left out."""
    from .vocab import mapping
    m = mapping(SONONYM)
    first: dict = {}
    for kind, labels in (("class", classes), ("category", categories)):
        for rank, raw in enumerate(_list(labels)):
            canon = m.get((kind, raw))
            if canon is not None and rank < first.get(canon, rank + 1):
                first[canon] = rank
    return sorted(first, key=lambda c: (first[c], c))


def fetch(session, query: Select) -> list:
    """Run a sample_select() query: rows as named tuples, list fields filled in."""
    result = session.execute(query)
    keys = list(result.keys())
    raw = result.all()
    want = [k for k in keys if not k.startswith(_RAW)]
    rowtype = _ROWTYPES.setdefault(tuple(want), namedtuple("SampleRow", want))
    lists = [k for k in want if k in LIST_FIELDS]
    if not lists:
        return [rowtype(*r) for r in raw]
    live = _live(session)
    out = []
    for r in raw:
        d = dict(zip(keys, r))
        cls, cats = d.get(_RAW + "classes"), d.get(_RAW + "categories")
        for k in lists:
            if k in ("classes", "sononym_classes"):
                d[k] = _list(cls)
            elif k == "categories":
                d[k] = _list(cats)
            elif k == "canonical":
                d[k] = canonical_labels(cls, cats)
            else:                       # ableton_tags: None when Live is left out or never tagged it
                tags = d.get(_RAW + "tags")
                d[k] = None if tags is None or not live else _list(tags)
        out.append(rowtype(*(d[k] for k in want)))
    return out


def unmapped(session) -> dict:
    """{(kind, raw label): samples} for Sononym's classes and categories with no canonical
    mapping (config/providers/sononym.yaml): the build stops on any, since the taxonomy
    can't see them."""
    from .vocab import KINDS, mapping
    m = mapping(SONONYM)
    out: dict = {}
    for col, kind in KINDS.items():
        for lab, n in session.execute(text(
                f"SELECT j.value, count(*) FROM sononym_meta, json_each(sononym_meta.{col}) j "
                f"GROUP BY j.value")):
            if (kind, lab) not in m:
                out[(kind, lab)] = n
    return out


@lru_cache(maxsize=None)
def _canonical_case(kind: str) -> str:
    """SQL: j.value (a raw Sononym label of this kind) as its canonical label, else NULL."""
    from .vocab import mapping
    q = lambda v: "'" + v.replace("'", "''") + "'"          # noqa: E731
    whens = " ".join(f"WHEN {q(raw)} THEN {q(canon)}"
                     for (k, raw), canon in sorted(mapping(SONONYM).items()) if k == kind)
    return f"CASE j.value {whens} END" if whens else "NULL"


# Filters on the list-valued fields, as text for q.where(text(sql).bindparams(**params)).
# Each returns (sql, params); prefix keeps the bind names of several filters apart.

def like_any(field: str, values, prefix: str, quoted: bool = False, session=None) -> tuple[str, dict]:
    """The sample has a value of this list field matching any of values: a substring
    match ("%Kicks%"), or with quoted=True a whole value ("Kick", not "Kick Bass"). Both
    ignore ASCII case, as SQL's LIKE does. With a session it follows the providers in use
    (Live's tags left out match nothing)."""
    if field not in LIST_FIELDS:
        raise KeyError(field)
    if field == "ableton_tags" and not _live(session):
        return "1 = 0", {}
    params = {f"{prefix}{i}": (v if quoted else f"%{v}%") for i, v in enumerate(values)}

    def exists(col, value_sql="j.value"):
        match = " OR ".join(f"{value_sql} LIKE :{k}" for k in params)
        return f"EXISTS (SELECT 1 FROM json_each({col}) j WHERE {match})"
    if field == "canonical":
        sql = (f"({exists('sononym_meta.classes', _canonical_case('class'))} OR "
               f"{exists('sononym_meta.categories', _canonical_case('category'))})")
    else:
        sql = exists(LIST_FIELDS[field])
    return sql, params
