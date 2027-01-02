"""The rows a category reads.

_fetch_rows queries the library for a category's candidates (its classes, tags, words and
roots), with name tags standing in for Live's tags when Live isn't in use (_with_name_tags).
Filename overrides (NAME_OVERRIDES), the wave and mirror sets of a session, and the queries
that leave out missing files sit here too.
"""
from __future__ import annotations

import os
import re

from sqlalchemy import func, select, text

from ...db.models import Sample
from ..curate_config import (
    WAVE_MAX_DUR, WAVE_MIN_SAMPLES, PHRASE_LOOP_DIR_RE,
    NAME_OVERRIDES, NAME_OVERRIDE_SKIP)
from ...places import library_rel
from ...metadata.providers import live   # Live's tags are in use, or NAME_TAGS stand in
from ...metadata.rows import CANDIDATE_FIELDS, fetch, like_any, sample_select
from .. import packtable, state
from ..rules import as_list, labels_for, is_wave

from ...metadata.names import _note_hits


_WAVE_HASHES = {}


def _wave_hashes(session):
    """file_hash of every wave in the library (cached per session)."""
    if session is None:
        return set()
    key = id(session)
    if key not in _WAVE_HASHES:
        from ..curate_config import WAVE_PATH_WORDS
        like = ["%wavetable%", "%wave table%", "%single cycle%", "%single-cycle%", "%single_cycle%",
                "%singlecycle%"] + [f"%{w.lower()}%" for w in WAVE_PATH_WORDS]   # a superset; is_wave decides
        cond = " OR ".join(f"lower(samples.rel_path) LIKE :w{i}" for i in range(len(like)))
        q = (select(Sample.rel_path, Sample.path, Sample.duration_s, Sample.file_hash)
             .where(Sample.file_hash.isnot(None))
             .where(text(f"({cond})").bindparams(**{f"w{i}": v for i, v in enumerate(like)})))
        q = _not_missing(session, q)
        _WAVE_HASHES.clear()
        _WAVE_HASHES[key] = {h for rel, pth, dur, h in session.execute(q).all()
                             if is_wave(rel or library_rel(pth or ""), dur)}
    return _WAVE_HASHES[key]


_MIRRORS = {}


def _not_missing(session, q):
    """q without the samples marked missing (metadata/rows.py: only when any are marked,
    so a database with none marked is queried as before), and without other
    libraries' samples (rows.outside_library: only when the database holds any)."""
    from ...metadata.rows import _id_list, missing_marked, outside_library
    other = outside_library(session)
    if other:
        q = q.where(text(f"samples.id NOT IN ({_id_list(other)})"))
    if not missing_marked(session):
        return q
    from ...db.models import MissingFile
    return q.where(~select(MissingFile.sample_id).where(
        MissingFile.sample_id == Sample.id, MissingFile.path == Sample.path).exists())


def table_misfits(session) -> list:
    """What's wrong with the packs table beside the library's files, a line each (packtable.misfits)."""
    if not packtable.PACKS:
        return []
    return packtable.misfits(rel or library_rel(path or "") for rel, path in
                             session.execute(_not_missing(session, select(Sample.rel_path, Sample.path))))


def _mirror_dups(session):
    """Paths under a mirror folder (packtable: one of copies) whose bytes also
    live outside the mirrors: copies, left out of curation. Cached per session."""
    if session is None:
        return set()
    key = id(session)
    if key not in _MIRRORS:
        rows = session.execute(_not_missing(session, select(Sample.rel_path, Sample.path, Sample.file_hash)
                                            .where(Sample.file_hash.isnot(None)))).all()
        mir, outside = [], set()
        for rel, pth, h in rows:
            rel = rel or library_rel(pth or "")
            if packtable.top_is(rel, "copies"):
                mir.append((pth, h))
            else:
                outside.add(h)
        _MIRRORS.clear()
        _MIRRORS[key] = {pth for pth, h in mir if h in outside}
    return _MIRRORS[key]


def _roots_sql() -> str:
    """SQL: the sample sits under one of the instrument collections' top folders
    (packtable); false when there are none."""
    if not _roots_params():
        return "(1 = 0)"
    return "(" + " OR ".join(f"samples.rel_path LIKE :iroot{i}" for i in range(len(_roots_params()))) + ")"


def _roots_params() -> dict:
    return {f"iroot{i}": f"{root}/%" for i, root in enumerate(packtable.folders("instruments"))}


def _row_select(session=None):
    return sample_select(*CANDIDATE_FIELDS, session=session)


def _words_text(text) -> str:
    """Lowercase words, separators and camelCase split, padded: " drum loop 01 "."""
    t = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text or "")
    return " " + " ".join(re.findall(r"[a-z0-9]+", t.lower())) + " "


def _has_word(text, word) -> bool:
    """`word` (or its plural) as whole words of `text` (a _words_text)."""
    w = _words_text(word).strip()
    return bool(w) and re.search(r"(?<= )" + re.escape(w) + r"(?:e?s)?(?= )", text) is not None


# a folder of drums or hits: it speaks before an instrument named by the folder above it
_DRUM_FOLDER_RE = re.compile(
    r"(?<![a-z])(?:drums?|drum ?kits?|kits?|perc(?:ussion|s)?|hits?|kicks?|snares?|claps?|hats?|hi-?hats?"
    r"|cymbals?|toms?|rides?|crash(?:es)?|shakers?|fills?)(?![a-z])", re.I)
# bowed strings take their tags from the file's name and folder as they always have; the
# other acoustic instruments' tags follow _name_tags' stricter rules
_BOWED_NAME_TAGS = frozenset({"Violin", "Viola", "Cello", "Double Bass", "String Ensemble"})
# words that name played notes (a phrase) in a file's name or any of its folders, and the
# folders of phrases or loops (PHRASE_LOOP_DIR_RE, "Line"): never one ringing note of an
# instrument, however few events the audio finds
_PHRASE_WORD_RE = re.compile(
    r"(?<![a-z])(?:phrases?|riffs?|licks?|arps?|arpeggios?|arpeggiated|gliss|glissand[oi]s?|melod(?:y|ies)"
    r"|runs?|fills?)(?![a-z])", re.I)
_LINE_FOLDER_RE = re.compile(r"(?<![a-z])lines?(?![a-z])", re.I)


def _phrase_named(rel) -> bool:
    """Whether a path says its file is a phrase: a phrase word in its name or a folder, or a
    folder of phrases, loops or lines."""
    segs = [p for p in (rel or "").split("/") if p]
    if not segs:
        return False
    return bool(_PHRASE_WORD_RE.search(os.path.splitext(segs[-1])[0])) or any(
        _PHRASE_WORD_RE.search(f) or PHRASE_LOOP_DIR_RE.search(f) or _LINE_FOLDER_RE.search(f)
        for f in segs[:-1])


def _name_tags(rel, loop=False) -> list:
    """The Live tags a path's words stand in for (NAME_TAGS), for a build without Live: whole
    words of the file's name or its folder (names.shape_scope; a "WAV" folder hands over to
    the one above), not of the vendor's or pack's name. A file whose own name names a drum
    hit ("Kick 01") takes no tag from its folder ("Breaks"). A loop (`loop`: the classifier
    says so) whose own name or folder has a loop word (names.shape_labels: "Loops/Loop 05")
    may take a loop tag (a NAME_TAGS key naming a loop, "Drum Loop") from the folders above
    too: a pack's name can say what kind of loop its loops are, never that a file is a loop,
    and a loop by its audio alone (a riser with onsets) takes nothing from it.
    An acoustic instrument's tag (ACOUSTIC_ABLETON_TAGS; bowed strings keep the rules above)
    goes to a one-shot only (a loop by its audio alone whose name states its note and whose
    path has no loop or phrase word (_phrase_named) or tempo is a ringing note, a one-shot
    here), never to a file whose name or folder says synth or keys (ACOUSTIC_NAME_EXCLUDE: a
    patch named for what it imitates), and never from a vendor's or pack's folder
    (the first two). A one-shot whose own name and folder name no sound
    (names.near_labels) and no drums or hits may take one from the folder just above its own
    ("Tenor Saxophone/Vibrato/Note C3.wav"): the file's own words speak first."""
    from ...metadata.names import drum_hit_named, near_labels, path_bpm, shape_labels, shape_scope
    from ..curate_config import ACOUSTIC_ABLETON_TAGS, ACOUSTIC_NAME_EXCLUDE, NAME_TAGS
    name, folder = shape_scope(rel)
    stem = os.path.splitext(name)[0]
    drum_hit = drum_hit_named(name)
    own = _words_text(stem)
    near = own + _words_text(folder) if folder and not drum_hit else own
    folders = [p for p in (rel or "").split("/") if p][:-1]
    above = folders[:folders.index(folder)] if folder in folders else []
    inst = {t for t in ACOUSTIC_ABLETON_TAGS if t not in _BOWED_NAME_TAGS}
    synth = bool(ACOUSTIC_NAME_EXCLUDE.search(f"{stem} {folder}"))
    mine = own if len(above) < 2 else near           # (a pack's folder names no instrument)
    a_loop = loop and ("class.loop" in shape_labels(rel) or path_bpm(rel) is not None
                       or not _note_hits(stem.replace("_", " ")) or _phrase_named(rel))
    tags = [t for t, words in NAME_TAGS.items()
            if any(_has_word(mine if t in inst else near, w) for w in words)
            and not (t in inst and (synth or a_loop))]
    if loop and not drum_hit and "class.loop" in shape_labels(rel):
        far = _words_text(" ".join(above))
        tags += [t for t, words in NAME_TAGS.items() if t not in tags and "loop" in t.lower()
                 and any(_has_word(far, w) for w in words)]
    elif not a_loop and not drum_hit and not synth and not tags and len(above) > 2 \
            and not near_labels(rel) and not any(_DRUM_FOLDER_RE.search(f) for f in (folder, above[-1])):
        up = _words_text(above[-1])
        tags += [t for t, words in NAME_TAGS.items() if t in inst and any(_has_word(up, w) for w in words)]
    return tags


def _with_name_tags(session, rows):
    """Without Live, each row's ableton_tags are the ones its path stands in for (a loop by
    the classifier's shape may take a loop tag from its pack's name, _name_tags)."""
    if live(session):
        return rows
    return [r._replace(ableton_tags=_name_tags(r.rel_path or r.path, _row_is_loop(r))) for r in rows]


def _row_is_loop(r) -> bool:
    classes = as_list(getattr(r, "classes", None))
    return any("Loop" in c for c in classes) and not any("OneShot" in c for c in classes)


def _name_tag_sql(tags, prefix):
    """(sql, params): the path has a word standing in for one of these tags (NAME_TAGS)."""
    from ..curate_config import NAME_TAGS
    words = sorted({w for t in tags for w in NAME_TAGS.get(t, ())})
    if not words:
        return "1 = 0", {}
    params = {f"{prefix}{i}": f"%{w}%" for i, w in enumerate(words)}
    return "(" + " OR ".join(f"lower(samples.rel_path) LIKE :{k}" for k in params) + ")", params


def _fetch_rows(session, cfg, category=None):
    """Return sample rows (metadata/rows.py, CANDIDATE_FIELDS) that are candidates
    for this category from EITHER classifier: Sononym (class + category) OR an
    Ableton auto-tag mapped to this category. Ordered by id for determinism.
    Without Live, path words stand in for the tags a category needs (NAME_TAGS)."""
    return _with_name_tags(session, _fetch_rows_raw(session, cfg, category))


def _fetch_rows_raw(session, cfg, category=None):
    q = _row_select(session)
    q0 = q
    params, where = {}, []
    kind = cfg["kind"]
    from ..curate_config import ABLETON_TAGS_BY_CATEGORY
    if cfg.get("claims"):
        where.append("(1 = 0)")         # (it takes what routing gives it, and 4s: category._select_pool)
    elif kind in ("oneshot", "loop"):
        son, sp = like_any("canonical", ["class.oneshot" if kind == "oneshot" else "class.loop"],
                           "cls", quoted=True, session=session)
        params.update(sp)
        cats = labels_for(cfg)
        if cats:
            cc, cp = like_any("canonical", cats, "c", quoted=True, session=session)
            params.update(cp)
            son = f"({son} AND ({cc}))"
        tags = ABLETON_TAGS_BY_CATEGORY.get(category, []) if category else []
        if tags:
            tc, tp = like_any("ableton_tags", tags, "t", quoted=True, session=session)
            params.update(tp)
            where.append(f"({son} OR ({tc}))")
        else:
            where.append(f"({son})")
    elif kind == "gated":
        cc, cp = like_any("canonical", labels_for(cfg), "g", quoted=True, session=session)
        params.update(cp)
        where.append(f"({cc})")
    if where:
        q = q.where(text(" AND ".join(where)).bindparams(**params))
    if kind == "instrument":
        if cfg.get("clap_source") and cfg.get("pool_labels"):
            # broaden beyond the instrument packs: single-note keys from anywhere
            # in the library (a OneShot in a keys category) OR any Ableton sample;
            # _select_records then CLAP-gates to this instrument + guards single-note.
            cc, pp = like_any("canonical", list(cfg["pool_labels"]), "p", quoted=True, session=session)
            os_sql, os_p = like_any("canonical", ["class.oneshot"], "os", quoted=True, session=session)
            pp.update(os_p)
            # ...and named organs from anywhere (they home in PIANO)
            q = q.where(text(
                "((" + os_sql + " AND (" + cc + ")) "
                "OR " + _roots_sql() + " "
                "OR lower(samples.filename) LIKE '%organ%' OR lower(samples.filename) LIKE '%hammond%' "
                "OR lower(samples.filename) LIKE '%drawbar%' OR lower(samples.filename) LIKE '%farfisa%')"
            ).bindparams(**_roots_params(), **pp))
        elif cfg.get("ableton_any"):
            # pack files OR anything the given Ableton instrument tags cover (pulls
            # acoustic strings/winds/brass/guitar from the whole library, not one pack)
            tc, ap = like_any("ableton_tags", cfg["ableton_any"], "a", quoted=True, session=session)
            if not live(session):            # path words stand in for the instrument tags
                tc, ap = _name_tag_sql(cfg["ableton_any"], "a")
            if cfg.get("name_any"):
                # plus plucked strings named in the filename (checked exactly in Python)
                subs = ["guitar", "zither", "lyre", "harp", "banjo", "sitar", "koto", "mandolin",
                        "ukulele", "cigar", "bouzouki", "oud", "balalaika", "dulcimer", "lute",
                        # tuned percussion
                        "xylo", "marimba", "vibraphone", "vibes", "glock", "kalimba",
                        "thumb piano", "mbira", "music box", "toy piano", "steel drum", "steel pan",
                        "steelpan", "celest", "gamelan", "chime", "tubular", "church bell",
                        "hand bell", "handbell", "singing bowl", "tibetan", "bell tree", "handpan",
                        # named winds / brass (reserved for ACOUSTIC by is_wind_named, so
                        # the prefilter must fetch them, or they'd be left out of every
                        # category)
                        "flute", "clarinet", "oboe", "bassoon", "sax", "recorder", "harmonica",
                        "accordion", "melodica", "ocarina", "trumpet", "trombone", "tuba", "horn",
                        "brass", "woodwind", "kazoo", "pan pipe", "panpipe"]
                tc += " OR " + " OR ".join(f"lower(samples.filename) LIKE :n{i}" for i in range(len(subs)))
                ap.update({f"n{i}": f"%{w}%" for i, w in enumerate(subs)})
            # (and the orchestra folders, reserved for ACOUSTIC by path)
            roots = packtable.folders("strings", "brass", "woodwinds")
            ap.update({f"orch{i}": f"{p}/%" for i, p in enumerate(roots)})
            orch = "".join(f"OR samples.rel_path LIKE :orch{i} " for i in range(len(roots)))
            q = q.where(text("(" + _roots_sql() + " " + orch + "OR " + tc + ")").bindparams(
                **_roots_params(), **ap))
        else:
            q = q.where(text(_roots_sql()).bindparams(**_roots_params()))
    if kind == "waves":
        from ..curate_config import WAVE_PATH_WORDS
        pats = ["%wavetable%", "%wave table%", "%cycle%"] + [f"%{w.lower()}%" for w in WAVE_PATH_WORDS]
        cc = " OR ".join(f"lower(samples.rel_path) LIKE :w{i}" for i in range(len(pats)))
        q = q.where(text(f"({cc})").bindparams(**{f"w{i}": p for i, p in enumerate(pats)}))
        q = q.where(Sample.duration_s <= WAVE_MAX_DUR)
        # a cycle too short to play as a tone (a high sine can be a few dozen samples)
        q = q.where(Sample.duration_s * func.coalesce(Sample.sample_rate, 44100) >= WAVE_MIN_SAMPLES - 0.5)
    rows = fetch(session, q)
    _ov_subs = _override_subs_for(category)
    if _ov_subs:
        _oc = " OR ".join(f"lower(samples.filename) LIKE :o{i}" for i in range(len(_ov_subs)))
        _op = {f"o{i}": f"%{sub}%" for i, sub in enumerate(_ov_subs)}
        _have = {r.id for r in rows}
        for _rr in fetch(session, q0.where(text(_oc).bindparams(**_op))):
            if _rr.id not in _have:
                rows.append(_rr)
                _have.add(_rr.id)
    # files rated 4 here, or moved here from elsewhere (ratings.pinned), and those you said are filed right
    # here: whatever the classifier says (a build with other providers may not offer them)
    from ..ratings import filed
    _mv = sorted({p for of in (state.pins(), filed()) for p, t in of.items() if t == category})
    if _mv:
        _have = {r.id for r in rows}
        for i in range(0, len(_mv), 900):
            for _rr in fetch(session, q0.where(Sample.path.in_(_mv[i:i + 900]))):
                if _rr.id not in _have:
                    rows.append(_rr)
                    _have.add(_rr.id)
    return _sort_rows(rows)


def _sort_rows(rows):
    # WAV first so a wav twin wins over its aif/mp3 sibling in content-dedup; id for stable order
    return sorted(rows, key=lambda r: (
        0 if (r.filename or "").lower().endswith(".wav")
        else (1 if (r.filename or "").lower().endswith((".aif", ".aiff")) else 2), r.id))


def _fetch_rows_by_id(session, ids):
    """Candidate rows (same columns as _fetch_rows) for the given sample ids."""
    out = []
    ids = list(ids)
    for i in range(0, len(ids), 900):
        out += fetch(session, _row_select(session).where(Sample.id.in_(ids[i:i + 900])))
    return _with_name_tags(session, out)


_NAME_OVERRIDES = [
    (tuple(s.lower() for s in ((subs,) if isinstance(subs, str) else subs)), cat)
    for subs, cat in NAME_OVERRIDES
]
_NAME_OVERRIDE_SKIP = tuple(x.lower() for x in NAME_OVERRIDE_SKIP)


def _name_override_rule(name):
    """(rule index, category) for a filename hitting a NAME_OVERRIDES rule, else
    (None, None). A 'Synth <x>' keeps its synth home."""
    if not name:
        return None, None
    nl = name.lower()
    if any(sk in nl for sk in _NAME_OVERRIDE_SKIP):
        return None, None
    for i, (subs, cat) in enumerate(_NAME_OVERRIDES):
        if any(s in nl for s in subs):
            return i, cat
    return None, None


def _override_subs_for(category):
    """Filename substrings whose override target is this category (fetch pull)."""
    if not category:
        return []
    return [s for subs, cat in _NAME_OVERRIDES if cat == category for s in subs]
