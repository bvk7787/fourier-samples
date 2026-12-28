"""The kind of sound a file's folders name, and what that says about its category.

A folder that names one kind (Bass, Chords, Percussion) is believed over the file's name, Live's tag and
the ear: listen.py turns a file away from a category its folder rules out, and homes.py first gives it to
the one its folder names, so that a bass the classifiers call a synth is heard as a bass.
"""
from __future__ import annotations

import re

from .. import vendors as _vendors
from ..curate_config import FX_FOLDER_RE, PHRASE_GENRE_RE
from ..rules import drum_named

STAB_MAX_S = 4.0            # a chord longer than this is a pad, and a shorter one a stab


def _w(words):
    return re.compile(rf"(?<![a-z])(?:{words})(?![a-z])", re.I)


# the folders that name one kind of sound, the nearest to the file first
FOLDERS = (
    ("bass drum", _w("bass ?drums?|bd|kicks?")),
    ("percussion", _w("perc(?:s|ussions?)?|congas?|bongos?|cowbells?|shakers?|tamb(?:ourines?)?|timbales?|guiro|cabasa"
                      "|claps?|snares?|rims?|rimshots?|hats?|hi-?hats?|cymbals?|toms?")),
    ("voice", _w("vox|vocals?|voices?|choirs?")),
    ("chord", _w("chords?|stabs?")),
    ("bass", _w("bass(?:es)?|subs?")),
    ("keyboard", _w("pianos?|organs?|clavs?")),
    ("loop", _w("music loops?|loops?|phrases?|melod(?:y|ies)")),
)
SHAKERS = _w("shakers?|shkr|cabasas?|maracas?|tamb(?:ourine|orine)?s?[0-9]*")
# styles that say bass and name no sound
_GENRE = re.compile(PHRASE_GENRE_RE.pattern + r"|(?<![a-z])(?:bass[ -]?(?:house|music)|future[ -]bass)(?![a-z])", re.I)
DRUM_HOMES = {"KICKS", "SNARES", "CLAPS", "HATS", "CYMBALS", "TOMS", "PERC"}
# the kinds of folder whose files a category never takes
NOT_FROM = {
    "SUB": {"bass drum", "percussion"},
    "SYNTH": {"bass", "chord", "percussion", "bass drum", "loop", "voice"},
    "STABS": {"keyboard"},
    "BLIPS": {"bass", "chord", "keyboard", "voice"},
    "FX": {"bass", "chord", "keyboard", "voice"},
    "VOX": {"loop"},
}

_FX = _w("fx.*|risers?|rise|rising|up|down|drops?|impacts?|sweep.*|swell|whoosh|noise|drone|atmos.*|reverse|rev|fall.*"
         "|laser|siren|alarm")


def named_fx(name) -> bool:
    """A name that says effect ("Bass Drop", "Riser 3"): FX takes it whatever its folder."""
    return bool(_FX.search(name))


def _below(rel) -> list[str]:
    """A file's folders, less its vendor's and pack's."""
    top = _vendors.pack_key(rel)
    segs = [s for s in rel.split("/") if s][:-1]
    return segs[len(top.split("/")) if top else 0:]


def _naming(rel) -> tuple[str | None, str]:
    """(the one kind of sound a file's folders name or None, the folder that does, as words)."""
    for seg in reversed(_below(rel)):
        words = _GENRE.sub(" ", re.sub(r"([a-z])([A-Z])", r"\1 \2", seg.replace("_", " ")))
        for kind, rx in FOLDERS:
            if rx.search(words):
                return kind, words
    return None, ""


def is_shaker(name, rel) -> bool:
    """A shaker or tambourine, by its name (as words), or by its folder when its name names no drum."""
    return bool(SHAKERS.search(name)) or (drum_named(name + ".wav") is None and bool(SHAKERS.search(_naming(rel)[1])))


def folder_kind(rel) -> str | None:
    """The one kind of sound a file's folders name, or None. The vendor's and pack's names don't
    count ("Bass Tones Vol 2/Leads" says lead), nor does a style's ("Drum & Bass/Leads")."""
    return _naming(rel)[0]


def named_home(home, rel, name, duration=None) -> str | None:
    """The category a file's folder names, when it rules out the one the votes gave it (home), else
    None. name: the file's, as words. A loop's folder names no category here (homes.py's phrase rule
    has read it), nor does a keyboard's (PIANO reads every file)."""
    kind, folder = _naming(rel)
    if home == "HATS" and kind == "percussion" and drum_named(folder) == "PERC":
        return "PERC"                   # (a shaker only its folder names)
    if named_fx(folder) or (home == "FX" and (named_fx(name) or any(FX_FOLDER_RE.search(s) for s in _below(rel)))):
        return None
    if kind not in NOT_FROM.get(home, ()) and not (kind == "voice" and home in ("SUB", "STABS")):
        return None
    if kind == "chord":
        return "PADS" if (duration or 0) > STAB_MAX_S else "STABS"
    if kind == "percussion":
        got = drum_named(folder)
        return got if got in DRUM_HOMES else "PERC"
    return {"bass": "SUB", "bass drum": "KICKS", "voice": "VOX"}.get(kind or "")
