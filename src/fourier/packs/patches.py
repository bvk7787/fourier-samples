"""What counts as one patch: the files that are one instrument played at other keys, chords, takes
or settings. Curation takes a melodic category patch by patch (curate/listen.py), so that a synth
sampled at 60 keys gets one place and not sixty chances.

identity.py says what is the same *recording* or multisample set inside a folder, and never merges
two sounds a musician would tell apart. This is looser on purpose: it reads the whole pool's names
at once, across a pack's folders, and it only ever decides which file speaks for a patch.

A number is dropped only when the name also gives a note ("Zorbl C3 02"): "Stab 04" and "Stab 05"
are two sounds, "Stab C3" and "Stab D3" are one.
"""
from __future__ import annotations

import os
import re
from collections import defaultdict

from ..places import library_rel
from .curate_config import PATCH_NAMING

# a velocity or a dynamic, as a name's token (identity.py reads both from here)
DYNAMIC = r"ppp|pp|p|mp|mf|f|ff|fff"
VELOCITY = rf"(?:v|vel|velocity|layer)[0-9]{{1,3}}|{DYNAMIC}"
RUN = " (run)"         # what ends the name of a patch that is one numbered run
RUN_MIN = 24            # a numbered run this long under one name is one source (a wavetable's frames)
ORGAN_RUN_MIN = 12      # ...and of an organ's, which are its notes ("Church Organ 01" to "37")
KEYS_MIN = 3            # a closing number is a key when a name has this many of them...
KEYS_FROM = (20, 108)   # ...all in this range (takes start at 1)
TAG_MIN_FILES, TAG_SHARE, TAG_UNIQUE = 30, 0.4, 0.6     # a pack that ends its names with random tags

_NOTE = re.compile(r"(?:(?<![A-Za-z0-9#])|(?<=[a-z)])(?=[A-G]))([A-Ga-g])(#|b|s|sharp|flat)?(-?[0-9])"
                   r"(?=$|[^0-9A-Za-z])")
_CHORD = re.compile(r"(?<![A-Za-z#])[A-G](?:#|b)?(?:maj|min|major|minor|m|M|sus|dim|aug|add)?[0-9]{0,2}"
                    r"(?:sus[0-9]?|add[0-9]+|b[0-9]+)?(?![A-Za-z0-9#])")
_LEAD = re.compile(r"^(1?[0-9]{2})(?=[ A-Za-z])")               # "60 Qzv Lead C3": the key's number first
_AFTER = re.compile(r"([A-G](?:#|b)?-?[0-9])[ -][A-Za-z0-9]{4}$")   # a random tag after the note
_TAG = re.compile(r"(?<=[ -])[A-Za-z0-9]{4}$")
_CLOSING = re.compile(r"^(.*?)[ -]*(?<![0-9])0?([0-9]{2,3})$")
_KEY_VEL = re.compile(r"^(.*)-([0-9]{2,3})-127$")               # "Qzv-60-127": key, velocity
_TAKES = re.compile(rf"(?<![A-Za-z0-9])(?:[0-9]{{1,4}}|t[0-9]|rr[0-9]{{1,2}}|{VELOCITY})(?![A-Za-z0-9])", re.I)
_FIRST = re.compile(rf"^[ -]*(?:{DYNAMIC})(?![A-Za-z0-9])", re.I)      # ...but the first word is the name's ("MP Lead C3")
_TAKE = re.compile(r"(?<![A-Za-z0-9])(?:t[0-9]|rr[0-9])(?![A-Za-z0-9])")
_HEX = re.compile(r"(?<=[ _])([A-Ga-g]#?)([0-9])([0-7][0-9a-f])0000$", re.I)      # "Qzv_c37f0000": the key, the velocity in hex
_NAMING = [(re.compile(rx, re.I), kind) for rx, kind in PATCH_NAMING]
_STEP = dict(c=0, d=2, e=4, f=5, g=7, a=9, b=11)
_SHARP = {"#": 1, "s": 1, "sharp": 1, "b": -1, "flat": -1}


def stem(path) -> str:
    """The file's name, underscores as spaces, less a random tag after its note."""
    f = os.path.splitext(os.path.basename(path or ""))[0].replace("_", " ")
    return _AFTER.sub(r"\1", _HEX.sub(lambda m: f"{m[1]}{m[2]} v{int(m[3], 16)}", f))


def note(path) -> int | None:
    """The key a name states (MIDI, C3 = 60), or None. A leading number wins where it agrees
    with the note ("48 Qzv C3" was played at 48, whatever octave its maker counts from)."""
    f = stem(path)
    got = list(_NOTE.finditer(f))
    if not got:
        return None
    m, lead = got[-1], _LEAD.match(f)
    n = (int(m[3]) + 2) * 12 + _STEP[m[1].lower()] + _SHARP.get(m[2], 0)
    return int(lead[1]) if lead and abs(int(lead[1]) - n) % 12 == 0 else n


def _pack(path) -> str:
    return "/".join(path.split("/")[:2])


def _tagged(paths) -> set:
    """The packs that end their names with a random four-character tag: many names have one
    and hardly any repeats."""
    by = defaultdict(list)
    for p in paths:
        by[_pack(p)].append(p)
    out = set()
    for pack, ps in by.items():
        tags = [m[0] for m in (_TAG.search(stem(p)) for p in ps) if m]
        if len(ps) > TAG_MIN_FILES and len(tags) > TAG_SHARE * len(ps) and len(set(tags)) > TAG_UNIQUE * len(tags):
            out.add(pack)
    return out


def _name(path, tagged) -> str:
    """The patch's name: the file's less its note, chord, take and tag."""
    f = stem(path)
    if _pack(path) in tagged:
        f = _TAG.sub("", f).strip(" -")
    g = _NOTE.sub(" ", f)
    keyed = g != f
    if keyed:
        g = _LEAD.sub(" ", g)
    c = _CHORD.sub(" ", g)
    keyed = keyed or c != g
    g = c if c.strip(" -0123456789()") else g
    first = m[0] if keyed and (m := _FIRST.match(g)) else ""
    g = first + (_TAKES if keyed else _TAKE).sub(" ", g[len(first):])
    return " ".join(re.split(r"[ ()\[\]-]+", g)).strip().lower() or stem(path).lower()


_NAMED_CHORD = re.compile(r"(?<![A-Za-z#])[A-G](?:#|b)?(?:maj|min|major|minor|m|sus|dim|aug|add)[0-9]{0,2}(?![A-Za-z])")


def keyed(path, got) -> bool:
    """Whether a name states the key or the chord it was played at, so that the others of its patch are
    the same sound (got: its entry in table()). A lone letter doesn't ("Kit C 04"). A rule may say so too."""
    return _ruled(path) == "one" or got[1] is not None or bool(_NAMED_CHORD.search(stem(path)))


def _ruled(path) -> str | None:
    """What a library's rule says of the numbers and chords in a pack's names (PATCH_NAMING), or None."""
    return next((kind for rx, kind in _NAMING if kind != "versions" and rx.search(path)), None)


def own_sounds(path) -> bool:
    """Whether a library's rule says every file of a pack is its own sound ("each"). path: a source's."""
    return bool(_NAMING) and _ruled(library_rel(path)) == "each"


def one_version(path) -> bool:
    """Whether a library's rule says a pack's raw and processed versions of a hit are one sound (PATCH_NAMING's
    "versions"), however far the processing moved it."""
    return any(kind == "versions" and rx.search(path) for rx, kind in _NAMING)


def _by_rule(path, kind, tagged) -> str:
    """The patch's name under a rule: "one", a closing number is a take of one sound; "each", every file is a
    sound of its own; "chords", a chord of another kind is one."""
    if kind == "each":
        return stem(path).lower()
    name = _name(path, tagged)
    if kind == "one":
        return re.sub(r"[ -]*[0-9]+(?: (?:mono|stereo))?$", "", name) or name
    m = _NAMED_CHORD.search(stem(path))
    return name + (" " + re.sub(r"^[A-G](?:#|b)?", "", m[0]).lower() if m else "")


def table(paths, runs=False, organs=None) -> dict:
    """{path: (patch, key or None)} for library-relative paths, read together. runs: a long numbered
    run or a grid of settings under one name is one patch too (not for chords, which differ).
    organs: a regex on the names whose shorter runs are one patch as well."""
    paths = sorted(set(paths))
    tagged, closing, out = _tagged(paths), defaultdict(list), {}
    ruled = {p: kind for p in paths if (kind := _ruled(p))}
    for p in paths:
        m = _CLOSING.match(stem(p)) if note(p) is None and p not in ruled else None
        if m and m[1].strip():
            closing[os.path.dirname(p), m[1].strip().lower()].append((int(m[2]), p))
    keys = {p: (f"{_pack(p)} :: {name}", n) for (_, name), got in closing.items()
            if len({n for n, _ in got}) >= KEYS_MIN and min(got)[0] >= KEYS_FROM[0] and max(got)[0] <= KEYS_FROM[1]
            for n, p in got}
    for p in paths:
        m = _KEY_VEL.match(stem(p)) if ruled.get(p) != "each" else None
        out[p] = (f"{_pack(p)} :: {m[1].strip().lower()}", int(m[2])) if m else \
            keys.get(p) or (f"{_pack(p)} :: {_by_rule(p, ruled[p], tagged) if p in ruled else _name(p, tagged)}", note(p))
    if runs or organs:
        run = defaultdict(list)
        for p in paths:
            if out[p][1] is None and p not in ruled:
                run[_pack(p), re.sub("[0-9]+", "#", stem(p).lower())].append(p)
        for (pack, name), ps in run.items():
            if "#" in name and ((runs and len(ps) >= RUN_MIN)
                                or (organs and len(ps) >= ORGAN_RUN_MIN and organs.search(name))):
                out.update({p: (f"{pack} :: {name}{RUN}", None) for p in ps})
    return out
