"""MPC drum programs (.xpm) in an acoustic kit pack (sets.KIT_ACOUSTIC_PACKS): a pack's kit as
one of its programs plays it, with the recorded takes of its snare and closed hat.

A program is XML. Each pad is an `<Instrument number="N">` with up to 4 layers, each naming
its sample (`<SampleName>`, no folder or extension), and a `<ZonePlay>` (1 velocity, 0
cycle, 2 random on the MPC; recorded, not used: the layer names decide). A layer is the
audio file of that name (case aside; .wav, .aif or .aiff) in the program's folder or below
it, the shallowest one; a name two files share at that depth, or none has, is skipped.

The program is the user's file, so it's read with regular expressions, never parsed as XML
(no entity is ever expanded), and what can't be read is skipped: a layer, a pad, the file.

A pad's hit and takes (hit_and_takes): its layers grouped by the dynamic their names end on
(DYNAMICS, a number after it allowed: "mf2"; names without one are one group, "T94", "T89");
the hit is the first layer of the largest group (on a tie, mf, then the loudest), and its
takes are the rest of that group, KIT_TAKES - 1 at most. A pad of one layer per dynamic has
no takes, so a random cue set never jumps from pp to ff.

A pack's kit (pack_kit): of its programs that hold a pad for each KIT_REQUIRED role (a pad's
role by its hit's name, sets.ROLE_NAME), the one with the most takes on its snare and closed
hat (ties: path order). Each role takes the pad with the most takes, then the lowest number
(two toms, two percs). Curation pins its hits and their takes (curate/gate.py), and 00_KITS
is built from them (sets.py).
"""
from __future__ import annotations

import os
import re
import stat
import unicodedata
from dataclasses import dataclass, field

from .sets import KIT_PER_ROLE, KIT_REQUIRED, KIT_ROLES, KIT_TAKES, ROLE_NAME

AUDIO_EXTS = (".wav", ".aif", ".aiff")
PROGRAM_EXT = ".xpm"
PROGRAM_MAX_BYTES = 4 * 1024 * 1024      # a larger file isn't a drum program
TAKE_ROLES = ("snare", "hat_closed")     # the hits whose takes a kit carries (a Squid snare
#                                          or hat channel plays them, packs/squid.py)
# a dynamic as a name's token, loudness order; "soft", "med" and "hard" sit with pp, mf, ff
DYNAMICS = {"ppp": 1, "pp": 2, "soft": 2, "p": 3, "mp": 4, "mf": 5, "med": 5, "f": 6,
            "ff": 7, "hard": 7, "fff": 8}
_DYN_TOKEN = re.compile(r"^(" + "|".join(sorted(DYNAMICS, key=len, reverse=True)) + r")\d*$", re.I)
_NUMBER = re.compile(r"\bnumber\s*=\s*\"(\d+)\"")
_SAMPLE = re.compile(r"<SampleName>([^<]{0,1024})</SampleName>")
_ZONE_PLAY = re.compile(r"<ZonePlay>\s*(\d+)\s*</ZonePlay>")
_INACTIVE = re.compile(r"<Active>\s*false\s*</Active>", re.I)
_REFS = {"amp": "&", "lt": "<", "gt": ">", "quot": '"', "apos": "'"}
_REF = re.compile(r"&(#x[0-9a-fA-F]{1,6}|#\d{1,7}|amp|lt|gt|quot|apos);")


def path_key(path: str) -> str:
    """A path as two writings of it compare: NFC-normalized."""
    return unicodedata.normalize("NFC", path or "")


def _unescape(s: str) -> str:
    """XML's five named references and numeric ones; any other `&name;` stays as it is."""
    def one(m):
        r = m.group(1)
        if r[0] != "#":
            return _REFS[r]
        n = int(r[2:], 16) if r[1] in "xX" else int(r[1:])
        return chr(n) if 0 < n < 0x110000 else m.group(0)
    return _REF.sub(one, s)


def _elements(text: str, tag: str) -> list[tuple[str, str]]:
    """(attributes, body) of each <tag ...>...</tag> in text, in order; one whose close doesn't
    come before the next one opens is skipped. Each pattern is matched once over the text, so
    a file of unclosed tags costs no more to read than a whole one."""
    opens = [(m.start(), m.end(), m.group(1))
             for m in re.finditer(rf"<{tag}\b([^<>]{{0,256}})>", text)]
    closes = [m.start() for m in re.finditer(rf"</{tag}\s*>", text)]
    out, j = [], 0
    for k, (_s, end, attrs) in enumerate(opens):
        while j < len(closes) and closes[j] < end:
            j += 1
        nxt = opens[k + 1][0] if k + 1 < len(opens) else len(text)
        if j < len(closes) and closes[j] < nxt:
            out.append((attrs, text[end:closes[j]]))
    return out


def parse_program(text: str) -> list[tuple[int, list[str], int | None]]:
    """(pad number, its layers' sample names in order, its ZonePlay or None) for each pad that
    names a sample, in the file's order."""
    out = []
    for attrs, body in _elements(text or "", "Instrument"):
        num = _NUMBER.search(attrs)
        if not num:
            continue
        layers = [b for _a, b in _elements(body, "Layer")]
        if layers:
            layers = [b for b in layers if not _INACTIVE.search(b)]
            names = [s.group(1) for b in layers if (s := _SAMPLE.search(b))]
        else:
            names = _SAMPLE.findall(body)
        names = [n for n in (_unescape(x).strip() for x in names) if n]
        zp = _ZONE_PLAY.search(body)
        if names:
            out.append((int(num.group(1)), names, int(zp.group(1)) if zp else None))
    return out


def read_text(path: str) -> str | None:
    """A program file's text, or None when it can't be read: not a regular file (a FIFO or a
    device would block or never end), or over PROGRAM_MAX_BYTES."""
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            return None
        with open(path, "rb") as f:
            raw = f.read(PROGRAM_MAX_BYTES + 1)
    except OSError:
        return None
    if len(raw) > PROGRAM_MAX_BYTES:
        return None
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8-sig", errors="replace")


def _visible(name: str) -> bool:
    return not name.startswith(".")


def audio_index(folder: str) -> dict[str, str]:
    """{casefolded stem: path} of the audio files in folder and below it: the shallowest of
    each stem, and none for a stem two files share at that depth."""
    best: dict[str, tuple[int, list[str]]] = {}
    for dirpath, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if _visible(d))
        depth = os.path.relpath(dirpath, folder).count(os.sep) + (dirpath != folder)
        for f in sorted(files):
            stem, ext = os.path.splitext(f)
            if not _visible(f) or ext.lower() not in AUDIO_EXTS:
                continue
            k = unicodedata.normalize("NFC", stem).casefold()
            d, ps = best.get(k, (depth + 1, []))
            if depth < d:
                best[k] = (depth, [os.path.join(dirpath, f)])
            elif depth == d:
                ps.append(os.path.join(dirpath, f))
    return {k: ps[0] for k, (_d, ps) in best.items() if len(ps) == 1}


def dynamic(path: str) -> str | None:
    """The dynamic a sample's name ends on (its last DYNAMICS token), or None."""
    stem = os.path.splitext(os.path.basename(path))[0]
    for t in reversed(re.split(r"[^A-Za-z0-9]+", stem)):
        m = _DYN_TOKEN.match(t)
        if m:
            return m.group(1).lower()
    return None


def hit_and_takes(layers: list[str]) -> tuple[str | None, list[str]]:
    """A pad's hit and its takes (the module docstring)."""
    groups: dict[str | None, list[str]] = {}
    for p in dict.fromkeys(layers):
        groups.setdefault(dynamic(p), []).append(p)
    if not groups:
        return None, []
    order = list(groups)
    k = min(order, key=lambda g: (-len(groups[g]), DYNAMICS.get(g or "") != 5,
                                  -DYNAMICS.get(g or "", 0), order.index(g)))
    return groups[k][0], groups[k][1:KIT_TAKES]


def role_of(path: str) -> str | None:
    """The kit role a sample's name says (sets.ROLE_NAME, in KIT_ROLES order), or None."""
    name = os.path.splitext(os.path.basename(path))[0].replace("_", " ")
    for r in KIT_ROLES:
        want, avoid = ROLE_NAME.get(r, (None, None))
        if (want is None or want.search(name)) and not (avoid and avoid.search(name)):
            return r
    return None


@dataclass
class Pad:
    number: int
    layers: list[str]                 # audio paths, layer order
    zone_play: int | None = None
    hit: str | None = None
    takes: list[str] = field(default_factory=list)


def read_pads(path: str, index: dict[str, str] | None = None) -> list[Pad]:
    """A program's pads with at least one layer found (index: audio_index of its folder)."""
    text = read_text(path)
    if text is None:
        return []
    if index is None:
        index = audio_index(os.path.dirname(path))
    pads = []
    for num, names, zp in parse_program(text):
        layers = [index[k] for n in names
                  if (k := unicodedata.normalize("NFC", n).casefold()) in index]
        if layers:
            hit, takes = hit_and_takes(layers)
            pads.append(Pad(num, layers, zp, hit, takes))
    return pads


@dataclass
class ProgramKit:
    """A pack's kit as a program plays it: role -> hit paths, and hit -> its take paths."""
    program: str                      # the .xpm's path
    rel: str                          # ...under its pack folder
    hits: dict[str, list[str]] = field(default_factory=dict)
    takes: dict[str, list[str]] = field(default_factory=dict)

    def score(self) -> int:
        return sum(len(self.takes.get(h, ())) for r in TAKE_ROLES for h in self.hits.get(r, ()))

    def hit_roles(self) -> dict[str, str]:
        """{hit's path key: its role in the program}."""
        return {path_key(h): r for r, hs in self.hits.items() for h in hs}

    def take_of(self) -> dict[str, str]:
        """{take's path key: its hit's path} (program_kit gives a file to one hit at most)."""
        return {path_key(t): h for h, ts in self.takes.items() for t in ts}


def program_kit(path: str, rel: str, index: dict[str, str] | None = None) -> ProgramKit | None:
    """The kit a program makes, or None when it lacks a pad for a KIT_REQUIRED role."""
    by: dict[str, list[Pad]] = {}
    for pad in read_pads(path, index):
        r = role_of(pad.hit or "")
        if r:
            by.setdefault(r, []).append(pad)
    if not all(by.get(r) for r in KIT_REQUIRED):
        return None
    chosen = sorted(((pad.number, r, pad) for r, pads in by.items()
                     for pad in sorted(pads, key=lambda p: (-len(p.takes), p.number))[:KIT_PER_ROLE.get(r, 1)]),
                    key=lambda t: (t[0], KIT_ROLES.index(t[1])))
    kit, used = ProgramKit(path, rel), set()
    for _n, r, pad in chosen:                 # every hit first: a file that is a hit is no take
        if pad.hit and pad.hit not in used:
            kit.hits.setdefault(r, []).append(pad.hit)
            used.add(pad.hit)
    for _n, r, pad in chosen:                 # then each hit's takes, the lowest pad first
        takes = [t for t in pad.takes if t not in used]
        if r in TAKE_ROLES and pad.hit and pad.hit in kit.hits.get(r, ()) and takes:
            kit.takes[pad.hit] = takes
            used.update(takes)
    return kit


def programs(folder: str) -> list[str]:
    """The .xpm files in folder and below it, in path order."""
    out = []
    for dirpath, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if _visible(d)]
        out += [os.path.join(dirpath, f) for f in files
                if _visible(f) and f.lower().endswith(PROGRAM_EXT)]
    return sorted(out)


_KITS: dict[tuple, ProgramKit | None] = {}     # pack_kit's, by folder and its programs' stats
_KITS_MAX = 64


def pack_kit(folder: str) -> ProgramKit | None:
    """A pack folder's kit: of the kits its programs make, the one with the most takes on its
    snare and closed hat (ties: path order); None when no program makes one. Read once while
    the folder's programs keep their size and time (each kit category of a build asks)."""
    progs = programs(folder)
    sig: list = []
    for p in progs:
        try:
            st = os.stat(p)
            sig.append((p, st.st_mtime_ns, st.st_size))
        except OSError:
            sig.append((p, None, None))
    key = (folder, tuple(sig))
    if key not in _KITS:
        if len(_KITS) >= _KITS_MAX:
            _KITS.clear()
        _KITS[key] = _pack_kit(folder, progs)
    return _KITS[key]


def _pack_kit(folder: str, progs: list[str]) -> ProgramKit | None:
    best, indexes = None, {}
    for p in progs:
        d = os.path.dirname(p)
        if d not in indexes:
            indexes[d] = audio_index(d)
        try:
            kit = program_kit(p, os.path.relpath(p, folder), indexes[d])
        except (OSError, ValueError, RecursionError):
            kit = None
        if kit is not None and (best is None or kit.score() > best.score()):
            best = kit
    return best


_HASHES: dict[tuple, str | None] = {}


def content_hash(path: str) -> str | None:
    """A file's content hash as the library database records it (file_hash), or None when it
    can't be read. Kept while the file keeps its size and time."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (path, st.st_mtime_ns, st.st_size)
    if key not in _HASHES:
        if len(_HASHES) >= 4096:
            _HASHES.clear()
        from ..ingest.importer import _hashes
        try:
            _HASHES[key] = _hashes(path)[1]
        except OSError:
            _HASHES[key] = None
    return _HASHES[key]


def program_pack(program: str) -> str:
    """The pack (vendor/pack) a program's library path (a hit's `program`) is in."""
    return "/".join((program or "").split("/")[:2])


def pack_folder(path: str) -> str | None:
    """The pack folder (vendor/pack under the library folder) a library file sits in."""
    from ..places import library_rel
    rel = library_rel(path or "")
    seg = rel.split("/")
    if rel == path or len(seg) < 3 or not path.endswith(rel):
        return None
    return path[:len(path) - len(rel)] + "/".join(seg[:2])
