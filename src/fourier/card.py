"""The card a sync writes: names as a card compares them (case, Unicode), the folders a
profile owns on it (paths.roots, bank sets), its files as a sync lists them, and the checks
on the card folder before a sync writes or deletes anything there.
"""
from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path, PurePath

from .cardrecord import synced_files
from .devices import squid_facts as SF
from .guards import (UnsafePath, _case_swapped, _contains, _overlaps, _resolve, check_clear,
                     check_not_personal)


# ---------------------------------------------------------------------------
# names: the ones a card takes as one file
# ---------------------------------------------------------------------------
def name_key(name: str) -> str:
    """A broad key for names a card may take as one: NFC, then str.casefold. Card file systems
    fold differently (FAT a-z and Latin-1, exFAT Cyrillic and Latin Extended-A too, macOS lists
    their names decomposed), so the key only finds candidates, folding more than any of them
    ("ß" is "ss", dotless ı is i), and the card itself says whether two spellings are one file
    (_same_file). Where no file can be asked, records alone, matching more only makes a sync
    more cautious."""
    name = unicodedata.normalize("NFC", name).replace("\u0131", "i")
    return unicodedata.normalize("NFC", name.casefold())


def card_fold(name: str) -> str:
    """A name as exFAT looks it up, which folds more than FAT: NFC, then each character upper-
    cased one to one, except ß, ı, ſ and µ, which it keeps apart from ss, i, s and Μ (macOS's
    exfat driver on a real volume; its msdos driver folds only a-z and Latin-1). Two render
    names with one card_fold are one file on an exFAT card."""
    return "".join(u if len(u := c.upper()) == 1 and c not in "\u00df\u0131\u017f\u00b5" else c
                   for c in unicodedata.normalize("NFC", name))


def remove_card_file(path) -> bool:
    """Remove a file on a card as the card listed it. A file already gone is done: macOS
    removes a "._" twin itself when the file beside it is replaced or removed. One the card
    still lists that can't be opened by that spelling is tried precomposed (NFC): macOS lists
    an exFAT name decomposed and may look it up precomposed. A disk that keeps the two apart
    never lists a name it can't open, so no other file is taken. True when one went."""
    p = Path(path)
    try:
        os.remove(p)
        return True
    except FileNotFoundError:
        pass
    nfc = p.with_name(unicodedata.normalize("NFC", p.name))
    try:
        if nfc == p or p.name not in os.listdir(p.parent):
            return False
        os.remove(nfc)
        return True
    except FileNotFoundError:
        return False


APPLE_DOUBLE = b"\x00\x05\x16\x07"     # the first bytes of a "._" twin macOS writes


def _apple_double(p) -> bool:
    """Whether p is an AppleDouble file (a "._" twin macOS wrote), by its first 4 bytes."""
    try:
        with open(p, "rb") as f:
            return f.read(4) == APPLE_DOUBLE
    except OSError:
        return False


def _same_file(dest, a: str, b: str) -> bool:
    """Whether two names in the card folder open the same file; False when either doesn't."""
    try:
        return os.path.samefile(Path(dest) / a, Path(dest) / b)
    except OSError:
        return False


def _by_key(names) -> dict[str, list[str]]:
    """{name_key: the names with it}, each list sorted."""
    out: dict[str, list[str]] = {}
    for n in sorted(names):
        out.setdefault(name_key(n), []).append(n)
    return out


def _one_file(dest, name: str, by_key: dict[str, list[str]]) -> str | None:
    """The name in by_key that is name's own file on the card: itself, else a candidate with
    its key that the card opens as the same file."""
    return next((c for c in by_key.get(name_key(name), ())
                 if c == name or _same_file(dest, name, c)), None)



def ignores_case(dest, names) -> bool:
    """Whether the card folder's file system ignores case, read once: the first file in
    names (relative to dest) with a letter, under its swapped-case name, is the same file.
    False when there's no such file to look at."""
    for rel in names:
        other = _case_swapped(rel)
        if other:
            try:
                return os.path.samefile(Path(dest) / rel, Path(dest) / other)
            except OSError:
                return False
    return False


# ---------------------------------------------------------------------------
# the folders a profile owns on the card
# ---------------------------------------------------------------------------
# A profile's paths.roots: the folders under the card folder Fourier owns (squid_salmple:
# "Pool/Fourier"). A sync lists, copies, deletes and sweeps only inside them, and keeps the
# card's id in the first one. No roots: the whole card folder, as for the M8.
#
# A profile with paths.bank_sets (the Squid Salmple) also syncs bank sets beside its roots:
# "Set <name>/Bank <n>/..." folders. Those are owned by what Fourier created, never by their
# name: the card record lists the set and bank folders a sync made, and a sync writes only
# into a bank it made whose every file is one it wrote, unchanged. Any other bank (one the
# module saved, or one you made) is kept whole and listed, and a set folder Fourier didn't make
# is left alone with its template's banks.
# The Squid's bank-set and Pool limits are devices/squid_facts.py's (SF.MAX_SETS, POOL_ENTRIES).
_BANK_RE = re.compile(rf"({re.escape(SF.SET_PREFIX)}[^/]+)/({re.escape(SF.BANK_PREFIX)}\d+)(?:/|$)",
                      re.IGNORECASE | re.ASCII)   # as FAT



def _parts(rel) -> list[str]:
    return [x for x in name_key(str(rel)).strip("/").split("/") if x and x != "."]


def in_roots(rel, roots=()) -> bool:
    """Whether a path relative to the card folder is inside one of roots (ignoring case);
    every path is when there are none."""
    if not roots:
        return True
    parts = _parts(rel)
    return any(len(parts) > len(rp) and parts[:len(rp)] == rp for rp in map(_parts, roots))


def owned_dir(rel, roots=()) -> bool:
    """Whether a folder relative to the card folder is one of roots or inside one."""
    return in_roots(f"{str(rel).strip('/')}/x", roots)


def _toward(rel, roots) -> bool:
    """Whether a folder holds a root or is inside one (a walk goes into it)."""
    parts = _parts(rel)
    return any(parts[:len(rp)] == rp[:len(parts)] for rp in map(_parts, roots))


def walk_roots(dest, roots=()):
    """os.walk of the card folder, only into roots and the folders leading to them: (folder,
    its path relative to dest, the file names in it inside a root)."""
    dest = Path(dest)
    for dp, dns, fns in os.walk(dest):
        rel = Path(dp).relative_to(dest).as_posix()
        rel = "" if rel == "." else rel
        dns[:] = sorted(d for d in dns if not roots or _toward(f"{rel}/{d}", roots))
        yield dp, rel, sorted(f for f in fns if in_roots(f"{rel}/{f}", roots))


def bank_of(rel) -> str | None:
    """"Set X/Bank N" for a path inside a bank folder (or the folder itself), else None."""
    m = _BANK_RE.match(str(rel).strip("/"))
    return f"{m.group(1)}/{m.group(2)}" if m else None


def _folder_files(folder: Path, base: Path) -> list[str]:
    """Every file under folder (dotfiles too), as paths relative to base."""
    out = []
    for dp, _dns, fns in os.walk(folder):
        out += [(Path(dp) / f).relative_to(base).as_posix() for f in fns]
    return sorted(out)


def _folders(d: Path) -> list[str]:
    """The folders in d (not links), each as d lists it: two the card keeps apart stay two."""
    try:
        return sorted(e.name for e in os.scandir(d) if e.is_dir(follow_symlinks=False))
    except OSError:
        return []


# ---------------------------------------------------------------------------
# the card folder's files, and the checks before a sync writes there
# ---------------------------------------------------------------------------
CARD_TMP = ".fourier-tmp"      # a file sync writes, then renames into place (".name.wav.fourier-tmp")


def card_files(dest, roots=()) -> dict[str, Path]:
    """The files in a card folder outside dot folders and files (what a sync compares), only
    those inside roots when it has some."""
    out: dict[str, Path] = {}
    root = Path(dest)
    if not root.is_dir():
        return out
    for dp, dns, fns in os.walk(root):
        rel = Path(dp).relative_to(root).as_posix()
        rel = "" if rel == "." else rel
        dns[:] = sorted(d for d in dns if not d.startswith(".")
                        and (not roots or _toward(f"{rel}/{d}", roots)))
        for f in sorted(fns):
            if not f.startswith(".") and in_roots(f"{rel}/{f}", roots):
                p = Path(dp) / f
                out[p.relative_to(root).as_posix()] = p
    return out


def inside_card(path, dest) -> bool:
    """Whether path, links followed, is in the card folder dest (or is it)."""
    root = os.path.realpath(dest)
    real = os.path.realpath(path)
    return real == root or real.startswith(root.rstrip(os.sep) + os.sep)


def check_no_linked_folders(dest, rels, fold: bool = False) -> None:
    """Refuse a sync when a folder on the card that holds one of rels (files it writes,
    relative to dest) opens another folder: a link to one off the card, or elsewhere on it.
    A copy into it would write over files the sync never looked at. fold: the card ignores
    case (ignores_case), so a link to the same path in another spelling opens what the card
    itself opens, and passes; on a card that doesn't, it's another folder."""
    root = os.path.realpath(dest)
    seen: set[str] = set()
    for rel in sorted(rels):
        parts = rel.split("/")[:-1]
        for i in range(1, len(parts) + 1):
            f = "/".join(parts[:i])
            if f in seen:
                continue
            seen.add(f)
            p = os.path.join(dest, f)
            if not os.path.lexists(p):
                break                           # made by the copy, as a real folder
            real = os.path.realpath(p)
            there = Path(os.path.relpath(real, root)).as_posix()
            if not (inside_card(p, dest)
                    and (there == f or fold and name_key(there) == name_key(f))):
                raise UnsafePath(f"{p} on the card is a link to {real}, so the sync would write "
                                 f"its files there: replace the link with a real folder, or "
                                 f"remove it, and sync again")



def _no_card_folder(vol) -> UnsafePath:
    return UnsafePath("the device profile has no card folder (card_dir), so sync would copy "
                      f"into the volume root {vol}; sync is for devices with a card folder")


def _card_layout(d: PurePath, vol: PurePath) -> None:
    """The card folder is strictly inside the volume (by name; check_card_dest also compares
    them on disk)."""
    if d == vol:
        raise _no_card_folder(vol)
    if vol not in d.parents:
        raise UnsafePath(f"the card folder ({d}) isn't inside the card volume ({vol})")


def check_card_dest(dest, volume, render_dir, delete: bool, device_id: str | None = None,
                    roots=()) -> Path:
    """A card folder `fourier sync` may copy into (and prune with --delete): inside a volume
    that isn't the file-system root or the home folder, clear
    of Fourier's own places, the master, the releases and the library, and, for --delete,
    holding no file that isn't in this render or recorded by an earlier sync to this same
    card (card_record): anything else is someone's own and is never deleted. Folders are
    never refused here: --delete removes only the ones its own deletes left empty
    (empty_folders_left). With roots, only the files inside them count."""
    vol = check_not_personal(volume, "the card volume")
    d = _resolve(dest)
    _card_layout(d, vol)
    if _contains(d, vol):
        raise _no_card_folder(vol)
    check_clear(d, "the card folder", master=True)
    if _overlaps(d, _resolve(render_dir)):
        raise UnsafePath("the card folder and the render overlap")
    if delete and d.exists():
        render = Path(render_dir)
        known = synced_files(device_id, d, vol, roots)
        strange = []
        for p in d.rglob("*"):
            rel = p.relative_to(d)
            if p.is_dir() or any(part.startswith(".") for part in rel.parts) \
                    or not in_roots(rel.as_posix(), roots):
                continue
            if not (render / rel).exists() and rel.as_posix() not in known:
                strange.append(rel.as_posix())
        if strange and ignores_case(d, strange):     # the card's own file, under any spelling
            ours = _by_key({*known, *(p.relative_to(render).as_posix() for p in render.rglob("*"))})
            strange = [x for x in strange if not _one_file(d, x, ours)]
        if strange:
            strange.sort()
            raise UnsafePath(f"--delete would remove files neither this render nor an earlier sync "
                             f"to this card made, in {d}: {', '.join(strange[:10])}"
                             f"{' ...' if len(strange) > 10 else ''}. "
                             f"Move them off the card folder first, or sync without --delete")
    return d
