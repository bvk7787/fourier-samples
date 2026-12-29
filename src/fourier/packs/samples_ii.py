"""The SoundForce Samples II's kits: one folder of recorded takes a kit, built from your recipe.

The module has 5 channels, no velocity and one button that steps through the stick's folders in
name order, so a folder is a kit and a channel is a set of takes of one drum, for its
multi_sample_locked mode (a shuffled order that plays every take before any repeats). A kit
needs real repeated hits, more of them than the master keeps of any drum, so its takes come
straight from the library (only read) and never from the master, a release or curation.

The recipe, ~/.config/fourier/samples_ii_kits.yaml (or that name in a $FOURIER_DEVICES folder),
is yours alone: it names your packs, so the package ships none (docs/usage.md has an example):

    kits:                               # in stick order: 01_DUSTY, 02_...
      - name: DUSTY                     # 1 to 16 capitals, digits or dashes
        beat: boom bap, 88              # a note for you
        kick: Acme/Tape Kit/Kick mf*.wav        # a file pattern under a library folder
        snare: [Acme/Tape Kit/Snare A*.wav,     # a list: the first with enough matching takes
                Acme/Tape Kit/Snare B*.wav]     # wins, and two sources are never mixed
        hat: {file: Acme/Long/Hats.wav, within: 16, time: [0, 24], spacing: [.25, 1]}
        open: {file: Acme/Long/Hats.wav, within: 14, spacing: [1.8, 5]}     # one long recording
        ride: Acme/Tape Kit/Ride*.wav
        # snare_rules: false            # skips the snare's pitch and ring rules, for a kit you
        #                               # approved without them
        # level: {snare: 3, hat: 3}     # for a pack with one hit a strength: that many of the
        #                               # hardest hits, each turned up to the hardest one

A file pattern leaves out "name 17-1.wav" beside a "name 17.wav", the copies some hosts make. A long
recording's keys are take_rules.find_hits's. take_rules picks each piece's takes and shapes
them; here each piece gets one gain (KICK_DB, SNARE_DB, and the cymbals by how loud they sound
under the snare) and each kit one trim to KIT_DB, so kits swap without a jump. A kit that
breaks a rule stops the render with the reason, and the previous render stays.

The kits lock, <lock folder>/samples_ii.kits.json beside the device path locks, records every
take by its library path, content hash and place in the file, so a kit you know keeps its takes
when the library grows or a rule changes. A render reads it, and saves it once every kit has
passed, just before it's put in place. A piece is picked again, and the render says so, when a take's file changed or left the library,
or its source in the recipe did.

`frozen: my-kits/v1` at the top of the recipe renders a frozen set of the kits, which holds its
own takes and needs neither the library nor the lock (packs/frozen.py).

A render never replaces one whose files were added to or changed: the maker's app packs its
folders where they are.

Beside the kits goes the stick's settings.txt (settings_text): every channel on
multi_sample_locked, the open hat muted by the closed one, the rest as the module starts out.

The render is copied by hand (load: copy), so nothing here syncs a stick. The module packs a
kit the first time it loads it; the maker's Samples II Manager can do that on the computer.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from .. import places
from ..devices.loader import USER_DEVICES_DIR, user_devices_dirs
from . import frozen
from . import take_rules as R
from .mpc import content_hash
from .take_rules import PIECES, SR, Take

RECIPE = "samples_ii_kits.yaml"
LOCK_VERSION = 1
KIT_KEYS = {"name", "beat", "snare_rules", "level", *PIECES}
LEVELED = (3, 5, 7)             # hits a leveled piece may ask for: odd, as take_rules.TAKES is
SOURCE_KEYS = {"file", "within", "time", "spacing"}
MAX_KITS = 49                   # the folders the module steps through, beside the root
PATH_MAX = 50                   # folder and file name together (v1.5 manual, PDF p.8)
COPY = re.compile(r"(\d)-\d+(\.wav)$", re.I)    # "name 17-1.wav", beside its "name 17.wav"

KICK_DB, SNARE_DB = -17.0, -18.0        # dBFS RMS over a hit's first 120 ms, before the kit's trim
UNDER_SNARE = {"hat": -12.0, "open": -11.0, "ride": -13.0}      # dB under it, K-weighted
KIT_DB = -22.0                  # every kit's trim: K-weighted, HITS a bar at BPM
HITS = {"kick": 2.5, "snare": 2, "hat": 8, "open": .25, "ride": 0}
BPM = 165
KICK_LOW = 3.0                  # dB a kick's low end must be over the rest of it
ONSET_MS = 2.0

SETTINGS = "settings.txt"
MODE = "multi_sample_locked"    # firmware 2.0
MUTED_BY = {"open": "hat"}      # a closed hat stops the open one


class RecipeError(ValueError):
    """The recipe can't be used as it is."""


# --- the recipe -----------------------------------------------------------------------------

def recipe_places() -> list[Path]:
    """Where your recipe is looked for, in the order they win, as device profiles are."""
    dirs = user_devices_dirs()
    default = USER_DEVICES_DIR.expanduser()
    return [d.parent / RECIPE if d == default else d / RECIPE for d in dirs]


def recipe_path() -> Path:
    found = next((p for p in recipe_places() if p.is_file()), None)
    if found:
        return found
    mine = recipe_places()
    where = str(mine[-1]) if mine else (f"{USER_DEVICES_DIR.parent / RECIPE}, read once "
                                        f"FOURIER_DEVICES isn't none")
    raise RecipeError(f"no kits to build: write a recipe in {where} (docs/usage.md, "
                      f"\"Samples II kits\", has an example)")


def _check_source(where: str, src) -> None:
    path = src.get("file") if isinstance(src, dict) else src
    if isinstance(path, str) and (path.startswith(("/", "~")) or ".." in path.split("/")):
        raise RecipeError(f"{where}: {path}: give a path under your library folder, such as "
                          f"\"Vendor/Pack/Kick*.wav\"")
    if isinstance(src, str) and src.strip():
        return
    if not isinstance(src, dict) or not isinstance(src.get("file"), str) or set(src) - SOURCE_KEYS:
        raise RecipeError(f"{where}: a file pattern, or {{{', '.join(sorted(SOURCE_KEYS))}}}")
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if not number(src.get("within", 6)):
        raise RecipeError(f"{where}: within: a number of dB")
    for k in ("time", "spacing"):
        v = src.get(k, [0, 1])
        if not (isinstance(v, list) and len(v) == 2 and all(map(number, v)) and 0 <= v[0] < v[1]):
            raise RecipeError(f"{where}: {k}: [from, to] in seconds")


def load_recipe(path=None) -> dict[str, dict]:
    """{kit name: its recipe}, in stick order; raises RecipeError with one line saying what's
    wrong and where."""
    path = Path(path) if path else recipe_path()
    try:
        doc = yaml.safe_load(path.read_text())
    except OSError as e:
        raise RecipeError(f"{path}: {e}") from None
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        raise RecipeError(f"{path}{f': line {mark.line + 1}' if mark else ''}: "
                          f"{getattr(e, 'problem', None) or e}") from None
    kits = doc.get("kits") if isinstance(doc, dict) else None
    if not isinstance(kits, list) or not kits:
        raise RecipeError(f"{path}: give a list of kits")
    if len(kits) > MAX_KITS:
        raise RecipeError(f"{path}: {len(kits)} kits; the module steps through {MAX_KITS} folders")
    out: dict[str, dict] = {}
    for kit in kits:
        name = kit.get("name") if isinstance(kit, dict) else None
        if not isinstance(name, str) or not re.fullmatch(r"[A-Z0-9][A-Z0-9-]{0,15}", name):
            raise RecipeError(f"{path}: kit name {name!r}: 1 to 16 capitals, digits or dashes"
                              + (f"; a name of digits needs quotes, \"{name}\""
                                 if isinstance(name, int) else ""))
        where = f"{path}: {name}"
        if name in out:
            raise RecipeError(f"{where}: two kits have this name")
        if odd := sorted(set(kit) - KIT_KEYS):
            raise RecipeError(f"{where}: unknown {', '.join(odd)}")
        if gone := [p for p in PIECES if p not in kit]:
            raise RecipeError(f"{where}: no {', '.join(gone)}")
        if not isinstance(kit.get("snare_rules", True), bool):
            raise RecipeError(f"{where}: snare_rules: true or false")
        leveled = kit.get("level", {})
        if not isinstance(leveled, dict) or set(leveled) - set(PIECES) \
                or any(type(n) is not int or n not in LEVELED for n in leveled.values()):
            raise RecipeError(f"{where}: level: 3, 5 or 7 hits for each drum it evens out, such as "
                              f"{{snare: 3, hat: 3}}")
        for p in PIECES:
            if kit[p] == []:
                raise RecipeError(f"{where}: {p}: no source")
            for src in _sources(kit[p]):
                _check_source(f"{where}: {p}", src)
        out[name] = kit
    return out


def _sources(value) -> list:
    return value if isinstance(value, list) else [value]


def folder_names(kits) -> dict[str, str]:
    """{kit: its folder}, numbered in the recipe's order: "01_DUSTY"."""
    return {name: f"{i:02d}_{name}" for i, name in enumerate(kits, 1)}


# --- the kits lock --------------------------------------------------------------------------

def lock_path(device_id: str, lock_dir=None) -> Path:
    return Path(lock_dir or places.lock_dir()) / f"{device_id}.kits.json"


def load_lock(device_id: str, lock_dir=None) -> dict[str, dict]:
    """{kit: {piece: {source, side, takes: [{file, hash, at, length}]}}}, or {} with no lock."""
    p = lock_path(device_id, lock_dir)
    if not p.exists():
        return {}
    try:
        doc = json.loads(p.read_text())
    except ValueError:
        doc = None
    if not isinstance(doc, dict) or doc.get("fourier_kits_lock") != LOCK_VERSION:
        raise RuntimeError(f"{p} isn't a kits lock this Fourier reads: move it aside, and the next "
                           f"render picks every kit's takes afresh")
    return doc["kits"]


def save_lock(device_id: str, kits: dict, lock_dir=None) -> Path:
    p = lock_path(device_id, lock_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(fourier_kits_lock=LOCK_VERSION, device=device_id, kits=kits,
                                   updated=time.strftime("%Y-%m-%dT%H:%M:%S")),
                              indent=1, sort_keys=True))
    os.replace(tmp, p)
    return p


def _source_id(value) -> str:
    """A piece's sources in the recipe, as the lock compares them."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def _recipe(kit: dict, piece: str):
    """What the recipe says of a piece, for _source_id: its level only when it has one, so every
    other piece's lock reads as it did."""
    n = kit.get("level", {}).get(piece)
    return kit[piece] if n is None else [kit[piece], {"level": n}]


def _locked(rec: dict, value, roots) -> tuple[list[Take] | None, str]:
    """A locked piece's takes, or None and why it's picked again."""
    if rec.get("source") != _source_id(value):
        return None, "its source in the recipe changed"
    out = []
    for t in rec["takes"]:
        path = next((q for r in roots if os.path.isfile(q := os.path.join(r, t["file"]))), None)
        if path is None:
            return None, f"{t['file']} is gone"
        now = content_hash(path)
        if now is None:
            raise RuntimeError(f"{path} can't be read, and a kit you know uses it: the kits and "
                               f"their lock stay as they are until it can")
        if now != t["hash"]:
            return None, f"{t['file']} changed"
        out.append(Take(path, t["at"], t["length"]))
    return out, ""


# --- one kit --------------------------------------------------------------------------------

def _pool(src, piece: str, roots) -> list[Take]:
    """The hits a source holds, in the first library folder that has any."""
    for root in roots:
        if isinstance(src, str):
            found = sorted(glob.glob(os.path.join(glob.escape(str(root)), src), recursive=True))
            if got := [Take(p) for p in found if os.path.isfile(p)
                       and not (COPY.search(p) and os.path.isfile(COPY.sub(r"\1\2", p)))]:
                return got
        elif os.path.isfile(p := os.path.join(root, src["file"])):
            return R.find_hits(p, piece, **{k: v for k, v in src.items() if k != "file"})
    return []


def _known(kit: dict, piece: str, takes: list[Take], side) -> list[Take]:
    """The takes of a kit you know, read and shaped: the rules that pick had their say."""
    _side, bad = R.load(takes, piece, side)
    if bad:
        raise RuntimeError(f"{bad[0]}, and a kit you know uses it: the kits and their lock "
                           f"stay as they are until it can be read")
    R.shorten(takes, piece, kit.get("snare_rules", True))
    if kit.get("level", {}).get(piece):
        R.even_out(takes)
    return takes


def _piece(kit: dict, piece: str, roots, rec: dict | None):
    """(its takes shaped, the side they were read from, why it can't be used or None, notes)."""
    strict, notes = kit.get("snare_rules", True), []
    count = kit.get("level", {}).get(piece)
    if rec:
        takes, why = _locked(rec, _recipe(kit, piece), roots)
        if takes:
            return _known(kit, piece, takes, rec["side"]), rec["side"], None, notes
        notes.append(f"{piece}: picked again, {why}")
    best: list[Take] = []
    side: int | None = None
    problem: str | None = "no file matches its source"
    for src in _sources(kit[piece]):        # the first source that holds a set wins
        pool = _pool(src, piece, roots)
        if not pool:
            continue
        s, skipped = R.load(pool, piece)
        notes += [f"{piece}: left out {x}" for x in skipped]
        if not pool:
            continue
        got = R.hardest(pool, piece, count, strict) if count else R.choose(pool, piece, strict)[0]
        R.shorten(got, piece, strict)
        if count:
            R.even_out(got)
        wrong = _problem(piece, got, count)
        if wrong is None or len(got) > len(best) or not best:
            best, side, problem = got, s, wrong
        if wrong is None:
            break
    return best, side, problem, notes


def _problem(piece: str, takes: list[Take], count: int | None = None) -> str | None:
    least = count or R.TAKES[piece][1]
    if len(takes) < least:
        return f"{len(takes)} matching take{'' if len(takes) == 1 else 's'}, it needs {least}"
    if piece == "kick":
        if (longest := max(R.ring(t.audio) for t in takes)) > R.RING["kick"][0] + .01:
            return f"rings {longest:.2f} s, {R.RING['kick'][0]:.2f} at most"
        if (low := float(np.median([R.low_end(t.audio) for t in takes]))) < KICK_LOW:
            return f"too little low end ({low:.1f} dB, {KICK_LOW:g} at least)"
    return None


def _gains(sets: dict[str, list[Take]]) -> tuple[dict[str, float], float]:
    """(dB for each piece, one gain a piece with the kit's trim in it; the dB the kit stays under
    KIT_DB because its peaks would pass the limiter's LIMIT_MAX)."""
    mid = lambda p, f: float(np.median([f(t.audio) for t in sets[p]]))
    heard = lambda m: R.level(R.weighted(m))
    peak = lambda p: float(R.db(max(np.abs(t.audio).max() for t in sets[p])))
    top = R.CEILING_DB + R.LIMIT_MAX
    gain = {"kick": KICK_DB - mid("kick", R.level), "snare": SNARE_DB - mid("snare", R.level)}
    snare = mid("snare", heard) + gain["snare"]
    for p, under in UNDER_SNARE.items():
        gain[p] = snare + under - mid(p, heard)
    gain["snare"] -= max(0.0, peak("snare") + gain["snare"] - top)      # a side stick: all attack
    energy = sum(HITS[p] * np.median([(R.weighted(t.audio) ** 2).sum() for t in sets[p]])
                 * 10 ** (gain[p] / 10) for p in PIECES) / (4 * 60 / BPM * SR)
    trim = KIT_DB - 10 * np.log10(energy)
    under_by = max(0.0, max(peak(p) + gain[p] for p in PIECES) + trim - top)
    return {p: g + float(trim) - under_by for p, g in gain.items()}, float(under_by)


def build_kit(name: str, kit: dict, roots, dest: Path, rec: dict | None = None):
    """One kit's files into dest. Returns (its lock record, notes, problems); with a problem
    nothing is written."""
    sets, record, notes, problems = {}, {}, [], []
    for piece in PIECES:
        takes, side, why, said = _piece(kit, piece, roots, (rec or {}).get(piece))
        notes += said
        if why:
            problems.append(f"{name}: {piece}: {why}")
            continue
        sets[piece] = takes
        rel = lambda p: next(os.path.relpath(p, r) for r in roots
                             if os.path.commonpath([str(r), p]) == str(r))
        record[piece] = dict(source=_source_id(_recipe(kit, piece)), side=side,
                             takes=[dict(file=rel(t.path), hash=content_hash(t.path), at=t.at,
                                         length=t.length) for t in takes])
    if not problems:
        notes += _write_kit(sets, dest)
    return record, notes, problems


def build_frozen(name: str, kit: dict, held: frozen.FrozenSet, dest: Path) -> list[str]:
    """One kit of a frozen set's files into dest, from its own takes. Returns notes."""
    return _write_kit(frozen_takes(name, kit, held), dest)


def frozen_takes(name: str, kit: dict, held: frozen.FrozenSet) -> dict[str, list[Take]]:
    """The takes of one kit of a frozen set, read and shaped."""
    return {p: _known(kit, p, [Take(str(held.sound(t))) for t in rec["takes"]], rec["side"])
            for p, rec in ((p, held.doc["kits"][name][p]) for p in PIECES)}


def _write_kit(sets: dict[str, list[Take]], dest: Path) -> list[str]:
    """The kit's files, leveled, into dest. Returns notes."""
    gain, quiet = _gains(sets)
    dest.mkdir(parents=True)
    for ch, piece in enumerate(PIECES, 1):
        for i, t in enumerate(sets[piece], 1):
            y, _over = R.limit(t.audio * 10 ** (gain[piece] / 20))
            sf.write(str(dest / f"{ch}_{i:02d}_{piece}.wav"), y, SR, subtype="PCM_16")
    return [f"{quiet:.1f} dB quieter than the other kits: its peaks leave no more room"] if quiet >= 1 else []


def kit_problems(folder: Path) -> list[str]:
    """What the module couldn't play in a kit folder, read back from its files."""
    out, files = [], sorted(folder.glob("*.wav"))
    if gone := [str(c) for c in range(1, 6) if not any(f.name.startswith(f"{c}_") for f in files)]:
        out.append(f"no file for channel {', '.join(gone)}")
    for f in files:
        info = sf.info(str(f))
        if (info.channels, info.samplerate, info.subtype) != (1, SR, "PCM_16"):
            out.append(f"{f.name}: {info.channels} channels, {info.samplerate} Hz, {info.subtype}")
        m = np.abs(sf.read(str(f), always_2d=True)[0][:, 0])
        start = float(np.argmax(m > .1 * m[: int(.15 * SR)].max())) / SR * 1000
        if start > ONSET_MS:
            out.append(f"{f.name}: the hit starts {start:.1f} ms in")
        if len(f"{folder.name}/{f.name}") > PATH_MAX:
            out.append(f"{f.name}: its path is over {PATH_MAX} characters")
    return out


# --- the stick's settings ---------------------------------------------------------------------

def settings_text() -> str:
    """The settings.txt for the stick's root, which holds for every kit folder
    without a settings.txt of its own.

    The module (firmware 2.0) finds each setting by its line number and compares the whole line,
    so no line, blank or header may come or go, and none may end in a space."""
    channel = {p: ch for ch, p in enumerate(PIECES, 1)}
    each = lambda label, values=None: [f"CH{ch} {label}: {(values or {}).get(ch, 'OFF')}"
                                       for ch in channel.values()]
    mutes = {channel[p]: f"CH{channel[by]}" for p, by in MUTED_BY.items()}
    sections = [
        ("Stereo options:", ["1/2 pair:\nSTEREO_DISABLE", "3/4 pair:\nSTEREO_DISABLE"]),
        ("Loading beep sound:", ["OFF"]),
        ("Playback modes:", [f"CH{ch}:\n{MODE}" for ch in channel.values()]),
        ("Playback speed modulation:", ["CH1 modulation with Input 2: OFF",
                                        "CH3 modulation with Input 4: OFF"]),
        ("Mute sources per channel:", each("mute source", mutes)),
        ("Next folder trigger source:", ["Loading the next sample folder with INPUT: OFF"]),
        ("Multi-sample looping:", each("multi-sample looping")),
        ("Reshuffle locked samples:", each("reshuffle with INPUT")),
        ("Multi-sample play to end:", each("multi-sample play to end")),
        ("Next sample switch input:", each("next sample with INPUT")),
    ]
    blocks = []
    for i, (title, lines) in enumerate(sections):       # the rules are for people: never compared
        wide = 30 if i > 2 else len(title) + 4
        rule = f"//{'-' * wide}//"
        blocks += [f"{rule}\n//{f'--{title}--'.ljust(wide, '-')}//\n{rule}", *lines]
    return "\n\n".join(blocks) + "\n"


# --- the render -----------------------------------------------------------------------------

def _library() -> list[str]:
    """The library folders, all there."""
    roots = [str(r) for r in places.library_roots()]
    if away := [r for r in roots if not Path(r).is_dir()]:
        raise RuntimeError(f"library folder {away[0]} isn't there: mount it first, or a kit you "
                           f"know would be picked again without it")
    if not roots:
        raise RuntimeError("no library folder to read the kits' takes from: set `library` in "
                           "fourier.toml")
    return roots


def render(device, out_dir, log=print, lock_dir=None, recipe=None) -> dict:
    """Every kit of the recipe into out_dir, put in place only when all of them passed; then
    the kits lock is saved. A recipe with `frozen` renders that set (packs/frozen.py), and
    neither the library nor the lock is read. The summary dict a render returns."""
    from .render import (_check_out_dir, put_render_in_place, start_render_folder,
                         write_render_marker)
    recipe = Path(recipe) if recipe else recipe_path()
    held, changed = frozen.pinned(recipe, frozen.KITS)
    if held:
        held.check()
        frozen.say_pinned(held, changed, recipe, log)
        kits, roots, old = load_recipe(held.source), [str(held.path)], {}
    else:
        kits = load_recipe(recipe)
        roots, old = _library(), load_lock(device.device_id, lock_dir)
    base = device.render_folder(out_dir)
    for r in roots:
        _check_out_dir(base, Path(r))
    stage = start_render_folder(base, device.device_id, log)
    lock, bad, files, heard = dict(old), [], 0, {}
    try:
        for name, folder in folder_names(kits).items():
            if held:
                rec, problems = {}, []
                notes = build_frozen(name, kits[name], held, stage / folder)
                heard[name] = frozen.heard_kit(stage / folder)
            else:
                rec, notes, problems = build_kit(name, kits[name], roots, stage / folder, old.get(name))
            if not problems:
                problems = [f"{name}: {p}" for p in kit_problems(stage / folder)]
                if rec:
                    lock[name] = rec
                n = len(list((stage / folder).glob("*.wav")))
                files += n
                log(f"  {folder}: {n} takes{', as locked' if name in old and not any('picked again' in x for x in notes) else ''}")
            for line in notes:
                log(f"    {line}")
            bad += problems
        if bad:
            raise RuntimeError("the kits weren't rendered, and the previous render stays: "
                               + "; ".join(bad))
        (stage / SETTINGS).write_bytes(settings_text().replace("\n", "\r\n").encode("ascii"))
        _check_out_dir(base, Path(roots[0]))        # packed while this ran: it stays
        if held:
            frozen.say_heard(held, heard, log)
        # the lock first, then the marker that makes the stage a finished render: a stop leaves
        # the last render beside a lock of these picks, and the next render makes them
        saved = None if held else save_lock(device.device_id, lock, lock_dir)
        write_render_marker(stage, device.device_id, kits=list(kits))
        put_render_in_place(stage, base)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    mb = sum(p.stat().st_size for p in base.rglob("*.wav")) / 2 ** 20
    if saved:
        log(f"  kits lock: {len(lock)} kit{'' if len(lock) == 1 else 's'} -> {saved}")
    log(f"DONE {device.device_id}: {len(kits)} kits, {files} takes, {mb:.1f} MB -> {base}. Copy the "
        f"kit folders and {SETTINGS} to the root of the stick (firmware 2.0). {SETTINGS} replaces "
        f"the stick's own: keep a copy if you changed it.")
    return dict(device=device.device_id, files=files, mb=round(mb, 1), skipped=0, failed=0,
                missing=0, out=str(base), kits=len(kits), replaced=True)
