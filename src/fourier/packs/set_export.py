"""Frozen sets as plain folders of WAVs, for samplers and DAWs (`fourier sets export`).

    Fourier-Sets/
      SCENES/174 HARBOR/ATMOS_drift.wav  BASS_low.wav  (BREAK, SHOT, VOICE, KEY)
      KITS/DUSTY/                one file a take (KICK, SNARE, HAT, OPEN, RIDE)

SCENES and KITS each hold one set, whole, with a version.txt that names it. An export replaces the
folders of the sets it's given and leaves the rest as they are; only `remove` takes a set out.

Everything is read from the frozen set (packs/frozen.py), so a release or the library can go or
change and an export stays as it is.

The Squid Salmple and the Samples II play short mono files. This writes the sounds they're made
from: both sides, whole notes and tails, at the file's own rate for a DAW and the device's for a
device. What a scene or kit does to a sound stays:

  tempo   a break has exactly its bars at the scene's bpm
  tuning  a voice is at the pitch its scene plays it at
  level   each sound is as loud as its bank or kit plays it (squid_list, samples_ii), measured on
          the same stretch, the two sides averaged
  shape   a kit's takes start on the hit, with the fades and damping the kit was chosen with

One trim for all the scenes, and one for all the kits, brings the highest peak to PEAK_DB, so
nothing clips, nothing is limited, and two scenes still sit at one level.
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
import zlib
from collections import Counter
from collections.abc import Callable, Iterator
from fractions import Fraction
from functools import partial
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from scipy.signal import resample, resample_poly

from ..devices.exporter import _sanitize_filename, _tpdf_dither
from ..guards import check_output_place
from . import frozen as F
from . import samples_ii as S
from . import squid_list as Q
from . import take_rules as R

FOLDER, VERSION = "Fourier-Sets", "version.txt"
TOPS = {F.SCENES: "SCENES", F.KITS: "KITS"}
PEAK_DB = -1.0
STEM = 60                       # characters of a sound's own name
SR = R.SR
ROOM = 11 * SR                  # what a Squid channel holds: the stretch its levels are measured on
PIECE = {"kick": "KICK", "snare": "SNARE", "hat": "HAT", "open": "OPEN", "ride": "RIDE"}


def _at(x: np.ndarray, sr: int, to: int) -> np.ndarray:
    if sr == to:
        return x
    f = Fraction(to, sr)
    return resample_poly(x, f.numerator, f.denominator, axis=0)


def _read(path) -> tuple[np.ndarray, int]:
    x, sr = sf.read(str(path), always_2d=True)
    return x[:, :2], sr


def _names(parts: list[tuple[str, str]]) -> list[str]:
    """ROLE_name.wav for each (role, original name); a role there more than once is numbered."""
    many, seen, out = Counter(r for r, _n in parts), Counter[str](), []
    for role, name in parts:
        seen[role] += 1
        n = str(seen[role]) if many[role] > 1 else ""
        out.append(f"{role}{n}_{_sanitize_filename(Path(name).stem, None)[:STEM].strip('_- .')}.wav")
    return out


# --- a scene --------------------------------------------------------------------------------

def _scenes(held: F.FrozenSet) -> list[dict]:
    """The set's scenes, checked against the channels its own first one fills."""
    s = yaml.safe_load(held.source.read_text(encoding="utf-8"))["scenes"][0]
    n = {"break": len(s["breaks"]), "tonal": len(s["voices"]), "shots": bool(s.get("shots")), "atmos": bool(s.get("atmos"))}
    return Q.load(held.source, {k: list(range(v)) for k, v in n.items()}, False)["scenes"]


def _voices(scene: dict) -> list[dict]:
    """A scene's voices, one that several channels play for harmony once."""
    return [v for i, v in enumerate(scene["voices"]) if v not in scene["voices"][:i]]


def scene_sounds(scene: dict, held: F.FrozenSet, rate: int | None) -> Iterator[tuple[str, str, np.ndarray, int]]:
    """(role, original name, audio at its level, sample rate) of each sound of a scene. rate:
    the device's, or None for each file's own."""
    def sound(role, file):
        p = held.file(scene["release"], file)
        x, sr = _read(p)
        name = Path(file).name          # the release's: a sound it tuned to C no longer says Am7
        return role, name, x, sr, rate or sr

    for b in scene["breaks"]:
        role, name, x, sr, to = sound("BREAK", b["file"])
        k = Q.times(len(x) * SR / sr, b["bars"], scene["bpm"])
        y = resample(x[:round(len(x) / k)], round(b["bars"] * 240 / scene["bpm"] * to))
        y[-22:] *= np.linspace(1, 0, 22)[:, None]
        goal = Q.lufs(Q.break_audio(_at(x, sr, SR).mean(1), b["bars"], scene["bpm"]))
        yield role, name, y * 10 ** ((goal - Q.lufs(_at(y, to, SR))) / 20), to
    for s in scene["shots"]:
        role, name, x, sr, to = sound("SHOT", s["file"])
        z = _at(x, sr, SR)
        a = Q.attack(z.mean(1))
        goal = Q.loud(Q.shot_audio(z.mean(1)), False)
        g = goal - Q.loud(z[a:a + int(Q.SHOT_S * SR)], False)
        yield role, name, _started(_at(x, sr, to), a, to) * 10 ** (g / 20), to
    if scene["atmos"]:
        role, name, x, sr, to = sound("ATMOS", scene["atmos"]["file"])
        z = _at(x, sr, SR)[:ROOM]
        rms = lambda v: float(R.db(np.sqrt((v ** 2).mean())))      # noqa: E731
        yield role, name, _at(x, sr, to) * 10 ** ((rms(Q.atmos_audio(z.mean(1))) - rms(z)) / 20), to
    for v in _voices(scene):
        kind, tune = v["as"], v.get("tune", 0)
        role, name, x, sr, to = sound(kind.upper(), v["file"])
        z = _at(x, sr, SR)[:ROOM]
        ref, _loop = Q.voice_audio(z.mean(1), kind, tune, ROOM)
        z = _tuned(z, tune)
        a, shaped = Q.attack(z.mean(1)), kind != "voice"
        g = Q.loud(ref, shaped) - Q.loud(z[a:a + int(Q.ONE_SHOT_S * SR)] if shaped else z[a:], shaped)
        yield role, name, _started(_at(_tuned(x, tune), sr, to), a, to) * 10 ** (g / 20), to


def _tuned(x: np.ndarray, semitones: float) -> np.ndarray:
    return np.stack([Q._pitched(c, semitones) for c in x.T], 1) if semitones else x


def _started(x: np.ndarray, a: int, sr: int) -> np.ndarray:
    """x from sample a, counted at SR, with the bank's 1 ms fade in."""
    if not a:
        return x
    x = x[round(a * sr / SR):].copy()
    n = min(44, len(x))
    x[:n] *= np.linspace(0, 1, n)[:, None]
    return x


# --- a kit ----------------------------------------------------------------------------------

def kit_sounds(name: str, kit: dict, held: F.FrozenSet, rate: int | None) -> Iterator[tuple[str, str, np.ndarray, int]]:
    """The same of each take of a kit."""
    sets = S.frozen_takes(name, kit, held)
    gain, _quiet = S._gains(sets)
    for piece, takes in sets.items():
        got = []
        for t in takes:
            x, sr = _read(t.path)
            to = rate or sr
            z = _at(x, sr, SR)[t.start:t.start + len(t.shape)] * t.shape[:, None]
            y = _at(x, sr, to)[round(t.start * to / SR):][:round(len(t.shape) * to / SR)]
            y = y * np.interp(np.arange(len(y)) * SR / to, np.arange(len(t.shape)), t.shape)[:, None]
            got.append((t, y, to, float(R.db(np.sqrt((z[:int(.12 * SR)] ** 2).mean())))))
        g = gain[piece] + float(np.median([R.level(t.audio) for t in takes])) - float(np.median([q[3] for q in got]))
        for t, y, to, _level in got:
            yield PIECE[piece], held.doc["sounds"][Path(t.path).stem]["library"], y * 10 ** (g / 20), to


# --- the folder -----------------------------------------------------------------------------

def _write(path: Path, x: np.ndarray, sr: int, bits: int) -> None:
    if x.shape[1] == 2 and np.abs(x[:, 0] - x[:, 1]).max(initial=0) <= 1 / 32768:
        x = x[:, :1]                    # two equal sides: mono, as a render writes it
    if bits < 24:
        x = _tpdf_dither(x, bits, zlib.crc32(np.ascontiguousarray(x, dtype=np.float32).tobytes()))
    sf.write(str(path), np.clip(x, -1, 1 - 2.0 ** (1 - bits)), sr, subtype=f"PCM_{bits}")


def _aside(top: Path) -> Path:
    return top.with_name(f".{top.name}-old")


def _settle(top: Path) -> None:
    """Finish what a killed export left: the old folder goes back when there's no new one."""
    old = _aside(top)
    if old.exists() and not os.path.lexists(top):
        os.rename(old, top)
    shutil.rmtree(old, ignore_errors=True)


def _swap(new: Path, top: Path) -> None:
    """new in place of top. The old folder is deleted only once new is there, so whatever stops
    this (Ctrl-C, a card that fails), it's back, or in _aside for the next export to put back."""
    old = _aside(top)
    if top.exists():
        os.rename(top, old)
    try:
        os.rename(new, top)
    except BaseException:
        if old.exists():
            os.rename(old, top)
        raise
    shutil.rmtree(old, ignore_errors=True)


def _label(top: Path) -> tuple[str, bool] | None:
    """The set an export left in this folder and whether it's all of it, None when it isn't one."""
    if top.is_symlink() or not (top / VERSION).is_file():
        return None
    m = re.fullmatch(r"([^/\s]+/v\d+)( \(part\))?", (top / VERSION).read_text(errors="replace").strip())
    return (m[1], not m[2]) if m else None


def _plan(sets: list, base: Path, only, remove) -> dict[str, str]:
    """The sets to take out, by folder. Stops before anything is written when an export would
    take the place of something it wasn't told to."""
    if only and remove:
        raise F.FrozenError("--only and --remove don't go together: use one at a time")
    if v := [n for n in remove if "/" in n]:
        raise F.FrozenError(f"--remove takes a set's name without its version: {v[0].split('/')[0]}")
    for top in TOPS.values():
        _settle(base / top)
    now = {top: _label(base / top) for top in TOPS.values()}
    out = {top: got[0] for top, got in now.items() if got and got[0].split("/")[0] in remove}
    if gone := sorted(set(remove) - {label.split("/")[0] for label in out.values()}):
        raise F.FrozenError(f"{base} has no set {', '.join(gone)} to remove")
    new: dict[str, str] = {}
    for held in sets:
        top, name = TOPS[held.doc["kind"]], held.doc["name"]
        if name in remove:
            raise F.FrozenError(f"{held.label} is to export and to remove: an export replaces it without --remove")
        if top in new:
            raise F.FrozenError(f"{new[top]} and {held.label} both go in {top}: export them to folders of their own")
        new[top] = held.label
        if top in out or not os.path.lexists(base / top):
            continue
        if not (got := now[top]):
            raise F.FrozenError(f"{base / top} isn't an export of a set: move it aside")
        if got[0].split("/")[0] != name:
            raise F.FrozenError(f"{base / top} has {got[0]}: export {held.label} to a folder of its own, "
                                f"or take the other out with --remove {got[0].split('/')[0]}")
        if only and got[1]:
            raise F.FrozenError(f"{base / top} has all of {got[0]}, and --only would leave just a part: "
                                "export the part to a folder of its own")
    return out


def export(pins: list[str], out, device=None, only=(), remove=(), log=print) -> dict:
    """Write each set of pins ("my-scenes/v1") under out/Fourier-Sets, in place of the version of
    it there. Other sets there stay as they are, except the ones remove names ("my-scenes"),
    which go last. device: a profile, or None for a DAW (24-bit, each file's own rate). only:
    just the scenes and kits of these names. The peaks and trims, for whoever asks."""
    rate, bits = (device.sample_rate, device.bit_depth) if device else (None, 24)
    base = check_output_place(Path(out) / FOLDER, "the export", "renders")
    sets = [F.open_set(pin) for pin in pins]
    out_of = _plan(sets, base, only, remove)
    asked, there = set(only), set()
    base.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".export-", dir=base))
    done: dict = {}
    try:
        for held in sets:
            held.check()
            todo: dict[str, Callable[[], Iterator]] = {}
            if held.doc["kind"] == F.SCENES:
                for s in _scenes(held):
                    if not only or s["name"] in asked:
                        there.add(s["name"])
                        todo[f"SCENES/{round(s['bpm']):03d} {s['name']}"] = partial(scene_sounds, s, held, rate)
            else:
                for n, kit in S.load_recipe(held.source).items():
                    if not only or n in asked:
                        there.add(n)
                        todo[f"KITS/{n}"] = partial(kit_sounds, n, kit, held, rate)
            if not todo:
                raise F.FrozenError(f"{held.label} has nothing named {', '.join(only)}: leave it out")
            # twice through, so a set of any size is never in memory whole: the peak, then the files
            peak = {n: max(float(np.abs(x).max()) for _r, _n, x, _sr in make()) for n, make in todo.items()}
            trim = PEAK_DB - float(R.db(max(peak.values())))
            for n, make in todo.items():
                sounds = list(make())
                (stage / n).mkdir(parents=True)
                for f, (_role, _name, x, sr) in zip(_names([q[:2] for q in sounds]), sounds, strict=True):
                    _write(stage / n / f, x * 10 ** (trim / 20), sr, bits)
            (stage / TOPS[held.doc["kind"]] / VERSION).write_text(f"{held.label}{' (part)' if only else ''}\n")
            done[held.label] = dict(peaks={n: round(float(R.db(p)), 1) for n, p in peak.items()}, trim=round(trim, 1))
        if gone := sorted(asked - there):
            raise F.FrozenError(f"no scene or kit named {', '.join(gone)} in these sets")
        for held in sets:
            _swap(stage / TOPS[held.doc["kind"]], base / TOPS[held.doc["kind"]])
            log(f"{held.label}: {len(done[held.label]['peaks'])} {held.doc['kind']}, all {done[held.label]['trim']:+.1f} dB")
        for top, label in out_of.items():
            if top not in {TOPS[s.doc["kind"]] for s in sets}:
                os.rename(base / top, stage / f"{top}-out")
            log(f"{label}: removed")
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return done
