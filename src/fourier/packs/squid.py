"""The Squid Salmple's template banks: one bank set per template, written into a squid_salmple
render beside its Pool folder (packs/render.py). The templates are yours when you have them,
looked for as device profiles are: squid_templates.yaml in each $FOURIER_DEVICES folder, then
~/.config/fourier/squid_templates.yaml (FOURIER_DEVICES=none: none of yours). Otherwise they
are the package's (config/squid_templates.yaml, which `fourier devices show squid_salmple`
names). To change them, copy the package's to your folder and edit the copy.

    Set F-Jungle/Bank 1/info.txt          "JNGL 01"
    Set F-Jungle/Bank 1/1/Break_A.wav     a Pool file's audio and cue sets, and the template's
    Set F-Jungle/Bank 1/2/Break_B.wav     settings in its `busy` chunk (devices/squid_meta)

A bank file is the render's own Pool audio: already mono, 16-bit, 44.1 kHz and within the
profile's audio.max_duration_s (11 s). The stick's own limits are devices/squid_facts.py's. A
break's cue set 0 is the whole loop, so a loaded bank plays the whole break at 0 V, and a set
per beat (the Pool file's markers) follows it. A kit channel holds up to KIT_HITS hits of one
family end to end, each hit a cue set, for the random cue set on each trigger. The template
then sets choke, flags, quantize, filter and CV assignments.

Banks are filled in the master's order, so the same master always gives the same banks, and a
set stops at 99 (manual p.19). The rules, per channel role:
  break             each bank's breaks are consecutive DRUMLOOPS files of one tempo, the one
                    their bars are counted at (bpm_bars), so choked channels swap in time
  kick, snare, hat  one 00_KITS kit per bank, in the sets' order: the kit's hit first, then
                    the other hits of its family in the master (a hat: closed or open as the
                    kit's is), up to KIT_HITS and the profile's 11 s. A kit without a snare
                    gives its clap; the hat is its closed one, else its open one; a kit
                    without a kick is skipped
  tonal             consecutive SYNTH, STABS, then PIANO one-shots of one family whose pitch the
                    build knows and tuned to C (a `retune` in the manifest, 0 when it was at C)
  stab              such STABS one-shots, then such chords in SYNTH and PIANO, then the other
                    such SYNTH and PIANO one-shots, taken in turn across the banks
A bank needs every channel of its first role filled (two breaks for Jungle, a kick for Kit,
three tonal one-shots for Melodic, five breaks for Breaks 5); other roles fill what they can,
and the render says which channels stayed empty. Every bank fills all 8 channels: a channel
Fourier fills has its numbered folder, and an unused one is an empty file at the bank's top,
Bank N/chan-00N.wav, which the Squid loads when folder N doesn't exist (manual p.22). That is
how the module's own saves in the research hold an empty channel. Ours has no audio and a
busy chunk whose settings match theirs field by field, but for the attenuation of CV slots
that are off (0 in theirs, SquidManager's 99 in ours); it's 2048 bytes in SquidManager's
layout (version 119) where theirs are 1900 in the older one (116). Loading the bank then
clears what the last one left in that channel, and a module save in either layout never sits
behind a folder of Fourier's. Every channel is written at speed 32750, the value the module
saves.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from ..devices import squid_facts as SF
from ..devices import squid_meta as SM
from ..devices.convert import limit_frames
from ..devices.loader import USER_DEVICES_DIR, user_devices_dirs
from ..paths import config_dir
from . import manifests

TEMPLATES = config_dir() / "squid_templates.yaml"                   # the package's
USER_TEMPLATES = USER_DEVICES_DIR.parent / "squid_templates.yaml"   # yours: ~/.config/fourier
ROLES = ("break", "kick", "snare", "hat", "tonal", "stab")
TONAL = ("SYNTH", "STABS", "PIANO")
FILTERS = {"off": 0, "lp": 1, "bp": 2, "notch": 3, "hp": 4}
QUANTS = ("off", "chromatic", "octave", "major", "minor", "harmonic_minor", "pentatonic_major",
          "pentatonic_minor", "lydian", "phrygian", "japanese", "root_fifth", "i_chord",
          "iv_chord", "v_chord")
FLAGS = {"cue_random": SM.CUE_RANDOM, "cue_stepped": SM.CUE_STEPPED, "no_gate": SM.NO_GATE}
PARAMS = {name: pid for pid, name in SM.CV_PARAM_NAMES.items()}
PITCHED = range(1, 6)           # speed and pitch shift: channels 1 to 5 (p.8)
QUANTIZED = range(6, 9)         # quantize: channels 6 to 8 (p.9)
KIT_HITS = 8                    # hits in a kit channel, one cue set each
SPEED = SM.SPEED_LOCKED         # 32750 on every channel. Research (2026-12-02): the empty
#                                 channels the module saved hold 32750 on channels 1 to 5 too.
#                                 SquidManager gives a new sample 32767 on 1 to 5 (32750 on 6
#                                 to 8): about 0.9 cents higher, and the panel shows 50 for both


class TemplateError(ValueError):
    """The templates file can't be used as it is."""


def user_templates() -> list[Path]:
    """Where your templates are looked for, in the order they win, as device profiles are:
    squid_templates.yaml in each $FOURIER_DEVICES folder, then USER_TEMPLATES.
    FOURIER_DEVICES=none: [] (the package's only)."""
    dirs = user_devices_dirs()
    if not dirs:
        return []
    default = USER_DEVICES_DIR.expanduser()
    return [d / USER_TEMPLATES.name for d in dirs if d != default] + [USER_TEMPLATES.expanduser()]


def templates_path() -> Path:
    """The templates file in use: the first of yours that's there, else the package's."""
    return next((p for p in user_templates() if p.is_file()), TEMPLATES)


def where_to_edit() -> str:
    """Where to change the templates, for a message: your file, or where to start one."""
    used = templates_path()
    if used != TEMPLATES:
        return str(used)
    mine = user_templates()
    start = "start it as a copy of the package's, the file `fourier devices show squid_salmple` names"
    if not mine:
        return f"{USER_TEMPLATES} ({start}; it's read once FOURIER_DEVICES isn't none)"
    first = USER_TEMPLATES if mine[0] == USER_TEMPLATES.expanduser() else mine[0]
    return f"{first} ({start})"


@dataclass
class Template:
    name: str
    set: str                    # the folder after "Set "
    bank: str                   # info.txt's name before the number
    channels: dict[int, dict]   # channel 1-8: {role, choke, flags, quant, filter, filter_frequency}
    cv: dict[int, dict]         # CV input 1-3: {to: [channels], <param>: depth}

    @property
    def folder(self) -> str:
        return SF.SET_PREFIX + self.set

    def first_role(self) -> str:
        return self.channels[min(self.channels)]["role"]


def load_templates(path=None) -> list[Template]:
    """The templates (path, else templates_path()), checked; raises TemplateError with one line
    saying what's wrong and in which file."""
    path = Path(path) if path else templates_path()
    try:
        return _load_templates(path)
    except TemplateError as e:
        if path == TEMPLATES:
            raise TemplateError(f"{e}. To change the templates, put yours in {where_to_edit()}") \
                from None
        raise


def _load_templates(path: Path) -> list[Template]:
    try:
        doc = yaml.safe_load(path.read_text())
    except OSError as e:
        raise TemplateError(f"{path}: {e}") from None
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        where = f"{path}: line {mark.line + 1}" if mark else str(path)
        raise TemplateError(f"{where}: {getattr(e, 'problem', None) or e}") from None
    if not isinstance(doc, dict) or not doc:
        raise TemplateError(f"{path}: a mapping of templates")
    out, folders = [], set()
    for name, t in doc.items():
        where = f"{path}: {name}"
        if not isinstance(t, dict) or set(t) - {"set", "bank", "channels", "cv"}:
            raise TemplateError(f"{where}: give set, bank, channels and cv")
        sname, bank = str(t.get("set") or ""), str(t.get("bank") or "")
        if not sname.isascii() or not 0 < len(sname) <= SF.SET_NAME_MAX or "/" in sname:
            raise TemplateError(f"{where}: set {sname!r}: 1 to {SF.SET_NAME_MAX} ASCII characters")
        if sname.casefold() in folders:
            raise TemplateError(f"{where}: set {sname!r} is another template's")
        folders.add(sname.casefold())
        if not bank.isascii() or not 0 < len(bank) <= SF.INFO_CHARS - 3:
            raise TemplateError(f"{where}: bank {bank!r}: 1 to {SF.INFO_CHARS - 3} ASCII characters "
                                f"(the number takes 3)")
        chans = t.get("channels") or {}
        if not isinstance(chans, dict) or not chans:
            raise TemplateError(f"{where}: channels: at least one, 1 to {SF.CHANNELS}")
        for ch, c in chans.items():
            _check_channel(where, ch, c)
        cvs = t.get("cv") or {}
        if not isinstance(cvs, dict):
            raise TemplateError(f"{where}: cv: CV inputs 1 to 3")
        for inp, a in cvs.items():
            _check_cv(where, inp, a, chans)
        out.append(Template(str(name), sname, bank, dict(sorted(chans.items())),
                            dict(sorted(cvs.items()))))
    if len(out) + 1 > SF.MAX_SETS:
        raise TemplateError(f"{path}: {len(out)} templates; a stick takes {SF.MAX_SETS} bank sets "
                            f"with the default one")
    return out


def _check_channel(where, ch, c) -> None:
    if not isinstance(ch, int) or not 1 <= ch <= SF.CHANNELS or not isinstance(c, dict):
        raise TemplateError(f"{where}: channel {ch!r}: 1 to {SF.CHANNELS}, with its role")
    extra = set(c) - {"role", "choke", "flags", "quant", "filter", "filter_frequency"}
    if extra or c.get("role") not in ROLES:
        raise TemplateError(f"{where}: channel {ch}: role one of {', '.join(ROLES)}"
                            + (f"; unknown {sorted(extra)}" if extra else ""))
    if "choke" in c and (not isinstance(c["choke"], int) or not 1 <= c["choke"] <= SF.CHANNELS
                         or c["choke"] == ch):
        raise TemplateError(f"{where}: channel {ch}: choke another channel, 1 to {SF.CHANNELS}")
    if any(f not in FLAGS for f in c.get("flags") or ()):
        raise TemplateError(f"{where}: channel {ch}: flags from {', '.join(FLAGS)}")
    if "quant" in c and (c["quant"] not in QUANTS or ch not in QUANTIZED):
        raise TemplateError(f"{where}: channel {ch}: quant one of {', '.join(QUANTS)}, on "
                            f"channels 6 to 8")
    if "filter" in c and c["filter"] not in FILTERS:
        raise TemplateError(f"{where}: channel {ch}: filter one of {', '.join(FILTERS)}")
    f = c.get("filter_frequency", 99)
    if not isinstance(f, int) or not 0 <= f <= 99:
        raise TemplateError(f"{where}: channel {ch}: filter_frequency 0 to 99")


def _check_cv(where, inp, a, chans) -> None:
    if not isinstance(inp, int) or not 1 <= inp <= 3 or not isinstance(a, dict):
        raise TemplateError(f"{where}: cv {inp!r}: CV inputs 1 to 3")
    on = a.get("to")
    if not isinstance(on, list) or not on or any(c not in chans for c in on):
        raise TemplateError(f"{where}: cv {inp}: to: channels of this template")
    for p, d in a.items():
        if p == "to":
            continue
        if p not in PARAMS:
            raise TemplateError(f"{where}: cv {inp}: unknown parameter {p!r}")
        if not isinstance(d, int) or isinstance(d, bool) or not -99 <= d <= 99 or d == 0:
            raise TemplateError(f"{where}: cv {inp}: {p}: a depth from -99 to 99 other than 0")
        if p in ("speed", "pitch_shift") and any(c not in PITCHED for c in on):
            raise TemplateError(f"{where}: cv {inp}: {p} acts on channels 1 to 5 only")


# --- filling banks --------------------------------------------------------------------------

def _tuned(e: dict) -> bool:
    """A one-shot whose pitch the build knows, played at C: the manifest's retune (0 when it
    was already at C)."""
    return e.get("retune") is not None and not e.get("loop_row")


def _chord(e: dict) -> bool:
    return "chord" in " ".join(e.get("labels") or ()).lower() or "chord" in e["out"].lower()


def _bar_tempo(e: dict) -> float | None:
    t = e.get("bpm_bars") or e.get("bpm_fold") or e.get("bpm")
    return round(float(t), 1) if t else None


def _kits(man: dict) -> list[dict[str, str]]:
    """{role: master path} of each 00_KITS kit, in the sets' order, and for each role the
    master path its file came from (role + "_from")."""
    cats = {f"{c}/{e['out']}": (c, e) for c, cd in (man.get("categories") or {}).items()
            for e in cd.get("entries", [])}
    kits: dict[str, dict[str, str]] = {}
    for e in ((man.get("sets") or {}).get("KITS") or {}).get("entries", []):
        kit = kits.setdefault(e["family"], {})
        cat, src = cats.get(e.get("came_from") or "", (None, {}))
        role = {"KICKS": "kick", "SNARES": "snare", "CLAPS": "clap"}.get(cat or "")
        if cat == "HATS":
            role = "hat_open" if src.get("band") == "open" else "hat"
        if role and role not in kit:
            kit[role], kit[role + "_from"] = f"KITS/{e['out']}", e["came_from"]
    out = []
    for kit in kits.values():
        k = {}
        for role, picks in (("kick", ("kick",)), ("snare", ("snare", "clap")),
                            ("hat", ("hat", "hat_open"))):
            got = next((r for r in picks if r in kit), None)
            if got:
                k[role], k[role + "_from"] = kit[got], kit[got + "_from"]
        out.append(k)
    return out


def _hits(man: dict, first: str, came_from: str, have) -> list[str]:
    """A kit channel's hits: the kit's own, then the others of its family in the master (the
    same hat band), in the master's order, KIT_HITS at most."""
    cat, fam = came_from.split("/")[:2]
    entries = ((man.get("categories") or {}).get(cat) or {}).get("entries", [])
    own = next((e for e in entries if f"{cat}/{e['out']}" == came_from), {})
    open_ = own.get("band") == "open"
    more = [f"{cat}/{e['out']}" for e in entries if e["family"] == fam
            and f"{cat}/{e['out']}" != came_from and f"{cat}/{e['out']}" in have
            and (cat != "HATS" or (e.get("band") == "open") == open_)]
    return [first] + more[:KIT_HITS - 1]


def _runs(groups: list[list[str]], n: int) -> list[list[str]]:
    """Consecutive runs of n from each group, in order."""
    return [g[i:i + n] for g in groups for i in range(0, len(g) - n + 1, n)]


def fill(template: Template, man: dict, have) -> list[dict[int, list[str]]]:
    """The banks of a template: {channel: [master paths]} (several hits for a kit channel,
    one file for any other), at most SF.MAX_BANKS. have: the master paths the render holds a Pool
    file for."""
    entries = lambda c: [e for e in ((man.get("categories") or {}).get(c) or {}).get("entries", [])
                         if f"{c}/{e['out']}" in have]   # noqa: E731
    by_role: dict[str, list[int]] = {}
    for ch, spec in template.channels.items():
        by_role.setdefault(spec["role"], []).append(ch)
    first = template.first_role()
    # the bank units of the first role; the other roles are filled around them
    units: list[dict[int, list[str]]]
    if first == "break":
        tempos: dict[float, list[str]] = {}
        for e in entries("DRUMLOOPS"):
            t = _bar_tempo(e)
            if t:
                tempos.setdefault(t, []).append(f"DRUMLOOPS/{e['out']}")
        units = [{ch: [p] for ch, p in zip(by_role["break"], run)}
                 for run in _runs(list(tempos.values()), len(by_role["break"]))]
    elif first == "tonal":
        groups = []
        for c in TONAL:
            fams: dict[str, list[str]] = {}
            for e in entries(c):
                if _tuned(e):
                    fams.setdefault(e["family"], []).append(f"{c}/{e['out']}")
            groups += list(fams.values())
        units = [{ch: [p] for ch, p in zip(by_role["tonal"], run)}
                 for run in _runs(groups, len(by_role["tonal"]))]
    elif first in ("kick", "snare", "hat"):
        units = []
        for kit in _kits(man):
            if first not in kit or kit[first] not in have:
                continue
            units.append({ch: _hits(man, kit[r], kit[r + "_from"], have)
                          for r in ("kick", "snare", "hat") for ch in by_role.get(r, ())
                          if r in kit and kit[r] in have})
    else:
        raise TemplateError(f"{template.name}: a template's first channel is a break, tonal, "
                            f"kick, snare or hat")
    stabs = [f"STABS/{e['out']}" for e in entries("STABS") if _tuned(e)]
    rest = [(c, e) for c in TONAL if c != "STABS" for e in entries(c) if _tuned(e)]
    stabs += [f"{c}/{e['out']}" for c, e in rest if _chord(e)]
    stabs += [f"{c}/{e['out']}" for c, e in rest if not _chord(e)]
    banks = []
    for i, unit in enumerate(units[:SF.MAX_BANKS]):
        bank = dict(unit)
        chans = by_role.get("stab", [])
        if stabs and chans:
            for j, ch in enumerate(chans[:len(stabs)]):
                bank[ch] = [stabs[(i * len(chans) + j) % len(stabs)]]
        banks.append(dict(sorted(bank.items())))
    return banks


# --- channel settings -----------------------------------------------------------------------

def filter_raw(ui: int) -> int:
    """The stored filter frequency of a panel value 0 to 99 (SquidManager's
    getFilterFrequencyInternalValue: 99 is open, stored as 0)."""
    inv = 99 - ui
    return 0 if inv == 0 else 55 + (inv - 1) * 40


def break_cues(frames: int, markers) -> list[SM.CueSet]:
    """A break's cue sets in a bank: the whole loop first, then one per marker of its Pool
    file (the first at sample 0), each running to the next and the last to the end, as the
    Squid makes them (manual p.14, v108). SquidManager's import would leave a (0, 0, 0) set for
    a marker at 0, so the sets are made here."""
    whole = SM.CueSet(0, 0, 2 * frames)
    starts = sorted({0, *(m for m in markers if 0 <= m < frames)}) if markers else []
    ends = starts[1:] + [frames]
    return [whole] + [SM.CueSet(2 * a, 2 * a, 2 * b) for a, b in zip(starts, ends, strict=True)]


def hit_cues(lengths) -> list[SM.CueSet]:
    """One cue set per hit of hits laid end to end."""
    out, at = [], 0
    for n in lengths:
        out.append(SM.CueSet(2 * at, 2 * at, 2 * (at + n)))
        at += n
    return out


def empty_channel(ch: int) -> SM.SquidChannel:
    """An unused channel's settings (1 to 8): a new channel's, with no audio, at the speed the
    module saves. They match the module's own empty channel field by field, but for the
    attenuation of CV slots that are off."""
    s = SM.SquidChannel.new(ch - 1, 0)
    s.speed = SPEED
    return s


def channel(template: Template, ch: int, frames: int, cues=None) -> SM.SquidChannel:
    """Channel ch's settings (1 to 8): a new sample's at the speed the module saves, with cues
    as its cue sets (cue set 0 current; None: one set, the whole sample), then the template's."""
    c = template.channels[ch]
    s = SM.SquidChannel.new(ch - 1, frames)
    s.speed = SPEED
    if cues:
        s.cue_sets = list(cues)
    if "choke" in c:
        s.choke = c["choke"] - 1
    for f in c.get("flags") or ():
        s.channel_flags |= FLAGS[f]
    if "quant" in c:
        s.quant = QUANTS.index(c["quant"])
    if "filter" in c:
        s.filter_type = FILTERS[c["filter"]]
        s.filter_frequency = filter_raw(c.get("filter_frequency", 99))
    for inp, a in template.cv.items():
        if ch in a["to"]:
            for p, depth in a.items():
                if p != "to":
                    s.cv[(inp - 1, PARAMS[p])] = SM.CvAssign(
                        True, 0, depth if depth > 0 else 100 - depth)
    return s


# --- names ----------------------------------------------------------------------------------

def _shown(name: str, is_file: bool, shown: int) -> str:
    return (Path(name).stem if is_file else name)[:shown].casefold()


def alike(names, shown: int) -> list[list[str]]:
    """The groups of file names that look the same in their first `shown` characters."""
    seen: dict[str, list[str]] = {}
    for n in names:
        seen.setdefault(_shown(n, True, shown), []).append(n)
    return [sorted(v) for v in seen.values() if len(v) > 1]


def alike_note(rels, shown: int, what: str) -> str | None:
    """One line about the folders holding names, of files or of folders, that look alike in
    the `shown` characters a device shows ("kit-synth-drums-a" and "-b", "punchy" and
    "punchy-2"), given every file's path; None when there are none."""
    kids: dict[str, dict[str, bool]] = {}
    for r in rels:
        parts = str(r).split("/")
        for i, name in enumerate(parts):
            kids.setdefault("/".join(parts[:i]), {})[name] = i == len(parts) - 1
    hit = []
    for parent, names in sorted(kids.items()):
        seen: dict[str, list[str]] = {}
        for n, is_file in sorted(names.items()):
            seen.setdefault(_shown(n, is_file, shown), []).append(n)
        groups = [g for g in seen.values() if len(g) > 1]
        if groups:
            hit.append((parent, groups[0]))
    if not hit:
        return None
    f, g = hit[0]
    return (f"WARN {len(hit):,} {what}{' holds' if len(hit) == 1 else 's hold'} names that look alike "
            f"in the {shown} characters the device shows (e.g. {f or 'the top'}: {', '.join(g[:3])})")


# --- writing --------------------------------------------------------------------------------

def _slot(t: Template, ch: int, paths: list[str], stage: Path, pool: dict[str, str], markers_of,
          max_frames: int):
    """(samples, cue sets, file name) of one bank channel from its Pool files, max_frames at
    most: one file cut there, or a kit channel's hits end to end."""
    role = t.channels[ch]["role"]
    if len(paths) == 1:                         # one Pool file, cut to max_frames at most
        src = stage / pool[paths[0]]
        samples = SM.read_wav(src)[0][:max_frames]
        cues = break_cues(len(samples), markers_of(src)) if role == "break" else None
        return samples, cues, src.name
    parts: list = []
    for rel in paths:                           # a kit channel: its hits end to end
        y = SM.read_wav(stage / pool[rel])[0]
        if parts and sum(map(len, parts)) + len(y) > max_frames:
            break
        parts.append(y[:max_frames])
    return np.concatenate(parts), hit_cues(map(len, parts)), Path(pool[paths[0]]).name


def max_frames(device) -> int:
    """The frames a channel holds: the profile's audio.max_duration_s (11 s), never past
    SquidManager's limit (about 11.9 s), which a bank file can't pass."""
    if not device.max_duration_s:
        return SM.MAX_FRAMES
    return min(limit_frames(float(device.max_duration_s), SM.SAMPLE_RATE, SM.SAMPLE_RATE),
               SM.MAX_FRAMES)


def write_banks(master, stage, pool: dict[str, str], device, log=print, templates=None,
                budget=None) -> dict:
    """Every template's bank set into stage (the render being written), from the Pool files
    it already holds (pool: {master path: render path}). budget: the bytes the banks may take
    (render's --max-mb, less the Pool's files); the bank that would pass it is left out with
    every one after it, and a line says so. Returns {sets, banks, files, mb}."""
    if templates is None:
        path = templates_path()
        log(f"  bank set templates: {path}")
        templates = load_templates(path)
    room = max_frames(device)
    man = manifests.read(Path(master) / "manifest.json")
    stage = Path(stage)
    sets = banks = files = size = 0
    alike_banks = []
    spent = None                # the first bank the budget left out
    for t in templates:
        if spent:
            break
        filled = fill(t, man, set(pool))
        if not filled:
            log(f"  {t.folder}: nothing in the master fills a bank")
            continue
        empty: dict[int, int] = {}
        kept = 0
        for n, bank in enumerate(filled, 1):
            bdir = stage / t.folder / f"{SF.BANK_PREFIX}{n}"
            bdir.mkdir(parents=True)
            (bdir / SF.INFO_TXT).write_bytes(f"{t.bank} {n:02d}".encode("ascii"))
            names, n_files, n_bytes = [], 0, 0
            for ch, paths in bank.items():
                samples, cues, name = _slot(t, ch, paths, stage, pool, SM.wav_markers, room)
                dest = bdir / str(ch) / name
                dest.parent.mkdir()
                SM.write_wav(dest, samples, channel(t, ch, len(samples), cues))
                names.append(name)
                n_files += 1
                n_bytes += os.path.getsize(dest)
            for ch in range(1, SF.CHANNELS + 1):   # an unused one empty, at the bank's top
                if ch not in bank:              # (p.22's Chan-00x), so a LOAD clears the last bank's
                    dest = bdir / SF.CHANNEL_FILE.format(ch)
                    SM.write_wav(dest, np.zeros(0, np.int16), empty_channel(ch))
                    n_files += 1
                    n_bytes += os.path.getsize(dest)
            if budget is not None and size + n_bytes > budget:
                shutil.rmtree(bdir)
                spent = f"{t.folder}/{SF.BANK_PREFIX}{n}"
                break
            files, size, kept = files + n_files, size + n_bytes, kept + 1
            for chan in t.channels:
                if chan not in bank:
                    empty[chan] = empty.get(chan, 0) + 1
            if device.shown_name_length and alike(names, device.shown_name_length):
                alike_banks.append(f"{t.folder}/{SF.BANK_PREFIX}{n}")
        if not kept:
            (stage / t.folder).rmdir()
            continue
        sets += 1
        banks += kept
        log(f"  {t.folder}: {kept} bank{'' if kept == 1 else 's'}")
        for ch, k in sorted(empty.items()):
            log(f"  {t.folder}: channel {ch} ({t.channels[ch]['role']}) left empty in {k} of "
                f"{kept} banks: the master has nothing for it")
    if spent:
        log(f"  WARNING: --max-mb is spent, so the banks from {spent} on are left out")
    if alike_banks:
        log(f"  WARN {len(alike_banks):,} bank{' holds' if len(alike_banks) == 1 else 's hold'} names that "
            f"look alike in the {device.shown_name_length} characters the device shows "
            f"(e.g. {alike_banks[0]})")
    return dict(sets=sets, banks=banks, files=files, mb=size / 1024 / 1024)
