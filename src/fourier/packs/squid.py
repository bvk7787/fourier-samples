"""The Squid Salmple's bank sets, from your own lists of scenes: one bank set per template,
written into a squid_salmple render beside its Pool folder (packs/render.py). Fourier picks
nothing for a bank. The templates are yours, looked for as device profiles are:
squid_templates.yaml in each $FOURIER_DEVICES folder, then ~/.config/fourier/squid_templates.yaml
(FOURIER_DEVICES=none: none). With none, a render writes the Pool alone. The package's
config/squid_templates.yaml is one to copy and edit; its top explains the keys.

    Set Fourier/Bank 1/info.txt                "174 HARB"
    Set Fourier/Bank 1/1/B1acme_roll.wav       a sound of the scene, with its cue sets and the
    Set Fourier/Bank 1/2/B2acme_stomp.wav      layout's settings in its `busy` chunk

The file's `layout` gives every channel its role and settings and `cv` the one CV map, so a
channel and a CV input do the same in every bank. A template names a set, the layout's channels
it fills and, in `list:`, the file of scenes (packs/squid_list.py) that holds its banks.

The stick's own limits are devices/squid_facts.py's. Every bank fills all 8 channels: a channel
Fourier fills has its numbered folder, and any other is an empty file at the bank's top,
Bank N/chan-00N.wav, which the Squid loads when folder N doesn't exist (manual p.22). That is
how the module's own saves in the research hold an empty channel. Ours has no audio and a busy
chunk whose settings match theirs field by field, but for the attenuation of CV slots that are
off (0 in theirs, SquidManager's 99 in ours); it's 2048 bytes in SquidManager's layout (version
119) where theirs are 1900 in the older one (116). Loading the bank then clears what the last
one left in that channel, and a module save in either layout never sits behind a folder of
Fourier's. Every channel is written at speed 32750, the value the module saves.

A bank channel's file is named so the 8 characters the Squid shows tell the channels apart and
say what they hold: its role's letter (ROLE_LETTER) and channel number, then the sound's name.
The wavetables a Pool holds (packs/pool_prepare.py) are built here too (wavetable_audio).
"""
from __future__ import annotations

import os
import re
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

TEMPLATES = config_dir() / "squid_templates.yaml"                   # the package's, to copy
USER_TEMPLATES = USER_DEVICES_DIR.parent / "squid_templates.yaml"   # yours: ~/.config/fourier
ROLE_LETTER = {"break": "B", "shadow": "J", "shots": "Q", "atmos": "X", "tonal": "T"}
LOOPS = ("none", "loop", "zigzag", "gate", "zigzag_gate")     # busy chunk loop_mode 0 to 4
PANEL = ("level", "attack", "decay")    # panel 0 to 99, stored as 0 to 65535
CV_JACKS = 7                     # CV 1 to 3 on the panel, 4 to 7 an Axon expander's four
SHARED = ("layout", "cv")        # the file's keys every template draws on; any other is a template
FILTERS = {"off": 0, "lp": 1, "bp": 2, "notch": 3, "hp": 4}
QUANTS = ("off", "chromatic", "octave", "major", "minor", "harmonic_minor", "pentatonic_major",
          "pentatonic_minor", "lydian", "phrygian", "japanese", "root_fifth", "i_chord",
          "iv_chord", "v_chord")
FLAGS = {"cue_random": SM.CUE_RANDOM, "cue_stepped": SM.CUE_STEPPED, "no_gate": SM.NO_GATE}
PARAMS = {name: pid for pid, name in SM.CV_PARAM_NAMES.items()}
PITCHED = range(1, 6)           # speed and pitch shift: channels 1 to 5 (p.8)
QUANTIZED = range(6, 9)         # quantize: channels 6 to 8 (p.9)
SPEED = SM.SPEED_LOCKED         # 32750 on every channel. Research (2026-12-02): the empty
#                                 channels the module saved hold 32750 on channels 1 to 5 too.
#                                 SquidManager gives a new sample 32767 on 1 to 5 (32750 on 6
#                                 to 8): about 0.9 cents higher, and the panel shows 50 for both
# what a FAT32 or exFAT stick (p.19) can't hold in a folder name: these characters, or a
# name ending in a dot or space (Windows drops it). The folder is "Set <name>", so a device
# name Windows reserves (CON, NUL) is no problem there.
FAT_BAD = re.compile(r'[\\/:*?"<>|\x00-\x1f]|[. ]$')


class TemplateError(ValueError):
    """The templates file can't be used as it is."""


def user_templates() -> list[Path]:
    """Where your templates are looked for, in the order they win, as device profiles are:
    squid_templates.yaml in each $FOURIER_DEVICES folder, then USER_TEMPLATES.
    FOURIER_DEVICES=none: []."""
    dirs = user_devices_dirs()
    if not dirs:
        return []
    default = USER_DEVICES_DIR.expanduser()
    return [d / USER_TEMPLATES.name for d in dirs if d != default] + [USER_TEMPLATES.expanduser()]


def templates_path() -> Path | None:
    """The templates file in use: the first of yours that's there, else None (the Pool alone).
    TemplateError for one that's there and can't be read, a link to nothing included: a render
    without its sets would have the next `sync --delete` take them off the stick."""
    for p in user_templates():
        try:
            os.lstat(p)
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError as e:
            raise TemplateError(f"{p}: can't be read ({e.strerror})") from None
        if not p.is_file():
            what = f"a link to {os.readlink(p)}, which isn't there" if p.is_symlink() else "not a file"
            raise TemplateError(f"{p}: {what}. Put it back, or take it away for a render with no bank sets")
        return p
    return None


def where_to_edit() -> str:
    """Where to change the templates, for a message: your file, or where to start one."""
    mine = user_templates()
    if used := next((p for p in mine if os.path.lexists(p)), None):
        return str(used)
    start = f"start it as a copy of {TEMPLATES}"
    if not mine:
        return f"{USER_TEMPLATES} ({start}; it's read once FOURIER_DEVICES isn't none)"
    first = USER_TEMPLATES if mine[0] == USER_TEMPLATES.expanduser() else mine[0]
    return f"{first} ({start})"


@dataclass
class Template:
    name: str
    set: str                    # the folder after "Set "
    channels: dict[int, dict]   # channel 1-8: {role, choke, flags, quant, filter, filter_frequency}
    cv: dict[int, list[dict]]   # CV input 1-7: [{to: [channels], <param>: depth}]
    listed: dict                # its scenes, a bank each (squid_list.load)

    @property
    def folder(self) -> str:
        return SF.SET_PREFIX + self.set

    def by_role(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for ch, spec in self.channels.items():
            out.setdefault(spec["role"], []).append(ch)
        return out


def load_templates(path=None) -> list[Template]:
    """The templates (path, else yours; none when you have no file), checked; raises
    TemplateError with one line saying what's wrong and in which file."""
    from . import squid_list
    path = Path(path) if path else templates_path()
    if path is None:
        return []
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise TemplateError(f"{path}: {e}") from None
    except UnicodeDecodeError:
        raise TemplateError(f"{path}: save it as UTF-8 text") from None
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        where = f"{path}: line {mark.line + 1}" if mark else str(path)
        raise TemplateError(f"{where}: {getattr(e, 'problem', None) or e}") from None
    if not isinstance(doc, dict) or not doc:
        raise TemplateError(f"{path}: a mapping of templates")
    layout = doc.get("layout") or {}
    if not isinstance(layout, dict):
        raise TemplateError(f"{path}: layout: channels 1 to {SF.CHANNELS}, each with its role")
    for ch, c in layout.items():
        _check_channel(f"{path}: layout", ch, c)
    shared_cv = _cvs(f"{path}: cv", doc.get("cv"), layout)
    out: list[Template] = []
    folders: set[str] = set()
    for name, t in doc.items():
        if name in SHARED:
            continue
        where = f"{path}: {name}"
        if not isinstance(t, dict) or set(t) - {"set", "channels", "cv", "list"}:
            raise TemplateError(f"{where}: give set, channels, list and cv")
        sname = str(t.get("set") or "")
        if not sname.isascii() or not 0 < len(sname) <= SF.SET_NAME_MAX:
            raise TemplateError(f"{where}: set {sname!r}: 1 to {SF.SET_NAME_MAX} ASCII characters")
        if FAT_BAD.search(sname):
            raise TemplateError(f"{where}: set {sname!r}: a FAT32 stick can't hold that name (no "
                                f"\\ / : * ? \" < > | or control characters, and no trailing dot "
                                f"or space)")
        if sname.casefold() in folders:
            raise TemplateError(f"{where}: set {sname!r} is another template's")
        folders.add(sname.casefold())
        chans = t.get("channels") or {}
        if isinstance(chans, list):         # the layout's channels
            if not layout or any(c not in layout for c in chans) or len(set(chans)) != len(chans):
                raise TemplateError(f"{where}: channels: a list of the layout's channels"
                                    + ("" if layout else " (the file has no layout)"))
            chans = {c: layout[c] for c in chans}
        if not isinstance(chans, dict) or not chans:
            raise TemplateError(f"{where}: channels: at least one, 1 to {SF.CHANNELS}")
        for ch, c in chans.items():
            _check_channel(where, ch, c)
        roles: dict[str, list[int]] = {}
        for ch in sorted(chans):
            roles.setdefault(chans[ch]["role"], []).append(ch)
        if "break" not in roles:
            raise TemplateError(f"{where}: a scene needs a break channel")
        cvs = _template_cv(where, t, chans, shared_cv)
        if not isinstance(t.get("list"), str) or Path(t["list"]).name != t["list"]:
            raise TemplateError(f"{where}: list: the name of a file of scenes beside this one")
        out.append(Template(str(name), sname, dict(sorted(chans.items())), dict(sorted(cvs.items())),
                            squid_list.load(path.parent / t["list"], roles)))
    if not out:
        raise TemplateError(f"{path}: no templates, only {', '.join(SHARED)}")
    if len(out) + 1 > SF.MAX_SETS:
        raise TemplateError(f"{path}: {len(out)} templates; a stick takes {SF.MAX_SETS} bank sets "
                            f"with the default one")
    return out


def _template_cv(where, t, chans, shared_cv) -> dict[int, list[dict]]:
    """A template's CV map: its own, else the file's on the channels it has."""
    if "cv" in t:
        return _cvs(f"{where}: cv", t["cv"], chans)
    out = {}
    for inp, alist in shared_cv.items():
        mine = [dict(a, to=[c for c in a["to"] if c in chans]) for a in alist]
        if mine := [a for a in mine if a["to"]]:
            out[inp] = mine
    return out


def check_lists(device) -> None:
    """Stop with one line when a list names a release or a file that isn't there, or a break too
    long for a channel: asked before a render starts, since the banks come last."""
    from . import squid_list
    for t in load_templates():
        squid_list.check(t.listed, max_frames(device))


def _whole(v) -> bool:
    """A whole number, true and false aside (YAML's bools are ints to Python)."""
    return isinstance(v, int) and not isinstance(v, bool)


def _check_channel(where, ch, c) -> None:
    if not _whole(ch) or not 1 <= ch <= SF.CHANNELS or not isinstance(c, dict):
        raise TemplateError(f"{where}: channel {ch!r}: 1 to {SF.CHANNELS}, with its role")
    extra = set(c) - {"role", "choke", "flags", "quant", "filter", "filter_frequency", "e_trig",
                      "loop", "level", "attack", "decay", "xfade", "reverse"}
    if extra or c.get("role") not in ROLE_LETTER:
        raise TemplateError(f"{where}: channel {ch}: role one of {', '.join(ROLE_LETTER)}"
                            + (f"; unknown {sorted(extra)}" if extra else ""))
    if "choke" in c and (not _whole(c["choke"]) or not 1 <= c["choke"] <= SF.CHANNELS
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
    if not _whole(f) or not 0 <= f <= 99:
        raise TemplateError(f"{where}: channel {ch}: filter_frequency 0 to 99")
    for k in (*PANEL, "xfade"):
        if k in c and (not _whole(c[k]) or not 0 <= c[k] <= 99):
            raise TemplateError(f"{where}: channel {ch}: {k} 0 to 99 (the panel's)")
    if "loop" in c and c["loop"] not in LOOPS:
        raise TemplateError(f"{where}: channel {ch}: loop one of {', '.join(LOOPS)}")
    if "reverse" in c and not isinstance(c["reverse"], bool):
        raise TemplateError(f"{where}: channel {ch}: reverse true or false")
    if "e_trig" in c:
        e = c["e_trig"]
        if not (e in ("self", "out") or (_whole(e) and 1 <= e <= SF.CHANNELS)):
            raise TemplateError(f"{where}: channel {ch}: e_trig a channel 1 to {SF.CHANNELS}, "
                                f"self or out")
        if c.get("loop") in ("loop", "zigzag"):
            raise TemplateError(f"{where}: channel {ch}: e_trig fires when playback stops, and "
                                f"a {c['loop']} channel never stops")


def _cvs(where, cvs, chans) -> dict[int, list[dict]]:
    """CV inputs 1 to CV_JACKS, each one assignment or a list of them, checked."""
    if cvs is None:
        return {}
    if not isinstance(cvs, dict):
        raise TemplateError(f"{where}: CV inputs 1 to {CV_JACKS}")
    out = {}
    for inp, a in cvs.items():
        alist = a if isinstance(a, list) else [a]
        if not _whole(inp) or not 1 <= inp <= CV_JACKS or not alist:
            raise TemplateError(f"{where} {inp!r}: CV inputs 1 to {CV_JACKS}")
        for one in alist:
            _check_cv(where, inp, one, chans)
        out[inp] = list(alist)
    return out


def _check_cv(where, inp, a, chans) -> None:
    if not isinstance(a, dict):
        raise TemplateError(f"{where} {inp!r}: CV inputs 1 to {CV_JACKS}")
    on = a.get("to")
    if not isinstance(on, list) or not on or any(not _whole(c) or c not in chans for c in on):
        raise TemplateError(f"{where} {inp}: to: channels of this template")
    for p, d in a.items():
        if p == "to":
            continue
        if p not in PARAMS:
            raise TemplateError(f"{where} {inp}: unknown parameter {p!r}")
        if not _whole(d) or not -99 <= d <= 99 or d == 0:
            raise TemplateError(f"{where} {inp}: {p}: a depth from -99 to 99 other than 0")
        if p in ("speed", "pitch_shift") and any(c not in PITCHED for c in on):
            raise TemplateError(f"{where} {inp}: {p} acts on channels 1 to 5 only")


# --- the Pool's wavetables (pool_prepare) -----------------------------------------------------


def _tuned(e: dict) -> bool:
    """A one-shot whose pitch the build knows, played at C: the manifest's retune (0 when it
    was already at C)."""
    return e.get("retune") is not None and not e.get("loop_row")


def entries(man: dict, have, cat: str) -> list[dict]:
    """A category's manifest entries the render holds a Pool file for, in the master's order."""
    return [e for e in ((man.get("categories") or {}).get(cat) or {}).get("entries", [])
            if f"{cat}/{e['out']}" in have]


def in_turn(groups: list[list]) -> list:
    """Each group's first, then each one's second, and so on: a channel's banks go round the
    families (and categories) the master has, where taking them in order would spend the
    set's 99 banks on the first two or three."""
    out = []
    for i in range(max(map(len, groups), default=0)):
        out += [g[i] for g in groups if i < len(g)]
    return out


SHOT_FADE = 441                 # 10 ms, on a shot cut to its share of the channel


def wave_tables(man: dict, have) -> list[list[str]]:
    """WAVES files grouped into wavetables by the library folder they came from (one table's
    frames, or a folder of single cycles), each group's files in the order of their names'
    numbers; groups of two or more files first, then lone files, the families taken in turn.
    A family is the build's grouping of like-sounding files, and one folder's frames can land
    in several, so the folder makes the table."""
    def natural(e):
        name = os.path.basename(e.get("src") or e["out"])
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]
    groups: dict[str, list[dict]] = {}
    fam_of: dict[str, str] = {}
    for e in entries(man, have, "WAVES"):
        key = os.path.dirname(e.get("src") or e["out"])
        groups.setdefault(key, []).append(e)
        fam_of.setdefault(key, e["family"])
    tables = {k: [f"WAVES/{e['out']}" for e in sorted(es, key=natural)] for k, es in groups.items()}
    order = sorted(tables, key=lambda k: (len(tables[k]) < 2, k))
    by_fam: dict[str, list[list[str]]] = {}
    for k in order:
        by_fam.setdefault(fam_of[k], []).append(tables[k])
    return in_turn(list(by_fam.values()))


def wave_hints(man: dict) -> dict[str, tuple[int, bool]]:
    """{WAVES master path: (frame size its library name gives, or 0; whether its table stays
    stepped)}: a name like "Glass (4096x3)" or "Saw_512" says the frames' size; a gritty, bitcrushed or
    8-bit table keeps its steps when it's stretched to 64 frames (the steps are the sound),
    any other is interpolated."""
    out = {}
    for e in ((man.get("categories") or {}).get("WAVES") or {}).get("entries", []):
        src = e.get("src") or e["out"]
        m = (re.search(r"\((\d+)\s*x\s*\d+\)", src)
             or re.search(r"[_ -](256|512|1024|2048|4096)\.wav$", src, re.I))
        stepped = bool(re.search(r"grit|crush|8.?bit|lo.?fi", f"{e['family']} {src}", re.I))
        out[f"WAVES/{e['out']}"] = (int(m.group(1)) if m else 0, stepped)
    return out


# --- channel settings -----------------------------------------------------------------------

def panel_raw(ui: int) -> int:
    """The stored value (0 to 65535) of a level, attack or decay the panel shows as ui (0 to
    99): ALM's wavetable banks store level 20 as 13100, SquidManager's scale is 655.35 a step."""
    return min(65535, round(ui * 655.35))


def filter_raw(ui: int) -> int:
    """The stored filter frequency of a panel value 0 to 99 (SquidManager's
    getFilterFrequencyInternalValue: 99 is open, stored as 0)."""
    inv = 99 - ui
    return 0 if inv == 0 else 55 + (inv - 1) * 40


def break_cues(frames: int, markers) -> list[SM.CueSet]:
    """A break's cue sets in a bank: the whole loop first, then one per marker of its Pool
    file (squid_meta.break_cue_sets), each playing through to the loop's end: a trigger plays the break on from its slice until the
    next trigger or the choke, so sparse triggers keep the groove going."""
    return SM.break_cue_sets(frames, markers, through=True)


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
    for k in PANEL:
        if k in c:
            setattr(s, k, panel_raw(c[k]))
    if "xfade" in c:
        s.xfade = c["xfade"]
    if "loop" in c:
        s.loop_mode = LOOPS.index(c["loop"])
    if c.get("reverse"):
        s.reverse = 1
    if "e_trig" in c:                   # SquidManager: 0 off, 1 to 8 "> N", 9 On (the jack)
        s.e_trig = {"self": ch, "out": 9}.get(c["e_trig"], c["e_trig"])
    for inp, alist in template.cv.items():
        for a in alist:
            if ch in a["to"]:
                for p, depth in a.items():
                    if p != "to":
                        s.cv[(inp - 1, PARAMS[p])] = SM.CvAssign(
                            True, 0, depth if depth > 0 else 100 - depth)
    return s


# --- names ----------------------------------------------------------------------------------

def channel_name(role: str, ch: int, name: str) -> str:
    """A bank channel's file name: its role's letter and channel, then the sound's name
    ("B1amen_brother.wav", "T6ooh_e3.wav"), so the 8 characters the Squid shows (p.22)
    differ for every channel of a bank and give 6 to what it holds. A break's tempo is the
    bank's name's, so its channels don't spend the 8 on it. ASCII, as the Pool names are; two
    channels never differ in case alone."""
    return f"{ROLE_LETTER[role]}{ch}{name}"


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


CYCLE = 337                     # a wavetable cycle's samples: 44100 / 337 = 130.86 Hz, C3
#                                 (+0.6 cents), so a quantized channel plays in tune at 0 V (a
#                                 256-sample cycle, ALM's, plays F3 23 cents flat)
WT_FRAMES = 64                  # a wavetable's cycles, one cue set each (the most cue sets)
WT_PEAK = 0.89                  # -1 dBFS


SINGLE_MAX = 8192               # a WAVES file this short with no frame size is one cycle


def _frames(y: np.ndarray, size: int) -> list[np.ndarray]:
    """A WAVES file's single cycles: frames of size (its name's) when it's a whole number of
    them, give or take 2 samples (a "(128x10)" file of 1279); else the whole file when it's one
    cycle (SINGLE_MAX samples at most); else 2048-sample frames when it divides into them;
    else none."""
    n = len(y)
    if size:
        k = round(n / size)
        if k >= 1 and abs(n - k * size) <= 2:
            y = np.concatenate([y, np.repeat(y[-1:], k * size - n)]) if n < k * size else y[:k * size]
            return [y[i:i + size] for i in range(0, k * size, size)]
    if 0 < n <= SINGLE_MAX:
        return [y]
    if n % 2048 == 0:
        return [y[i:i + 2048] for i in range(0, n, 2048)]
    return []


def _cycle(frame: np.ndarray, n: int = CYCLE, repeats: int = 1) -> np.ndarray:
    """One cycle resampled to n samples, its harmonics kept (none past n's Nyquist), its DC
    removed: a periodic resample, so the cycle still joins end to start. repeats: the cycles
    the frame holds (_repeats), so the table plays at its pitch and not octaves up."""
    x = np.fft.rfft(np.asarray(frame, dtype=np.float64))[::repeats]
    out = np.zeros(n // 2 + 1, dtype=complex)
    k = min(len(x), len(out) - 1)
    out[1:k] = x[1:k]
    return np.fft.irfft(out, n) * (n * repeats / len(frame))


def _repeats(frames: list[np.ndarray], share: float = 0.99) -> int:
    """How many cycles every frame of a table holds: the largest k (2 to 16) for which each
    frame's energy sits in the k-th harmonics and their multiples (a frame of 2 or 4 periods,
    as some FM tables are cut); 1 when there's none."""
    specs = [np.abs(np.fft.rfft(np.asarray(f, dtype=np.float64))) ** 2 for f in frames]
    for s in specs:
        s[0] = 0
    for k in range(16, 1, -1):
        if all(s.sum() > 0 and s[k::k].sum() >= share * s.sum() for s in specs):
            return k
    return 1


def _centroid(c: np.ndarray) -> float:
    mag = np.abs(np.fft.rfft(c))
    return float((mag * np.arange(len(mag))).sum() / max(mag.sum(), 1e-12))


def wavetable_audio(ys: list[np.ndarray], hints: list[tuple[int, bool]],
                    n: int = CYCLE, frames: int = WT_FRAMES) -> tuple[np.ndarray, list[SM.CueSet]]:
    """A wavetable for a channel (ALM's recipe, their CC0 WT banks): `frames` single cycles of
    n samples end to end, one cue set each (start and loop at the cycle, end at its end), so a
    gate-looped channel plays one cycle as a held note and a channel that E-Triggers itself
    runs free, and CV on the cue set scans the table. ys: the folder's files in order, hints
    their (frame size, stepped). Cycles from loose single-cycle files are sorted dark to
    bright; a table's keep their order. Fewer cycles than `frames` are spread over the table:
    interpolated, or repeated when the table stays stepped (hints); more are picked evenly.
    A folder whose name gives a frame size is an authored table: its files keep their order.
    A table whose frames each hold 2 or more cycles (_repeats) is played at one cycle a frame."""
    per = [_frames(np.asarray(y, dtype=np.float64), size) for y, (size, _s) in zip(ys, hints, strict=True)]
    raw = [f for fs in per for f in fs]
    reps = _repeats(raw) if raw else 1
    cycles = [_cycle(f, n, reps) for f in raw]
    if not cycles:
        cycles = [_cycle(np.asarray(ys[0][:SINGLE_MAX], dtype=np.float64), n)]
    if all(len(fs) <= 1 for fs in per) and not any(z for z, _s in hints) and len(cycles) > 1:
        cycles.sort(key=_centroid)          # loose single cycles: dark to bright
    stepped = any(s for _z, s in hints)
    m = len(cycles)
    table = []
    for i in range(frames):
        pos = i * (m - 1) / max(1, frames - 1)
        lo = int(pos)
        if m >= frames:
            table.append(cycles[round(pos)])
        elif stepped or m == 1:
            table.append(cycles[i * m // frames])
        else:
            f = pos - lo
            table.append(cycles[lo] if lo + 1 >= m else cycles[lo] * (1 - f) + cycles[lo + 1] * f)
    y = np.concatenate(table)
    y = y / max(float(np.max(np.abs(y))), 1e-9) * WT_PEAK
    samples = np.round(y * 32767).astype(np.int16)
    return samples, [SM.CueSet(2 * i * n, 2 * i * n, 2 * (i + 1) * n) for i in range(frames)]


def max_frames(device) -> int:
    """The frames a channel holds: the profile's audio.max_duration_s (11 s), never past
    SquidManager's limit (about 11.9 s), which a bank file can't pass."""
    if not device.max_duration_s:
        return SM.MAX_FRAMES
    return min(limit_frames(float(device.max_duration_s), SM.SAMPLE_RATE, SM.SAMPLE_RATE),
               SM.MAX_FRAMES)


def write_banks(stage, device, log=print, budget=None) -> dict:
    """Every template's bank set into stage (the render being written). budget: the bytes the
    banks may take (render's --max-mb, less the Pool's files); the bank that would pass it is
    left out with every one after it, and a line says so. Returns {sets, banks, files, mb}."""
    from . import frozen, squid_list
    path = templates_path()
    if path is None:
        log(f"  no bank sets: put your templates in {where_to_edit()}")
        return dict(sets=0, banks=0, files=0, mb=0.0)
    log(f"  bank set templates: {path}")
    room = max_frames(device)
    stage = Path(stage)
    sets = banks = files = size = 0
    alike_banks = []
    spent = None                # the first bank the budget left out
    for t in load_templates(path):
        if spent:
            break
        find, heard = squid_list.check(t.listed, room), {}
        if held_set := t.listed["frozen"]:
            frozen.say_pinned(held_set, t.listed["changed"], t.listed["mine"], log)
        kept = 0
        for n, scene in enumerate(t.listed["scenes"], 1):
            bdir = stage / t.folder / f"{SF.BANK_PREFIX}{n}"
            bdir.mkdir(parents=True)
            (bdir / SF.INFO_TXT).write_bytes(squid_list.bank_name(scene).encode("ascii"))
            made = squid_list.bank(t, scene, find, room)
            heard[scene["name"]] = squid_list.heard(made)
            for ch, (name, samples, settings) in made.items():
                (bdir / str(ch)).mkdir()
                SM.write_wav(bdir / str(ch) / name, samples, settings)
            for ch in range(1, SF.CHANNELS + 1):   # an unused one empty, at the bank's top
                if ch not in made:              # (p.22's Chan-00x), so a LOAD clears the last bank's
                    SM.write_wav(bdir / SF.CHANNEL_FILE.format(ch), np.zeros(0, np.int16), empty_channel(ch))
            wavs = list(bdir.rglob("*.wav"))
            n_bytes = sum(map(os.path.getsize, wavs))
            if budget is not None and size + n_bytes > budget:
                shutil.rmtree(bdir)
                spent = f"{t.folder}/{SF.BANK_PREFIX}{n}"
                break
            files, size, kept = files + len(wavs), size + n_bytes, kept + 1
            if device.shown_name_length and alike([m[0] for m in made.values()], device.shown_name_length):
                alike_banks.append(f"{t.folder}/{SF.BANK_PREFIX}{n}")
        if held_set:
            frozen.say_heard(held_set, heard, log)
        if not kept:
            (stage / t.folder).rmdir()
            continue
        sets += 1
        banks += kept
        log(f"  {t.folder}: {kept} bank{'' if kept == 1 else 's'}")
    if spent:
        log(f"  WARNING: --max-mb is spent, so the banks from {spent} on are left out")
    if alike_banks:
        log(f"  WARN {len(alike_banks):,} bank{' holds' if len(alike_banks) == 1 else 's hold'} names that "
            f"look alike in the {device.shown_name_length} characters the device shows "
            f"(e.g. {alike_banks[0]})")
    return dict(sets=sets, banks=banks, files=files, mb=size / 1024 / 1024)
