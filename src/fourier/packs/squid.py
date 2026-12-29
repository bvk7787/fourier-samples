"""The Squid Salmple's bank sets: one bank set per template, written into a squid_salmple
render beside its Pool folder (packs/render.py). The templates are yours when you have them,
looked for as device profiles are: squid_templates.yaml in each $FOURIER_DEVICES folder, then
~/.config/fourier/squid_templates.yaml (FOURIER_DEVICES=none: none of yours). Otherwise they
are the package's (config/squid_templates.yaml, which `fourier devices show squid_salmple`
names). To change them, copy the package's to your folder and edit the copy.

    Set F-Brk/Bank 1/info.txt                  "B174 01"
    Set F-Brk/Bank 1/1/B1break_a.wav           a Pool file's audio and cue sets, and the
    Set F-Brk/Bank 1/2/B2break_b.wav           template's settings in its `busy` chunk

The file's `layout` gives every channel its role and settings and `cv` the one CV map, so a
channel and a CV input do the same in every set: a template lists the layout's channels it
fills. A template with `scenes: true` fills every channel of each bank with parts that go
together, and keeps its picks across releases (packs/squid_scenes.py); one with `list:` writes
the scenes of a list you made yourself (packs/squid_list.py); the others are parts bins, whose
banks may move between releases.

A bank file is the render's own Pool audio: already mono, 16-bit, 44.1 kHz and within the
profile's audio.max_duration_s (11 s). The stick's own limits are devices/squid_facts.py's. A
break's cue set 0 is the whole loop, so a loaded bank plays the whole break at 0 V, and a set
per 8th note (the Pool file's markers) follows it. A kit channel holds its hits end to end, each
hit a cue set. The template then sets choke, flags, quantize, filter and CV assignments.

A parts bin's banks follow from the master alone, so the same master always gives the same
banks, and a set stops at its `banks` (99 at most, manual p.19). The rules, per channel role:
  break             each bank's breaks are DRUMLOOPS files (not tops loops) of one tempo, the one
                    their bars are counted at (bpm_bars), and one length in bars (break_bars),
                    so choked channels swap in time and CV 1's cue set lands on one beat of
                    both; the ones left over share a bank with the nearest tempo within NEAR
                    and of their length, else go alone. A template's `bands` keep only breaks
                    within them. Banks are in tempo order, and past the cap each tempo keeps
                    banks in proportion to the units it has (spread): the ones with a break
                    rated Keep first, then its families in turn (varied); the render says
                    how many breaks didn't fit
  kick, snare, hat, clap, hat_open, tom, perc, cymbal
                    one kit per bank (squid_kits: the 00_KITS kits, then the kits the
                    build's kit plan makes past its count, each with an open hat, never one
                    an earlier kit already is), in that order, and in a bin of kits alone the
                    ones filling the most channels first; a kit without the template's snare
                    is skipped. Each channel holds one drum: a
                    snare channel the kit's snare (else its clap), a hat channel its closed
                    hat (else the open), the others the kit's own hit of their role, each
                    with its recorded takes (an MPC program's round robins, packs/mpc.py:
                    KITS entries whose take_of is the hit), KIT_TAKES in all, for a random
                    one on each trigger; a hit without takes plays alone. A cue set never
                    holds another drum. A kick channel holds the kit's kick, then kicks of
                    its family, up to KIT_HITS, the kit's own playing; all within the
                    profile's 11 s
  tonal             SYNTH, STABS and PIANO one-shots whose pitch the build knows, tuned to C (a
                    `retune` in the manifest, 0 when it was at C), the ones within REGISTER
                    first; with two tonal channels a bank's come from one family
  keys, pad, synth  PIANO, PADS or SYNTH one-shots alone, chosen as tonal's
  vox               VOX files
  texture           PADS and FX files
                    (tonal, vox and texture go round their categories and families in turn,
                    in_turn, so the 99 banks reach all of them; the render says how many of
                    each role didn't fit)
  atmos             PADS and FX files with no note the build tuned or their names give, no risers
                    or impacts: what is likely to loop under a tune in any key (_keyless)
  shots             SHOTS VOX one-shots of one family with FX impacts among them, end to end
  shadow            the bank's first break again, a cue set per 8th that stops at the next one,
                    so a random cue drops short pieces of the break under itself
  stab              such STABS one-shots, then such chords in SYNTH and PIANO, then the other
                    such SYNTH and PIANO one-shots, taken in turn across the banks
A template with a break channel has a bank per break unit; else one with a kit channel a bank
per kit; else a bank per unit of its longest role (for stabs, as many banks as their channels
take). Other roles, kits beside breaks too, fill their channels in turn and leave them empty
once the master has no more (a stab goes round again). Every bank fills all 8 channels: a
channel Fourier fills has its numbered folder, and any other is an empty file at the bank's
top, Bank N/chan-00N.wav, which the Squid loads when folder N doesn't exist (manual p.22).
That is how the module's own saves in the research hold an empty channel. Ours has no audio
and a busy chunk whose settings match theirs field by field, but for the attenuation of CV
slots that are off (0 in theirs, SquidManager's 99 in ours); it's 2048 bytes in
SquidManager's layout (version 119) where theirs are 1900 in the older one (116).
Loading the bank then clears what the last one left in that channel, and a module save in
either layout never sits behind a folder of Fourier's. Every channel is written at speed
32750, the value the module saves.

A bank channel's file is named so the 8 characters the Squid shows tell the channels apart and
say what they hold: its role's letter (ROLE_LETTER) and channel number, then the Pool file's
name: "B1amen_brother.wav", "S3snare_05.wav". A bank's name says its tempo ("D174 03") or its
kit ("909 07", KIT).
"""
from __future__ import annotations

import math
import os
import re
import shutil
from collections.abc import MutableSet
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from ..devices import squid_facts as SF
from ..devices import squid_meta as SM
from ..devices.convert import limit_frames
from ..devices.loader import USER_DEVICES_DIR, user_devices_dirs
from ..paths import config_dir
from . import manifests
from .sets import KIT_TAKES as KIT_TAKES

TEMPLATES = config_dir() / "squid_templates.yaml"                   # the package's
USER_TEMPLATES = USER_DEVICES_DIR.parent / "squid_templates.yaml"   # yours: ~/.config/fourier
ROLES = ("break", "kick", "snare", "hat", "clap", "hat_open", "tom", "perc", "cymbal", "tonal",
         "stab", "keys", "pad", "synth", "vox", "texture", "wavetable", "chops", "phrase", "sung",
         "riser", "impact", "crash", "rec", "shadow", "shots", "atmos")
HIT_ROLES = ("kick", "snare", "hat", "clap", "hat_open", "tom", "perc", "cymbal")
ROLE_LETTER = {"break": "B", "kick": "K", "snare": "S", "hat": "H", "clap": "L", "hat_open": "O",
               "tom": "M", "perc": "P", "cymbal": "Y", "tonal": "T", "stab": "C",
               "keys": "N", "pad": "D", "synth": "U",
               "vox": "V", "texture": "X", "wavetable": "W", "chops": "A", "phrase": "F",
               "sung": "G", "riser": "R", "impact": "I", "crash": "Z", "rec": "E",
               "shadow": "J", "shots": "Q",
               "atmos": "X"}        # the letters are used up: it shares texture's, its near twin
# the roles a scenes template can't hold: the scenes lock keeps picks by role (squid_scenes)
SAMPLER_ROLES = ("wavetable", "chops", "phrase", "sung", "riser", "impact", "crash", "rec")
LOOPS = ("none", "loop", "zigzag", "gate", "zigzag_gate")     # busy chunk loop_mode 0 to 4
PANEL = ("level", "attack", "decay")    # panel 0 to 99, stored as 0 to 65535
CV_JACKS = 7                     # CV 1 to 3 on the panel, 4 to 7 an Axon expander's four
SHARED = ("layout", "cv")        # the file's keys every template draws on; any other is a template
TEMPO = "{tempo}"                # in a bank name: the bank's tempo, "S174 03"
KIT = "{kit}"                    # in a bank name: the bank's kit, "909 07" (kit_short)
TONAL = ("SYNTH", "STABS", "PIANO")
CAT_ROLES = {"keys": "PIANO", "pad": "PADS", "synth": "SYNTH"}   # one category's tuned one-shots
TEXTURE = ("PADS", "FX")
# the master categories and sets a bank channel draws on: a category a profile leaves out of
# its Pool (paths.pool_categories) is still rendered for the banks when it's one of these
BANK_CATEGORIES = ("DRUMLOOPS", "KITS", "KICKS", "SNARES", "CLAPS", "HATS", "TOMS", "PERC",
                   "CYMBALS", *TONAL, *TEXTURE, "VOX", "WAVES")
TEXTURE_SHARE = {"PADS": 2, "FX": 1}     # a texture channel's files: two PADS to each FX
FILTERS = {"off": 0, "lp": 1, "bp": 2, "notch": 3, "hp": 4}
QUANTS = ("off", "chromatic", "octave", "major", "minor", "harmonic_minor", "pentatonic_major",
          "pentatonic_minor", "lydian", "phrygian", "japanese", "root_fifth", "i_chord",
          "iv_chord", "v_chord")
FLAGS = {"cue_random": SM.CUE_RANDOM, "cue_stepped": SM.CUE_STEPPED, "no_gate": SM.NO_GATE}
PARAMS = {name: pid for pid, name in SM.CV_PARAM_NAMES.items()}
PITCHED = range(1, 6)           # speed and pitch shift: channels 1 to 5 (p.8)
QUANTIZED = range(6, 9)         # quantize: channels 6 to 8 (p.9)
KIT_HITS = 8                    # hits in a kick channel, one cue set each
# (sets.KIT_TAKES: a snare or hat channel's hit and its recorded takes, at most)
NEAR = 0.03                     # breaks left over at two tempos this close share a bank
SCENES_DEFAULT = 16             # a scenes template's banks when it doesn't say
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
    bank: str                   # info.txt's name before the number; TEMPO is the bank's tempo
    channels: dict[int, dict]   # channel 1-8: {role, choke, flags, quant, filter, filter_frequency}
    cv: dict[int, list[dict]]   # CV input 1-7: [{to: [channels], <param>: depth}]
    scenes: bool = False        # every channel filled with parts that go together, picks locked
    banks: int = SF.MAX_BANKS   # the most banks it writes
    bands: list[tuple[float, float]] = field(default_factory=list)   # tempo bands (_bands)
    kit_tempos: dict[str, float] = field(default_factory=dict)       # scenes: _kit_tempos
    listed: dict | None = None  # your own scenes (squid_list.load), for a template with `list`

    @property
    def folder(self) -> str:
        return SF.SET_PREFIX + self.set

    def by_role(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for ch, spec in self.channels.items():
            out.setdefault(spec["role"], []).append(ch)
        return out

    def bank_name(self, n: int, tempo: float | None, kit: str | None = None,
                  taken: MutableSet[str] | None = None) -> str:
        """info.txt's name for bank n: "S174 03", "909 07". taken: the kit names the set's
        banks show so far, which the kit's (kit_short) keeps clear of and joins."""
        head = self.bank.replace(TEMPO, str(int(round(tempo))) if tempo else "")
        if KIT in head:
            room = SF.INFO_CHARS - 3 - len(head.replace(KIT, ""))
            short = kit_short(kit, room, taken or ())
            if taken is not None:
                taken.add(short)
            head = head.replace(KIT, short)
        return f"{head} {n:02d}"


def kit_short(name: str | None, room: int, taken=()) -> str:
    """A kit's name in room characters, for a bank name: without "kit-" and anything but
    letters and digits ("kit-acme-tape" is "acmet" in 5), else "kit". One taken by another
    bank of the set tries the name's last word ("tape"), then its first two letters and the
    last word's ("actap"), then a digit at the end, so two kits never read alike."""
    words = [w for w in re.split(r"[^a-z0-9]+", re.sub(r"^kit-", "", (name or "").lower())) if w]
    room = max(room, 1)
    tries = ["".join(words)[:room] or "kit"]
    if len(words) > 1:
        tries += [words[-1][:room], (words[0][:2] + words[-1])[:room]]
    for t in tries:
        if t not in taken:
            return t
    for d in range(2, 100):
        if len(str(d)) >= room:         # keep a letter: the bank name stays in its 8
            break
        t = tries[0][:room - len(str(d))] + str(d)
        if t not in taken:
            return t
    return tries[0]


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
    layout = doc.get("layout") or {}
    if not isinstance(layout, dict):
        raise TemplateError(f"{path}: layout: channels 1 to {SF.CHANNELS}, each with its role")
    for ch, c in layout.items():
        _check_channel(f"{path}: layout", ch, c)
    shared_cv = _cvs(f"{path}: cv", doc.get("cv"), layout)
    out, folders = [], set()
    for name, t in doc.items():
        if name in SHARED:
            continue
        where = f"{path}: {name}"
        if not isinstance(t, dict) or set(t) - {"set", "bank", "channels", "cv", "scenes", "banks",
                                                "bands", "kit_tempos", "list"}:
            raise TemplateError(f"{where}: give set, bank, channels and cv (and scenes, banks, "
                                f"bands, kit_tempos, or a list)")
        sname, bank = str(t.get("set") or ""), str(t.get("bank") or "")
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
        roles = {c["role"] for c in chans.values()}
        if "list" in t:
            out.append(_listed(path, where, name, sname, t, chans, _template_cv(where, t, chans, shared_cv)))
            continue
        shown = bank.replace(TEMPO, "999").replace(KIT, "x")
        if not shown.isascii() or not 0 < len(shown) <= SF.INFO_CHARS - 3:
            raise TemplateError(f"{where}: bank {bank!r}: 1 to {SF.INFO_CHARS - 3} ASCII characters "
                                f"(the number takes 3, a tempo 3)")
        if TEMPO in bank and "break" not in roles:
            raise TemplateError(f"{where}: bank {bank!r}: {TEMPO} needs a break channel")
        if KIT in bank and (not roles & set(HIT_ROLES) or "break" in roles
                            or bank.count(KIT) > 1):
            raise TemplateError(f"{where}: bank {bank!r}: {KIT} once, with kit channels and no "
                                f"break channel")
        cvs = _template_cv(where, t, chans, shared_cv)
        scenes = t.get("scenes", False)
        if not isinstance(scenes, bool):
            raise TemplateError(f"{where}: scenes: true or false")
        n = t.get("banks", SCENES_DEFAULT if scenes else SF.MAX_BANKS)
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= SF.MAX_BANKS:
            raise TemplateError(f"{where}: banks: 1 to {SF.MAX_BANKS}")
        bands = _bands(where, t.get("bands"), scenes, roles)
        kit_t = _kit_tempos(where, t.get("kit_tempos"), scenes)
        if scenes and roles & {*SAMPLER_ROLES, *CAT_ROLES}:
            raise TemplateError(f"{where}: scenes: a scene holds no "
                                f"{', '.join(sorted(roles & {*SAMPLER_ROLES, *CAT_ROLES}))} channel; "
                                f"give it a parts bin of its own")
        if "shadow" in roles and "break" not in roles:
            raise TemplateError(f"{where}: a shadow channel plays the bank's break, so it needs a "
                                f"break channel")
        if scenes and "break" not in roles:
            raise TemplateError(f"{where}: scenes: a scene's tempo is its breaks', so it needs a "
                                f"break channel")
        out.append(Template(str(name), sname, bank, dict(sorted(chans.items())),
                            dict(sorted(cvs.items())), scenes, n, bands, kit_t))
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


def _listed(path, where, name, sname, t, chans, cvs) -> Template:
    """A template whose banks are your own list of scenes (squid_list)."""
    from . import squid_list
    if set(t) - {"set", "channels", "cv", "list"}:
        raise TemplateError(f"{where}: a list names its own banks: give it set, channels, cv and list")
    if not isinstance(t["list"], str) or Path(t["list"]).name != t["list"]:
        raise TemplateError(f"{where}: list: the name of a file beside this one")
    out = Template(str(name), sname, "", dict(sorted(chans.items())), dict(sorted(cvs.items())))
    roles = out.by_role()
    if odd := set(roles) - {"break", "shadow", "shots", "atmos", "tonal"}:
        raise TemplateError(f"{where}: list: a listed scene holds no {', '.join(sorted(odd))} channel")
    if "break" not in roles:
        raise TemplateError(f"{where}: list: a scene needs a break channel")
    out.listed = squid_list.load(path.parent / t["list"], roles)
    out.banks = len(out.listed["scenes"])
    return out


def check_lists(device) -> None:
    """Stop with one line when a list names a release or a file that isn't there, or a break too
    long for a channel: asked before a render starts, since the banks come last."""
    from . import squid_list
    for t in load_templates():
        if t.listed:
            squid_list.check(t.listed, max_frames(device))


def _bands(where, bands, scenes, roles) -> list[tuple[float, float]]:
    """A template's tempo bands: the ranges a scenes set spreads its banks over, or the ones a
    parts bin with a break channel takes its breaks from."""
    if bands is None:
        return []
    ok = isinstance(bands, list) and bands and all(
        isinstance(b, list) and len(b) == 2 and all(isinstance(v, (int, float))
                                                    and not isinstance(v, bool) for v in b)
        and 0 < b[0] <= b[1] for b in bands)
    if not ok or not (scenes or "break" in roles):
        raise TemplateError(f"{where}: bands: tempo ranges [low, high] of a scenes template or "
                            f"of one with a break channel")
    return sorted((float(a), float(b)) for a, b in bands)


def _kit_tempos(where, kt, scenes) -> dict[str, float]:
    """A scenes template's kit_tempos: {a pattern on the kit's name: the tempo its kit suits},
    for kits whose packs give them none (kit_tempos())."""
    if kt is None:
        return {}
    ok = isinstance(kt, dict) and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for v in kt.values())
    if ok:
        try:
            for k in kt:
                re.compile(str(k))
        except re.error:
            ok = False
    if not ok or not scenes:
        raise TemplateError(f"{where}: kit_tempos: a scenes template's {{pattern on a kit's name: "
                            f"tempo}}")
    return {str(k): float(v) for k, v in kt.items()}


def _whole(v) -> bool:
    """A whole number, true and false aside (YAML's bools are ints to Python)."""
    return isinstance(v, int) and not isinstance(v, bool)


def _check_channel(where, ch, c) -> None:
    if not _whole(ch) or not 1 <= ch <= SF.CHANNELS or not isinstance(c, dict):
        raise TemplateError(f"{where}: channel {ch!r}: 1 to {SF.CHANNELS}, with its role")
    extra = set(c) - {"role", "choke", "flags", "quant", "filter", "filter_frequency", "e_trig",
                      "loop", "level", "attack", "decay", "xfade", "reverse"}
    if extra or c.get("role") not in ROLES:
        raise TemplateError(f"{where}: channel {ch}: role one of {', '.join(ROLES)}"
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


# --- what fills a channel -------------------------------------------------------------------

@dataclass
class Bank:
    """One bank: {channel: [master paths]} (several hits for a kit channel, one file for any
    other) and its tempo (its breaks', for the name)."""
    chans: dict[int, list[str]]
    tempo: float | None = None
    kit: str | None = None


def _tuned(e: dict) -> bool:
    """A one-shot whose pitch the build knows, played at C: the manifest's retune (0 when it
    was already at C)."""
    return e.get("retune") is not None and not e.get("loop_row")


def _chord(e: dict) -> bool:
    return "chord" in " ".join(e.get("labels") or ()).lower() or "chord" in e["out"].lower()


def bar_tempo(e: dict) -> float | None:
    t = e.get("bpm_bars") or e.get("bpm_fold") or e.get("bpm")
    return round(float(t), 1) if t else None


def entries(man: dict, have, cat: str) -> list[dict]:
    """A category's manifest entries the render holds a Pool file for, in the master's order."""
    return [e for e in ((man.get("categories") or {}).get(cat) or {}).get("entries", [])
            if f"{cat}/{e['out']}" in have]


def breaks(man: dict, have) -> list[tuple[str, float]]:
    """(master path, bar tempo) of every DRUMLOOPS file with a tempo, in the master's order,
    but tops loops (band "tops": hats and percussion without the kick and snare), which a
    choke would cut against the break beside them."""
    return [(f"DRUMLOOPS/{e['out']}", t) for e in entries(man, have, "DRUMLOOPS")
            if (t := bar_tempo(e)) and e.get("band") != "tops"]


def break_bars(man: dict, have, max_s: float | None = None) -> dict[str, float | None]:
    """{master path: bars} of the DRUMLOOPS files: how long each plays at its bar tempo, so a
    bank's choked pair is two loops of one length and CV 1's cue set lands on the same beat of
    both (each channel spreads 0 to 5 V over its own cue sets, manual p.14). A loop longer
    than max_s (the profile's audio.max_duration_s) counts the bars its Pool file keeps: the
    most that fit, down to a power of two (packs/render.loop_plan)."""
    out = {}
    for e in entries(man, have, "DRUMLOOPS"):
        b, t = e.get("bars"), bar_tempo(e)
        if b and t and max_s and float(b) * 240.0 / t > max_s:
            fit = int(max_s * t / 240.0 + 1e-9)
            b = float(1 << (fit.bit_length() - 1)) if fit > 0 else b
        out[f"DRUMLOOPS/{e['out']}"] = b
    return out


def in_bands(tempo: float, bands) -> bool:
    """Whether tempo is within one of bands (both ends in); with no bands, any tempo is."""
    return not bands or any(lo <= tempo <= hi for lo, hi in bands)


def near(a: float, b: float) -> bool:
    return abs(a - b) <= NEAR * min(a, b)


def break_units(items: list[tuple[str, float]], n: int,
                bars: dict[str, float | None] | None = None) -> list[tuple[float, list[str]]]:
    """(tempo, n breaks) units: runs of n at one tempo and one length (bars, when given), in
    the master's order; then the ones each left over, in tempo order, packed n at a time while
    the tempos stay NEAR the first one's and the lengths match, else alone. Every break is in
    one unit."""
    bars = bars or {}
    runs: dict[tuple[float, float | None], list[str]] = {}
    for p, t in items:
        runs.setdefault((t, bars.get(p)), []).append(p)
    units, left = [], []
    for (t, _b), ps in runs.items():
        k = len(ps) // n * n
        units += [(t, ps[i:i + n]) for i in range(0, k, n)]
        left += [(t, p) for p in ps[k:]]
    left.sort(key=lambda x: x[0])
    while left:
        t0, p0 = left.pop(0)
        unit = [p0]
        i = 0
        while i < len(left) and len(unit) < n and near(left[i][0], t0):
            if bars.get(left[i][1]) == bars.get(p0):
                unit.append(left.pop(i)[1])
            else:
                i += 1
        units.append((t0, unit))
    return units


def varied(units: list[tuple[float, list[str]]], src_of: dict[str, str | None],
           rated=frozenset()) -> list[tuple[float, list[str]]]:
    """units with each tempo's reordered for spread, which keeps a tempo's first ones: the
    units holding a break rated Keep (rated: sources) first, then the families taken in turn
    (in_turn), so a tempo's banks reach its families where the master's order would spend
    them on its first one or two."""
    out = []
    for t in sorted({u[0] for u in units}):
        mine = [u for u in units if u[0] == t]
        for keep in (True, False):
            fams: dict[str, list] = {}
            for u in mine:
                if any(src_of.get(p) in rated for p in u[1]) == keep:
                    fams.setdefault(u[1][0].split("/")[1], []).append(u)
            out += in_turn(list(fams.values()))
    return out


def spread(units: list[tuple[float, list[str]]], cap: int) -> list[tuple[float, list[str]]]:
    """At most cap units in tempo order. Past the cap each tempo keeps banks in proportion to
    the units it has, rounded as the running total goes (so tempos with a unit each spread
    evenly from the slowest to the fastest), and the tempos the library is full of fill the
    set where one bank a tempo gave most of it to tempos with a loop or two; a tempo's full
    units come before its partial ones."""
    groups: dict[float, list[tuple[float, list[str]]]] = {}
    for u in units:
        groups.setdefault(u[0], []).append(u)
    n = max((len(u[1]) for u in units), default=0)
    for t in groups:                    # full units first (stable)
        groups[t].sort(key=lambda u: len(u[1]) < n)
    order = sorted(groups)
    total = sum(len(g) for g in groups.values())
    if total <= cap:
        return [u for t in order for u in groups[t]]
    kept, run, was = {}, 0, 0
    for t in order:
        run += len(groups[t])
        now = (2 * cap * run + total) // (2 * total)    # cap * run / total, rounded half up
        kept[t], was = now - was, now
    return [u for t in order for u in groups[t][:kept[t]]]


@dataclass
class Kit:
    """A 00_KITS kit: each hit of it (role: [(KITS path, the master path it came from)]); a
    hit's recorded takes are no hits of their own (hit_takes)."""
    name: str
    hits: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    srcs: set[str] = field(default_factory=set)

    def first(self, role: str, exact: bool = False) -> tuple[str, str] | None:
        """The hit a kit channel plays: kick; snare, else clap; closed hat, else open; and
        the kit's own hit for any other role (a clap, open hat, tom, perc or cymbal channel).
        exact: the role's own hit only (a template with a clap channel beside its snare)."""
        backup = {} if exact else {"snare": ("snare", "clap"), "hat": ("hat", "hat_open")}
        for r in backup.get(role, (role,)):
            if self.hits.get(r):
                return self.hits[r][0]
        return None


ROLE_CAT = {"kick": "KICKS", "snare": "SNARES", "clap": "CLAPS", "hat": "HATS", "hat_open": "HATS",
            "tom": "TOMS", "perc": "PERC", "cymbal": "CYMBALS"}
PERC_WORD = re.compile(r"(?<![a-z])perc(?:ussion)?(?![a-z])")   # the drum rules leave "perc" out


def named_otherwise(role: str, path: str) -> bool:
    """Whether a kit hit's file name names another drum than its role's ("perc_zorbl_08" on a
    tom gate, "tom_qzv" on perc): the master filed it there, but a gate holds one drum, so it
    stays off (an unnamed hit is taken as filed)."""
    from .rules import drum_named
    stem = os.path.splitext(os.path.basename(path))[0].replace("_", " ").lower()
    named = drum_named(os.path.basename(path)) or ("PERC" if PERC_WORD.search(stem) else None)
    return bool(named) and named != ROLE_CAT[role]


def kits(man: dict) -> list[Kit]:
    """Each 00_KITS kit, in the sets' order."""
    cats = {f"{c}/{e['out']}": (c, e) for c, cd in (man.get("categories") or {}).items()
            for e in cd.get("entries", [])}
    out: dict[str, Kit] = {}
    for e in ((man.get("sets") or {}).get("KITS") or {}).get("entries", []):
        kit = out.setdefault(e["family"], Kit(e["family"]))
        if e.get("take_of"):
            continue
        cat, src = cats.get(e.get("came_from") or "", (None, {}))
        role = {"KICKS": "kick", "SNARES": "snare", "CLAPS": "clap", "TOMS": "tom",
                "PERC": "perc", "CYMBALS": "cymbal"}.get(cat or "")
        if cat == "HATS":
            role = "hat_open" if src.get("band") == "open" else "hat"
        if role and not named_otherwise(role, e["out"]):
            kit.hits.setdefault(role, []).append((f"KITS/{e['out']}", e["came_from"]))
            if e.get("src"):
                kit.srcs.add(e["src"])
    return list(out.values())


SQUID_KIT_ROLES = ("kick", "snare", "hat_closed", "hat_open")   # what a kit beyond 00_KITS must
#                     have: F-Drum's 4 and 6 are a choked hat pair, the offbeat house plays
SAME_KIT = 0.5                  # a plan kit sharing this much of its files with a kit before it
#                                 is that kit again (00_KITS' rytm kit, which the plan names another way)
KIT_TEMPO_LOOPS = 8             # a kit's packs need this many loops with a tempo to give it one


def squid_kits(man: dict, have, root=None) -> list[Kit]:
    """The kits the Squid's kit channels draw on: the 00_KITS kits (kits()), then the kits the
    build's kit plan makes past its KIT_COUNT, from packs with a kick, a snare and a closed and
    an open hat (sets._kit_plan with SQUID_KIT_ROLES; 00_KITS asks for 6 roles), up to a
    set's 99 banks, but for a kit whose files are mostly an earlier kit's (SAME_KIT). Their
    hits are the master's category files, which the render holds: they play at the pack's own
    level, where 00_KITS turns each slot to its role's. root: the
    master folder, so a slot passes over a file far under its role's level as 00_KITS does."""
    from . import sets
    out = kits(man)
    names = {k.name for k in out}
    took = [{m for hs in k.hits.values() for _p, m in hs} for k in out]   # each kit's master files
    plan, _progs = sets._kit_plan(man, root, count=SF.MAX_BANKS, required=SQUID_KIT_ROLES,
                                  min_roles=len(SQUID_KIT_ROLES))
    for name, pick in plan:
        if name in names or len(out) >= SF.MAX_BANKS:
            continue
        kit = Kit(name)
        for cat, e in pick:
            path = f"{cat}/{e['out']}"
            role = {"hat_closed": "hat"}.get(sets._role(cat, e) or "", sets._role(cat, e))
            if role and path in have and not named_otherwise(role, path):
                kit.hits.setdefault(role, []).append((path, path))
                kit.srcs.add(e["src"])
        mine = {m for hs in kit.hits.values() for _p, m in hs}
        if any(len(mine & t) >= SAME_KIT * len(mine) for t in took):
            continue
        if kit.first("kick") and kit.first("snare") and kit.first("hat"):
            out.append(kit)
            names.add(name)
            took.append(mine)
    return out


def kit_tempos(man: dict, kit_list: list[Kit],
               named: dict[str, float] | None = None) -> dict[str, float | None]:
    """{kit name: the median bar tempo of its packs' DRUMLOOPS and PHRASES}: a pack made for
    170 has its loops there, so a scene of that tempo can take its kit first (squid_scenes).
    A kit whose packs hold fewer than KIT_TEMPO_LOOPS such loops takes the tempo of the first
    pattern in named (a scenes template's kit_tempos) its name matches, else None."""
    import statistics

    from .curate import _pack_key2
    by_pack: dict[str, list[float]] = {}
    for c in ("DRUMLOOPS", "PHRASES"):
        for e in ((man.get("categories") or {}).get(c) or {}).get("entries", []):
            if (t := bar_tempo(e)) and e.get("src"):
                by_pack.setdefault(_pack_key2(e["src"]), []).append(t)
    out: dict[str, float | None] = {}
    for k in kit_list:
        ts = [t for p in sorted({_pack_key2(s) for s in k.srcs}) for t in by_pack.get(p, ())]
        out[k.name] = float(statistics.median(ts)) if len(ts) >= KIT_TEMPO_LOOPS else next(
            (v for pat, v in (named or {}).items() if re.search(pat, k.name)), None)
    return out


def kit_hits(man: dict, kit: Kit, role: str, have, exact: bool = False) -> list[str]:
    """A kit channel's hits. A kick channel: the kit's kick, its other kicks, then the others
    of its family in the master, KIT_HITS at most, each a cue set (the kit's own plays; pick
    another on the module). Any other: the kit's hit and its recorded takes (hit_takes), for
    the random cue set on each trigger; a hit without takes plays alone. A cue set only ever
    holds a take of the channel's one drum, never another drum: a snare and a tom are two
    gates, never a CV pick. exact: Kit.first's."""
    first = kit.first(role, exact)
    if not first or first[0] not in have:
        return []
    if role != "kick":
        return hit_takes(man, first[0], have)
    own = [p for p, _ in kit.hits.get("kick", ()) if p in have]
    cat, fam = first[1].split("/")[:2]
    es = ((man.get("categories") or {}).get(cat) or {}).get("entries", [])
    took = {c for _p, c in kit.hits.get("kick", ())}
    more = [f"{cat}/{e['out']}" for e in es if e["family"] == fam
            and f"{cat}/{e['out']}" not in took and f"{cat}/{e['out']}" in have]
    return (own + more)[:KIT_HITS]


def hit_takes(man: dict, kit_path: str, have) -> list[str]:
    """A kit hit (its KITS path) and its recorded takes there (KITS entries whose take_of is
    the hit, in the sets' order), KIT_TAKES at most, the ones the render holds. So a random
    cue set varies the hit, the way a round-robin kit plays, and never swaps it for another
    drum; a hit without takes plays alone."""
    takes = [f"KITS/{e['out']}" for e in ((man.get("sets") or {}).get("KITS") or {}).get("entries", [])
             if e.get("take_of") == kit_path]
    return [kit_path] + [p for p in takes if p in have][:KIT_TAKES - 1]


REGISTER = (36, 72)             # MIDI notes a tuned one-shot plays at best: C2 to C5, the 2 to 3
#                                 octaves channels 6 to 8 track V/Oct over (manual p.14)


def in_turn(groups: list[list]) -> list:
    """Each group's first, then each one's second, and so on: a channel's banks go round the
    families (and categories) the master has, where taking them in order would spend the
    set's 99 banks on the first two or three."""
    out = []
    for i in range(max(map(len, groups), default=0)):
        out += [g[i] for g in groups if i < len(g)]
    return out


def _families(man: dict, have, cats, keep=lambda e: True, key=None) -> list[list[str]]:
    """Each category's families (lists of master paths, in the master's order, else by key),
    the categories' families taken in turn: the first of each category, then the second..."""
    per_cat = []
    for c in cats:
        fams: dict[str, list[dict]] = {}
        for e in entries(man, have, c):
            if keep(e):
                fams.setdefault(e["family"], []).append(e)
        per_cat.append([[f"{c}/{e['out']}" for e in (sorted(es, key=key) if key else es)]
                        for es in fams.values()])
    return in_turn(per_cat)


def _register(e: dict) -> int:
    """0 when a tuned one-shot plays at C within REGISTER, 1 when its pitch is unknown, 2 when
    it is outside it: a sequence on channel 8 stays in one register from bank to bank."""
    if e.get("root_midi") is None:
        return 1
    note = round(float(e["root_midi"]) + float(e.get("retune") or 0))
    return 0 if REGISTER[0] <= note <= REGISTER[1] else 2


def tonal_units(man: dict, have, n: int, pairs_only: bool = False,
                cats=TONAL) -> list[list[str]]:
    """Units of n tuned one-shots of one family, the ones within REGISTER first, the families
    of cats (SYNTH, STABS and PIANO) taken in turn (in_turn); a family's last, shorter unit
    too unless pairs_only."""
    fams = _families(man, have, cats, _tuned, key=_register)
    return in_turn([[ps[i:i + n] for i in range(0, len(ps), n)
                     if not pairs_only or len(ps[i:i + n]) == n] for ps in fams])


ONE_WAY_RE = re.compile(r"(?<![a-z])(down(?!tempo|beat|town)|fall(s|er|ing)?(?![a-z])|ris(e|ing)(?![a-z])"
                        r"|impact|boom|sweep|whoosh)", re.I)
NOTE_RE = re.compile(r"(?<![A-Za-z0-9#])[A-G][#b]?(-?[0-8]|m|min|maj|minor|major)?(?![A-Za-z0-9#])")


def _keyless(e: dict) -> bool:
    """A sound likely to sit under any key: the build tuned it to no note, its name gives none
    ("C3", "F#min"), and it's none of FX's one-way moves (a riser, a fall, an impact), which a
    loop would repeat. The master keeps no other pitch, so a pad with an unnamed note can pass."""
    name = f"{e['family']} {os.path.basename(e['out'])}"
    return (e.get("root_midi") is None and not _tuned(e) and not RISER_RE.search(name)
            and not ONE_WAY_RE.search(name) and not NOTE_RE.search(name) and "fx.impact" not in (e.get("labels") or ()))


def singles(man: dict, have, role: str) -> list[str]:
    """A vox, texture or atmos channel's files: VOX, or PADS and FX, each category's families
    taken in turn (in_turn), and texture two PADS files to each FX one (TEXTURE_SHARE), so the
    channel is mostly pads with the odd riser or atmosphere. atmos: those with no pitch the
    build knows, and no risers, falls or impacts."""
    if role == "vox":
        return in_turn(_families(man, have, ("VOX",)))
    keep = _keyless if role == "atmos" else lambda e: True
    streams = [(in_turn(_families(man, have, (c,), keep)), TEXTURE_SHARE[c]) for c in TEXTURE]
    out: list[str] = []
    at = [0] * len(streams)
    while any(at[i] < len(ps) for i, (ps, _n) in enumerate(streams)):
        for i, (ps, n) in enumerate(streams):
            out += ps[at[i]:at[i] + n]
            at[i] += n
    return out


def stabs(man: dict, have) -> list[str]:
    out = [f"STABS/{e['out']}" for e in entries(man, have, "STABS") if _tuned(e)]
    rest = [(c, e) for c in TONAL if c != "STABS" for e in entries(man, have, c) if _tuned(e)]
    out += [f"{c}/{e['out']}" for c, e in rest if _chord(e)]
    return out + [f"{c}/{e['out']}" for c, e in rest if not _chord(e)]


CHOPS = 12                      # one-shot vocal chops a chops channel packs, one cue set each
IMPACTS = 8                     # impacts an impact channel packs, a random one a trigger
SHOTS = 12                      # a shots channel's hits, one cue set each: every third an impact
SHOT_FADE = 441                 # 10 ms, on a shot cut to its share of the channel
RISER_RE = re.compile(r"riser|uplift|build.?up|upsweep", re.I)
NOT_RISER_RE = re.compile(r"down|fall", re.I)


def _packs(fams: list[list[str]], n: int) -> list[list[str]]:
    """Each family's files n at a time, the families taken in turn."""
    return in_turn([[ps[i:i + n] for i in range(0, len(ps), n)] for ps in fams])


def shot_packs(man: dict, have) -> list[list[str]]:
    """A shots channel's files, bank by bank: VOX one-shots of one family, two to each FX impact
    (all of one family too, going round again when there are fewer). An impact comes second and
    _slot cuts each to a quarter of the channel, so both kinds are always there."""
    voices = _packs(_families(man, have, ("VOX",), lambda e: not e.get("loop_row")), SHOTS * 2 // 3)
    booms = _packs(_families(man, have, ("FX",), lambda e: "fx.impact" in (e.get("labels") or ())),
                   SHOTS // 3)
    if not voices or not booms:
        return voices or booms
    out = []
    for i, vs in enumerate(voices):
        bs = booms[i % len(booms)]
        out.append(in_turn([vs[0::2], bs[:max(1, len(vs) // 2)], vs[1::2]]))
    return out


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


def sampler_pool(man: dict, have, role: str, n: int) -> list[list[list[str]]]:
    """A sampler role's banks: for each bank, its n channels' files.
      wavetable  a WAVES folder's files (wave_tables), built into one table (wavetable_audio)
      chops      CHOPS VOX one-shots of one family, end to end, one cue set each
      phrase     a VOX loop, cut at its onsets (onset_cues)
      sung       a VOX one-shot whose pitch the build knows, tuned to C, within REGISTER first
      riser      an FX riser, its cue sets the last whole, half, quarter and 8th of it
      impact     IMPACTS FX impacts of one family, end to end
      crash      one CYMBALS crash, the same on every crash channel of the bank (one played
                 reversed into the other, by the template's e_trig and reverse)
    Families are taken in turn, so the banks go round the library. The role with the most
    banks makes the set's banks; one with fewer goes round again."""
    if role == "wavetable":
        tables = wave_tables(man, have)
        return [tables[i:i + n] for i in range(0, len(tables), n)]
    if role == "crash":
        crash = in_turn(_families(man, have, ("CYMBALS",), lambda e: "crash" in e["family"] or (
            "cymbal.crash" in (e.get("labels") or ())
            and "ride" not in f"{e['family']} {e['out']}".lower())))
        return [[[p]] * n for p in crash]
    if role == "shots":
        shots = shot_packs(man, have)
        return [shots[i:i + n] for i in range(0, len(shots), n)]
    if role in ("chops", "impact"):
        if role == "chops":
            fams = _families(man, have, ("VOX",), lambda e: not e.get("loop_row"))
        else:
            fams = _families(man, have, ("FX",), lambda e: "fx.impact" in (e.get("labels") or ()))
        packs = _packs(fams, CHOPS if role == "chops" else IMPACTS)
        return [packs[i:i + n] for i in range(0, len(packs), n)]
    if role == "phrase":
        got = in_turn(_families(man, have, ("VOX",), lambda e: bool(e.get("loop_row"))))
    elif role == "sung":
        got = in_turn(_families(man, have, ("VOX",), _tuned, key=_register))
    else:                               # riser
        got = in_turn(_families(man, have, ("FX",), lambda e: (
            bool(RISER_RE.search(f"{e['family']} {os.path.basename(e['out'])}"))
            and not NOT_RISER_RE.search(f"{e['family']} {os.path.basename(e['out'])}"))))
    return [[[p] for p in got[i:i + n]] for i in range(0, len(got), n)]


def add_shadows(role_chans: dict[str, list[int]], chans: dict[int, list[str]]) -> None:
    """Each shadow channel gets the bank's first break: it follows the break and is never a pick
    of its own."""
    lead = next((chans[c] for c in role_chans.get("break", ()) if chans.get(c)), None)
    for ch in role_chans.get("shadow", ()):
        if lead:
            chans[ch] = list(lead)


def fill(template: Template, man: dict, have, log=None, max_s: float | None = None,
         kit_list: list[Kit] | None = None, rated=frozenset()) -> list[Bank]:
    """A parts bin's banks, at most template.banks. have: the master paths the render holds a
    Pool file for. log: a line for what the cap left out. max_s: the profile's
    audio.max_duration_s, which decides a long break's bars (break_bars). kit_list: the kits
    (squid_kits), else squid_kits(man, have). rated: the sources rated Keep, whose breaks a
    break bin takes first (varied)."""
    if template.scenes:
        raise TemplateError(f"{template.name}: a scenes template fills with squid_scenes.fill")
    role_chans = template.by_role()
    cap = template.banks
    said = []
    # the bank units: breaks, else kits, else the longest role's (kits fill break banks)
    units: list[Bank] = []
    kit_chans: list[tuple[str, dict[int, list[str]]]] = []
    if any(r in role_chans for r in HIT_ROLES):
        # a kit needs the template's snare (else the hit on its lowest channel): a kit
        # without it is skipped, one without another hit leaves that channel empty
        need: list[str] = [r for r in ("snare",) if r in role_chans] or [
            min((r for r in HIT_ROLES if r in role_chans), key=lambda r: min(role_chans[r]))]
        # with a clap (open hat) channel of its own, the snare (closed hat) channel takes no
        # clap (open hat) in place of the kit's snare (closed hat): one drum on one channel
        exact = {"snare": "clap" in role_chans, "hat": "hat_open" in role_chans}
        for kit in (squid_kits(man, have) if kit_list is None else kit_list):
            if not all(kit_hits(man, kit, r, have, exact.get(r, False)) for r in need):
                continue
            kit_chans.append((kit.name, {ch: hits for r in HIT_ROLES for ch in role_chans.get(r, ())
                                         if (hits := kit_hits(man, kit, r, have, exact.get(r, False)))}))
        if "break" not in role_chans:   # a kit bin: the kits filling the most gates first
            kit_chans.sort(key=lambda kc: -len(kc[1]))
    if "break" in role_chans:
        items = [(p, t) for p, t in breaks(man, have) if in_bands(t, template.bands)]
        src_of = {f"DRUMLOOPS/{e['out']}": e.get("src") for e in entries(man, have, "DRUMLOOPS")}
        bs = varied(break_units(items, len(role_chans["break"]), break_bars(man, have, max_s)),
                    src_of, rated)
        kept = spread(bs, cap)
        lost = sum(len(u[1]) for u in bs) - sum(len(u[1]) for u in kept)
        if lost:
            said.append(f"{lost} break{'' if lost == 1 else 's'} didn't fit in its {cap} banks")
        units = [Bank(dict(zip(role_chans["break"], ([p] for p in ps))), t) for t, ps in kept]
        for bank, (_name, chans) in zip(units, kit_chans, strict=False):   # the kits in turn
            bank.chans.update(chans)
    else:
        units = [Bank(chans, kit=name) for name, chans in kit_chans]
    pools: dict[str, list[list[str]]] = {}
    if "tonal" in role_chans:
        pools["tonal"] = tonal_units(man, have, len(role_chans["tonal"]))
    for role, cat in CAT_ROLES.items():     # keys, pad, synth: one category's, tuned to C
        if role in role_chans:
            pools[role] = tonal_units(man, have, len(role_chans[role]), cats=(cat,))
    for role in ("vox", "texture", "atmos"):
        if role in role_chans:
            n = len(role_chans[role])
            got = singles(man, have, role)
            pools[role] = [got[i:i + n] for i in range(0, len(got), n)]
    st = stabs(man, have) if "stab" in role_chans else []
    # the sampler roles: per bank, each of the role's channels' files (sampler_pool)
    packs = {r: sampler_pool(man, have, r, len(role_chans[r])) for r in (*SAMPLER_ROLES, "shots")
             if r in role_chans and r != "rec"}
    # (a crash comes with what the bank is for: it never makes banks of its own)
    sizes = [len(p) for p in pools.values()] + [len(p) for r, p in packs.items()
                                                  if r != "crash" or len(packs) == 1]
    if st:
        sizes.append(math.ceil(len(st) / len(role_chans["stab"])))
    if not units and sizes:
        units = [Bank({}) for _ in range(max(sizes))]
    if not units and set(role_chans) == {"rec"}:    # a recording bin: its settings only
        units = [Bank({}) for _ in range(cap)]
    if len(units) > cap:
        units = units[:cap]
    for role, pool in pools.items():        # what each channel's role lost to the cap
        lost = sum(len(u) for u in pool[len(units):])
        if lost:
            said.append(f"{lost} {role} file{'' if lost == 1 else 's'} didn't fit in its "
                        f"{len(units)} banks")
    for role, pack in packs.items():
        lost = len({p for u in pack[len(units):] for ps in u for p in ps}) if role != "crash" else 0
        if lost:
            said.append(f"{lost} {role} file{'' if lost == 1 else 's'} didn't fit in its "
                        f"{len(units)} banks")
    for i, bank in enumerate(units):
        for role, pool in pools.items():
            if i < len(pool):
                bank.chans.update(zip(role_chans[role], ([p] for p in pool[i])))
        for role, pack in packs.items():      # a role with fewer goes round again (impacts
            if pack:                            # beside every riser, chops beside every phrase)
                bank.chans.update(zip(role_chans[role], pack[i % len(pack)]))
        stab_chs = role_chans.get("stab", [])
        for j, ch in enumerate(stab_chs[:len(st)]):
            bank.chans[ch] = [st[(i * len(stab_chs) + j) % len(st)]]
        add_shadows(role_chans, bank.chans)
        bank.chans = dict(sorted(bank.chans.items()))
    for line in said:
        if log:
            log(f"  {template.folder}: {line}")
    return units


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

def channel_name(role: str, ch: int, pool_name: str) -> str:
    """A bank channel's file name: its role's letter and channel, then the Pool file's name
    ("B1amen_brother.wav", "S3snare_05.wav"), so the 8 characters the Squid shows (p.22)
    differ for every channel of a bank and give 6 to what it holds. A break's tempo is the
    bank's name's, so its channels don't spend the 8 on it. ASCII, as the Pool names are; two
    channels never differ in case alone."""
    return f"{ROLE_LETTER[role]}{ch}{pool_name}"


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
          max_frames: int, hints=None):
    """(samples, cue sets, file name) of one bank channel from its Pool files, max_frames at
    most: one file cut there (a break's cue sets on its markers, a phrase's on its onsets, a
    riser's at its end), a wavetable built from its folder's files (hints: wave_hints), or a
    kit or chops channel's hits end to end."""
    role = t.channels[ch]["role"]
    if role == "wavetable":
        ys = [SM.read_wav(stage / pool[p])[0] for p in paths]
        table, sets = wavetable_audio(ys, [(hints or {}).get(p, (0, False)) for p in paths])
        return table, sets, channel_name(role, ch, Path(pool[paths[0]]).name)
    if len(paths) == 1:                         # one Pool file, cut to max_frames at most
        src = stage / pool[paths[0]]
        samples = SM.read_wav(src)[0][:max_frames]
        cues: list[SM.CueSet] | None = (break_cues(len(samples), markers_of(src)) if role == "break"
                else SM.break_cue_sets(len(samples), markers_of(src))[1:] or None if role == "shadow"
                else onset_cues(samples) if role == "phrase"
                else riser_cues(len(samples)) if role == "riser" else None)
        return samples, cues, channel_name(role, ch, src.name)
    parts: list = []
    for rel in paths:                           # a kit channel: its hits end to end
        y = SM.read_wav(stage / pool[rel])[0]
        if role == "shots" and len(y) > max_frames // 4:
            y = y[:max_frames // 4].copy()
            y[-SHOT_FADE:] = np.round(y[-SHOT_FADE:] * np.linspace(1, 0, SHOT_FADE)).astype(y.dtype)
        if parts and sum(map(len, parts)) + len(y) > max_frames:
            break
        parts.append(y[:max_frames])
    return (np.concatenate(parts), hit_cues(map(len, parts)),
            channel_name(role, ch, Path(pool[paths[0]]).name))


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


ONSET_GAP_S = 0.08              # a phrase's chops at least this far apart


def onset_cues(samples: np.ndarray, sr: int = SM.SAMPLE_RATE) -> list[SM.CueSet]:
    """A vocal phrase's cue sets: one from each onset (a word or syllable, sets._onsets) to the
    next, at most 64; CV picks one, a step walks them. None found: the whole phrase."""
    from .sets import _onsets
    y = np.asarray(samples, dtype=np.float32) / 32768.0
    ts = sorted({0, *(int(t * sr) for t in _onsets(y, sr))})
    starts: list[int] = []
    for a in ts:
        if a < len(y) and (not starts or a - starts[-1] >= ONSET_GAP_S * sr):
            starts.append(a)
    starts = starts[:SM.MAX_CUE_SETS]
    ends = [*starts[1:], len(y)]
    return [SM.CueSet(2 * a, 2 * a, 2 * b) for a, b in zip(starts, ends, strict=True)]


def riser_cues(frames: int) -> list[SM.CueSet]:
    """A riser's cue sets, every one ending at its end: the whole of it, then its last half,
    quarter and 8th, so CV picks how long the build is and every one lands where the riser
    E-Triggers its impact."""
    return [SM.CueSet(2 * (frames - frames // d), 2 * (frames - frames // d), 2 * frames)
            for d in (1, 2, 4, 8)]


def max_frames(device) -> int:
    """The frames a channel holds: the profile's audio.max_duration_s (11 s), never past
    SquidManager's limit (about 11.9 s), which a bank file can't pass."""
    if not device.max_duration_s:
        return SM.MAX_FRAMES
    return min(limit_frames(float(device.max_duration_s), SM.SAMPLE_RATE, SM.SAMPLE_RATE),
               SM.MAX_FRAMES)


def _bank_markers(master: Path, stage: Path, pool: dict[str, str], device):
    """The markers a bank reads of a Pool break: the file's, but for one with its own slice points (`cuts`)
    the beat grid any other break has. A bank's two breaks share CV 1, and only the grid keeps them in step."""
    from .render import _loop_entries, loop_plan
    own = {stage / pool[rel]: (e, master / rel) for p, e in _loop_entries(master).items()
           if e.get("cuts") and (rel := str(Path(p).relative_to(master))) in pool}

    def markers(src) -> tuple[int, ...]:
        if Path(src) not in own:
            return SM.wav_markers(src)
        e, path = own[Path(src)]
        plan = loop_plan(device, "DRUMLOOPS", {k: v for k, v in e.items() if k != "cuts"}, path)
        return tuple(plan.get("markers") or ())
    return markers


def check_prepared(templates, device) -> None:
    """Stop when a bank set that picks its own sounds would get ones paths.pool_prepare changed."""
    prep = sorted(set(device.pool_prepare or {}) & set(BANK_CATEGORIES))
    if prep and any(not t.listed for t in (load_templates() if templates is None else templates)):
        raise TemplateError(f"a bank set that fills itself draws on {', '.join(prep)}, "
                            f"which paths.pool_prepare changes: list its scenes, or leave them out of pool_prepare")


def write_banks(master, stage, pool: dict[str, str], device, log=print, templates=None,
                budget=None, scenes=None, rated=None, held=frozenset()) -> dict:
    """Every template's bank set into stage (the render being written), from the Pool files
    it already holds (pool: {master path: render path}). budget: the bytes the banks may take
    (render's --max-mb, less the Pool's files); the bank that would pass it is left out with
    every one after it, and a line says so. scenes: the scenes lock to start from
    (squid_scenes.load), rated: the sources rated Keep (squid_scenes.rated()), held: the master
    paths --max-mb left out of the Pool (a locked scene's pick of one stays locked). Returns
    {sets, banks, files, mb, scenes}, scenes the lock of the scene banks written: a scenes set
    the budget or the master left out keeps its locked scenes, and so do locked scenes past a
    lowered `banks`."""
    from . import frozen, squid_list, squid_scenes
    if templates is None:
        path = templates_path()
        log(f"  bank set templates: {path}")
        templates = load_templates(path)
    room = max_frames(device)
    check_prepared(templates, device)
    man = manifests.read(Path(master) / "manifest.json")
    stage = Path(stage)
    sets = banks = files = size = 0
    alike_banks = []
    spent = None                # the first bank the budget left out
    new_lock = squid_scenes.new_lock(device.device_id)
    kit_list = squid_kits(man, set(pool), master)
    hints = wave_hints(man)
    marks = _bank_markers(Path(master), stage, pool, device)
    for t in templates:
        if spent:
            if t.scenes and squid_scenes.pinned(scenes, t):
                new_lock["sets"][t.set] = squid_scenes.pinned(scenes, t)
            continue
        picks: list = []
        filled: list
        find, heard = None, {}
        if t.listed:
            find = squid_list.check(t.listed, room)
            filled = t.listed["scenes"]
            if held_set := t.listed["frozen"]:
                frozen.say_pinned(held_set, t.listed["changed"], t.listed["mine"], log)
        elif t.scenes:
            got = squid_scenes.fill(t, man, set(pool), squid_scenes.pinned(scenes, t),
                                    squid_scenes.rated() if rated is None else rated, log,
                                    held=held, max_s=device.max_duration_s, kit_list=kit_list)
            filled, picks = list(got), [s.keys for s in got]
        else:
            filled = fill(t, man, set(pool), log, max_s=device.max_duration_s, kit_list=kit_list,
                          rated=squid_scenes.rated() if rated is None else rated)
        if not filled:
            log(f"  {t.folder}: nothing in the master fills a bank")
            if t.scenes and squid_scenes.pinned(scenes, t):
                new_lock["sets"][t.set] = squid_scenes.pinned(scenes, t)
            continue
        empty: dict[int, int] = {}
        taken: set[str] = set()         # the kit names this set's banks show
        kept = 0
        for n, bank in enumerate(filled, 1):
            bdir = stage / t.folder / f"{SF.BANK_PREFIX}{n}"
            bdir.mkdir(parents=True)
            (bdir / SF.INFO_TXT).write_bytes(          # a kit bin's kits never read alike
                (squid_list.bank_name(bank) if find else
                 t.bank_name(n, bank.tempo, bank.kit, taken)).encode("ascii"))
            names, n_files, n_bytes = [], 0, 0
            if find:
                made = squid_list.bank(t, bank, find, room)
                heard[bank["name"]] = squid_list.heard(made)
            else:
                made = {}
                for ch, paths in bank.chans.items():
                    samples, cues, name = _slot(t, ch, paths, stage, pool, marks, room, hints=hints)
                    made[ch] = (name, samples, channel(t, ch, len(samples), cues))
            for ch, (name, samples, settings) in made.items():
                dest = bdir / str(ch) / name
                dest.parent.mkdir()
                SM.write_wav(dest, samples, settings)
                names.append(name)
                n_files += 1
                n_bytes += os.path.getsize(dest)
            for ch in range(1, SF.CHANNELS + 1):   # an unused one empty, at the bank's top
                if ch not in made:              # (p.22's Chan-00x), so a LOAD clears the last bank's
                    dest = bdir / SF.CHANNEL_FILE.format(ch)
                    rec = t.channels.get(ch, {}).get("role") == "rec"   # a recording buffer:
                    SM.write_wav(dest, np.zeros(0, np.int16),          # empty, with its settings
                                 channel(t, ch, 0) if rec else empty_channel(ch))
                    n_files += 1
                    n_bytes += os.path.getsize(dest)
            if budget is not None and size + n_bytes > budget:
                shutil.rmtree(bdir)
                spent = f"{t.folder}/{SF.BANK_PREFIX}{n}"
                break
            files, size, kept = files + n_files, size + n_bytes, kept + 1
            for chan in t.channels:
                if chan not in made and t.channels[chan]["role"] != "rec":
                    empty[chan] = empty.get(chan, 0) + 1
            if device.shown_name_length and alike(names, device.shown_name_length):
                alike_banks.append(f"{t.folder}/{SF.BANK_PREFIX}{n}")
        if t.listed and t.listed["frozen"]:
            frozen.say_heard(t.listed["frozen"], heard, log)
        if t.scenes:                    # a locked scene the budget or banks left out stays
            old = squid_scenes.pinned(scenes, t)
            new_lock["sets"][t.set] = picks[:kept] + old[kept:]
        if not kept:
            (stage / t.folder).rmdir()
            continue
        sets += 1
        banks += kept
        log(f"  {t.folder}: {kept} bank{'' if kept == 1 else 's'}")
        for ch, k in sorted(empty.items()):
            role = t.channels[ch]["role"]
            log(f"  {t.folder}: channel {ch} ({role}) left empty in {k} of {kept} banks: "
                + (f"their kit has no {role.replace('_', ' ')}" if role in HIT_ROLES
                   else "the master has nothing for it"))
    if spent:
        log(f"  WARNING: --max-mb is spent, so the banks from {spent} on are left out")
    if alike_banks:
        log(f"  WARN {len(alike_banks):,} bank{' holds' if len(alike_banks) == 1 else 's hold'} names that "
            f"look alike in the {device.shown_name_length} characters the device shows "
            f"(e.g. {alike_banks[0]})")
    return dict(sets=sets, banks=banks, files=files, mb=size / 1024 / 1024,
                scenes=new_lock if new_lock["sets"] else None)
