"""Derived sets in the master: copies of curated files grouped for playing,
beside the categories. Built after a whole build from its manifest.

  KITS/<kit>/    ready drum kits: one pack (and drum machine) each, kick / snare / clap /
                 closed and open hat / cymbal / toms / percussion;
                 every drum machine's best kit first. An acoustic pack with an MPC program
                 the build found (packs/mpc.py; its hits carry `program`, `program_role`
                 and `kit_takes` in the manifest) has that program's hits in their slots,
                 and its snare's and closed hat's recorded takes beside them (`take_of`:
                 the hit's KITS path); every other kit is the one it is without programs
  SLICE/<family>/  drum loops that slice cleanly on an equal 16th grid (the Digitakt 2
                 Slice machine's CREATE SLICE GRID, the M8's even slices), not swung
  loops.csv      every drum loop's tempo, bars, swing and slice verdict
  phrases.csv    every phrase's tempo and the key its pack states (packs/keys.py)

Renders number them 00_KITS / 00_SLICE (curate_config.DERIVED_DIRS). The manifest lists
them under "sets" (not "categories"), so category rules don't apply to the copies. SLICE
files are byte-identical to the curated file they came from; a kit file is too, or that
file turned down to its role's level (KIT_LEVEL_DB, `gain_db` in the manifest). A take is
turned down by its hit's gain, so a hit and its takes play at one level.
"""
from __future__ import annotations

import csv
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..digest import md5_file
from ..metadata.names import KICK_WORD, tom_beside
from ..settings import for_module as _for_module
from .limits import SLICE_BARS as SLICE_BARS   # (verify holds SLICE to it too)
from . import manifests

_setting = _for_module("sets")   # a setting: fourier/settings.py SETTABLE

# a build always adds 00_KITS and 00_SLICE
SLICE_STEP = 16            # slices per bar (16ths)
SLICE_MAX = _setting("SLICE_MAX", 64,
    "The most slices a 00_SLICE loop gets (the devices knob).")   # the Digitakt 2's largest grid (p.99)
SLICE_TOL_S = 0.010        # an onset this close to a slice start counts as on it
SLICE_READY = 0.80         # share of slices that start on a hit or hold none
SLICE_MIN_HITS = 0.125     # ...and at least this share start on a hit: 2 a bar (not a crash or FX loop)
# (SLICE_BARS, 1, 2 or 4 bars for 16ths on a 64-slice grid: limits.py)
SLICE_BAR_ERR = 0.1        # ...and whole bars (beats off), so the grid lines up
SWING_FLAG = 56.0          # swing % (MPC-style) from which a loop is "swung"
KIT_COUNT = 24             # kits kept: acoustic kits, then drum machines, then the most complete packs
# Kits (so the sets don't lean too hard on particular drum machines, the library's
# acoustic kits come first): every acoustic kit
# pack that has the parts comes first (each gets its slots pinned into the build, see
# curate.gate._kit_source_pins), then at most KIT_MACHINE_MAX drum machines, then pack kits.
KIT_ACOUSTIC_PACKS = _setting("KIT_ACOUSTIC_PACKS", re.compile(r"(?!)", re.I),
    "Acoustic drum-kit packs (a regex on the pack name), whose kits come first in 00_KITS.")
KIT_ACOUSTIC_MAX = 10
KIT_MACHINE_MAX = 10
KIT_NAME_DROP = {"the", "sample", "samples", "pack", "kit", "kits", "by"}
KIT_GENERIC = {"presets", "samples", "sample-pack", "kits", "drums", "one-shots", "oneshots", "wav"}
KIT_ROLES = ("kick", "snare", "clap", "hat_closed", "hat_open", "cymbal", "tom", "perc")
KIT_REQUIRED = ("kick", "snare", "hat_closed", "hat_open")
KIT_PER_ROLE = {"tom": 2, "perc": 2}
KIT_TAKES = 4              # a program kit's hit and its recorded takes, at most (packs/mpc.py)
# Kit levelling (kits play at one common level): every drum one-shot is
# peak-normalized, so a kit's short-term level depends on the pack, and a kick can sit as
# loud as the loops' peaks. Each kit slot is turned down to its role's
# loudness (the loudest 75 ms window, curate's LEVEL_WINDOW_MS; set low, so most slots are
# turned down to it), so every kit plays at one level with one balance. Only down: the files
# already peak at -1 dBFS, so a slot quieter than its target stays as it is.
KIT_LEVEL_DB = {"kick": -9.0, "snare": -13.0, "clap": -14.0, "hat_closed": -16.0,
                "hat_open": -15.0, "cymbal": -16.0, "tom": -11.0, "perc": -15.0}
# ...and a slot can't be turned up: a candidate more than this under its role's level (a soft
# velocity layer, a quiet take) fills the slot only when the pack has no louder one
KIT_UNDER_DB = 6.0


# ---------------------------------------------------------------------------
# Slice metrics (per exported drum loop)
# ---------------------------------------------------------------------------
ONSET_MIN_RISE_DB = 3.0     # an onset's envelope rises at least this much within 2 ms


def _onsets(y, sr):
    """Attack times (s): librosa onsets refined to the steepest rise of the 0.5 ms envelope
    near each (the point 30% of the way up that rise), plus a hit at 0 when the file opens
    loud and the detector missed it. Refining by the rise, not by the first sample at 30% of
    the window's peak, keeps a hit over a ringing ride or cymbal from reading 25-35 ms early
    (which would rotate a ride loop or a break that is on its grid)."""
    import librosa
    hop = 64
    env = librosa.onset.onset_strength(y=y.astype("float32"), sr=sr, hop_length=hop, center=False)
    fr = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=hop, units="frames")
    w = max(1, int(sr * 0.0005))
    k = max(1, int(sr * 0.002))
    lev = np.sqrt(np.convolve(y * y, np.ones(w) / w, "same"))
    ldb = 20 * np.log10(lev + 1e-7)
    out = []
    for f in fr:
        s0, s1 = max(k, int((f - 12) * hop)), min(len(y), int((f + 12) * hop) + 2048)
        if s1 - s0 < 2:
            continue
        rise = ldb[s0:s1] - ldb[s0 - k:s1 - k]
        i = s0 + int(np.argmax(rise))                                 # end of the steepest 2 ms rise
        if rise[i - s0] < ONSET_MIN_RISE_DB:                          # no attack to place here
            continue
        lo, hi = float(lev[i - k]), float(lev[i])
        j = i - k + int(np.argmax(lev[i - k:i + 1] >= lo + 0.3 * (hi - lo)))
        out.append(j / sr)
    out = sorted(out)
    out = [t for n, t in enumerate(out) if n == 0 or t - out[n - 1] > 0.005]   # one per hit
    w = max(1, int(sr * 0.01))
    if len(y) > w and (not out or out[0] > 0.015):
        head = float(np.sqrt(np.mean(y[:w] ** 2)))
        body = float(np.sqrt(np.mean(y ** 2)))
        if body > 0 and head >= body * 10 ** (-12 / 20):
            out.insert(0, 0.0)
    return np.array(sorted(out))


def slice_metrics(path, bpm):
    """{bars, slice_clean, swing} for a drum loop at its tempo, or {} when it can't be judged.
    slice_clean: share of equal 16th slices (at most SLICE_MAX) that start on a hit or hold
    none; slice_hits: share that start on a hit; swing: MPC-style swing % of the offbeat 16ths (50 = straight)."""
    import soundfile as sf
    if not bpm:
        return {}
    try:
        y, sr = sf.read(str(path), always_2d=True)
    except Exception:
        return {}
    y = y.mean(axis=1)
    dur = len(y) / sr
    exact = dur * bpm / 60.0
    beats = int(round(exact))
    if beats <= 0:
        return {}
    on = _onsets(y, sr)
    n = int(min(SLICE_MAX, max(1, beats * SLICE_STEP // 4)))
    edges = np.arange(n) * dur / n
    good = hits = 0
    for i, e in enumerate(edges):
        nxt = edges[i + 1] if i + 1 < n else dur
        near = on[np.abs(on - e) <= SLICE_TOL_S] if len(on) else on
        inside = on[(on > e + SLICE_TOL_S) & (on < nxt - SLICE_TOL_S)] if len(on) else on
        if len(near) or not len(inside):
            good += 1
        hits += bool(len(near))
    six = dur / beats / 4
    sw = None
    if len(on) >= 8:
        idx = np.round(on / six).astype(int)
        dev = on / six - idx
        odd, even = dev[(idx % 2) == 1], dev[(idx % 2) == 0]
        if len(odd) >= 3:
            # the offbeat 16ths' delay against the on-beat ones: a loop whose hits are all
            # late (cut early) isn't swung
            base = float(np.median(even)) if len(even) >= 3 else 0.0
            sw = round(50.0 * (1.0 + float(np.median(odd)) - base), 1)
            if sw < 45.0:
                sw = None          # offbeats "early" by that much is a misread, not swing
    return {"bars": round(beats / 4, 2), "slice_clean": round(good / n, 3),
            "slice_hits": round(hits / n, 3), "swing": sw,
            "bar_err": round(abs(exact - beats), 3)}


# ---------------------------------------------------------------------------
# Sets
# ---------------------------------------------------------------------------
def slice_ready(e):
    """A drum loop for 00_SLICE: cleanly sliceable on a 16th grid, busy enough to chop
    (SLICE_MIN_HITS), straight, whole bars, and 1, 2 or 4 bars long (SLICE_BARS)."""
    hits = e.get("slice_hits")
    return ((e.get("slice_clean") or 0) >= SLICE_READY and (e.get("swing") or 50.0) < SWING_FLAG
            and (1.0 if hits is None else hits) >= SLICE_MIN_HITS
            and e.get("bars") in SLICE_BARS and (e.get("bar_err") or 0.0) <= SLICE_BAR_ERR)


def _copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)            # same volume: no extra space
    except OSError:
        shutil.copy2(src, dst)


def kit_level_db(y, sr):
    """A kit slot's level as it plays: the loudest window of a level-keeping mono downmix
    (for stereo, about the channels' own level). The plain L+R average reads a wide hat or
    crash up to 3 dB quiet, so its slot would play over its role on a mono device."""
    from .curate import _short_term_db          # (its downmix: curate.audio._level_mono)
    if not y.size:
        return float("-inf")
    return _short_term_db(np.asarray(y), sr)


def kit_gain_db(y, sr, role):
    """The cut (dB, <= 0) that brings a kit slot to its role's level; 0 when it's already
    at or under it."""
    t = KIT_LEVEL_DB.get(role)
    st = kit_level_db(y, sr)
    if t is None or not np.isfinite(st) or st <= t:
        return 0.0
    return round(float(t - st), 2)


def _write_kit_file(src, dst, role, gain=None):
    """Copy src to dst at its role's level (or turned by `gain`, dB, when given: a take at its
    hit's); returns the gain applied (dB)."""
    import soundfile as sf
    y, sr = sf.read(str(src), always_2d=True)
    g = kit_gain_db(y, sr, role) if gain is None else float(gain)
    if g == 0.0:
        _copy(src, dst)
        return 0.0
    dst.parent.mkdir(parents=True, exist_ok=True)
    out = y * (10 ** (g / 20.0))
    sf.write(str(dst), out if out.shape[1] > 1 else out[:, 0], sr, subtype=sf.info(str(src)).subtype)
    return g


def _role(cat, e):
    band = e.get("band")
    return {"KICKS": "kick", "SNARES": "snare", "CLAPS": "clap", "CYMBALS": "cymbal",
            "TOMS": "tom", "PERC": "perc",
            "HATS": "hat_open" if band == "open" else "hat_closed"}.get(cat)


def _slug(s):
    from .curate_config import PACK_SUFFIX_RE
    s = re.sub(r"\b(?:" + PACK_SUFFIX_RE.pattern + r")\b", "", s.lower(), flags=re.I)
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def kit_name(pack, mach):
    """'kit-<machine>-<pack>' without repeats: the machine alone when the pack is named for
    it ("909 Kit"), the vendor when the pack's own name is generic or long
    ("Vendor A/Presets", or a pack name of many words)."""
    if pack == "*":
        return f"kit-{_slug(mach)}" if mach else "kit"
    vendor, _, name = pack.partition("/")
    toks = [t for t in _slug(name or vendor).split("-") if t not in KIT_NAME_DROP]
    ns = "-".join(toks)
    if len(ns) > 30 and not mach:
        # a long pack name keeps its first words
        while len("-".join(toks)) > 24 and len(toks) > 1:
            toks.pop()
        ns = "-".join(toks)
    if not ns or ns in KIT_GENERIC or len(ns) > 30:
        ns = _slug(vendor)
    m = _slug(mach) if mach else ""
    if m:
        # drop pack words spelling the machine another way ("drumtrax", "lindrum"; a model
        # like "lm1" stays)
        from difflib import SequenceMatcher
        ns = "-".join(t for t in ns.split("-")
                      if t and SequenceMatcher(None, t, m).ratio() < 0.8)
    base = "-".join(x for x in ("kit", m, ns) if x)
    return re.sub(r"-+", "-", base)[:40].strip("-")


# what a file's name must say to fill a kit slot (when the pack has such a file; else any
# file of the role's category): no tom as the kick, no tambourine as the closed hat
_W = lambda p: re.compile(p, re.I)
ROLE_NAME = {
    "kick": (_W(KICK_WORD), _W(rf"(?<![a-z])(?:lt|mt|ht)(?![a-z])|{tom_beside(KICK_WORD)}|low ?tune")),
    "snare": (_W(r"snare|(?<![a-z])sd(?![a-z])|(?<![a-z])sn"), _W(r"rim|(?<![a-z])rs(?![a-z])|stick|perc")),
    "clap": (_W(r"clap|(?<![a-z])cp(?![a-z])|handclap"), None),
    "hat_closed": (_W(r"hat|(?<![a-z])(hh|ch|chh)(?![a-z])|closed"), _W(r"tamb|shak|marac|cabasa|open|(?<![a-z+])oh")),
    # (an open-hat band from a long tail or a mic tag: a hat its name calls closed, pedal or
    # foot isn't the open hat, nor one a pack's code calls so: "Hat PC", "zq_hc017")
    "hat_open": (_W(r"hat|(?<![a-z])(oh|ohh)(?![a-z])|open"),
                 _W(r"tamb|shak|marac|cabasa|closed|clsd|(?<![a-z])(cl|ch|chh)(?![a-z])(?!\d+[a-z])"
                    r"|pedal|(?<![a-z])foot|(?<![a-z])(pc|hc)(?![a-z])")),
    "cymbal": (_W(r"crash|ride|cym"), _W(r"(?<![a-z])rev|reverse")),
    "tom": (_W(r"tom"), None),
    "perc": (None, _W(r"fx|synth|flute|pad")),
}


def _slot_candidates(role, cands):
    """The candidates whose names fit the slot (ROLE_NAME), else all of them; for a required
    role (KIT_REQUIRED) never one whose name the slot avoids (a closed hat as the open hat),
    so a kit without one has no such slot."""
    want, avoid = ROLE_NAME.get(role, (None, None))
    fn = lambda ce: os.path.splitext(os.path.basename(ce[1]["src"]))[0].replace("_", " ")
    ok = [ce for ce in cands if (want is None or want.search(fn(ce))) and not (avoid and avoid.search(fn(ce)))]
    if ok or not avoid or role not in KIT_REQUIRED:
        return ok or cands
    return [ce for ce in cands if not avoid.search(fn(ce))]


# a name's last token when it numbers a take, velocity or round robin ("_4", "_p2", "_t3", " v2",
# "_5b"): a kit's two toms (two percs) aren't two takes of one drum when the pack has another
KIT_TAKE_RE = re.compile(r"[ _.-]+[a-z]{0,2}\d+[a-z]?$", re.I)


def _stem(ce):
    """The drum a candidate is a take of: its name less the take (KIT_TAKE_RE), a mic
    perspective, a processing word, and a variant letter with the articulation before it
    (identity.take_name)."""
    from .identity import take_name
    return take_name(KIT_TAKE_RE.sub("", os.path.splitext(os.path.basename(ce[1]["src"]))[0]))


def _spread_pick(c, k, quiet=None):
    """k of the name-sorted candidates c, evenly spaced; a later pick that is another take of
    an earlier one (same name but its number: a velocity layer of the same drum) moves to the
    nearest candidate of another stem, when there is one. `quiet(candidate)`, given, says a
    candidate plays too far under its role's level (KIT_UNDER_DB): such a pick moves to the
    nearest one that isn't, when there is one."""
    step = max(1, len(c) // (k + 1))
    out: list = []
    for i in range(min(k, len(c))):
        j = min(len(c) - 1, step * (i + 1))
        taken = {_stem(x) for x in out}
        if c[j] not in out and _stem(c[j]) in taken:
            alt = sorted((q for q in range(len(c)) if _stem(c[q]) not in taken), key=lambda q: (abs(q - j), q))
            j = alt[0] if alt else j
        if quiet is not None and quiet(c[j]):
            near = sorted((q for q in range(len(c)) if c[q] not in out), key=lambda q: (
                _stem(c[q]) in taken, abs(q - j), q))
            j = next((q for q in near if not quiet(c[q])), j)
        out.append(c[j])
    return out


def _quiet_check(root):
    """quiet(candidate) for _spread_pick: its master file plays more than KIT_UNDER_DB under
    its role's level (KIT_LEVEL_DB); None without a master to read. Each file is read once."""
    if root is None:
        return None
    import soundfile as sf
    seen: dict = {}

    def quiet(ce):
        cat, e = ce
        key = (cat, e["out"])
        if key not in seen:
            t = KIT_LEVEL_DB.get(_role(cat, e))
            try:
                y, sr = sf.read(str(Path(root) / cat / e["out"]), always_2d=True)
                st = kit_level_db(y, sr)
            except Exception:
                st = None
            seen[key] = t is not None and st is not None and bool(np.isfinite(st)) and st < t - KIT_UNDER_DB
        return seen[key]
    return quiet


def _program_hits(man):
    """{pack: {role: [(category, entry)]}}: each acoustic pack's hits from the MPC program the
    build found (curate/gate.py: `program`, its library path, whose pack this is, and
    `program_role` the hit's role in it), by that role where the master gives the file the
    same one; the first program of a pack only."""
    from .mpc import program_pack
    by: dict = defaultdict(lambda: defaultdict(list))
    for cat, cd in (man.get("categories") or {}).items():
        for e in cd.get("entries", []):
            # (the program's pack: its hit may be a byte copy from another folder)
            r, pk = e.get("program_role"), program_pack(e.get("program") or "")
            if (r and e.get("program") and r == _role(cat, e)
                    and KIT_ACOUSTIC_PACKS.search(pk)):
                by[(pk, e["program"])][r].append((cat, e))
    out: dict = {}
    for (pk, _prog), roles in sorted(by.items()):
        out.setdefault(pk, roles)
    return out


def _kits(man, root=None):
    """[(kit name, [(category, entry)])]: _kit_plan's kits."""
    return _kit_plan(man, root)[0]


def _kit_plan(man, root=None, count=None, required=KIT_REQUIRED, min_roles=6):
    """([(kit name, [(category, entry)])], the names of the program kits): per (pack,
    drum machine), one file a role
    (two toms, two percs). The best kit of each drum machine comes first (acid and house
    reach for a 909 or an 808 kit), then the kits with the most roles; KIT_COUNT of them.
    With the master's folder (`root`), a slot passes over a file far under its role's level
    (_quiet_check). These are the kits a master without MPC program files gets: a program kit's
    riders (`rider`, curate/category.py) fill no slot. Then a pack with a program's hits
    (_program_hits) has each slot of its kit filled with the program's hit for that role, a
    role it has none for in the master picked from the pack's files as above. A program kit
    doesn't count toward KIT_COUNT: it takes its pack kit's place, else follows the others in
    pack order, KIT_ACOUSTIC_MAX program kits in all.

    count (default KIT_COUNT), required and min_roles (the roles a kit must have, and how many
    in all) let a device draw a longer list for itself (packs/squid.squid_kits): the master's
    00_KITS always takes the defaults."""
    count = KIT_COUNT if count is None else count
    quiet = _quiet_check(root)
    from .curate import _machine_label, _pack_key2
    groups = defaultdict(lambda: defaultdict(list))
    for cat, cd in (man.get("categories") or {}).items():
        for e in cd.get("entries", []):
            r = _role(cat, e)
            if r and not e.get("rider"):
                mach = _machine_label(e["src"])
                # a drum machine's kit draws on every source of that machine (the master
                # keeps a 909 pack's kicks but maybe not its hats); other kits, one pack
                key = ("*", mach) if mach else (_pack_key2(e["src"]), None)
                groups[key][r].append((cat, e))
    kits = []
    for (pack, mach), roles in groups.items():
        slots = {r: sorted(_slot_candidates(r, roles.get(r, [])),
                           key=lambda ce: os.path.basename(ce[1]["out"]).lower())
                 for r in KIT_ROLES}
        if not all(slots.get(r) for r in required):
            continue
        have = [r for r in KIT_ROLES if slots[r]]
        if len(have) < min_roles:
            continue
        pick = []
        for r in KIT_ROLES:
            pick += _spread_pick(slots[r], KIT_PER_ROLE.get(r, 1), quiet)
        kits.append((len(have), sum(len(v) for v in roles.values()), pack, mach, pick))
    kits.sort(key=lambda t: (-t[0], -t[1], t[2], t[3] or ""))
    acoustic = [t for t in kits if not t[3] and KIT_ACOUSTIC_PACKS.search(t[2])][:KIT_ACOUSTIC_MAX]
    machines, seen = [], set()
    for t in sorted(kits, key=lambda t: (-t[1], t[2])):   # each machine's biggest kit
        if t[3] and t[3] not in seen:
            seen.add(t[3])
            machines.append(t)
    machines = machines[:KIT_MACHINE_MAX]
    machines.sort(key=lambda t: (-t[0], -t[1], t[2], t[3] or ""))
    first = acoustic + machines
    kits = first + [t for t in kits if t not in first and not t[3]]
    top = [t[2:] for t in kits[:count]]
    by_name = lambda ce: os.path.basename(ce[1]["out"]).lower()   # noqa: E731
    progs = []
    for pack, own in sorted(_program_hits(man).items()):
        slots = {r: sorted(_slot_candidates(r, (groups.get((pack, None)) or {}).get(r, [])),
                           key=by_name)
                 for r in KIT_ROLES}
        if not all(own.get(r) or slots[r] for r in required):
            continue
        pick = []
        for r in KIT_ROLES:
            k = KIT_PER_ROLE.get(r, 1)
            pick += sorted(own.get(r, []), key=by_name)[:k] or _spread_pick(slots[r], k, quiet)
        progs.append((pack, pick))
    # program kits don't count toward KIT_COUNT: one takes its pack kit's place, the others
    # follow the KIT_COUNT kits in pack order, KIT_ACOUSTIC_MAX program kits in all
    made: list[str] = []
    for pack, pick in progs:
        at = next((j for j, t in enumerate(top) if t[0] == pack and not t[1]), None)
        if at is not None and len(made) < KIT_ACOUSTIC_MAX:
            top[at] = (pack, None, pick)
            made.append(pack)
    for pack, pick in progs:
        if pack not in made and len(made) < KIT_ACOUSTIC_MAX:
            top.append((pack, None, pick))
            made.append(pack)
    out, used, progs_made = [], Counter(), set()
    for pack, mach, pick in top:
        base = kit_name(pack, mach)
        used[base] += 1
        out.append((base if used[base] == 1 else f"{base}-{used[base]}", pick))
        if not mach and pack in made:
            progs_made.add(out[-1][0])
    return out, progs_made


def _drop_unused_riders(root, man, used, log=print) -> int:
    """A program kit's riders (curate/category._seat_kit_files) that no 00_KITS kit copied
    (`used`: the master paths KITS came from) leave the master: its files, manifest and
    folders' counts. They'd serve no kit: their pack got no program kit (_kit_plan: none it
    can make, or past KIT_ACOUSTIC_MAX), or its kit has no slot for them. Each goes in its
    category's why log as kit_unused. The counts are taken anew from the entries left, so a
    second run after a stopped one counts nothing twice. Returns how many left."""
    from . import why_log
    n = 0
    for cat, cd in (man.get("categories") or {}).items():
        es = cd.get("entries", [])
        gone = [e for e in es if e.get("rider") and f"{cat}/{e['out']}" not in used]
        if not gone:
            continue
        for e in gone:
            (Path(root) / cat / e["out"]).unlink(missing_ok=True)
        ids = {id(e) for e in gone}
        cd["entries"] = left = [e for e in es if id(e) not in ids]
        if isinstance(cd.get("files"), int):
            cd["files"] = len(left)
        per = Counter(e["family"] for e in left)
        fams = Path(root) / cat / "_manifest.json"
        try:
            doc = json.loads(fams.read_text())
            for f in doc:
                if f.get("family") in {e["family"] for e in gone}:
                    f["copied"] = per[f["family"]]
            fams.write_text(json.dumps(doc, indent=2))
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        why = why_log.read(root, cat)
        if why is not None:
            out = why.setdefault("out", {}).setdefault("kit_unused", {})
            out.update({str(e["rider_id"]): None for e in gone if e.get("rider_id") is not None})
            why.setdefault("counts", {})["kit_unused"] = len(out)
            for e in gone:                          # (not in the master: cut to nothing)
                (why.get("cut") or {}).pop(str(e.get("rider_id")), None)
            if isinstance(why.get("files"), int):
                why["files"] = len(left)
            why_log.write(root, cat, why)
        n += len(gone)
    if n:
        log(f"sets: {n} program kit file(s) no kit uses left out of the master")
    return n


def write_phrases(root: Path, man: dict) -> int:
    """phrases.csv: each phrase's folder, file, tempo, and the key its pack states (its own
    name, a folder above it, or the files beside it: packs/keys.py), with where the key came
    from. Returns how many have one."""
    from ..places import library_rel
    from .keys import label, stated_key
    rows, keyed = [], 0
    for e in (man.get("categories", {}).get("PHRASES") or {}).get("entries", []):
        key, where = stated_key(e["src"], library_rel(e["src"]))
        keyed += key is not None
        rows.append([e["family"], os.path.basename(e["out"]), e.get("bpm_fold") or e.get("bpm"),
                     label(key), where])
    with open(root / "phrases.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["folder", "file", "bpm", "key", "key_source"])
        w.writerows(rows)
    return keyed


def build_sets(master_dir, log=print):
    """Write KITS/, SLICE/ and loops.csv into a built master and list them in its manifest."""
    root = Path(master_dir)
    mp = root / "manifest.json"
    man = manifests.read(mp)
    for d in ("KITS", "SLICE"):
        if (root / d).exists():
            shutil.rmtree(root / d)
    sets: dict = {"KITS": {"entries": []}, "SLICE": {"entries": []}}
    from .mpc import path_key
    kits, progs = _kit_plan(man, root)
    # (category, source) -> entry: a program hit's takes (`kit_takes`) are found in its category
    held = {(cat, path_key(e["src"])): e for cat, cd in (man.get("categories") or {}).items()
            for e in cd.get("entries", [])}
    for kit, pick in kits:
        hits = []
        for cat, e in pick:
            src = root / cat / e["out"]
            name = os.path.basename(e["out"])
            dst = root / "KITS" / kit / name
            if dst.exists():
                continue
            g = _write_kit_file(src, dst, _role(cat, e))
            sets["KITS"]["entries"].append(dict(family=kit, out=f"{kit}/{name}", src=e["src"],
                                                out_md5=(e.get("out_md5") if g == 0.0 else None) or md5_file(dst),
                                                came_from=f"{cat}/{e['out']}",
                                                **({"gain_db": g} if g else {})))
            hits.append((cat, e, name, g))
        for cat, e, name, g in hits if kit in progs else ():   # (takes: a program kit's only)
            # every hit first: a take never takes a hit's name
            # (a take in another category than its hit's isn't one of its takes)
            ts = [(cat, held[(cat, path_key(t))]) for t in e.get("kit_takes") or ()
                  if (cat, path_key(t)) in held]
            for tc, te in ts[:KIT_TAKES - 1]:
                tname = os.path.basename(te["out"])
                tdst = root / "KITS" / kit / tname
                if tdst.exists():
                    continue
                tg = _write_kit_file(root / tc / te["out"], tdst, _role(tc, te), gain=g)
                sets["KITS"]["entries"].append(dict(
                    family=kit, out=f"{kit}/{tname}", src=te["src"],
                    out_md5=(te.get("out_md5") if tg == 0.0 else None) or md5_file(tdst),
                    came_from=f"{tc}/{te['out']}", take_of=f"KITS/{kit}/{name}",
                    **({"gain_db": tg} if tg else {})))
    rows = []
    for e in (man.get("categories", {}).get("DRUMLOOPS") or {}).get("entries", []):
        ready = slice_ready(e)
        fb = e.get("bpm_fold") or e.get("bpm")
        _bb = e.get("bpm_bars") or e.get("bpm")              # the tempo "bars" was counted at
        bars_f = round(e["bars"] * fb / _bb, 2) if e.get("bars") and _bb and fb else None
        rows.append([e["family"], os.path.basename(e["out"]), e.get("bpm"), e.get("bars"), fb, bars_f,
                     e.get("swing"), e.get("slice_clean"), "yes" if ready else "",
                     "swung" if (e.get("swing") or 50.0) >= SWING_FLAG else ""])
        if ready:
            dst = root / "SLICE" / e["out"]
            _copy(root / "DRUMLOOPS" / e["out"], dst)
            sets["SLICE"]["entries"].append(dict(family=e["family"], out=e["out"], src=e["src"],
                                                 out_md5=e.get("out_md5") or md5_file(dst),
                                                 came_from=f"DRUMLOOPS/{e['out']}"))
    with open(root / "loops.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["folder", "file", "bpm", "bars", "folder_bpm", "bars_at_folder_bpm", "swing_pct",
                    "slice_clean", "slice_ready", "swung"])
        w.writerows(rows)
    write_phrases(root, man)
    man["sets"] = sets
    # last, and saved at once: a rider no kit copied leaves the master
    _drop_unused_riders(root, man, {e["came_from"] for e in sets["KITS"]["entries"]}, log)
    manifests.write(mp, man)
    log(f"sets: {len({e['family'] for e in sets['KITS']['entries']})} kits "
        f"({len(sets['KITS']['entries'])} files), {len(sets['SLICE']['entries'])} slice-ready loops")
    return sets
