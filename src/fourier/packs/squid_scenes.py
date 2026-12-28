"""The Squid Salmple's scenes: a template with `scenes: true` (the package's F-Scene) fills
every channel of each bank with parts that go together, and keeps its picks across releases.

A scene is two breaks of one bar tempo and length (channels 1 and 2; no tops loops), one kit
(3 to 5, its kick on 5), a vox (6), a texture (7) and a tonal one-shot (8), as the template's
layout puts them. Its breaks decide a scene: each break is in one scene at most, and the other
parts go round the scenes in turn (a kit can be in two scenes). A new scene takes the kit the
fewest new scenes have; among those, one whose packs' loops sit in the scene's band first, then
one with no such tempo, then the rest (squid.kit_tempos), so a pack made for house doesn't land
in a jungle scene while another kit is free. Scenes come from the template's
tempo `bands` ([low, high] each; a break outside every band belongs to the nearest), each band
taking a scene in turn, the band with the fewest first, so the scenes spread over the tempo
range. Within a band, breaks rated Keep (a Favorite counts: ratings.liked_most) come first,
then the master's order; the scenes are in band order, slowest first.

The scenes lock, <lock folder>/<device>.scenes.json beside the device path locks, records each
scene bank's channels by their master keys (CATEGORY|source, as device_lock keys a file), so a
family renamed or a file moved within its category keeps its scene. A render starts from it:
  - a channel whose files are all still in the master keeps them (a kit channel, while its
    first hit is: the kick's hits gone drop out, and any other kit channel takes that hit's
    recorded takes as the master has them now, squid.kit_hits);
  - any other is refilled: a break from the unused breaks of its scene's band, the tempo of the
    other break first, then its length; a kit channel from the kit of the scene's other kit channel, else the
    next kit; a tonal one from its partner's family, else the next pair; vox and texture from
    the next in turn. A channel nothing refills is left empty, with a WARNING;
  - new material only adds scenes after the locked ones, up to the template's banks.
A record keeps each channel's role, so a channel whose role changed (a templates edit) is
refilled; a record without roles is read by its keys' categories. A file the render's --max-mb
left out of the Pool hasn't left the master: its channel is empty in that render and its pick
stays in the lock. Locked scenes past a lowered `banks` stay in the lock, their breaks unused
by the scenes rendered.
A `shadow` channel plays its scene's first break, whatever that is: it's never in the lock.
Only a release render saves the lock, and only once its render is in place (packs/render.py,
as device_lock's): commit() saves the copy a render carries (PENDING), settle() finishes a save
a stop interrupted. A preview render reads it and never writes it. Parts bins aren't locked.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .. import places
from .squid import (HIT_ROLES, TEXTURE, TONAL, Bank, Kit, Template, _tuned, add_shadows, break_bars,
                    breaks, entries, hit_takes, kit_hits, kit_tempos, shot_packs, singles, squid_kits,
                    stabs, tonal_units)

LOCK_VERSION = 1
PENDING = ".fourier-scenes.json"     # a release render's scenes lock, until it's saved


# the categories a channel's files come from, by role: a lock record without roles is checked
# against them
HIT_CATS = ("KITS", "KICKS", "SNARES", "CLAPS", "TOMS", "PERC", "CYMBALS", "HATS")
ROLE_CATS = {"break": ("DRUMLOOPS",), **dict.fromkeys(HIT_ROLES, HIT_CATS),
             "tonal": TONAL, "stab": TONAL, "vox": ("VOX",), "texture": TEXTURE,
             "atmos": TEXTURE, "shots": ("VOX", "FX")}


def key_category(key: str) -> str:
    """A master key's category: "CATEGORY|source", or "master:CATEGORY/..."."""
    return key[len("master:"):].split("/")[0] if key.startswith("master:") else key.split("|")[0]


@dataclass
class Scene(Bank):
    """A scene bank, its lock record ({"tempo", "channels": {"1": [master keys]}}), and how it
    came from the lock: kept (every file it records), refilled (some left) or new."""
    keys: dict = field(default_factory=dict)
    status: str = "new"


# --- the lock file --------------------------------------------------------------------------

def lock_path(device_id: str, lock_dir: Path | None = None) -> Path:
    """The scenes lock, beside the device's path lock (device_lock.lock_path)."""
    return Path(lock_dir or places.lock_dir()) / f"{device_id}.scenes.json"


def new_lock(device_id: str) -> dict:
    return dict(fourier_scenes_lock=LOCK_VERSION, device=device_id, sets={})


def load(device_id: str, lock_dir: Path | None = None) -> dict | None:
    p = lock_path(device_id, lock_dir)
    if not p.exists():
        return None
    doc = json.loads(p.read_text())
    if not isinstance(doc, dict) or doc.get("fourier_scenes_lock") != LOCK_VERSION:
        raise RuntimeError(f"{p} isn't a scenes lock this Fourier reads: move it aside, and the "
                           f"next release render starts the scenes afresh")
    return doc


def lock_text(doc: dict) -> str:
    """The lock file's text, stamped with the time it's saved."""
    return json.dumps(dict(doc, updated=time.strftime("%Y-%m-%dT%H:%M:%S")), indent=1,
                      sort_keys=True)


def digest(device_id: str, lock_dir: Path | None = None) -> str:
    """sha256 of the scenes lock as it is now, or "" when there's none."""
    try:
        return hashlib.sha256(lock_path(device_id, lock_dir).read_bytes()).hexdigest()
    except FileNotFoundError:
        return ""


def commit(base, device_id: str, lock_dir=None) -> Path:
    """Save the scenes lock the render in base carries (PENDING), then drop its copy."""
    pend = Path(base) / PENDING
    p = lock_path(device_id, lock_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(pend.read_text())
    os.replace(tmp, p)
    pend.unlink()
    return p


def settle(base, device_id: str | None, lock_dir=None, act: bool = True) -> str | None:
    """Finish a release render that was put in place but stopped before its scenes lock was
    saved: save it when the lock is still the one it was rendered against, else drop it (the
    lock changed since, so the next release render picks from that). device_id None: whichever
    device the render is for. Returns one line saying what was done (with act=False, what
    would be), or None."""
    from .render import read_render_marker
    pend = Path(base) / PENDING
    marker = read_render_marker(base) if pend.is_file() else None
    if not marker or not marker.get("device") or device_id not in (None, marker["device"]):
        return None
    device_id = marker["device"]
    rel = marker.get("release") or "a release"
    try:
        if lock_path(device_id, lock_dir).read_bytes() == pend.read_bytes():
            if act:                 # saved; the stop came before its copy was dropped
                pend.unlink()
            return None
    except FileNotFoundError:
        pass
    if digest(device_id, lock_dir) == marker.get("scenes_before"):
        if act:
            p = commit(base, device_id, lock_dir)
        return (f"The last render of {rel} for {device_id} stopped before it saved the scenes "
                f"lock; " + (f"saved it now ({p})." if act else
                             "a render or sync saves it first."))
    if act:
        pend.unlink()
    return (f"WARNING: the last render of {rel} for {device_id} stopped before it saved the "
            f"scenes lock, which has changed since: its scenes aren't kept, and the next "
            f"release render picks from the lock as it is.")


def pinned(doc: dict | None, t: Template) -> list[dict]:
    """The locked scene banks of t's set, in bank order."""
    return list(((doc or {}).get("sets") or {}).get(t.set) or [])


def rated(store_path=None) -> set[str]:
    """The sources rated Keep, a Favorite included (ratings.liked_most)."""
    from .ratings import liked_most
    return liked_most(store_path)


# --- picking --------------------------------------------------------------------------------

def master_keys(man: dict) -> dict[str, str]:
    """{master path: key}: "CATEGORY|source", or "master:<path>" without a source, as
    device_lock.master_files keys a file."""
    out = {}
    for group in ("categories", "sets"):
        for cat, cd in (man.get(group) or {}).items():
            for e in cd.get("entries", []):
                rel = f"{cat}/{e['out']}"
                out[rel] = f"{cat}|{e['src']}" if e.get("src") else f"master:{rel}"
    return out


def band_of(bands: list[tuple[float, float]], tempo: float | None) -> int:
    """The band a tempo is in, else the nearest one."""
    if tempo is None or not bands:
        return 0
    return min(range(len(bands)), key=lambda i: (max(bands[i][0] - tempo, tempo - bands[i][1], 0), i))


class _Parts:
    """What scenes are made of, each list rated first, then in the master's order."""

    def __init__(self, t: Template, man: dict, have, rated_srcs: set[str], max_s=None,
                 kit_list: list[Kit] | None = None):
        self.t, self.man, self.have = t, man, have
        self.roles = t.by_role()
        self.bands = t.bands or [(0.0, 10_000.0)]
        src = {f"{c}/{e['out']}": e.get("src") for g in ("categories", "sets")
               for c, cd in (man.get(g) or {}).items() for e in cd.get("entries", [])}
        rated = lambda ps: any(src.get(p) in rated_srcs for p in ps)   # noqa: E731
        first = lambda xs, ps: sorted(xs, key=lambda x: not rated(ps(x)))   # noqa: E731 (stable)
        self.breaks = first(breaks(man, have), lambda b: [b[0]])
        self.tempo = dict(self.breaks)
        self.bars = break_bars(man, have, max_s)
        hit_roles = [r for r in HIT_ROLES if r in self.roles]
        self.kits: list[Kit] = sorted(
            [k for k in (squid_kits(man, have) if kit_list is None else kit_list)
             if any(kit_hits(man, k, r, have) for r in hit_roles)],
            key=lambda k: not (k.srcs & rated_srcs))
        self.kit_band = {n: None if bpm is None else self.band(bpm)
                         for n, bpm in kit_tempos(man, self.kits, t.kit_tempos).items()}
        self.kit_uses: Counter[str] = Counter()     # the new scenes each kit went to
        n = len(self.roles.get("tonal", ()))
        self.tonal = first(tonal_units(man, have, n, pairs_only=True), lambda u: u) if n else []
        self.single: dict[str, list[str]] = {r: first(singles(man, have, r), lambda p: [p])
                                             for r in ("vox", "texture", "atmos") if r in self.roles}
        self.shots = first(shot_packs(man, have), lambda ps: ps) if "shots" in self.roles else []
        if "stab" in self.roles:
            self.single["stab"] = first(stabs(man, have), lambda p: [p])
        fam = {}
        for c in TONAL:
            for e in entries(man, have, c):
                if _tuned(e):
                    fam[f"{c}/{e['out']}"] = (c, e["family"])
        self.family = fam

    def band(self, tempo):
        return band_of(self.bands, tempo)

    def break_units(self, used: set[str]) -> dict[int, list[tuple[float, list[str]]]]:
        """{band: [(tempo, breaks)]}: the unused breaks paired n at a time with breaks of their
        own tempo and length (bars), in their order; a break with no partner left is in none."""
        n = len(self.roles["break"])
        out: dict[int, list[tuple[float, list[str]]]] = {}
        taken = set(used)
        for p, tempo in self.breaks:
            if p in taken:
                continue
            unit = [p] + [q for q, t in self.breaks if t == tempo and q != p and q not in taken
                          and self.bars.get(q) == self.bars.get(p)][:n - 1]
            if len(unit) < n:
                continue
            taken.update(unit)
            out.setdefault(self.band(tempo), []).append((tempo, unit))
        return out

    def kit_channel(self, role: str, hit: str, have) -> list[str]:
        """A locked kit channel's hits (not the kick's) as the master has them now: the kit
        channel whose hit it is (squid.kit_hits), else the hit's recorded takes."""
        for k in self.kits:
            got = kit_hits(self.man, k, role, have)
            if got and got[0] == hit:
                return got
        return hit_takes(self.man, hit, have)

    def others(self, i: int, chans: dict[int, list[str]], held=()) -> None:
        """Scene i's channels other than its breaks, filled in turn where they're empty and not
        held (a pick whose file --max-mb left out of the Pool)."""
        for role, chs in self.roles.items():
            if role in ("break", "shadow"):
                continue
            fresh = not any(c in chans for c in chs)    # a whole pair from one unit
            for j, ch in enumerate(chs):
                if ch in chans or ch in held:
                    continue
                got = self.refill(role, ch, i, j, {} if fresh and role == "tonal" else chans)
                if got:
                    chans[ch] = got

    def refill(self, role: str, ch: int, i: int, j: int, chans: dict[int, list[str]]):
        """What fills an empty channel ch, the j-th of its role, in scene i: see the module
        docstring."""
        if role in HIT_ROLES:
            if not self.kits:
                return None
            hit = {chans[c][0] for r in HIT_ROLES for c in self.roles.get(r, ()) if c in chans}
            firsts = lambda k: {h[0] for r in HIT_ROLES if (h := kit_hits(self.man, k, r, self.have))}  # noqa: E731
            own = [k for k in self.kits if firsts(k) & hit]
            tempo = next((self.tempo.get(chans[c][0]) for c in self.roles.get("break", ())
                          if c in chans), None)
            band = None if tempo is None else self.band(tempo)
            n = len(self.kits)
            rank = lambda x: (self.kit_uses[self.kits[x].name],    # noqa: E731
                              0 if self.kit_band[self.kits[x].name] == band
                              else 1 if self.kit_band[self.kits[x].name] is None else 2,
                              (x - i) % n)
            for k in own + [self.kits[x] for x in sorted(range(n), key=rank)]:
                if hits := kit_hits(self.man, k, role, self.have):
                    if k not in own:
                        self.kit_uses[k.name] += 1
                    return hits
            return None
        if role == "tonal":
            mates = [chans[c][0] for c in self.roles["tonal"] if c in chans and c != ch]
            if mates and mates[0] in self.family:
                kin = [p for p, f in self.family.items() if f == self.family[mates[0]]
                       and p not in mates]
                if kin:
                    return [kin[0]]
            if self.tonal:
                unit = self.tonal[i % len(self.tonal)]
                return [unit[j % len(unit)]]
            return None
        if role == "shots":
            n = len(self.roles[role])
            return self.shots[(i * n + j) % len(self.shots)] if self.shots else None
        pool: list[str] = self.single.get(role) or []
        if not pool:
            return None
        n = len(self.roles[role])
        return [pool[(i * n + j) % len(pool)]]


def _fits(rec: dict, ch: int, role: str, ks: list[str]) -> bool:
    """Whether a lock record's channel ch still holds role: by the role it recorded, else by
    its keys' categories."""
    was = (rec.get("roles") or {}).get(str(ch))
    if was is not None:
        return was == role
    return all(key_category(k) in ROLE_CATS.get(role, ()) for k in ks)


def fill(t: Template, man: dict, have, pins: list[dict], rated_srcs: set[str], log=print,
         held=frozenset(), max_s: float | None = None, kit_list: list[Kit] | None = None) -> list[Scene]:
    """t's scenes: the locked ones (pins, from the lock) kept, their lost channels refilled,
    then new ones up to t.banks. have: the master paths the render holds a Pool file for;
    held: the master paths the render's --max-mb left out of the Pool, which haven't left the
    master (a locked pick of one keeps its record, and its channel is empty this render).
    max_s: the profile's audio.max_duration_s, which decides a long break's bars. kit_list:
    the kits (squid.squid_kits)."""
    parts = _Parts(t, man, have, rated_srcs, max_s, kit_list)
    keys = master_keys(man)
    path_of = {k: p for p, k in keys.items() if p in have or p in held}
    # a shadow channel plays the scene's first break, so it's no pick: added last, never locked
    role = {ch: c["role"] for ch, c in t.channels.items() if c["role"] != "shadow"}
    used: set[str] = set()
    for rec in pins[t.banks:]:                       # past a lowered banks: kept, not reused
        for ch in role:
            if role[ch] == "break":
                used.update(path_of[k] for k in (rec.get("channels") or {}).get(str(ch)) or ()
                            if k in path_of)
    scenes: list[tuple[float | None, dict[int, list[str]]]] = []
    had: list[set[int]] = []                         # the channels each locked scene filled
    whole: list[bool] = []                           # and whether it still holds all of them
    kept_keys: list[dict[int, list[str]]] = []       # held picks, recorded as they were
    lost = []
    for i, rec in enumerate(pins[:t.banks]):         # what the lock's scenes still hold
        chans: dict[int, list[str]] = {}
        had.append({ch for ch in role if (rec.get("channels") or {}).get(str(ch))})
        kept_keys.append({})
        all_there = True
        for ch in role:
            ks = (rec.get("channels") or {}).get(str(ch)) or []
            fits = not ks or _fits(rec, ch, role[ch], ks)
            ps = [path_of[k] for k in ks if k in path_of] if fits else []
            keep = bool(ks) and fits and (ks[0] in path_of if role[ch] in HIT_ROLES
                                          else len(ps) == len(ks))
            if keep and role[ch] == "break" and not all(p in parts.tempo for p in ps
                                                        if p not in held):
                keep = False                         # a break that lost its tempo: refilled
            if keep and role[ch] in HIT_ROLES and role[ch] != "kick":   # the hit's takes, as now
                ps = parts.kit_channel(role[ch], ps[0], set(have) | set(held))
            whole_ch = keep and [keys[p] for p in ps] == ks
            if keep:
                if role[ch] == "break":
                    used.update(ps)
                if any(p in held for p in ps):       # in the master, out of this Pool
                    kept_keys[i][ch] = [keys[p] for p in ps]
                    lost.append((i, ch, "held"))
                    ps = [p for p in ps if p not in held]
                if ps:
                    chans[ch] = ps
            all_there = all_there and (not ks or whole_ch)
            if ks and not fits:
                lost.append((i, ch, "role"))
        whole.append(all_there)
        used.update(p for ch in role if role[ch] == "break" for p in chans.get(ch, ()))
        scenes.append((rec.get("tempo"), chans))
    for i, (tempo, chans) in enumerate(scenes):      # refill what left
        for ch in role:
            if ch in chans or ch in kept_keys[i] or role[ch] != "break":
                continue
            mate = next((parts.tempo[chans[c][0]] for c in parts.roles["break"] if c in chans), tempo)
            band = parts.band(mate)
            bars = next((parts.bars.get(chans[c][0]) for c in parts.roles["break"] if c in chans), None)
            cands = sorted((x for x in parts.breaks if x[0] not in used and parts.band(x[1]) == band),
                           key=lambda x: (x[1] != mate, bars is not None and parts.bars.get(x[0]) != bars,
                                          abs(x[1] - (mate or x[1]))))
            if cands:
                chans[ch] = [cands[0][0]]
                used.add(cands[0][0])
        parts.others(i, chans, held=kept_keys[i])
        lost += [(i, ch, "gone") for ch in sorted(had[i]) if ch not in chans
                 and ch not in kept_keys[i] and (i, ch, "role") not in lost]
    fresh = parts.break_units(used)                  # new scenes: the band with fewest first
    count = [sum(1 for tempo, _c in scenes if parts.band(tempo) == b) for b in range(len(parts.bands))]
    added: list[tuple[int, int, float, list[str]]] = []
    while len(scenes) + len(added) < t.banks and any(fresh.values()):
        b = min((b for b in fresh if fresh[b]), key=lambda b: (count[b], b))
        tempo, unit = fresh[b].pop(0)
        added.append((b, len(added), tempo, unit))
        count[b] += 1
    for _b, _k, tempo, unit in sorted(added):
        chans = dict(zip(parts.roles["break"], ([p] for p in unit)))
        parts.others(len(scenes), chans)
        scenes.append((tempo, chans))
    out = []
    for i, (tempo, chans) in enumerate(scenes):      # its tempo: the lock's while a break has it
        have_t = [parts.tempo[chans[c][0]] for c in parts.roles["break"] if c in chans]
        tempo = tempo if tempo in have_t or not have_t else have_t[0]
        chans = dict(sorted(chans.items()))
        held_here = kept_keys[i] if i < len(kept_keys) else {}
        status = "new" if i >= len(whole) else "kept" if whole[i] and \
            set(chans) | set(held_here) == had[i] else "refilled"
        recorded = {**{str(ch): [keys[p] for p in ps] for ch, ps in chans.items()},
                    **{str(ch): ks for ch, ks in held_here.items()}}
        add_shadows(parts.roles, chans)
        out.append(Scene(dict(sorted(chans.items())), tempo, keys=dict(
            tempo=tempo, channels=dict(sorted(recorded.items(), key=lambda x: int(x[0]))),
            roles={c: role[int(c)] for c in sorted(recorded, key=int)}), status=status))
    for i, ch, why in lost:
        if why == "held":
            log(f"  WARNING: {t.folder}/Bank {i + 1}: channel {ch} ({role[ch]}) plays without its "
                f"locked file in this render: --max-mb left it out of the Pool, and the scenes "
                f"lock keeps the pick")
        elif ch not in scenes[i][1]:
            what = "left the master" if why == "gone" else "was locked for another role"
            log(f"  WARNING: {t.folder}/Bank {i + 1}: channel {ch} ({role[ch]}) {what} and "
                f"nothing is left to refill it, so it's empty")
    return out


def preview(master, device, base, lock_dir=None, log=print) -> None:
    """render --dry-run: the scenes lock a release render of master would start from (a
    pending one in the render folder base, settled first) and, per scenes set, how many
    scenes it would keep, refill and add. Writes nothing. A render stopped while it was moved
    into place is read as recover_render would leave it, as a render does first
    (render.lock_to_render_with says so)."""
    from . import manifests
    from .render import _recovered, recover_render
    from .squid import check_lists, load_templates
    if recover_render(base, act=False):
        base = _recovered(Path(base)) or base
    note = settle(base, device.device_id, lock_dir, act=False)
    if note:
        log(note)
    pend = Path(base) / PENDING
    doc = json.loads(pend.read_text()) if note and pend.is_file() and not note.startswith(
        "WARNING") else load(device.device_id, lock_dir)
    where = lock_path(device.device_id, lock_dir)
    log(f"{device.device_id}: scenes lock {where}" if doc else
        f"{device.device_id}: no scenes lock yet; a release render starts one at {where}")
    master = Path(master)
    man = manifests.read(master / "manifest.json")
    have = {p for p in master_keys(man) if (master / p).is_file()}
    said: list[str] = []
    check_lists(device)
    for t in load_templates():
        if t.listed:
            log(f"  {t.folder}: {t.banks} scenes of {t.listed['path'].name}")
        if not t.scenes:
            continue
        got = fill(t, man, have, pinned(doc, t), rated(), log=said.append)
        n = {k: sum(s.status == k for s in got) for k in ("kept", "refilled", "new")}
        log(f"  {t.folder}: {n['kept']} kept, {n['refilled']} refilled, {n['new']} new")
    for line in said:
        log(line)
