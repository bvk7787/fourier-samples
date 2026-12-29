"""A Squid Salmple bank set made from your own list of scenes: a template with `list: <file>`, a
YAML file beside the templates file (packs/squid.py). Fourier writes exactly those banks, in the
list's order, and picks nothing.

    release: v5                       # the release every file below is in
    scenes:                           # bank 1, bank 2, ...
      - name: HARBOR                  # the bank shows "174 HARB"
        bpm: 174
        breaks:                       # one for each break channel
          - {file: DRUMLOOPS/170-175bpm/acme_roll.wav, bars: 4}
          - {file: DRUMLOOPS/170-175bpm/acme_stomp.wav, bars: 2}
        shots: [VOX/ad-libs/hey.wav, FX/impacts/boom.wav]
        atmos: PADS/dark/drift.wav
        voices:                       # one for each tonal channel
          - {file: VOX/held/ooh_e3.wav, as: voice, tune: -4}
          - {file: PIANO/c3/soft_c3.wav, as: key}
          - {file: SUB/short/low_c1.wav, as: bass, tune: 12}

A release never changes, so a scene sounds the same however the library or the rules change
after it. A scene can name a `release` of its own. `frozen: my-scenes/v1` renders a frozen set of
the scenes instead, which needs no release at all (packs/frozen.py). A file that isn't in the release stops the render with its scene and name; nothing is
put in its place. A `shadow` channel plays the first break in pieces, as in every bank set.

What each sound goes through, so that scenes sit at one level and swap without a jump:
  break   its first bars, as many as the list says, stretched to exactly that at the scene's bpm,
          at BREAK_LUFS
  shot    from its attack, SHOT_S at most
  atmos   its end faded into its start, so it loops without a seam, at ATMOS_DB
  voice   `as: voice` is a held note: a steady part of it loops while the gate is high
          (hold), then the channel's decay ends it. Any other kind plays once, ONE_SHOT_S at most
  tune    semitones added to the file: what brings a note to C, for V/Oct on channels 6 to 8
A shot and a voice are matched on their loudest 200 ms, K-weighted, by kind (GOAL).
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from scipy.signal import resample, resample_poly

from .. import places
from ..devices import squid_facts as SF
from ..devices import squid_meta as SM
from . import frozen as F
from . import take_rules as R
from .squid import SHOT_FADE, Template, TemplateError, break_cues, channel, channel_name, hit_cues, panel_raw

SR = SM.SAMPLE_RATE
BREAK_LUFS = -24.0
ATMOS_DB = -34.5            # dBFS RMS
# K-weighted dB of the loudest 200 ms: a one-shot's once a short decay (TAU) has shaped it
GOAL = {"shot": -24.0, "bass": -25.0, "chord": -27.0, "acid": -27.0, "key": -28.0, "lead": -28.0,
        "stab": -29.0, "voice": -31.0}
KINDS = tuple(k for k in GOAL if k != "shot")
TAU = 0.15
STRETCH = 0.08                          # how far a break's own tempo may sit from its scene's
TIMES = (1, 2, 3, 4, 6, 8, 12, 16)      # how many times over a file may hold its listed bars
PEAK, BREAK_PEAK = 0.7, -1.5            # a sound's highest sample; a break's true peak, dBFS
SHOT_S, ONE_SHOT_S = 1.5, 3.0
SHOTS_MAX = 7                           # what fits a channel's 11 s
HOLD_DECAY = 20                         # the panel's decay on a held note that the layout gives none
SCENE_KEYS = {"name", "bpm", "breaks", "shots", "atmos", "voices", "release"}
NAME = re.compile(r"[A-Z0-9][A-Z0-9-]{0,15}")


# --- the list -------------------------------------------------------------------------------

def _number(v, lo, hi) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi


def _sound(where: str, v, keys=()) -> dict:
    d = {"file": v} if isinstance(v, str) else v
    if not isinstance(d, dict) or not isinstance(d.get("file"), str) or set(d) - {"file", *keys}:
        raise TemplateError(f"{where}: a file of the release"
                            + (f", or {{{', '.join(['file', *keys])}}}" if keys else ""))
    path = d["file"]
    if path.startswith(("/", "~")) or ".." in path.split("/") or not path.lower().endswith(".wav"):
        raise TemplateError(f"{where}: {path}: give a path inside the release, such as "
                            f"\"FX/impacts/boom.wav\"")
    return d


def bank_name(scene: dict) -> str:
    """info.txt's name: the tempo, then as much of the scene's name as fits ("174 HARB")."""
    return f"{round(scene['bpm'])} {scene['name']}"[:SF.INFO_CHARS]


def _release(where, v) -> str:
    if not re.fullmatch(r"v\d+", str(v)):
        raise TemplateError(f"{where}: release {v!r}: a release's name, such as v5")
    return str(v)


class _Once(yaml.SafeLoader):
    """Refuses a key given twice, where YAML would quietly keep the last."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for k, _v in node.value:
            if str(k.value) in seen:
                raise yaml.constructor.ConstructorError(None, None, f"{k.value} is there twice", k.start_mark)
            seen.add(str(k.value))
        return super().construct_mapping(node, deep)


def load(path, roles: dict[str, list[int]], frozen: bool = True) -> dict:
    """The list at path, checked against the template's channels by role; raises TemplateError
    with one line saying what's wrong and where. A list with `frozen` is the set it names
    (packs/frozen.py), unless frozen is false."""
    path = Path(path)
    if frozen:
        try:
            held, changed = F.pinned(path, F.SCENES)
        except F.FrozenError as e:
            raise TemplateError(str(e)) from None
        if held:
            return dict(load(held.source, roles, False), mine=path, frozen=held, changed=changed)
    try:
        doc = yaml.load(path.read_text(encoding="utf-8"), _Once)  # noqa: S506 (a SafeLoader)
    except OSError as e:
        raise TemplateError(f"{path}: {e.strerror or e}") from None
    except UnicodeDecodeError:
        raise TemplateError(f"{path}: save it as UTF-8 text") from None
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        raise TemplateError(f"{path}{f': line {mark.line + 1}' if mark else ''}: "
                            f"{getattr(e, 'problem', None) or e}") from None
    if not isinstance(doc, dict) or set(doc) - {"frozen"} != {"release", "scenes"}:
        raise TemplateError(f"{path}: give a release and a list of scenes")
    _release(path, doc["release"])
    scenes = doc["scenes"]
    if not isinstance(scenes, list) or not 0 < len(scenes) <= SF.MAX_BANKS:
        raise TemplateError(f"{path}: scenes: 1 to {SF.MAX_BANKS} of them, a bank each")
    out: list[dict] = []
    shown: dict[str, str] = {}
    for i, s in enumerate(scenes, 1):
        name = s.get("name") if isinstance(s, dict) else None
        if not isinstance(name, str) or not NAME.fullmatch(name):
            raise TemplateError(f"{path}: scene {i}: name {name!r}: 1 to 16 capitals, digits or dashes")
        where = f"{path}: {name}"
        if set(s) - SCENE_KEYS:
            raise TemplateError(f"{where}: unknown {', '.join(sorted(map(str, set(s) - SCENE_KEYS)))}")
        if not _number(s.get("bpm"), 40, 300):
            raise TemplateError(f"{where}: bpm: 40 to 300")
        got: dict = dict(name=name, bpm=float(s["bpm"]),
                         release=_release(where, s.get("release", doc["release"])))
        for key, role, keys in (("breaks", "break", ("bars",)), ("voices", "tonal", ("as", "tune"))):
            want, v = len(roles.get(role, ())), s.get(key)
            if not isinstance(v, list) or len(v) != want:
                raise TemplateError(f"{where}: {key}: {want} of them, one for each {role} channel")
            got[key] = [_sound(f"{where}: {key}", x, keys) for x in v]
        for b in got["breaks"]:
            if not _number(b.get("bars"), 0.25, 16):
                raise TemplateError(f"{where}: {b['file']}: bars: how many the loop has")
        for v in got["voices"]:
            if v.get("as") not in KINDS:
                raise TemplateError(f"{where}: {v['file']}: as: one of {', '.join(sorted(KINDS))}")
            if not _number(v.get("tune", 0), -24, 24):
                raise TemplateError(f"{where}: {v['file']}: tune: semitones, -24 to 24")
        shots = s.get("shots") or []
        if not isinstance(shots, list) or bool(shots) != bool(roles.get("shots")) or len(shots) > SHOTS_MAX:
            raise TemplateError(f"{where}: shots: a list of files, {SHOTS_MAX} at most, for the "
                                f"template's shots channel")
        got["shots"] = [_sound(f"{where}: shots", x) for x in shots]
        if bool(s.get("atmos")) != bool(roles.get("atmos")):
            raise TemplateError(f"{where}: atmos: a file, for the template's atmos channel")
        got["atmos"] = _sound(f"{where}: atmos", s["atmos"]) if s.get("atmos") else None
        if (label := bank_name(got)) in shown:
            raise TemplateError(f"{where}: its bank would show {label!r}, as {shown[label]}'s does: "
                                f"rename one")
        shown[label] = name
        out.append(got)
    return dict(path=path, mine=path, scenes=out, frozen=None, changed=False)


def scene_files(scene: dict) -> list[str]:
    return [d["file"] for d in (*scene["breaks"], *scene["shots"], *scene["voices"],
                                *([scene["atmos"]] if scene["atmos"] else []))]


def check(doc: dict, room: int) -> Callable[[dict, str], Path]:
    """Where a scene's file is: in the set the list is frozen to, else in its release. Raises
    TemplateError when the release or a file isn't there or can't be read, or when a break or
    the shots are longer than room, the frames a channel holds, or a break's file doesn't hold
    its bars (times)."""
    held = doc["frozen"]
    root = Path(places.releases_root())
    if held:
        try:
            held.check()
        except F.FrozenError as e:
            raise TemplateError(str(e)) from None
    find = lambda s, f: held.file(s["release"], f) if held else root / s["release"] / f  # noqa: E731
    for rel in () if held else sorted({s["release"] for s in doc["scenes"]}):
        if not (root / rel).is_dir():
            raise TemplateError(f"{doc['path']}: there's no release {rel}: `fourier releases` lists them")
    gone = [(s, f) for s in doc["scenes"] for f in scene_files(s) if not find(s, f).is_file()]
    if gone:
        s, f = gone[0]
        more = f", and {len(gone) - 1} more" if len(gone) > 1 else ""
        raise TemplateError(f"{doc['path']}: {s['name']}: {f} isn't in release {s['release']}{more}")
    seconds: dict[Path, float] = {}
    for s in doc["scenes"]:
        for f in scene_files(s):
            if (p := find(s, f)) not in seconds:
                try:
                    seconds[p] = sf.info(str(p)).duration
                except (sf.LibsndfileError, OSError):
                    seconds[p] = 0
            if not seconds[p]:
                raise TemplateError(f"{doc['path']}: {s['name']}: {f} is empty or isn't audio")
        if (n := sum(min(SHOT_S, seconds[find(s, x["file"])]) for x in s["shots"])) > room / SR:
            raise TemplateError(f"{doc['path']}: {s['name']}: its shots are {n:.1f} s, and a channel "
                                f"holds {room / SR:.0f} s")
        for b in s["breaks"]:
            if (n := round(b["bars"] * 240 / s["bpm"] * SR)) > room:
                raise TemplateError(f"{doc['path']}: {s['name']}: {b['file']}: {b['bars']:g} bars at "
                                    f"{s['bpm']:g} BPM are {n / SR:.1f} s, and a channel holds "
                                    f"{room / SR:.0f} s")
            if not times(seconds[find(s, b["file"])] * SR, b["bars"], s["bpm"]):
                raise TemplateError(f"{doc['path']}: {s['name']}: {b['file']} lasts "
                                    f"{seconds[find(s, b['file'])] * s['bpm'] / 240:.2f} bars at {s['bpm']:g} "
                                    f"BPM, and the list says {b['bars']:g}")
    return find


def heard(made: dict) -> str:
    """A fingerprint of what a scene's channels hold, their settings aside."""
    each = {hashlib.sha256(y.tobytes()).hexdigest() for _name, y, _settings in made.values()}
    return hashlib.sha256("".join(sorted(each)).encode()).hexdigest()


# --- sound ----------------------------------------------------------------------------------

def _mono(path, seconds: float | None = None) -> np.ndarray:
    return R._read(str(path), length=seconds).mean(axis=1)


def _pitched(x: np.ndarray, semitones: float) -> np.ndarray:
    if not semitones:
        return x
    f = Fraction(2 ** (-semitones / 12)).limit_denominator(500)
    return resample_poly(x, f.numerator, f.denominator)


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    """The mean of the n samples around each sample of x, with silence past its ends: a running
    sum, since np.convolve at a kernel this long starts BLAS threads for every sample, which
    takes minutes when several processes do it at once."""
    c = np.cumsum(np.r_[0, np.pad(x, (n - 1 - (n - 1) // 2, (n - 1) // 2))])
    return (c[n:] - c[:-n]) / n


def attack(x: np.ndarray) -> int:
    """The sample 3 ms before x speaks, or 0 when that isn't late."""
    w = _smooth(np.abs(x[:int(.3 * SR)]), 220)
    a = int(np.argmax(w > .3 * w.max())) - 132
    return a if a > 88 else 0


def _from_attack(x: np.ndarray) -> np.ndarray:
    if not (a := attack(x)):
        return x
    x = x[a:].copy()
    x[:44] *= np.linspace(0, 1, 44)
    return x


def _power(x: np.ndarray) -> np.ndarray:
    """K-weighted power of each sample; of stereo, the mean of its sides, so a file with two equal
    sides is as loud as either."""
    return R.weighted(x) ** 2 if x.ndim == 1 else (R.weighted(x.T) ** 2).mean(axis=0)


def loud(x: np.ndarray, shaped: bool = True) -> float:
    """K-weighted dB of x's loudest 200 ms, once a short decay has shaped it."""
    if shaped:
        x = (x.T * np.exp(-np.arange(len(x)) / SR / TAU)).T
    c = np.cumsum(np.r_[0, np.r_[_power(x), np.zeros(SR // 4)]])
    n = SR // 5
    return float(10 * np.log10((c[n:] - c[:-n]).max() / n + 1e-12))


def lufs(x: np.ndarray) -> float:
    """Loudness of a loop played round, all of it (ITU-R BS.1770, gated)."""
    c = np.cumsum(np.r_[0, _power(np.concatenate([x] * 3))])
    n, hop = int(.4 * SR), int(.1 * SR)
    p = (c[n::hop] - c[:-n:hop]) / n
    of = lambda q: -.691 + 10 * np.log10(q + 1e-12)     # noqa: E731
    p = p[of(p) > -70]
    if not len(p):
        return -70.0
    return float(of(p[of(p) > of(p.mean()) - 10].mean()))


def times(frames: float, bars: float, bpm: float) -> int:
    """How many times over a file of that many frames holds bars at about bpm: a four-bar file
    listed as two bars holds them twice. 0 when none of TIMES fits."""
    r = frames / (bars * 240 / bpm * SR)
    k = min(TIMES, key=lambda k: abs(r / k - 1))
    return k if abs(r / k - 1) <= STRETCH else 0


def break_audio(x: np.ndarray, bars: float, bpm: float) -> np.ndarray:
    n = round(bars * 240 / bpm * SR)
    if not (k := times(len(x), bars, bpm)):
        raise ValueError(f"it doesn't hold {bars:g} bars at about {bpm:g} BPM")
    x = x[:round(len(x) / k)]
    if abs(n - len(x)) > 2:
        x = resample(x, n)                  # a loop is periodic, which is what this assumes
    x = x.copy()
    x[-22:] *= np.linspace(1, 0, 22)
    peak = R.db(np.abs(resample_poly(np.tile(x, 2), 4, 1)).max())
    return x * 10 ** (min(BREAK_LUFS - lufs(x), BREAK_PEAK - peak) / 20)


def atmos_audio(x: np.ndarray) -> np.ndarray:
    n = min(int(.5 * SR), len(x) // 3)
    y, w = x[:len(x) - n].copy(), np.linspace(0, np.pi / 2, n)
    y[:n] = y[:n] * np.sin(w) + x[-n:] * np.cos(w)
    return y * min(10 ** ((ATMOS_DB - R.db(np.sqrt((y ** 2).mean()))) / 20), PEAK / max(np.abs(y).max(), 1e-9))


def hold(x: np.ndarray, room: int) -> tuple[np.ndarray, int]:
    """(audio, loop start) of a held note: it ends where its loop does. The loop is the steadiest
    1.6 s it has (or 80% of a shorter note), levelled so it doesn't pump, its end faded into what
    comes before its start. It ends by room, the frames a channel holds."""
    if len(x) < .3 * SR:
        raise ValueError("it's too short to hold")
    e = np.sqrt(np.maximum(_smooth(x ** 2, int(.05 * SR)), 0)) + 1e-6
    ref = float(np.median(e[int(.2 * SR):int(len(x) * .8)]))
    first, end = int(np.argmax(e > .5 * ref)) + int(.15 * SR), min(len(x) - 1, room)
    while end > first and e[end] < .4 * ref:
        end -= 1
    n = min(int(1.6 * SR), int((end - first) * .8))
    fade = min(int(.25 * SR), n // 3)
    if fade < 1:
        raise ValueError("it's too short to hold")
    hop, lev = int(.02 * SR), R.db(e / ref)
    starts = range(first + fade, max(first + fade + 1, end - n), hop)
    a = min(starts, key=lambda s: lev[s:s + n:hop].std() + abs(lev[s] - lev[min(s + n, len(lev) - 1)]))
    b = min(a + n, end)
    g = np.ones(len(x))
    g[a - fade:] = np.clip(ref / e[a - fade:], .5, 2)
    k = int(.12 * SR)
    x = x * _smooth(np.pad(g, k, "edge"), 2 * k + 1)[k:-k]
    w2 = np.linspace(0, np.pi / 2, fade)
    x[b - fade:b] = x[b - fade:b] * np.cos(w2) + x[a - fade:a] * np.sin(w2)
    return x[:b], a


def _to(x: np.ndarray, goal: float, shaped: bool) -> np.ndarray:
    return x * min(10 ** ((goal - loud(x, shaped)) / 20), PEAK / max(np.abs(x).max(), 1e-9))


def shot_audio(x: np.ndarray) -> np.ndarray:
    x = _from_attack(x)[:int(SHOT_S * SR)].copy()
    f = max(1, min(int(.15 * SR), len(x) // 4))
    x[-f:] *= np.linspace(1, 0, f)
    return _to(x, GOAL["shot"], False)


def voice_audio(x: np.ndarray, kind: str, tune: float, room: int) -> tuple[np.ndarray, int | None]:
    """(audio, loop start or None) of a tonal channel's sound."""
    x = _from_attack(_pitched(x, tune))
    if kind == "voice":
        f = min(220, len(x))
        x = x.copy()
        x[:f] *= np.linspace(0, 1, f)
        x, a = hold(x, room)
        return _to(x, GOAL[kind], False), a
    x = x[:min(int(ONE_SHOT_S * SR), room)].copy()
    f = max(1, min(int(.02 * SR), len(x) // 4))
    x[-f:] *= np.linspace(1, 0, f)
    return _to(x, GOAL[kind], True), None


# --- the banks ------------------------------------------------------------------------------

def eighths(frames: int, bars: float) -> list[int]:
    """A break's slice points: its 8th notes, every 2nd (and so on) when there are more than fit
    beside the whole loop's cue set."""
    n = max(1, round(bars * 8))
    step = 1
    while -(-n // step) > SM.MAX_CUE_SETS - 1:
        step *= 2
    return [round(i * frames / n) for i in range(0, n, step)]


def _pcm(x: np.ndarray) -> np.ndarray:
    if not np.isfinite(x).all():
        raise ValueError("it holds a sample that isn't a number")
    return np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16)


def _file_name(role: str, ch: int, path: str) -> str:
    stem = unicodedata.normalize("NFKD", Path(path).stem).encode("ascii", "ignore").decode().lower()
    return channel_name(role, ch, (re.sub(r"[^a-z0-9_-]+", "_", stem).strip("_") or "sound")[:60] + ".wav")


def bank(t: Template, scene: dict, find, room: int) -> dict[int, tuple[str, np.ndarray, SM.SquidChannel]]:
    """{channel: (file name, samples, settings)} of one scene. find: check's.
    room: the frames a channel holds."""
    out: dict[int, tuple[str, np.ndarray, SM.SquidChannel]] = {}
    roles = t.by_role()

    def sound(f, make, *args, seconds=room / SR):
        """make's audio of the file f; what goes wrong with it names the scene and the file."""
        try:
            got = make(_mono(find(scene, f), seconds), *args)
            _pcm(got[0] if isinstance(got, tuple) else got)
            return got
        except (ValueError, sf.LibsndfileError) as e:
            raise TemplateError(f"{t.listed['path'] if t.listed else ''}: {scene['name']}: {f}: {e}") from None

    def put(role, ch, path, x, cues=None):
        y = _pcm(x)
        out[ch] = (_file_name(role, ch, path), y, channel(t, ch, len(y), cues))
        return out[ch][2]

    lead = None
    for ch, b in zip(roles.get("break", ()), scene["breaks"], strict=True):
        x = sound(b["file"], break_audio, b["bars"], scene["bpm"], seconds=None)     # whole: a slow loop may be long
        marks = eighths(len(x), b["bars"])
        put("break", ch, b["file"], x, break_cues(len(x), marks))
        lead = lead or (b["file"], x, marks)
    for ch in roles.get("shadow", ()):
        if lead:
            put("shadow", ch, lead[0], lead[1], SM.break_cue_sets(len(lead[1]), lead[2])[1:])
    for ch in roles.get("shots", ()):
        parts = [sound(s["file"], shot_audio) for s in scene["shots"]]
        for p in parts:
            p[-min(SHOT_FADE, len(p)):] *= np.linspace(1, 0, min(SHOT_FADE, len(p)))
        put("shots", ch, scene["shots"][0]["file"], np.concatenate(parts), hit_cues(map(len, parts)))
    for ch in roles.get("atmos", ()):
        s = put("atmos", ch, scene["atmos"]["file"], sound(scene["atmos"]["file"], atmos_audio))
        s.xfade = 0                         # its seam is already faded
    for ch, v in zip(roles.get("tonal", ()), scene["voices"], strict=True):
        x, a = sound(v["file"], voice_audio, v["as"], v.get("tune", 0), room)
        s = put("tonal", ch, v["file"], x, None if a is None else [SM.CueSet(0, 2 * a, 2 * len(x))])
        if a is not None:
            s.loop_mode, s.xfade = 3, 0     # loops while the gate is high (manual p.11)
            if "decay" not in t.channels[ch]:
                s.decay = panel_raw(HOLD_DECAY)
    return dict(sorted(out.items()))
