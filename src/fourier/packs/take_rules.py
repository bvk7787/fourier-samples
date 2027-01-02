"""Picking recorded takes of one drum for a round-robin channel, by measurement (packs/samples_ii.py).

A device that ignores velocity plays a channel's takes in turn at full level, so a take that is
louder, darker or on another note than the rest jumps out every time round. These rules choose
the takes that belong together, and shape each piece with one gain, never one per take (but for
hardest and even_out, which a recipe asks for when a pack has one hit a strength):

  read       mono by averaging (the louder side when that would cancel more than MONO_LOSS dB, one
             choice for a whole set), starting 1 ms before the hit, its tail ended and faded
  reject     the same audio twice, a second hit in the file, a closed hat that rings half open
  group      takes within WINDOW dB of each other, none further than TONE dB in tone from its
             siblings; kicks within 15% in pitch, snares on one note (SNARE_PITCH)
  choose     the loudest group with enough takes, then those nearest its middle, an odd number:
             the module repeats one shuffled order, and an even count locks to a 4- or 8-hit bar
  shorten    a kick, snare or closed hat that rings past its limit, by a smooth decay

The numbers are starting points, set by listening to acoustic kits: a recipe has no setting for them.
Nothing here reads the master or takes part in curation.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter, resample_poly, sosfilt

SR = 44100
PIECES = ("kick", "snare", "hat", "open", "ride")
TAKES = {"kick": (5, 3), "snare": (7, 5), "hat": (7, 5), "open": (5, 3), "ride": (5, 3)}
#                                 takes wanted, and the least a kit passes with; always odd
WINDOW = {"kick": 2.5, "snare": 4.0, "hat": 4.0, "open": 4.0, "ride": 4.0}
#                                 dB from the loudest take to the quietest, over the first 120 ms
TONE = 6.0                      # dB a take's 24-band tone may sit from its siblings (their median)
KICK_PITCH = 0.15               # how far a kick's pitch may sit from the set's
SNARE_PITCH = 0.03              # ...and a snare's note: half a semitone
MAX_S = {"kick": 0.8, "snare": 1.0, "hat": 0.6, "open": 2.5, "ride": 4.0}       # longest file
CLEAR_S = {"kick": 0.3, "snare": 0.3, "hat": 0.25, "open": 1.0, "ride": 1.0}
#                                 clean time a hit needs before the next one in a long recording
FADE_S = {"kick": 0.15, "snare": 0.1, "hat": 0.08}                      # a cymbal: see _trim
RING = {"kick": (0.30, 0.25), "snare": (0.25, 0.18), "hat": (0.30, 0.30)}
#                                 seconds to fall 30 dB: the most, and what a longer one is cut to
HAT_OPEN = 0.45                 # a closed hat ringing longer is a half-open one
SHORT = 882                     # samples, 20 ms
SILENT = 1e-3                   # a peak under -60 dBFS is no hit
MONO_LOSS = 1.5                 # dB an average of two sides may cancel
CEILING_DB, LIMIT_MAX = -1.0, 3.0       # dBFS peak, and the most dB a peak is turned down to it


@dataclass
class Take:
    """One hit: a library file, or a stretch of a long recording."""
    path: str                   # the library file
    at: float = 0.0             # seconds into it
    length: float | None = None     # seconds; None: the whole file
    audio: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)
    start: int = 0              # where audio starts in what was read, in samples at SR
    shape: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)
    #                             the gain of every sample since: fades, damping, even_out

    @property
    def label(self) -> str:
        return os.path.basename(self.path) + (f" @ {self.at:.3f}" if self.length else "")


# --- measuring ------------------------------------------------------------------------------

def db(x):
    return 20 * np.log10(np.maximum(x, 1e-9))


def level(m, seconds: float = 0.12) -> float:
    """A hit's level: RMS of its first 120 ms, in dBFS."""
    return float(db(np.sqrt((m[: int(seconds * SR)] ** 2).mean())))


def weighted(m):
    """The K weighting loudness meters use (ITU-R BS.1770), at 44.1 kHz: how loud a bright hat
    sounds beside a snare."""
    m = lfilter([1.5308412, -2.6509800, 1.1690790], [1, -1.6636551, .7125954], m)
    return lfilter([1, -2, 1], [1, -1.9891697, .9891990], m)


def _envelope(m, window: float = .01, hop: float = .005):
    n = int(window * SR)
    return db(np.sqrt(np.convolve(m ** 2, np.ones(n) / n, "same")[:: int(hop * SR)] + 1e-14))


def ring(m) -> float:
    """Seconds a hit takes to fall 30 dB from its peak."""
    e = _envelope(m)
    p = int(np.argmax(e))
    below = np.where(e[p:] < e[p] - 30)[0]
    return float(below[0] * .005) if len(below) else len(m) / SR


def _spectrum(m, seconds: float):
    x = m[: int(seconds * SR)]
    return np.fft.rfftfreq(65536, 1 / SR), np.abs(np.fft.rfft(x, 65536)) ** 2


def _peak_in(m, seconds: float, lo: float, hi: float) -> float:
    f, a = _spectrum(m, seconds)
    k = (f > lo) & (f < hi)
    return float(f[k][np.argmax(a[k])])


def kick_pitch(m) -> float:
    return _peak_in(m, .4, 30, 200)


def snare_note(m) -> float:
    return _peak_in(m, .3, 120, 450)


def low_end(m) -> float:
    """dB of a kick's energy at 25 to 150 Hz over the rest."""
    f, a = _spectrum(m, .6)
    return float(10 * np.log10(a[(f > 25) & (f < 150)].sum() / a[(f >= 150) & (f < 10000)].sum()))


def _bands(m):
    f, a = _spectrum(m, .25)
    edges = np.geomspace(40, 16000, 25)
    v = np.array([a[(f >= x) & (f < y)].mean() for x, y in zip(edges, edges[1:])])
    v = 10 * np.log10(v / v.max() + 1e-5)
    return v - v.mean()


def second_hit(m) -> bool:
    """Whether another hit starts in the file: above 2 kHz, a jump of 10 dB after the first
    40 ms, to within 35 dB of the peak."""
    h, w, skip = sosfilt(butter(2, 2000, "high", fs=SR, output="sos"), m), 132, 13
    e = db(np.sqrt(np.array([(h[i: i + w] ** 2).mean() for i in range(0, len(h) - w, w)]) + 1e-14))
    top = e.max()
    return any(e[i] > top - 35 and e[i] > e[max(skip - 5, i - 5): i].min() + 10
               and e[i] > e[i - 1] + 6 for i in range(skip + 1, len(e)))


# --- reading --------------------------------------------------------------------------------

def _read(path: str, start: float = 0.0, length: float | None = None):
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        f.seek(int(max(0, start) * sr))
        x = f.read(int(length * sr) if length else -1, always_2d=True)
    return resample_poly(x, SR, sr, axis=0) if sr != SR else x


def find_hits(path: str, piece: str, within: float = 6, time=(0, 9e9), spacing=(0, 9e9)) -> list[Take]:
    """The hits in one long recording. Every jump of 10 dB starts one, and it ends at the next.
    Kept: those within dB of the loudest, inside time (seconds) and with spacing seconds to the
    next hit, which tells a closed hat from an open one."""
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        a = np.abs(f.read(always_2d=True)).max(1)
    n = 64
    k = len(a) // n
    if not k:
        return []
    e, dt = a[: k * n].reshape(k, n).max(1), n / sr
    on = [0] if e[:8].max() > .004 else []                  # one at the very start
    last = 0.0 if on else -9.0
    for i in range(8, k):
        if (e[i] > .004 and i * dt - last > .05
                and e[i] > 3 * e[max(0, i - 24): max(1, i - 2)].max()):
            on.append(i)
            last = i * dt
    top, out = db(e.max()), []
    for i, j in zip(on, on[1:] + [k]):
        peak = float(db(e[i: min(j, i + int(.05 / dt))].max()))
        long = (j - i) * dt - .03
        if (peak >= top - within and time[0] <= i * dt <= time[1]
                and spacing[0] <= long <= spacing[1] and long >= CLEAR_S[piece]):
            out.append(Take(path, i * dt - .006, long))
    return out


def _trim(m, piece: str) -> tuple[np.ndarray, int, np.ndarray]:
    """(the hit, where it starts in m, the gain of each of its samples)."""
    whole = len(m)
    e = np.abs(m)
    if e[: int(.15 * SR)].max() < .1 * e.max():             # silence or room noise before the hit
        m = m[max(0, int(np.argmax(e > .1 * e.max())) - 88):]
        e = np.abs(m)
    peak = int(np.argmax(e[: int(.15 * SR)]))
    first = int(np.where(e[: peak + 1] > .1 * e[peak])[0][0])
    m = m[max(0, first - 44):].copy()                       # 1 ms before the hit
    start = whole - len(m)
    q = _envelope(m, .05)
    p = int(np.argmax(q))
    below = np.where(q[p:] < q[p] - 50)[0]
    full = int((p + below[0]) * .005 * SR) + 2205 if len(below) else len(m)
    end = min(len(m), full, int(MAX_S[piece] * SR))
    m = m[:end]
    fade = FADE_S.get(piece, .6 if end < full else .25)     # a cymbal cut while it rings: longer
    n = min(int(fade * SR), end // 2)
    shape = np.ones(end)
    for y in (m, shape):
        y[-n:] *= .5 + .5 * np.cos(np.linspace(0, np.pi, n))
        y[:22] *= np.linspace(0, 1, 22)
    return m, start, shape


def load(takes: list[Take], piece: str, side: int | None | str = "measure"
         ) -> tuple[int | None, list[str]]:
    """Fill in each take's audio, dropping from takes what can't be read or is silent. Returns
    the side the set was read from (None: the average of both), measured unless side gives it,
    and a line for each take dropped."""
    kept, xs, said = [], [], []
    for t in takes:
        try:
            x = _read(t.path, t.at, t.length)
        except (RuntimeError, OSError) as e:        # soundfile's LibsndfileError is a RuntimeError
            said.append(f"{t.label}: can't be read ({e})")
            continue
        if len(x) < SHORT:
            said.append(f"{t.label}: too short for a hit")
            continue
        if np.abs(x).max() < SILENT:
            said.append(f"{t.label}: silent")
            continue
        kept.append(t)
        xs.append(x)
    if not kept:
        takes.clear()
        return None, said
    if side == "measure":
        loss = [10 * np.log10((x.mean(1) ** 2).mean() / ((x ** 2).mean() + 1e-14) + 1e-14)
                for x in xs]
        side = None
        if min(loss) < -MONO_LOSS:
            wide = [x for x in xs if x.shape[1] > 1]
            side = int(np.argmax(sum((x[:, :2] ** 2).mean(0) for x in wide)))
    takes.clear()
    for t, x in zip(kept, xs):
        m = x.mean(1) if side is None else x[:, min(int(side), x.shape[1] - 1)]
        if np.abs(m).max() < SILENT:
            said.append(f"{t.label}: silent on the side its set is read from")
            continue
        t.audio, t.start, t.shape = _trim(m, piece)
        takes.append(t)
    return None if side is None else int(side), said


# --- choosing -------------------------------------------------------------------------------

def _no_copies(takes: list[Take]) -> tuple[list[Take], list[str]]:
    kept, sounds, copies = [], [], []
    n = int(.1 * SR)
    for t in takes:
        u = t.audio[:n] / (np.sqrt((t.audio[:n] ** 2).sum()) + 1e-12)
        if len(u) == n and any(len(v) == n and ((u - v) ** 2).sum() < 1e-6 for v in sounds):
            copies.append(t.label)
            continue
        kept.append(t)
        sounds.append(u)
    return kept, copies


def _alike(group: list[int], bands) -> list[int]:
    """The group without its odd ones out: the take furthest in tone from its siblings goes
    until none is past TONE."""
    group = list(group)
    while len(group) > 1:
        b = bands[group]
        d = np.sqrt(((b[:, None] - b[None]) ** 2).mean(-1))
        far = np.array([np.median(np.delete(d[i], i)) for i in range(len(group))])
        worst = int(np.argmax(far))
        if far[worst] <= TONE:
            break
        group.pop(worst)
    return group


def choose(takes: list[Take], piece: str, snare_rules: bool = True) -> tuple[list[Take], list[str]]:
    """The takes a channel plays, in the pool's order, and a note for each kind left out."""
    takes, copies = _no_copies(takes)
    said = [f"the same audio twice: {c}" for c in copies]
    n = len(takes)
    takes = [t for t in takes if not second_hit(t.audio)]
    if len(takes) < n:
        said.append(f"{n - len(takes)} with a second hit")
    if piece == "hat":
        n = len(takes)
        takes = [t for t in takes if ring(t.audio) <= HAT_OPEN]
        if len(takes) < n:
            said.append(f"{n - len(takes)} half open")
    if not takes:
        return [], said
    want, _least = TAKES[piece]
    lv = np.array([level(t.audio) for t in takes])
    bands = np.array([_bands(t.audio) for t in takes])
    order = np.argsort(lv)
    best: tuple[int, float, list[int]] = (0, -99.0, [])
    for a in range(len(order)):
        group = _alike([i for i in order[a:] if lv[i] - lv[order[a]] <= WINDOW[piece]], bands)
        if piece == "kick" and len(group) > 2:
            f = np.array([kick_pitch(takes[i].audio) for i in group])
            group = [i for i, x in zip(group, f) if abs(x / np.median(f) - 1) <= KICK_PITCH]
        if piece == "snare" and snare_rules and len(group) > 2:
            f = np.array([snare_note(takes[i].audio) for i in group])
            near = np.abs(f[:, None] / f[None] - 1) <= SNARE_PITCH
            mine = near[:, int(np.argmax(near.sum(0)))]
            group = [i for i, ok in zip(group, mine) if ok]
        score = (min(len(group), want), float(np.median(lv[group])) if group else -99.0)
        if score > best[:2]:
            best = (*score, group)
    group = best[2]
    count = min(want, len(group))
    count -= count > 0 and count % 2 == 0
    mid = np.median(lv[group]) if group else 0
    return [takes[i] for i in sorted(sorted(group, key=lambda i: abs(lv[i] - mid))[:count])], said


def hardest(takes: list[Take], piece: str, count: int, snare_rules: bool = True) -> list[Take]:
    """The count hardest hits, in the pool's order, for even_out. Copies, second hits, half-open
    hats and hits on another note stay out; level and tone may differ, as a softer hit's do."""
    place = {id(t): i for i, t in enumerate(takes)}
    takes = sorted(takes, key=lambda t: -level(t.audio))    # of two copies the louder stays, and
    takes = [t for t in _no_copies(takes)[0] if not second_hit(t.audio)     # of two notes too
             and not (piece == "hat" and ring(t.audio) > HAT_OPEN)]
    if len(takes) > 2 and (piece == "kick" or piece == "snare" and snare_rules):
        f = np.array([(kick_pitch if piece == "kick" else snare_note)(t.audio) for t in takes])
        near = np.abs(f[:, None] / f[None] - 1) <= (KICK_PITCH if piece == "kick" else SNARE_PITCH)
        mine = near[:, int(np.argmax(near.sum(0)))]
        takes = [t for t, ok in zip(takes, mine) if ok]
    return sorted(takes[:count], key=lambda t: place[id(t)])


# --- shaping --------------------------------------------------------------------------------

def even_out(takes: list[Take]) -> None:
    """Turn every take up to the loudest one's level."""
    top = max((level(t.audio) for t in takes), default=0.0)
    for t in takes:
        g = 10 ** ((top - level(t.audio)) / 20)
        t.audio, t.shape = t.audio * g, t.shape * g


def damping(m, limit: float, target: float):
    """The gain that shortens a drum that rings past limit to target, with a smooth decay from
    40 ms after the hit, like a pillow in a kick; None for one that doesn't."""
    if ring(m) <= limit:
        return None
    t = np.maximum(np.arange(len(m)) - int(.04 * SR), 0) / SR
    g = np.ones(len(m))
    for rate in range(10, 500, 5):
        g = 10 ** (-rate * t / 20)
        if ring(m * g) <= target:
            break
    return g


def shorten(takes: list[Take], piece: str, snare_rules: bool = True) -> int:
    """Damp the takes that ring too long (a snare set as one, so its takes match); how many."""
    if piece not in RING or (piece == "snare" and not snare_rules):
        return 0
    most, target = RING[piece]
    if piece == "snare":
        if all(ring(t.audio) <= most for t in takes):
            return 0
        most = target
    n = 0
    for t in takes:
        g = damping(t.audio, most, target)
        if g is not None:
            t.audio, t.shape = t.audio * g, t.shape * g
            n += 1
    return n


def limit(m) -> tuple[np.ndarray, float]:
    """Turn down only what goes over CEILING_DB, 1 ms in and 5 ms out. Returns the audio and
    the dB its loudest peak was over."""
    c = 10 ** (CEILING_DB / 20)
    over = float(db(np.abs(m).max() / c))
    if over <= 0:
        return m, 0.0
    w = 44
    need = np.pad(np.minimum(1, c / np.maximum(np.abs(m), 1e-9)), (0, w), constant_values=1)
    ahead = np.lib.stride_tricks.sliding_window_view(need, w + 1).min(1)
    release, gain, cur = np.exp(-1 / (.005 * SR)), np.empty(len(ahead)), 1.0
    for i, v in enumerate(ahead):
        cur = min(v, 1 - (1 - cur) * release)
        gain[i] = cur
    gain = np.convolve(np.pad(gain, (w, 0), mode="edge"), np.ones(w + 1) / (w + 1), "valid")
    return np.clip(m * gain, -c, c), over
