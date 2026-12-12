"""A read-only model of the ALM Squid Salmple's USB loader: what it would load from a stick, an
ALM022 folder, a squid_salmple render or one WAV, and where it would ignore, lose or surprise.

Every rule is an entry of RULES, with its severity and where it's known from:

  manual pN      the ALM022 manual v0.7 (firmware 188), printed page N
  vNNN           ALM's firmware changelog, version NNN
  research       real banks from squidbanks.com, read byte by byte (2026-12-02)
  SquidManager   its metadata reader and writer, as devices/squid_meta ports them

ERROR: the Squid ignores or loses something. WARN: what it does is unknown, or likely
surprising. INFO: worth knowing. `check` reads files and writes nothing.

Cue positions are bytes into the 16-bit mono audio (2 a sample), as the `busy` chunk holds
them. With FOURIER_SQUID_ORACLE set to SquidManager's own reader (squid_oracle, kept outside
this repo), each `busy` chunk is also read by it, and any field it and squid_meta read
differently is reported.
"""
from __future__ import annotations

import json
import os
import re
import struct
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import squid_facts as SF
from . import squid_meta as SM

ERROR, WARN, INFO = "ERROR", "WARN", "INFO"

# The stick's layout and counts are squid_facts'. Two limits are the device profile's
# (config/devices/squid_salmple.yaml), read by check() so a profile of your own is followed:
# paths.shown_name_length (manual p22: the first 8 characters of a name show) and
# audio.max_duration_s (manual p21: longer than 11 s is truncated, 485,100 frames).
BANK_NAME = re.compile(re.escape(SF.BANK_PREFIX.strip()) + r" (\d+)", re.IGNORECASE)
CHANNELS = range(1, SF.CHANNELS + 1)
RATE = SM.SAMPLE_RATE           # manual p23: 44.1 kHz, otherwise ignored
BITS = (16, 24)                 # manual p23; 24 bit becomes 16 (v165)
SURE_FRAMES = SM.MAX_FRAMES     # SquidManager's 524,287; research: ALM's own bank ships
#                                 507,150-frame files, so the real cut lies between
FACTORY_FRAMES = 524288         # research (2026-12-12): the stick that ships with the module
#                                 holds 16 files of 524,288 frames (11.89 s, its CV banks), so
#                                 the module loads that long a file; past it is an ERROR
MAX_CUE_SETS = SM.MAX_CUE_SETS  # v88, v125, v141: 64 cue sets
SPEED_DEVICE = 32750            # research: the device saves 32750 on every channel
SPEED_MANAGER = 32767           # SquidManager: a new sample's speed on channels 1 to 5
ORACLE_ENV = "FOURIER_SQUID_ORACLE"
RENDER_MARKER = ".fourier-render"   # packs/render.RENDER_MARKER: a finished render

RULES: dict[str, tuple[str, str]] = {
    # the stick
    "no-alm022": (ERROR, "manual p19: banks and the Pool load from a top-level /ALM022"),
    "too-many-sets": (ERROR, "manual p20: 16 bank sets a stick, the default one included"),
    "set-name-over-8": (ERROR, "manual p20: a set's name is 8 characters at most"),
    "set-name-long": (INFO, "manual p20 allows 8 characters; v129's only example is 'Set ABCD'"),
    "name-form": (WARN, "manual p20 and p22 spell 'Set ' and 'Bank N'; another case or a "
                        "leading zero is unknown"),
    "bank-number": (ERROR, "manual p19: banks 1 to 99"),
    "not-read": (INFO, "manual p22: the Squid reads Pool, 'Set ' and 'Bank N' folders, the "
                       "channel folders and info.txt"),
    "bank-name-missing": (INFO, "manual p22: info.txt, the bank's name, is optional"),
    "bank-name-long": (INFO, "manual p22: the first 8 characters of info.txt show"),
    "bank-name-ascii": (WARN, "manual p22: info.txt is ASCII"),
    "channel-missing": (WARN, "research: the device writes all 8 channels, an empty one as a "
                              "1900-byte WAV; v165 clears audio on a failed or empty load, and "
                              "a missing channel's is unknown"),
    "channel-empty-folder": (INFO, "manual p22: a channel folder holds the channel's WAV"),
    "channel-many-wavs": (WARN, "manual p22: one WAV a channel folder; which of several loads "
                                "is unknown"),
    "fallback-shadowed": (ERROR, "manual p22: Chan-00x.wav loads only when the numbered "
                                 "folder doesn't exist, and this one holds no WAV"),
    "fallback-unused": (INFO, "manual p22: the numbered folder's WAV loads, and Chan-00x.wav "
                              "beside it doesn't (a bank saved in both layouts)"),
    "hidden-wav": (WARN, "research: Finder's '._' files ride along on FAT; whether the Squid "
                         "lists or loads them is unknown"),
    "names-alike": (WARN, "manual p22: names show their first 8 characters"),
    "pool-names-alike": (INFO, "v182 makes Pool file names scroll, and the p21 screen shows "
                               "whole names; alike in 8 characters is worth knowing"),
    # the Pool
    "pool-entries": (ERROR, "manual p21, v186: 256 entries a Pool folder"),
    "pool-order": (WARN, "v137 sorts the Pool alphabetically; where case puts a name is "
                         "unknown"),
    # one WAV
    "not-wav": (ERROR, "manual p23: the Squid loads WAV files"),
    "riff-chunk": (ERROR, "RIFF: a chunk runs past its parent; what follows is lost"),
    "riff-size": (WARN, "RIFF: the sizes and the file length disagree"),
    "no-fmt-data": (ERROR, "RIFF: a WAV needs a fmt and a data chunk"),
    "format-ignored": (ERROR, "manual p23: 16 or 24-bit PCM at 44.1 kHz, otherwise ignored"),
    "format-unknown": (WARN, "manual p21, p23 name mono and stereo PCM; extensible headers or "
                             "more channels are unknown"),
    "converted": (INFO, "manual p21: stereo is made mono; v165: 24 bit becomes 16"),
    "too-long": (ERROR, "manual p21: past 11 s is truncated; past the 524,288 frames of the "
                        "module's own factory files nothing is sure"),
    "near-11-s": (WARN, "manual p21 cuts at 11 s, ALM's bank ships 507,150 frames and its "
                        "factory stick 524,288, SquidManager allows 524,287: where it cuts is "
                        "unknown"),
    "no-audio": (INFO, "research: an empty channel is a WAV with no audio"),
    # the busy chunk
    "busy-unknown": (ERROR, "v88: metadata the Squid doesn't know is ignored"),
    "busy-version": (WARN, "SquidManager reads versions 115 to 119; v97, v189 and v190 load "
                           "older ones, unchecked here"),
    "busy-inside-riff": (WARN, "SquidManager and the device's files keep busy after the RIFF "
                               "chunk; inside it is unknown"),
    "busy-too-many": (ERROR, "v88: 64 cue sets at most"),
    "busy-cue": (ERROR, "v88: a bad cue point is trimmed"),
    "cue-near-11-s": (WARN, "manual p21 cuts at 11 s, ALM's bank ships 507,150 frames, "
                            "SquidManager allows 524,287: whether a cue past 11 s is kept is "
                            "unknown"),
    "busy-cue-odd": (WARN, "SquidManager: cues count bytes, 2 a sample"),
    "busy-cue-empty": (WARN, "SquidManager: a (0, 0, 0) cue set plays nothing"),
    "busy-current": (ERROR, "SquidManager: the current cue set is one of the sets"),
    "busy-no-cues": (WARN, "SquidManager keeps one default cue set for 0; the device is "
                           "unknown"),
    "busy-end": (WARN, "SquidManager: end_of_data is twice the frames"),
    "speed-default": (WARN, "research: the device saves speed 32750 on channels 1 to 5, "
                            "SquidManager 32767; which is unity is unknown"),
    "speed-locked": (WARN, "SquidManager and the device store 32750 on channels 6 to 8"),
    "oracle-differs": (WARN, "SquidManager's own reader (FOURIER_SQUID_ORACLE) reads a field "
                             "otherwise"),
    # markers
    "cue-chunk": (ERROR, "RIFF: a cue chunk too short for its points; markers are lost"),
    "cue-after-data": (INFO, "research: ALM's own downloadable banks put the cue chunk after "
                             "data in loops with markers; files the module saves have it before"),
    "marker-lead-in": (WARN, "manual p14 makes markers cue sets, and v108 stopped ignoring a "
                             "first marker after the start; whether the audio before it is a "
                             "set is unknown"),
    "marker-past-end": (ERROR, "v88: a bad cue point is trimmed"),
    "marker-order": (WARN, "manual p14: markers become cue sets; out of order or doubled is "
                           "unknown"),
    "marker-too-many": (ERROR, "v88, v141: 64 cue sets at most"),
    "marker-position": (WARN, "RIFF cue points hold a position twice; which the Squid reads "
                              "is unknown"),
    "markers-and-busy": (WARN, "manual p14: markers become cue sets on load; beside a busy "
                               "chunk's sets, which wins is unknown"),
}


@dataclass
class Finding:
    severity: str
    rule: str
    where: str
    text: str


@dataclass
class Wav:
    path: str
    loads: bool = False
    chunks: list[str] = field(default_factory=list)
    channels: int = 0
    rate: int = 0
    bits: int = 0
    frames: int = 0                 # in the data chunk
    kept_frames: int = 0            # mono, after the 11 s cut (its lower bound)
    busy_version: int | None = None
    speed: int | None = None
    markers: list[int] = field(default_factory=list)       # sample positions, file order
    cue_sets: list[list[int]] = field(default_factory=list)  # [start, loop, end] in bytes
    cue_source: str = ""            # busy, markers, or "" (one set, the whole sample)
    current_cue_set: int = 0


@dataclass
class Channel:
    number: int
    file: str | None = None         # relative to ALM022
    via: str = ""                   # folder, fallback, or "" (empty)
    shown: str = ""


@dataclass
class Bank:
    number: int
    folder: str
    name: str = ""                  # what the Squid shows of info.txt
    channels: list[Channel] = field(default_factory=list)


@dataclass
class BankSet:
    folder: str                     # "" for the default set
    name: str                       # what the Squid shows
    banks: list[Bank] = field(default_factory=list)


@dataclass
class PoolFolder:
    path: str                       # relative to ALM022
    entries: list[str] = field(default_factory=list)   # the Squid's order
    shown: list[str] = field(default_factory=list)


@dataclass
class Report:
    path: str
    kind: str                       # stick, alm022, render or wav
    sets: list[BankSet] = field(default_factory=list)
    pool: list[PoolFolder] = field(default_factory=list)
    wavs: list[Wav] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    # the profile's limits the check used (check sets them); left out of the JSON
    shown: int = field(default=0, repr=False)
    max_frames: int = field(default=0, repr=False)

    def add(self, rule: str, where: str, text: str) -> None:
        self.findings.append(Finding(RULES[rule][0], rule, where, text))

    def count(self, severity: str) -> int:
        return sum(f.severity == severity for f in self.findings)

    def to_json(self) -> str:
        out = asdict(self)
        del out["shown"], out["max_frames"]
        return json.dumps(out, indent=1)


def check(path, device=None) -> Report:
    """What the Squid would make of path: a stick (holding ALM022), an ALM022 folder or a
    squid_salmple render (which holds what goes in ALM022), or one WAV. device: the
    squid_salmple profile whose name length and channel time it holds files to (default: the
    one `fourier devices show squid_salmple` prints, yours when you override it)."""
    path = Path(path)
    from .loader import NAME_LENGTH_RANGE, DeviceLoader
    if device is None:
        device = DeviceLoader().load("squid_salmple")
    shown = device.shown_name_length or NAME_LENGTH_RANGE[1]      # none stated: whole names
    limit = min(int(float(device.max_duration_s) * RATE), SURE_FRAMES) if device.max_duration_s \
        else SURE_FRAMES                        # past SquidManager's limit nothing is sure
    r = _report(path, shown, limit)
    if path.is_file():
        r.kind = "wav"
        number = _channel_number(path)
        r.wavs.append(check_wav(path, path.name, number, r))
        return r
    alm = _child(path, SF.ALM_DIR, dirs=True)
    if alm:
        r.kind = "stick"
    elif path.name.casefold() == SF.ALM_DIR.casefold():
        r.kind, alm = "alm022", path
    elif (path / RENDER_MARKER).is_file():
        r.kind, alm = "render", path
    else:
        r.kind = "stick"
        r.add("no-alm022", str(path), "no ALM022 folder here: the Squid loads nothing")
        return r
    _check_alm(alm, r)
    return r


def _report(path: Path, shown: int, max_frames: int) -> Report:
    r = Report(str(path), "")
    r.shown, r.max_frames = shown, max_frames
    return r


# --- the stick ------------------------------------------------------------------------------

def _child(folder: Path, name: str, dirs: bool):
    """folder's entry named name, ignoring case as FAT does."""
    try:
        for p in sorted(folder.iterdir()):
            if p.name.casefold() == name.casefold() and p.is_dir() == dirs:
                return p
    except OSError:
        pass
    return None


def _channel_number(path: Path) -> int | None:
    """The bank channel a WAV sits in: its numbered folder, or its Chan-00x name."""
    if path.parent.name in {str(c) for c in CHANNELS}:
        return int(path.parent.name)
    m = re.fullmatch(r"chan-00([1-8])\.wav", path.name, re.IGNORECASE)
    return int(m.group(1)) if m else None


def _shown(name: str, r: Report) -> str:
    """The first 8 characters (p22; the profile's shown_name_length), of the whole name: p21's
    Pool shows "Clap.wav"."""
    return name[:r.shown]


def _check_alm(alm: Path, r: Report) -> None:
    rel = lambda p: p.relative_to(alm).as_posix()   # noqa: E731
    default = BankSet("", "DEFAULT")
    named: list[tuple[str, Path]] = []
    for p in sorted(alm.iterdir()):
        n = p.name
        if n.startswith("."):
            continue
        k = len(SF.SET_PREFIX)
        if p.is_dir() and n.casefold() == SF.POOL_DIR.casefold():
            if n != SF.POOL_DIR:
                r.add("name-form", n, f"'{n}' is spelled '{SF.POOL_DIR}' in the manual (p21)")
            _check_pool(alm, p, r)
        elif p.is_dir() and n[:k].casefold() == SF.SET_PREFIX.casefold() and len(n) > k:
            named.append((n[k:], p))
            if not n.startswith(SF.SET_PREFIX):
                r.add("name-form", n, f"'{n}': the manual spells the prefix '{SF.SET_PREFIX}'")
        elif p.is_dir() and BANK_NAME.fullmatch(n):
            _check_bank(alm, p, default, r)
        else:
            r.add("not-read", n, "the Squid doesn't read this")
    named.sort(key=lambda s: s[0].casefold())       # assumed: the Pool's order (v137)
    sets = [default]
    for name, p in named:
        if len(name) > SF.SET_NAME_MAX:
            r.add("set-name-over-8", rel(p), f"'{name}' is {len(name)} characters")
        elif len(name) > SF.SET_NAME_SURE:
            r.add("set-name-long", rel(p), f"'{name}' is {len(name)} characters")
        s = BankSet(rel(p), _shown(name, r))
        for b in sorted(p.iterdir()):
            if b.name.startswith("."):
                continue
            if b.is_dir() and BANK_NAME.fullmatch(b.name):
                _check_bank(alm, b, s, r)
            else:
                r.add("not-read", rel(b), "the Squid doesn't read this in a bank set")
        sets.append(s)
    for s in sets:
        s.banks.sort(key=lambda b: b.number)
    if len(sets) > SF.MAX_SETS:
        past = ", ".join(s.folder for s in sets[SF.MAX_SETS:])
        r.add("too-many-sets", SF.ALM_DIR, f"{len(sets)} bank sets with the default; past "
                                           f"{SF.MAX_SETS} (in the order assumed here): {past}")
    alike = _alike([s.folder[len(SF.SET_PREFIX):] for s in sets[1:]], lambda n: n, r)
    for group in alike:
        r.add("names-alike", SF.ALM_DIR, f"sets show as '{_shown(group[0], r)}': "
                                         f"{', '.join(group)}")
    r.sets = sets


def _check_bank(alm: Path, folder: Path, s: BankSet, r: Report) -> None:
    rel = lambda p: p.relative_to(alm).as_posix()   # noqa: E731
    m = BANK_NAME.fullmatch(folder.name)
    number = int(m.group(1)) if m else 0
    if not 1 <= number <= SF.MAX_BANKS:
        r.add("bank-number", rel(folder), f"bank {number} isn't loaded")
        return
    if folder.name != f"{SF.BANK_PREFIX}{number}":
        r.add("name-form", rel(folder), f"'{folder.name}' is spelled '{SF.BANK_PREFIX}{number}' "
                                        f"in the manual")
    bank = Bank(number, rel(folder))
    info = _child(folder, SF.INFO_TXT, dirs=False)
    if info is None:
        r.add("bank-name-missing", rel(folder), "no info.txt")
    else:
        raw = info.read_bytes()
        line = re.split(rb"[\r\n]", raw, maxsplit=1)[0]
        if not line.isascii():
            r.add("bank-name-ascii", rel(info), f"{line!r} isn't ASCII")
        text = line.decode("ascii", errors="replace")
        bank.name = text[:SF.INFO_CHARS]
        if len(line) > SF.INFO_CHARS:
            r.add("bank-name-long", rel(info), f"'{text}' shows as '{bank.name}'")
    known = {str(c) for c in CHANNELS} | {SF.CHANNEL_FILE.format(c).casefold() for c in CHANNELS} \
        | {SF.INFO_TXT}
    for p in sorted(folder.iterdir()):
        if not p.name.startswith(".") and p.name.casefold() not in known:
            r.add("not-read", rel(p), "the Squid doesn't read this in a bank")
    for c in CHANNELS:
        ch = Channel(c)
        sub = folder / str(c) if (folder / str(c)).is_dir() else None
        fallback = _child(folder, SF.CHANNEL_FILE.format(c), dirs=False)
        if sub is not None:
            wavs = sorted(p for p in sub.iterdir() if p.is_file()
                          and p.suffix.casefold() == ".wav")
            hidden = [p for p in wavs if p.name.startswith(".")]
            wavs = [p for p in wavs if not p.name.startswith(".")]
            for p in hidden:
                r.add("hidden-wav", rel(p), "a hidden WAV in a channel folder")
            if fallback is not None and wavs:
                r.add("fallback-unused", rel(fallback), f"channel {c} loads from folder {c}")
            elif fallback is not None:
                r.add("fallback-shadowed", rel(fallback), f"channel {c}'s folder is empty, and "
                                                          f"this file doesn't load")
            if len(wavs) > 1:
                r.add("channel-many-wavs", rel(sub), f"{len(wavs)} WAVs: "
                                                     f"{', '.join(p.name for p in wavs[:4])}")
            if not wavs:
                r.add("channel-empty-folder", rel(sub), f"channel {c} is empty")
            else:
                ch.file, ch.via = rel(wavs[0]), "folder"
        elif fallback is not None:
            ch.file, ch.via = rel(fallback), "fallback"
        else:
            r.add("channel-missing", rel(folder), f"channel {c}: no folder {c} and no "
                                                  f"{SF.CHANNEL_FILE.format(c).capitalize()}")
        if ch.file:
            p = alm / ch.file
            ch.shown = _shown(p.name, r)
            r.wavs.append(check_wav(p, ch.file, c, r))
        bank.channels.append(ch)
    s.banks.append(bank)


def _alike(names, shown, r: Report) -> list[list[str]]:
    seen: dict[str, list[str]] = {}
    for n in names:
        seen.setdefault(_shown(shown(n), r).casefold(), []).append(n)
    return [g for g in seen.values() if len(g) > 1]


def pool_listed(name: str, is_dir: bool) -> bool:
    """Whether an entry of a Pool folder counts toward its 256 (manual p21, v186): a folder or
    a WAV whose name doesn't start with a dot. Research: macOS writes a '._' twin beside every
    file it puts on FAT, and whether the Squid lists those is unknown; counting them would
    stop a sync on most sticks a Mac wrote, so they don't count and hidden-wav warns about
    them instead. The sync's 256-entry check (syncplan._pool_limit) counts with this too."""
    return not name.startswith(".") and (is_dir or name.casefold().endswith(".wav"))


def _check_pool(alm: Path, pool: Path, r: Report) -> None:
    for dp, dns, fns in os.walk(pool):
        dns[:] = sorted(d for d in dns if not d.startswith("."))
        here = Path(dp)
        where = here.relative_to(alm).as_posix()
        wavs = [f for f in fns if f.casefold().endswith(".wav")]
        for f in sorted(f for f in wavs if f.startswith(".")):
            r.add("hidden-wav", f"{where}/{f}", "a hidden WAV in the Pool")
        entries = [d for d in dns if pool_listed(d, True)] + [f for f in fns if pool_listed(f, False)]
        order = sorted(entries, key=lambda n: (n.casefold(), n))  # p21's screen mixes folders
        if order != sorted(entries):                              # and files
            r.add("pool-order", where, "the order changes with case: "
                                       f"{', '.join(_case_moves(entries)[:3])}")
        folder = PoolFolder(where, order, [_shown(n, r) for n in order])
        r.pool.append(folder)
        n = SF.POOL_ENTRIES
        if len(order) > n:
            r.add("pool-entries", where, f"{len(order)} entries; past {n}: "
                                         f"{', '.join(order[n:n + 3])}")
        shown = [f for f in order if not f.startswith(".")]     # hidden-wav says the rest
        for group in _alike(shown, lambda n: n, r):
            r.add("pool-names-alike", where, f"alike in {r.shown} characters "
                                             f"('{_shown(group[0], r)}'): {', '.join(group[:4])}")
        for f in shown:
            if f in fns:
                r.wavs.append(check_wav(here / f, f"{where}/{f}", None, r))


def _case_moves(entries) -> list[str]:
    a, b = sorted(entries, key=str.casefold), sorted(entries)
    return [n for n, m in zip(a, b, strict=True) if n != m]


# --- one WAV --------------------------------------------------------------------------------

def _walk(blob: bytes, start: int, stop: int, where: str, r: Report, inside: str):
    """(id, data offset, size) of each chunk in blob[start:stop], strictly: a chunk that runs
    past stop is reported and cut there."""
    out = []
    pos = start
    while pos + 8 <= stop:
        cid, size = blob[pos:pos + 4], struct.unpack_from("<I", blob, pos + 4)[0]
        if pos + 8 + size > stop:
            r.add("riff-chunk", where, f"'{cid.decode('latin-1')}' at byte {pos} says {size} "
                                       f"bytes, {stop - pos - 8} follow in {inside}")
            out.append((cid, pos + 8, stop - pos - 8))
            return out, stop
        out.append((cid, pos + 8, size))
        pos += 8 + size + (size & 1)
    return out, pos


def check_wav(path, where: str, channel: int | None, r: Report) -> Wav:
    """One WAV as the Squid would load it into channel (1 to 8; None for the Pool)."""
    blob = Path(path).read_bytes()
    w = Wav(where)
    if len(blob) < 12 or blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        r.add("not-wav", where, "no RIFF WAVE header")
        return w
    riff_end = 8 + struct.unpack_from("<I", blob, 4)[0]
    if riff_end > len(blob):
        r.add("riff-size", where, f"RIFF says {riff_end} bytes, the file has {len(blob)}")
        riff_end = len(blob)
    inner, end = _walk(blob, 12, riff_end, where, r, "RIFF")
    if 0 < riff_end - end < 8 and any(blob[end:riff_end]):
        r.add("riff-size", where, f"{riff_end - end} stray bytes at the end of RIFF")
    outer, end = _walk(blob, riff_end + (riff_end & 1), len(blob), where, r, "the file")
    if len(blob) - end >= 1 and any(blob[end:]):
        r.add("riff-size", where, f"{len(blob) - end} stray bytes after the chunks")
    w.chunks = [c.decode("latin-1") for c, _, _ in inner] + \
        [f"+{c.decode('latin-1')}" for c, _, _ in outer]
    for c, _, _ in outer:
        if c != b"busy":
            r.add("riff-size", where, f"a '{c.decode('latin-1')}' chunk after the RIFF chunk")
    ids = [c for c, _, _ in inner]
    get = {c: (at, size) for c, at, size in reversed(inner)}     # the first of each id
    if b"fmt " not in get or b"data" not in get or get[b"fmt "][1] < 16:
        r.add("no-fmt-data", where, f"chunks: {', '.join(w.chunks)}")
        return w
    at, size = get[b"fmt "]
    tag, w.channels, w.rate, _, _, w.bits = struct.unpack_from("<HHIIHH", blob, at)
    if tag == 0xFFFE and size >= 40 and struct.unpack_from("<H", blob, at + 24)[0] == 1:
        r.add("format-unknown", where, "a WAVE_FORMAT_EXTENSIBLE header")
        tag = 1
    if tag != 1 or w.rate != RATE or w.bits not in BITS or w.channels < 1:
        r.add("format-ignored", where, f"format {tag}, {w.bits} bit, {w.rate} Hz, "
                                       f"{w.channels} channels")
        return w
    if w.channels > 2:
        r.add("format-unknown", where, f"{w.channels} channels")
    if w.channels == 2 or w.bits == 24:
        r.add("converted", where, f"{w.bits} bit, {w.channels} channels: loads as 16-bit mono")
    w.loads = True
    align = w.channels * w.bits // 8
    data_at, data_size = get[b"data"]
    if data_size % align:
        r.add("riff-size", where, f"data holds {data_size} bytes, not whole {align}-byte frames")
    w.frames = data_size // align
    w.kept_frames = min(w.frames, r.max_frames)
    if w.frames > FACTORY_FRAMES:
        r.add("too-long", where, f"{w.frames:,} frames ({w.frames / RATE:.1f} s): past about "
                                 f"{r.max_frames:,} is lost")
    elif w.frames > r.max_frames:
        r.add("near-11-s", where, f"{w.frames:,} frames ({w.frames / RATE:.2f} s)")
    if w.frames == 0:
        r.add("no-audio", where, "the data chunk is empty")

    markers = _markers(blob, inner, ids, where, w, r)
    busy = [(at, size) for c, at, size in inner if c == b"busy"]
    if busy:
        r.add("busy-inside-riff", where, "the busy chunk is inside the RIFF chunk")
    busy += [(at, size) for c, at, size in outer if c == b"busy"]
    if busy:
        if markers:
            r.add("markers-and-busy", where, f"{len(markers)} markers and a busy chunk")
        _check_busy(blob[busy[0][0]:busy[0][0] + busy[0][1]], path, where, channel, w, r)
    elif markers:
        _marker_sets(markers, where, w, r)
    return w


def _markers(blob, inner, ids, where, w: Wav, r: Report) -> list[int]:
    """The cue chunk's marker positions (dwSampleOffset), in file order."""
    cue = next(((at, size) for c, at, size in inner if c == b"cue "), None)
    if cue is None:
        return []
    at, size = cue
    count = struct.unpack_from("<I", blob, at)[0] if size >= 4 else 0
    if size < 4 or 4 + 24 * count > size:
        r.add("cue-chunk", where, f"a {size}-byte cue chunk for {count} points")
        count = max(0, (size - 4) // 24)
    if ids.index(b"cue ") > ids.index(b"data"):
        r.add("cue-after-data", where, "the cue chunk follows the data chunk")
    points = [struct.unpack_from("<II4sIII", blob, at + 4 + 24 * i) for i in range(count)]
    for p in points:
        if p[1] != p[5]:
            r.add("marker-position", where, f"marker {p[0]}: position {p[1]}, sample offset "
                                            f"{p[5]}")
    w.markers = [p[5] for p in points]
    return w.markers


def marker_cue_sets(markers, frames: int) -> tuple[list[SM.CueSet], int]:
    """The cue sets the Squid makes of a WAV's markers (sample positions) when it has no busy
    chunk (manual p14): one a marker, each running to the next and the last to the end, in
    bytes. A first marker after the start makes one too (v108). The frames before it are left
    out and returned: whether they become a set (SquidManager makes one) is unknown. No marker
    before frames: no sets."""
    ms = sorted({m for m in markers if 0 <= m < frames})
    if not ms:
        return [], 0
    ends = ms[1:] + [frames]
    return [SM.CueSet(2 * a, 2 * a, 2 * b) for a, b in zip(ms, ends, strict=True)], ms[0]


def _marker_sets(markers, where, w: Wav, r: Report) -> None:
    if list(markers) != sorted(set(markers)):
        r.add("marker-order", where, f"markers out of order or doubled: {list(markers)[:6]}")
    sure = min(w.frames, SURE_FRAMES)       # past it, no audio loads; before kept_frames, all
    past = [m for m in markers if m >= sure]
    if past:
        r.add("marker-past-end", where, f"{len(past)} markers at or past frame {sure:,}, the "
                                        f"end of what loads")
    near = [m for m in markers if w.kept_frames <= m < sure]
    if near:
        r.add("cue-near-11-s", where, f"{len(near)} markers from frame {w.kept_frames:,} to "
                                      f"{sure:,}, where the Squid's cut may fall")
    sets, lead = marker_cue_sets(markers, w.kept_frames)
    if lead:
        r.add("marker-lead-in", where, f"the first marker is at frame {lead:,}; the "
                                       f"{lead:,} frames before it may or may not be a cue set")
    if len(sets) + bool(lead) > MAX_CUE_SETS:
        r.add("marker-too-many", where, f"{len(sets) + bool(lead)} cue sets; past "
                                        f"{MAX_CUE_SETS} are lost")
    w.cue_sets = [list(c) for c in sets[:MAX_CUE_SETS]]
    w.cue_source = "markers" if sets else ""


def _check_busy(chunk: bytes, path, where, channel, w: Wav, r: Report) -> None:
    if len(chunk) < 4 or struct.unpack_from("<I", chunk)[0] & 0xFFFF_FF00 != SM.SIGNATURE:
        r.add("busy-unknown", where, "the busy chunk isn't the Squid's")
        return
    version = chunk[0]
    w.busy_version = version
    if not SM.OLDEST_VERSION <= version <= SM.VERSION:
        r.add("busy-version", where, f"metadata version {version}")
        return
    lay = SM.L190 if version == SM.VERSION else SM.L186
    if len(chunk) > lay["cue_count"][0] and chunk[lay["cue_count"][0]] > MAX_CUE_SETS:
        r.add("busy-too-many", where, f"{chunk[lay['cue_count'][0]]} cue sets")
        return
    try:
        ch = SM.parse_busy(chunk, (channel or 1) - 1)
    except SM.SquidMetaError as e:
        r.add("busy-unknown", where, str(e))
        return
    w.speed, w.cue_source, w.current_cue_set = ch.speed, "busy", ch.cur_cue_set
    w.cue_sets = [list(c) for c in ch.cue_sets]
    data_end, sure_end = 2 * w.kept_frames, 2 * min(w.frames, SURE_FRAMES)
    if ch.end_of_data != 2 * w.frames:
        r.add("busy-end", where, f"end_of_data {ch.end_of_data}, the audio is "
                                 f"{2 * w.frames} bytes")
    if not ch.cue_sets:
        r.add("busy-no-cues", where, "0 cue sets")
    elif not 0 <= ch.cur_cue_set < len(ch.cue_sets):
        r.add("busy-current", where, f"current cue set {ch.cur_cue_set + 1} of "
                                     f"{len(ch.cue_sets)}")
    for i, c in enumerate(ch.cue_sets, 1):
        if c == (0, 0, 0):
            if w.frames:
                r.add("busy-cue-empty", where, f"cue set {i} is (0, 0, 0)")
            continue
        if any(v % 2 for v in c):
            r.add("busy-cue-odd", where, f"cue set {i} {tuple(c)}")
        if any(v > sure_end for v in c) or not c.start <= c.loop < c.end:
            r.add("busy-cue", where, f"cue set {i} {tuple(c)}: start <= loop < end <= "
                                     f"{sure_end} fails")
        elif any(v > data_end for v in c):
            r.add("cue-near-11-s", where, f"cue set {i} {tuple(c)} runs past byte {data_end:,}, "
                                          f"where the Squid's cut may fall")
    if channel in range(1, 6) and ch.speed == SPEED_MANAGER:
        r.add("speed-default", where, f"channel {channel} speed {ch.speed}")
    if channel in range(6, 9) and ch.speed != SPEED_DEVICE:
        r.add("speed-locked", where, f"channel {channel} speed {ch.speed}")
    if os.environ.get(ORACLE_ENV):
        for what in oracle_differences(path, channel or 1, ch):
            r.add("oracle-differs", where, what)


# --- the oracle -----------------------------------------------------------------------------

ORACLE_FIELDS = ("attack", "bits", "channel_flags", "channel_source", "choke", "decay",
                 "e_trig", "end_of_data", "filter_frequency", "filter_resonance",
                 "filter_type", "level", "loop_mode", "pitch_shift", "quant", "rate",
                 "rec_dest", "reverse", "speed", "steps", "xfade", "cur_cue_set")


def oracle_differences(path, channel: int, ch: SM.SquidChannel) -> list[str]:
    """The fields SquidManager's reader (`$FOURIER_SQUID_ORACLE read <wav> <channel>`) reads
    otherwise than squid_meta. It keeps one default cue set where the chunk holds none."""
    try:
        out = subprocess.run([os.environ[ORACLE_ENV], "read", str(path), str(channel)],
                             capture_output=True, text=True, timeout=60, check=True)
        got = json.loads(out.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        return [f"the oracle failed: {e}"]
    diffs = [f"{k}: oracle {got.get(k)}, squid_meta {getattr(ch, k)}"
             for k in ORACLE_FIELDS if got.get(k) != getattr(ch, k)]
    mine = [list(c) for c in ch.cue_sets] or [[0, 0, 0]]
    if [list(c) for c in got.get("cue_sets", [])] != mine:
        diffs.append(f"cue_sets: oracle {(got.get('cue_sets') or [])[:3]}..., "
                     f"squid_meta {mine[:3]}...")
    return diffs


# --- the summary ----------------------------------------------------------------------------

def summary(r: Report, examples: int = 5) -> str:
    """The sets and banks with their channels' names, the Pool's size, then the problems by
    severity, each rule with its source and a few examples."""
    lines = [f"{r.path} ({r.kind})"]
    for s in r.sets:
        lines.append(f"{s.folder or 'default set'}: '{s.name}', {len(s.banks)} banks")
        for b in s.banks:
            chans = "  ".join(f"{c.number} {c.shown or '-'}" for c in b.channels)
            lines.append(f"  Bank {b.number:<2} '{b.name}'  {chans}")
    if r.pool:
        files = sum(1 for w in r.wavs if w.path.split("/")[0].casefold() == "pool")
        lines.append(f"Pool: {len(r.pool)} folders, {files} WAVs")
    for w in r.wavs if r.kind == "wav" else ():
        lines.append(f"{w.path}: {'loads' if w.loads else 'ignored'}, {w.kept_frames:,} frames, "
                     f"{len(w.cue_sets) or 1} cue sets ({w.cue_source or 'whole sample'})")
    for sev in (ERROR, WARN, INFO):
        found = [f for f in r.findings if f.severity == sev]
        lines.append(f"{sev}: {len(found)}")
        by_rule: dict[str, list[Finding]] = {}
        for f in found:
            by_rule.setdefault(f.rule, []).append(f)
        for rule, fs in sorted(by_rule.items()):
            lines.append(f"  {rule} ({len(fs)}): {RULES[rule][1]}")
            lines += [f"    {f.where}: {f.text}" for f in fs[:examples]]
    return "\n".join(lines)
