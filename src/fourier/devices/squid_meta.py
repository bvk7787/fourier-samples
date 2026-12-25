# Port of SquidManager's Squid Salmple metadata code to Python.
#
# SquidManager (https://github.com/cpr2323/SquidManager), commit
# c2f742a10991d4b80b5b7fbbf229b9317e9c943c, files Source/SquidSalmple/Metadata/
# SquidSalmpleDefs.h, BusyChunkReader.cpp, BusyChunkWriter.cpp, SquidMetaDataReader.cpp,
# SquidMetaDataWriter.cpp and Source/SquidSalmple/SquidChannelProperties.cpp,
# CvParameterProperties.cpp. Copyright (c) Chris Roberts, MIT license (the full text is in
# THIRD_PARTY_NOTICES.md). The WAV header is JUCE's WavAudioFormatWriter output for 16-bit mono,
# described from what it writes; no JUCE code is copied.
"""ALM Squid Salmple channel settings: the `busy` chunk, read and written byte for byte the way
SquidManager does it.

The Squid keeps a channel's panel values, CV assignments and up to 64 cue sets in a custom RIFF
chunk, `busy`, after the audio of each 16-bit mono 44.1 kHz WAV in a bank. `write_wav` writes
the same bytes SquidManager's SquidMetaDataWriter writes, and `read_wav` reads what its
SquidMetaDataReader reads (layout 190, metadata version 119, and the older layout 186,
versions 115 to 118). tests/test_squid_meta.py checks both against files SquidManager wrote.

Units are the device's raw ones, as stored. Cue positions (`start_cue`, `loop_cue`,
`end_cue`, every cue set, and `end_of_data`) are byte offsets into the 16-bit mono sample
data: sample index times 2. SquidManager converts with `sampleOffsetToByteOffset` (x * 2) and
sets `end_of_data` to the sample count times 2.

The file layout:
  RIFF chunk ('RIFF', size, 'WAVE', a 52-byte 'JUNK' pad, 'fmt ' (16 bytes, PCM), 'data')
  'busy' chunk (1936 bytes)
The `busy` chunk sits after the RIFF chunk at the top level, and the RIFF size doesn't count
it. That is how SquidManager appends it, and how its reader finds it: it walks top-level
chunks from the start of the file.

What SquidManager does that this port copies:
- Channels 6 to 8 (channel_index 5 to 7) are written with speed 32750 whatever their speed.
- The chunk's current start, loop and end cue are always the current cue set's: SquidManager
  keeps them in step (setCurCueSet), and its reader replaces whatever is stored with them.
  `SquidChannel.start_cue`, `loop_cue` and `end_cue` are read-only, from
  `cue_sets[cur_cue_set]`.
- Reserved regions are carried through a read and write untouched. Other bytes it doesn't
  model (CV slots for parameter ids 15 and 17 to 21, the current step, the queued cue, cue
  slots past the count) are written as zeros.
- A WAV with markers and no `busy` chunk gets one cue set per marker gap (`SquidChannel.new`).

What it adds: `break_cue_sets` gives a bank's break its cue sets: the whole sample, then one
set per marker.

What it doesn't copy:
- SquidManager holds audio as floats, so each save turns every positive sample above 16384
  into one less. `write_wav` writes the samples it's given; `squidmanager_requantize` gives
  the samples SquidManager would write.
- SquidMetaDataReader keeps its one default cue set when the count is 0; `read_wav` returns
  no cue sets.
- Layout 186 has an 80-byte reserved region 9 where layout 190 has 88. SquidManager copies 88
  bytes out of the 80 it read, past the end of its buffer; this reads the 80 and 8 zeros. It
  also reads 186's CV attenuation as signed, which differs only above 32767, far outside the
  0 to 199 it uses.
- An unknown signature or version, a short chunk or more than 64 cue sets raises
  SquidMetaError. SquidManager falls back to defaults or reads past the data.
- `write_wav` refuses settings SquidManager would write anyway but that play the wrong audio
  or none: an `end_of_data` that isn't twice the sample count, an odd cue, a cue past the end,
  a cue set without start <= loop < end, a current cue set that isn't one of them, more than
  524287 frames, a value that doesn't fit its field, a reserved region of the wrong size, or a
  CV assignment for an input or parameter the chunk has no place for. The one cue set it lets
  through without start <= loop < end is (0, 0, 0), which SquidManager's marker import leaves
  as cue set 0 when the first marker is at sample 0.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np

SIGNATURE = 0x12345600      # the top three bytes of the chunk's first word
VERSION = 119               # the low byte: SquidManager writes 119 (layout 190)
OLDEST_VERSION = 115        # 115 to 118 are layout 186
SAMPLE_RATE = 44100
MAX_FRAMES = 524287         # SquidManager's kMaxSampleLength, about 11.9 s
MAX_CUE_SETS = 64           # SquidManager's kCueNumSets; the firmware's since v88
CV_INPUTS = 8               # slots in the chunk: CV 1 to 3 on the panel, 4 to 7 an Axon's, 8 spare
# the CV parameter ids SquidManager models (15 is unused, 17 to 21 are spare slots)
CV_PARAMS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16)
CV_PARAMS_186 = tuple(range(15))
CV_PARAM_NAMES = {0: "bits", 1: "rate", 2: "level", 3: "decay", 4: "speed", 5: "loop_mode",
                  6: "reverse", 7: "start_cue", 8: "end_cue", 9: "loop_cue", 10: "attack",
                  11: "cue_set", 12: "e_trig", 13: "filter_frequency", 14: "filter_resonance",
                  16: "pitch_shift"}
SPEED_LOCKED = 32750        # what channels 6 to 8 get

MUTE, SOLO, NO_GATE, CUE_RANDOM, CUE_STEPPED, NEIGHBOUR_OUTPUT = (
    0x0001, 0x0002, 0x0004, 0x0008, 0x0010, 0x0100)


class SquidMetaError(ValueError):
    """A `busy` chunk this module can't read."""


class CueSet(NamedTuple):
    start: int      # byte offsets into the sample data
    loop: int
    end: int


@dataclass(frozen=True)
class CvAssign:
    enabled: bool = False
    offset: int = 0         # 0 to 99
    attenuation: int = 99   # 0 to 99, or 100 + n for minus n (101 to 199)


# The reserved regions' contents for a channel SquidManager makes from scratch: the
# kReserved<n>DataDefault strings in SquidChannelProperties.cpp, decoded from JUCE's base64.
DEFAULT_RESERVED = (
    bytes(4), bytes(4), bytes(2), bytes(5), bytes(4) + b"\x04", bytes(2), bytes(3),
    bytes(8) + b"\xff\xff\xff\xff", bytes(88), b"\x04\x00", b"\x02", bytes(2), bytes(1),
    bytes(2), bytes(248))


@dataclass
class SquidChannel:
    """One channel's settings, in raw units. Defaults are what SquidManager's
    SquidChannelProperties::initValueTree sets (its Data/DefaultMetaData.xml isn't read by any
    of its code). `new` fills in the parts that depend on the channel and the sample."""
    channel_index: int = 0          # 0 to 7; the bank folder says it, the chunk doesn't
    attack: int = 0                 # 0 to 65535 (the panel's 0 to 99 times 655.35)
    bits: int = 0                   # 0 is 16 bits, else 1 to 15
    channel_flags: int = 0          # MUTE | SOLO | NO_GATE | CUE_RANDOM | CUE_STEPPED | ...
    channel_source: int = 0         # the channel (0 to 7) whose audio this one plays
    choke: int = 0                  # the channel (0 to 7) this one chokes; its own is off
    decay: int = 0                  # 0 to 65535
    e_trig: int = 0                 # 0 off, 1 to 8 a channel, 9 on
    end_of_data: int = 0            # byte length of the sample data: 2 * frames
    filter_frequency: int = 0       # 0, or 55 + 40 * n; stored as 12 bits beside the type
    filter_resonance: int = 0       # 0 to 65535
    filter_type: int = 0            # 0 off, 1 LP, 2 BP, 3 notch, 4 HP
    level: int = 19660              # 0 to 65535 (30 on the panel)
    loop_mode: int = 0              # 0 none, 1 normal, 2 zigzag, 3 gate, 4 zigzag gate
    pitch_shift: int = 1000         # 0 to 4000, thousandths
    quant: int = 0                  # 0 off, 1 to 14 the scales and chords
    rate: int = 0                   # 0 to 7: 44, 22, 14, 11, 9, 7, 6, 4 kHz
    rec_dest: int = 0               # channel index, 0 to 7
    reverse: int = 0                # 0 or 1
    speed: int = 32767              # 1 to 65535 (50 on the panel)
    steps: int = 0                  # 0 off, 1 to 7 for 2 to 8 steps
    xfade: int = 0                  # 0 to 99
    cue_sets: list[CueSet] = field(default_factory=lambda: [CueSet(0, 0, 0)])  # byte offsets
    cur_cue_set: int = 0            # index into cue_sets; its set is the one playing
    cv: dict[tuple[int, int], CvAssign] = field(default_factory=dict)  # (input 0-7, param id),
    #                                 only those that differ from CvAssign()
    reserved: tuple[bytes, ...] = DEFAULT_RESERVED   # 15 regions, sized as layout 190's

    @property
    def current_cue(self) -> CueSet:
        """cue_sets[cur_cue_set], or (0, 0, 0) when there's no such set (getStartCueSet)."""
        sets, cur = self.cue_sets, self.cur_cue_set
        return sets[cur] if 0 <= cur < len(sets) else CueSet(0, 0, 0)

    @property
    def start_cue(self) -> int:
        return self.current_cue.start

    @property
    def loop_cue(self) -> int:
        return self.current_cue.loop

    @property
    def end_cue(self) -> int:
        return self.current_cue.end

    @classmethod
    def new(cls, channel_index: int, frames: int, markers: tuple[int, ...] = ()) -> SquidChannel:
        """The channel SquidManager makes when it loads a WAV with no `busy` chunk into
        channel_index (0 to 7): frames samples, markers the sample positions of its `cue `
        chunk, in file order."""
        end = frames * 2
        ch = cls(channel_index=channel_index, channel_source=channel_index, choke=channel_index,
                 rec_dest=channel_index, end_of_data=end)
        if not markers:
            ch.cue_sets = [CueSet(0, 0, end)]
            return ch
        # SquidMetaDataReader's marker import: cue set 0 runs to the first marker, unless the
        # first marker is at 0, which leaves cue set 0 at its (0, 0, 0) default
        sets = ch.cue_sets

        def put(i: int, start: int, stop: int) -> None:   # setCueSetPoints: replace or append
            if i == len(sets):
                sets.append(CueSet(start, start, stop))
            else:
                sets[i] = CueSet(start, start, stop)

        if markers[0] > 0:
            put(0, 0, markers[0] * 2)
        for i in range(len(markers) - 1):
            put(i + 1, markers[i] * 2, markers[i + 1] * 2)
        if markers[-1] < frames:
            put(len(markers), markers[-1] * 2, end)
        return ch


# --- the chunk's layout -------------------------------------------------------------------

def _layout(fields: list[tuple[str, int]]) -> tuple[dict[str, tuple[int, int]], int]:
    at, pos = {}, 0
    for name, size in fields:
        at[name] = (pos, size)
        pos += size
    return at, pos


def _fields(cv_flag_size: int, cv_params: int, tail: list[tuple[str, int]]):
    return [("signature", 4), ("r1", 4), ("start_cue", 4), ("r2", 4), ("end_cue", 4),
            ("end_of_data", 4), ("bits", 1), ("loop_mode", 1), ("r3", 2), ("loop_cue", 4),
            ("r4", 5), ("xfade", 1), ("reverse", 1), ("r5", 5), ("decay", 2), ("attack", 2),
            ("r6", 2), ("filter", 2), ("filter_resonance", 2), ("rate", 1), ("r7", 3),
            ("speed", 2), ("level", 2), ("channel_source", 1), ("rec_dest", 1), ("r8", 12),
            ("cv_flags", CV_INPUTS * cv_flag_size), ("cv_params", CV_INPUTS * cv_params * 4),
            ("r9", cv_params * 4), ("channel_flags", 2), ("step_current", 1), ("steps", 1),
            ("r10", 2), ("e_trig", 1), ("quant", 1), ("r11", 1), ("choke", 1), ("r12", 2),
            ("cues", MAX_CUE_SETS * 12), ("cue_count", 1), ("cue_queued", 1),
            ("cue_selected", 1), *tail]


# 18 + 4 parameter slots per CV input in 190, 16 + 4 in 186
L190, SIZE_190 = _layout(_fields(4, 22, [("r13", 1), ("pitch_shift", 2), ("r14", 2),
                                         ("r15", 248)]))
L186, SIZE_186 = _layout(_fields(2, 20, [("r13", 253)]))
RESERVED = tuple(f"r{i}" for i in range(1, 16))
_SCALARS = ("attack", "bits", "channel_flags", "channel_source", "choke", "decay", "e_trig",
            "end_of_data", "filter_resonance", "level", "loop_mode", "quant", "rate",
            "rec_dest", "reverse", "speed", "steps", "xfade")
_FMT = {1: "<B", 2: "<H", 4: "<I"}


# --- writing ------------------------------------------------------------------------------

def check(ch: SquidChannel) -> None:
    """Raises ValueError for cue sets, CV assignments or reserved regions that would write a
    file playing the wrong audio, or drop something without a word."""
    sets, end = ch.cue_sets, ch.end_of_data
    if len(sets) > MAX_CUE_SETS:
        raise ValueError(f"squid takes {MAX_CUE_SETS} cue sets, not {len(sets)}")
    if not (0 <= ch.cur_cue_set < len(sets) or ch.cur_cue_set == 0 == len(sets)):
        raise ValueError(f"squid cur_cue_set {ch.cur_cue_set} isn't one of the "
                         f"{len(sets)} cue sets")
    for i, c in enumerate(sets, 1):
        if any(v % 2 for v in c):
            raise ValueError(f"squid cue set {i} {tuple(c)} has an odd cue: cues are byte "
                             "offsets, 2 per sample")
        if any(v > end for v in c):
            raise ValueError(f"squid cue set {i} {tuple(c)} runs past end_of_data {end}")
        if not c.start <= c.loop < c.end and c != (0, 0, 0):
            raise ValueError(f"squid cue set {i} {tuple(c)} isn't start <= loop < end")
    for inp, pid in ch.cv:
        if not 0 <= inp < CV_INPUTS or pid not in CV_PARAMS:
            raise ValueError(f"squid has no CV input {inp} parameter {pid} "
                             f"(inputs 0 to 7, parameters {CV_PARAMS})")
    sizes = [L190[r][1] for r in RESERVED]
    if [len(d) for d in ch.reserved] != sizes:
        raise ValueError(f"squid reserved regions are {[len(d) for d in ch.reserved]} bytes, "
                         f"not {sizes}")


def busy_chunk(ch: SquidChannel) -> bytes:
    """The `busy` chunk's 1936 bytes for ch, as SquidMetaDataWriter fills them."""
    check(ch)
    buf = bytearray(SIZE_190)

    def pack(off: int, size: int, value: int, what: str) -> None:
        if not 0 <= value < 1 << (8 * size):
            raise ValueError(f"squid {what} {value} doesn't fit {size} bytes")
        struct.pack_into(_FMT[size], buf, off, value)

    put = lambda name, value: pack(*L190[name], value, name)

    put("signature", SIGNATURE | VERSION)
    for name in _SCALARS:
        put(name, getattr(ch, name))
    if not 0 <= ch.filter_type < 16 or not 0 <= ch.filter_frequency < 4096:
        raise ValueError(f"squid filter {ch.filter_frequency}/{ch.filter_type} doesn't fit")
    put("filter", ch.filter_type + (ch.filter_frequency << 4))
    put("pitch_shift", ch.pitch_shift)
    for name in ("start_cue", "loop_cue", "end_cue"):
        put(name, getattr(ch, name))
    if ch.channel_index >= 5:
        put("speed", SPEED_LOCKED)

    for inp in range(CV_INPUTS):
        flags = 0
        for pid in CV_PARAMS:
            a = ch.cv.get((inp, pid), CvAssign())
            flags |= (1 << (pid + 1)) if a.enabled else 0
            slot = L190["cv_params"][0] + inp * 88 + pid * 4
            what = f"CV {inp + 1} {CV_PARAM_NAMES[pid]}"
            pack(slot, 2, a.offset, what + " offset")
            pack(slot + 2, 2, a.attenuation, what + " attenuation")
        pack(L190["cv_flags"][0] + inp * 4, 4, flags, "CV flags")

    put("cue_count", len(ch.cue_sets))
    put("cue_selected", ch.cur_cue_set)
    for i, cue in enumerate(ch.cue_sets):
        for j, value in enumerate((cue.start, cue.end, cue.loop)):   # stored start, end, loop
            pack(L190["cues"][0] + i * 12 + j * 4, 4, value, f"cue set {i + 1}")

    for name, data in zip(RESERVED, ch.reserved, strict=True):
        off, size = L190[name]
        buf[off:off + size] = data
    return bytes(buf)


def write_wav(path: str | Path, samples: np.ndarray, ch: SquidChannel) -> None:
    """Writes samples (16-bit mono) and ch's settings as SquidManager writes a bank channel:
    JUCE's 16-bit mono WAV header, the samples, then the `busy` chunk."""
    samples = np.asarray(samples)
    if samples.dtype != np.int16 or samples.ndim != 1:
        raise ValueError(f"squid samples must be 1-D int16, not {samples.ndim}-D {samples.dtype}")
    if len(samples) > MAX_FRAMES:
        raise ValueError(f"squid takes {MAX_FRAMES} frames, not {len(samples)}")
    if ch.end_of_data != 2 * len(samples):
        raise ValueError(f"squid end_of_data {ch.end_of_data} isn't 2 * {len(samples)} frames: "
                         "cues and end_of_data are byte offsets")
    data = samples.astype("<i2").tobytes()
    head = b"".join((
        b"RIFF", struct.pack("<I", 96 + len(data)), b"WAVE",
        b"JUNK", struct.pack("<I", 52), bytes(52),
        b"fmt ", struct.pack("<IHHIIHH", 16, 1, 1, SAMPLE_RATE, SAMPLE_RATE * 2, 2, 16),
        b"data", struct.pack("<I", len(data))))
    meta = busy_chunk(ch)
    Path(path).write_bytes(head + data + b"busy" + struct.pack("<I", len(meta)) + meta)


def break_cue_sets(frames: int, markers, through: bool = False) -> list[CueSet]:
    """A break's cue sets: the whole sample first, then one per marker (sample positions, the
    first at 0), each running to the next and the last to the end, as the Squid makes them of
    markers (manual p.14), so CV over cue sets plays the whole loop at 0 V. through: each
    runs on to the end of the sample instead (cue sets may overlap, manual p.13), so a trigger
    plays the break from its slice until the next trigger or the choke, the way a start-point
    retrigger does. SquidManager's import would leave a (0, 0, 0) set for a marker at 0, so the
    sets are made here."""
    whole = CueSet(0, 0, 2 * frames)
    starts = sorted({0, *(m for m in markers if 0 <= m < frames)}) if markers else []
    ends = [frames] * len(starts) if through else starts[1:] + [frames]
    return [whole] + [CueSet(2 * a, 2 * a, 2 * b) for a, b in zip(starts, ends, strict=True)]


def squidmanager_requantize(samples: np.ndarray) -> np.ndarray:
    """The samples SquidManager writes for a file it read: JUCE reads 16-bit audio as floats
    (s / 32768) and writes them back as round(s / 32768 * (2**31 - 1)) >> 16, which turns every
    positive sample above 16384 into one less."""
    s = np.asarray(samples, dtype=np.int16)
    return np.where(s > 16384, s - 1, s).astype(np.int16)


# --- reading ------------------------------------------------------------------------------

def _chunks(blob: bytes, start: int, stop: int):
    """(id, data offset, size) of each chunk header in blob[start:stop], padded to even."""
    pos = start
    while pos + 8 <= stop:
        cid, size = blob[pos:pos + 4], struct.unpack_from("<I", blob, pos + 4)[0]
        yield cid, pos + 8, size
        pos += 8 + size + (size & 1)


def _audio(blob: bytes, path: Path) -> tuple[np.ndarray, tuple[int, ...]]:
    """The 16-bit mono samples and the `cue ` chunk's marker positions."""
    if blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        raise ValueError(f"{path} is not a WAV file")
    riff_end = min(len(blob), 8 + struct.unpack_from("<I", blob, 4)[0])
    fmt = samples = None
    cues: tuple[int, ...] = ()
    for cid, at, size in _chunks(blob, 12, riff_end):
        if cid == b"fmt ":
            fmt = struct.unpack_from("<HHIIHH", blob, at)
        elif cid == b"data":
            samples = np.frombuffer(blob, dtype="<i2", count=min(size, len(blob) - at) // 2,
                                    offset=at).astype(np.int16)
        elif cid == b"cue ":
            size = min(size, len(blob) - at)
            count = struct.unpack_from("<I", blob, at)[0] if size >= 4 else 0
            count = min(count, max(0, (size - 4) // 24))    # the points the chunk holds
            cues = tuple(struct.unpack_from("<I", blob, at + 4 + i * 24 + 4)[0]
                         for i in range(count))
    if fmt is None or samples is None:
        raise ValueError(f"{path} has no fmt or data chunk")
    if fmt[0] != 1 or fmt[1] != 1 or fmt[2] != SAMPLE_RATE or fmt[5] != 16:
        raise ValueError(f"{path} is not 16-bit mono 44.1 kHz PCM")
    return samples, cues


def find_busy(blob: bytes) -> bytes | None:
    """The `busy` chunk's data, found the way BusyChunkReader finds it: walking top-level
    chunks from the start of the file."""
    for cid, at, size in _chunks(blob, 0, len(blob)):
        if cid == b"busy":
            return blob[at:at + size]
    return None


def parse_busy(chunk: bytes, channel_index: int = 0) -> SquidChannel:
    """A `busy` chunk's settings, as SquidMetaDataReader reads layout 190 or 186."""
    if len(chunk) < 4:
        raise SquidMetaError(f"squid 'busy' chunk is {len(chunk)} bytes")
    word = struct.unpack_from("<I", chunk)[0]
    if word & 0xFFFF_FF00 != SIGNATURE:
        raise SquidMetaError(f"squid 'busy' chunk has signature {word:#010x}, not "
                             f"{SIGNATURE | VERSION:#010x}")
    version = word & 0xFF
    if version == VERSION:
        lay, size, cv_size, row, params = L190, SIZE_190, 4, 88, CV_PARAMS
    elif OLDEST_VERSION <= version < VERSION:
        lay, size, cv_size, row, params = L186, SIZE_186, 2, 80, CV_PARAMS_186
    else:
        raise SquidMetaError(f"squid metadata version {version}; this reads "
                             f"{OLDEST_VERSION} to {VERSION}")
    if len(chunk) < size:
        raise SquidMetaError(f"squid 'busy' chunk is {len(chunk)} bytes, layout needs {size}")

    u32 = lambda off: struct.unpack_from("<I", chunk, off)[0]
    get = lambda name: struct.unpack_from(_FMT[lay[name][1]], chunk, lay[name][0])[0]
    ch = SquidChannel(channel_index=channel_index,
                      **{name: get(name) for name in _SCALARS})
    ch.filter_type, ch.filter_frequency = get("filter") & 0xF, get("filter") >> 4
    if version == VERSION:
        ch.pitch_shift = get("pitch_shift")

    for inp in range(CV_INPUTS):
        at = lay["cv_flags"][0] + inp * cv_size
        flags = struct.unpack_from(_FMT[cv_size], chunk, at)[0]
        for pid in params:
            slot = lay["cv_params"][0] + inp * row + pid * 4
            offset, atten = struct.unpack_from("<HH", chunk, slot)
            a = CvAssign(bool(flags & (1 << (pid + 1))), offset, atten)
            if a != CvAssign():
                ch.cv[(inp, pid)] = a

    count = get("cue_count")
    if count > MAX_CUE_SETS:
        raise SquidMetaError(f"squid 'busy' chunk says {count} cue sets; the most is 64")
    cues_at = lay["cues"][0]
    ch.cue_sets = [CueSet(u32(at), u32(at + 8), u32(at + 4))     # stored start, end, loop
                   for at in range(cues_at, cues_at + count * 12, 12)]
    ch.cur_cue_set = get("cue_selected")

    kept = RESERVED if version == VERSION else RESERVED[:12]   # 186's region 13 isn't kept
    ch.reserved = tuple(chunk[lay[r][0]:lay[r][0] + lay[r][1]].ljust(L190[r][1], b"\0")
                        if r in kept else d
                        for r, d in zip(RESERVED, DEFAULT_RESERVED, strict=True))
    return ch


def read_wav(path: str | Path, channel_index: int = 0
             ) -> tuple[np.ndarray, SquidChannel | None, bytes | None]:
    """(samples, settings, the raw `busy` chunk) of a 16-bit mono 44.1 kHz WAV. A WAV with no
    `busy` chunk gives (samples, None, None); `SquidChannel.new` makes the settings the Squid
    would start it with. channel_index is the bank channel the file is in (0 to 7)."""
    path = Path(path)
    blob = path.read_bytes()
    samples, _ = _audio(blob, path)
    chunk = find_busy(blob)
    if chunk is None:
        return samples, None, None
    return samples, parse_busy(chunk, channel_index), chunk


def wav_markers(path: str | Path) -> tuple[int, ...]:
    """The sample positions in a WAV's `cue ` chunk, in file order: the points the chunk
    holds, however many its count says (as squid_check reads them)."""
    path = Path(path)
    return _audio(path.read_bytes(), path)[1]
