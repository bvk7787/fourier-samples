"""fourier.devices.squid_meta against files SquidManager's own metadata writer made.

tests/data/squid/ holds the cases (JSON) and the WAVs SquidManager c2f742a wrote for them; its
README says how they were made. case_samples and case_channel mirror the harness that wrote
them: the audio it generated, and the channel SquidManager builds for a new sample before the
case's settings are applied."""
from __future__ import annotations

import json
import math
import struct
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fourier.devices.squid_meta import (
    L186, L190, MAX_FRAMES, SIZE_186, SIZE_190, SPEED_LOCKED, CueSet, CvAssign, SquidChannel,
    SquidMetaError, busy_chunk, find_busy, parse_busy, read_wav,
    squidmanager_requantize, wav_markers, write_wav)

DATA = Path(__file__).parent / "data" / "squid"
CASES = sorted(DATA.glob("*.json"))


def case_samples(audio: dict) -> np.ndarray:
    kind, amp = audio["kind"], audio.get("amplitude", 0)
    if kind == "values":
        return np.array(audio["values"], dtype=np.int16)
    n = audio["frames"]
    if kind == "sine":
        out = [math.floor(amp * math.sin(2.0 * 3.141592653589793 * k / audio["period"]) + 0.5)
               for k in range(n)]
    elif kind == "noise":
        out, state = [], audio["seed"]
        for _ in range(n):
            state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
            out.append((((state >> 16) - 32768) * amp) >> 15)
    elif kind == "click":
        out = [amp if k % audio["period"] == 0 else 0 for k in range(n)]
    else:
        out = [0] * n
    return np.array(out, dtype=np.int16)


def case_channel(case: dict) -> SquidChannel:
    """The channel the harness writes: SquidChannel.new for the case's audio and markers,
    then its settings, cue sets and CV assignments."""
    frames = len(case_samples(case["audio"]))
    ch = SquidChannel.new(case["channel"] - 1, frames, tuple(case.get("markers", ())))
    ch = replace(ch, **case.get("set", {}))
    if "cue_sets" in case:
        ch.cue_sets = [CueSet(*c) for c in case["cue_sets"]]
        ch.cur_cue_set = case.get("cur_cue_set", 0)
    for e in case.get("cv", ()):
        a = CvAssign(e["enabled"], e["offset"], e["attenuation"])
        if a != CvAssign():
            ch.cv[(e["input"] - 1, e["param"])] = a
    return ch


def stored(ch: SquidChannel) -> SquidChannel:
    """What reading ch back gives: channels 6 to 8 store speed 32750."""
    return replace(ch, speed=SPEED_LOCKED) if ch.channel_index >= 5 else ch


def first_difference(a: bytes, b: bytes) -> str:
    at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    field = next((k for k, (o, s) in L190.items() if o <= at - (len(a) - SIZE_190) < o + s), "?")
    return f"{len(a)} vs {len(b)} bytes, first difference at {at} (busy field {field})"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def test_there_are_cases():
    assert len(CASES) >= 25 and all(p.with_suffix(".wav").exists() for p in CASES)


@pytest.mark.parametrize("case_path", CASES, ids=lambda p: p.stem)
def test_write_matches_squidmanager(case_path, tmp_path):
    case = load(case_path)
    out = tmp_path / "out.wav"
    write_wav(out, squidmanager_requantize(case_samples(case["audio"])), case_channel(case))
    want, got = case_path.with_suffix(".wav").read_bytes(), out.read_bytes()
    assert got == want, first_difference(got, want)


@pytest.mark.parametrize("case_path", CASES, ids=lambda p: p.stem)
def test_read_matches_case(case_path):
    case = load(case_path)
    samples, ch, raw = read_wav(case_path.with_suffix(".wav"), case["channel"] - 1)
    assert ch == stored(case_channel(case))
    assert np.array_equal(samples, squidmanager_requantize(case_samples(case["audio"])))
    assert raw is not None and len(raw) == SIZE_190


@pytest.mark.parametrize("case_path", CASES, ids=lambda p: p.stem)
def test_read_write_round_trip(case_path, tmp_path):
    wav = case_path.with_suffix(".wav")
    samples, ch, _ = read_wav(wav)
    assert ch is not None
    write_wav(tmp_path / "again.wav", samples, ch)
    assert (tmp_path / "again.wav").read_bytes() == wav.read_bytes()


def test_squidmanager_requantize():
    s = np.array([-32768, -16385, -1, 0, 1, 16384, 16385, 32767], dtype=np.int16)
    assert squidmanager_requantize(s).tolist() == [-32768, -16385, -1, 0, 1, 16384, 16384, 32766]


BASE = SquidChannel.new(0, 100)
CURRENT = ["start_cue", "loop_cue", "end_cue"]
CHANGES = [(name, {name: getattr(BASE, name) + 1}, [name]) for name in (
    "attack", "bits", "channel_flags", "channel_source", "choke", "decay", "e_trig",
    "end_of_data", "filter_resonance", "level", "loop_mode", "quant", "rate", "rec_dest",
    "reverse", "speed", "steps", "xfade", "pitch_shift")] + [
    ("filter_type", {"filter_type": 3}, ["filter"]),
    ("filter_frequency", {"filter_frequency": 95}, ["filter"]),
    ("current_cue_set", {"cue_sets": [CueSet(2, 40, 198)]}, ["cues", *CURRENT]),
    ("other_cue_set", {"cue_sets": [CueSet(0, 0, 200), CueSet(4, 4, 8)]}, ["cues", "cue_count"]),
    ("cur_cue_set", {"cue_sets": [CueSet(0, 0, 200), CueSet(0, 0, 0)], "cur_cue_set": 1},
     ["cue_count", "cue_selected", "end_cue"]),
    ("cue_count", {"cue_sets": [CueSet(0, 0, 200), CueSet(0, 0, 0)]}, ["cue_count"]),
    ("cv", {"cv": {(5, 13): CvAssign(True, 5, 120)}}, ["cv_flags", "cv_params"]),
    ("reserved", {"reserved": BASE.reserved[:4] + (b"\x01" * 5,) + BASE.reserved[5:]}, ["r5"]),
]


@pytest.mark.parametrize("name,change,fields", CHANGES, ids=[c[0] for c in CHANGES])
def test_one_change_moves_only_its_bytes(name, change, fields):
    before, after = busy_chunk(BASE), busy_chunk(replace(BASE, **change))
    moved = {i for i, (x, y) in enumerate(zip(before, after)) if x != y}
    allowed = {i for f in fields for i in range(L190[f][0], L190[f][0] + L190[f][1])}
    assert moved and moved <= allowed


def test_current_cues_follow_the_current_cue_set():
    ch = replace(BASE, cue_sets=[CueSet(0, 0, 100), CueSet(100, 120, 200)], cur_cue_set=1)
    assert (ch.start_cue, ch.loop_cue, ch.end_cue) == (100, 120, 200)
    chunk = busy_chunk(ch)
    assert [struct.unpack_from("<I", chunk, L190[f][0])[0] for f in CURRENT] == [100, 120, 200]
    # a stored current cue that disagrees is replaced, as SquidMetaDataReader does
    stale = bytearray(chunk)
    struct.pack_into("<I", stale, L190["start_cue"][0], 6)
    assert parse_busy(bytes(stale)) == ch
    with pytest.raises(AttributeError):
        ch.start_cue = 4    # type: ignore[misc]


@pytest.mark.parametrize("change,message", [
    ({"end_of_data": 100}, "end_of_data 100 isn't 2 \\* 100 frames"),
    ({"cue_sets": [CueSet(0, 0, 99)]}, "odd cue"),
    ({"cue_sets": [CueSet(0, 0, 202)]}, "past end_of_data"),
    ({"cue_sets": [CueSet(0, 100, 100)]}, "start <= loop < end"),
    ({"cue_sets": [CueSet(40, 20, 100)]}, "start <= loop < end"),
    ({"cur_cue_set": 1}, "cur_cue_set 1"),
    ({"cue_sets": [], "cur_cue_set": 1}, "cur_cue_set 1"),
    ({"cv": {(8, 2): CvAssign(True)}}, "no CV input 8"),
    ({"cv": {(0, 15): CvAssign(True)}}, "parameter 15"),
    ({"reserved": BASE.reserved[:8] + (bytes(80),) + BASE.reserved[9:]}, "reserved regions"),
])
def test_write_refuses_settings_that_play_the_wrong_audio(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        write_wav(tmp_path / "x.wav", np.zeros(100, dtype=np.int16), replace(BASE, **change))


def test_write_takes_squidmanagers_empty_cue_sets_and_frame_cap(tmp_path):
    zero = np.zeros(100, dtype=np.int16)
    write_wav(tmp_path / "a.wav", zero, replace(BASE, cue_sets=[CueSet(0, 0, 0)]))  # marker at 0
    write_wav(tmp_path / "b.wav", zero, replace(BASE, cue_sets=[]))                # no cue sets
    big = np.zeros(MAX_FRAMES + 1, dtype=np.int16)
    with pytest.raises(ValueError, match="524287 frames"):
        write_wav(tmp_path / "c.wav", big, SquidChannel.new(0, len(big)))


def test_speed_is_locked_on_channels_6_to_8():
    for index in range(8):
        ch = replace(SquidChannel.new(index, 100), speed=1234)
        speed = struct.unpack_from("<H", busy_chunk(ch), L190["speed"][0])[0]
        assert speed == (1234 if index < 5 else SPEED_LOCKED)


def plain_wav(path: Path, samples: np.ndarray, cue: list[int] | None = None) -> None:
    body = b"WAVE" + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 44100, 88200, 2, 16)
    body += b"data" + struct.pack("<I", 2 * len(samples)) + samples.astype("<i2").tobytes()
    if cue:
        body += b"cue " + struct.pack("<II", 4 + 24 * len(cue), len(cue)) + b"".join(
            struct.pack("<II4sIII", i + 1, p, b"data", 0, 0, p) for i, p in enumerate(cue))
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


def test_wav_without_busy_chunk_reads_as_audio_only(tmp_path):
    samples = case_samples({"kind": "noise", "frames": 300, "amplitude": 9000, "seed": 5})
    plain_wav(tmp_path / "plain.wav", samples, cue=[100, 250])
    got, ch, raw = read_wav(tmp_path / "plain.wav")
    assert np.array_equal(got, samples) and ch is None and raw is None
    assert wav_markers(tmp_path / "plain.wav") == (100, 250)
    new = SquidChannel.new(2, 300, (100, 250))
    assert new.cue_sets == [CueSet(0, 0, 200), CueSet(200, 200, 500), CueSet(500, 500, 600)]
    assert (new.choke, new.rec_dest, new.end_of_data, new.end_cue) == (2, 2, 600, 200)


def test_markers_are_the_points_the_cue_chunk_holds(tmp_path):
    """A cue chunk whose count is more than it holds gives the points it holds, as
    squid_check reads them, never the bytes of the chunk after it."""
    fmt = b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 44100, 88200, 2, 16)
    point = struct.pack("<II4sIII", 1, 50, b"data", 0, 0, 50)
    for cue, want in ((struct.pack("<I", 3) + point, (50,)),       # says 3, holds 1
                      (struct.pack("<I", 2), ()),                  # says 2, holds none
                      (b"\1\0", ())):                              # too short for a count
        body = b"WAVE" + fmt + b"cue " + struct.pack("<I", len(cue)) + cue \
            + b"data" + struct.pack("<I", 200) + bytes(200)
        (tmp_path / "x.wav").write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
        assert wav_markers(tmp_path / "x.wav") == want, cue
    body = b"WAVE" + fmt + b"data" + struct.pack("<I", 4) + bytes(4) \
        + b"cue " + struct.pack("<II", 100, 4) + point                # runs past the file
    (tmp_path / "x.wav").write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    assert wav_markers(tmp_path / "x.wav") == (50,)


def busy_wav(tmp_path: Path, chunk: bytes) -> Path:
    path = tmp_path / "x.wav"
    write_wav(path, np.zeros(100, dtype=np.int16), BASE)
    blob = path.read_bytes()
    path.write_bytes(blob[:blob.index(b"busy")] + b"busy" + struct.pack("<I", len(chunk)) + chunk)
    return path


@pytest.mark.parametrize("word,message", [
    (0xDEADBE77, "signature"), (0x12345678, "version 120"), (0x12345672, "version 114")])
def test_unknown_signature_or_version_is_an_error(tmp_path, word, message):
    chunk = struct.pack("<I", word) + busy_chunk(BASE)[4:]
    with pytest.raises(SquidMetaError, match=message):
        read_wav(busy_wav(tmp_path, chunk))


def test_short_chunk_and_too_many_cue_sets_are_errors(tmp_path):
    with pytest.raises(SquidMetaError, match="bytes"):
        read_wav(busy_wav(tmp_path, busy_chunk(BASE)[:1000]))
    chunk = bytearray(busy_chunk(BASE))
    chunk[L190["cue_count"][0]] = 65
    with pytest.raises(SquidMetaError, match="65 cue sets"):
        parse_busy(bytes(chunk))
    with pytest.raises(ValueError, match="64 cue sets"):
        busy_chunk(replace(BASE, cue_sets=[CueSet(0, 0, 2)] * 65))
    with pytest.raises(ValueError, match="level"):
        busy_chunk(replace(BASE, level=70000))


def layout_186_chunk() -> bytes:
    """A version 118 chunk: 16-bit CV flags, 20 parameter slots, no pitch shift and an 80-byte
    reserved region 9. squid_oracle reads it the way parse_busy does (data/squid/README.md)."""
    chunk = bytearray(SIZE_186)

    def pack(name, fmt, *values, extra=0):
        struct.pack_into(fmt, chunk, L186[name][0] + extra, *values)

    pack("signature", "<I", 0x12345676)
    for inp in range(8):
        for pid in range(15):
            pack("cv_params", "<HH", 0, 99, extra=inp * 80 + pid * 4)
    pack("level", "<H", 40000)
    pack("end_of_data", "<I", 300)
    pack("filter", "<H", (2015 << 4) + 2)
    pack("cue_count", "<B", 2)
    pack("cue_selected", "<B", 1)
    pack("cues", "<III", 0, 100, 20)
    pack("cues", "<III", 100, 300, 120, extra=12)
    pack("cv_flags", "<H", 1 << 3, extra=2 * 2)                  # CV 3, level
    pack("cv_params", "<HH", 7, 105, extra=2 * 80 + 2 * 4)
    chunk[L186["r9"][0]:L186["r9"][0] + 80] = bytes(range(80))
    return bytes(chunk)


def test_layout_186():
    ch = parse_busy(layout_186_chunk(), 1)
    assert (ch.level, ch.filter_frequency, ch.filter_type, ch.pitch_shift) == (40000, 2015, 2, 1000)
    assert ch.cue_sets == [CueSet(0, 20, 100), CueSet(100, 120, 300)] and ch.cur_cue_set == 1
    assert ch.cv == {(2, 2): CvAssign(True, 7, 105)}
    assert ch.reserved[8] == bytes(range(80)) + bytes(8)
    again = busy_chunk(ch)
    assert again[L190["r9"][0]:L190["r9"][0] + 88] == bytes(range(80)) + bytes(8)


def test_layout_186_offsets_are_the_modules_own():
    """Layout 186 as a version 116 file ALM ships has it (research: a channel 6 of 16384
    frames and 64 cue sets of 512 bytes): a 1848-byte chunk, end_of_data at byte 20, speed at
    58, the cue sets at 824 (start, end, loop, 4 bytes each), their count at 1592 and the
    current one at 1594. Built byte by byte, not from L186."""
    chunk = bytearray(1848)
    struct.pack_into("<I", chunk, 0, 0x12345674)
    struct.pack_into("<I", chunk, 20, 32768)
    struct.pack_into("<H", chunk, 58, SPEED_LOCKED)
    for i in range(64):
        struct.pack_into("<III", chunk, 824 + 12 * i, 512 * i, 512 * (i + 1), 512 * i)
    chunk[1592], chunk[1594] = 64, 3
    ch = parse_busy(bytes(chunk), 5)
    assert (ch.end_of_data, ch.speed, ch.cur_cue_set) == (32768, SPEED_LOCKED, 3)
    assert ch.cue_sets == [CueSet(512 * i, 512 * i, 512 * (i + 1)) for i in range(64)]
    assert (SIZE_186, L186["cues"][0], L186["cue_count"][0], L186["cue_selected"][0]) == (
        1848, 824, 1592, 1594)


def test_busy_chunk_is_found_after_the_riff_chunk(tmp_path):
    path = tmp_path / "a.wav"
    ch = SquidChannel.new(0, 5)
    write_wav(path, np.arange(5, dtype=np.int16), ch)
    blob = path.read_bytes()
    riff_size = struct.unpack_from("<I", blob, 4)[0]
    assert blob[8 + riff_size:12 + riff_size] == b"busy"
    assert find_busy(blob) == busy_chunk(ch)

