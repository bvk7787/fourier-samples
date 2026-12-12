"""fourier.devices.squid_check: every rule fires on a hand-built stick, the shapes of real
banks read as they load, a squid_salmple render's findings, and the CLI. Synthetic files only."""
from __future__ import annotations

import json
import os
import stat
import struct
import sys
from collections import Counter
from pathlib import Path

import pytest
from click.testing import CliRunner

from fourier.cli import main
from fourier.devices import squid_check as C
from fourier.devices import squid_facts as SF
from fourier.devices import squid_meta as SM
from fourier.devices.loader import DeviceLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
SR = 44100
ELEVEN_S = int(DeviceLoader().load("squid_salmple").max_duration_s * SR)   # the profile's 11 s


# --- building WAVs byte by byte -------------------------------------------------------------

def chunk(cid: bytes, body: bytes) -> bytes:
    return cid + struct.pack("<I", len(body)) + body + (b"\0" if len(body) & 1 else b"")


def fmt(channels=1, bits=16, rate=SR, tag=1) -> bytes:
    align = channels * bits // 8
    return chunk(b"fmt ", struct.pack("<HHIIHH", tag, channels, rate, rate * align, align, bits))


def data(frames, channels=1, bits=16) -> bytes:
    return chunk(b"data", bytes(frames * channels * bits // 8))


def cue(markers, positions=None) -> bytes:
    positions = markers if positions is None else positions
    pts = b"".join(struct.pack("<II4sIII", i + 1, p, b"data", 0, 0, m)
                   for i, (m, p) in enumerate(zip(markers, positions, strict=True)))
    return chunk(b"cue ", struct.pack("<I", len(markers)) + pts)


def busy(version=0x74, speed=SM.SPEED_LOCKED, sets=((0, 0, 0),), cur=0, eod=0, count=None,
         signature=SM.SIGNATURE) -> bytes:
    """A `busy` chunk: layout 186 below version 119, else 190. sets are (start, loop, end)."""
    lay, size = (SM.L190, SM.SIZE_190) if version == SM.VERSION else (SM.L186, SM.SIZE_186)
    b = bytearray(size)

    def put(name, f, v):
        struct.pack_into(f, b, lay[name][0], v)

    put("signature", "<I", signature | version)
    put("speed", "<H", speed)
    put("end_of_data", "<I", eod)
    put("cue_count", "<B", len(sets) if count is None else count)
    put("cue_selected", "<B", cur)
    for i, (s, lp, e) in enumerate(sets):
        struct.pack_into("<III", b, lay["cues"][0] + 12 * i, s, e, lp)    # stored start, end, loop
    return chunk(b"busy", bytes(b))


def wav(path: Path, *chunks: bytes, outside=b"", riff_extra=0) -> Path:
    body = b"WAVE" + b"".join(chunks)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body) + riff_extra) + body + outside)
    return path


def plain(path: Path, frames=100, channels=1, bits=16, rate=SR) -> Path:
    return wav(path, fmt(channels, bits, rate), data(frames, channels, bits))


def saved(path: Path, frames=100, speed=SM.SPEED_LOCKED, sets=None, version=0x74) -> Path:
    """A channel as the device saves it: plain audio, then the busy chunk after RIFF."""
    sets = sets or ((0, 0, 2 * frames),)
    return wav(path, fmt(), data(frames),
               outside=busy(version, speed, sets, eod=2 * frames))


# --- the hand-built stick -------------------------------------------------------------------

def clean_stick(root: Path) -> Path:
    """A stick the Squid loads without a word: a full default bank, a named set and a Pool."""
    alm = root / "ALM022"
    bank = alm / "Bank 1"
    bank.mkdir(parents=True)
    (bank / "info.txt").write_bytes(b"Acme 01\n")
    for c in range(1, 9):
        plain(bank / str(c) / f"Acme_{c}.wav")
    (alm / "Set Qzv" / "Bank 1").mkdir(parents=True)
    (alm / "Set Qzv" / "Bank 1" / "info.txt").write_bytes(b"QZV 01")
    for c in range(1, 9):
        saved(alm / "Set Qzv" / "Bank 1" / f"Chan-00{c}.wav")
    plain(alm / "Pool" / "Breaks" / "Zorbl_Break.wav")
    plain(alm / "Pool" / "Acme_Kick.wav")
    return root


def test_a_clean_stick_has_nothing_to_say(tmp_path):
    r = C.check(clean_stick(tmp_path))
    assert r.kind == "stick" and r.findings == []
    assert [(s.folder, s.name, [b.name for b in s.banks]) for s in r.sets] == [
        ("", "DEFAULT", ["Acme 01"]), ("Set Qzv", "Qzv", ["QZV 01"])]
    assert [c.via for c in r.sets[1].banks[0].channels] == ["fallback"] * 8
    assert [c.via for c in r.sets[0].banks[0].channels] == ["folder"] * 8
    assert [p.entries for p in r.pool] == [["Acme_Kick.wav", "Breaks"], ["Zorbl_Break.wav"]]


def hand_built(root: Path) -> Path:
    """A stick where every rule but no-alm022 and oracle-differs fires."""
    alm = root / "ALM022"
    alm.mkdir(parents=True)
    (alm / "readme.txt").write_text("Acme")                                 # not-read
    for name in ("Set Acme", "Set Northwind", "Set Northwinds",              # over 8, alike
                 "Set Zorblqz", "set Qzv") + tuple(f"Set Q{i:02d}" for i in range(13)):
        (alm / name).mkdir()                                                 # 18 sets in all
    for name in ("Bank 0", "Bank 100", "bank 02"):                          # number, name form
        (alm / name).mkdir()

    b3 = alm / "Bank 3"                                                      # no info.txt
    plain(b3 / "1" / "Acme_A.wav")
    plain(b3 / "1" / "Acme_B.wav")                                           # many WAVs
    (b3 / "2").mkdir()                                                       # empty folder
    plain(b3 / "Chan-002.wav")                                               # shadowed by it
    plain(b3 / "3" / "Acme_C.wav")
    plain(b3 / "Chan-003.wav")                                               # unused
    plain(b3 / "4" / "Acme_D.wav")
    (b3 / "4" / "._Acme_D.wav").write_bytes(b"\0\x05\x16\x07")               # Finder's file
    plain(b3 / "chan-005.wav")                                               # 6 to 8 missing
    (b3 / "notes.txt").write_text("Northwind")
    (alm / "Bank 4").mkdir()
    (alm / "Bank 4" / "info.txt").write_bytes(b"Northwind Qzv\n")
    (alm / "Bank 5").mkdir()
    (alm / "Bank 5" / "info.txt").write_bytes("Zörbl".encode())
    b6 = alm / "Bank 6"
    saved(b6 / "1" / "Acme_Speed.wav", speed=C.SPEED_MANAGER)                # speed-default
    saved(b6 / "6" / "Acme_Locked.wav", speed=30000)                         # speed-locked

    pool = alm / "Pool"
    pool.mkdir()
    (pool / "not.wav").write_bytes(b"Zorbl, not audio")
    wav(pool / "chunk.wav", fmt(), chunk(b"data", bytes(200))[:-100])
    wav(pool / "size.wav", fmt(), data(100), riff_extra=50)
    wav(pool / "nodata.wav", fmt())
    plain(pool / "rate.wav", rate=48000)
    ext = struct.pack("<HHIIHHHHI16s", 0xFFFE, 1, SR, 2 * SR, 2, 16, 22, 16, 4,
                      struct.pack("<H", 1) + bytes(14))
    wav(pool / "ext.wav", chunk(b"fmt ", ext), data(100))
    plain(pool / "stereo.wav", channels=2)
    plain(pool / "long.wav", frames=C.FACTORY_FRAMES + 1)
    plain(pool / "near.wav", frames=ELEVEN_S + 1)
    wav(pool / "near_cue.wav", fmt(), cue([0, ELEVEN_S + 5]), data(ELEVEN_S + 10))
    plain(pool / "empty.wav", frames=0)
    wav(pool / "busy_other.wav", fmt(), data(100), outside=busy(signature=0x0A0B0C00))
    wav(pool / "busy_old.wav", fmt(), data(100), outside=busy(version=0x70))
    wav(pool / "busy_in.wav", fmt(), data(100), busy(sets=((0, 0, 200),), eod=200))
    wav(pool / "busy_many.wav", fmt(), data(100), outside=busy(count=65, eod=200))
    wav(pool / "busy_cues.wav", fmt(), data(100), outside=busy(
        sets=((0, 0, 400), (1, 1, 11), (0, 0, 0)), cur=5, eod=100))
    wav(pool / "busy_none.wav", fmt(), data(100), outside=busy(sets=(), eod=200))
    wav(pool / "both.wav", fmt(), cue([0]), data(100), outside=busy(sets=((0, 0, 200),), eod=200))
    wav(pool / "cue_bad.wav", fmt(), chunk(b"cue ", struct.pack("<I", 3) + bytes(24)), data(100))
    wav(pool / "cue_after.wav", fmt(), data(100), cue([0, 50]))
    wav(pool / "lead.wav", fmt(), cue([10, 20]), data(100))
    wav(pool / "past.wav", fmt(), cue([0, 500]), data(100))
    wav(pool / "order.wav", fmt(), cue([0, 20, 10]), data(100))
    wav(pool / "many.wav", fmt(), cue(list(range(70))), data(100))
    wav(pool / "pos.wav", fmt(), cue([0, 50], [0, 7]), data(100))
    (pool / "._Acme.wav").write_bytes(b"\0\x05\x16\x07")
    for i in range(SF.POOL_ENTRIES + 1):
        (pool / "big" / f"Qzv {i:03d}").mkdir(parents=True)
    plain(pool / "case" / "acid.wav")
    plain(pool / "case" / "Bass.wav")
    plain(pool / "alike" / "Northwind_A.wav")
    plain(pool / "alike" / "Northwind_B.wav")
    return root


@pytest.fixture(scope="module")
def hand(tmp_path_factory):
    root = hand_built(tmp_path_factory.mktemp("stick"))
    return root, C.check(root)


def test_every_rule_fires_on_the_hand_built_stick(hand):
    _root, r = hand
    assert {f.rule for f in r.findings} == set(C.RULES) - {"no-alm022", "oracle-differs"}
    for f in r.findings:
        assert f.severity == C.RULES[f.rule][0]


def _where(r, rule):
    return sorted({f.where for f in r.findings if f.rule == rule})


def test_each_rule_names_what_it_found(hand):
    _root, r = hand
    assert _where(r, "too-many-sets") == ["ALM022"]
    assert _where(r, "set-name-over-8") == ["Set Northwind", "Set Northwinds"]
    assert _where(r, "set-name-long") == ["Set Zorblqz"]
    assert _where(r, "name-form") == ["bank 02", "set Qzv"]
    assert _where(r, "bank-number") == ["Bank 0", "Bank 100"]
    assert _where(r, "channel-many-wavs") == ["Bank 3/1"]
    assert _where(r, "channel-empty-folder") == ["Bank 3/2"]
    assert _where(r, "fallback-shadowed") == ["Bank 3/Chan-002.wav"]
    assert _where(r, "fallback-unused") == ["Bank 3/Chan-003.wav"]
    assert _where(r, "hidden-wav") == ["Bank 3/4/._Acme_D.wav", "Pool/._Acme.wav"]
    assert [f.text for f in r.findings if f.where == "Bank 3" and f.rule == "channel-missing"] \
        == [f"channel {c}: no folder {c} and no Chan-00{c}.wav" for c in (6, 7, 8)]
    assert _where(r, "speed-default") == ["Bank 6/1/Acme_Speed.wav"]
    assert _where(r, "speed-locked") == ["Bank 6/6/Acme_Locked.wav"]
    assert _where(r, "pool-entries") == ["Pool/big"]
    assert _where(r, "pool-order") == ["Pool/case"]
    assert _where(r, "names-alike") == ["ALM022"]
    assert _where(r, "pool-names-alike") == ["Pool/alike"]
    assert {f.rule for f in r.findings if f.where == "Pool/busy_cues.wav"} == {
        "busy-cue", "busy-cue-odd", "busy-cue-empty", "busy-current", "busy-end"}


def test_the_model_of_what_loads(hand):
    _root, r = hand
    default = r.sets[0]
    b3 = next(b for b in default.banks if b.number == 3)
    assert [(c.number, c.via, c.shown) for c in b3.channels] == [
        (1, "folder", "Acme_A.w"), (2, "", ""), (3, "folder", "Acme_C.w"), (4, "folder", "Acme_D.w"),
        (5, "fallback", "chan-005"), (6, "", ""), (7, "", ""), (8, "", "")]
    assert [b.name for b in default.banks if b.number == 4] == ["Northwin"]
    assert [s.folder for s in r.sets[:4]] == ["", "Set Acme", "Set Northwind", "Set Northwinds"]
    case = next(p for p in r.pool if p.path == "Pool/case")
    assert case.entries == ["acid.wav", "Bass.wav"]             # alphabetical, case aside
    w = {x.path: x for x in r.wavs}
    assert w["Pool/near.wav"].kept_frames == ELEVEN_S and w["Pool/near.wav"].loads
    assert not w["Pool/rate.wav"].loads
    assert w["Pool/lead.wav"].cue_sets == [[20, 20, 40], [40, 40, 200]]
    assert len(w["Pool/many.wav"].cue_sets) == C.MAX_CUE_SETS


def test_markers_become_cue_sets():
    # a marker at 0 makes a set (p14); each set runs to the next marker, the last to the end
    assert C.marker_cue_sets([0, 50], 100) == ([(0, 0, 100), (100, 100, 200)], 0)
    # before a later first marker: left out, and said
    assert C.marker_cue_sets([30], 100) == ([(60, 60, 200)], 30)
    assert C.marker_cue_sets([50, 0, 50, 400], 100) == ([(0, 0, 100), (100, 100, 200)], 0)
    # no marker before the end: no sets
    assert C.marker_cue_sets([500_000], ELEVEN_S) == ([], 0)
    assert C.marker_cue_sets([0], 0) == ([], 0)


def test_markers_past_what_surely_loads_are_said_and_the_report_goes_on(tmp_path):
    """A marker past 11 s but inside the audio may or may not load (WARN); one past the audio
    doesn't (ERROR). Neither stops the report."""
    pool = tmp_path / "ALM022" / "Pool"
    wav(pool / "Long.wav", fmt(), cue([500_000]), data(510_000))
    wav(pool / "Empty.wav", fmt(), cue([0]), data(0))
    plain(pool / "Acme.wav")
    r = C.check(tmp_path)
    got = {(f.where, f.severity, f.rule) for f in r.findings}
    assert got == {("Pool/Long.wav", "WARN", "near-11-s"), ("Pool/Long.wav", "WARN", "cue-near-11-s"),
                   ("Pool/Empty.wav", "INFO", "no-audio"), ("Pool/Empty.wav", "ERROR", "marker-past-end")}
    w = {x.path: x for x in r.wavs}
    assert (w["Pool/Long.wav"].cue_sets, w["Pool/Long.wav"].cue_source) == ([], "")
    out = CliRunner().invoke(main, ["tools", "squid-check", str(tmp_path)])
    assert out.exit_code == 1 and "marker-past-end (1)" in out.output, out.output


def test_cues_between_11_s_and_the_sure_cut_are_a_warning(tmp_path):
    """Where the Squid cuts between 11 s and 524,287 frames is unknown, so a cue there is a
    WARN like the audio's near-11-s; past the audio it's an ERROR."""
    n = 507_150                                     # the length ALM's own bank ships
    f = saved(tmp_path / "Bank 1" / "Chan-006.wav", frames=n, sets=((0, 0, 2 * n),))
    assert sorted((x.severity, x.rule) for x in C.check(f).findings) == [
        ("WARN", "cue-near-11-s"), ("WARN", "near-11-s")]
    f = saved(tmp_path / "Bank 1" / "Chan-007.wav", frames=n, sets=((0, 0, 2 * n + 2),))
    assert "busy-cue" in {x.rule for x in C.check(f).findings if x.severity == "ERROR"}
    f = wav(tmp_path / "Loop.wav", fmt(), cue([0, 490_000]), data(n))
    assert sorted((x.severity, x.rule) for x in C.check(f).findings) == [
        ("WARN", "cue-near-11-s"), ("WARN", "near-11-s")]
    f = wav(tmp_path / "Short.wav", fmt(), cue([0, 100]), data(100))
    assert [(x.severity, x.rule) for x in C.check(f).findings] == [("ERROR", "marker-past-end")]


def test_hidden_wavs_dont_count_toward_a_pool_folders_256(tmp_path):
    """macOS's '._' twins ride along on FAT, one beside every file a Mac wrote: whether the
    Squid lists them is unknown, so they don't count (else most Mac-written sticks would stop
    a sync) and hidden-wav warns about each. A dot folder doesn't count either."""
    assert not C.pool_listed("._Acme.wav", False) and C.pool_listed("Acme.WAV", False)
    assert not C.pool_listed("._Acme", False) and not C.pool_listed(".Trashes", True)
    full = tmp_path / "ALM022" / "Pool" / "full"
    for i in range(SF.POOL_ENTRIES):
        plain(full / f"Acme_{i:03d}.wav", frames=1)
        (full / f"._Acme_{i:03d}.wav").write_bytes(b"\0\x05\x16\x07")
    (full / ".Trashes").mkdir()
    r = C.check(tmp_path)
    assert {f.rule for f in r.findings} == {"hidden-wav"}
    plain(full / "Acme_256.wav", frames=1)
    r = C.check(tmp_path)
    assert [f.where for f in r.findings if f.rule == "pool-entries"] == ["Pool/full"]


def test_no_alm022_folder(tmp_path):
    r = C.check(tmp_path)
    assert [(f.severity, f.rule) for f in r.findings] == [("ERROR", "no-alm022")]


def test_the_oracle_is_read_and_its_differences_said(tmp_path, monkeypatch):
    f = saved(tmp_path / "ALM022" / "Bank 1" / "2" / "Acme.wav", sets=((0, 0, 200),))
    oracle = tmp_path / "oracle"
    reading = {k: getattr(SM.parse_busy(SM.find_busy(f.read_bytes()), 1), k)
               for k in C.ORACLE_FIELDS}
    answer = tmp_path / "answer.json"            # what SquidManager's reader would print
    answer.write_text(json.dumps({**reading, "speed": 1, "cue_sets": [[0, 0, 200]]}))
    oracle.write_text(f"#!{sys.executable}\nprint(open({str(answer)!r}).read())\n")
    oracle.chmod(oracle.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv(C.ORACLE_ENV, str(oracle))
    r = C.check(f)
    assert [(x.rule, x.text) for x in r.findings] == [
        ("oracle-differs", f"speed: oracle 1, squid_meta {SM.SPEED_LOCKED}")]
    answer.write_text(json.dumps(reading))      # no cue sets in its answer
    assert [x.text for x in C.check(f).findings] == ["cue_sets: oracle []..., squid_meta [[0, 0, 200]]..."]
    monkeypatch.setenv(C.ORACLE_ENV, str(tmp_path / "missing"))
    assert "the oracle failed" in C.check(f).findings[0].text


# --- the shapes of real banks ---------------------------------------------------------------

def test_an_empty_channel_as_the_device_saves_it(tmp_path):
    """1900 bytes: no audio, then a version 0x74 (1848-byte) busy chunk with one (0, 0, 0) set."""
    f = wav(tmp_path / "ALM022" / "Bank 1" / "Chan-001.wav", fmt(), data(0), outside=busy())
    assert f.stat().st_size == 1900
    r = C.check(f)
    assert [x.rule for x in r.findings] == ["no-audio"]
    assert (r.wavs[0].busy_version, r.wavs[0].speed, r.wavs[0].cue_sets) == (0x74, 32750, [[0, 0, 0]])


def test_old_metadata_with_64_cue_sets_loads(tmp_path):
    sets = tuple((512 * i, 512 * i, 512 * (i + 1)) for i in range(64))
    f = saved(tmp_path / "ALM022" / "Bank 1" / "Chan-006.wav", frames=16384, sets=sets)
    r = C.check(f)
    assert r.findings == [] and len(r.wavs[0].cue_sets) == 64 and r.wavs[0].busy_version == 0x74


def test_a_plain_wav_with_an_editors_chunks(tmp_path):
    """JUNK, fmt, bext, smpl, a one-marker cue, LIST, then data last, as real kits carry."""
    f = wav(tmp_path / "ALM022" / "Bank 1" / "1" / "Kick.wav", chunk(b"JUNK", bytes(28)), fmt(),
            chunk(b"bext", bytes(602)), chunk(b"smpl", bytes(36)), cue([0]),
            chunk(b"LIST", b"adtl" + bytes(9)), data(4410))
    r = C.check(f)
    assert r.findings == []
    assert (r.wavs[0].cue_sets, r.wavs[0].cue_source) == ([[0, 0, 8820]], "markers")
    assert r.wavs[0].chunks == ["JUNK", "fmt ", "bext", "smpl", "cue ", "LIST", "data"]


def test_a_24_bit_file_with_a_pad_byte_and_markers_after_it(tmp_path):
    """3-byte frames, 33 of them: 99 bytes of audio and a pad byte, then a cue chunk. It loads
    as 16-bit mono, its markers in 16-bit bytes."""
    f = wav(tmp_path / "Acme.wav", fmt(bits=24), data(33, bits=24), cue([0, 10]))
    assert f.read_bytes()[44 + 99:44 + 100] == b"\0"
    r = C.check(f)
    assert [(x.rule, x.text) for x in r.findings] == [
        ("converted", "24 bit, 1 channels: loads as 16-bit mono"),
        ("cue-after-data", "the cue chunk follows the data chunk")]
    w = r.wavs[0]
    assert (w.loads, w.bits, w.frames, w.chunks) == (True, 24, 33, ["fmt ", "data", "cue "])
    assert w.cue_sets == [[0, 0, 20], [20, 20, 66]]
    r = C.check(wav(tmp_path / "Odd.wav", fmt(bits=24), chunk(b"data", bytes(100))))
    assert [x.rule for x in r.findings] == ["converted", "riff-size"] and r.wavs[0].frames == 33


def test_a_long_stereo_file_like_alms_own_bank(tmp_path):
    r = C.check(plain(tmp_path / "Acme.wav", frames=507150, channels=2))
    assert sorted(x.rule for x in r.findings) == ["converted", "near-11-s"]
    assert r.wavs[0].frames == 507150


# --- a squid_salmple render -----------------------------------------------------------------

def test_a_render_and_what_it_says_about_the_export(tmp_path):
    """The current export's findings, every one listed. When the exporter changes, so does
    this list."""
    from test_squid_device import _dev, _master

    from fourier.packs import render as R
    R.render_master_to_device(_master(tmp_path / "master"), _dev(), tmp_path / "out",
                              log=lambda *_: None)
    r = C.check(tmp_path / "out")
    assert r.kind == "render"
    # before the export wrote files the way the module saves them: 0 ERROR, 74 WARN (33
    # channel-missing, 9 cue-after-data, 9 marker-lead-in, 17 speed-default, 4 set-name-long,
    # 2 names-alike), 0 INFO
    assert (r.count("ERROR"), r.count("WARN"), r.count("INFO")) == (0, 0, 126)
    assert Counter(f.rule for f in r.findings) == {
        "no-audio": 115,        # the unused channels hold the module's empty file
        "set-name-long": 9,     # F-Scene and the rest are past 4 characters, within 8
        "pool-names-alike": 2,  # Pool names that share their first 8 characters (they scroll)
    }
    assert [s.folder for s in r.sets] == ["", "Set F-Brk", "Set F-Chop", "Set F-DnB", "Set F-Drum",
                                         "Set F-Keys", "Set F-Rec", "Set F-Rise", "Set F-Scene",
                                         "Set F-Tone"]
    brk = r.sets[1].banks[0]
    assert brk.name == "B120 01"                    # its unused channels are flat Chan-00x files
    assert [c.via for c in brk.channels] == ["folder"] * 2 + ["fallback"] * 6
    scene = r.sets[8].banks[0]
    assert scene.name == "S120 01" and [c.shown for c in scene.channels] == [
        "B1break_", "B2break_", "S3snare_a.wav"[:8], "H4hat_a.", "K5kick_a", "V6shout_", "X7long_p",
        "T8lead_1"]
    pool = next(w for w in r.wavs if w.path == "Pool/Fourier/08_DRUMLOOPS/120-125bpm/break_01.wav")
    bank = next(w for w in r.wavs if w.path == "Set F-Brk/Bank 1/1/B1break_01.wav")
    assert (pool.cue_source, bank.cue_source) == ("markers", "busy")
    # the bank has the whole loop first, then a set from each of the Pool file's markers,
    # playing through to the loop's end where the module stops a marker's at the next
    assert [c[0] for c in pool.cue_sets] == [c[0] for c in bank.cue_sets[1:]]
    assert {c[2] for c in bank.cue_sets} == {bank.cue_sets[0][2]}


# --- the CLI --------------------------------------------------------------------------------

def _tree(root: Path) -> dict:
    return {p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
            for p in sorted(root.rglob("*"))}


def test_the_cli_prints_exits_and_never_writes(tmp_path, hand):
    root, _r = hand
    before = _tree(root)
    out = CliRunner().invoke(main, ["tools", "squid-check", str(root)])
    assert out.exit_code == 1, out.output
    assert "ERROR:" in out.output and "too-many-sets (1): manual p20" in out.output
    js = CliRunner().invoke(main, ["tools", "squid-check", str(root), "--json"])
    doc = json.loads(js.output)
    assert js.exit_code == 1 and doc["kind"] == "stick" and len(doc["findings"]) > 50
    assert _tree(root) == before
    clean = clean_stick(tmp_path / "clean")
    ok = CliRunner().invoke(main, ["tools", "squid-check", str(clean)])
    assert ok.exit_code == 0 and "Bank 1  'Acme 01'  1 Acme_1.w" in ok.output
    one = CliRunner().invoke(main, ["tools", "squid-check",
                                    str(clean / "ALM022" / "Bank 1" / "1" / "Acme_1.wav")])
    assert one.exit_code == 0 and "loads, 100 frames, 1 cue sets (whole sample)" in one.output
    assert not os.environ.get(C.ORACLE_ENV)


def test_the_cli_needs_no_home_or_config_and_keeps_json_alone(tmp_path, monkeypatch):
    """squid-check reads only its path: with no config and a home that doesn't exist it runs,
    makes nothing, and prints the JSON alone on stdout (notes go to stderr)."""
    clean = clean_stick(tmp_path / "clean")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "nohome"))
    monkeypatch.delenv("FOURIER_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    r = CliRunner().invoke(main, ["tools", "squid-check", str(clean), "--json"])
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["kind"] == "stick"
    assert not (tmp_path / "nohome").exists() and not (tmp_path / ".fourier").exists()


@pytest.mark.skipif(not os.environ.get("FOURIER_TEST_SQUID_ORACLE"),
                    reason="FOURIER_TEST_SQUID_ORACLE names SquidManager's own reader (squid_oracle)")
def test_squidmanagers_reader_reads_every_bank_channel_as_squid_meta(tmp_path, monkeypatch):
    """Every busy chunk a render writes (the bank channels'; the Pool has none), read by
    SquidManager's own reader: no field it reads otherwise."""
    from test_squid_device import _dev, _master

    from fourier.packs import render as R
    R.render_master_to_device(_master(tmp_path / "master"), _dev(), tmp_path / "out",
                              log=lambda *_: None)
    monkeypatch.setenv(C.ORACLE_ENV, os.environ["FOURIER_TEST_SQUID_ORACLE"])
    r = C.check(tmp_path / "out")
    read = [w for w in r.wavs if w.cue_source == "busy"]
    assert not [w for w in read if w.path.startswith("Pool/")]
    assert len([w for w in read if w.path.startswith("Set ")]) == 14 * 8
    assert r.count("ERROR") == 0 and not [f for f in r.findings if f.rule == "oracle-differs"]


@pytest.mark.skipif(not os.environ.get("FOURIER_TEST_SQUID_ALM_BANKS"),
                    reason="FOURIER_TEST_SQUID_ALM_BANKS names folders of ALM's own banks, "
                           "each holding ALM022/ (os.pathsep between them)")
def test_alms_own_banks_check_clean():
    """ALM's downloadable and factory banks are what the module is known to load, so the
    checker finds no ERROR in them other than a file past 11 s, which ALM ships and the
    manual says is cut."""
    for root in os.environ["FOURIER_TEST_SQUID_ALM_BANKS"].split(os.pathsep):
        r = C.check(root)
        assert r.kind == "stick", root
        assert {f.rule for f in r.findings if f.severity == "ERROR"} <= {"too-long"}, root


def test_the_factory_sticks_longest_files_are_a_warning(tmp_path):
    """The stick that ships with the module holds 16 files of 524,288 frames (11.89 s, its CV
    banks), one past SquidManager's 524,287, and the module loads them: up to that length a
    file is near-11-s (WARN); only past it is too-long (ERROR)."""
    for n, rule in ((C.FACTORY_FRAMES, "near-11-s"), (C.FACTORY_FRAMES + 1, "too-long")):
        f = tmp_path / f"f{n}.wav"
        plain(f, frames=n)
        r = C.check(f)
        assert rule in {x.rule for x in r.findings}, n
    assert C.FACTORY_FRAMES == SM.MAX_FRAMES + 1
