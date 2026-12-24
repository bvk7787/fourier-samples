"""A loop's tempo from the REX2 file its pack ships beside it (ingest/rex.py). Invented names, and
headers made here: no REX2 file's audio is read or written."""
from __future__ import annotations

import struct
from types import SimpleNamespace

import pytest

from fourier.ingest import rex
from fourier.metadata.resolve import SAID_BY, loop_tempo
from fourier.metadata.rows import CANDIDATE_FIELDS, HOME_FIELDS
from fourier.packs.curate import gate


def _chunk(kind: bytes, data: bytes) -> bytes:
    return kind + struct.pack(">I", len(data)) + data + b"\0" * (len(data) & 1)


def rx2(bpm: float, extra: bytes = b"") -> bytes:
    glob = struct.pack(">IHBBBBHI", 8, 2, 0, 4, 4, 0, 0, 0)[:16].ljust(16, b"\0") + struct.pack(">I", int(bpm * 1000)) + b"\0\0"
    body = b"REX2" + _chunk(b"HEAD", b"\1" * 23) + extra + _chunk(b"GLOB", glob) + _chunk(b"SDAT", b"\5" * 99)
    return b"CAT " + struct.pack(">I", len(body)) + body


def test_the_header_gives_its_tempo_and_nothing_else_does(tmp_path):
    f = tmp_path / "x.rx2"
    nested = b"CAT " + struct.pack(">I", 4 + 8 + 4) + b"DEVL" + _chunk(b"EQ  ", b"abcd")
    for data, want in ((rx2(86.252), 86.252), (rx2(174, nested), 174.0), (rx2(900), None), (rx2(3), None),
                       (rx2(120)[:60], None), (b"RIFF" + rx2(120)[4:], None), (b"", None), (b"CAT ", None)):
        f.write_bytes(data)
        assert rex.read_rex_tempo(f) == want
    assert rex.read_rex_tempo(tmp_path / "gone.rx2") is None


@pytest.fixture
def lib(tmp_path, monkeypatch):
    from fourier.db import session as sess
    from fourier.db.models import Sample
    monkeypatch.setattr(sess, "_engine", None)
    monkeypatch.setattr(sess, "_SessionLocal", None)
    root = tmp_path / "SampleLibrary"
    monkeypatch.setattr(rex, "library_rel", lambda p: str(p).removeprefix(f"{root}/"))
    sess.init_db(tmp_path / "library.db")
    names = ["Acme/One/WAV/Zorbl Groove.wav", "Acme/One/WAV/Deep/Caf\u00e9.wav", "Acme/Two/WAV/Zorbl Groove.wav",
             "Acme/One/WAV/Twice.wav", "Acme/One/WAV/Alone.wav"]
    with sess.session_scope() as s:
        for i, n in enumerate(names, 1):
            s.add(Sample(id=i, path=f"{root}/{n}", rel_path=n, filename=n.split("/")[-1]))
    for rel, bpm in (("Acme/One/REX2/Zorbl Groove.rx2", 93.5), ("Acme/One/Rex Files/All/Cafe\u0301.RX2", 101),
                     ("Acme/One/REX2/a/Twice.rx2", 90), ("Acme/One/REX2/b/Twice.rx2", 120),
                     ("Acme/One/REX2/._Alone.rx2", 99), ("Acme/One/REX2/Alone.rex", 99)):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(rx2(bpm))

    def scan():
        said: list = []
        with sess.session_scope() as s:
            got = rex.import_rex_tempos(s, [str(root)], log=said.append)
            return got, said, {i: b for i, b in s.query(Sample.id, Sample.rex_bpm) if b is not None}
    yield root, scan
    sess._engine.dispose()


def test_the_scan_matches_by_pack_and_name(lib):
    root, scan = lib
    got, said, bpm = scan()
    assert bpm == {1: 93.5, 2: 101.0} and got == dict(files=2, matched=2, changed=2)
    assert said == ["REX2 files: 2 tempos, for 2 library samples (2 new or changed)"]
    assert scan()[0]["changed"] == 0
    (root / "Acme/One/REX2/Zorbl Groove.rx2").unlink()
    assert scan()[2] == {2: 101.0}


def test_a_file_only_online_or_a_missing_drive_takes_nothing_back(lib, monkeypatch):
    root, scan = lib
    scan()
    monkeypatch.setattr(rex.platforms, "cloud_only", lambda p: True)
    monkeypatch.setattr(rex, "read_rex_tempo", lambda p: pytest.fail("downloaded a file"))
    assert scan()[2] == {1: 93.5, 2: 101.0}
    root.rename(root.with_name("unplugged"))
    assert scan()[2] == {1: 93.5, 2: 101.0}


# --- what a build does with it ----------------------------------------------------------------------

def _rec(name="Zorbl Groove.wav", rel=None, bars=4, at=82.0, **kw):
    rel = rel or f"Acme/Jungle Breaks/WAV/{name}"
    base = {f: None for f in CANDIDATE_FIELDS}
    base.update(id=1, filename=name, rel_path=rel, classes=["Loop"], duration_s=bars * 240.0 / at, **kw)
    r = SimpleNamespace(**base)
    d = gate._mkrec(r, "Acme/Jungle Breaks", rel, "DRUMLOOPS", None, {1: 0})
    return d["bpm"], d["bpm_src"], d["bpm_fold"], loop_tempo(r)[0].source


def test_a_loop_is_filed_at_its_rex2_tempo_and_never_folded():
    assert _rec(bpm=164.0, rex_bpm=82.0) == (82.0, "rex", 82.0, "rex")            # an analyzer's double
    assert _rec(at=98.0, bars=3, bpm=130.67, rex_bpm=98.0)[0] == 98.0             # 3 bars it hears as 4
    assert _rec(at=98.5, rex_bpm=98.0)[:2] == (98.5, "rex")                       # cut a little short: its length's
    assert "rex_bpm" in HOME_FIELDS and SAID_BY["rex"] == "its REX2 file"


def test_a_rex2_tempo_the_length_denies_or_a_name_states_otherwise_doesnt_count():
    assert _rec(bpm=82.0, rex_bpm=111.0)[1] == "sononym"
    assert _rec("Zorbl 82bpm.wav", bpm=164.0, rex_bpm=164.0)[:2] == (82.0, "name")
    assert _rec(bpm=164.0, rex_bpm=250.0)[1] == "sononym"                         # out of a loop's range
    assert _rec(bpm=164.0) == (164.0, "sononym", 164.0, "sononym")                # none: as before
