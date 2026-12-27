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


def rx2(bpm: float, bars=2, over=0, sig=(4, 4), extra: bytes = b"") -> bytes:
    glob = struct.pack(">IHBBB", 8, bars, over, *sig).ljust(16, b"\0") + struct.pack(">I", int(bpm * 1000)) + b"\0\0"
    body = b"REX2" + _chunk(b"HEAD", b"\1" * 23) + extra + _chunk(b"GLOB", glob) + _chunk(b"SDAT", b"\5" * 99)
    return b"CAT " + struct.pack(">I", len(body)) + body


def test_the_header_gives_its_tempo_and_length_and_nothing_else_does(tmp_path):
    f = tmp_path / "x.rx2"
    nested = b"CAT " + struct.pack(">I", 4 + 8 + 4) + b"DEVL" + _chunk(b"EQ  ", b"abcd")
    huge = b"XXXX" + b"\xff" * 4
    for data, want in ((rx2(120), (120.0, 4.0)), (rx2(120, extra=nested), (120.0, 4.0)),
                       (rx2(90, 2, 0, (3, 4)), (90.0, 4.0)), (rx2(90, 1, 2), (90.0, 4.0)), (rx2(90, 2, 0, (6, 8)), (90.0, 4.0)),
                       (rx2(900), None), (rx2(3), None), (rx2(120, 0), None), (rx2(120, 2, 0, (4, 0)), None),
                       (rx2(120)[:60], None), (rx2(120, extra=huge), None), (b"RIFF" + rx2(120)[4:], None),
                       (b"", None), (b"CAT ", None)):
        f.write_bytes(data)
        assert rex.read_rex_header(f) == want
    assert rex.read_rex_header(tmp_path / "gone.rx2") is None


@pytest.fixture
def lib(tmp_path, monkeypatch):
    from fourier.db import session as sess
    from fourier.db.models import Sample
    monkeypatch.setattr(sess, "_engine", None)
    monkeypatch.setattr(sess, "_SessionLocal", None)
    root = tmp_path / "SampleLibrary"
    sess.init_db(tmp_path / "library.db")
    names = [("Acme/One/WAV/Zorbl Groove.wav", 480 / 93.5), ("Acme/One/WAV/Deep/Caf\u00e9.wav", 480 / 101 * 1.01),
             ("Acme/Two/WAV/Zorbl Groove.wav", 480 / 93.5), ("Acme/One/Funk/Loop 01.wav", 480 / 90),
             ("Acme/One/Jungle/Loop 01.wav", 480 / 130.5 * 0.9), ("Acme/One/House/Loop 01.wav", 480 / 120),
             ("Acme/One/WAV/Same.wav", 4.0), ("Acme/One/WAV/Alone.wav", 480 / 99), ("Acme/One/WAV/No Length.wav", None)]
    with sess.session_scope() as s:
        for i, (n, secs) in enumerate(names, 1):
            s.add(Sample(id=i, path=f"{root}/{n}", rel_path=n, filename=n.split("/")[-1], duration_s=secs))
        s.add(Sample(id=50, path="/other/Acme/One/Zorbl Groove.wav", filename="Zorbl Groove.wav", duration_s=1.0, rex_bpm=77.0))
    for rel, data in (("Acme/One/REX2/Zorbl Groove.rx2", rx2(93.5)), ("Acme/One/Rex Files/All/Cafe\u0301.RX2", rx2(101)),
                      ("Acme/One/REX2/Funk/Loop 01.rx2", rx2(90)), ("Acme/One/REX2/House/Loop 01.rx2", rx2(120)),
                      ("Acme/One/REX2/a/Same.rx2", rx2(120)), ("Acme/One/REX2/b/Same.rx2", rx2(60, 1)),
                      ("Acme/One/REX2/._Alone.rx2", rx2(99)), ("Acme/One/REX2/Alone.rex", rx2(99)),
                      ("Acme/One/REX2/No Length.rx2", rx2(99))):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def scan(roots=None):
        said: list = []
        with sess.session_scope() as s:
            got = rex.import_rex_tempos(s, [str(root)] if roots is None else roots, log=said.append)
        with sess.session_scope() as s:
            return got, said, {i: b for i, b in s.query(Sample.id, Sample.rex_bpm) if b is not None and i != 50}, \
                s.get(Sample, 50).rex_bpm
    yield root, scan
    sess._engine.dispose()


WANT = {1: 93.5, 2: 101.0, 4: 90.0, 6: 120.0}       # each "Loop 01" its own, and none for one with no REX2 as long


def test_the_scan_matches_by_pack_name_and_length(lib):
    root, scan = lib
    got, said, bpm, other = scan()
    assert bpm == WANT and got == dict(files=7, matched=4, changed=4)
    assert said == ["REX2 files: 7 read, giving 4 library samples their tempo (4 new or changed)"]
    assert other == 77.0                             # a sample outside the folders scanned
    assert scan()[0]["changed"] == 0
    (root / "Acme/One/REX2/Zorbl Groove.rx2").unlink()
    assert scan()[2] == {k: v for k, v in WANT.items() if k != 1}


def test_a_file_only_online_or_a_missing_drive_takes_nothing_back(lib, monkeypatch):
    root, scan = lib
    scan()
    assert scan([])[2] == WANT
    monkeypatch.setattr(rex.platforms, "cloud_only", lambda p: True)
    monkeypatch.setattr(rex, "read_rex_header", lambda p: pytest.fail("downloaded a file"))
    assert scan()[2] == WANT
    root.rename(root.with_name("unplugged"))
    assert scan()[2] == WANT


def test_a_resumed_build_notices_a_changed_tempo(lib):
    from sqlalchemy import text

    from fourier.db import session as sess
    from fourier.packs.progress import _db_state
    _root, scan = lib
    scan()
    seen = []
    for sql in ("SELECT 1", "UPDATE samples SET rex_bpm = 101 WHERE id = 1", "UPDATE samples SET rex_bpm = 93.5 WHERE id = 2"):
        with sess.session_scope() as s:
            s.execute(text(sql))
            seen.append(str(_db_state(s)))
    assert len(set(seen)) == 3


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
