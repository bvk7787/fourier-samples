"""A floating-point file holding NaN or infinite values (a damaged file): unreadable for
analysis, left out like a corrupt file, and said once with its path."""
from __future__ import annotations

import sqlite3

import numpy as np
import pytest
import soundfile as sf
from click.testing import CliRunner

from fourier import audioio, places
from fourier.db import session as S
from fourier.ingest import importer as IMP
from fourier.metadata import rows as R

SR = 44100
WHY = "holds NaN or infinite sample values: a damaged floating-point file"


def _wav(p, bad=None, subtype="FLOAT"):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(0.3 * SR)) / SR
    y = (0.5 * np.sin(2 * np.pi * 220 * t)).astype("float32")
    if bad is not None:
        y[1000:1005] = bad
    sf.write(str(p), y, SR, subtype=subtype)
    return p


@pytest.fixture
def lib(tmp_path, monkeypatch):
    root = tmp_path / "SampleLibrary"
    root.mkdir()
    monkeypatch.setenv("FOURIER_LIBRARY", str(root))
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("FOURIER_CURATED_DIR", str(tmp_path / "out" / "FourierCurated"))
    monkeypatch.delenv("FOURIER_CONFIG", raising=False)
    places.reset()
    S._engine = S._SessionLocal = None
    R.forget_current()
    S.init_db(tmp_path / "t.db")
    yield root
    S._engine = S._SessionLocal = None
    places.reset()


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_reading_audio_that_isnt_finite_says_so(tmp_path, bad):
    p = _wav(tmp_path / "Snare 01.wav", bad)
    for kw in ({"sr": None}, {"sr": 48000, "mono": True}):     # as read, and resampled
        with pytest.raises(audioio.NotFinite, match="NaN or infinite"):
            audioio.load(p, **kw)
    assert audioio.not_finite(p)
    assert not audioio.not_finite(_wav(tmp_path / "Snare 02.wav"))
    assert not audioio.not_finite(_wav(tmp_path / "Snare 03.wav", subtype="PCM_16"))


def _stand_in(path):
    """A CLAP stand-in that reads the audio as CLAP does: zeros when it can't."""
    try:
        y, _ = audioio.load(path, sr=48000, mono=True, duration=10)
    except Exception:
        return np.zeros(512, dtype=np.float32)
    v = np.ones(512, dtype=np.float32) + float(np.abs(y).mean())
    return v / np.linalg.norm(v)


def test_a_damaged_file_is_left_out_once_and_holds_no_note(lib, tmp_path, monkeypatch):
    """Sononym lists a damaged file: the CLAP step can't embed it, so it used to be retried
    and leave a note on every command ("1 sample(s) aren't in the CLAP index yet") that a
    build never cleared. It's marked missing once and named."""
    from fourier.analysis import clap_features as CF
    from fourier.cli import main
    from fourier.synthlib import write_sononym_db
    _wav(lib / "Acme" / "Snare 01.wav")
    bad = _wav(lib / "Acme" / "Snare 02.wav", np.nan)
    sdb = write_sononym_db(tmp_path / "sononym.db", lib, ["Acme/Snare 01.wav", "Acme/Snare 02.wav"])
    assert IMP.sync_from_sononym(sononym_db=sdb, library_root=lib)["created"] == 2
    monkeypatch.setattr(CF, "embed_audio_file", _stand_in)
    db = str(tmp_path / "t.db")
    S._engine = S._SessionLocal = None
    run = lambda *a: CliRunner().invoke(main, ["--db", db, *a])
    res = run("tools", "analyze", "--only", "clap")
    out = " ".join(res.output.split())
    assert res.exit_code == 0, out
    assert f"1 file(s) left out: each {WHY}" in out and str(bad) in out, out
    assert "(0 skipped/errored)" in out, out
    assert IMP.scan_errors([lib]) == {str(bad): WHY}
    res = run("tools", "analyze", "--status")
    assert "aren't in the CLAP index yet" not in res.output, res.output
    con = sqlite3.connect(tmp_path / "t.db")
    try:
        assert con.execute("SELECT s.path FROM missing_files m JOIN samples s ON s.id = "
                           "m.sample_id").fetchall() == [(str(bad),)]
    finally:
        con.close()


def test_worker_threads_open_audio_one_at_a_time(tmp_path, monkeypatch):
    """An analysis step's worker threads open files one at a time (libsndfile's MP3 open
    isn't safe from two threads at once: a build crashed in it), and read them in parallel."""
    import threading
    import time

    from fourier.cli import enrich as E
    paths = [_wav(tmp_path / f"Qzv {i:02d}.wav", subtype="PCM_16") for i in range(8)]
    import soundfile as sf
    audioio.one_open_at_a_time()           # in place already, as after an earlier step: the
    inner = sf.SoundFile._open             # patch below sits inside it and gets wrapped again
    monkeypatch.setattr(sf.SoundFile, "_open", inner)              # restored after the test
    state = {"now": 0, "most": 0}
    lock = threading.Lock()

    def slow_open(self, *a, **k):
        with lock:
            state["now"] += 1
            state["most"] = max(state["most"], state["now"])
        time.sleep(0.02)
        try:
            return inner(self, *a, **k)
        finally:
            with lock:
                state["now"] -= 1
    monkeypatch.setattr(sf.SoundFile, "_open", slow_open)
    got = []
    t = threading.Thread(target=lambda: got.extend(E._results(lambda p: sf.info(str(p)).frames, paths, workers=4)),
                         daemon=True)
    t.start()
    t.join(60)
    assert not t.is_alive(), "the opens deadlocked"
    assert len(got) == 8 and all(n > 0 for n in got)
    assert state["most"] == 1, state
    assert audioio.one_open_at_a_time() is True                      # in place once
