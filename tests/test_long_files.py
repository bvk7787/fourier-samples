"""What the analysis reads of a very long file, the one list of audio formats, Live's tags
next to Sononym, library paths, and the check for a linked pack whose drive isn't plugged in
(places.unplugged_links)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from click.testing import CliRunner

from fourier import places
from fourier.db import session as S
from fourier.ingest import formats
from fourier.metadata import rows as R

SR = 44100


def _wav(p: Path, seconds=0.2, sr=SR, **kw):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * sr)) / sr
    sf.write(str(p), (0.5 * np.sin(2 * np.pi * 220 * t)).astype("float32"), sr, **kw)
    return p


@pytest.fixture
def lib(tmp_path, monkeypatch):
    """A library folder (FOURIER_LIBRARY) and a fresh SQLite database."""
    root = tmp_path / "SampleLibrary"
    root.mkdir()
    monkeypatch.setenv("FOURIER_LIBRARY", str(root))
    monkeypatch.setenv("FOURIER_CURATED_DIR", str(tmp_path / "out" / "FourierCurated"))
    places.reset()
    S._engine = S._SessionLocal = None
    R.forget_current()
    S.init_db(tmp_path / "t.db")
    yield root
    S._engine = S._SessionLocal = None
    places.reset()


def test_one_list_of_audio_formats_by_what_soundfile_reads():
    readable = formats.readable_exts()
    for e in (".wav", ".aif", ".aiff", ".aifc", ".flac", ".ogg"):
        assert e in readable
    assert ".m4a" not in readable                          # no AAC in libsndfile
    assert set(readable) <= set(formats.AUDIO_EXTS)
    # Live's tag step keeps its own list while Sononym indexes the library
    assert formats.LIVE_TAG_EXTS == (".aif", ".aiff", ".wav", ".ogg", ".flac", ".mp3")


def test_a_backslash_in_a_name_stays_part_of_it():
    assert places._rel("/lib/SampleLibrary/Acme/A\\B.wav", ("/lib/SampleLibrary",), ()) == "Acme/A\\B.wav"


def test_live_tags_keep_their_list_when_sononym_indexes_the_library(lib, tmp_path, monkeypatch):
    from fourier.cli import ingest as I
    seen = []
    monkeypatch.setattr("fourier.ingest.ableton_tags.import_ableton_tags",
                        lambda sess, db_path=None, log=print, exts=None: seen.append(exts))
    I._ableton_tags()
    assert seen[-1] == formats.readable_exts()
    from fourier.db.models import Sample, SononymMeta
    with S.session_scope() as s:
        s.add(Sample(id=1, path="/x/a.wav", filename="a.wav"))
        s.add(SononymMeta(sample_id=1, classes=["OneShot"]))
    I._ableton_tags()
    assert seen[-1] == formats.LIVE_TAG_EXTS


# --- very long files: what the analysis reads ---------------------------------------------

def test_clap_hears_the_start_of_a_file_longer_than_any_category_takes(tmp_path, monkeypatch):
    import sys
    import types

    from fourier.analysis import clap_features as CF
    short = _wav(tmp_path / "Pad 01.wav", seconds=2.0, sr=8000, subtype="PCM_16")
    long = _wav(tmp_path / "Field Recording 01.wav", seconds=CF.LONG_FILE_S + 1, sr=8000, subtype="PCM_16")
    assert CF.read_seconds(short) is None                       # read whole, as always
    assert CF.read_seconds(long) == CF.LONG_FILE_READ_S
    assert CF.read_seconds(tmp_path / "nope.wav") is None
    asked = []

    def load(path, sr=None, mono=True, duration=None, **kw):
        asked.append((os.path.basename(getattr(path, "name", path)), duration))   # a SoundFile
        raise RuntimeError("stop before the model")
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    import librosa
    monkeypatch.setattr(librosa, "load", load, raising=False)
    assert not CF.embed_audio_file(short).any() and not CF.embed_audio_file(long).any()
    # CLAP decodes its window of any file (the quality check's cap is read_seconds above)
    assert asked == [("Pad 01.wav", CF.CLAP_WINDOW_S), ("Field Recording 01.wav", CF.CLAP_WINDOW_S)]


def test_clap_hears_the_first_ten_seconds_the_same_every_time(tmp_path, monkeypatch):
    """CLAP's feature extractor crops a longer clip at a random offset: Fourier hands it the
    first CLAP_WINDOW_S itself, so a long file embeds the same on every run."""
    import contextlib
    import sys
    import types

    from fourier.analysis import clap_features as CF
    sr = CF.CLAP_SAMPLE_RATE
    t = np.arange(int(15 * sr)) / sr
    y = (0.5 * np.sin(2 * np.pi * (220 + 20 * t) * t)).astype("float32")   # every 10 s differs
    long = tmp_path / "Loop 01 15s.wav"
    sf.write(str(long), y, sr, subtype="FLOAT")
    short = _wav(tmp_path / "Hit 01.wav", seconds=2.0, sr=sr, subtype="FLOAT")
    heard = []

    class Out:
        def cpu(self): return self
        def float(self): return self
        def numpy(self): return np.ones(CF.CLAP_EMBEDDING_DIM, dtype=np.float32)

    class Processor:
        def __call__(self, audio=None, sampling_rate=None, return_tensors=None):
            heard.append(np.asarray(audio[0]).copy())
            return self

        def to(self, device):
            return {}

    class Model:
        def get_audio_features(self, **kw):
            return types.SimpleNamespace(pooler_output=[Out()])

    import librosa
    librosa.load(str(short), sr=sr, duration=CF.CLAP_WINDOW_S)  # its loaders, before the stand-in torch
    torch = types.ModuleType("torch")
    torch.no_grad = contextlib.nullcontext
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(CF, "_load_model_and_processor", lambda: (Model(), Processor(), "cpu"))
    for path in (long, long, short):
        assert CF.embed_audio_file(path).any()
    first, again, hit = heard
    assert len(first) == CF.CLAP_WINDOW and np.array_equal(first, again)
    assert np.allclose(first, y[:CF.CLAP_WINDOW], atol=1e-6)         # the start, not a random 10 s
    assert len(hit) == 2 * sr                                        # a short file: all of it


def test_the_quality_check_reads_the_start_of_a_very_long_file(tmp_path, monkeypatch):
    from fourier.analysis import clap_features as CF
    from fourier.cli import main
    from fourier.db.models import Sample
    short = _wav(tmp_path / "SampleLibrary" / "Pad 01.wav", seconds=2.0, sr=8000, subtype="PCM_16")
    long = _wav(tmp_path / "SampleLibrary" / "Field Recording 01.wav", seconds=CF.LONG_FILE_S + 1,
                sr=8000, subtype="PCM_16")
    S._engine = S._SessionLocal = None
    S.init_db(tmp_path / "t.db")
    with S.session_scope() as s:
        for p in (short, long):
            s.add(Sample(path=str(p), filename=p.name))
    S._engine = S._SessionLocal = None
    read = []
    real = sf.read

    def spy(path, *a, **kw):
        y, sr = real(path, *a, **kw)
        read.append((os.path.basename(path), len(y) / sr))
        return y, sr
    monkeypatch.setattr(sf, "read", spy)
    try:
        r = CliRunner().invoke(main, ["--db", str(tmp_path / "t.db"), "tools", "analyze", "--only", "quality"])
    finally:
        S._engine = S._SessionLocal = None
    assert r.exit_code == 0, r.output
    assert sorted(read) == [("Field Recording 01.wav", CF.LONG_FILE_READ_S), ("Pad 01.wav", 2.0)]


# --- a linked pack whose drive isn't plugged in -------------------------------------------

def test_an_empty_library_folder_has_no_unplugged_links(lib):
    with S.session_scope() as s:
        assert places.unplugged_links(s) == []


def test_a_pack_deleted_without_a_link_is_not_an_unplugged_link(lib, tmp_path):
    from fourier.db.models import Sample
    kept = _wav(lib / "Acme" / "Kicks" / "Kick 01.wav")
    gone = _wav(lib / "Northwind" / "Snares" / "Snare 01.wav")
    with S.session_scope() as s:
        for p in (kept, gone):
            s.add(Sample(path=str(p), filename=p.name))
    for p in (gone, gone.parent, gone.parent.parent):
        os.remove(p) if p.is_file() else os.rmdir(p)
    with S.session_scope() as s:
        assert places.unplugged_links(s) == []
    os.symlink(tmp_path / "unplugged" / "Northwind", lib / "Northwind")   # the same pack, linked
    with S.session_scope() as s:
        assert [os.path.basename(link) for link, _t in places.unplugged_links(s)] == ["Northwind"]
