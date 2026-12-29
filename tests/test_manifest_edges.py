"""The edges of manifests.py and of deleting samples the other tests leave out."""

import pytest

from fourier.db import session as S
from fourier.db.models import Sample, SononymMeta
from fourier.packs import manifests


@pytest.fixture
def db(tmp_path):
    from fourier.metadata.providers import forget
    old = (S._engine, S._SessionLocal)
    S.init_db(tmp_path / "t.db")
    forget()
    yield
    forget()
    S._engine, S._SessionLocal = old


def _samples(n, cats=("Perc Kicks", "Tone Pads & Textures", "Perc Snares")):
    with S.session_scope() as s:
        for i in range(1, n + 1):
            pack = f"Vendor {i % 3}/Pack {i % 5}"
            s.add(Sample(id=i, path=f"/lib/SampleLibrary/{pack}/Qxvwz {i:03d}.wav",
                         rel_path=f"{pack}/Qxvwz {i:03d}.wav", filename=f"Qxvwz {i:03d}.wav",
                         duration_s=0.5))
            s.add(SononymMeta(sample_id=i, classes=["OneShot"], categories=[cats[i % len(cats)]]))


def test_manifests_pass_odd_documents_through():
    assert manifests.resolve(None) is None and manifests.resolve([1]) == [1]
    odd = {"categories": {"KICKS": "not a dict", "SNARES": {"entries": "nope"},
                          "HATS": {"entries": ["a string", {"out": "x.wav"}]}}}
    assert manifests.stored(odd) == odd                  # nothing to make relative, nothing lost


def test_deleting_samples_clears_an_old_homes_resolution_rows(db):
    """`fourier tools resolve` is gone, but an older home still has its `sample_resolution`
    table; removing a sample removes its rows there too (db/session._SAMPLE_TABLES)."""
    from sqlalchemy import text
    _samples(2)
    with S.session_scope() as s:
        s.execute(text("CREATE TABLE sample_resolution (sample_id INTEGER REFERENCES samples(id), "
                       "home TEXT)"))
        s.execute(text("INSERT INTO sample_resolution VALUES (1, 'KICKS'), (2, 'PADS')"))
    with S.session_scope() as s:
        assert S.delete_samples(s, [1]) == 1
    with S.session_scope() as s:
        left = s.execute(text("SELECT sample_id FROM sample_resolution")).scalars().all()
    assert left == [2]
