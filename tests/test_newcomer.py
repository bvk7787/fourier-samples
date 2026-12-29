"""A config with a mistake in it, a CSV of ratings, and `render --new-only`."""
from __future__ import annotations

import pytest


def _wav(path):
    import numpy as np
    import soundfile as sf
    sf.write(str(path), np.zeros(4800, dtype="float32"), 48000)


def test_a_broken_config_names_its_line(tmp_path):
    from fourier import layers
    from fourier.settings import ConfigError
    p = tmp_path / "fourier.toml"
    p.write_text("vendors = auto\n")
    with pytest.raises(ConfigError, match=r'line 1 \(vendors = auto\): a value that needs quotes'):
        layers._read(p)
    p.write_text('sources = { favor = ["bombo" }\n')
    with pytest.raises(ConfigError, match=r"line 1 .*isn't closed"):
        layers._read(p)


def _master(tmp_path):
    import json
    m = tmp_path / "Curated"
    for cat, fam, name in (("KICKS", "punchy", "Kick_01.wav"), ("DRUMLOOPS", "120-125bpm", "Loop_01.wav")):
        (m / cat / fam).mkdir(parents=True)
        _wav(m / cat / fam / name)
    (m / "manifest.json").write_text(json.dumps({"generated": "2026-10-04T10:00:00Z", "categories": {
        "DRUMLOOPS": {"entries": [{"family": "120-125bpm", "out": "120-125bpm/Loop_01.wav",
                                   "src": str(tmp_path / "lib" / "Acme" / "Loop 01.wav")}]},
        "KICKS": {"entries": [{"family": "punchy", "out": "punchy/Kick_01.wav",
                               "src": str(tmp_path / "lib" / "Acme" / "Kick 01.wav")}]}}}))
    (m / "loops.csv").write_text("folder,file,bpm,bars\n120-125bpm,Loop_01.wav,122.0,4.0\n")
    return m


def test_a_csv_of_master_paths_imports(tmp_path, monkeypatch):
    """`review import` reads rows that name files by their path in the master."""
    from fourier.packs.ratings import read_ratings_csv
    monkeypatch.setenv("FOURIER_LIBRARY", str(tmp_path / "lib"))
    m = _master(tmp_path)
    csv = tmp_path / "ratings.csv"
    csv.write_text("path,rating,category\nKICKS/punchy/Kick_01.wav,misfiled,PERC\n"
                   "DRUMLOOPS/120-125bpm/Loop_01.wav,keep,\n")
    rated, skipped = read_ratings_csv(str(csv), str(m))
    assert not skipped and len(rated) == 2


def test_new_only_copies_what_the_release_added(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from fourier.cli import releases as R
    render = tmp_path / "renders" / "digitakt_2"
    for rel in ("01_KICKS/punchy/Kick_01.wav", "01_KICKS/punchy/Kick_02.wav"):
        (render / rel).parent.mkdir(parents=True, exist_ok=True)
        (render / rel).write_bytes(b"x")
    lock = SimpleNamespace(files={"a": {"path": "01_KICKS/punchy/Kick_01.wav", "release": "v1"},
                                  "b": {"path": "01_KICKS/punchy/Kick_02.wav", "release": "v2"}})
    monkeypatch.setattr("fourier.packs.device_lock.load_lock", lambda d: lock)
    R._new_only("digitakt_2", "v2", str(render), str(render))
    out = tmp_path / "renders" / "digitakt_2-new-in-v2"
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*.wav")) == ["01_KICKS/punchy/Kick_02.wav"]
    R._new_only("digitakt_2", "v2", str(render), str(render))             # again: replaced, not refused
    (tmp_path / "renders" / "digitakt_2-new-in-v3").mkdir()
    import pytest
    with pytest.raises(SystemExit):                                        # a folder of the user's
        R._new_only("digitakt_2", "v3", str(render), str(render))
