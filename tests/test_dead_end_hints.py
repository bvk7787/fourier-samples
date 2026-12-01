"""Hints that lead somewhere: each next step a message suggests can do what it says."""
from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf
from click.testing import CliRunner

from fourier import places
from fourier.db import session as S
from fourier.metadata import providers as P
from fourier.synthlib import write_sononym_db


def _flat(text: str) -> str:
    return " ".join(text.split())


@pytest.fixture
def lib(tmp_path, monkeypatch):
    root = tmp_path / "SampleLibrary"
    p = root / "Acme" / "Kick 01.wav"
    p.parent.mkdir(parents=True)
    sf.write(str(p), np.zeros(4410, dtype="float32"), 44100)
    write_sononym_db(root / "sononym.db", root, [])          # Sononym is required
    monkeypatch.setenv("FOURIER_LIBRARY", str(root))
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.setenv("FOURIER_CURATED_DIR", str(tmp_path / "out" / "FourierCurated"))
    monkeypatch.delenv("FOURIER_CONFIG", raising=False)
    places.reset()
    S._engine = S._SessionLocal = None
    P.forget()
    yield tmp_path
    S._engine = S._SessionLocal = None
    places.reset()


def _run(tmp_path, *args, **kw):
    from fourier.cli import main
    S._engine = S._SessionLocal = None
    return CliRunner().invoke(main, ["--db", str(tmp_path / "t.db"), *args], **kw)


def test_without_clap_a_build_offers_no_scan_only_with_something_to_build_from(lib, monkeypatch):
    import fourier.cli.enrich as E
    monkeypatch.setattr(E, "clap_extra_missing", lambda: True)
    out = _flat(_run(lib, "build").output)
    assert "The CLAP model a build needs isn't installed: run `fourier setup`." in out, out
    assert "--no-scan" not in out, out              # it answers "nothing scanned yet"
    from fourier.db.models import Sample, SampleFeatures
    S._engine = S._SessionLocal = None
    S.init_db(lib / "t.db")
    with S.session_scope() as s:
        row = Sample(path=str(lib / "SampleLibrary" / "Acme" / "Kick 01.wav"), filename="Kick 01.wav")
        s.add(row)
        s.flush()
        s.add(SampleFeatures(sample_id=row.id, clap_embedding=np.ones(512, "float32").tobytes()))
    out = _flat(_run(lib, "build").output)
    assert "(or build from the database as it is with --no-scan)" in out, out


def test_setup_without_clap_says_nothing_of_what_a_build_does_with_it(lib, monkeypatch):
    import fourier.cli.enrich as E
    monkeypatch.setattr(E, "clap_extra_missing", lambda: True)
    target = lib / "fourier.toml"
    r = _run(lib, "--config", str(target), "setup", "--yes", "--no-clap",
             "--library", str(lib / "SampleLibrary"), "--device", "digitakt_2")
    out = _flat(r.output)
    assert "Skipped. A build needs it" in out, out


def test_a_config_that_isnt_there_yet_points_at_the_setup_that_writes_it(lib, monkeypatch):
    """--config naming a file that isn't there: every command's hint is the setup that writes
    it (with the same --config), never `config edit`, which can't open it; and that setup does
    write it, so `config edit` then works."""
    import fourier.cli.enrich as E
    monkeypatch.setattr(E, "clap_extra_missing", lambda: True)
    target = lib / "my configs" / "zorbl.toml"
    fix = f"`fourier --config '{target}' setup` writes it."
    for args in (["doctor"], ["config", "edit"], ["config", "show"], ["open", "config", "--print"],
                 ["open", "master"], ["build", "--dry-run"]):
        r = _run(lib, "--config", str(target), *args)
        out = _flat(r.output)
        assert r.exit_code in (1, 2) and fix in out, (args, out)
        assert "config edit" not in out, (args, out)
    monkeypatch.setenv("FOURIER_CONFIG", str(target))           # named by the environment
    out = _flat(_run(lib, "config", "edit").output)
    assert "`fourier setup` writes it." in out and "config edit" not in out, out
    monkeypatch.delenv("FOURIER_CONFIG")
    r = _run(lib, "--config", str(target), "setup", "--yes", "--no-clap",
             "--library", str(lib / "SampleLibrary"), "--device", "digitakt_2")
    assert target.is_file(), r.output
    monkeypatch.setenv("EDITOR", "true")
    r = _run(lib, "--config", str(target), "config", "edit")
    assert r.exit_code == 0 and str(target) in _flat(r.output), r.output
    # a file that's there and doesn't load: `config edit` is the fix
    target.write_text("vendors = auto\n")
    out = _flat(_run(lib, "--config", str(target), "doctor").output)
    assert "`fourier config edit` opens it to fix" in out and "setup` writes it" not in out, out
