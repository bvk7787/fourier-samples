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
    assert "Skipped: nothing was downloaded. A build needs it" in out, out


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


@pytest.fixture
def no_model(lib, monkeypatch):
    """PyTorch and Transformers installed (stand-ins that record any load of the model) and
    the CLAP model not downloaded: an empty Hugging Face cache of the test's own."""
    import sys
    import types

    import fourier.cli.enrich as E
    from fourier.analysis import clap_features as CF
    monkeypatch.setattr(E, "clap_extra_missing", lambda: False)
    monkeypatch.setenv("HF_HUB_CACHE", str(lib / "hub"))
    loads: list = []

    class Loader:
        def from_pretrained(self, what, **kw):
            loads.append((what, kw))
            raise OSError("no network in tests")
    tf = types.ModuleType("transformers")
    tf.ClapModel = tf.ClapProcessor = Loader()
    monkeypatch.setitem(sys.modules, "transformers", tf)
    CF._load_model_and_processor.cache_clear()
    yield loads
    CF._load_model_and_processor.cache_clear()


def _cache_prompts():
    """Every build prompt in the text cache, as an earlier build with the model left it."""
    from fourier.analysis import clap_features as CF
    from fourier.packs.curate.prompts import text_prompts
    for p in text_prompts():
        path = CF._text_cache_path(p)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, np.ones(512, "float32"))


def _embedded(lib, rel):
    """The library's Sononym rows for rel, and the database with rel scanned and embedded."""
    from fourier.db.models import Sample, SampleFeatures
    root = lib / "SampleLibrary"
    S._engine = S._SessionLocal = None
    S.init_db(lib / "t.db")
    with S.session_scope() as s:
        row = Sample(path=str(root / rel), filename=rel.rsplit("/", 1)[-1])
        s.add(row)
        s.flush()
        s.add(SampleFeatures(sample_id=row.id, clap_embedding=np.ones(512, "float32").tobytes()))


def test_a_build_never_downloads_the_model(lib, no_model):
    """With PyTorch and Transformers installed and the model not downloaded, a build
    downloaded it (about 600 MB) after you said no in setup. It stops with one line instead,
    before the scan when the library has no embedding yet."""
    root = lib / "SampleLibrary"
    (root / "sononym.db").unlink()
    write_sononym_db(root / "sononym.db", root, ["Acme/Kick 01.wav"])
    r = _run(lib, "build")
    out = _flat(r.output)
    assert r.exit_code == 1, r.output
    assert ("The CLAP model isn't downloaded, and this build needs it (the library isn't "
            "analyzed yet): run `fourier setup`, which downloads it (about 600 MB, once).") in out, out
    assert no_model == [] and "Scan the library" not in out and "Traceback" not in out


def test_a_build_without_the_model_goes_on_past_new_samples(lib, no_model, monkeypatch):
    """Prompts cached and the library embedded: a build without the model stopped for new
    samples, even ones it could never embed (a file that failed to load before, a cloud-only
    placeholder). It says in one line which go without CLAP readings, and goes on."""
    from fourier.db.models import SampleFeatures
    root = lib / "SampleLibrary"
    for n in ("Kick 02.wav", "Kick 03.wav"):
        sf.write(str(root / "Acme" / n), np.zeros(4410, dtype="float32"), 44100)
    (root / "sononym.db").unlink()
    write_sononym_db(root / "sononym.db", root, ["Acme/Kick 01.wav", "Acme/Kick 02.wav",
                                                 "Acme/Kick 03.wav"])
    _embedded(lib, "Acme/Kick 01.wav")
    with S.session_scope() as s:              # Kick 02 failed to load in an earlier build
        from fourier.db.models import Sample
        row = Sample(path=str(root / "Acme" / "Kick 02.wav"), filename="Kick 02.wav")
        s.add(row)
        s.flush()
        s.add(SampleFeatures(sample_id=row.id))
    _cache_prompts()
    from fourier import platforms                  # Kick 03 is a cloud-only placeholder
    real = platforms.cloud_only
    monkeypatch.setattr(platforms, "cloud_only", lambda p: str(p).endswith("Kick 03.wav") or real(p))
    out = _flat(_run(lib, "build").output)
    assert "CLAP model isn't downloaded" not in out, out
    assert ("clap: skipped: 1 new sample won't get CLAP readings until `fourier setup` "
            "installs the model (about 600 MB, once).") in out, out
    assert "events" in out and no_model == []


def test_a_build_that_needs_no_model_goes_on_without_it(lib, no_model):
    """Everything embedded and every prompt cached: nothing needs the model, so a build
    without it scans and analyzes as before (and loads no model)."""
    _embedded(lib, "Acme/Kick 01.wav")
    _cache_prompts()
    out = _flat(_run(lib, "build").output)
    assert "Analyze what's new" in out and "CLAP model isn't downloaded" not in out, out
    assert no_model == []


def test_analyze_skips_the_clap_step_without_the_model(lib, no_model):
    """`tools analyze` runs every step: without the model the CLAP step is skipped, as
    without PyTorch, and the other steps run."""
    root = lib / "SampleLibrary"
    (root / "sononym.db").unlink()
    write_sononym_db(root / "sononym.db", root, ["Acme/Kick 01.wav"])
    assert _run(lib, "tools", "scan").exit_code == 0
    r = _run(lib, "tools", "analyze")
    out = _flat(r.output)
    assert r.exit_code == 0, r.output
    assert ("clap: skipped: 1 new sample won't get CLAP readings until `fourier setup` installs "
            "the model (about 600 MB, once).") in out, out
    assert "own" in out and no_model == []


def test_doctor_fails_the_model_only_where_a_build_stops(lib, no_model, monkeypatch):
    """Doctor FAILed a missing model on a library a build ran on without it. It uses the
    build's decision: WARN when the build goes on, FAIL when it would stop."""
    _embedded(lib, "Acme/Kick 01.wav")
    _cache_prompts()
    import shutil

    from fourier.analysis import clap_features as CF
    from fourier.cli import setup as St
    monkeypatch.setattr(St, "clap_model_cached", lambda: False)
    r = _run(lib, "doctor")
    out = _flat(r.output)
    assert ("WARN CLAP model: the software is installed; the model isn't downloaded: "
            "`fourier setup` downloads it (about 600 MB, once); a build goes on without it") in out, out
    assert "FAIL CLAP model" not in out
    shutil.rmtree(CF._text_cache_path("x").parent)          # prompts not cached: it would stop
    out = _flat(_run(lib, "doctor").output)
    assert "FAIL CLAP model: the software is installed; the model isn't downloaded" in out, out
    assert "a build needs it (" in out and "text prompts to encode)" in out, out
