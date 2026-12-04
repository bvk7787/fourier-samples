"""A Ctrl-C ends with what it left and the command that carries on, never a bare "Aborted!"."""
import pytest
from click.testing import CliRunner

from fourier.cli import enrich as E
from fourier.cli import ingest as I
from fourier.cli import main


def _stop(*_a, **_k):
    raise KeyboardInterrupt


@pytest.fixture
def library(monkeypatch, tmp_path):
    from fourier import places
    lib = tmp_path / "Samples"
    (lib / "Acme").mkdir(parents=True)
    from fourier.synthlib import write_sononym_db
    write_sononym_db(lib / "sononym.db", lib, [])          # Sononym is required
    monkeypatch.setenv("FOURIER_LIBRARY", str(lib))
    monkeypatch.setattr(E, "clap_extra_missing", lambda: False)
    monkeypatch.setattr(E, "clap_model_missing", lambda: False)            # and its model
    places.reset()
    yield lib
    places.reset()


def test_a_stop_during_the_analysis_says_the_master_is_unchanged(library, monkeypatch, tmp_path):
    monkeypatch.setattr(I, "run_scan", lambda *a, **k: None)
    monkeypatch.setattr(E, "run_analysis", _stop)
    r = CliRunner().invoke(main, ["--db", str(tmp_path / "t.db"), "build", "--all",
                                  "--out", str(tmp_path / "m")])
    out = " ".join(r.output.split())
    assert r.exit_code == 130, r.output
    assert "Aborted!" not in out
    assert f"Stopped (Ctrl-C). Nothing in {tmp_path / 'm'} changed" in out
    assert "`fourier build` carries on from there" in out


def test_a_stop_during_a_render_says_the_previous_render_stays(monkeypatch, tmp_path):
    from fourier.cli import releases as R
    from fourier.packs import render as PR
    monkeypatch.setattr(PR, "render_device", _stop)
    monkeypatch.setattr(R, "_stop_on_pending_swap", lambda d: None)
    r = CliRunner().invoke(main, ["--db", str(tmp_path / "t.db"), "render", "m8_tracker",
                                  "--from", str(tmp_path / "master"), "--out", str(tmp_path / "r")])
    out = " ".join(r.output.split())
    assert r.exit_code == 130 and "Aborted!" not in out, r.output
    assert "The previous render in" in out
    assert (f"`fourier render m8_tracker --from {tmp_path / 'master'} --out {tmp_path / 'r'}` "
            f"renders again") in out, out           # the command as given, its folders kept


def test_a_stop_during_a_scan_says_to_scan_again(library, monkeypatch, tmp_path):
    monkeypatch.setattr(I, "run_scan", _stop)
    r = CliRunner().invoke(main, ["--db", str(tmp_path / "t.db"), "tools", "scan"])
    out = " ".join(r.output.split())
    assert r.exit_code == 130 and "Aborted!" not in out, r.output
    assert "Stopped (Ctrl-C). The scan stopped part way" in out


def test_a_stop_before_curation_says_the_master_is_unchanged(library, monkeypatch, tmp_path):
    """A Ctrl-C after the scan and before curation ended with a bare "Stopped (Ctrl-C)."."""
    from fourier.cli import build as B
    monkeypatch.setattr(I, "run_scan", lambda *a, **k: None)
    monkeypatch.setattr(E, "run_analysis", lambda *a, **k: None)
    monkeypatch.setattr(B, "_preflight", _stop)
    r = CliRunner().invoke(main, ["--db", str(tmp_path / "t.db"), "build", "--all",
                                  "--out", str(tmp_path / "m")])
    out = " ".join(r.output.split())
    assert r.exit_code == 130 and "Aborted!" not in out, r.output
    assert f"Stopped (Ctrl-C). Nothing in {tmp_path / 'm'} changed." in out


def test_a_stop_after_the_swap_says_the_new_master_is_in_place(monkeypatch, tmp_path):
    """A Ctrl-C while the finished build folder was removed said nothing about the master,
    which was already in place."""
    from fourier.cli import _app
    from fourier.cli import build as B
    out, nxt = tmp_path / "m", tmp_path / "m.next"
    for d, text in ((out, "old"), (nxt, "new")):
        (d / "KICKS").mkdir(parents=True)
        (d / "KICKS" / "a.wav").write_text(text)
        (d / "manifest.json").write_text("{}")
    from fourier import safety
    monkeypatch.setattr(safety, "check_master_contents", lambda *a, **k: None)   # a bare master
    monkeypatch.setattr(B, "_check_own", lambda p: None)
    monkeypatch.setattr(B, "_remove_build", _stop)
    _app.stop_note(None)
    with pytest.raises(KeyboardInterrupt):
        B._swap_in(str(nxt), str(out))
    assert (out / "KICKS" / "a.wav").read_text() == "new"
    assert _app._STOP_NOTE[0] == f"The new master is in place at {out}."
    _app.stop_note(None)
