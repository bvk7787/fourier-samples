"""Sononym is required: without a readable Sononym database, `fourier tools scan`, `fourier
build` and `fourier doctor` stop before writing anything, with one line that says where
Fourier looked and which fourier.toml key to set."""
from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf
from click.testing import CliRunner

from fourier import places
from fourier.db import session as S
from fourier.synthlib import write_sononym_db


@pytest.fixture
def setup(tmp_path, monkeypatch):
    lib = tmp_path / "SampleLibrary"
    (lib / "Acme" / "Kicks").mkdir(parents=True)
    sf.write(str(lib / "Acme" / "Kicks" / "Kick 01.wav"), np.zeros(4410, dtype="float32"), 44100)
    home = tmp_path / "home"
    home.mkdir()
    cfg = tmp_path / "fourier.toml"
    monkeypatch.setenv("FOURIER_HOME", str(home))
    monkeypatch.setenv("FOURIER_CONFIG", str(cfg))
    monkeypatch.setenv("FOURIER_CURATED_DIR", str(tmp_path / "out" / "FourierCurated"))
    monkeypatch.delenv("FOURIER_LIBRARY", raising=False)
    from fourier.cli import enrich as E
    monkeypatch.setattr(E, "clap_extra_missing", lambda: False)
    monkeypatch.setattr(E, "clap_model_missing", lambda: False)            # and its model
    places.reset()
    S._engine = S._SessionLocal = None
    yield tmp_path, lib, home, cfg
    S._engine = S._SessionLocal = None
    places.reset()


def _tree(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


# fourier.toml (beyond library and devices), and the one line each case says
CASES = {
    "none": ("", "No Sononym database: Fourier looked for {lib}/sononym.db."),
    "not Sononym's": ('sononym_db = "{tmp}/notes.db"\n',
                      "The Sononym database {tmp}/notes.db can't be read as Sononym's database"),
    "not there": ('sononym_db = "{tmp}/Gone/sononym.db"\n', "The Sononym database {tmp}/Gone/sononym.db isn't there."),
    "ableton only": ('providers = ["ableton"]\n', "providers must include sononym"),
}


@pytest.mark.acceptance("A19")
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("args", [["tools", "scan"], ["build"], ["build", "--all"], ["doctor"]])
def test_without_a_readable_sononym_database_nothing_is_written(setup, case, args):
    tmp, lib, home, cfg = setup
    extra, said = CASES[case]
    (tmp / "notes.db").write_bytes(b"SQLite format 3\x00 but not really")
    if case == "ableton only":
        write_sononym_db(lib / "sononym.db", lib, ["Acme/Kicks/Kick 01.wav"])
    cfg.write_text(f'library = ["{lib}"]\ndevices = ["digitakt_2"]\n' + extra.format(tmp=tmp, lib=lib))
    before = (_tree(lib), _tree(home))
    r = CliRunner().invoke(main_cli(), ["--db", str(home / "library.db"), *args])
    assert r.exit_code != 0, r.output
    lines = [ln for ln in r.output.splitlines() if said.format(tmp=tmp, lib=lib) in ln]
    assert len(lines) == 1, r.output                     # one line, said once
    assert case == "ableton only" or "sononym_db" in lines[0]
    if args == ["doctor"]:
        assert lines[0].startswith(("FAIL  Sononym:", "FAIL  providers:")), r.output
    else:
        assert r.output.strip().splitlines()[-1] == lines[0], r.output   # the build stops there
        assert "Traceback" not in r.output and "Scan the library" not in r.output
    assert (_tree(lib), _tree(home)) == before                           # nothing written
    assert not (tmp / "out").exists()


def test_with_sononym_the_line_is_ok_and_names_the_database(setup):
    tmp, lib, home, cfg = setup
    write_sononym_db(lib / "sononym.db", lib, ["Acme/Kicks/Kick 01.wav"])
    cfg.write_text(f'library = ["{lib}"]\ndevices = ["digitakt_2"]\n')
    r = CliRunner().invoke(main_cli(), ["doctor"])
    assert f"OK    Sononym: {lib / 'sononym.db'}" in r.output, r.output
    r = CliRunner().invoke(main_cli(), ["--db", str(home / "library.db"), "tools", "scan"])
    assert r.exit_code == 0 and "Sync complete: 1 new" in r.output, r.output


def main_cli():
    from fourier.cli import main
    return main


@pytest.mark.parametrize("args", [["tools", "scan"], ["build"]])
def test_a_sononym_database_of_another_library_stops_the_scan(setup, args):
    """Another machine's database (or a library that moved): none of its assets is a file
    under the library, so the scan stops with one line before it imports nothing."""
    tmp, lib, home, cfg = setup
    other = tmp / "Elsewhere"
    other.mkdir()
    db = write_sononym_db(other / "sononym.db", other, ["Zorbl/Pads/Pad 01.wav", "Zorbl/Pads/Pad 02.wav"])
    cfg.write_text(f'library = ["{lib}"]\ndevices = ["digitakt_2"]\nsononym_db = "{db}"\n')
    r = CliRunner().invoke(main_cli(), ["--db", str(home / "library.db"), *args])
    assert r.exit_code == 2, r.output
    out = " ".join(r.output.split())
    assert f"Sononym's database {db} has 2 assets and none of them is under {lib}." in out, r.output
    assert "Check library in fourier.toml, and the library location in Sononym" in out
    assert "Traceback" not in r.output and "Sync complete" not in r.output
    assert not (tmp / "out").exists()


def test_a_file_marked_missing_that_is_back_is_unmarked_by_the_next_scan(setup):
    from sqlalchemy import text

    from fourier.db.models import MissingFile, Sample
    from fourier.ingest import importer
    tmp, lib, home, cfg = setup
    write_sononym_db(lib / "sononym.db", lib, ["Acme/Kicks/Kick 01.wav"])
    cfg.write_text(f'library = ["{lib}"]\ndevices = ["digitakt_2"]\n')
    run = ["--db", str(home / "library.db"), "tools", "scan"]
    assert CliRunner().invoke(main_cli(), run).exit_code == 0
    kick = str(lib / "Acme" / "Kicks" / "Kick 01.wav")
    gone, bad, old = (str(lib / n) for n in ("Gone.wav", "Bad.wav", "Old.wav"))
    with S.session_scope() as s:            # an older walk missed it; and three rows that stay
        s.add_all([Sample(id=i, path=p, filename=p.rsplit("/", 1)[1])
                   for i, p in ((2, gone), (3, bad), (4, old))])
        s.add_all([MissingFile(sample_id=1, path=kick), MissingFile(sample_id=2, path=gone),
                   MissingFile(sample_id=3, path=bad),
                   MissingFile(sample_id=4, path=old, moved_to=str(lib / "Moved.wav"))])
    for n in ("Bad.wav", "Old.wav"):
        (lib / n).write_bytes(b"not audio")
    with S.session_scope() as s:
        importer.leave_out_unreadable(s, [(3, bad)], "can't be read")
    r = CliRunner().invoke(main_cli(), run)
    assert r.exit_code == 0 and "1 file(s) marked missing are back" in r.output, r.output
    with S.session_scope() as s:
        left = sorted(i for (i,) in s.execute(text("SELECT sample_id FROM missing_files")))
    assert left == [2, 3, 4]            # gone, unreadable, moved
