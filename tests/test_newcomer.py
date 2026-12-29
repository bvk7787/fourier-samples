"""What someone new to a terminal does: edits fourier.toml in TextEdit (smart quotes on), and wants a
folder shown in Finder rather than a path to find."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from fourier.cli import main


def _esc(p) -> str:
    """How macOS Terminal pastes a folder dragged into it."""
    s = str(p)
    for ch in " ()&'":
        s = s.replace(ch, "\\" + ch)
    return s + " "


def _wav(path):
    import numpy as np
    import soundfile as sf
    sf.write(str(path), np.zeros(4800, dtype="float32"), 48000)


def test_a_config_typed_with_smart_quotes_still_loads(tmp_path):
    from fourier import layers
    p = tmp_path / "fourier.toml"
    p.write_text('vendors = “auto”\nsources = { favor = [“bombo”] }\n')
    doc = layers._read(p)
    assert doc["vendors"] == "auto" and doc["sources"] == {"favor": ["bombo"]}


def test_a_broken_config_names_config_edit(tmp_path):
    from fourier import layers
    from fourier.settings import ConfigError
    p = tmp_path / "fourier.toml"
    p.write_text("vendors = auto\n")
    with pytest.raises(ConfigError, match=r'line 1 \(vendors = auto\): a value that needs quotes'):
        layers._read(p)
    p.write_text('sources = { favor = ["bombo" }\n')
    with pytest.raises(ConfigError, match=r"line 1 .*isn't closed"):
        layers._read(p)


def _recording_editor(tmp_path) -> tuple[str, Path]:
    log = tmp_path / "edited.txt"
    script = tmp_path / "ed.py"
    script.write_text(f"import sys; open({str(log)!r}, 'w').write(sys.argv[1])\n")
    return f"{sys.executable} {script}", log


def test_config_edit_opens_the_file_even_when_it_doesnt_load(tmp_path, monkeypatch):
    cfg = tmp_path / "fourier.toml"
    cfg.write_text("vendors = auto\n")                         # not valid TOML
    monkeypatch.setenv("FOURIER_CONFIG", str(cfg))
    editor, log = _recording_editor(tmp_path)
    monkeypatch.setenv("EDITOR", editor)
    r = CliRunner().invoke(main, ["config", "edit"])
    assert r.exit_code == 0, r.output
    assert log.read_text() == str(cfg)
    assert "doesn't load as it is" in r.output
    r = CliRunner().invoke(main, ["config", "show"])            # show still says what's wrong
    assert r.exit_code == 2 and "fourier config edit" in r.output


def test_config_edit_without_a_config_points_at_the_readme(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    r = CliRunner().invoke(main, ["config", "edit"])
    assert r.exit_code == 1 and "the README shows one" in " ".join(r.output.split())


def test_open_shows_the_folder_or_says_what_makes_it(tmp_path, monkeypatch):
    master = tmp_path / "Curated"
    monkeypatch.setenv("FOURIER_CURATED_DIR", str(master))
    opened = []
    monkeypatch.setattr("fourier.platforms.open_path", lambda p, text=False: opened.append(str(p)) or ["open"])
    r = CliRunner().invoke(main, ["open"])
    assert r.exit_code == 1 and "fourier build" in r.output and not opened
    master.mkdir()
    r = CliRunner().invoke(main, ["open"])
    assert r.exit_code == 0 and opened == [str(master)]
    r = CliRunner().invoke(main, ["open", "renders", "digitakt_2", "--print"])
    assert r.output.strip() == str(tmp_path / "FourierRenders" / "digitakt_2")
    r = CliRunner().invoke(main, ["open", "master", "digitakt_2"])
    assert r.exit_code == 2


def test_open_platforms(monkeypatch, tmp_path):
    from fourier import platforms
    ran = []
    monkeypatch.setattr(platforms.subprocess, "run", lambda cmd, **k: ran.append(cmd))
    monkeypatch.setattr(platforms.sys, "platform", "darwin")
    assert platforms.open_path(tmp_path) == ["open", str(tmp_path)]
    assert platforms.open_path(tmp_path / "f.toml", text=True)[:2] == ["open", "-t"]
    monkeypatch.setattr(platforms.sys, "platform", "linux")
    monkeypatch.setattr(platforms.shutil, "which", lambda name: None)
    assert platforms.open_path(tmp_path) is None


def test_every_setting_has_plain_help():
    from fourier.knobs import KNOBS, PLAIN_HELP
    assert set(PLAIN_HELP) == set(KNOBS)
    for name, (plain, example) in PLAIN_HELP.items():
        assert example.startswith(name + " = ") and "_" not in plain.replace("00_", ""), name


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
