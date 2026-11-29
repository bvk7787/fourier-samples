"""Retired settings (fourier/layers.py RETIRED): a config that still sets one loads, with one
warning, and resolves to what it would without the line, so the build is the same."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from fourier import layers
from fourier.settings import ConfigError

ROOT = Path(__file__).resolve().parents[1]
BASE = 'preset = "breaks-acid"\nvendors = "first-folder"\n'


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.delenv(layers.ENV_CONFIG, raising=False)
    monkeypatch.setattr(layers, "USER_CONFIG", tmp_path / "no-user-config.toml")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _resolve(tmp, text, **kw):
    (tmp / "fourier.toml").write_text(text)
    return layers.resolve(**kw)


@pytest.mark.parametrize("line, name", [("SOUND_TRAIN = false", "SOUND_TRAIN"),
                                        ("GRID_TOL = 0.1", "GRID_TOL"),
                                        ('"curate.GRID_TOL" = 0.1', "GRID_TOL")])
def test_a_retired_advanced_key_warns_and_builds_the_same(cfg, line, name):
    without = _resolve(cfg, BASE)
    got = _resolve(cfg, BASE + f"[advanced]\n{line}\n")
    assert got.values == without.values and got.hash == without.hash
    said = [w for w in got.warnings if name in w]
    assert said == [f"`{name}` in {cfg / 'fourier.toml'} no longer does anything: Fourier needs "
                    f"Sononym now; delete the line"]


def test_an_overlay_and_set_with_retired_keys_build_the_same(cfg):
    (cfg / "mine.yaml").write_text("advanced:\n  SOUND_MODEL_MIN: 0.5\n  CLAP_FALLBACK_MIN: 0.2\n")
    without = _resolve(cfg, BASE)
    got = _resolve(cfg, BASE + 'overlay = "mine.yaml"\n', sets=("SOUND_TRAIN_MIN_PACKS=3",))
    assert got.values == without.values
    assert [w.split(" no longer")[0] for w in got.warnings] == [
        f"`SOUND_MODEL_MIN` in {cfg / 'mine.yaml'}", f"`CLAP_FALLBACK_MIN` in {cfg / 'mine.yaml'}",
        "`SOUND_TRAIN_MIN_PACKS` in --set"]
    assert got.warnings[-1].endswith("; leave it out")


@pytest.mark.parametrize("value", ["true", "false"])
def test_describe_warns_once_and_builds_the_same(cfg, value):
    """The owner's config turns folder descriptions on: they only filled the manifest's
    `desc`, so DESCRIBE warns and is ignored at any value."""
    without = _resolve(cfg, BASE + 'devices = ["m8_tracker", "digitakt_2"]\n')
    got = _resolve(cfg, BASE + f'devices = ["m8_tracker", "digitakt_2"]\n[advanced]\nDESCRIBE = {value}\n')
    assert got.values == without.values and got.hash == without.hash
    assert got.warnings == [f"`DESCRIBE` in {cfg / 'fourier.toml'} no longer does anything: folder "
                            f"descriptions are gone; delete the line"]


def test_preparers_warns_once_and_builds_the_same(cfg):
    without = _resolve(cfg, BASE)
    got = _resolve(cfg, BASE + 'preparers = ["wavpack"]\n')
    assert got.values == without.values
    assert len(got.warnings) == 1 and got.warnings[0].startswith(
        f"`preparers` in {cfg / 'fourier.toml'} no longer does anything: preparer plug-ins are gone")


def test_an_unknown_key_still_fails(cfg):
    with pytest.raises(ConfigError, match="unknown tunable"):
        _resolve(cfg, BASE + "[advanced]\nSOUND_TRAINS = false\n")


def test_no_retired_name_is_a_live_setting():
    """A retired name that still had a tunable or a knob would hide it."""
    from fourier.knobs import KNOBS
    live = {k.rsplit(".", 1)[-1] for k in layers.defaults()} | set(KNOBS)
    assert not live & set(layers.RETIRED)


def test_a_retired_knob_and_a_pinned_value(cfg, monkeypatch):
    """The table also takes a knob key, and a setting whose value builds always use now: set
    to that value it warns, set to another it's an error."""
    monkeypatch.setitem(layers.RETIRED, "zorbl", layers.Retired("one style now", "on"))
    without = _resolve(cfg, BASE)
    got = _resolve(cfg, BASE + 'zorbl = "on"\n')
    assert got.values == without.values
    assert got.warnings == [f"`zorbl` in {cfg / 'fourier.toml'} no longer does anything: one style "
                            f"now; delete the line"]
    with pytest.raises(ConfigError, match="builds always use 'on' now"):
        _resolve(cfg, BASE + 'zorbl = "off"\n')


def test_the_cli_says_it_once_and_goes_on(tmp_path):
    (tmp_path / "fourier.toml").write_text(BASE + "[advanced]\nSOUND_TRAIN = false\nGRID_TOL = 0.1\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("FOURIER_")}
    env.update(FOURIER_HOME=str(tmp_path / "home"), FOURIER_CONFIG=str(tmp_path / "fourier.toml"),
               PYTHONPATH=str(ROOT / "src"), COLUMNS="200")
    r = subprocess.run([sys.executable, "-m", "fourier.cli", "config", "show"], cwd=tmp_path, env=env,
                       capture_output=True, text=True, check=False, timeout=120)
    assert r.returncode == 0, r.stderr + r.stdout
    out = " ".join(r.stdout.split())
    assert out.count("`SOUND_TRAIN` in") == 1 and out.count("`GRID_TOL` in") == 1
    assert "no longer does anything: Fourier needs Sononym now; delete the line" in out
    r = subprocess.run([sys.executable, "-m", "fourier.cli", "config", "explain", "SOUND_TRAIN"],
                       cwd=tmp_path, env=env, capture_output=True, text=True, check=False, timeout=120)
    assert r.returncode == 0 and "SOUND_TRAIN no longer does anything" in r.stdout, r.stdout
