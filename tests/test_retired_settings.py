"""Retired settings (fourier/layers.py RETIRED): a config that still sets one loads, with one
warning, and resolves to what it would without the line, so the build is the same. A former
setting that's a constant now (layers.CONSTANTS) is an error instead."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from fourier import layers
from fourier.settings import ConfigError

ROOT = Path(__file__).resolve().parents[1]
BASE = 'vendors = "first-folder"\n'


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


@pytest.mark.parametrize("same, other, name", [('"canonical"', '"keep"', "NAMES"),
                                               ("true", "false", "SETS_ON"),
                                               ("true", "false", "TEMPO_FOLDING"),
                                               ("{}", '{ KICKS = ["bd"] }', "PATH_WORDS")])
def test_a_removed_switch_warns_at_what_builds_use_and_stops_otherwise(cfg, same, other, name):
    """Constants whose code is gone (the names, sets, fold and words knobs' switches): what
    builds use warns and builds the same; anything else stops."""
    without = _resolve(cfg, BASE)
    got = _resolve(cfg, BASE + f"[advanced]\n{name} = {same}\n")
    assert got.values == without.values and [w for w in got.warnings if name in w]
    with pytest.raises(ConfigError, match=f"`{name} = .*` in .*now; delete the line"):
        _resolve(cfg, BASE + f"[advanced]\n{name} = {other}\n")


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


# Former settings that are constants now (layers.CONSTANTS): setting one is an error, since
# the build would ignore it.

def _constant_line(name, where):
    fix = "leave it out" if where == "--set" else "delete the line"
    return f"`{name}` in {where} is no longer a setting (it's a constant in the code); {fix}"


@pytest.mark.parametrize("text, name, file", [
    ("[advanced]\nNEAR_DUP_COS = 0.97\n", "NEAR_DUP_COS", "fourier.toml"),
    ('[advanced]\n"curate.NEAR_DUP_COS" = 0.97\n', "NEAR_DUP_COS", "fourier.toml"),
    ('[advanced]\n"naming.NEAR_DUP_COS" = 0.97\n', "NEAR_DUP_COS", "fourier.toml"),
    ('[advanced]\nDEMO_PATH = "demo"\n', "DEMO_PATH", "fourier.toml"),
    ('overlay = "mine.yaml"\n', "EDGE_FADE_MS", "mine.yaml"),
])
def test_setting_a_constant_fails_with_one_line(cfg, text, name, file):
    (cfg / "mine.yaml").write_text("advanced:\n  EDGE_FADE_MS: 1.0\n")
    with pytest.raises(ConfigError) as e:
        _resolve(cfg, BASE + text)
    assert str(e.value) == _constant_line(name, str((cfg / file).resolve()))


def test_set_of_a_constant_fails_with_one_line(cfg):
    with pytest.raises(ConfigError) as e:
        _resolve(cfg, BASE, sets=("SLICE_MIN_HITS=0.2",))
    assert str(e.value) == _constant_line("SLICE_MIN_HITS", "--set")


def test_a_retired_name_warns_before_the_constant_check(cfg, monkeypatch):
    monkeypatch.setitem(layers.RETIRED, "NEAR_DUP_COS", layers.Retired("one style now"))
    got = _resolve(cfg, BASE + "[advanced]\nNEAR_DUP_COS = 0.97\n")
    assert got.values == _resolve(cfg, BASE).values
    assert got.warnings == [f"`NEAR_DUP_COS` in {cfg / 'fourier.toml'} no longer does anything: "
                            f"one style now; delete the line"]


def test_no_constant_is_a_setting_or_retired():
    """CONSTANTS names only values that are no longer settings, and none that is retired."""
    from fourier.knobs import KNOBS
    live = set(layers.defaults())
    assert not live & layers.CONSTANTS
    names = {k.rsplit(".", 1)[-1] for k in layers.CONSTANTS}
    assert not names & {k.rsplit(".", 1)[-1] for k in live}
    assert not names & (set(layers.RETIRED) | set(KNOBS))


def test_the_cli_stops_on_a_constant(tmp_path):
    (tmp_path / "fourier.toml").write_text(BASE)
    env = {k: v for k, v in os.environ.items() if not k.startswith("FOURIER_")}
    env.update(FOURIER_HOME=str(tmp_path / "home"), FOURIER_CONFIG=str(tmp_path / "fourier.toml"),
               PYTHONPATH=str(ROOT / "src"), COLUMNS="200")
    r = subprocess.run([sys.executable, "-m", "fourier.cli", "--set", "NEAR_DUP_COS=0.9", "config",
                        "show"], cwd=tmp_path, env=env, capture_output=True, text=True, check=False,
                       timeout=120)
    assert r.returncode == 2
    said = [ln for ln in r.stdout.splitlines() if "NEAR_DUP_COS" in ln]
    assert said == ["config: " + _constant_line("NEAR_DUP_COS", "--set")], r.stdout
    r = subprocess.run([sys.executable, "-m", "fourier.cli", "config", "explain", "NEAR_DUP_COS"],
                       cwd=tmp_path, env=env, capture_output=True, text=True, check=False, timeout=120)
    assert r.returncode == 2 and ("`NEAR_DUP_COS` is a constant in the code now; it's no longer a "
                                  "setting") in " ".join(r.stdout.split())


# Knobs that are gone (loudness, retune, stereo, names, sets, fold, words, scale, files): at
# the value builds always use, one warning and the same build; at any other, one line.

KNOB_DEFAULTS = [("loudness", '"standard"', '"gentle"'), ("retune", '"detect"', '"off"'),
                 ("stereo", '"fold-near-mono"', '"keep"'), ("names", '"canonical"', '"keep"'),
                 ("sets", '"on"', '"off"'), ("fold", '"auto"', '"off"'),
                 ("words", "{}", '{ KICKS = ["bombo"] }'), ("scale", '"library"', '"off"')]


@pytest.mark.parametrize("name, default, other", KNOB_DEFAULTS)
def test_a_retired_knob_at_its_default_warns_and_builds_the_same(cfg, name, default, other):
    without = _resolve(cfg, BASE)
    got = _resolve(cfg, BASE + f"{name} = {default}\n")
    assert got.values == without.values and got.hash == without.hash
    assert len(got.warnings) == 1 and got.warnings[0].startswith(
        f"`{name}` in {cfg / 'fourier.toml'} no longer does anything: builds always use ")
    (cfg / "mine.yaml").write_text(f"{name}: {default.replace(' = ', ': ')}\n")
    got = _resolve(cfg, BASE + 'overlay = "mine.yaml"\n')
    assert got.values == without.values and len(got.warnings) == 1


@pytest.mark.parametrize("name, default, other", KNOB_DEFAULTS + [("files", None, "3000")])
def test_a_retired_knob_at_another_value_fails_with_one_line(cfg, name, default, other):
    with pytest.raises(ConfigError) as e:
        _resolve(cfg, BASE + f"{name} = {other}\n")
    said = str(e.value)
    assert "\n" not in said and said.startswith(f"`{name} = ")
    assert f"the {name} setting is gone and builds always use " in said
    assert said.endswith("; delete the line")
    (cfg / "mine.yaml").write_text(f"{name}: {other.replace(' = ', ': ')}\n")
    with pytest.raises(ConfigError, match=f"the {name} setting is gone"):
        _resolve(cfg, BASE + 'overlay = "mine.yaml"\n')


def test_the_retired_knobs_are_the_ones_the_plan_names():
    from fourier.knobs import KNOBS
    knobs = {"loudness", "retune", "stereo", "names", "sets", "fold", "words", "scale", "files"}
    assert knobs <= set(layers.RETIRED) and not knobs & set(KNOBS)
    assert layers.RETIRED["files"].value is layers.NONE          # no count builds the same


def test_the_cli_explains_a_retired_knob(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FOURIER_")}
    env.update(FOURIER_HOME=str(tmp_path / "home"), FOURIER_CONFIG="none",
               PYTHONPATH=str(ROOT / "src"), COLUMNS="200")
    r = subprocess.run([sys.executable, "-m", "fourier.cli", "config", "explain", "loudness"],
                       cwd=tmp_path, env=env, capture_output=True, text=True, check=False, timeout=120)
    out = " ".join(r.stdout.split())
    assert r.returncode == 0 and 'loudness is retired: builds always use loudness = "standard"' in out, out
