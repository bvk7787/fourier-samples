"""Config layers (fourier/layers.py): precedence, conversion, and the CLI hand-off."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from fourier import layers
from fourier.settings import ConfigError
from childproc import run_child

ROOT = Path(__file__).resolve().parents[1]
KNOWN = {
    "curate_config.SLOW_LOOP_SHARE": 0.4,
    "curate_config.INSTRUMENT_NAMED_EXTRA": (60, 75, 85),
    "curate_config.CLASSIC_BREAK_TEMPOS": (90.0, 180.0),
    "curate_config.NAME_BOILERPLATE": {"KICKS", "SUB"},
    "curate_config.CLASSIC_BREAK_RE": re.compile("perc", re.IGNORECASE),
    "curate_config.BUDGETS": {"TOMS": 10},
    "curate_config.DRUM_MACHINES_EXTRA": [("909", r"909")],
    "packtable.PACKS": [],
}


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.delenv(layers.ENV_CONFIG, raising=False)
    monkeypatch.setattr(layers, "USER_CONFIG", tmp_path / "no-user-config.toml")   # not the real one
    monkeypatch.chdir(tmp_path)
    overlays = tmp_path / "overlays"
    overlays.mkdir()
    (overlays / "mine.yaml").write_text("advanced:\n  SLOW_LOOP_SHARE: 0.2\n  NAME_BOILERPLATE: [KICKS]\n"
                                        "  INSTRUMENT_NAMED_EXTRA: [70]\n")
    return tmp_path


def _write(tmp, text):
    p = tmp / "fourier.toml"
    p.write_text(text)
    return p


def test_no_config_resolves_nothing(cfg):
    r = layers.resolve(known=KNOWN)
    assert r.values == {} and r.files == []


def test_precedence_default_overlay_config(cfg):
    _write(cfg, 'overlay = "overlays/mine.yaml"\n[advanced]\nNAME_BOILERPLATE = ["SUB"]\n')
    r = layers.resolve(known=KNOWN)
    assert r.values["curate_config.SLOW_LOOP_SHARE"] == 0.2       # overlay over the default
    assert r.sources["curate_config.SLOW_LOOP_SHARE"] == "overlay:mine"
    assert r.values["curate_config.INSTRUMENT_NAMED_EXTRA"] == (70,)          # a tuple, as the default
    assert r.values["curate_config.NAME_BOILERPLATE"] == {"SUB"}     # fourier.toml over overlay, a set
    assert r.sources["curate_config.NAME_BOILERPLATE"] == "config:fourier.toml"
    assert [Path(f).name for f in r.files] == ["mine.yaml", "fourier.toml"]


def test_conversions_follow_the_default(cfg):
    _write(cfg, '[advanced]\nCLASSIC_BREAK_RE = "(?:perc|foley)"\n"curate_config.CLASSIC_BREAK_TEMPOS" = [85, 170]\n'
                'BUDGETS = {TOMS = 20}\nDRUM_MACHINES_EXTRA = [["808", "808"]]\n')
    v = layers.resolve(known=KNOWN).values
    assert v["curate_config.CLASSIC_BREAK_RE"].pattern == "(?:perc|foley)"
    assert v["curate_config.CLASSIC_BREAK_RE"].flags & re.IGNORECASE            # the default's flags kept
    assert v["curate_config.CLASSIC_BREAK_TEMPOS"] == (85.0, 170.0)                    # a module-qualified key
    assert v["curate_config.BUDGETS"] == {"TOMS": 20}
    assert v["curate_config.DRUM_MACHINES_EXTRA"] == [("808", "808")]


@pytest.mark.parametrize("text, message", [
    ("[advanced]\nLOOP_LIMIT = 3.0\n", "isn't a setting"),
    ("[advanced]\nNOTE_LEAD_CATS = []\n", "isn't a setting"),
    ("[advanced]\nSLOW_LOOP_SHARE = \"hot\"\n", "expected a float"),
    ("[advanced]\nCLASSIC_BREAK_RE = \"(\"\n", "bad regex"),
    ('overlay = "nope.yaml"\n', "no such file"),
    ("overlay = 3\n", "give a path in quotes"),
    ("overlay = [1\n", "fourier.toml"),
])
def test_bad_configs_fail_loudly(cfg, text, message):
    _write(cfg, text)
    with pytest.raises(ConfigError, match=re.escape(message)):
        layers.resolve(known=KNOWN)


def test_a_config_sets_only_what_it_says(cfg, monkeypatch):
    _write(cfg, "[advanced]\nSLOW_LOOP_SHARE = 0.25\n")
    r = layers.resolve()
    assert r.values == {"curate_config.SLOW_LOOP_SHARE": 0.25}   # the code's defaults, and this
    monkeypatch.setenv(layers.ENV_CONFIG, "none")
    r = layers.resolve()                       # no config at all: the code's defaults untouched
    assert r.values == {} and r.files == []


def test_config_lookup_order(cfg, monkeypatch, tmp_path):
    assert layers.find_config() is None
    local = _write(cfg, "")
    assert layers.find_config() == Path.cwd() / "fourier.toml"
    other = tmp_path / "other.toml"
    other.write_text("")
    monkeypatch.setenv(layers.ENV_CONFIG, str(other))
    assert layers.find_config() == other
    assert layers.find_config(str(local)) == local                  # --config wins
    monkeypatch.setenv(layers.ENV_CONFIG, "none")
    assert layers.find_config() is None


def test_write_names_the_file_by_hash(cfg):
    r = layers.Resolved(values={"curate_config.SLOW_LOOP_SHARE": 0.2})
    p = layers.write(r, cfg / "run")
    assert p.name == f"resolved-{r.hash}.json" and json.loads(p.read_text())["version"] == 1


def _cli(args, cwd, extra_env=None):
    env = {k: v for k, v in os.environ.items() if k not in ("FOURIER_RESOLVED_CONFIG", "FOURIER_CONFIG")}
    (cwd / "home").mkdir(exist_ok=True)
    env.update(FOURIER_HOME=str(cwd / "home"), PYTHONPATH=str(ROOT / "src"),
               HOME=str(cwd), **(extra_env or {}))            # HOME: not the real ~/.config/fourier
    return run_child([sys.executable, "-m", "fourier.cli", "--db", str(cwd / "home" / "t.db"), *args],
                     cwd=cwd, env=env)


def test_cli_resolves_once_and_workers_see_it(tmp_path):
    """The overlay and fourier.toml reach this process's modules and a spawned worker,
    through the env var."""
    (tmp_path / "mine.yaml").write_text("packs: [{folder: Zorbl, names: each, why: a test, agreed: 2000-01-01}]\nadvanced:\n  SLOW_LOOP_SHARE: 0.25\n")
    (tmp_path / "fourier.toml").write_text('overlay = "mine.yaml"\n[advanced]\nWAVE_PATH_WORDS = ["zorbl"]\n')
    r = _cli(["config", "show"], tmp_path)
    assert r.returncode == 0, r.stderr + r.stdout
    assert "SLOW_LOOP_SHARE" in r.stdout and "overlay:mine" in r.stdout
    assert "packs: 1 row" in r.stdout and "Zorbl, names: each" in r.stdout
    assert "WAVE_PATH_WORDS" in r.stdout and "your fourier.toml" in r.stdout
    assert not (tmp_path / "home" / "run").exists()      # config only reads: nothing left behind
    r = _cli(["devices", "list"], tmp_path)
    assert r.returncode == 0, r.stderr + r.stdout
    resolved = sorted((tmp_path / "home" / "run").glob("resolved-*.json"))
    assert len(resolved) == 1
    probe = tmp_path / "probe.py"          # spawn workers need a real file for __main__
    probe.write_text(
        "import sys, multiprocessing as mp\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from fourier.packs import curate_config as cc\n"
        "def f(_):\n    from fourier.packs import packtable\n    return packtable.says('Zorbl/a.wav', 'names')\n"
        "if __name__ == '__main__':\n"
        "    with mp.get_context('spawn').Pool(1) as p:\n"
        "        print(cc.SLOW_LOOP_SHARE, p.map(f, [0])[0])\n")
    env = {k: v for k, v in os.environ.items() if k != "FOURIER_CONFIG"}
    env["FOURIER_RESOLVED_CONFIG"] = str(resolved[0])
    out = subprocess.run([sys.executable, str(probe), str(ROOT / "src")], env=env,
                         capture_output=True, text=True, check=False, timeout=120)
    assert out.stdout.split() == ["0.25", "each"], out.stderr


def test_cli_bad_config_exits_2(tmp_path):
    (tmp_path / "fourier.toml").write_text("[advanced]\nNOT_A_SETTING = 1\n")
    r = _cli(["config", "show"], tmp_path)
    assert r.returncode == 2 and "isn't a setting" in r.stdout
    r = _cli(["--set", "SLOW_LOOP_SHARE=0.3", "config", "show"], tmp_path)
    assert r.returncode == 2 and "No such option" in r.stderr and "--set" in r.stderr


@pytest.mark.parametrize("where", ["fourier.toml", "overlay"])
def test_a_name_that_isnt_a_setting_stops_with_one_line(cfg, where):
    """A constant, a typo or a former setting, in [advanced] or an overlay's advanced:."""
    if where == "overlay":
        (cfg / "mine.yaml").write_text("advanced:\n  NEAR_DUP_COS: 0.9\n")
        _write(cfg, 'overlay = "mine.yaml"\n')
        f = (cfg / "mine.yaml").resolve()
    else:
        f = _write(cfg, "[advanced]\nNEAR_DUP_COS = 0.9\n")
    with pytest.raises(ConfigError) as e:
        layers.resolve()
    assert str(e.value) == f"`NEAR_DUP_COS` in {f} isn't a setting (`fourier config explain` lists them)"
    _write(cfg, "[advanced]\nNAME_BOILERPLAT = 'acme'\n")
    with pytest.raises(ConfigError, match=r"isn't a setting \(`fourier config explain` lists them\); "
                                          r"did you mean NAME_BOILERPLATE\?$"):
        layers.resolve()


def test_a_constant_that_shares_a_settings_words_gets_no_hint(cfg):
    """TOPS_TEMPO_BANDS is close to no setting but by its letters, but it's no typo of it."""
    f = _write(cfg, "[advanced]\nTOPS_TEMPO_BANDS = [60, 75]\n")
    with pytest.raises(ConfigError) as e:
        layers.resolve()
    assert str(e.value) == f"`TOPS_TEMPO_BANDS` in {f} isn't a setting (`fourier config explain` lists them)"


def test_cli_without_config_changes_nothing(tmp_path):
    r = _cli(["config", "show"], tmp_path, {"FOURIER_CONFIG": "none"})
    assert r.returncode == 0 and "the code defaults" in r.stdout
    assert not (tmp_path / "home" / "run").exists()


def test_config_show_lists_your_settings(tmp_path):
    """By default config show lists the library rules your own files set; --all, every one."""
    (tmp_path / "fourier.toml").write_text('devices = ["m8_tracker"]\n[advanced]\nSLOW_LOOP_SHARE = 0.25\n')
    out = " ".join(_cli(["config", "show"], tmp_path, {"COLUMNS": "200"}).stdout.split())
    assert "devices = [m8_tracker] (your fourier.toml)" in out
    assert "SLOW_LOOP_SHARE = 0.25 (your fourier.toml; a library rule)" in out and "BUDGETS" not in out
    out = " ".join(_cli(["config", "show", "--all"], tmp_path, {"COLUMNS": "200"}).stdout.split())
    assert "curate_config.BUDGETS = {" in out and "DRUMLOOP_STYLE_EXCLUDE" not in out     # a constant
    assert "curate_config.WAVE_PATH_WORDS = [] (default; a library rule)" in out
