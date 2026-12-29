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
    "curate_config.VENDOR_MAX_SHARE": 0.4,
    "curate_config.TEMPO_BANDS": (60, 75, 85),
    "curate_config.TEMPO_FOLD": (90.0, 180.0),
    "curate_config.CATEGORIES_OFF": {"KICKS", "SUB"},
    "curate_config.PERC_SOURCE_RE": re.compile("perc", re.IGNORECASE),
    "curate_config.BUDGETS": {"TOMS": 10},
    "curate_config.DRUM_MACHINES_EXTRA": [("909", r"909")],
    "sets.KIT_ACOUSTIC_PACKS": re.compile("(?!)", re.IGNORECASE),
}


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.delenv(layers.ENV_CONFIG, raising=False)
    monkeypatch.setattr(layers, "USER_CONFIG", tmp_path / "no-user-config.toml")   # not the real one
    monkeypatch.chdir(tmp_path)
    overlays = tmp_path / "overlays"
    overlays.mkdir()
    (overlays / "mine.yaml").write_text("advanced:\n  VENDOR_MAX_SHARE: 0.2\n  CATEGORIES_OFF: [KICKS]\n"
                                        "  TEMPO_BANDS: [70]\n")
    return tmp_path


def _write(tmp, text):
    p = tmp / "fourier.toml"
    p.write_text(text)
    return p


def test_no_config_resolves_nothing(cfg):
    r = layers.resolve(known=KNOWN)
    assert r.values == {} and r.files == []


def test_precedence_default_overlay_config(cfg):
    _write(cfg, 'overlay = "overlays/mine.yaml"\n[advanced]\nCATEGORIES_OFF = ["SUB"]\n')
    r = layers.resolve(known=KNOWN)
    assert r.values["curate_config.VENDOR_MAX_SHARE"] == 0.2       # overlay over the default
    assert r.sources["curate_config.VENDOR_MAX_SHARE"] == "overlay:mine"
    assert r.values["curate_config.TEMPO_BANDS"] == (70,)          # a tuple, as the default
    assert r.values["curate_config.CATEGORIES_OFF"] == {"SUB"}     # fourier.toml over overlay, a set
    assert r.sources["curate_config.CATEGORIES_OFF"] == "config:fourier.toml"
    assert [Path(f).name for f in r.files] == ["mine.yaml", "fourier.toml"]


def test_conversions_follow_the_default(cfg):
    _write(cfg, '[advanced]\nPERC_SOURCE_RE = "(?:perc|foley)"\n"curate_config.TEMPO_FOLD" = [85, 170]\n'
                'BUDGETS = {TOMS = 20}\nDRUM_MACHINES_EXTRA = [["808", "808"]]\n')
    v = layers.resolve(known=KNOWN).values
    assert v["curate_config.PERC_SOURCE_RE"].pattern == "(?:perc|foley)"
    assert v["curate_config.PERC_SOURCE_RE"].flags & re.IGNORECASE            # the default's flags kept
    assert v["curate_config.TEMPO_FOLD"] == (85.0, 170.0)                    # a module-qualified key
    assert v["curate_config.BUDGETS"] == {"TOMS": 20}
    assert v["curate_config.DRUM_MACHINES_EXTRA"] == [("808", "808")]


@pytest.mark.parametrize("text, message", [
    ("[advanced]\nLOOP_LIMIT = 3.0\n", "isn't a setting"),
    ("[advanced]\nNOTE_LEAD_CATS = []\n", "isn't a setting"),
    ("[advanced]\nVENDOR_MAX_SHARE = \"hot\"\n", "expected a float"),
    ("[advanced]\nPERC_SOURCE_RE = \"(\"\n", "bad regex"),
    ('overlay = "nope.yaml"\n', "no such file"),
    ("overlay = 3\n", "give a path in quotes"),
    ("overlay = [1\n", "fourier.toml"),
])
def test_bad_configs_fail_loudly(cfg, text, message):
    _write(cfg, text)
    with pytest.raises(ConfigError, match=re.escape(message)):
        layers.resolve(known=KNOWN)


def test_a_config_sets_only_what_it_says(cfg, monkeypatch):
    _write(cfg, "[advanced]\nVENDOR_MAX_SHARE = 0.25\n")
    r = layers.resolve()
    assert r.values == {"curate_config.VENDOR_MAX_SHARE": 0.25}   # the code's defaults, and this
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
    r = layers.Resolved(values={"curate_config.VENDOR_MAX_SHARE": 0.2})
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
    (tmp_path / "mine.yaml").write_text("advanced:\n  VENDOR_MAX_SHARE: 0.25\n")
    (tmp_path / "fourier.toml").write_text('overlay = "mine.yaml"\n[advanced]\nKIT_ACOUSTIC_PACKS = "zorbl"\n')
    r = _cli(["config", "show"], tmp_path)
    assert r.returncode == 0, r.stderr + r.stdout
    assert "VENDOR_MAX_SHARE" in r.stdout and "overlay:mine" in r.stdout
    assert "KIT_ACOUSTIC_PACKS" in r.stdout and "your fourier.toml" in r.stdout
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
        "def f(_):\n    from fourier.packs import sets\n    return sets.KIT_ACOUSTIC_PACKS.pattern\n"
        "if __name__ == '__main__':\n"
        "    with mp.get_context('spawn').Pool(1) as p:\n"
        "        print(cc.VENDOR_MAX_SHARE, p.map(f, [0])[0])\n")
    env = {k: v for k, v in os.environ.items() if k != "FOURIER_CONFIG"}
    env["FOURIER_RESOLVED_CONFIG"] = str(resolved[0])
    out = subprocess.run([sys.executable, str(probe), str(ROOT / "src")], env=env,
                         capture_output=True, text=True, check=False, timeout=120)
    assert out.stdout.split() == ["0.25", "zorbl"], out.stderr


def test_cli_bad_config_exits_2(tmp_path):
    (tmp_path / "fourier.toml").write_text("[advanced]\nNOT_A_SETTING = 1\n")
    r = _cli(["config", "show"], tmp_path)
    assert r.returncode == 2 and "isn't a setting" in r.stdout
    r = _cli(["--set", "VENDOR_MAX_SHARE=0.3", "config", "show"], tmp_path)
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
    _write(cfg, "[advanced]\nPIANO_PACK = 'acme'\n")
    with pytest.raises(ConfigError, match=r"isn't a setting \(`fourier config explain` lists them\); "
                                          r"did you mean PIANO_PACKS\?$"):
        layers.resolve()


def test_a_constant_that_shares_a_settings_words_gets_no_hint(cfg):
    """TOPS_TEMPO_BANDS is close to TEMPO_BANDS by its letters, but it's no typo of it."""
    f = _write(cfg, "[advanced]\nTOPS_TEMPO_BANDS = [60, 75]\n")
    with pytest.raises(ConfigError) as e:
        layers.resolve()
    assert str(e.value) == f"`TOPS_TEMPO_BANDS` in {f} isn't a setting (`fourier config explain` lists them)"


def test_cli_without_config_changes_nothing(tmp_path):
    r = _cli(["config", "show"], tmp_path, {"FOURIER_CONFIG": "none"})
    assert r.returncode == 0 and "the code defaults" in r.stdout
    assert not (tmp_path / "home" / "run").exists()


def test_config_show_lists_your_settings_and_counts_the_rest(tmp_path):
    """By default config show lists the advanced settings your own files set; the raw values
    a knob stands for are counted, and --all lists them."""
    (tmp_path / "fourier.toml").write_text('tempo = "70-170"\n[advanced]\nVENDOR_MAX_SHARE = 0.25\n')
    r = _cli(["config", "show"], tmp_path, {"COLUMNS": "200"})
    assert r.returncode == 0, r.stderr + r.stdout
    out = " ".join(r.stdout.split())
    assert "tempo = 70-170 (your fourier.toml)" in out
    assert "VENDOR_MAX_SHARE = 0.25 (your fourier.toml; the sources knob)" in out
    assert "BUDGETS" not in out and "TEMPO_BANDS" not in out
    assert "more that the knobs above set (--all lists them)" in out
    r = _cli(["config", "show", "--all"], tmp_path, {"COLUMNS": "200"})
    out = " ".join(r.stdout.split())
    assert "curate_config.BUDGETS = {" in out and "DRUMLOOP_STYLE_EXCLUDE" not in out     # a constant
    assert "curate_config.TEMPO_BANDS = [60, 70, 75" in out
    assert "(your fourier.toml (tempo); the tempo knob" in out
    assert "curate_config.PIANO_PACKS = (?!) (default; a library rule)" in out
