"""Settings (fourier/settings.py): SETTABLE is what the modules define, overrides apply
everywhere."""
import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from fourier import settings
from fourier.settings import SETTABLE, ConfigError, decode, encode, write_resolved

ROOT = Path(__file__).resolve().parents[1]


def test_settable_is_what_the_modules_wrap():
    """Every SETTABLE key is defined with _setting() in its module, and nothing else is: a
    _setting() name missing from SETTABLE fails at import."""
    wrapped = set()
    for m in settings.TUNABLE_MODULES:
        src = (ROOT / "src" / "fourier" / "packs" / f"{m}.py").read_text()
        wrapped |= {f"{m}.{n}" for n in re.findall(r'_setting\("([A-Z0-9_]+)"', src)}
        importlib.import_module(f"fourier.packs.{m}")
    assert wrapped == set(SETTABLE)
    with pytest.raises(KeyError, match="SETTABLE"):
        settings.for_module("curate_config")("NEAR_DUP_COS", 0.9, "a constant")


def test_every_setting_says_what_it_does():
    """Each SETTABLE key has its one line for `fourier config explain` (_setting()'s last
    argument): a plain sentence, short enough to read at a glance."""
    for key in sorted(SETTABLE):
        line = settings.about(key)
        assert line and line[0].isupper() and line.endswith(".") and len(line) <= 200, (key, line)
        assert "\u2014" not in line, key                 # no em dashes
    assert set(settings.ABOUT) == set(SETTABLE)


@pytest.mark.parametrize("v", [
    3.0, 16, None, True, "x", [1, "a"], (1, 2, 4), {"a", "b"}, frozenset({"z"}),
    {"kick": -9.0, 3: [1, 2]}, re.compile(r"(?<![a-z])amen", re.IGNORECASE),
    [(re.compile("909"), "909")], {"CAT": {"phrases": ("a",), "noise": r"\bhat\b"}},
])
def test_encoding_round_trips(v):
    d = decode(json.loads(json.dumps(encode(v))))
    assert type(d) is type(v) and encode(d) == encode(v)


def test_hash_is_stable_and_order_free():
    a = {"curate_config.X": {"b", "a"}, "sets.Y": 1.0}
    b = {"sets.Y": 1.0, "curate_config.X": {"a", "b"}}
    assert settings.config_hash(a) == settings.config_hash(b)
    assert settings.config_hash(a) != settings.config_hash({**a, "sets.Y": 2.0})


_PROBE = r"""
import json, re, sys
sys.path.insert(0, sys.argv[1])
from fourier import settings
from fourier.packs import curate_config as cc, naming, sets, audiocache
from fourier.packs.curate import category, gate, sticky
settings.load_all_and_check()
print(json.dumps(dict(
    vendor_max=[cc.VENDOR_MAX_SHARE, type(cc.VENDOR_MAX_SHARE).__name__, gate.VENDOR_MAX_SHARE],
    machines=list(next(reversed(cc.DRUM_MACHINES))),
    pattern_default=gate._cap_instrument_packs.__defaults__[0].pattern,
    acoustic=sets.KIT_ACOUSTIC_PACKS.pattern, stem_max=sticky.STEM_MAX,
    perc_source=[cc.PERC_SOURCE_RE.pattern, bool(cc.PERC_SOURCE_RE.flags & re.I)],
    fp=audiocache.dsp_fingerprint(), th=settings.tunables_hash(),
    meta=category._build_meta()["overrides"],
)))
"""


def _probe(tmp_path, values):
    env = {k: v for k, v in os.environ.items() if k != settings.ENV}
    if values is not None:
        path = tmp_path / "resolved.json"
        write_resolved(path, values)
        env[settings.ENV] = str(path)
    r = subprocess.run([sys.executable, "-c", _PROBE, str(ROOT / "src")], env=env,
                       capture_output=True, text=True, check=False)
    return r


def test_overrides_reach_derived_values_defaults_and_other_modules(tmp_path):
    base = json.loads(_probe(tmp_path, None).stdout)
    r = _probe(tmp_path, {
        "curate_config.VENDOR_MAX_SHARE": 1,                    # an int for a float default
        "curate_config.DRUM_MACHINES_EXTRA": [("zorbl", "zorbl ?drum")],
        "curate_config.INSTRUMENT_PACKS": re.compile("qzv strings", re.IGNORECASE),
        "sets.KIT_ACOUSTIC_PACKS": re.compile("zorbl", re.IGNORECASE),
        "curate_config.STEM_MAX": 30,
        "curate_config.PERC_SOURCE_RE": re.compile("/perc-only/", re.IGNORECASE),
    })
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["vendor_max"] == [1.0, "float", 1.0]              # coerced; curate's import follows
    assert got["machines"] == ["zorbl", "zorbl ?drum"]           # derived from the override
    assert got["pattern_default"] == "qzv strings"               # default argument bound at def time
    assert got["acoustic"] == "zorbl" and got["stem_max"] == 30
    assert got["perc_source"] == ["/perc-only/", True]
    assert got["fp"] == base["fp"]                               # no setting changes processed audio


@pytest.mark.parametrize("values, message", [
    ({"curate_config.VENDOR_MAX_SHARE": "loud"}, "expected a float"),
    ({"curate_config.PERC_SOURCE_RE": "perc"}, "expected a Pattern"),
    ({"curate_config.VENDOR_MAX_SHAREE": 3.0}, "not settings"),
    ({"curate_config.LOOP_LIMIT_DB": 3.0}, "not settings"),                  # a constant
    ({"curate_config.ABLETON_TAGS_BY_CATEGORY": {}}, "not settings"),        # derived
    ({"curate.MIN_PER_FAMILY": 4}, "not settings"),                          # a constant now
])
def test_bad_overrides_fail_loudly(tmp_path, values, message):
    r = _probe(tmp_path, values)
    assert r.returncode != 0 and message in r.stderr


def test_bad_file(tmp_path, monkeypatch):
    p = tmp_path / "resolved.json"
    p.write_text(json.dumps({"version": 99, "values": {}}))
    monkeypatch.setenv(settings.ENV, str(p))
    settings.reset()
    try:
        with pytest.raises(ConfigError, match="version"):
            settings.overrides()
    finally:
        monkeypatch.delenv(settings.ENV)
        settings.reset()
    assert settings.overrides() == {}


def test_settings_edits_keep_the_audio_cache_warm(tmp_path):
    """The audio cache key moves only with what changes processed audio, which is constants
    in the code; the settings hash and the manifest's overrides record every change."""
    base = json.loads(_probe(tmp_path, None).stdout)
    assert base["meta"] == {}
    edit = json.loads(_probe(tmp_path, {"curate_config.STEM_MAX": 30, "curate_config.FAMILY_NAME_MAX": 32}).stdout)
    assert edit["fp"] == base["fp"] and edit["th"] != base["th"]
    assert set(edit["meta"]) == {"curate_config.STEM_MAX", "curate_config.FAMILY_NAME_MAX"}
    assert json.loads(_probe(tmp_path, None).stdout)["th"] == base["th"]   # stable


def _explain(*args, cwd=None, config="none"):
    env = {**os.environ, "FOURIER_CONFIG": str(config), "PYTHONPATH": str(ROOT / "src")}
    env.pop(settings.ENV, None)
    r = subprocess.run([sys.executable, "-m", "fourier", "config", "explain", *args], env=env,
                       cwd=cwd, capture_output=True, text=True, check=False, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_config_explain_says_what_a_library_rule_does(tmp_path):
    """A library rule's line from its definition; --detail adds its whole default, its value
    now and where that's set, each printed as it is (a regex's [a-z] isn't Rich markup)."""
    raw = _explain("PIANO_PACKS")
    out = " ".join(raw.split())
    assert "PIANO_PACKS a library rule " + settings.about("curate_config.PIANO_PACKS") in out, out
    assert "  default  " not in raw and "PIANO_PACKS --detail" in out
    out = _explain("CLASSIC_BREAK_RE", "--detail")
    assert "default  (?<![a-z])amen(?![a-z])|classic ?breaks?" in out, out
    assert "now      the default (no file of yours sets it)" in out
    cfg = tmp_path / "fourier.toml"
    cfg.write_text('[advanced]\nPIANO_PACKS = "^Acme [A-Z]ianos$"\n')
    out = _explain("PIANO_PACKS", "--detail", config=cfg)
    assert "default  (?!)  (matches nothing)" in out, out
    assert "now      ^Acme [A-Z]ianos$  (set by your fourier.toml)" in out, out


def test_config_explain_categories_is_the_knob_then_the_folders(tmp_path):
    out = _explain("categories", cwd=tmp_path)
    knob = out.index("Leave a category out")
    assert "categories  a setting for fourier.toml" in out
    assert knob < out.index("taxonomy ") < out.index("01_KICKS"), out
