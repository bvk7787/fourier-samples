"""Presets are gone: the code's defaults are breaks-acid's (fourier/layers.py). A fourier.toml
that still says `preset = "breaks-acid"` loads with one warning; any other preset is an error,
since the build would differ from what it asked for. An overlay can't `extends` one, and an
added category's `presets: {breaks-acid: ...}` still applies (layers.PRESETS_IN_USE)."""
import pytest
import yaml

from fourier import layers
from fourier.settings import ConfigError


@pytest.fixture
def resolve(tmp_path, monkeypatch):
    monkeypatch.delenv(layers.ENV_CONFIG, raising=False)
    monkeypatch.setattr(layers, "USER_CONFIG", tmp_path / "none.toml")

    def run(text):
        p = tmp_path / "fourier.toml"
        p.write_text(text)
        return layers.resolve(config=str(p))
    run.toml = tmp_path / "fourier.toml"
    return run


def test_the_defaults_are_breaks_acid():
    known = layers.defaults()
    assert known["curate_config.BUDGETS"]["DRUMLOOPS"] == 1900
    assert known["curate_config.TEMPO_BANDS"][:3] == (60, 75, 85)
    assert known["curate_config.POOL_SURPLUS"] is False
    from fourier.packs import curate_config as cc          # a constant in the code now
    assert "trap" in cc.DRUMLOOP_STYLE_EXCLUDE.pattern


def test_the_tempo_default_is_what_85_180_makes():
    from fourier import knobs
    assert knobs.tempo("85-180", layers.defaults()) == {}


def test_preset_breaks_acid_warns_once_and_builds_the_same(resolve):
    without = resolve('vendors = "first-folder"\n')
    got = resolve('preset = "breaks-acid"\nvendors = "first-folder"\n')
    assert got.values == without.values == {"curate_config.VENDORS": "first-folder"}
    assert got.warnings == [f"`preset` in {resolve.toml} no longer does anything: Fourier builds one "
                            f"style (breaks-acid's) now; delete the line"]


@pytest.mark.parametrize("name", ["balanced", "trap", "my-style.yaml", ""])
def test_any_other_preset_is_an_error(resolve, name):
    with pytest.raises(ConfigError) as e:
        resolve(f'preset = "{name}"\n')
    assert str(e.value) == (f'`preset = "{name}"` in {resolve.toml}: presets are gone and builds '
                            f"use one style now (breaks-acid's), so this config would pick "
                            f"differently; delete the line (`tempo` and `categories` adjust the "
                            f'style; docs/usage.md, "The style")')


def test_an_overlay_description_warns(resolve, tmp_path):
    (tmp_path / "mine.yaml").write_text("description: my library\nadvanced:\n  VENDOR_MAX_SHARE: 0.4\n")
    r = resolve('overlay = "mine.yaml"\n')
    assert r.warnings == [f"`description` in {(tmp_path / 'mine.yaml').resolve()} no longer does "
                          f"anything: presets are gone; delete the line"]


def test_extends_in_an_overlay_is_an_error(resolve, tmp_path):
    (tmp_path / "mine.yaml").write_text("extends: breaks-acid\nadvanced:\n  VENDOR_MAX_SHARE: 0.4\n")
    with pytest.raises(ConfigError, match=r"mine.yaml: `extends` is gone .*; delete the line"):
        resolve('overlay = "mine.yaml"\n')


def test_an_added_category_takes_its_breaks_acid_entry(resolve, tmp_path):
    """BIRDS' `presets:` says what breaks-acid does with it; other names are ignored."""
    birds = {"kind": "gated", "labels": ["fx.nature"], "noun": "bird", "prompts": ["bird song"],
             "anti": ["synth pad"], "budget": 80}
    for entry, off, budget in (({"breaks-acid": "off", "balanced": "on"}, {"BIRDS"}, 80),
                               ({"breaks-acid": 0.5, "trap": 2.0}, None, 40),
                               ({"balanced": "off"}, None, 80),
                               ({"breaks-acid": "on"}, None, 80)):
        (tmp_path / "mine.yaml").write_text(yaml.safe_dump(
            {"add_categories": {"BIRDS": {**birds, "presets": entry}}}))
        v = resolve('overlay = "mine.yaml"\n').values
        assert v.get("curate_config.CATEGORIES_OFF") == off
        assert v.get("curate_config.BUDGETS", {}).get("BIRDS", 80) == budget
