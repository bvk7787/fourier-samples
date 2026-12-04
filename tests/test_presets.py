"""Presets are gone: the code's defaults are breaks-acid's (fourier/layers.py). A fourier.toml
that still says `preset = "breaks-acid"` loads with one warning; any other preset is an error,
since the build would differ from what it asked for. An overlay can't `extends` one, and an
added category's `presets:` stops with one line that says what the categories knob sets."""
import pytest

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
                            f'style; docs/usage.md on GitHub, "The style")')


def test_an_overlay_description_warns(resolve, tmp_path):
    (tmp_path / "mine.yaml").write_text("description: my library\nadvanced:\n  VENDOR_MAX_SHARE: 0.4\n")
    r = resolve('overlay = "mine.yaml"\n')
    assert r.warnings == [f"`description` in {(tmp_path / 'mine.yaml').resolve()} no longer does "
                          f"anything: presets are gone; delete the line"]


def test_extends_in_an_overlay_is_an_error(resolve, tmp_path):
    (tmp_path / "mine.yaml").write_text("extends: breaks-acid\nadvanced:\n  VENDOR_MAX_SHARE: 0.4\n")
    with pytest.raises(ConfigError, match=r"mine.yaml: `extends` is gone .*; delete the line"):
        resolve('overlay = "mine.yaml"\n')


@pytest.mark.parametrize("entry, then", [
    ("{breaks-acid: off, balanced: on}", " and set `categories: {BIRDS: off}` for the same effect"),
    ("{breaks-acid: on}", " and set `categories: {BIRDS: on}` for the same effect"),
    ('{breaks-acid: "off"}', " and set `categories: {BIRDS: off}` for the same effect"),
    ("{breaks-acid: 0.5}", " and set `categories: {BIRDS: 0.5}` for the same effect"),
    ("{balanced: off}", ""),
])
def test_an_added_categorys_presets_stops_with_one_line(resolve, tmp_path, entry, then):
    """BIRDS' `presets:` is gone: the line says to delete it, and what the categories knob sets
    to keep its breaks-acid entry (an unquoted off, which YAML reads as false, says off)."""
    mine = tmp_path / "mine.yaml"
    mine.write_text("add_categories:\n  BIRDS:\n    kind: gated\n    labels: [fx.nature]\n"
                    "    noun: bird\n    prompts: [bird song]\n    anti: [synth pad]\n"
                    f"    budget: 80\n    presets: {entry}\n")
    with pytest.raises(ConfigError) as e:
        resolve('overlay = "mine.yaml"\n')
    assert str(e.value) == (f"overlay:mine: add_categories: added category BIRDS: `presets` is "
                            f"gone; delete it{then}")
