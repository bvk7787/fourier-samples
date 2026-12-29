"""The knobs (fourier/knobs.py): plain settings that stand for the values underneath, in any layer."""
import pytest

from fourier import knobs, layers
from fourier.settings import ConfigError


@pytest.fixture(scope="module")
def known():
    return layers.defaults()


def test_the_defaults_are_the_knobs_standard_values(known):
    doc = {"tempo": "85-180", "size": "library", "vendors": "auto", "categories": {"KICKS": "on"},
           "sources": {"vendor_max": 0.4}}
    assert knobs.apply(doc, known) == []


def test_six_knobs():
    """The settings a user sees; the rest are constants or retired (layers.RETIRED)."""
    assert list(knobs.KNOBS) == ["devices", "categories", "tempo", "size", "vendors", "sources"]
    assert set(knobs.PLAIN_HELP) == set(knobs.KNOBS)
    assert not set(knobs.KNOBS) & set(layers.RETIRED)


def test_every_name_a_knob_uses_is_a_setting_or_in_reads():
    """A knob that wrote or read a constant would break when the constant moved."""
    import re
    from pathlib import Path

    from fourier.settings import SETTABLE
    src = Path(knobs.__file__).read_text()
    named = set(re.findall(r'"((?:curate_config|sets)\.[A-Z][A-Z0-9_]*)"', src))
    assert "sets.SLICE_MAX" in named and "curate_config.BUDGETS" in named
    assert named - set(knobs.READS) <= set(SETTABLE), named - set(knobs.READS) - set(SETTABLE)


def test_tempo(known):
    assert knobs.tempo_bands(85, 180) == known["curate_config.TEMPO_BANDS"]   # the default
    got = dict((k, v) for _, k, v in knobs.apply({"tempo": "70-170"}, known))
    assert got["curate_config.TEMPO_BANDS"][:4] == (60, 70, 75, 80)
    assert got["curate_config.TEMPO_BANDS"][-3:] == (170, 180, 201)
    for bad in ("fast", "180-85", "85-195", "50-120"):
        with pytest.raises(ConfigError, match="tempo"):
            knobs.apply({"tempo": bad}, known)


def test_categories(known):
    got = dict((k, v) for _, k, v in knobs.apply({"categories": {"waves": "off", "VOX": 0.5}}, known))
    assert got["curate_config.CATEGORIES_OFF"] == {"WAVES"}
    assert got["curate_config.BUDGETS"]["VOX"] == round(known["curate_config.BUDGETS"]["VOX"] / 2)
    assert got["curate_config.BUDGETS"]["KICKS"] == known["curate_config.BUDGETS"]["KICKS"]
    with pytest.raises(ConfigError, match="not a category"):
        knobs.apply({"categories": {"COWBELLS": "off"}}, known)
    with pytest.raises(ConfigError, match="off, on or a weight"):
        knobs.apply({"categories": {"VOX": "loud"}}, known)


def test_bad_choice(known):
    with pytest.raises(ConfigError, match="vendors = 'second-folder'"):
        knobs.apply({"vendors": "second-folder"}, known)


def test_sources(known):
    got = dict((k, v) for _, k, v in knobs.apply(
        {"sources": {"favor": ["classic breaks", "my kits/"], "home": {"one-shot drums": "kicks"},
                     "vendor_max": 0.3}}, known))
    assert got["curate_config.FAVORED_SOURCES"].search("Packs/Classic Breaks/amen.wav")
    assert got["curate_config.PACK_HOME"] == {"one-shot drums": "KICKS"}
    assert got["curate_config.VENDOR_MAX_SHARE"] == 0.3
    with pytest.raises(ConfigError, match="unknown keys"):
        knobs.apply({"sources": {"avoid": ["x"]}}, known)
    with pytest.raises(ConfigError, match="sources.favor"):
        knobs.apply({"sources": {"favor": ["(unclosed"]}}, known)


def test_knobs_in_the_layers(tmp_path, monkeypatch, known):
    """In each file its knobs apply before its [advanced]; a later file beats an earlier one."""
    monkeypatch.delenv(layers.ENV_CONFIG, raising=False)
    monkeypatch.setattr(layers, "USER_CONFIG", tmp_path / "none.toml")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "mine.yaml").write_text("tempo: 70-170\nsources: {vendor_max: 0.3}\n")
    (tmp_path / "fourier.toml").write_text(
        'overlay = "mine.yaml"\nsources = { vendor_max = 0.2 }\nsize = "auto"\n'
        '[advanced]\nPOOL_SURPLUS = false\n')
    r = layers.resolve(known=known)
    assert r.values["curate_config.VENDOR_MAX_SHARE"] == 0.2                  # fourier.toml's knob
    assert r.sources["curate_config.VENDOR_MAX_SHARE"] == "config:fourier.toml (sources)"
    assert r.values["curate_config.TEMPO_BANDS"][1] == 70                      # the overlay's
    assert r.sources["curate_config.TEMPO_BANDS"] == "overlay:mine (tempo)"
    assert r.values["curate_config.POOL_SURPLUS"] is False                     # [advanced] wins
    assert r.sources["curate_config.POOL_SURPLUS"] == "config:fourier.toml"


def test_a_weight_scales_the_budget_an_earlier_layer_set(tmp_path, monkeypatch, known):
    monkeypatch.delenv(layers.ENV_CONFIG, raising=False)
    monkeypatch.setattr(layers, "USER_CONFIG", tmp_path / "none.toml")
    monkeypatch.chdir(tmp_path)
    budgets = dict(known["curate_config.BUDGETS"], VOX=100)
    (tmp_path / "mine.yaml").write_text("advanced:\n  BUDGETS: " + repr(budgets).replace("'", '"') + "\n")
    (tmp_path / "fourier.toml").write_text('overlay = "mine.yaml"\ncategories = { VOX = 0.5 }\n')
    r = layers.resolve(known=known)
    assert r.values["curate_config.BUDGETS"]["VOX"] == 50


def test_on_brings_back_a_category_an_earlier_layer_switched_off(known):
    got = dict((k, v) for _, k, v in knobs.apply(
        {"categories": {"WAVES": "on"}}, {**known, "curate_config.CATEGORIES_OFF": {"WAVES", "VOX"}}))
    assert got["curate_config.CATEGORIES_OFF"] == {"VOX"}


def test_size(known):
    seven = dict((k, v) for _, k, v in knobs.apply({"size": "6.3GB"}, known))["curate_config.BUDGETS"]
    assert 10500 < sum(seven.values()) < 12500                  # about the full budgets
    two = dict((k, v) for _, k, v in knobs.apply({"size": "2000MB"}, known))["curate_config.BUDGETS"]
    assert sum(two.values()) < sum(seven.values()) / 3
    assert knobs.apply({"size": "library"}, known) == []        # the default
    assert knobs.apply({"size": "fixed"}, known) == [("size", "curate_config.LIBRARY_SCALE", False)]
    for bad in ({"size": "big"}, {"size": "1MB"}):
        with pytest.raises(ConfigError):
            knobs.apply(bad, known)


def test_size_after_the_category_weights_in_one_file(known):
    """The knobs in one file apply in order, so size scales the weighted budgets, and a
    category switched off takes no share."""
    got = dict((k, v) for _, k, v in knobs.apply({"categories": {"WAVES": "off", "VOX": 2}, "size": "3GB"}, known))
    b, b0 = got["curate_config.BUDGETS"], known["curate_config.BUDGETS"]
    live = {c: n for c, n in b.items() if c != "WAVES"}
    assert b["WAVES"] == b0["WAVES"] and sum(live.values()) < sum(b0.values()) - b0["WAVES"]
    assert abs(knobs.master_mb(live, known) - 3000) < 10
    assert b["VOX"] / b["PADS"] > 1.1


def test_size_auto_fits_the_devices_and_moves_the_pools_surplus(known, monkeypatch):
    monkeypatch.setattr(knobs, "storage_limit_mb", lambda known: None)
    assert knobs.apply({"size": "auto"}, known) == [("size", "curate_config.POOL_SURPLUS", True)]
    monkeypatch.setattr(knobs, "storage_limit_mb", lambda known: (3000.0, "tiny"))
    got = dict((k, v) for _, k, v in knobs.apply({"size": "auto"}, known))
    b, b0 = got["curate_config.BUDGETS"], known["curate_config.BUDGETS"]
    assert got.get("curate_config.POOL_SURPLUS", known["curate_config.POOL_SURPLUS"]) is True
    # whole files: rounding the budgets can overshoot the cap by about a file's size
    slack = max(known["curate_config.AVG_FILE_MB"].values()) * (1 + known["curate_config.SETS_SHARE"])
    assert knobs.master_mb(b, known) <= 3000 + slack and 3000 < knobs.master_mb(b0, known)
    assert all(b[c] <= b0[c] for c in b0)                       # scaled down, never up
    monkeypatch.setattr(knobs, "storage_limit_mb", lambda known: (10 ** 6, "huge"))
    assert "curate_config.BUDGETS" not in dict((k, v) for _, k, v in knobs.apply({"size": "auto"}, known))
    after_auto = {**known, "curate_config.POOL_SURPLUS": True}
    assert knobs.apply({"size": "library"}, after_auto) == [("size", "curate_config.POOL_SURPLUS", False)]


def test_storage_limit_reads_the_configured_devices(known, tmp_path, monkeypatch):
    from fourier import places
    cfg = tmp_path / "fourier.toml"
    cfg.write_text('devices = ["m8_tracker", "digitakt_2", "generic_folder"]\n')
    monkeypatch.setenv("FOURIER_CONFIG", str(cfg))
    places.reset()
    assert knobs.storage_limit_mb(known) == (20000 * 0.5, "digitakt_2")
    cfg.write_text('devices = ["generic_folder"]\n')
    assert knobs.storage_limit_mb(known) is None


def test_surplus_budgets_shares_what_the_short_categories_left():
    from fourier.packs.curate.parallel import surplus_budgets
    s = lambda n: {"files": n}
    budgets = {"A": 100, "B": 50, "C": 30, "D": 20}
    res = [("A", s(100), []), ("B", s(50), []), ("C", s(20), []), ("D", s(15), []), ("E", s(9), [])]
    got = surplus_budgets(res, budgets)
    assert got == {"A": 110, "B": 55}                    # 15 files short, shared 2:1
    assert surplus_budgets([("A", s(100), []), ("B", s(50), [])], budgets) == {}
    assert surplus_budgets([("C", s(1), []), ("D", s(2), [])], budgets) == {}
    odd = surplus_budgets([("A", s(100), []), ("B", s(50), []), ("C", s(29), [])], budgets)
    assert odd == {"A": 101}                             # 1 file short: the largest remainder


def test_dry_run_plan(monkeypatch):
    from fourier import knobs as K
    from fourier.packs import dryrun
    from fourier.packs.curate_config import BUDGETS
    monkeypatch.setattr(K, "storage_limit_mb", lambda known: (500.0, "tiny"))
    p = dryrun.plan(["KICKS", "PADS"], {"KICKS": 5})
    assert [r["category"] for r in p["rows"]] == ["KICKS", "PADS"]
    assert p["files"] == BUDGETS["KICKS"] + BUDGETS["PADS"] and p["total_mb"] > p["mb"]
    assert p["rows"][0]["homes"] == 5 and p["rows"][1]["homes"] is None
    assert p["limit"] == (500.0, "tiny") and p["surplus"] is False      # POOL_SURPLUS off by default
    # what a library fills at most: a category with fewer home samples than its minimum (6)
    # fills none, as a build leaves it empty (LIBRARY_SCALE off; tests/test_scale.py has the
    # scaled plan)
    from fourier.packs import curate_config as cc
    monkeypatch.setattr(cc, "LIBRARY_SCALE", False)
    p = dryrun.plan(["KICKS", "SNARES", "FX"], {"KICKS": 5, "SNARES": 8, "FX": 6}, samples=19)
    assert {r["category"]: r["picks"] for r in p["rows"]} == {"KICKS": 0, "SNARES": 8, "FX": 6}
    assert p["picks"] == 14


def test_devices_size_the_names_for_the_tightest_path(known, tmp_path, monkeypatch):
    from fourier.devices import loader as L
    assert knobs.apply({"devices": ["m8_tracker", "digitakt_2"]}, known) == []     # the defaults: 46 / 44
    assert knobs.apply({"devices": ["generic_folder"]}, known) == []                  # no path limit
    d = tmp_path / "devices"
    d.mkdir()
    for f in L.DEFAULT_DEVICES_DIR.glob("*.yaml"):
        (d / f.name).write_text(f.read_text())
    (d / "tight.yaml").write_text(
        "id: tight\nstatus: unverified\npaths:\n  card_dir: {value: /SAMPLES, status: unverified}\n"
        "  max_path_length: {value: 100, status: unverified}\n")
    monkeypatch.setattr(L, "DEFAULT_DEVICES_DIR", d)
    got = dict((k, v) for _, k, v in knobs.apply({"devices": ["m8_tracker", "tight"]}, known))
    room = 100 - len("/SAMPLES/") - len("08_DRUMLOOPS/") - 1 - 4 - 2
    assert got["curate_config.STEM_MAX"] + got["curate_config.FAMILY_NAME_MAX"] == room
    with pytest.raises(ConfigError):
        knobs.apply({"devices": ["walkman"]}, known)


def test_a_size_with_no_budgets_to_scale_says_what_to_change(known):
    """Every category off or weighted 0 leaves nothing to scale to a card size: one plain
    line, where it divided by zero."""
    every = known["curate_config.CATEGORY_ORDER"]
    for cats in ({c: "off" for c in every}, {c: 0 for c in every}):
        with pytest.raises(ConfigError, match="no category has a budget to scale"):
            knobs.apply({"categories": cats, "size": "5GB"}, known)
    assert knobs._scaled({"KICKS": 0, "PADS": 0}, 100) == {"KICKS": 0, "PADS": 0}


def test_sources_take_only_text_patterns_and_a_numeric_share(known):
    for favor in ([1], ["ok", 2], 5, True, " ", {"a": "b"}, [""], ["  "]):
        with pytest.raises(ConfigError, match="sources.favor"):
            knobs.apply({"sources": {"favor": favor}}, known)
    for home in (["KICKS"], "KICKS", 3, True):
        with pytest.raises(ConfigError, match="sources.home"):
            knobs.apply({"sources": {"home": home}}, known)
    for share in (True, False, "0.5", float("nan"), float("inf")):
        with pytest.raises(ConfigError, match="vendor_max"):
            knobs.apply({"sources": {"vendor_max": share}}, known)


def test_a_weight_is_a_finite_number(known):
    for w in (float("inf"), float("nan"), -1):
        with pytest.raises(ConfigError, match="off, on or a weight"):
            knobs.apply({"categories": {"VOX": w}}, known)


def test_a_size_too_big_to_count_says_so(known):
    with pytest.raises(ConfigError, match="size"):
        knobs.apply({"size": "9" * 400 + "GB"}, known)


def test_a_device_profile_that_doesnt_load_stops_size_auto(known, tmp_path, monkeypatch):
    """size = "auto" sizes for the smallest card among the devices: a profile it can't read
    stops with its name, where it was left out and the master sized for the others."""
    from fourier import places
    from fourier.devices import loader as L
    cfg = tmp_path / "fourier.toml"
    cfg.write_text('devices = ["m8_tracker", "digitakt_2"]\n')
    monkeypatch.setenv("FOURIER_CONFIG", str(cfg))
    places.reset()
    real = L.DeviceLoader.load

    def load(self, device_id, *a, **kw):
        if device_id == "digitakt_2":
            raise L.DeviceProfileError("digitakt_2.yaml: storage_mb 'lots': a number of MB above 0 (or null)")
        return real(self, device_id, *a, **kw)
    monkeypatch.setattr(L.DeviceLoader, "load", load)
    try:
        with pytest.raises(ConfigError, match=r"digitakt_2.*storage_mb 'lots'"):
            knobs.storage_limit_mb(known)
    finally:
        places.reset()


def test_an_empty_sources_entry_is_none(known, tmp_path, monkeypatch):
    """An overlay's sources.home: or favor: with every line commented out is YAML's null: no
    entries, as "" is for favor. A message never shows Python's None."""
    for empty in ({"home": None}, {"favor": None}, {"favor": ""}, {"favor": []}, {"home": {}}):
        assert knobs.apply({"sources": empty}, known) == []
    monkeypatch.delenv(layers.ENV_CONFIG, raising=False)
    monkeypatch.setattr(layers, "USER_CONFIG", tmp_path / "none.toml")
    (tmp_path / "mine.yaml").write_text('sources:\n  home:\n    # "Acme Pads": PADS\n'
                                        '  favor:\n    # - Acme\n')
    (tmp_path / "fourier.toml").write_text('overlay = "mine.yaml"\n')
    monkeypatch.chdir(tmp_path)
    assert not {"curate_config.PACK_HOME", "curate_config.FAVORED_SOURCES"} & set(layers.resolve().values)
    for doc in ({"tempo": None}, {"size": None}, {"vendors": None}, {"categories": {"VOX": None}},
                {"sources": {"vendor_max": None}}, {"sources": {"home": {"Acme": None}}}):
        with pytest.raises(ConfigError, match="is empty") as e:
            knobs.apply(doc, known)
        assert "None" not in str(e.value), e.value
