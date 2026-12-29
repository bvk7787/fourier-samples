"""`devices` sizes the names (fourier/knobs.py), and the dry run's numbers."""
import pytest

from fourier import knobs, layers
from fourier.settings import ConfigError


@pytest.fixture(scope="module")
def known():
    return layers.defaults()


def test_dry_run_plan(monkeypatch):
    from fourier.packs import dryrun
    from fourier.packs.curate_config import BUDGETS
    p = dryrun.plan(["KICKS", "PADS"], {"KICKS": 5})
    assert [r["category"] for r in p["rows"]] == ["KICKS", "PADS"]
    assert p["files"] == BUDGETS["KICKS"] + BUDGETS["PADS"] and p["total_mb"] > p["mb"]
    assert p["rows"][0]["homes"] == 5 and p["rows"][1]["homes"] is None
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
    assert knobs.devices(["m8_tracker", "digitakt_2"], known) == {}     # the defaults: 46 / 44
    d = tmp_path / "devices"
    d.mkdir()
    for f in L.DEFAULT_DEVICES_DIR.glob("*.yaml"):
        (d / f.name).write_text(f.read_text())
    (d / "tight.yaml").write_text(
        "id: tight\nstatus: unverified\npaths:\n  card_dir: {value: /SAMPLES, status: unverified}\n"
        "  max_path_length: {value: 100, status: unverified}\n")
    monkeypatch.setattr(L, "DEFAULT_DEVICES_DIR", d)
    got = knobs.devices(["m8_tracker", "tight"], known)
    room = 100 - len("/SAMPLES/") - len("08_DRUMLOOPS/") - 1 - 4 - 2
    assert got["curate_config.STEM_MAX"] + got["curate_config.FAMILY_NAME_MAX"] == room
    with pytest.raises(ConfigError):
        knobs.devices(["walkman"], known)


