"""Any value TOML can hold, in any place a knob reads one, ends in a ConfigError (one plain
line) or is taken: never another exception, which would end in a bug-report file."""
import datetime as dt

import pytest

from fourier import knobs, layers
from fourier.settings import ConfigError

# the values TOML gives: numbers (zero, negative, huge, inf, nan), bools, text, dates, lists
# and tables, empty and nested
VALUES = [
    0, 1, -1, 2 ** 63 - 1, -(2 ** 63), 0.0, 0.5, -0.5, 1e308, float("inf"), float("-inf"),
    float("nan"), True, False, "", " ", "x", "off", "on", "auto", "fixed", "0GB", "5GB", "-5GB",
    "9" * 400 + "GB", "85-180", "(", dt.date(2026, 1, 1), dt.time(1, 2), dt.datetime(2026, 1, 1),
    [], [1], [""], ["x", 2], [[]], [{}], {}, {"a": 1}, {"KICKS": {}}, {"": None},
]

# each place a knob reads a value: the value at the top, or inside its table
PLACES = {
    "devices": lambda v: {"devices": v},
    "devices[]": lambda v: {"devices": [v]},
    "categories": lambda v: {"categories": v},
    "categories.KICKS": lambda v: {"categories": {"KICKS": v}},
    "categories.key": lambda v: {"categories": {str(v): "off"}},
    "tempo": lambda v: {"tempo": v},
    "size": lambda v: {"size": v},
    "vendors": lambda v: {"vendors": v},
    "sources": lambda v: {"sources": v},
    "sources.favor": lambda v: {"sources": {"favor": v}},
    "sources.favor[]": lambda v: {"sources": {"favor": [v]}},
    "sources.home": lambda v: {"sources": {"home": v}},
    "sources.home.pack": lambda v: {"sources": {"home": {"Acme": v}}},
    "sources.vendor_max": lambda v: {"sources": {"vendor_max": v}},
}


@pytest.fixture(scope="module")
def known():
    return layers.defaults()


def test_every_knob_has_a_place():
    assert {p.split(".")[0].split("[")[0] for p in PLACES} == set(knobs.KNOBS)


@pytest.mark.parametrize("place", list(PLACES))
def test_any_value_is_taken_or_a_config_error(place, known, monkeypatch):
    monkeypatch.setattr(knobs, "storage_limit_mb", lambda known: (3000.0, "tiny"))
    for v in VALUES:
        doc = PLACES[place](v)
        try:
            knobs.apply(doc, known)
        except ConfigError:
            pass
        except Exception as e:            # noqa: BLE001 (the failure names the value)
            pytest.fail(f"{place} = {v!r}: {type(e).__name__}: {e}")


@pytest.mark.parametrize("cats", ["off", 0, 0.0])
def test_size_after_every_category_is_off_or_zero(cats, known, monkeypatch):
    monkeypatch.setattr(knobs, "storage_limit_mb", lambda known: (3000.0, "tiny"))
    every = {c: cats for c in known["curate_config.CATEGORY_ORDER"]}
    for v in VALUES:
        try:
            knobs.apply({"categories": every, "size": v}, known)
        except ConfigError:
            pass
        except Exception as e:            # noqa: BLE001
            pytest.fail(f"size = {v!r}: {type(e).__name__}: {e}")
