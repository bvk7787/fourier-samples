"""Files with exactly the same audio are one sound: a rating of one, 1 to 4, is a rating of all (packs/same_sound.py)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from fourier.packs import ratings, same_sound
from fourier.packs.curate import gate, prompts, sticky
from fourier.packs.curate_config import CATEGORIES
from fourier.packs.verify import FAIL
from fourier.packs.verify.master import Master, check_ratings
from test_curate import _row

DAY = "2026-01-{:02d}T00:00:00+00:00"
NAMES = {"pick": "Acme/P1/Zorbl Snare 1.wav", "copy": "Northwind/Odd/Qwix 7.wav", "third": "Vqx/Again/Thunk 31.wav",
         "other": "Acme/P2/Zorbl Snare 2.wav", "near": "Acme/P3/Zorbl Snare 3.wav"}


@pytest.fixture
def lib(tmp_path, monkeypatch):
    """A pick, two files with its samples in other wrappers, another pick, and a file one sample apart from the first.
    rate(name=verdict) stores ratings, each a day later than the one before and all later than the last build."""
    from fourier.db import session as sess
    from fourier.db.models import Sample
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(sess, "_engine", None)
    monkeypatch.setattr(sess, "_SessionLocal", None)
    (tmp_path / "home").mkdir()
    sess.init_db(tmp_path / "home" / "library.db")
    rng = np.random.default_rng(0)
    one, two = rng.normal(0, 0.1, (2, 4000))
    near = np.append(one[:-1], 0.5)
    paths = {k: str(tmp_path / "SampleLibrary" / rel) for k, rel in NAMES.items()}
    rows = []
    with sess.session_scope() as s:
        for i, (k, y, form) in enumerate((("pick", one, "WAV"), ("copy", one, "WAVEX"), ("third", one, "RF64"), ("other", two, "WAV"), ("near", near, "WAV"))):
            (tmp_path / "SampleLibrary" / NAMES[k]).parent.mkdir(parents=True, exist_ok=True)
            sf.write(paths[k], y, 44100, subtype="PCM_24", format=form)
            f = dict(id=i, path=paths[k], rel_path=NAMES[k], filename=NAMES[k].split("/")[-1], duration_s=0.0907, file_hash=f"h{i}")
            s.add(Sample(**f))
            if k != "near":
                rows.append(_row(**f))
    emb = np.eye(5, 8, dtype=np.float32)[[0, 0, 0, 3, 0]]
    monkeypatch.setattr(prompts, "load_index", lambda: (np.arange(5), emb))
    monkeypatch.setitem(sticky._PREV_FAMS, "moves", {})

    def built(**categories):
        monkeypatch.setitem(sticky._PREV_FAMS, "doc", {"generated": DAY.format(1), "categories": {
            c: {"entries": [dict(family="f", src=paths[k]) for k in some]} for c, some in categories.items()}})
    built(SNARES=["pick", "other"])

    def rate(category="SNARES", **said):
        ratings.save_store({"ratings": {paths[k.rstrip("_")]: dict(verdict=v, category=category, rated_at=DAY.format(2 + n)) for n, (k, v) in enumerate(said.items())}})

    def pool(category="SNARES"):
        why: dict = {}
        rec, _fm, _st = gate._select_records(rows, CATEGORIES[category], emb, {i: i for i in range(5)}, category=category, why=why)
        return {next(k for k in paths if paths[k] == d["path"]): d for d in rec}

    def verified(**categories):
        root = tmp_path / "master"
        root.mkdir(exist_ok=True)
        (root / "manifest.json").write_text(json.dumps({"categories": {c: {"entries": [dict(src=paths[k], out=f"f/{k}.wav") for k in some]} for c, some in categories.items()}}))
        return not [r for r in check_ratings(Master(str(root))) if r.level == FAIL]
    yield SimpleNamespace(paths=paths, rate=rate, pool=pool, built=built, verified=verified)
    sess._engine.dispose()


def test_only_the_same_samples_are_one_sound(lib):
    got = same_sound.copies([lib.paths[k] for k in ("copy", "other", "near")])
    one = {lib.paths[k] for k in ("pick", "copy", "third")}
    assert got == dict.fromkeys(one, one)


@pytest.mark.acceptance("A27", "A29")
@pytest.mark.parametrize("on", ["pick", "copy"])
def test_a_rating_of_any_copy_is_a_rating_of_the_pick(lib, on):
    lib.rate(**{on: "keep"})
    pool = lib.pool()
    assert pool["pick"]["pin"] and pool["pick"]["incumbent"] and not {"copy", "third"} & pool.keys()
    lib.rate(**{on: "good"})
    pool = lib.pool()
    assert pool["pick"]["level"] == "good" and not pool["pick"].get("pin") and not {"copy", "third"} & pool.keys()
    lib.rate(**{on: "fine"})
    pool = lib.pool()
    assert not {"copy", "third"} & pool.keys()                  # (whether the pick finds a better one or stays)
    lib.rate(**{on: "drop"})
    assert lib.pool().keys() == {"other"}
    assert not lib.verified(SNARES=["pick"]) and not lib.verified(SNARES=["third"]) and lib.verified(SNARES=["other", "near"])


@pytest.mark.acceptance("A27")
def test_the_last_answer_on_a_sound_counts(lib):
    lib.rate(copy="keep", third="keep")                         # (two Keeps on one pick are one)
    assert ratings.keep_pins() == {lib.paths["pick"]: "SNARES"} and lib.verified(SNARES=["pick", "other"])
    lib.rate(pick="drop", copy="keep")
    assert ratings.keep_pins() == {lib.paths["pick"]: "SNARES"} and not ratings.drop_set() and "pick" in lib.pool()
    assert lib.verified(SNARES=["pick"]) and not lib.verified(SNARES=["other"]) and not lib.verified(PERC=["pick"])
    lib.rate(copy="keep", pick="drop")
    assert not ratings.keep_pins() and lib.pool().keys() == {"other"}
    lib.rate(pick="misfiled", copy="keep")
    assert ratings.keep_pins() == {lib.paths["pick"]: "SNARES"} and not ratings.misfiled_map()
    with_taught = ratings.load_store()
    with_taught["taught"] = {lib.paths["third"]: dict(stars=2, category="SNARES", rated_at=DAY.format(9))}
    ratings.save_store(with_taught)
    assert not ratings.keep_pins() and lib.pool()["pick"]["low"] and set(ratings.leans().values()) == {-1}


def test_a_sound_goes_where_you_rate_it_4_as_the_file_it_was(lib):
    lib.built(PERC=["pick"], SNARES=["other"])
    lib.rate(copy="keep")
    assert ratings.keep_pins() == {lib.paths["pick"]: "SNARES"} and lib.pool()["pick"]["pin"] and "pick" not in lib.pool("PERC")
    lib.built(SNARES=["other"])                                 # none is picked: the one you rated
    assert ratings.keep_pins() == {lib.paths["copy"]: "SNARES"} and lib.verified(SNARES=["copy"])


def test_a_misfiled_elsewhere_stays_beside_a_later_answer(lib):
    lib.rate(category="PERC", pick="misfiled")
    store = ratings.load_store()
    store["ratings"][lib.paths["copy"]] = dict(verdict="good", category="SNARES", rated_at=DAY.format(8))
    ratings.save_store(store)
    assert ratings.misfiled_map() == {lib.paths["pick"]: "PERC"} and ratings.levels()[lib.paths["third"]] == "good"
    assert ratings.load_store() == store                        # (nothing is written)
