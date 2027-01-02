"""Files with exactly the same audio are one sound: a rating of one, 1 to 4, is a rating of all (packs/same_sound.py)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from fourier.packs import answers as answers_
from fourier.packs import ratings, same_sound
from fourier.packs.curate import gate, prompts, reach, sticky
from fourier.packs.curate_config import CATEGORIES
from fourier.packs.verify import FAIL
from fourier.packs.verify.master import Master, check_ratings
from helpers import save_store, says
from test_curate import _row

DAY = "2026-01-{:02d}T00:00:00+00:00"
NAMES = {"pick": "Acme/P1/Zorbl.wav", "copy": "Northwind/Odd/Qwix.wav", "third": "Vqx/Again/Quabble.wav",
         "other": "Acme/P2/Zorblish.wav", "near": "Acme/P3/Quabbleish.wav"}


@pytest.fixture
def lib(tmp_path, monkeypatch):
    """A pick, two files with its samples in other wrappers, another pick, and a file one sample apart from the first.
    rate(name=answer) stores ratings, each a day later than the one before and all later than the last build."""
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
        save_store({"ratings": {paths[k.rstrip("_")]: dict(says(v), category=category, rated_at=DAY.format(2 + n)) for n, (k, v) in enumerate(said.items())}})

    def pool(category="SNARES"):
        why: dict = {}
        rec, _fm, _st = gate._select_records(rows, CATEGORIES[category], emb, {i: i for i in range(5)}, category=category, why=why)
        return {next(k for k in paths if paths[k] == d["path"]): d for d in rec}

    def verified(**categories):
        root = tmp_path / "master"
        root.mkdir(exist_ok=True)
        (root / "manifest.json").write_text(json.dumps({"generated": "now", "categories": {c: {"entries": [dict(src=paths[k], out=f"f/{k}.wav") for k in some]} for c, some in categories.items()}}))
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
    lib.rate(**{on: "4"})
    pool = lib.pool()
    assert pool["pick"]["pin"] and pool["pick"]["incumbent"] and not {"copy", "third"} & pool.keys()
    lib.rate(**{on: "3"})
    pool = lib.pool()
    assert pool["pick"]["level"] == 3 and not pool["pick"].get("pin") and not {"copy", "third"} & pool.keys()
    lib.rate(**{on: "2"})
    pool = lib.pool()
    assert not {"copy", "third"} & pool.keys()                  # (whether the pick finds a better one or stays)
    lib.rate(**{on: "1"})
    assert lib.pool().keys() == {"other"}
    assert not lib.verified(SNARES=["pick"]) and not lib.verified(SNARES=["third"]) and lib.verified(SNARES=["other", "near"])


@pytest.mark.acceptance("A27")
def test_the_last_answer_on_a_sound_counts(lib):
    lib.rate(copy="4", third="4")                         # (two 4s on one pick are one)
    assert ratings.pinned() == {lib.paths["pick"]: "SNARES"} and lib.verified(SNARES=["pick", "other"])
    lib.rate(pick="1", copy="4")
    assert ratings.pinned() == {lib.paths["pick"]: "SNARES"} and not ratings.ones() and "pick" in lib.pool()
    assert lib.verified(SNARES=["pick"]) and not lib.verified(SNARES=["other"]) and not lib.verified(PERC=["pick"])
    lib.rate(copy="4", pick="1")
    assert not ratings.pinned() and lib.pool().keys() == {"other"}
    lib.rate(pick="misfiled", copy="4")
    assert ratings.pinned() == {lib.paths["pick"]: "SNARES"} and not ratings.misfiled_map()


def test_a_4_on_a_copy_keeps_the_pick_where_it_sits(lib):
    lib.built(PERC=["pick"], SNARES=["other"])
    lib.rate(copy="4")                                       # (in SNARES)
    assert ratings.pinned() == {lib.paths["pick"]: "PERC"} and lib.pool("PERC")["pick"]["pin"] and "pick" not in lib.pool()
    assert lib.verified(PERC=["pick"])
    lib.built(SNARES=["pick"])                                  # (a master from before the pick moved)
    store = ratings.load_store()
    assert not lib.verified(PERC=["pick"])
    store["ratings"][lib.paths["copy"]].update(out=None, rated_in="now")
    save_store(store)
    assert lib.verified(PERC=["pick"])                          # ...and a 4 given since on a copy waits for the next build
    lib.rate(copy="4")
    lib.built(SNARES=["other"])                                 # none is picked: the one you rated, where you rated it
    assert ratings.pinned() == {lib.paths["copy"]: "SNARES"} and lib.verified(SNARES=["copy"]) and not lib.verified(PERC=["copy"])


def _say(lib, *said):
    """Stores these answers, each a day later than the one before: (file, answer, category[, target])."""
    save_store({"ratings": {lib.paths[k]: dict(says(v), category=c, rated_at=DAY.format(2 + n), **({"target": to[0]} if to else {}))
                                    for n, (k, v, c, *to) in enumerate(said)}})


@pytest.mark.parametrize("on", ["pick", "copy"])
@pytest.mark.parametrize("order", [1, -1])
def test_a_misfiled_speaks_of_its_own_category_only(lib, on, order):
    other = "copy" if on == "pick" else "pick"
    wrong = (other, "misfiled", "PERC")
    _say(lib, *[(on, "4", "SNARES"), wrong][::order])
    assert ratings.pinned() == {lib.paths["pick"]: "SNARES"} and "pick" in lib.pool() and lib.verified(SNARES=["pick"])
    _say(lib, *[(on, "3", "SNARES"), wrong][::order])
    assert lib.pool()["pick"]["level"] == 3 and "PERC" in ratings.misfiled_map().values()
    _say(lib, *[(on, "1", "SNARES"), wrong][::order])
    assert lib.pool().keys() == {"other"} == lib.pool("PERC").keys() and not lib.verified(PERC=["third"])


KINDS = ["4", "3", "2", "1", "misfiled", "misfiled>PERC", 4, 3, 2, 1]                # (a number only teaches)


def _give(lib, answers, on, categories):
    """A store after these answers, a day apart: each on one of the files, as ratings.set_ratings and teach keep them."""
    store: dict = {"ratings": {}, "taught": {}}
    for n, (a, k, c) in enumerate(zip(answers, on, categories)):
        answer, _, to = str(a).partition(">")
        said = dict(category="SNARES" if answer == "misfiled" else c, rated_at=DAY.format(1 + n) if n else DAY.format(1)[:12] + "1:00:00+00:00", **({"target": to} if to else {}))
        store["taught" if isinstance(a, int) else "ratings"][lib.paths[k]] = dict(said, **({"stars": a} if isinstance(a, int) else says(answer)))
    save_store(store)


def _log(lib, answers, on, categories):
    """The store the answer log works out from these answers (answers.replay), a line each. "undo" takes back the line before it."""
    rows = []
    for n, (a, k, c) in enumerate(zip(answers, on, categories), 1):
        if a == "undo":
            rows.append(dict(id=str(n), n=n, t=DAY.format(1 + n), act="undo", on={}, undoes=str(n - 1), **{"is": {}}))
            continue
        answer, _, to = str(a).partition(">")
        stars = a if isinstance(a, int) else int(answer) if answer in "4321" else None
        what = dict(stars=stars, category=c, does=a_does(a)) if stars else dict(category="SNARES", **({"target": to} if to else {}))
        rows.append(dict(id=str(n), n=n, t=DAY.format(1 + n), act="rate" if stars else answer, on=dict(sound=f"{k:0>16}", size=1, path=lib.paths[k]), **{"is": what}))
    store: dict = {"ratings": {}, "taught": {}, "moved_out": {}, "right": {}}
    for path, entries in answers_.replay(rows)[0].items():
        for section in store.keys() & entries.keys():
            store[section][path] = entries[section]
    save_store(store)


def a_does(a):
    return "teach" if isinstance(a, int) or a in ("3", "2") else "drop" if a == "1" else "pin"


def _outcome(lib, k="pick"):
    """What the answers come to for a file: where it's pinned, out, its level, what it teaches, misfiled out of, newly low."""
    p, low = lib.paths[k], reach._low_since("SNARES")
    return ratings.pinned().get(p), p in ratings.ones(), ratings.levels().get(p), ratings.leans().get(p), ratings.misfiled_map().get(p), bool(low and low(p))


def test_an_answer_on_a_copy_is_an_answer_on_the_pick_in_the_log_too(lib):
    """There a later 3 or 2 replaces an earlier rating of the same file, so it does from a copy."""
    rng = np.random.default_rng(11)
    kinds = ["4", "3", "2", "1", "misfiled", "misfiled>PERC"]
    for _ in range(400):
        said = [kinds[i] for i in rng.integers(len(kinds), size=rng.integers(1, 7))]
        on = [("pick", "copy", "third")[i] for i in rng.integers(3, size=len(said))]
        heard = [("SNARES", "SNARES", "FX", "PERC")[i] for i in rng.integers(4, size=len(said))]
        _log(lib, said, ["pick"] * len(said), ["SNARES"] * len(said))
        want = _outcome(lib)
        assert (want[0], want[1], want[3]) == {"4": ("SNARES", False, None), "1": (None, True, None), "3": (None, False, 1), "2": (None, False, -1),
                                               "misfiled": (None, False, None), "misfiled>PERC": ("PERC", False, None)}[said[-1]], said
        _log(lib, said, on, heard)
        assert _outcome(lib) == want, (said, on, heard)
        assert {_outcome(lib, k)[1:3] for k in ("copy", "third")} == {want[1:3]}, (said, on, heard)


def test_moves_and_undos_reach_the_copies_as_the_log_has_them(lib):
    """What the sound was moved out of, and an answer an undo brings back, which is new to a build but keeps its place in the order."""
    rng = np.random.default_rng(13)
    kinds = ["4", "3", "2", "1", "misfiled", "misfiled>PERC", "undo"]
    shut = lambda k: ratings.moved_out().get(lib.paths[k], set())           # noqa: E731
    for _ in range(400):
        said = ["4", *(kinds[i] for i in rng.integers(len(kinds), size=rng.integers(1, 7)))]
        on = [("pick", "copy", "third")[i] for i in rng.integers(3, size=len(said))]
        heard = [("SNARES", "SNARES", "FX")[i] for i in rng.integers(3, size=len(said))]
        _log(lib, said, ["pick"] * len(said), ["SNARES"] * len(said))
        want, out = _outcome(lib)[:5], shut("pick")
        _log(lib, said, on, heard)
        assert _outcome(lib)[:5] == want and shut("pick") == shut("copy") == shut("third") == out, (said, on, heard)
        # the build after that, with none of it picked where the last word says it's wrong
        if "undo" not in said and said[-1].startswith("misfiled"):
            lib.built(SNARES=["other"])
            assert not {"pick", "copy", "third"} & lib.pool().keys(), (said, on, heard)
            lib.built(SNARES=["pick", "other"])
    _log(lib, ["2", "4", "undo"], ["pick"] * 3, ["SNARES"] * 3)
    back = ratings.load_store()["taught"][lib.paths["pick"]]
    assert (back["n"], back["back"]) == (1, 3) and reach._knows() == 3


@pytest.mark.acceptance("A27", "A29")
def test_an_answer_on_a_copy_is_an_answer_on_the_pick(lib):
    """Random answers on the pick's own file, and the same ones spread over its copies, some heard in another category."""
    rng = np.random.default_rng(7)
    for _ in range(400):
        said = [KINDS[i] for i in rng.integers(len(KINDS), size=rng.integers(1, 7))]
        on = [("pick", "copy", "third")[i] for i in rng.integers(3, size=len(said))]
        heard = [("SNARES", "SNARES", "FX", "PERC")[i] for i in rng.integers(4, size=len(said))]
        _give(lib, said, ["pick"] * len(said), ["SNARES"] * len(said))
        want = _outcome(lib)
        real = [a for a in said if isinstance(a, str)][-1:]
        assert (want[0], want[1]) == ({"4": "SNARES", "misfiled>PERC": "PERC"}.get(*real) if real else None, real == ["1"]), said
        _give(lib, said, on, heard)
        assert _outcome(lib) == want, (said, on, heard)
        assert not {lib.paths["copy"], lib.paths["third"]} & ratings.pinned().keys()
        assert {_outcome(lib, k)[1:3] for k in ("copy", "third")} == {want[1:3]}, (said, on, heard)
        assert said[-1] != "misfiled" or not {"pick", "copy", "third"} & lib.pool().keys(), (said, on, heard)      # (no copy of it comes back)
        assert lib.verified(SNARES=["pick"]) == (not want[1] and want[0] != "PERC" and want[4] is None), (said, on, heard)
        # a Misfiled out of a category the pick isn't in changes nothing of this
        _give(lib, [*said, "4"], [*on, "other"], [*heard, "SNARES"])
        store = ratings.load_store()
        free = next((k for k in ("copy", "third") if lib.paths[k] not in store["ratings"]), None)
        if free:
            store["ratings"][lib.paths[free]] = dict(misfiled=True, category="PERC", rated_at=DAY.format(int(rng.integers(1, 9))))
            save_store(store)
            # (a file is misfiled out of one category at most: the pick's, when that was the last word on the sound)
            assert _outcome(lib) == want and ratings.misfiled_map()[lib.paths[free]] == ("SNARES" if real == ["misfiled"] else "PERC"), (said, on, heard)


def test_the_later_line_of_the_log_counts_or_the_later_time(lib):
    two = lambda **n: {"ratings": {lib.paths["pick"]: dict(stars=4, category="SNARES", rated_at=DAY.format(5), n=3),       # noqa: E731
                                   lib.paths["copy"]: dict(dict(stars=1, category="SNARES", rated_at=DAY.format(4)), **n)}}
    save_store(two(n=4))                                # (taken in late: the log's order)
    assert not ratings.pinned() and lib.paths["pick"] in ratings.ones()
    save_store(two())
    assert ratings.pinned() and not ratings.ones()


def test_a_misfiled_elsewhere_stays_beside_a_later_answer(lib):
    lib.rate(category="PERC", pick="misfiled")
    store = ratings.load_store()
    store["ratings"][lib.paths["copy"]] = dict(stars=3, category="SNARES", rated_at=DAY.format(8))
    save_store(store)
    assert ratings.misfiled_map() == {lib.paths["pick"]: "PERC"} and ratings.levels()[lib.paths["third"]] == 3
    assert ratings.load_store() == store                        # (nothing is written)


@pytest.mark.parametrize("on", ["pick", "copy"])
def test_a_sound_filed_out_of_a_category_stays_out_when_nothing_of_it_is_picked(lib, on):
    lib.rate(**{on: "misfiled"})
    assert lib.pool().keys() == {"other"}                       # the build after the answer
    lib.built(SNARES=["other"])
    assert lib.pool().keys() == {"other"}                       # and the one after that


def test_a_hold_on_a_copy_holds_the_pick(lib):
    save_store({"ratings": {}, "held": {lib.paths["copy"]: {"since": DAY.format(2)}}})
    assert ratings.agreed() == {lib.paths[k] for k in ("pick", "copy", "third")}
    assert lib.paths["pick"] in ratings.keepers() and lib.paths["near"] not in ratings.keepers()


def test_a_build_stops_on_a_row_for_no_file_and_doctor_names_it(lib, monkeypatch, capsys):  # noqa: F811
    from fourier.cli import build, doctor
    from fourier.db.session import session_scope
    from helpers import packs
    top = NAMES["pick"].split("/")[0]
    packs(monkeypatch, {"folder": top, "is": "driven"})
    build._check_packs("/m")
    packs(monkeypatch, {"folder": top, "is": "driven"}, {"folder": "Vqz", "is": "driven"})
    with pytest.raises(SystemExit) as e:
        build._check_packs("/m")
    said = " ".join(capsys.readouterr().out.split())
    assert e.value.code == 2 and "packs: Vqz: no file of the library is in it" in said and "nothing in /m changed" in said
    monkeypatch.setattr("fourier.places.library", lambda: (("/l",), ()))
    monkeypatch.setattr("fourier.places.library_roots", lambda: [])
    with session_scope() as s:
        assert ("FAIL", "packs table", "packs: Vqz: no file of the library is in it") in [(str(a), b, c) for a, b, c in doctor.check_library(s)]
