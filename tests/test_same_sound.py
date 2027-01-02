"""Files with exactly the same audio are one sound: a rating of one, 1 to 4, is a rating of all (packs/same_sound.py)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from fourier.packs import answers as answers_
from fourier.packs import ratings, same_sound
from fourier.packs.curate import gate, prompts, sticky
from fourier.packs.curate_config import CATEGORIES
from fourier.packs.verify import FAIL
from fourier.packs.verify.master import Master, check_ratings
from helpers import save_store, says, packs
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
    yield SimpleNamespace(rows=rows, emb=emb, paths=paths, rate=rate, pool=pool, built=built, verified=verified)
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
    assert pool["pick"]["lean"] == 1 and not pool["pick"].get("pin") and not {"copy", "third"} & pool.keys()
    lib.rate(**{on: "2"})
    pool = lib.pool()
    assert not {"copy", "third"} & pool.keys()                  # (whether the pick finds a better one or stays)
    lib.rate(**{on: "1"})
    assert lib.pool().keys() == {"other"}
    assert not lib.verified(SNARES=["pick"]) and not lib.verified(SNARES=["third"]) and lib.verified(SNARES=["other", "near"])


@pytest.mark.acceptance("A29")
def test_a_2_never_comes_in_new_nor_does_a_copy_of_it(lib):
    lib.rate(copy="2")
    assert lib.pool()["pick"]["low"] and not lib.pool()["other"]["low"]           # (it's in: it stays until something can replace it)
    lib.built(SNARES=["other"])
    assert lib.pool().keys() == {"other"}
    lib.rate(copy="3")
    assert len(lib.pool()) == 2


def test_verify_names_a_4_the_master_lacks(lib):
    lib.built(SNARES=["other"])
    named = lambda: [r.level for r in check_ratings(Master(lib.paths["pick"].split("SampleLibrary")[0] + "master")) if r.check.startswith("every sound you rated 4")]    # noqa: E731
    lib.rate(near="4", copy="4")
    lib.verified(SNARES=["other", "near"], PERC=["third"])
    assert named() == ["PASS"]                                  # (a file with the same audio, wherever it's filed)
    lib.verified(SNARES=["other", "pick"])
    assert named() == [FAIL]                                    # (one a sample apart isn't it)
    _log(lib, ["4", "misfiled"], ["near"] * 2, ["SNARES"] * 2)  # ("it's no snare", and it's still a 4)
    assert named() == [FAIL]
    lib.verified(SNARES=["other"], PERC=["near"])
    assert named() == ["PASS"]
    _log(lib, ["4", "misfiled"], ["near", "pick"], ["SNARES"] * 2)
    lib.verified(SNARES=["other"])
    assert named() == [FAIL]
    _log(lib, ["4", "misfiled"], ["pick", "copy"], ["SNARES"] * 2)          # (said of another copy of it)
    assert named() == [FAIL]


def test_verify_names_a_2_that_came_in_new(lib, monkeypatch):
    from fourier.packs import builddiff
    was: dict = {"categories": {"SNARES": {"entries": [dict(src=lib.paths["other"], out="f/other.wav")]}}}
    monkeypatch.setattr(builddiff, "previous_build", lambda man: was)
    named = lambda: [r.level for r in check_ratings(Master(lib.paths["pick"].split("SampleLibrary")[0] + "master")) if r.check.startswith("no sound rated 2")]    # noqa: E731
    lib.rate(copy="2", other="2")
    lib.verified(SNARES=["pick", "other"])
    assert named() == [FAIL]
    was["categories"]["SNARES"]["entries"].append(dict(src=lib.paths["pick"], out="f/pick.wav"))
    assert named() == ["PASS"]                                  # (it was in, and nothing could take its place)
    store = ratings.load_store()
    store["ratings"][lib.paths["copy"]]["rated_in"] = "now"
    was["categories"]["SNARES"]["entries"].pop()
    save_store(store)
    assert named() == ["PASS"]                                  # (rated since this build)


def test_a_4_on_a_copy_in_a_mirror_folder_counts(lib, monkeypatch):
    packs(monkeypatch, {"folder": "Northwind", "is": "copies"})
    lib.built(SNARES=["other"])
    lib.rate(copy="4")
    assert ratings.pinned() == {lib.paths["pick"]: "SNARES"}    # (none is picked: a file outside the mirror takes the place)


def test_a_4_you_only_said_is_no_such_sound_counts_where_it_homes(lib, monkeypatch):
    _log(lib, ["4", "misfiled"], ["pick"] * 2, ["SNARES"] * 2)
    assert set(ratings.pinned().values()) == {None}
    got = lambda c, homes: {d["path"]: d.get("pin") for d in gate._select_records(lib.rows, CATEGORIES[c], lib.emb, {i: i for i in range(5)}, category=c, homes=homes, why={})[0]}  # noqa: E731
    homes = {0: "PERC", 1: "PERC", 2: "PERC", 3: "SNARES"}
    assert got("PERC", homes)[lib.paths["pick"]] and lib.paths["pick"] not in got("SNARES", homes)


def test_a_4_that_is_in_as_another_file_is_counted_and_told(lib):
    from fourier.packs import why
    lib.rate(copy="4")
    lib.verified(SNARES=["pick"])
    root = lib.paths["pick"].split("SampleLibrary")[0] + "master"
    assert ratings.scorecard(root)["totals"]["fours_lost"] == 0 and ratings.scorecard(root)["totals"]["4"] == 1
    w = why.Why(path=lib.paths["copy"], rating=dict(stars=4, category="SNARES"), twin=("Acme/P1/Zorbl.wav", "SNARES/f/pick.wav"))
    assert "its audio is in as Acme/P1/Zorbl.wav, at SNARES/f/pick.wav" in why.headline(w)


@pytest.mark.acceptance("A27")
def test_the_last_answer_on_a_sound_counts(lib):
    lib.rate(copy="4", third="4")                         # (two 4s on one pick are one)
    assert ratings.pinned() == {lib.paths["pick"]: "SNARES"} and lib.verified(SNARES=["pick", "other"])
    lib.rate(pick="1", copy="4")
    assert ratings.pinned() == {lib.paths["pick"]: "SNARES"} and not ratings.ones() and "pick" in lib.pool()
    assert lib.verified(SNARES=["pick"]) and not lib.verified(SNARES=["other"]) and not lib.verified(PERC=["pick"])
    lib.rate(copy="4", pick="1")
    assert not ratings.pinned() and lib.pool().keys() == {"other"}
    lib.rate(pick="misfiled", copy="4")                         # (a 4, and no snare: the one says nothing of the other)
    assert ratings.pinned() == {lib.paths["pick"]: None} and ratings.misfiled_map() == dict.fromkeys([lib.paths[k] for k in ("pick", "copy", "third")], "SNARES")
    assert list(ratings.fours()) == [lib.paths["copy"]] and not lib.verified(SNARES=["other"])


@pytest.mark.acceptance("A34")
def test_a_fresh_pick_keeps_what_you_rated_4_or_3_on_any_copy(lib, monkeypatch):
    lib.rate(copy="4", other="2")
    monkeypatch.setenv("FOURIER_REPICK", "SNARES")
    assert lib.pool().keys() == {"pick"} and lib.pool()["pick"]["pin"]          # (and a 2 has no place to keep)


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
    assert lib.pool()["pick"]["lean"] == 1 and "PERC" in ratings.misfiled_map().values()
    _say(lib, *[(on, "1", "SNARES"), wrong][::order])
    assert lib.pool().keys() == {"other"} == lib.pool("PERC").keys() and not lib.verified(PERC=["third"])


KINDS = ["4", "3", "2", "1", "misfiled", "misfiled>PERC"]


def _give(lib, answers, on, categories):
    """A store after these answers, a day apart: each on one of the files, as the log keeps them but without its lines."""
    store: dict = {"ratings": {}, "misfiled": {}}
    for n, (a, k, c) in enumerate(zip(answers, on, categories)):
        answer, _, to = a.partition(">")
        said = dict(category="SNARES" if answer == "misfiled" else c, rated_at=DAY.format(1 + n) if n else DAY.format(1)[:12] + "1:00:00+00:00", **({"target": to} if to else {}))
        was = {s: store[s].pop(lib.paths[k], None) for s in store}
        if answer == "misfiled":
            to = to or (was["misfiled"] or {}).get("target")                # (one that names no place leaves the last move)
            store["misfiled"][lib.paths[k]] = said = dict(said, **({"target": to} if to else {}))
            if e := was["ratings"]:
                store["ratings"][lib.paths[k]] = dict(e, category=to or (None if e["category"] == "SNARES" else e["category"]))
        else:
            at = (was["misfiled"] or {}).get("target", c)
            store["ratings"][lib.paths[k]] = dict(said, stars=int(answer), category=None if was["misfiled"] and at == "SNARES" else at)
            if was["misfiled"]:
                store["misfiled"][lib.paths[k]] = was["misfiled"]
    save_store(store)


def _log(lib, answers, on, categories):
    """The store the answer log works out from these answers (answers.replay), a line each. "undo" takes back the line before it."""
    rows = []
    for n, (a, k, c) in enumerate(zip(answers, on, categories), 1):
        if a == "undo":
            rows.append(dict(id=str(n), n=n, t=DAY.format(1 + n), act="undo", on={}, undoes=str(n - 1), **{"is": {}}))
            continue
        answer, _, to = a.partition(">")
        stars = int(answer) if answer in "4321" else None
        what = dict(stars=stars, category=c) if stars else dict(category="SNARES", **({"target": to} if to else {}))
        rows.append(dict(id=str(n), n=n, t=DAY.format(1 + n), act="rate" if stars else answer, on=dict(sound=f"{k:0>16}", size=1, path=lib.paths[k]), **{"is": what}))
    store: dict = {"ratings": {}, "misfiled": {}, "moved_out": {}, "right": {}}
    for path, entries in answers_.replay(rows)[0].items():
        for section in store.keys() & entries.keys():
            store[section][path] = entries[section]
    save_store(store)


def _outcome(lib, k="pick"):
    """What the answers come to for a file: where it's pinned, out, how it leans, misfiled out of."""
    p = lib.paths[k]
    return ratings.pinned().get(p), p in ratings.ones(), ratings.leans().get(p), ratings.misfiled_map().get(p)


def _comes_to(said):
    """(where it's pinned, whether it's out, how it leans) after these answers, all in SNARES on one file: the last stars and the last move, each by itself."""
    star = next((a for a in reversed(said) if a in "1234"), None)
    moved = "PERC" if "misfiled>PERC" in said else None if "misfiled" in said or star != "4" else "SNARES"        # (only a move names a place)
    return moved if star not in ("1", "2") else None, star == "1", {"3": 1, "2": -1}.get(star)


def test_an_answer_on_a_copy_is_an_answer_on_the_pick_in_the_log_too(lib):
    """There a later 3 or 2 replaces an earlier rating of the same file, so it does from a copy."""
    rng = np.random.default_rng(11)
    for _ in range(400):
        said = [KINDS[i] for i in rng.integers(len(KINDS), size=rng.integers(1, 7))]
        on = [("pick", "copy", "third")[i] for i in rng.integers(3, size=len(said))]
        heard = [("SNARES", "SNARES", "FX", "PERC")[i] for i in rng.integers(4, size=len(said))]
        _log(lib, said, ["pick"] * len(said), ["SNARES"] * len(said))
        assert _outcome(lib)[:3] == _comes_to(said), said
        _log(lib, said, ["pick"] * len(said), heard)
        want = _outcome(lib)
        _log(lib, said, on, heard)
        assert _outcome(lib) == want, (said, on, heard)
        assert {_outcome(lib, k)[1:3] for k in ("copy", "third")} == {want[1:3]}, (said, on, heard)


def test_moves_and_undos_reach_the_copies_as_the_log_has_them(lib):
    """What the sound was moved out of, and an answer an undo brings back."""
    rng = np.random.default_rng(13)
    kinds = [*KINDS, "undo"]
    shut = lambda k: ratings.moved_out().get(lib.paths[k], set())           # noqa: E731
    for _ in range(400):
        said = ["4", *(kinds[i] for i in rng.integers(len(kinds), size=rng.integers(1, 7)))]
        on = [("pick", "copy", "third")[i] for i in rng.integers(3, size=len(said))]
        heard = [("SNARES", "SNARES", "FX")[i] for i in rng.integers(3, size=len(said))]
        _log(lib, said, ["pick"] * len(said), heard)
        want, out = _outcome(lib), shut("pick")
        _log(lib, said, on, heard)
        assert _outcome(lib) == want and shut("pick") == shut("copy") == shut("third") == out, (said, on, heard)
        # the build after that, with none of it picked where the last word says it's wrong
        if "undo" not in said and said[-1].startswith("misfiled"):
            lib.built(SNARES=["other"])
            assert not {"pick", "copy", "third"} & lib.pool().keys(), (said, on, heard)
            lib.built(SNARES=["pick", "other"])


@pytest.mark.acceptance("A27", "A29")
def test_an_answer_on_a_copy_is_an_answer_on_the_pick(lib):
    """Random answers on the pick's own file, and the same ones spread over its copies, some heard in another category."""
    rng = np.random.default_rng(7)
    for _ in range(400):
        said = [KINDS[i] for i in rng.integers(len(KINDS), size=rng.integers(1, 7))]
        on = [("pick", "copy", "third")[i] for i in rng.integers(3, size=len(said))]
        heard = [("SNARES", "SNARES", "FX", "PERC")[i] for i in rng.integers(4, size=len(said))]
        _give(lib, said, ["pick"] * len(said), ["SNARES"] * len(said))
        assert _outcome(lib)[:3] == _comes_to(said), said
        _give(lib, said, ["pick"] * len(said), heard)
        want = _outcome(lib)
        _give(lib, said, on, heard)
        assert _outcome(lib) == want, (said, on, heard)
        assert not {lib.paths["copy"], lib.paths["third"]} & ratings.pinned().keys()
        assert {_outcome(lib, k)[1:3] for k in ("copy", "third")} == {want[1:3]}, (said, on, heard)
        assert said[-1] != "misfiled" or not {"pick", "copy", "third"} & lib.pool().keys(), (said, on, heard)      # (no copy of it comes back)
        assert lib.verified(SNARES=["pick"]) == (not want[1] and want[0] != "PERC" and want[3] is None), (said, on, heard)
        # an earlier Misfiled out of a category the pick isn't in changes nothing of this
        _give(lib, [*said, "4"], [*on, "other"], [*heard, "SNARES"])
        store = ratings.load_store()
        free = next((k for k in ("copy", "third") if lib.paths[k] not in {**store["ratings"], **store["misfiled"]}), None)
        if free:
            store["misfiled"][lib.paths[free]] = dict(category="PERC", rated_at="2025-12-01T00:00:00+00:00")
            save_store(store)
            # (a file is misfiled out of one category at most: the pick's, when that was the last word on the sound)
            assert _outcome(lib) == want and ratings.misfiled_map()[lib.paths[free]] in ("SNARES", "PERC"), (said, on, heard)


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
    assert ratings.misfiled_map() == {lib.paths["pick"]: "PERC"} and ratings.leans()[lib.paths["third"]] == 1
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


# --- who says where a sound belongs: you, then a row of the packs table, then the category its 4 was heard in, then the rules ------

def _homed(lib, category, home):
    """What a category picks when the rules home "near" there."""
    why: dict = {}
    rec, *_ = gate._select_records(lib.rows_all, CATEGORIES[category], lib.emb, {i: i for i in range(5)}, category=category, why=why, homes={4: home})
    return {d["path"]: d for d in rec}.get(lib.paths["near"])


@pytest.fixture
def barred(lib, monkeypatch):  # noqa: F811
    lib.rows_all = [*lib.rows, _row(id=4, path=lib.paths["near"], rel_path=NAMES["near"], filename="Quabbleish.wav", duration_s=0.0907, file_hash="h4")]
    packs(monkeypatch, {"folder": "Acme/P3", "never": ["SNARES"]})
    return lib


def test_what_you_said_of_a_sounds_place_beats_a_row(barred):
    near = barred.paths["near"]
    _log(barred, ["4", "right"], ["near"] * 2, ["SNARES"] * 2)
    assert ratings.filed() == {near: "SNARES"} and _homed(barred, "SNARES", "SNARES")["pin"] and not _homed(barred, "KICKS", "SNARES")
    _log(barred, ["4", "misfiled>SNARES"], ["near"] * 2, ["KICKS"] * 2)
    assert ratings.pinned() == {near: "SNARES"} and _homed(barred, "SNARES", "KICKS")["pin"] and not _homed(barred, "KICKS", "KICKS")


def test_a_row_beats_the_category_a_4_was_heard_in_and_the_4_stays_in(barred):
    barred.rate(near="4", pick="4")
    assert ratings.pinned() == {barred.paths["near"]: None, barred.paths["pick"]: "SNARES"}
    assert not _homed(barred, "SNARES", "KICKS") and _homed(barred, "KICKS", "KICKS")["pin"]
    assert barred.verified(SNARES=["pick"], KICKS=["near"])


def test_the_category_a_4_was_heard_in_beats_the_rules_where_no_row_speaks(barred, monkeypatch):
    packs(monkeypatch, {"folder": "Acme/P3", "never": ["FX"]})
    barred.rate(near="4")
    assert _homed(barred, "SNARES", "KICKS")["pin"] and not _homed(barred, "KICKS", "KICKS")


def test_the_rules_home_what_nobody_spoke_of_and_a_4_no_category_takes_is_named(barred):
    assert not _homed(barred, "SNARES", "KICKS") and not _homed(barred, "KICKS", "KICKS").get("pin")
    barred.rate(near="4")
    assert not _homed(barred, "SNARES", None) and not barred.verified(SNARES=["pick"])       # (verify: every sound you rated 4 is in the master)
