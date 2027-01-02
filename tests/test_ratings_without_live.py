"""Giving ratings with `fourier review rate`, as builds and the scorecard read them."""
import json

import pytest
from click.testing import CliRunner

from fourier.cli import main
from fourier.packs import answers as A
from fourier.packs.ratings import agreed, drop_set, filed, find_rateable, keep_pins, load_store, misfiled_map, scorecard
from helpers import empty_library, log_store, move_targets

LIB = "/lib/SampleLibrary/Northwind/Pack One"
ENTRIES = {"KICKS": [("round", "Tone_Kick_01.wav", f"{LIB}/Tone Kick 01.wav"),
                     ("round", "Tone_Kick_02.wav", f"{LIB}/Tone Kick 02.wav")],
           "SNARES": [("tight", "Tone_Snare_01.wav", f"{LIB}/Tone Snare 01.wav")]}


def _master(root, stamp="2000-01-01T00:00:00Z"):
    cats = {c: {"entries": [{"family": f, "out": f"{f}/{n}", "src": s} for f, n, s in es]}
            for c, es in ENTRIES.items()}
    sets = {"SLICE": {"entries": [{"family": "round", "out": "round/Tone_Kick_02.wav",
                                   "src": f"{LIB}/Tone Kick 02.wav",
                                   "came_from": "KICKS/round/Tone_Kick_02.wav"}]}}
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps({"generated": stamp, "categories": cats, "sets": sets}))
    for c, es in ENTRIES.items():
        for f, n, _s in es:
            (root / c / f).mkdir(parents=True, exist_ok=True)
            (root / c / f / n).write_bytes(b"")
    return root


@pytest.fixture
def env(tmp_path, monkeypatch):
    store = tmp_path / "fhome" / "answers" / "ratings.json"
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "fhome"))
    monkeypatch.setenv("FOURIER_CURATED_DIR", str(tmp_path / "master"))
    empty_library(tmp_path / "fhome")
    return _master(tmp_path / "master"), str(store)


def _cli(*args):
    return CliRunner().invoke(main, ["review", *args], terminal_width=300)


def test_find_rateable_takes_what_why_takes(env):
    m, _ = env
    paths = lambda q: sorted(t["path"] for t in find_rateable(str(m), q))
    assert paths("Tone Kick 01") == ["KICKS/round/Tone_Kick_01.wav"]           # spaces or underscores
    assert paths("tone_kick") == ["KICKS/round/Tone_Kick_01.wav", "KICKS/round/Tone_Kick_02.wav"]
    assert paths(f"{LIB}/Tone Snare 01.wav") == ["SNARES/tight/Tone_Snare_01.wav"]   # source path
    assert paths("SLICE/round/Tone_Kick_02.wav") == ["KICKS/round/Tone_Kick_02.wav"]  # a set copy
    assert paths(str(m / "KICKS" / "round" / "Tone_Kick_01.wav")) == ["KICKS/round/Tone_Kick_01.wav"]
    assert paths("nothing like it") == []


def test_rate_stores_what_a_build_reads(env):
    m, store = env
    r = _cli("rate", "Tone Kick 01", "4")
    assert r.exit_code == 0, r.output
    assert "KICKS/round/Tone_Kick_01.wav: 4 (the next build keeps it in KICKS)" in r.output
    assert _cli("rate", "Tone Snare 01", "misfiled", "--to", "claps").exit_code == 0
    assert _cli("rate", "KICKS/round/Tone_Kick_02.wav", "1").exit_code == 0
    R = load_store(store)["ratings"]
    k = R[f"{LIB}/Tone Kick 01.wav"]
    assert (k["verdict"], k["category"], k["family"], k["out"], k["master"], k["source"]) == \
        ("keep", "KICKS", "round", "KICKS/round/Tone_Kick_01.wav", "manual", "cli")
    assert keep_pins(store) == {f"{LIB}/Tone Kick 01.wav": "KICKS", f"{LIB}/Tone Snare 01.wav": "CLAPS"}
    assert drop_set(store) == {f"{LIB}/Tone Kick 02.wav"}
    assert misfiled_map(store) == {f"{LIB}/Tone Snare 01.wav": "SNARES"}
    assert move_targets(store) == {f"{LIB}/Tone Snare 01.wav": "CLAPS"}
    assert len(load_store(store)["ratings"]) == 3
    sc = scorecard(str(m), store)
    assert sc["totals"]["rated"] == 3 and sc["categories"]["KICKS"]["keep"] == 1
    # no Live sidecar was written into the master
    assert not list(m.rglob("Ableton Folder Info"))


def test_rate_refuses_what_it_cannot_store(env):
    m, store = env
    r = _cli("rate", "Tone Kick 01", "4", "--to", "CLAPS")
    assert r.exit_code == 2 and "misfiled" in r.output
    r = _cli("rate", "Tone Kick 01", "misfiled", "--to", "NOWHERE")
    assert r.exit_code == 2 and "NOWHERE" in r.output
    r = _cli("rate", "nothing like it", "4")
    assert r.exit_code == 1 and "no file in the master" in r.output, r.output
    assert load_store(store)["ratings"] == {}


def test_a_name_that_fits_several_sounds_lists_them_and_writes_nothing(env):
    _m, store = env
    for answer in ("4", "right", "hold"):
        r = _cli("rate", "tone kick", answer)
        assert r.exit_code == 2 and "matches 2 sounds" in r.output and "Tone Kick 02.wav" in r.output and "whole path" in r.output
    assert load_store(store)["ratings"] == {}


def test_every_kind_of_answer_is_a_line_and_undo_takes_the_last_one_back(env):
    _m, store = env
    kick = f"{LIB}/Tone Kick 01.wav"
    now = lambda: {k: v[kick] for k, v in load_store(store).items() if isinstance(v, dict) and kick in v}      # noqa: E731
    was = []
    for args in (("3", "--note", "dry"), ("hold", "--note", "agreed"), ("4",), ("misfiled", "--to", "claps"), ("right",), ("1",)):
        was.append(now())
        r = _cli("rate", "Tone Kick 01", *args)
        assert r.exit_code == 0 and f"KICKS/round/Tone_Kick_01.wav: {args[0]} (" in r.output, r.output
        if args[0] == "right":
            assert filed() == {kick: "KICKS"} and not misfiled_map()
        if args[0] == "hold":
            assert agreed() == {kick}
    acts = ["rate", "hold", "rate", "misfiled", "right", "rate"]
    assert [x["act"] for x in A.check()][1:] == acts and drop_set() == {kick}
    plain = lambda entries: {k: {f: x for f, x in e.items() if f != "back"} for k, e in entries.items()}      # noqa: E731
    for before, says in zip(reversed(was), ("took back the 1 in KICKS", "took back filed right", "took back misfiled to CLAPS", "took back the 4",
                                            "took back the hold", "took back the 3")):
        r = _cli("rate", "Tone Kick 01", "undo")
        assert r.exit_code == 0 and says in r.output and plain(now()) == plain(before), (says, r.output)
    assert "Now: nothing of yours" in r.output
    assert [x["act"] for x in A.check()][1:] == acts + ["undo"] * 6                     # (the log is only added to)
    r = _cli("rate", "Tone Kick 01", "undo")
    assert r.exit_code == 1 and "no answer of yours matches" in r.output


def test_undo_says_what_counts_now(env):
    for args in (("misfiled", "--to", "CLAPS"), ("hold",), ("4",)):
        assert _cli("rate", "Tone Kick 01", *args).exit_code == 0
    assert "Now: misfiled to CLAPS in KICKS, held" in _cli("rate", "Tone Kick 01", "undo").output


def test_undo_takes_back_an_answer_whose_file_is_gone(env):
    _m, store = env
    old = f"{LIB}/Old Pack/Tone Kick 77.wav"
    log_store({"ratings": {old: dict(verdict="drop", category="KICKS", master="manual", source="cli")}})
    r = _cli("rate", "Tone Kick 77", "undo")
    assert r.exit_code == 0 and "what was said before the log" in r.output and not load_store(store)["ratings"], r.output
    assert _cli("rate", "nothing like it", "undo").exit_code == 1


def test_undo_goes_back_to_the_answer_others_followed_from(env):
    _m, store = env
    kick = f"{LIB}/Tone Kick 01.wav"
    assert _cli("rate", "Tone Kick 01", "3").exit_code == 0
    said = A.check()[-1]
    A.add("pin", said["on"], {"verdict": "keep", "category": "KICKS"}, **{"from": [said["id"]]})
    A.catch_up()
    assert keep_pins(store) == {kick: "KICKS"}
    r = _cli("rate", "Tone Kick 01", "undo")
    assert "took back the 3 in KICKS" in r.output and "nothing of yours" in r.output and not keep_pins(store)


@pytest.mark.parametrize("args", [("right", "--to", "CLAPS"), ("hold", "--to", "CLAPS"), ("3", "--to", "CLAPS"), ("undo", "--note", "x"), ("keep",), ("5",)])
def test_what_an_answer_cant_carry_is_refused(env, args):
    assert _cli("rate", "Tone Kick 01", *args).exit_code == 2 and not A.on()
