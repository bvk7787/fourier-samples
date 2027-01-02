"""Why each sound changed between two builds (packs/changes.py, `fourier diff --record`)."""
import json

import numpy as np
import pytest

from fourier.packs import changes as C

LIB = "/l/SampleLibrary/"


def _m(**cats):
    return {"generated": "2000-01-25T10:00:00", "categories": {
        c: {"entries": [dict(src=f"{LIB}V/{s}.wav", family=f, out=f"{f}/{s}.wav", band=None) for f, ss in fams.items() for s in ss]} for c, fams in cats.items()}}


def _said(rated=None, held=(), decisions=None, **more):
    return C.Said(dict(taught={f"{LIB}V/{s}.wav": dict(stars=n, category=c, rated_at="2000-01-02T00:00") for s, (n, c) in (rated or {}).items()},
                       held={f"{LIB}V/{s}.wav": {"since": "2000-01-03T00:00"} for s in held}, ratings=more.get("ratings", {})), decisions)


def _rec(old, new, said=None, why=None, vectors=None):
    left = {f"{LIB}V/{k}.wav": v for k, v in (why or {}).items()}
    r = C.record(old, new, said or _said(), lambda cat, s: left.get(s), vectors)
    return r, {(x["change"], x["path"][2:-4]): (x["reason"], x["other"][2:-4]) for x in r["rows"]}


def test_a_low_one_leaves_and_one_sound_takes_its_place():
    r, got = _rec(_m(KICKS={"a": ["k1", "k2"]}), _m(KICKS={"a": ["k1", "k3"]}), _said({"k2": (2, "KICKS")}))
    assert got == {("out", "k2"): ("disliked", "k3"), ("in", "k3"): ("takes the place", "k2")} and not r["back"]
    # a copy of one you rated low says so by the list that bars it
    _, got = _rec(_m(KICKS={"a": ["k1", "k2"]}), _m(KICKS={"a": ["k1", "k3"]}), why={"k2": ("never_pick", None)})
    assert got["out", "k2"][0] == "disliked"


def test_what_you_decided_is_the_reason_before_a_rating():
    """(a trial's decisions are what its settings did, and a 2 that only a setting took out left for the setting)"""
    decided = {("out", "KICKS", "V/k2.wav"): ("2000-01-04", "the trial's X=1"), ("in", "KICKS", "V/k3.wav"): ("2000-01-04", "the trial's X=1")}
    _, got = _rec(_m(KICKS={"a": ["k1", "k2"]}), _m(KICKS={"a": ["k1", "k3"]}), _said({"k2": (2, "KICKS"), "k3": (4, "KICKS")}, decisions=decided))
    assert got == {("out", "k2"): ("decided", "k3"), ("in", "k3"): ("decided", "k2")}


def test_a_rounds_swap_says_what_each_side_added():
    src_of = lambda d: d[-1] if isinstance(d, list) else None       # noqa: E731
    why = {"k2": ("round", ["nearest to 9 sounds", f"{LIB}V/k9.wav"]), "k3": ("round", ["nearest to 4 sounds", f"{LIB}V/lost.wav"])}
    r = C.record(_m(KICKS={"a": ["k1", "k2", "k3"]}), _m(KICKS={"a": ["k1", "k9", "k8"]}), _said(),
                 lambda cat, s: why.get(s.split("/")[-1][:-4]), None, src_of)
    got = {(x["change"], x["path"][2:-4]): (x["reason"], x["evidence"], x["other"][2:-4]) for x in r["rows"]}
    assert got["in", "k9"] == ("improvement round", "nearest to 9 sounds", "k2") and got["out", "k2"] == ("improvement round", "nearest to 9 sounds", "k9")
    # (a later step took the round's choice out again, and another sound has the place)
    assert got["out", "k3"][0] == "improvement round" and got["in", "k8"][::2] == ("takes the place", "k3") and not r["back"]


def test_a_side_effect_is_put_back_and_only_as_many_fill_in_as_left_for_a_reason():
    old, new = _m(FX={"a": ["low", "same", "gone"]}), _m(FX={"a": ["same", "x", "y"]})
    r, got = _rec(old, new, _said({"low": (1, "FX")}), {"gone": ("over_budget", None)})
    assert got["out", "low"][0] == "disliked" and got["out", "gone"][0] == "put back" and r["back"] == {"FX": 1}
    assert sorted(got[k][0] for k in got if k[0] == "in") == ["side effect", "takes the place"]
    assert got["out", "gone"][1] in ("x", "y") and got["in", got["out", "gone"][1]] == ("side effect", "gone")


def test_a_liked_a_held_and_a_decided_sound_come_in_and_the_pick_most_like_each_gives_way():
    v = {"liked": [1, 0, 0], "held": [0, 1, 0], "yes": [0, 0, 1], "a": [1, .1, 0], "b": [0, 1, .1], "c": [.1, 0, 1]}
    vec = lambda srcs: {s: np.array(v[s.split("/")[-1][:-4]], float) / np.linalg.norm(v[s.split("/")[-1][:-4]]) for s in srcs}     # noqa: E731
    r, got = _rec(_m(PADS={"f": ["a", "b", "c"]}), _m(PADS={"f": ["liked", "held", "yes"]}),
                  _said({"liked": (4, "PADS")}, held=["held"], decisions={("in", "PADS", "V/yes.wav"): ("2000-01-04", "agreed swap")}), vectors=vec)
    assert {k[1]: got[k] for k in got if k[0] == "in"} == {"liked": ("liked", "a"), "held": ("held", "b"), "yes": ("decided", "c")}
    assert all(got["out", s][0] == "replaced" for s in "abc") and not r["back"]
    # a 4 you gave it as another kind of sound is no reason to have it here
    _, got = _rec(_m(PADS={"f": ["a"]}), _m(PADS={"f": ["liked"]}), _said({"liked": (4, "FX")}))
    assert got["out", "a"][0] == "put back"


def test_a_move_you_asked_for_is_misfiled_on_both_sides():
    src = f"{LIB}V/m.wav"
    said = _said(ratings={src: dict(verdict="misfiled", category="FX", target="SUB", rated_at="2000-01-05T00:00")})
    r, got = _rec(_m(FX={"f": ["m", "n"]}, SUB={"s": ["s1"]}), _m(FX={"f": ["n"]}, SUB={"s": ["s1", "m"]}), said)
    assert [(x["category"], x["change"], x["reason"]) for x in r["rows"]] == [("FX", "out", "misfiled"), ("SUB", "in", "misfiled")] and not r["back"]


def test_a_sound_far_from_every_pick_fills_a_gap():
    rng = np.random.default_rng(0)
    base = {f"{LIB}V/k{i}.wav": np.r_[1, rng.normal(0, .05, 8)] for i in range(40)}
    base |= {f"{LIB}V/far.wav": np.r_[0, 1, np.zeros(7)], f"{LIB}V/near.wav": np.r_[1, rng.normal(0, .02, 8)]}
    vec = lambda srcs: {s: base[s] / np.linalg.norm(base[s]) for s in srcs}     # noqa: E731
    ks = [f"k{i}" for i in range(40)]
    for new, reason in (("far", "fills a gap"), ("near", "side effect")):
        r, got = _rec(_m(PERC={"f": ks}), _m(PERC={"f": [*ks[1:], new]}), vectors=vec)
        assert got["in", new][0] == reason and got["out", "k0"][0] == ("replaced" if new == "far" else "put back")


def test_growth_and_your_own_sounds_hide_no_side_effect():
    # the liked ones fit where the category grew, so the three that left didn't leave for them
    rated = {f"l{i}": (4, "FX") for i in range(3)}
    r, got = _rec(_m(FX={"f": ["k", "a", "b", "c"]}), _m(FX={"f": ["k", "l0", "l1", "l2", "x", "y", "z"]}), _said(rated))
    assert r["back"] == {"FX": 3} and all(got["in", f"l{i}"] == ("liked", "") for i in range(3))
    # one you rated 4 or hold is put back, whatever came in
    for said in (_said({"new": (4, "FX"), "mine": (4, "FX")}), _said({"new": (4, "FX")}, held=["mine"])):
        r, got = _rec(_m(FX={"f": ["mine", "k"]}), _m(FX={"f": ["new", "k"]}), said)
        assert got["out", "mine"][0] == "put back" and got["in", "new"][0] == "liked"
    # each sound gets one row
    assert len(r["rows"]) == 2


def test_a_copy_counts_only_when_the_other_one_is_in_the_build():
    old, new = _m(FX={"f": ["a", "b"]}), _m(FX={"f": ["b", "c"]})
    for other, reason in (("b", "duplicate"), ("c", "put back"), ("nowhere", "put back")):
        r = C.record(old, new, _said(), lambda c, s: ("copy", 7), None, lambda d, o=other: f"{LIB}V/{o}.wav")     # noqa: B023
        assert {x["reason"] for x in r["rows"] if x["change"] == "out"} == {reason}


def test_a_sound_that_only_moved_is_put_back_unless_you_said_where_it_goes():
    old, new = _m(FX={"f": ["a", "k"]}, SUB={"s": ["s"]}), _m(FX={"f": ["k", "x"]}, SUB={"s": ["s", "a"]})
    for why in (("dup_source", "SUB"), ("homed_elsewhere", "SUB"), None):
        r, got = _rec(old, new, _said({"a": (2, "FX")}), {"a": why})
        assert r["back"] == {"FX": 1} and "now in SUB" in next(x["evidence"] for x in r["rows"] if x["category"] == "FX" and x["change"] == "out")
    # (another category it was in doesn't make it a copy of one that hadn't it)
    third = _m(FX={"f": ["a", "k"]}, PADS={"p": ["a", "q"]}, SUB={"s": ["s"]})
    assert _rec(third, _m(FX={"f": ["k", "x"]}, PADS={"p": ["q", "y"]}, SUB={"s": ["s", "a"]}),
                why={"a": ("dup_source", "SUB")})[0]["back"] == {"FX": 1, "PADS": 1}
    # it was in both, and one of them let it go
    both = _m(FX={"f": ["a", "k"]}, SUB={"s": ["s", "a"]})
    assert not _rec(both, _m(FX={"f": ["k", "x"]}, SUB={"s": ["s", "a"]}), why={"a": ("dup_source", "SUB")})[0]["back"]


def test_what_you_said_after_the_build_is_no_reason_for_it():
    store = dict(taught={f"{LIB}V/a.wav": dict(stars=2, category="FX", rated_at="2000-02-01T00:00:00+00:00")})
    for made, reason in (("2000-01-25T10:00:00Z", "put back"), ("2000-02-02T10:00:00Z", "disliked")):
        r = C.record(_m(FX={"f": ["a"]}), _m(FX={"f": ["b"]}), C.Said(store, None, made), lambda *a: None)
        assert next(x["reason"] for x in r["rows"] if x["change"] == "out") == reason


def test_near_twins_fill_one_gap_between_them():
    rng = np.random.default_rng(0)
    base = {f"{LIB}V/k{i}.wav": np.r_[1, rng.normal(0, .05, 8)] for i in range(40)} | {f"{LIB}V/far{i}.wav": np.r_[0, 1, rng.normal(0, .01, 7)] for i in range(4)}
    vec = lambda srcs: {s: base[s] / np.linalg.norm(base[s]) for s in srcs}     # noqa: E731
    r, got = _rec(_m(PERC={"f": [f"k{i}" for i in range(40)]}), _m(PERC={"f": [*[f"k{i}" for i in range(4, 40)], *[f"far{i}" for i in range(4)]]}), vectors=vec)
    assert sum(v[0] == "fills a gap" for v in got.values()) == 1 and r["back"] == {"PERC": 3}


def test_a_size_you_decided_is_a_cut_and_one_you_didnt_is_not():
    old, new = _m(FX={"f": ["a", "b", "c"]}), _m(FX={"f": ["a"]})
    assert _rec(old, new, _said(decisions={("smaller", "FX", ""): ("2000-01-06", "smaller")}))[0]["back"] == {}
    assert _rec(old, new)[0]["back"] == {"FX": 2}
    assert _rec(old, new, _said(decisions={("larger", "FX", ""): ("2000-01-06", "grow")}))[0]["back"] == {"FX": 2}


def test_folder_names_follow_the_same_rule():
    old, new = _m(FX={"dark": ["a", "b"]}), _m(FX={"bright": ["a", "b"]})
    assert _rec(old, new)[0]["folders"][0]["reason"] == "put back"
    assert _rec(old, new, _said(decisions={("rename", "FX", "dark"): ("2000-01-06", "it's bright")}))[0]["folders"][0]["reason"] == "decided"
    old, new = _m(FX={"djembe-dark": ["a", "b"]}), _m(FX={"bright": ["a", "b"]})
    assert _rec(old, new)[0]["folders"][0]["reason"] == "not true any more"


def test_more_than_the_most_to_put_back_fails():
    r, _ = _rec(_m(FX={"f": [f"a{i}" for i in range(6)]}, SUB={"f": ["s"]}), _m(FX={"f": [f"b{i}" for i in range(6)]}, SUB={"f": ["t"]}))
    assert C.failures(r) == ["FX: 6 to put back, and 5 is the most"] and not C.failures(r, 6)
    assert "**Fails:**" in C.format_record(r, _m(), _m())


def test_the_command_reads_two_builds_and_exits_1_when_it_fails(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from fourier.cli import main
    from fourier.packs import ratings
    from helpers import empty_library
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    empty_library(tmp_path / "home")
    for n, doc in (("old", _m(FX={"f": [f"a{i}" for i in range(6)]})), ("new", _m(FX={"f": [f"b{i}" for i in range(6)]}))):
        (tmp_path / n).mkdir()
        (tmp_path / n / "manifest.json").write_text(json.dumps(doc))
    monkeypatch.setattr(C, "_time", lambda t: 0)       # (rated before the build)
    ratings.teach([(f"{LIB}V/a{i}.wav", 2, "FX") for i in range(6)])
    (tmp_path / "d.tsv").write_text("2000-01-06\tout\tFX\tV/a0.wav\tagreed\n")
    run = lambda *a: CliRunner().invoke(main, ["--db", str(tmp_path / "l.db"), "diff", str(tmp_path / "old"), str(tmp_path / "new"), *a])     # noqa: E731
    out = run("--record", "--decisions", str(tmp_path / "d.tsv"), "--out", str(tmp_path / "r.tsv"))
    assert out.exit_code == 0 and "you rated it 2" in out.output and len((tmp_path / "r.tsv").read_text().splitlines()) == 13
    ratings.teach([(f"{LIB}V/a{i}.wav", 4, "FX") for i in range(6)])
    assert run("--record").exit_code == 1 and "| FX | 6 | 6 | 0 | 6 |" in run("--summary").output
    (tmp_path / "d.tsv").write_text("yesterday\tFX\tx\ty\n")
    assert "expected a date" in " ".join(run("--record", "--decisions", str(tmp_path / "d.tsv")).output.split()) and run("--out", "x").exit_code == 2
    assert not (tmp_path / "l.db").exists() and run("--record", "--summary").exit_code == 2       # (it only reads)


@pytest.mark.parametrize("n", [0, 3])
def test_two_of_the_same_build_have_nothing_to_say(n):
    m = _m(FX={"f": [f"a{i}" for i in range(n)]})
    assert C.record(m, m, _said(), lambda *a: None) == dict(rows=[], back={}, folders=[])


def test_a_copy_of_one_whose_library_folder_was_renamed_is_still_a_copy():
    old, new = _m(FX={"f": ["a", "b"]}), _m(FX={"f": ["b", "c"]})
    old["categories"]["FX"]["entries"][1]["out_md5"] = new["categories"]["FX"]["entries"][0]["out_md5"] = "m"
    kept = new["categories"]["FX"]["entries"][0]["src"] = f"{LIB}Vnew/b.wav"
    r = C.record(old, new, _said(), lambda cat, s: ("copy", kept), src_of=lambda d: d)
    assert [(x["change"], x["reason"]) for x in r["rows"]] == [("out", "duplicate"), ("in", "takes the place")] and not r["back"]
