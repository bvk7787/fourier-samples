"""A sound you said is filed right: no build puts it in another category, and the rules that would are saved for later.
Every pack and file here is invented."""
from __future__ import annotations

import json
import re

import numpy as np
import pytest

from fourier.packs import answers as A
from fourier.packs import ratings, review, rules, why, why_log
from fourier.packs.curate import homes, prompts, sticky
from test_answers import h  # noqa: F401  (a fixture)
from test_same_sound import _log, lib  # noqa: F401  (a fixture)
from test_why import _row, route_one

LEAD = "/lib/SampleLibrary/Acme/Zorbl FM/Qzv 04.wav"


def test_a_listening_app_says_it_and_can_take_it_back(h):  # noqa: F811
    a = h.wav("a", 1)
    h.say("misfiled", a, {"category": "HATS"})
    h.app(("1", "a", "right", {"note": "a shaker, really"}))
    assert [act for _a, act in A.take_in()["taken"]] == ["right"]
    s = h.store()
    assert s["right"][a]["category"] == "HATS" and s["right"][a]["notes"] == "a shaker, really" and not s["ratings"] and not s["moved_out"]
    assert ratings.load_store()["right"].keys() == {a}
    h.app(("2", "a", "", {"undoes": "1"}))
    A.take_in()
    s = h.store()
    assert not s["right"] and s["ratings"][a]["verdict"] == "misfiled"


def test_the_latest_filing_wins(h):  # noqa: F811
    a = h.wav("a", 1)
    h.say("misfiled", a, {"category": "FX", "target": "PADS"})
    h.say("right", a, {"category": "PADS"})                     # (where the move put it: the move still gives it its place)
    assert h.store()["ratings"][a]["target"] == "PADS" and ratings.filed() == {a: "PADS"} and ratings.keep_pins() == {a: "PADS"}
    h.say("right", a, {"category": "FX"})
    assert not h.store()["ratings"] and ratings.filed() == {a: "FX"}
    h.say("rate", a, {"stars": 4, "category": "PADS"})          # (stars never move it)
    h.store()
    assert ratings.keep_pins() == {a: "FX"} and ratings.filed() == {a: "FX"}
    h.say("misfiled", a, {"category": "SUB"})                   # (nor does a word about somewhere else)
    h.store()
    assert ratings.filed() == {a: "FX"}
    h.say("misfiled", a, {"category": "SUB", "target": "VOX"})
    h.store()
    assert not ratings.filed() and ratings.keep_pins() == {a: "VOX"}


@pytest.mark.parametrize("on", ["pick", "copy"])
def test_an_answer_on_a_copy_is_one_on_the_pick(lib, on):  # noqa: F811
    one = {lib.paths[k] for k in ("pick", "copy", "third")}
    _log(lib, ["right"], [on], [None])                          # (_log files in SNARES, where the pick is)
    assert ratings.filed() == dict.fromkeys(one, "SNARES")
    assert lib.pool().keys() == {"pick", "other"} and lib.pool("PERC").keys() == {"other"}
    _log(lib, ["right", "misfiled>PERC"], [on, "third"], [None] * 2)
    assert not ratings.filed() and set(ratings.keep_pins().values()) == {"PERC"}
    _log(lib, ["misfiled>PERC", "right"], ["third", on], [None] * 2)
    assert ratings.filed().keys() == one and not ratings.keep_pins() and "pick" in lib.pool()
    _log(lib, ["right", "drop"], [on, "third"], [None, "PERC"])
    assert lib.pool().keys() == {"other"}                       # (filed right, and then not wanted)


def test_the_latest_filing_wins_whichever_copies_the_answers_are_on(lib):  # noqa: F811
    rng = np.random.default_rng(5)
    kinds = ["keep", "good", "fine", "drop", "misfiled", "misfiled>PERC", "right", "right"]
    for _ in range(400):
        said = [kinds[i] for i in rng.integers(len(kinds), size=rng.integers(1, 7))]
        on = [("pick", "copy", "third")[i] for i in rng.integers(3, size=len(said))]
        _log(lib, said, on, [("SNARES", "FX", "PERC")[i] for i in rng.integers(3, size=len(said))])
        last = next((a for a in reversed(said) if a in ("right", "misfiled", "misfiled>PERC")), None)
        pins, files = set(ratings.keep_pins().values()), {lib.paths[k] for k in ("pick", "copy", "third")}
        if last == "right":
            assert ratings.filed() == dict.fromkeys(files, "SNARES") and pins <= {"SNARES"}, (said, on)
            assert not files & {lib.paths[k] for k in lib.pool("PERC")}, (said, on)
        elif last == "misfiled>PERC" and said[-1] == last:
            assert not ratings.filed() and pins == {"PERC"}, (said, on)


def test_the_rules_keep_their_say_and_lose_the_sound(monkeypatch):
    row = _row(LEAD, cats='["Tone Leads & MidHiKeys"]', tags='["Pad"]')
    monkeypatch.setattr(ratings, "filed", lambda: {LEAD: "SYNTH"})
    assert route_one(row, monkeypatch)[1] == "SYNTH"
    monkeypatch.setattr(rules, "NEVER_IN", {"SYNTH": "Zorbl FM/"})
    got = route_one(row, monkeypatch)
    assert got[:3] == ("filed", "SYNTH", ["never_in", "PADS"])
    assert why._said(got[0], got[2]) == "you said it's filed right (never_in would have it in PADS)"
    monkeypatch.setattr(rules, "NEVER_IN", {})
    monkeypatch.setattr(ratings, "filed", lambda: {LEAD: "SUB"})
    assert route_one(row, monkeypatch)[:2] == ("filed", "SUB")          # (where no rule ever offered it)
    gong = _row("/lib/SampleLibrary/Acme/Zorbl FM/Kalimba 04.wav", cats='["Tone Leads & MidHiKeys"]')
    monkeypatch.setattr(ratings, "filed", lambda: {gong.path: "SYNTH"})
    assert route_one(gong, monkeypatch)[:3] == ("filed", "SYNTH", ["override", "ACOUSTIC"])


def test_a_byte_copy_stays_with_it_and_names_the_rule(monkeypatch):
    monkeypatch.setattr(prompts, "embed_text", lambda t: np.ones(512, dtype="float32"))
    rows = [_row(LEAD.replace("04", n), cats='["Tone Leads & MidHiKeys"]') for n in ("04", "05")]
    rows[1].id = 2
    monkeypatch.setattr(rules, "NAME_RESERVED", [(("qzv 04",), "PADS")])
    monkeypatch.setattr(ratings, "filed", lambda: dict.fromkeys([r.path for r in rows], "SYNTH"))
    routes: dict = {}
    got, *_ = homes.route_rows(rows, np.ones((2, 512), "float32") / np.sqrt(512), {1: 0, 2: 1}, log=lambda *a: None, routes=routes)
    assert got == {1: "SYNTH", 2: "SYNTH"} and [r[:3] for r in routes.values()] == [["filed", "SYNTH", ["reserved", "PADS"]]] * 2


def test_no_rule_of_selection_takes_it_or_refuses_it_for_its_name(lib, monkeypatch):  # noqa: F811
    monkeypatch.setattr(rules, "NAME_RESERVED", [(("zorbl", "qwix", "quabble"), "PERC")])
    assert not lib.pool() and "pick" in lib.pool("PERC")
    _log(lib, ["right"], ["pick"], [None])
    assert lib.pool().keys() == {"pick"} and "pick" not in lib.pool("PERC")
    monkeypatch.setattr(rules, "NAME_RESERVED", [])
    monkeypatch.setattr(rules, "NEVER_IN", {"SNARES": re.escape("Acme/P1/")})
    assert "pick" in lib.pool()


def test_ten_disagreements_are_saved_strongest_first(h, monkeypatch):  # noqa: F811
    master = h.tmp / "master"
    paths = [h.wav(f"s{i}.wav", i) for i in range(10)]
    hats = [h.wav(f"h{i}.wav", 20 + i) for i in range(3)]
    h.master({"SNARES": [{"src": p, "out": f"f/{i}.wav"} for i, p in enumerate(paths) if i != 7], "HATS": [{"src": p, "out": f"f/{i}.wav"} for i, p in enumerate(hats)]})
    man = json.loads((master / "manifest.json").read_text())
    vec = lambda d: np.array([np.cos(d), np.sin(d)], "float32")         # noqa: E731
    vecs = {**{p: vec(.12 * i) for i, p in enumerate(paths)}, **{p: vec(1.5) for p in hats}}
    monkeypatch.setattr(review, "_load_vectors", lambda srcs: {s: vecs[s] for s in srcs})
    monkeypatch.setattr(sticky, "_sample_ids", lambda srcs: {s: i for i, s in enumerate([*paths, *hats], 1) if s in set(srcs)})
    monkeypatch.setattr(ratings, "one_sounds", dict)
    h.say("hold", paths[0])
    h.store()
    review.save_second_opinions(master, man)
    assert not why_log.folder(master).exists()                          # nothing is filed right: nothing is written
    for p in [*paths, hats[0]]:
        h.say("right", p, {"category": "HATS" if p in hats else "SNARES"})
    A.keep_guesses({paths[9]: {"category": "SNARES", "other": "HATS", "margin": .5}})
    h.store()
    assert paths[9] not in ratings.misfiled_map()                       # (the detector's guess gives way)
    why_log.write_routes(master, {**{i: ["filed", "SNARES", ["votes", "HATS"]] for i in range(1, 10)}, 10: ["votes", "SNARES"], 11: ["filed", "HATS", None]})
    review.save_second_opinions(master, man)
    got = why_log.read(master, review.SECOND_OPINIONS)
    assert got["generated"] == man["generated"] and [d["sound"] for d in got["sounds"]] == paths[::-1]
    first, low = got["sounds"][0], got["sounds"][-1]
    assert (first["rule"], first["wants"], first["filed"], first["out"]) == ("detector", "HATS", "SNARES", "SNARES/f/9.wav")
    assert first["margin"] > 0 > low["margin"] and got["sounds"][2]["out"] is None and low["rule"] == "votes"
    h.say("clear", paths[9], {})
    h.store()
    review.save_second_opinions(master, man)
    assert len(why_log.read(master, review.SECOND_OPINIONS)["sounds"]) == 9
