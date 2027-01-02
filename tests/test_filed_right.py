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
    assert not s["right"] and a in s["misfiled"]


def test_the_latest_filing_wins(h):  # noqa: F811
    a = h.wav("a", 1)
    h.say("misfiled", a, {"category": "FX", "target": "PADS"})
    h.say("right", a, {"category": "PADS"})                     # (where the move put it: the move still gives it its place)
    assert h.store()["misfiled"][a]["target"] == "PADS" and ratings.filed() == {a: "PADS"} and ratings.pinned() == {a: "PADS"}
    h.say("right", a, {"category": "FX"})
    assert not h.store()["misfiled"] and ratings.filed() == {a: "FX"}
    h.say("rate", a, {"stars": 4, "category": "PADS"})          # (stars never move it)
    h.store()
    assert ratings.pinned() == {a: "FX"} and ratings.filed() == {a: "FX"}
    h.say("misfiled", a, {"category": "SUB"})                   # (nor does a word about somewhere else)
    h.store()
    assert ratings.filed() == {a: "FX"}
    h.say("misfiled", a, {"category": "SUB", "target": "VOX"})
    h.store()
    assert not ratings.filed() and ratings.pinned() == {a: "VOX"}


@pytest.mark.parametrize("on", ["pick", "copy"])
def test_an_answer_on_a_copy_is_one_on_the_pick(lib, on):  # noqa: F811
    one = {lib.paths[k] for k in ("pick", "copy", "third")}
    _log(lib, ["right"], [on], [None])                          # (_log files in SNARES, where the pick is)
    assert ratings.filed() == dict.fromkeys(one, "SNARES")
    assert lib.pool().keys() == {"pick", "other"} and lib.pool("PERC").keys() == {"other"}
    _log(lib, ["right", "misfiled>PERC"], [on, "third"], [None] * 2)
    assert not ratings.filed() and set(ratings.pinned().values()) == {"PERC"}
    _log(lib, ["misfiled>PERC", "right"], ["third", on], [None] * 2)
    assert ratings.filed().keys() == one and not ratings.pinned() and "pick" in lib.pool()
    _log(lib, ["right", "1"], [on, "third"], [None, "PERC"])
    assert lib.pool().keys() == {"other"}                       # (filed right, and then not wanted)


def test_what_stands_is_what_a_build_reads_whichever_copies_the_answers_are_on(lib):  # noqa: F811
    files = [lib.paths[k] for k in ("pick", "copy", "third")]
    for acts, on, says in ((["4", "2"], ["pick", "copy"], "2 in SNARES"), (["2", "4"], ["pick", "copy"], "4 in SNARES"),
                           (["right", "misfiled>PERC"], ["pick", "copy"], "moved from SNARES to PERC"), (["3", "right"], ["copy", "pick"], "3, filed right in SNARES")):
        _log(lib, acts, on, [None] * 2)
        assert ratings.standing(files) == says


def test_the_latest_filing_wins_whichever_copies_the_answers_are_on(lib):  # noqa: F811
    rng = np.random.default_rng(5)
    kinds = ["4", "3", "2", "1", "misfiled", "misfiled>PERC", "right", "right"]
    for _ in range(400):
        said = [kinds[i] for i in rng.integers(len(kinds), size=rng.integers(1, 7))]
        on = [("pick", "copy", "third")[i] for i in rng.integers(3, size=len(said))]
        _log(lib, said, on, [("SNARES", "FX", "PERC")[i] for i in rng.integers(3, size=len(said))])
        last = next((a for a in reversed(said) if a in ("right", "misfiled", "misfiled>PERC")), None)
        pins, files = set(ratings.pinned().values()), {lib.paths[k] for k in ("pick", "copy", "third")}
        if last == "right":
            assert ratings.filed() == dict.fromkeys(files, "SNARES") and pins <= {"SNARES"}, (said, on)
            assert not files & {lib.paths[k] for k in lib.pool("PERC")}, (said, on)
        elif last == "misfiled>PERC" and said[-1] == last:
            low = next((a for a in reversed(said) if a in "1234"), "4") in "12"         # (then it's filed there, with no place of its own)
            assert set(ratings.filed().values()) == ({"PERC"} if low else set()) and pins == (set() if low else {"PERC"}), (said, on)


def test_the_rules_keep_their_say_and_lose_the_sound(monkeypatch):
    row = _row(LEAD, cats='["Tone Leads & MidHiKeys"]', tags='["Pad"]')
    monkeypatch.setattr(ratings, "filed", lambda: {LEAD: "SYNTH"})
    assert route_one(row, monkeypatch)[1] == "SYNTH"
    monkeypatch.setattr(rules, "NAME_RESERVED", [(("qzv 04",), "PADS")])
    got = route_one(row, monkeypatch)
    assert got[:3] == ("filed", "SYNTH", ["reserved", "PADS"])
    assert why._said(got[0], got[2]) == "you said it's filed right (reserved would have it in PADS)"
    monkeypatch.setattr(rules, "NAME_RESERVED", [])
    monkeypatch.setattr(ratings, "filed", lambda: {LEAD: "SUB"})
    assert route_one(row, monkeypatch)[:2] == ("filed", "SUB")          # (where no rule ever offered it)
    gong = _row("/lib/SampleLibrary/Acme/Zorbl FM/Kalimba 04.wav", cats='["Tone Leads & MidHiKeys"]')
    monkeypatch.setattr(ratings, "filed", lambda: {gong.path: "SYNTH"})
    assert route_one(gong, monkeypatch)[:3] == ("filed", "SYNTH", ["override", "ACOUSTIC"])


def test_a_byte_copy_stays_with_it(monkeypatch):
    monkeypatch.setattr(prompts, "embed_text", lambda t: np.ones(512, dtype="float32"))
    rows = [_row(LEAD.replace("04", n), cats='["Tone Leads & MidHiKeys"]') for n in ("04", "05")]
    rows[1].id = 2
    monkeypatch.setattr(rules, "NAME_RESERVED", [(("qzv 04",), "PADS")])
    monkeypatch.setattr(ratings, "filed", lambda: dict.fromkeys([r.path for r in rows], "SYNTH"))
    routes: dict = {}
    got, *_ = homes.route_rows(rows, np.ones((2, 512), "float32") / np.sqrt(512), {1: 0, 2: 1}, log=lambda *a: None, routes=routes)
    assert got == {1: "SYNTH", 2: "SYNTH"} and [r[:3] for r in routes.values()] == [["filed", "SYNTH", [rule, "PADS"]] for rule in ("reserved", "twin")]


LOOP = dict(classes='["Loop"]', duration_s=7.742, ableton_tags='["Drum Loop"]', bpm=124.0)
# what its own category would refuse it for: (category, its path, its columns, the category's settings, a library rule, the reason)
KIND = {
    "noise word": ("PADS", "Acme/Zorbl/Qzv 1.wav", {}, {"noise": "qzv"}, {}, "noise_named"),
    "reserved name": ("PADS", "Acme/Zorbl/Qzv 1.wav", {}, {}, {"rules.NAME_RESERVED": [(("qzv",), "SUB")]}, None),
    "reserved name, a phrase": ("PHRASES", "Acme/Music Loops/Loop_124_C_Qzv.wav", LOOP | dict(ableton_tags=None), {}, {"rules.NAME_RESERVED": [(("qzv",), "SUB")]}, None),
    "never in": ("PADS", "Acme/Zorbl/Qzv 1.wav", {}, {}, {"rules.NEVER_IN": {"PADS": "Zorbl"}}, "never_here"),
    "never in, a phrase": ("PHRASES", "Acme/Music Loops/Loop_124_C_Qzv.wav", LOOP | dict(ableton_tags=None), {}, {"rules.NEVER_IN": {"PHRASES": "Qzv"}}, "never_here"),
    "no phrase": ("PHRASES", "Acme/Zorbl/Qzv 1.wav", LOOP | dict(ableton_tags=None), {}, {}, None),
    "a phrase elsewhere": ("SUB", "Acme/Bass Loops/Loop_124_C_Qzv.wav", LOOP | dict(ableton_tags=None, duration_s=3.871), {}, {}, None),
    "a loop": ("SNARES", "Acme/Zorbl/Qzv 1.wav", dict(ableton_tags='["Drum Loop"]', duration_s=1.0), {}, {}, "loop_gated"),
    "no drum loop": ("DRUMLOOPS", "Acme/Zorbl/Qzv 1.wav", LOOP | dict(ableton_tags='["Lead"]', harmonicity=0.2), {}, {}, "nondrum_gated"),
    "the pack's home": ("PADS", "Acme/Zorbl/Qzv 1.wav", {}, {}, {"gate.PACK_HOME": {"Acme": "SUB"}}, "pack_homed"),
    "a wave": ("SYNTH", "Acme/Wavetables/Qzv 1.wav", dict(duration_s=0.02), {}, {}, "wave_out"),
    "a wave named for it": ("ACOUSTIC", "Acme/Wavetables/Kalimba 1.wav", dict(duration_s=0.02), {}, {}, "wave_out"),
    "too tonal": ("DRUMLOOPS", "Acme/Zorbl/Qzv 1.wav", LOOP | dict(harmonicity=0.9), {"phrases": ["yes"], "anti": ["no"]}, {}, "too_harmonic"),
    "no wave": ("WAVES", "Acme/Zorbl/Qzv 1.wav", dict(duration_s=0.5), {}, {}, None),
    "a tempo in its name": ("SYNTH", "Acme/Zorbl/Qzv 124bpm.wav", dict(duration_s=3.0), {}, {}, "bpm_named"),
    "a loop folder": ("PADS", "Acme/Synth Loops/Qzv 1.wav", dict(duration_s=6.0), {}, {}, "loop_folder"),
    "no stab": ("STABS", "Acme/Zorbl/Qzv 1.wav", dict(duration_s=0.5), {}, {}, "not_stab_named"),
    "no scratch": ("FX", "Acme/Zorbl/Qzv 1.wav", {}, {"scratch_names": True}, {}, "not_scratch_named"),
    "another drum's name": ("PERC", "Acme/Zorbl/Snare 1.wav", dict(duration_s=0.3, categories='["Perc Snares"]', ableton_tags='["Snare Hit"]'), {}, {}, "named_elsewhere"),
    "another instrument": ("ACOUSTIC", "Acme/Zorbl/Qzv 1.wav", dict(onset_rate_hz=0.2), {}, {}, None),
    "no keyboard": ("PIANO", "Acme/Zorbl/Qzv 1.wav", dict(onset_rate_hz=0.2, chroma_concentration=3.0), {}, {}, None),
    "a wind, not keys": ("PIANO", "Acme/Zorbl/Flute C3.wav", dict(onset_rate_hz=0.2, chroma_concentration=3.0), {}, {}, None),
    "an instrument pack": ("PADS", "Acme/Zorbl/Qzv 1.wav", {}, {}, {"gate.INST_ROUTED_PACKS": re.compile("Acme")}, None),
    "what it excludes": ("PADS", "Acme/Zorbl/Qzv 1.wav", {}, {"exclude_phrases": ["yes"], "exclude_anti": ["no"]}, {}, "excluded"),
    "CLAP": ("PADS", "Acme/Zorbl/Qzv 1.wav", {}, {"phrases": ["no"], "anti": ["yes"]}, {}, "gated_out"),
}


@pytest.mark.parametrize("name", KIND)
def test_no_check_of_what_kind_it_is_keeps_it_out_of_its_own_category(monkeypatch, name):
    from fourier.packs.curate import gate
    from fourier.packs.curate_config import CATEGORIES
    from tests.regressions import test_curate_regressions as sel
    category, rel, columns, settings, library, reason = KIND[name]
    monkeypatch.setattr(prompts, "embed_text", lambda t: np.eye(8, dtype="float32")[1 if "no" in t.split() else 0])
    for where, value in library.items():
        module, attr = where.split(".")
        monkeypatch.setattr({"rules": rules, "gate": gate}[module], attr, value)
    r = sel._row(1, "Acme", "x.wav")
    vars(r).update({"rel_path": rel, "path": f"/lib/SampleLibrary/{rel}", "filename": rel.rpartition("/")[2], "categories": None, **columns})
    cfg, emb = {**CATEGORIES[category], **settings}, np.eye(8, dtype="float32")[:1]
    if category == "PIANO":
        cfg["clap_min"] = 2.0

    def pool(filed):
        out: dict = {}
        monkeypatch.setattr(ratings, "filed", lambda *a: filed)
        rec, *_ = gate._select_records([r], cfg, emb, {1: 0}, homes={1: category}, support={}, category=category, why=out, prev={r.path})
        return rec, out
    rec, out = pool({})
    assert not rec and (out.get(reason) if reason else sum(map(len, out.values())) == 1), out
    rec, out = pool({r.path: category})
    assert [d["path"] for d in rec] == [r.path], out
    r.is_clipped, r.rel_path = 1, r.rel_path                    # (its quality still can)
    if category != "DRUMLOOPS":
        assert not pool({r.path: category})[0]


def test_the_ear_cant_call_it_something_else():
    from types import SimpleNamespace
    from fourier.packs.curate import listen
    g = lambda filed: SimpleNamespace(rec=[dict(id=i, path=p) for i, p in enumerate("ab")], category="CLAPS", stats={}, why={}, filed=filed)      # noqa: E731
    out = {0: ("sounds_like", "rim"), 1: ("sounds_like", "rim")}
    some = g({"a": "CLAPS"})
    listen._leave_out(some, out)
    assert [d["path"] for d in some.rec] == ["a"]
    some = g({"a": "CLAPS"})
    listen._leave_out(some, {0: ("same_patch", 1)})             # (one of its patch is enough)
    assert [d["path"] for d in some.rec] == ["b"]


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


def test_a_star_and_a_filing_stand_side_by_side(h):  # noqa: F811
    a = h.wav("a", 1)
    h.app(("1", "a", "right", {}), ("2", "a", "3", {}), ("3", "a", "4", {"undoes": "2"}), ("4", "a", "right", {"undoes": "1", "shown": "SNARES"}))
    A.take_in()
    s = h.store()
    assert ratings.filed() == {a: "SNARES"} and s["ratings"][a]["stars"] == 4 and ratings.pinned() == {a: "SNARES"}
    h.app(("5", "a", "", {"undoes": "4"}))                      # (undo names the filing alone, and the star stays)
    A.take_in()
    assert not h.store()["right"] and ratings.pinned() == {a: "HATS"}


def test_a_sound_asked_again_is_never_a_filing_and_a_filing_answers_no_star(h):  # noqa: F811
    a = h.wav("a", 1)
    h.app(("1", "a", "right", {"why": "again"}))
    assert not A.take_in()["taken"] and not h.store()["right"]
    h.app(("2", "a", "1", {"hash": "feedfeedfeedfeed"}))
    import os
    os.utime(a, (4e9, 4e9))
    h.app(("3", "a", "right", {}))
    assert [x["id"] for x, _why in A.take_in()["waiting"]] == ["2"]
    h.app(("4", "a", "1", {"t": "2099-01-01T00:00:00+00:00", "hash": h.hash("a")}))
    assert not A.take_in()["waiting"]


def test_not_sure_is_skipped_and_never_asks_for_the_library(h, monkeypatch):  # noqa: F811
    h.wav("a", 1)
    h.say("hold", str(h.lib / "a"))

    def away():
        raise A.Stop(["the library is away"])
    monkeypatch.setattr(A, "_library_away", away)
    h.app(("1", "a", None, {}), ("2", "a", "", {"why": "filing"}))
    told = A.take_in()
    assert not told["taken"] and not told["waiting"] and not told["unread"] and len(A.check()) == 2
    h.app(("3", "a", "right", {}))                              # (an answer still does)
    with pytest.raises(A.Stop, match="away"):
        A.take_in()


def test_why_it_moved_is_its_filing():
    from fourier.packs import changes
    from test_changes import LIB, _m
    said = changes.Said({"right": {f"{LIB}V/a.wav": dict(category="PADS", rated_at="2026-01-02T00:00:00+00:00")}})
    rec = changes.record(_m(FX={"f": ["a", "b"]}, PADS={"f": ["c"]}), _m(FX={"f": ["b"]}, PADS={"f": ["a", "c"]}), said, lambda *a: None)
    assert {(r["change"], r["category"], r["reason"], r["evidence"]) for r in rec["rows"]} == {
        ("out", "FX", "filed right", "you said it's filed right in PADS (2026-01-02)"), ("in", "PADS", "filed right", "you said it's filed right here (2026-01-02)")}
    rec = changes.record(_m(PADS={"f": ["a"]}), _m(PADS={"f": []}), said, lambda *a: ("hygiene", None))
    assert rec["rows"][0]["reason"] == "broken"                 # (it was promised no place)
