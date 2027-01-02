"""A blind contest between the master and what a sealed model would change in it (packs/contest.py: start, draw, report).
An invented library, listener and master, in a scratch home."""
from __future__ import annotations

import json
import shutil
from collections import Counter

import numpy as np
import pytest
import soundfile as sf

from fourier.db import session as sess
from fourier.db.models import Sample
from fourier.packs import answers, contest, models, why_log
from fourier.packs.contest import decide, draw, report, start
from fourier.packs.state import Unreadable

CATS = ["CLAPS", "HATS", "SNARES"]
CARD = "# taste/stars.1\nLicence: MIT\n"


class Home:
    """60 picks and 60 benched sounds in each category, two from a pack; some packs are on both sides. Sound i's score is a number the model made up."""

    def __init__(self, tmp):
        self.master, self.lib, self.rng = tmp / "master", tmp / "SampleLibrary", np.random.default_rng(1)
        self.path, self.vec, self.cat = {}, {}, {}
        man, self.scores, self.benched = {"generated": "g1", "categories": {}}, [], {}
        for c in CATS:
            picks, benched = ([self.wav(c, f"{side} {i:02}", first + i // 2) for i in range(60)] for side, first in (("pick", 0), ("benched", 15)))
            man["categories"][c] = {"entries": [{"src": self.path[i], "family": "f"} for i in picks]}
            self.benched[c] = benched
            self.scores += [(i, c, float(self.rng.normal())) for i in picks] + [(i, c, 1 + float(self.rng.normal())) for i in benched]
        self.master.mkdir()
        (self.master / "manifest.json").write_text(json.dumps(man))
        self.man = man

    def wav(self, c, name, pack, like=None, near=1.0):
        i = len(self.path) + 1
        p = self.lib / f"Acme{pack % 7}" / f"Pack {c} {pack}" / f"{name}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        if like is None:
            sf.write(p, self.rng.uniform(-0.5, 0.5, 800), 44100)
        else:
            shutil.copy(self.path[like], p)
        v = self.rng.normal(size=128)
        v /= np.linalg.norm(v)
        self.vec[i] = v if like is None else near * self.vec[like] + np.sqrt(1 - near ** 2) * v
        self.path[i], self.cat[i] = str(p), c
        return i

    def ready(self):
        """The database, the index and the build's reasons, as they stand."""
        with sess.session_scope() as s:
            for i, p in self.path.items():
                s.add(Sample(id=i, path=p, rel_path=p.split("SampleLibrary/")[1], filename=p.split("/")[-1], file_hash=str(i), file_size_bytes=1))
        np.savez(sess.default_db_path().with_name("clap_index.npz"), ids=np.array(list(self.vec)), embeddings=np.array(list(self.vec.values()), "f4"))
        for c in CATS:
            out = {"over_budget": {str(i): None for i in self.benched[c][:30]}, "vendor_capped": {str(i): "Acme1" for i in self.benched[c][30:]}}
            why_log.write(self.master, c, {"category": c, "out": out})
        why_log.write_routes(self.master, {1: ["votes", "CLAPS"]})
        why_log.stamp_routes(self.master, "g1")
        models.seal_model("taste/stars.1", self.scores, [("ab", "HATS", 4)], CARD)

    def rate(self, i, stars, **more):
        return answers.add("rate", answers.Files().subject(self.path[i]), {"stars": stars, "category": self.cat[i]}, **more)

    def answer(self, name, stars, by="you", only=("in", "out", "random")):
        """Answer a list, or only some sides of it. stars: {side: stars} or a function of the sound."""
        with answers._locked():
            answers._append([answers._line("rate", answers.Files().subject(x["path"]), {"stars": stars(x) if callable(stars) else stars[x["side"]], "category": x["category"], "does": "teach"}, list=name, by=by)
                             for x in sorted(block(name), key=lambda x: x["side"]) if x["side"] in only])


def block(name):
    return json.loads(models.read(f"blocks/{name}", "block.json"))


@pytest.fixture
def h(tmp_path, monkeypatch):
    for k, v in (("HOME", "user"), ("FOURIER_HOME", "home"), ("FOURIER_LIBRARY", "SampleLibrary"), ("FOURIER_CURATED_DIR", "master")):
        monkeypatch.setenv(k, str(tmp_path / v))
    monkeypatch.setattr(contest.places, "master_dir", lambda: str(tmp_path / "master"))
    monkeypatch.setattr(contest, "ROUND", 0.2)              # (24 of 60 a side to draw from, 72 in all)
    (tmp_path / "home").mkdir()
    sess.init_db(tmp_path / "home/library.db")
    answers.add("kinds", {}, {"right": {}, "names": {}})
    yield Home(tmp_path)
    if sess._engine is not None:
        sess._engine.dispose()


def test_a_contest_to_its_end(h):
    h.ready()
    start("stars", "taste/stars.1", CATS)
    pools = json.loads(models.read("contests/stars", "contest.json"))["pools"]
    score = {h.path[i]: s for i, _c, s in h.scores}
    for c in CATS:
        assert pools[c]["in"] == sorted((h.path[i] for i in h.benched[c]), key=lambda p: -score[p])[:24]
        assert pools[c]["out"] == sorted((e["src"] for e in h.man["categories"][c]["entries"]), key=score.get)[:24]
    seen, packs, turns = [], Counter(), Counter()
    for k in (1, 2, 3, 4):
        name, paths = draw("stars")
        sounds = block(name)
        assert name == f"stars-{k}" and paths == [(x["path"], x["category"]) for x in sounds] and len(paths) == 30
        for side in ("in", "out"):
            mine = [x for x in sounds if x["side"] == side]
            assert len({contest.pack_key(x["path"]) for x in mine}) == 12 and all(x["path"] in pools[x["category"]][side] for x in mine)
        assert Counter(x["category"] for x in sounds if x["side"] == "in") == Counter(x["category"] for x in sounds if x["side"] == "out")
        turns.update(x["category"] for x in sounds if x["side"] == "in")
        packs.update({contest.pack_key(x["path"]) for x in sounds if x["side"] != "random"})
        extra = [x for x in sounds if x["side"] == "random"]
        assert len(extra) == 6 and all("/benched " in x["path"] and x["path"] not in pools[x["category"]]["in"] for x in extra)
        seen += [x["path"] for x in sounds]
    assert len(set(seen)) == 120 and max(packs.values()) <= 3 and set(turns.values()) == {16}
    with pytest.raises(ValueError, match="120 sounds of the last ones wait"):
        draw("stars")
    for k, stars in ((1, 3), (2, 4), (3, 4)):
        h.answer(f"stars-{k}", {"in": stars, "out": 3, "random": 1})
    assert report("stars")[:3] == ("", 72, 30)              # (ahead by enough, but it's too early to say)
    h.answer("stars-4", {"in": 3, "out": 3, "random": 2})
    got = report("stars")
    assert (got.says, got.answers, got.waiting, got.lead, got.lows) == ("win", 96, 0, 0.5, [0, 0])
    assert got.stars == [3.5, 3, 1.25] and got.extras == 24 and got.without > 0
    assert sum(n for n, _lead in got.categories.values()) == 48
    with pytest.raises(ValueError, match="no block to draw: win"):
        draw("stars")


def test_the_first_verdict_stands(h, tmp_path):
    h.ready()
    start("stars", "taste/stars.1", CATS)
    for _ in range(4):
        h.answer(draw("stars")[0], {"in": 3, "out": 3, "random": 3})
    lost = report("stars")
    assert lost.says == "lose"
    for k in (1, 2, 3, 4):                                  # rated again, or an answer taken back
        h.answer(f"stars-{k}", {"in": 4, "out": 1, "random": 3})
    answers.add("undo", undoes=answers.check()[-1]["id"])
    assert report("stars") == lost and [r["act"] for r in models.registry()][-1] == "verdict"
    path = tmp_path / "home/models/verdicts/stars/report.json"
    path.chmod(0o644)
    path.write_text(path.read_text().replace("lose", "win"))
    with pytest.raises(Unreadable, match="isn't the file that was sealed"):
        report("stars")


def test_a_finished_block_counts_as_it_stood(h):
    """Once its 24th contest sound is answered, no later answer or undo changes what a block says."""
    h.ready()
    start("stars", "taste/stars.1", CATS)
    draw("stars")
    x, y = [x for x in block("stars-1") if x["side"] == "in"][:2]
    subject = answers.Files().subject
    first = answers.add("rate", subject(x["path"]), {"stars": 1, "category": x["category"]}, list="stars-1")
    answers.add("rate", subject(x["path"]), {"stars": 2, "category": x["category"]}, list="stars-1", undoes=None)
    back = answers.add("undo", undoes=first["id"])
    for z in block("stars-1"):                              # (the random ones last, as they may be)
        if z["side"] != "random" and z is not x and z["sound"] != x["sound"]:
            answers.add("rate", subject(z["path"]), {"stars": 3, "category": z["category"]}, list="stars-1")
    assert report("stars")[:3] == ("", 0, 6)                # the random ones are still to hear
    answers.add("undo", undoes=answers.check()[-1]["id"])
    answers.add("undo", undoes=back["id"])
    h.answer("stars-1", {"in": 4, "out": 1, "random": 4})
    answers.add("misfiled", subject(y["path"]), {"category": y["category"]}, list="stars-1")
    got = report("stars")
    assert (got.answers, got.lead, got.lows, got.wrong, got.stars[2], got.extras) == (24, pytest.approx(-1 / 12), [1, 0], [0, 0], 4, 6)


def test_contests_with_names_alike(h):
    h.ready()
    start("stars", "taste/stars.1", CATS)
    models.seal_model("taste/other.1", [(i, c, float(h.rng.normal())) for i, c, _s in h.scores], [], CARD)
    start("stars-verdict", "taste/other.1", CATS, yes="yes")
    start_names = [draw("stars")[0], draw("stars-verdict")[0]]
    assert start_names == ["stars-1", "stars-verdict-1"] and report("stars").says == report("stars-verdict").says == ""


def test_only_your_own_answers_count(h):
    h.ready()
    start("stars", "taste/stars.1", CATS)
    draw("stars")
    h.answer("stars-1", {"in": 4, "out": 1, "random": 3}, by="agent")
    assert report("stars")[:3] == ("", 0, 30)
    h.answer("stars-1", {"in": 3, "out": 3, "random": 3})
    h.answer("stars-1", {"in": 4, "out": 1, "random": 3}, by="agent")
    assert report("stars")[:4] == ("", 24, 0, 0)


def test_another_contest_needs_other_scores_and_your_yes(h):
    h.ready()
    start("one", "taste/stars.1", CATS)
    for name, scores in (("taste/fresh.1", h.scores), ("taste/fresh.2", [(i, c, 3 * s + 1) for i, c, s in h.scores]),
                         ("taste/fresh.3", [(i, c, s + 1e-6 * (i % 7)) for i, c, s in h.scores])):
        models.seal_model(name, scores, [], CARD)
        with pytest.raises(ValueError, match="scores sounds as taste/stars.1 does"):
            start("two", name, CATS, yes="go on")
    models.seal_model("taste/other.1", [(i, c, float(h.rng.normal())) for i, c, _s in h.scores], [], CARD)
    with pytest.raises(ValueError, match="another needs your yes"):
        start("two", "taste/other.1", CATS)
    start("two", "taste/other.1", CATS, yes="Yes, try the other one")
    assert [r["yes"] for r in models.registry() if r["act"] == "contest"] == ["", "Yes, try the other one"]


def test_an_undone_answer_waits_and_a_wrong_kind_keeps_its_stars(h):
    h.ready()
    start("stars", "taste/stars.1", CATS)
    draw("stars")
    x = next(x for x in block("stars-1") if x["side"] == "in")
    on = answers.Files().subject(x["path"])
    answers.add("undo", undoes=answers.add("rate", on, {"stars": 4, "category": x["category"]}, list="stars-1")["id"])
    for y in block("stars-1"):
        if y["sound"] != x["sound"]:
            answers.add("rate", answers.Files().subject(y["path"]), {"stars": 4, "category": y["category"]}, list="stars-1")
    assert report("stars")[:3] == ("", 0, 1)
    answers.add("rate", on, {"stars": 4, "category": x["category"]}, list="map")       # another list's answer isn't this one's
    assert report("stars").waiting == 1
    answers.add("misfiled", on, {"stars": 4, "category": x["category"]}, list="stars-1")
    got = report("stars")
    assert got.lead == 0 and got.lows == [0, 0] and got.wrong == [1, 0]


def test_no_block_holds_a_rated_sound_or_a_copy_of_one(h, monkeypatch):
    """Every other sound the model likes best repeats one that is rated: the same file, its bytes under another name, a near
    copy by ear, or the same recording that CLAP hears less close. Half are rated only after the contest starts."""
    rated, bad, benched = {}, set(), {c: h.benched[c][:] for c in CATS}
    for c in CATS:
        for k, i in enumerate(benched[c][::2]):
            j = h.wav(c, f"rated {k}", 100 + k, like=i, near=(1.0, 0.99, 0.8)[k % 3])
            if k % 3 == 1:                                  # alike to CLAP alone: another recording
                sf.write(h.path[j], h.rng.uniform(-0.5, 0.5, 800), 44100)
            if k % 3 == 2:                                  # one recording at another level: other bytes
                sf.write(h.path[j], sf.read(h.path[i])[0] * 0.5, 44100)
            rated[j] = i
            bad.add(h.path[i])
    direct = [i for c in CATS for i in benched[c][1::10]]
    picks = [i for i in h.path if "/pick " in h.path[i]][::7]
    h.ready()
    early = list(rated)[::2]
    for i in early:
        h.rate(i, 4)
    monkeypatch.setattr(contest, "ROUND", 0.1)
    start("stars", "taste/stars.1", CATS)
    for i in [*list(rated)[1::2], *direct, *picks]:
        h.rate(i, 4)
        bad.add(h.path[i])
    draw("stars")
    asked = {x["path"] for x in block("stars-1")}
    assert len(asked) == 30 and not asked & bad
    pools = json.loads(models.read("contests/stars", "contest.json"))["pools"]
    assert not {p for c in CATS for p in pools[c]["in"]} & {h.path[rated[j]] for j in early}


def test_a_rated_byte_copy_counts_without_an_embedding(h):
    first = max((s, i) for i, c, s in h.scores if i in h.benched["HATS"])[1]
    copy = h.wav("HATS", "copy", 200, like=first)
    del h.vec[copy]
    h.ready()
    h.rate(copy, 4)
    start("stars", "taste/stars.1", CATS)
    pool = json.loads(models.read("contests/stars", "contest.json"))["pools"]["HATS"]["in"]
    assert len(pool) == 24 and h.path[first] not in pool


def test_twelve_blocks_and_no_pack_in_more_than_three(h, monkeypatch):
    monkeypatch.setattr(contest, "ROUND", 0.45)
    h.ready()
    start("stars", "taste/stars.1", CATS)
    blocks = []
    for k in range(12):
        name, _paths = draw("stars")
        n = iter(range(30))
        h.answer(name, lambda x: 3 + (next(n) % 12 < (6 if x["side"] == "in" else 5)))       # ahead, by too little
        blocks.append([x for x in block(name) if x["side"] != "random"])
        assert report("stars").says == ("" if k < 11 else "lose") and report("stars").answers == 24 * (k + 1)
    assert max(Counter(p for b in blocks for p in {contest.pack_key(x["path"]) for x in b}).values()) == 3
    assert len({x["sound"] for b in blocks for x in b}) == 288
    with pytest.raises(ValueError, match="no block to draw: lose"):
        draw("stars")


def test_no_verdict_before_the_random_sounds_are_heard(h):
    h.ready()
    start("stars", "taste/stars.1", CATS)
    for _ in range(4):
        h.answer(draw("stars")[0], {"in": 4, "out": 3, "random": 3}, only=("in", "out"))
    assert report("stars")[:3] == ("", 0, 24)
    with pytest.raises(ValueError, match="wait for your answer"):
        draw("stars")
    for k in (1, 2, 3, 4):
        h.answer(f"stars-{k}", {"random": 2}, only=("random",))
    assert report("stars").says == "win" and report("stars").stars[2] == 2 and report("stars").extras == 24


def test_a_contest_whose_sounds_run_out_is_lost(h, monkeypatch):
    """He rates most of its sounds elsewhere while it runs. Sounds that can't be read for now are no reason to lose."""
    h.ready()
    start("stars", "taste/stars.1", CATS)
    n = iter(range(10_000))
    for _ in range(4):
        h.answer(draw("stars")[0], lambda x: 3 + (next(n) % 30 % 12 < (6 if x["side"] == "in" else 5)))
    with monkeypatch.context() as m:
        m.setattr(contest, "_copy_vectors", lambda paths: {})
        with pytest.raises(Unreadable, match="144 of its sounds can't be read"):
            draw("stars")
    assert report("stars")[:3] == ("", 96, 0)
    asked = {x["path"] for k in (1, 2, 3, 4) for x in block(f"stars-{k}")}
    for i in [i for c in CATS for i in h.benched[c] if h.path[i] not in asked][5:]:
        h.rate(i, 3, list="another")
    with pytest.raises(ValueError, match="no block to draw: lose. The sounds left"):
        draw("stars")
    lost = report("stars")
    assert lost[:3] == ("lose", 96, 0) and lost.lead > 0 and lost.extras == 24
    with pytest.raises(ValueError, match="no block to draw: lose"):
        draw("stars")


def test_what_comes_in_is_no_copy_of_a_pick(h):
    score = {i: s for i, _c, s in h.scores}
    best = max((i for i in h.path if h.cat[i] == "HATS" and i not in h.benched["HATS"]), key=score.get)     # (one that won't go)
    twin = h.wav("HATS", "twin", 200, like=best, near=0.8)
    h.benched["HATS"].append(twin)
    h.scores.append((twin, "HATS", 99.0))
    other = next(i for i in h.path if h.cat[i] == "CLAPS")
    h.benched["HATS"].append(other)                         # a pick, in another category
    h.scores.append((other, "HATS", 99.0))
    h.ready()
    start("stars", "taste/stars.1", CATS)
    pool = json.loads(models.read("contests/stars", "contest.json"))["pools"]["HATS"]["in"]
    assert len(pool) == 24 and not {h.path[twin], h.path[other]} & set(pool)


def test_replay_gets_one_answer_a_recording(h):
    """The last answer, in the order given; copies of a sound rated later are gone, and so are drum loops."""
    a, b, c = (h.benched["HATS"][k] for k in range(3))
    same, near, cut, loop = (h.wav("HATS", n, 200, like=i, near=x) for n, i, x in (("same", a, 1.0), ("near", b, 0.99), ("cut", c, 0.8), ("loop", a, 0)))
    sf.write(h.path[near], h.rng.uniform(-0.5, 0.5, 800), 44100)
    sf.write(h.path[cut], sf.read(h.path[c])[0] * 0.5, 44100)
    h.cat[loop] = "DRUMLOOPS"
    h.ready()
    for i, stars in ((a, 1), (b, 2), (c, 3), (1, 2), (loop, 4), (cut, 1), (near, 4), (same, 3), (1, 4)):
        h.rate(i, stars, list=f"l{i}")
    answers.add("pin", answers.Files().subject(h.path[cut]), {"stars": 1, "category": "HATS"}, list="later")
    answers.add("undo", undoes=h.rate(cut, 4, list="undone")["id"])
    got, hashes = contest.ratings()
    assert list(got.stars) == [1, 4, 3, 4] and list(got.list) == [f"l{i}" for i in (cut, near, same, 1)]
    assert hashes == [answers.Files().hashed(h.path[i])[0] for i in (cut, near, same, 1)]
    assert set(got.category) == {"HATS", "CLAPS"} and np.allclose(got.sound[0], h.vec[cut] / np.linalg.norm(h.vec[cut]))


def test_refusals(h, tmp_path):
    """Changed scores, a shortened log, an answer from before the seal, reasons from another build."""
    h.ready()
    why_log.stamp_routes(h.master, "g0")
    with pytest.raises(Unreadable, match="aren't from the build"):
        start("stars", "taste/stars.1", CATS)
    why_log.stamp_routes(h.master, "g1")
    h.rate(1, 4)
    start("stars", "taste/stars.1", CATS)
    draw("stars")
    h.answer("stars-1", {"in": 4, "out": 3, "random": 3})
    assert report("stars").answers == 24

    scores = tmp_path / "home/models/taste/stars.1/scores.npy"
    good = scores.read_bytes()
    scores.chmod(0o644)
    scores.write_bytes(good[:-1] + b"\x01")
    for ask in (report, draw):
        with pytest.raises(Unreadable, match="scores.npy isn't the file that was sealed"):
            ask("stars")
    scores.write_bytes(good)

    log = tmp_path / "home/answers/log.jsonl"
    whole = log.read_bytes()
    log.write_bytes(b"".join(whole.splitlines(keepends=True)[:1]))
    for ask in (report, draw):
        with pytest.raises(Unreadable, match="has lost or changed a line"):
            ask("stars")
    log.write_bytes(whole)
    assert report("stars").answers == 24

    # the same block, sealed after its answers were given
    models.seal("contest", "contests/late", {"contest.json": b'{"biggest": ""}'}, model="taste/stars.1")
    models.seal("block", "blocks/late-1", {"block.json": json.dumps(block("stars-1")).encode()}, contest="late")
    with pytest.raises(Unreadable, match="from before it was sealed"):
        report("late")


def test_a_contest_that_cant_be_filled_isnt_started(h):
    h.benched["HATS"] = h.benched["HATS"][:20]
    h.ready()
    with pytest.raises(ValueError, match="HATS needs 24 sounds a side to draw from, and has 20 in"):
        start("stars", "taste/stars.1", CATS)
    assert [r["act"] for r in models.registry()] == ["model"]          # so the recipe still has its one contest


# ---- the rule ---------------------------------------------------------------------------------------------------
def _from(stars, biggest=(), wrong=()):
    return [(x, k in biggest, k in wrong) for k, x in enumerate(stars)]


def test_the_rule():
    four, three = _from([4] * 144), _from([3] * 144)
    assert decide(four[:36], three[:36]) == ""                          # never before 96 answers
    assert decide(four[:48], three[:48]) == "win" and decide(three[:48], three[:48]) == "lose"
    assert decide(_from([4] * 47 + [1]), three[:48]) == ""              # ahead, with more 1s and 2s
    a, b = _from([4, 3, 3] * 48), _from([4, 3, 3, 3] * 36)              # ahead, never by enough
    assert [decide(a[:n], b[:n]) for n in (36, 48, 72, 132, 144)] == ["", "", "", "", "lose"]
    assert decide(three[:48] + four[:12], three[:60]) == "lose"         # a loss at a check is final
    assert "from 96 answers on" in contest.RULE and "no win by 288" in contest.RULE and "the sounds run out" in contest.RULE and "6 random" in contest.RULE


def test_a_win_doesnt_rest_on_one_vendor():
    half = range(24)                                                    # the first 24 are the biggest vendor's
    assert decide(_from([4] * 24 + [3] * 24, half), _from([3] * 48)) == ""
    assert decide(_from([4] * 48, half), _from([3] * 48, half)) == "win"
    assert decide(_from([4] * 48, range(48)), _from([3] * 48)) == ""    # nothing but that vendor coming in


def test_a_win_doesnt_rest_on_wrong_kinds():
    """Their stars count, and the lead has to hold without them. One with no stars adds none, and takes its turn all the same."""
    none, three = float("nan"), _from([3] * 48)
    mixed = [4] * 24 + [3] * 24
    assert decide(_from(mixed), three) == "win" and decide(_from(mixed, wrong=range(24)), three) == ""
    assert decide(_from(mixed, wrong=range(24, 30)), three) == "win"
    assert decide(three, _from([4] * 4 + [3] * 44, wrong=range(4))) == "lose"                     # (the stars going count as given too)
    assert decide(_from([none] * 6 + [4] * 42, wrong=range(6)), three) == "win"
    assert decide(_from([none] * 48, wrong=range(48)), three) == "lose"


OUT, IN, EVEN = (.07, .18, .50, .25), (.01, .05, .19, .75), (.25, .25, .25, .25)


def _wins(mix, pack, vendor_gain=0.0, n=20_000):
    """The share of invented contests won, checked after every block. pack: how much of a sound's worth is its pack's, with every pack in
    three blocks, the most a draw allows. The biggest vendor has half of what comes in and a third of what goes, as in a real contest.
    vendor_gain: how much better its incoming sounds are, before they're turned into stars."""
    rng = np.random.default_rng(4)
    marks = np.array([-np.inf, *np.quantile(rng.normal(size=1_000_000), np.cumsum(mix)[:3])])

    def side(share, gain):
        luck, big = (np.repeat(x, 3, axis=2).reshape(n, 144) for x in (rng.normal(size=(n, 4, 1, 12)), rng.random((n, 4, 1, 12)) < share))
        worth = pack * luck + np.sqrt(1 - pack ** 2) * rng.normal(size=(n, 144)) + gain * big
        return np.stack([np.searchsorted(marks, worth), big, np.zeros_like(big)], axis=2)
    return sum(decide(a, b) == "win" for a, b in zip(side(.5, vendor_gain), side(.33, 0))) / n


@pytest.mark.parametrize("mix", [OUT, IN, EVEN])
@pytest.mark.parametrize("pack", [0.0, 0.4, 0.6])
def test_equals_are_promoted_at_most_5_times_in_100(mix, pack):
    assert _wins(mix, pack) <= 0.05


def test_one_good_vendor_is_promoted_at_most_5_times_in_100():
    """Only the biggest vendor's incoming sounds are better, by about 0.4 and 0.65 stars."""
    assert _wins(OUT, 0.4, 0.56) <= 0.05 and _wins(OUT, 0.4, 1.0) <= 0.05
