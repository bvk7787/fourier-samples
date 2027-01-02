"""An improvement round (curate/rounds.py): what it may swap, what never leaves, and when it stops. Invented names only."""
from __future__ import annotations


from types import SimpleNamespace

import numpy as np
import pytest

from fourier.packs import why_log
from fourier.packs.curate import rounds
from test_settle import Kicks, change, folders


@pytest.fixture
def kicks(monkeypatch, tmp_path):
    k = Kicks(monkeypatch, tmp_path)
    (tmp_path / "trial/home").mkdir(parents=True)
    (tmp_path / "trial/trial.json").write_text("{}")
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "trial/home"))

    def swap(prev, percent=10, **kw):
        monkeypatch.setenv("FOURIER_ROUND", str(percent))
        try:
            return k.build(prev, **kw)
        finally:
            monkeypatch.delenv("FOURIER_ROUND")
    k.round = swap
    return k


def _cover(kicks, entries) -> float:
    """How near the files are to their nearest pick."""
    emb = np.random.default_rng(3).standard_normal((300, 16)).astype("float32")
    X = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    at = {p: i for i, p in enumerate(kicks.paths)}
    return float((X @ X[[at[e["src"]] for e in entries]].T).max(1).mean())


@pytest.mark.acceptance("A44")
def test_a_round_swaps_at_most_its_share_and_covers_more(kicks):
    first = kicks.build()
    for percent, most in ((4, 3), (10, 8)):                                 # (one is left for what a later step may drop)
        new = kicks.round(first, percent)
        left, came = change(first, new)
        assert 0 < len(left) == len(came) <= most and _cover(kicks, new) > _cover(kicks, first)
    assert change(new, kicks.build(new)) == (set(), set())                  # the next build keeps what the round chose


@pytest.mark.acceptance("A44")
def test_what_you_like_never_leaves_and_what_you_dislike_goes_first(kicks):
    first = kicks.build()
    left, came = change(first, kicks.round(first))
    kicks.said = dict.fromkeys(left, "good")
    again, _ = change(first, kicks.round(first))
    assert again and not again & left
    kicks.said, kicks.teach = dict.fromkeys(left, "good"), True             # (a 3 heard elsewhere counts as much)
    assert not change(first, kicks.round(first))[0] & left
    kicks.teach, two = False, sorted(set(folders(first)) - left)[:2]
    kicks.said = {**dict.fromkeys(two, "fine"), **dict.fromkeys(came, "drop")}
    kicks.summary.pop("knew", None)
    left, new = change(first, kicks.round(first, 4))
    assert set(two) <= left and not new & came


def test_a_kit_file_is_passed_over_on_both_sides(kicks, monkeypatch):
    """It's in the master with a seat or without one, so a swap would change how many files there are."""
    first = kicks.build()
    left, came = change(first, kicks.round(first))
    _mark(monkeypatch, kit_take=lambda p: p if p in left | came else None)
    monkeypatch.setattr("fourier.packs.curate.category._seat_kit_files", lambda b: None)
    again, others = change(first, kicks.round(first))
    assert again and not again & left and not others & came


def test_a_note_of_a_set_another_category_plays_stays_out(kicks, monkeypatch):
    first = kicks.build()
    _, came = change(first, kicks.round(first))
    lost = {p: ("TOMS" if p in came else "KICKS", "a note", "C2") for p in kicks.paths}
    monkeypatch.setattr("fourier.packs.curate.parallel._cross_one_note", lambda results: {"KICKS": lost})
    _, others = change(first, kicks.round(first))
    assert others and not others & came


def test_answers_count_in_the_ceiling(kicks):
    first = kicks.build()
    kicks.gone = set(sorted(folders(first))[:7])
    left, _ = change(first, kicks.round(first))
    assert kicks.gone < left and len(left) <= 9
    kicks.gone = set(sorted(folders(first))[:12])
    assert change(first, kicks.round(first))[0] == kicks.gone


def test_it_stops_when_a_swap_isnt_worth_it(kicks):
    now, n = kicks.build(), 0
    while n < 12:
        new = kicks.round(now)
        if change(now, new) == (set(), set()):
            break
        now, n = new, n + 1
    assert 0 < n < 12


@pytest.mark.acceptance("A44")
def test_only_a_trial_may_ask(kicks, tmp_path):
    first = kicks.build()
    (tmp_path / "trial/trial.json").unlink()
    with pytest.raises(ValueError, match="fourier trial NAME --round"):
        kicks.round(first)


def _mark(monkeypatch, **marks):
    """Marks the candidates, by path, once the last build's picks are back: {field: value(path)}. A chance makes taste count."""
    from fourier.packs.curate import category
    put_back = category.put_back

    def then(b):
        put_back(b)
        for r in b.rec:
            r.update({k: value(r["path"]) for k, value in marks.items()})
        b.taste = "chance" in marks
    monkeypatch.setattr(category, "put_back", then)


@pytest.mark.acceptance("A44")
def test_a_swap_is_never_for_one_you_are_less_likely_to_like(kicks, monkeypatch):
    first = kicks.build()
    chance = dict(zip(sorted(kicks.paths), np.random.default_rng(1).random(300)))
    _mark(monkeypatch, chance=chance.get)
    left, came = change(first, kicks.round(first))
    assert left and all(a >= b for a, b in zip(sorted(map(chance.get, came)), sorted(map(chance.get, left))))
    low = set(folders(first))                   # (the picks are all likelier than the rest: no swap)
    _mark(monkeypatch, chance=lambda p: 0.9 if p in low else 0.1)
    assert change(first, kicks.round(first)) == (set(), set())


def test_what_the_vendor_cap_left_out_may_come_in_but_only_in_a_round(kicks, monkeypatch):
    from fourier.packs.curate import category
    first = kicks.build()
    pool, others = category._select_records, sorted(set(kicks.paths) - set(folders(first)))

    may = True

    def capped(*a, **k):
        rec, *more = pool(*a, **k)
        return [r | ({"spare": may} if r["path"] in others else {}) for r in rec], *more
    monkeypatch.setattr(category, "_select_records", capped)
    assert change(first, kicks.build(first)) == (set(), set())
    left, came = change(first, kicks.round(first))
    assert left and came <= set(others)
    may = False                                 # (one the ear isn't sure of is only there to be near)
    assert change(first, kicks.round(first)) == (set(), set())
    may = True
    monkeypatch.setattr("fourier.packs.curate.rounds.VENDOR_MAX_SHARE", 0.0)        # (every vendor has its share)
    assert change(first, kicks.round(first)) == (set(), set())


def test_a_loop_with_no_chance_never_comes_in(kicks, monkeypatch):
    """What the vendor cap left out was never given one (taste.read_ratings reads the pool)."""
    from fourier.packs.curate import category
    first = kicks.build()
    others = sorted(set(kicks.paths) - set(folders(first)))
    pool, put_back = category._select_records, category.put_back

    def capped(*a, **k):
        rec, *more = pool(*a, **k)
        return [r | ({"spare": True} if r["path"] in others[:150] else {}) for r in rec], *more

    def taste(b):
        put_back(b)
        for r in b.rec:
            r["chance"] = 0.5
        b.taste = True
    monkeypatch.setattr(category, "_select_records", capped)
    monkeypatch.setattr(category, "put_back", taste)
    _, came = change(first, kicks.round(first))
    assert came and came <= set(others[150:])


@pytest.mark.parametrize("sounds, says", [
    # the sounds as (x, y), by what they are: the one that came, the one that left, the pick that stays, and others
    ([(1, 0), (0, 1), (.2, .98), (.99, .14), (.98, .2)],
     "2 sounds in your library had no pick much like them, and now do. The one leaving is much like stays, which stays"),
    ([(1, 0), (0, 1), (.2, .98)], "no pick was much like the newcomer. The one leaving is much like stays, which stays"),
    ([(.8, .6), (0, 1), (.6, .8), (1, 0), (-.6, .8)],
     "no other sound gets its first close pick, but 2 sounds got nearer to one. Nothing stands in for the one leaving"),
    ([(.25, .97), (-1, 0), (0, 1)],
     "no other sound gets its first close pick, but 1 sound got nearer to one. Nothing stands in for the one leaving"),
    ([(1, 0), (-1, 0), (0, 1), (-.99, .14)],
     "no pick was much like the newcomer. Nothing stands in for the one leaving. 1 sound lost their close pick")])
def test_a_reason_says_what_the_swap_did_for_your_set(sounds, says, monkeypatch):
    monkeypatch.setattr(rounds, "CLOSE", 0.95)
    X = np.array(sounds, dtype="float32")
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    cover = rounds._Cover(X, np.ones(len(X)), np.array([1, 2]), np.array([0]), np.ones(len(X)))
    cover.swap(0, 0)
    rec = [{"path": f"/x/{n}.wav", "incumbent": n != "came"} for n in ("came", "left", "stays", "a", "b")]
    b = SimpleNamespace(rec=rec, taste=False)
    assert rounds._reason(b, cover, 0, 1) == says
    b.taste, rec[0]["level"], rec[1]["chance"] = True, "good", 0.41
    assert rounds._reason(b, cover, 0, 1) == says + ". How you'd like them: the newcomer rated 3 or 4, the one leaving 41% likely"


def test_a_hit_of_a_kit_never_leaves(kicks, monkeypatch):
    first = kicks.build()
    left, _ = change(first, kicks.round(first))
    monkeypatch.setattr(rounds, "_in_kits", lambda: left)
    again, _ = change(first, kicks.round(first))
    assert again and not again & left


def test_a_place_whose_newcomer_was_dropped_later_goes_back(kicks, monkeypatch, tmp_path):
    """Two categories can bring in one recording in the same round, and only one of them gets it."""
    first = kicks.build()
    second = kicks.round(first)
    left, came = change(first, second)
    last, out = tmp_path / "last", tmp_path / "last.next"
    (tmp_path / "m1").rename(last)
    (tmp_path / "m2").rename(out)
    number = {p: i for i, p in enumerate(kicks.paths)}
    doc = why_log.read(tmp_path / "m2", "KICKS")
    gone = sorted(came)[0]
    back = next(kicks.paths[int(s)] for s, (_said, new) in doc["out"]["round"].items() if new == number[gone])
    why_log.write(out, "KICKS", {**doc, "prev": {p: number[p] for p in folders(first)}})
    monkeypatch.setattr(rounds, "_round_share", lambda: 10)
    monkeypatch.setattr(rounds, "_sample_ids", lambda srcs: {s: number[s] for s in srcs})
    monkeypatch.setattr(rounds, "_previous", lambda c: {"entries": first})
    monkeypatch.setattr(rounds, "_previous_sources", lambda c: {})
    entries, summary = [e for e in second if e["src"] != gone], {"files": len(second) - 1}
    rounds.give_back(out, [("KICKS", summary, entries)])
    was = {e["src"]: e for e in first}[back]
    assert summary["files"] == len(entries) == len(first) and was in entries and back in left
    assert (out / "KICKS" / was["out"]).read_bytes() == (last / "KICKS" / was["out"]).read_bytes()
    assert str(number[back]) not in why_log.read(out, "KICKS")["out"]["round"]


def test_what_stands_in_is_of_the_same_kind_and_near_the_same_tempo():
    X = np.array([(1, 0), (0, 1), (.02, 1), (.3, .95)], dtype="float32")
    X /= np.linalg.norm(X, axis=1, keepdims=True)

    def says(**nearest):
        cover = rounds._Cover(X, np.ones(4), np.array([1, 2, 3]), np.array([0]), np.ones(4))
        cover.swap(0, 0)
        rec = [{"path": f"/x/{n}.wav", "incumbent": True, "band": "break", "bpm": 128} for n in ("came", "left", "nearest", "next")]
        rec[2].update(nearest)
        return rounds._reason(SimpleNamespace(rec=rec, taste=False), cover, 0, 1)
    assert "much like nearest, which stays" in says()
    assert "much like next, which stays" in says(bpm=174) and "much like next, which stays" in says(band="top")
