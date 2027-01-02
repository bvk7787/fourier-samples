"""An improvement round (curate/rounds.py): what it may swap, what never leaves, and when it stops. Invented names only."""
from __future__ import annotations


import numpy as np
import pytest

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
    for percent, most in ((4, 3), (10, 9)):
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
    monkeypatch.setattr(rounds, "RETUNE_CATS", {"KICKS"})
    monkeypatch.setattr(rounds, "_elsewhere", lambda b: (["a set"], np.zeros((1, 16))))
    monkeypatch.setattr(rounds._id, "set_key", lambda p: "set" if p == "a set" or p in came else None)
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

    unsure = False

    def capped(*a, **k):
        rec, *more = pool(*a, **k)
        return [dict(r, spare=r["path"] in others, unsure=unsure) for r in rec], *more
    monkeypatch.setattr(category, "_select_records", capped)
    assert change(first, kicks.build(first)) == (set(), set())
    left, came = change(first, kicks.round(first))
    assert left and came <= set(others)
    unsure = True                               # (one the ear isn't sure of is only there to be near)
    assert change(first, kicks.round(first)) == (set(), set())
    unsure = False
    monkeypatch.setattr("fourier.packs.curate.rounds.VENDOR_MAX_SHARE", 0.0)        # (every vendor has its share)
    assert change(first, kicks.round(first)) == (set(), set())
