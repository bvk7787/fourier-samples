"""Two taste recipes on ratings already given (packs/contest.py). Invented packs and an invented listener."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

import fourier
from fourier.packs import contest
from fourier.packs.contest import Answers, chance_recipe, replay, right_order, star_recipe
from fourier.packs.curate import taste


def _listener(n=480, packs=48, seed=0, sound=1.0, pack=0.0):
    """n sounds of two kinds, rated on eight lists. Stars follow the sound, and luck by pack."""
    rng = np.random.default_rng(seed)
    p = rng.integers(0, packs, n)
    X = rng.normal(size=(n, 24)) + 1.5 * rng.normal(size=(packs, 24))[p]      # a pack's sounds are alike
    likes = sound * X[:, 0] + pack * rng.normal(size=packs)[p] + 0.5 * rng.normal(size=n)
    stars = 1.0 + np.searchsorted(np.quantile(likes, [.1, .3, .7]), likes)
    return Answers(X, stars, np.where(np.arange(n) % 3, "KICKS", "PADS"), np.array([f"Acme/P{i}" for i in p]),
                   np.array([f"V{i % 5}" for i in p]), np.full(n, np.nan), np.array([f"list-{i // 60}" for i in range(n)]))


@pytest.fixture(autouse=True)
def _quick(monkeypatch):
    monkeypatch.setattr(contest, "DEALS", 1)
    monkeypatch.setattr(contest, "DRAWS", 40)


def _all(results):
    return {r.view: r for r in results if r.category == "all"}


def test_right_order_counts_pairs_inside_a_category():
    cat = np.array(["A", "A", "A", "B", "B"])
    stars = np.array([1, 2, 4, 3, 3])
    assert right_order(np.array([0, 1, 2, 9, 0]), stars, cat) == 1.0        # B has no pair to order
    assert right_order(np.array([2, 1, 0, 0, 0]), stars, cat) == 0.0
    assert right_order(np.zeros(5), stars, cat) == 0.5                      # a tie is a guess
    assert right_order(np.array([0, 1, np.nan, 0, 0]), stars, cat) == pytest.approx(2 / 3)     # and so is a nan
    assert np.isnan(right_order(np.zeros(2), stars[3:], cat[3:]))


def test_no_pack_is_taught_and_scored_at_once():
    answers, scored = _listener(), []

    def spy(rated, new):
        assert not set(rated.pack) & set(new.pack)
        assert len(rated.pack) + len(new.pack) == len(answers.pack)
        scored.extend(new.sound[:, 0])
        return np.zeros(len(new.stars))
    contest._score(answers, contest._new_packs(answers), [spy])
    assert sorted(scored) == sorted(answers.sound[:, 0])                    # and every sound is scored


def test_a_recipe_never_sees_the_stars_it_is_asked_for():
    answers = _listener()

    def peek(rated, new):
        assert not np.isnan(rated.stars).any()
        return new.stars
    assert {r.challenger for r in _all(replay(answers, challenger=peek)).values()} == {0.5}
    assert not np.isnan(answers.stars).any()


def test_sounds_a_recipe_cannot_score_are_a_guess_in_one_line_and_left_out_of_the_other():
    answers = _listener()
    pads = int((answers.category == "PADS").sum())

    def only_kicks(rated, new):
        return np.where(new.category == "KICKS", star_recipe(rated, new), np.nan)
    got = {r.category: r for r in replay(answers, only_kicks, star_recipe) if r.view == "new packs"}
    everything, both = got["all"], got["both can score"]
    assert (everything.sounds, everything.both, both.sounds) == (480, 480 - pads, 480 - pads)
    assert everything.challenger > everything.champion + 0.05 and both.challenger == both.champion
    assert got["PADS"].champion == 0.5 and got["PADS"].both == 0


def test_too_few_likes_or_dislikes_and_the_chance_recipe_says_so():
    answers = _listener()
    stars = np.where(answers.category == "PADS", 3.0, answers.stars)        # no dislike in PADS
    rated = answers._replace(stars=stars)
    assert (np.isnan(chance_recipe(rated, answers)) == (answers.category == "PADS")).all()


def test_sounds_with_no_pack_are_each_a_pack_of_their_own():
    answers = _listener()
    pack = answers.pack.astype(object)
    pack[:100] = None
    assert len(set(taste.pack_numbers(pack)[:100])) == 100
    assert all(r.challenger > 0.7 for r in _all(replay(answers._replace(pack=pack))).values())


def test_a_recipe_that_only_knows_packs_gains_nothing_on_new_ones():
    def pack_average(rated, new):
        return np.array([rated.stars[rated.pack == p].mean() if (rated.pack == p).any() else 0 for p in new.pack])
    got = _all(replay(_listener(sound=0.0, pack=2.0), challenger=pack_average))
    assert got["new packs"].challenger == 0.5 and got["later lists"].challenger > 0.75


def test_later_lists_are_scored_from_earlier_answers_only():
    answers = _listener()
    got = [(t.sum(), set(answers.list[a])) for t, a in contest._later_lists(answers)]
    assert got == [(300, {"list-5"}), (360, {"list-6"}), (420, {"list-7"})]
    names = answers.list.copy()
    names[470:] = "list-6"                                                  # taken up again after list-7
    for taught, asked in contest._later_lists(answers._replace(list=names)):
        assert np.flatnonzero(taught).max() < np.flatnonzero(asked).min()


def test_the_star_recipe_learns_what_the_sound_says():
    results = replay(_listener())
    for r in _all(results).values():
        assert r.challenger > 0.75 and r.challenger > r.champion and r.low <= r.challenger - r.champion <= r.high
    assert [(r.view, r.category) for r in results] == [
        (v, c) for v in ("new packs", "later lists") for c in ("all", "both can score", "KICKS", "PADS")]
    assert results == replay(_listener())                                   # the same answer every time


@pytest.mark.parametrize("recipe", [chance_recipe, star_recipe])
def test_with_nothing_to_learn_a_recipe_guesses(recipe):
    r = _all(replay(_listener(sound=0.0, seed=2), recipe, recipe))["new packs"]
    assert 0.4 < r.champion < 0.6 and r.champion == r.challenger and r.ahead == 0


def test_no_build_uses_the_star_recipe_or_the_contest():
    src, users = Path(fourier.__file__).parent, set()
    for path in src.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = {getattr(node, "id", None), getattr(node, "attr", None), getattr(node, "module", None)}
            names |= {a.name for a in getattr(node, "names", []) if isinstance(a, ast.alias)}
            if "stars_above" in names or any(str(n).split(".")[-1] == "contest" for n in names):
                users.add(path.relative_to(src).as_posix())
    assert users == {"packs/contest.py"}
