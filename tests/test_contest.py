"""Two taste recipes on ratings already given (packs/contest.py). Invented packs and an invented listener."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

import fourier
from fourier.packs import contest
from fourier.packs.contest import Answers, chance_recipe, replay, right_order, star_recipe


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
    assert np.isnan(right_order(np.zeros(2), stars[3:], cat[3:]))


def test_no_pack_is_taught_and_scored_at_once():
    answers, scored = _listener(), []

    def spy(rated, new):
        assert not set(rated.pack) & set(new.pack)
        assert len(rated.pack) + len(new.pack) == len(answers.pack)
        scored.extend(new.sound[:, 0])
        return np.zeros(len(new.stars))
    contest._new_packs(answers, [spy])
    assert sorted(scored) == sorted(answers.sound[:, 0])                    # and every sound is scored


def test_a_recipe_that_only_knows_packs_gains_nothing_on_new_ones():
    def pack_average(rated, new):
        return np.array([rated.stars[rated.pack == p].mean() if (rated.pack == p).any() else 0 for p in new.pack])
    got = _all(replay(_listener(sound=0.0, pack=2.0), challenger=pack_average))
    assert got["new packs"].challenger == 0.5 and got["later lists"].challenger > 0.75


def test_later_lists_are_scored_from_earlier_ones_only():
    answers, asked = _listener(), []

    def spy(rated, new):
        asked.append((list(dict.fromkeys(rated.list)), set(new.list)))
        return np.zeros(len(new.stars))
    scores, = contest._later_lists(answers, [spy])
    assert asked == [([f"list-{j}" for j in range(i)], {f"list-{i}"}) for i in (5, 6, 7)]
    assert np.isnan(scores[:300]).all() and not np.isnan(scores[300:]).any()


def test_the_star_recipe_learns_what_the_sound_says():
    results = replay(_listener())
    for r in _all(results).values():
        assert r.challenger > 0.75 and r.challenger > r.champion and r.low <= r.challenger - r.champion <= r.high
    assert [(r.view, r.category) for r in results] == [
        (v, c) for v in ("new packs", "later lists") for c in ("all", "KICKS", "PADS")]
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
