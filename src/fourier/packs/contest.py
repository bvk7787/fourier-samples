"""Would another way of learning your taste have ordered your ratings better than today's?

`replay` runs two recipes, the champion and a challenger, on ratings you already gave, and scores
each by right order: of two sounds in one category that you gave different stars, how often it puts
the better one first. A guess gets 50%. It asks twice:

- "new packs": every sound is scored by a model that never saw a rating from its pack. Sounds of
  one pack are alike, so a model that knows the pack looks better than it is.
- "later lists": each list you rated is scored by a model taught only on the lists before it, as it
  would have been that day. A pack can be in both an earlier and a later list.

It reads what it's given and changes nothing. No build calls it: a recipe that wins here has earned
a blind test on new ratings, not a say in the picks.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from .curate import taste
from .curate.families import _limit_threads

FOLDS, DEALS = 10, 5        # packs are dealt into FOLDS groups, DEALS times over, and the scores averaged
FIRST = 300                 # ratings on earlier lists before a later one is scored
FEWEST = 40                 # rated sounds a category needs for a line of its own
DRAWS = 300                 # times the packs are drawn again for a range


class Answers(NamedTuple):
    """Rated sounds, one row each, in the order you rated them. Only your last answer for a sound,
    and none you filed elsewhere: a wrong kind says nothing about taste."""
    sound: np.ndarray       # its CLAP embedding
    stars: np.ndarray       # 1 to 4
    category: np.ndarray
    pack: np.ndarray
    vendor: np.ndarray
    bpm: np.ndarray         # nan: no tempo
    list: np.ndarray        # the list it was rated on

    def at(self, rows) -> Answers:
        return Answers(*(column[rows] for column in self))


Recipe = Callable[[Answers, Answers], np.ndarray]     # (rated, new) -> a score for each new sound


class Result(NamedTuple):
    """One line: right order for both, and the 90% range of the challenger's lead over other draws of packs."""
    view: str
    category: str           # "all": the categories' average, weighted by their ratings
    sounds: int
    champion: float
    challenger: float
    low: float
    high: float
    ahead: float            # the share of draws the challenger leads


def chance_recipe(rated: Answers, new: Answers) -> np.ndarray:
    """Today's recipe (taste.read_ratings), run in every category: the odds of a 3 or 4 over the
    category's own, so that scores from models taught on different ratings can be compared."""
    def facts(a):
        return [dict(bpm=b, vendor=v, pack=p) for b, v, p in zip(a.bpm, a.vendor, a.pack)]
    score = np.zeros(len(new.stars))
    for c in set(new.category):
        known, rows = rated.at(rated.category == c), new.category == c
        liked, asked = known.stars >= 3, new.at(rows)
        if len(liked) < 10 or min(liked.sum(), (~liked).sum()) < 3:
            continue
        usual = taste._odds(liked.mean())
        heard = taste._model(known.sound, liked, np.vstack([known.sound, asked.sound]))[len(liked):] - usual
        score[rows] = (taste._odds(taste.chances(facts(asked), facts(known), liked)) - usual
                       + np.clip(heard, -taste.MODEL_MOST, taste.MODEL_MOST))
    return score


def star_recipe(rated: Answers, new: Answers) -> np.ndarray:
    return taste.stars_above(rated.sound, rated.stars, rated.category, rated.pack, new.sound, new.category)


def right_order(score, stars, category) -> float:
    """The share of pairs put in the right order, averaged over categories by their ratings. nan: no pairs."""
    total = sounds = 0.0
    for c in np.unique(category):
        s, y = score[category == c], stars[category == c]
        better = np.sign(y[:, None] - y[None, :])
        if better.any():
            agrees = (better * np.sign(s[:, None] - s[None, :])).sum() / np.abs(better).sum()
            total, sounds = total + len(y) * (1 + agrees) / 2, sounds + len(y)
    return total / sounds if sounds else float("nan")


def _new_packs(answers: Answers, recipes: list[Recipe]) -> list[np.ndarray]:
    scores, rng = [np.zeros(len(answers.stars)) for _ in recipes], np.random.default_rng(5)
    for _ in range(DEALS):
        fold = taste.pack_folds(answers.pack, FOLDS, rng)
        for f in np.unique(fold):
            out = fold == f
            for score, recipe in zip(scores, recipes):
                score[out] += recipe(answers.at(~out), answers.at(out)) / DEALS
    return scores


def _later_lists(answers: Answers, recipes: list[Recipe]) -> list[np.ndarray]:
    """nan for the first lists, which have too little before them."""
    scores, before = [np.full(len(answers.stars), np.nan) for _ in recipes], np.zeros(len(answers.stars), bool)
    for name in dict.fromkeys(answers.list):
        this = answers.list == name
        if before.sum() >= FIRST:
            for score, recipe in zip(scores, recipes):
                score[this] = recipe(answers.at(before), answers.at(this))
        before |= this
    return scores


def _compare(view, category, answers: Answers, scores) -> Result:
    def both(rows):
        return [right_order(s[rows], answers.stars[rows], answers.category[rows]) for s in scores]
    champion, challenger = both(slice(None))
    packs, rng = [np.flatnonzero(answers.pack == p) for p in np.unique(answers.pack)], np.random.default_rng(9)
    draws = [both(np.concatenate([packs[i] for i in rng.integers(0, len(packs), len(packs))])) for _ in range(DRAWS)]
    lead = np.array([b - a for a, b in draws])
    lead = lead[~np.isnan(lead)]        # a draw can miss every pair of a small category
    low, high = np.quantile(lead, [.05, .95]) if len(lead) else (np.nan, np.nan)
    return Result(view, category, len(answers.stars), champion, challenger, low, high,
                  float((lead > 0).mean()) if len(lead) else np.nan)


def replay(answers: Answers, champion: Recipe = chance_recipe, challenger: Recipe = star_recipe) -> list[Result]:
    """Both views, each with a line for all categories and then one for each with FEWEST ratings, most first."""
    import sklearn.decomposition     # noqa: F401  (loaded before the limit, which only holds what's there)
    import sklearn.linear_model      # noqa: F401
    results = []
    with _limit_threads():
        for view, score in (("new packs", _new_packs), ("later lists", _later_lists)):
            scores = score(answers, [champion, challenger])
            done = ~np.isnan(scores[0])
            if not done.any():
                continue
            seen, scores = answers.at(done), [s[done] for s in scores]
            results.append(_compare(view, "all", seen, scores))
            names, sizes = np.unique(seen.category, return_counts=True)
            for c in names[np.argsort(-sizes, kind="stable")]:
                rows = seen.category == c
                if rows.sum() >= FEWEST:
                    results.append(_compare(view, str(c), seen.at(rows), [s[rows] for s in scores]))
    return results
