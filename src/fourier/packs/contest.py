"""Would another way of learning your taste have ordered your ratings better?

`replay` runs two recipes, the champion and a challenger, on ratings you already gave, and scores
each by right order: of two sounds in one category that you gave different stars, how often it puts
the better one first. A guess gets 50%. It asks twice:

- "new packs": every sound is scored by a model that never saw a rating from its pack. Sounds of
  one pack are alike, so a model that knows the pack looks better than it would on a new one.
- "later lists": each list you rated is scored by a model taught only on the lists before it, as it
  would have been that day. A pack can be in both an earlier and a later list.

A recipe can say it can't score a sound. It then counts as usual for its category, and a second
line leaves out every sound that either recipe couldn't score: a lead that's only in the first line
comes from scoring more sounds, not from ordering them better.

It reads what it's given and changes nothing. No build calls it: a recipe that wins here has earned
a blind test on new ratings, not a say in the picks.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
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
    pack: np.ndarray        # None: no pack
    vendor: np.ndarray
    bpm: np.ndarray         # nan: no tempo
    list: np.ndarray        # the list it was rated on

    def at(self, rows) -> Answers:
        return Answers(*(column[rows] for column in self))


# (rated, new) -> how far each new sound is above or below its category's usual, on any scale; nan where it
# can't say. The new sounds' stars are blank (nan).
Recipe = Callable[[Answers, Answers], np.ndarray]


class Result(NamedTuple):
    """One line: right order for both recipes, and the challenger's lead over other draws of the packs.

    The range is too narrow. The packs are drawn again but the models aren't taught again, so where
    neither recipe is better, a range meant to miss zero 1 time in 10 misses it about 2 in 10, and
    `ahead` passes 0.9 as often. Read a narrow lead as undecided."""
    view: str
    category: str           # "all", or "both can score": the categories' average, weighted by their ratings
    sounds: int
    both: int               # of them, the sounds both recipes can score
    champion: float
    challenger: float
    low: float
    high: float
    ahead: float            # the share of draws the challenger leads


def chance_recipe(rated: Answers, new: Answers) -> np.ndarray:
    """The recipe in taste.read_ratings without the build's gates (MIN_RATED, MIN_EACH, MODEL_PASS),
    so it also speaks where a build wouldn't use it. The score is the odds of a 3 or 4 over the
    category's own, so that models taught on different ratings can be compared. It can't score a
    category with under 10 ratings, or under 3 on either side."""
    def facts(a):
        return [dict(bpm=b, vendor=v, pack=p) for b, v, p in zip(a.bpm, a.vendor, a.pack)]
    score = np.full(len(new.stars), np.nan)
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
    """The share of pairs put in the right order, averaged over categories by their ratings. A tie
    is a guess. nan: no pairs."""
    total = sounds = 0.0
    for c in np.unique(category):
        s, y = score[category == c], stars[category == c]
        better = np.sign(y[:, None] - y[None, :])
        if better.any():
            agrees = (better * np.sign(s[:, None] - s[None, :])).sum() / np.abs(better).sum()
            total, sounds = total + len(y) * (1 + agrees) / 2, sounds + len(y)
    return total / sounds if sounds else float("nan")


def _new_packs(answers: Answers) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """(taught, asked): which sounds to teach on, and which to score."""
    rng = np.random.default_rng(5)
    for _ in range(DEALS):
        fold = taste.pack_folds(answers.pack, FOLDS, rng)
        for f in np.unique(fold):
            yield fold != f, fold == f


def _later_lists(answers: Answers) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """The same, for each list with FIRST answers before its first one."""
    for name in dict.fromkeys(answers.list):
        asked = answers.list == name
        start = int(np.argmax(asked))
        if start >= FIRST:
            yield np.arange(len(asked)) < start, asked


def _score(answers: Answers, splits, recipes: list[Recipe]) -> tuple[Answers, list[np.ndarray]]:
    """The sounds that were asked about, and each recipe's average score for them: nan where it
    couldn't say even once."""
    times, scores = np.zeros(len(answers.stars)), [np.zeros(len(answers.stars)) for _ in recipes]
    for taught, asked in splits:
        rated, new = answers.at(taught), answers.at(asked)
        new = new._replace(stars=np.full(len(new.stars), np.nan))
        times[asked] += 1
        for score, recipe in zip(scores, recipes):
            score[asked] += recipe(rated, new)
    done = times > 0
    return answers.at(done), [s[done] / times[done] for s in scores]


def _compare(view, category, answers: Answers, scores) -> Result:
    can = int((~np.isnan(scores).any(0)).sum())
    scores = [np.nan_to_num(s) for s in scores]       # can't say: as usual

    def both(rows):
        return [right_order(s[rows], answers.stars[rows], answers.category[rows]) for s in scores]
    champion, challenger = both(slice(None))
    at, rng = taste.pack_numbers(answers.pack), np.random.default_rng(9)
    packs = [np.flatnonzero(at == p) for p in range(at.max() + 1)]
    draws = [both(np.concatenate([packs[i] for i in rng.integers(0, len(packs), len(packs))])) for _ in range(DRAWS)]
    lead = np.array([b - a for a, b in draws])
    lead = lead[~np.isnan(lead)]        # a draw can miss every pair of a small category
    low, high = np.quantile(lead, [.05, .95]) if len(lead) else (np.nan, np.nan)
    return Result(view, category, len(answers.stars), can, champion, challenger, low, high,
                  float((lead > 0).mean()) if len(lead) else np.nan)


def replay(answers: Answers, champion: Recipe = chance_recipe, challenger: Recipe = star_recipe) -> list[Result]:
    """Both views: a line for all sounds, one for the sounds both can score, and one for each
    category with FEWEST ratings, most first."""
    import sklearn.decomposition     # noqa: F401  (loaded before the limit, which only holds what's there)
    import sklearn.linear_model      # noqa: F401
    results = []
    with _limit_threads():
        for view, splits in (("new packs", _new_packs), ("later lists", _later_lists)):
            asked, scores = _score(answers, splits(answers), [champion, challenger])
            names, sizes = np.unique(asked.category, return_counts=True)
            lines = [("all", np.full(len(asked.stars), True)), ("both can score", ~np.isnan(scores).any(0))]
            lines += [(str(names[i]), asked.category == names[i]) for i in np.argsort(-sizes, kind="stable")
                      if sizes[i] >= FEWEST]
            results += [_compare(view, name, asked.at(rows), [s[rows] for s in scores])
                        for name, rows in lines if rows.any()]
    return results
