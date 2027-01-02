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

That test is a contest between the master as it stands and what a sealed model (packs/models.py) would
change in it. In each category, the best-scored sounds the build left out only for want of room or for
their vendor's or pack's share meet the worst-scored picks you haven't rated. `start` fixes the model,
the categories and the sounds that may be asked about. `draw` makes a blind list, a block of 24 and 6
random benched sounds. `report` reads your answers and applies a rule that was fixed before the first
of them (RULE, `decide`). A win changes no pick.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Callable, Iterator
from typing import NamedTuple

import numpy as np

from .. import places
from . import answers, manifests, models, why_log
from .curate import taste
from .curate.copies import CATEGORY_COPY_COS, _copies_within, _copy_vectors
from .curate.families import NEAR_DUP_COS, _limit_threads
from .state import Unreadable
from .vendors import pack_key, vendor_of

FOLDS, DEALS = 10, 5        # packs are dealt into FOLDS groups, DEALS times over, and the scores averaged
FIRST = 300                 # ratings on earlier lists before a later one is scored
FEWEST = 40                 # rated sounds a category needs for a line of its own
DRAWS = 300                 # times the packs are drawn again for a range

BENCHED = "over_budget", "vendor_capped", "pack_capped"     # left out for room or a share, past every other check
ROUND = 0.04                # the share of a category a round changes: a contest's sounds are drawn from twice that
SIDE, EXTRA = 12, 6         # a block's sounds from each side, and its random benched ones, which don't count
CHECK, MOST = 48, 144       # sounds a side at the first check, and at the last
PACK_BLOCKS = 3             # blocks a pack may be in
AHEAD = 2.5                 # standard errors a win must lead by, with and without the biggest vendor. Tuned on invented contests: equal
                            # sides win under 5% of the time, and so does a side where only that vendor's sounds are better
SAME = 0.99                 # rank correlation from which two models' scores are one model's
RULE = f"""\
- Win: from {2 * CHECK} answers on, checked after each block of {2 * SIDE}, the sounds that would come in are {AHEAD} standard errors ahead in stars, with
  no more 1s and 2s, and are still {AHEAD} ahead with the vendor that gives most of them left out of both sides, and {AHEAD} ahead with the wrong kinds left out of both.
- Your stars count as you gave them, also on a sound you called the wrong kind. One you gave none counts as answered and adds no stars. The
  report counts the wrong kinds on each side.
- Lose: not ahead at a check, no win by {2 * MOST}, or the sounds run out before a win.
- Only your own answers count, as they stood when the last of a block's {2 * SIDE} was answered. A list is read once
  all its sounds are answered, the random ones too. The first verdict is sealed and stands.
- Each block also has {EXTRA} random benched sounds. They don't count, but the report shows them: if they do as well as the sounds that would
  come in, benched sounds are simply good, and the model added nothing.
- The same scores never get a second contest, whatever they're called. A new model's needs your yes.
"""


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


# ---- the blind contest ----------------------------------------------------------------------------------------
def _ahead(x, y) -> bool:
    return min(len(x), len(y)) > 1 and x.mean() > y.mean() and x.mean() - y.mean() >= AHEAD * np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))


def decide(ins, outs) -> str:
    """win, lose or "" (not yet), by RULE. ins, outs: (stars or nan, whether it's from the biggest vendor, whether you called it the
    wrong kind) of the sounds that would come in and of the picks that would go, in the order they were asked."""
    a, b = (np.array(side, float).reshape(-1, 3) for side in (ins, outs))
    for n in range(CHECK, min(len(a), len(b), MOST) + 1, SIDE):
        x, y = (side[:n][~np.isnan(side[:n, 0])] for side in (a, b))
        if x[:, 0].sum() * len(y) <= y[:, 0].sum() * len(x):        # (the averages; a side with no stars is never ahead)
            return "lose"
        if (x[:, 0] < 3).sum() <= (y[:, 0] < 3).sum() and _ahead(x[:, 0], y[:, 0]) \
                and all(_ahead(x[x[:, k] == 0, 0], y[y[:, k] == 0, 0]) for k in (1, 2)):
            return "win"
    return "lose" if min(len(a), len(b)) >= MOST else ""


def _log() -> list[dict]:
    """Every line of your answers, the listening apps' newest among them."""
    told = answers.take_in()
    if told["waiting"] or told["unread"]:
        raise Unreadable("some of your answers aren't in the log yet: `fourier review log` names them")
    return answers.check()


class _Heard:
    """The sounds you've said anything about, and any others added since: what a blind list can't hold a copy of."""

    def __init__(self, rows, paths):
        """paths: every sound that may be asked about."""
        on = [r["on"] for r in rows if "path" in r["on"]]
        self.sounds, self.paths = {o["sound"] for o in on}, {o["path"]: None for o in on}
        self.files, self.vectors, self.audio = answers.Files(), _copy_vectors([*self.paths, *paths]), {}

    def new(self, path) -> str | None:
        """The sound's hash, or None: it's one of these, a byte copy, a near copy or another cut of one, or it can't be compared."""
        got = self.files.hashed(path) if path not in self.paths and path in self.vectors else None
        if not got or got[0] in self.sounds:
            return None
        v, others = self.vectors[path][1], [p for p in self.paths if p in self.vectors]
        if others:
            alike = np.stack([self.vectors[p][1] for p in others]) @ v
            close = [path, *(others[i] for i in np.flatnonzero(alike >= CATEGORY_COPY_COS))]
            if alike.max() > NEAR_DUP_COS or _copies_within(close, np.stack([self.vectors[p][1] for p in close]), new={0}, sigs=self.audio):
                return None
        return got[0]

    def add(self, path) -> None:
        self.paths[path] = None

    def first(self, paths, n) -> list[str]:
        """The first n of these that are new, none a copy of one before it."""
        out: list[str] = []
        for p in paths:
            if len(out) < n and self.new(p):
                out.append(p)
                self.add(p)
        return out


def ratings() -> tuple[Answers, list[str]]:
    """Your ratings as a recipe and `replay` take them, and each sound's hash: the last answer for each, in the order given, outside
    drum loops (they have a model of their own). Of copies only the one rated last is here, or a model would be tested on what it was taught."""
    from .ratings import stars_by_source
    answers.catch_up()
    rows, last = _log(), {}
    dead = answers.undone(rows)
    for r in rows:
        if r["act"] in ("import", "rate") and r["id"] not in dead:
            last[r["on"]["sound"]] = r
        elif r["act"] == "pin":             # (it says nothing of when you rated the sound, if you did)
            last.setdefault(r["on"]["sound"], r)
    said = {p: s for p, s in stars_by_source().items() if s[1] not in (None, "DRUMLOOPS")}
    heard = _Heard([], said)
    by = {p: last[got[0]] for p in said if (got := heard.files.hashed(p)) and got[0] in last}
    with _limit_threads():
        paths = heard.first(sorted(by, key=lambda p: (-by[p]["n"], by[p]["on"]["path"] != p)), len(by))[::-1]
    heard.files.save()
    return Answers(np.array([heard.vectors[p][1] for p in paths], float), np.array([said[p][0] for p in paths], float),
                   np.array([said[p][1] for p in paths]), np.array([pack_key(p) for p in paths]),
                   np.array([vendor_of(places.library_rel(p)) for p in paths]), np.full(len(paths), np.nan),
                   np.array([by[p].get("list") or "" for p in paths])), [by[p]["on"]["sound"] for p in paths]


def offered(categories: list[str]) -> dict[str, dict[str, dict[str, int]]]:
    """{category: {"in", "out": {library file: sample id}}}: the sounds the build left out only for room or a share, and its picks."""
    from sqlalchemy import select

    from ..db.models import Sample
    from ..db.session import session_scope
    master = places.master_dir()
    if not why_log.read_routes(master):
        raise Unreadable(f"the reasons kept for {master} aren't from the build that made it")
    picks = {c: {e["src"] for e in d["entries"]} for c, d in manifests.read(master)["categories"].items()}
    held = set().union(*picks.values())
    with session_scope() as s:
        path_of = {i: p for i, p in s.execute(select(Sample.id, Sample.path))}
    left = {c: {int(i) for why in BENCHED for i in ((why_log.read(master, c) or {}).get("out") or {}).get(why, ())} for c in categories}
    return {c: {"in": {p: i for i in left[c] if (p := path_of.get(i)) and p not in held},
                "out": {p: i for i, p in path_of.items() if p in picks[c]}} for c in categories}


def _same(a: dict, b: dict) -> bool:
    """Whether two models put the sounds they both scored in the same order, near enough."""
    both = sorted(a.keys() & b.keys())
    x, y = (np.argsort(np.argsort([m[k] for k in both], kind="stable"), kind="stable") for m in (a, b))
    return len(both) > 1 and float(np.corrcoef(x, y)[0, 1]) >= SAME


def start(contest: str, model: str, categories: list[str], yes: str = "") -> None:
    """Seal what the contest is about: the model, the categories, and for each the sounds that may be asked about.
    yes: what you said when you agreed to this contest, which every one after the first needs."""
    scores, had = models.scores(model), [r for r in models.registry() if r["act"] == "contest"]
    for r in had:
        if _same(scores, models.scores(r["model"])):
            raise ValueError(f"{model} scores sounds as {r['model']} does, which had its contest. Another try is another chance to win by luck")
    if had and not yes.strip():
        raise ValueError("there has been a contest: another needs your yes")
    rows, both = _log(), offered(categories)
    pools, heard = {}, _Heard(rows, [p for sides in both.values() for ps in sides.values() for p in ps])

    def ranked(category, side):
        up = 1 if side == "out" else -1
        return sorted((p for p, i in both[category][side].items() if (i, category) in scores), key=lambda p: (up * scores[both[category][side][p], category], p))
    with _limit_threads():
        for c in categories:
            n = 2 * max(1, round(ROUND * len(both[c]["out"])))
            go = heard.first(ranked(c, "out"), n)
            for p in both[c]["out"]:        # (what comes in can't be a copy of any pick, either)
                heard.add(p)
            pools[c] = {"in": heard.first(ranked(c, "in"), n), "out": go}
            if short := [f"{len(ps)} {side}" for side, ps in pools[c].items() if len(ps) < n]:
                raise ValueError(f"{c} needs {n} sounds a side to draw from, and has {', '.join(short)}")
    heard.files.save()
    rng, vendors = random.Random(contest), Counter(vendor_of(places.library_rel(p)) for pool in pools.values() for p in pool["in"])
    benched = {c: sorted(both[c]["in"].keys() - set(pools[c]["in"])) for c in categories}
    some = [(c, p) for c, ps in benched.items() for p in rng.sample(ps, min(len(ps), 10 * EXTRA))]
    doc = {"pools": pools, "random": rng.sample(some, len(some)), "biggest": max(sorted(vendors), key=vendors.__getitem__)}
    models.seal("contest", f"contests/{contest}", {"contest.json": json.dumps(doc, ensure_ascii=False).encode()}, model=model, yes=yes)


def _blocks(contest) -> list[tuple[dict, list[dict]]]:
    """(the registry's line, the sounds) of each block so far. Unreadable if the contest, its model or a block has changed."""
    models.check(models.check(f"contests/{contest}")["model"])
    names = [r["id"] for r in models.registry() if r["act"] == "block" and r["contest"] == contest]
    return [(models.check(n), json.loads(models.read(n, "block.json"))) for n in names]


def draw(contest: str) -> tuple[str, list[tuple[str, str]]]:
    """Seal the next block and return its list: (the id to queue it under, [(library file, category)] in the order to hear them).
    The blocks up to the first check can wait at once. After that, a block is drawn only when the ones before it leave the contest open.
    If the sounds left don't fill one, the contest is lost."""
    so_far, rows = _blocks(contest), _log()
    if len(so_far) * SIDE >= CHECK and ((r := report(contest)).says or r.waiting):
        raise ValueError(f"no block to draw: {r.says or f'{r.waiting} sounds of the last ones wait for your answer'}")
    doc = json.loads(models.read(f"contests/{contest}", "contest.json"))
    name = f"{contest}-{len(so_far) + 1}"
    rng, asked = random.Random(name), [x for _row, sounds in so_far for x in sounds]
    heard = _Heard(rows, [*(p for c in doc["pools"].values() for side in c.values() for p in side), *(p for _c, p in doc["random"]),
                          *(x["path"] for x in asked)])
    for x in asked:
        heard.add(x["path"])
        heard.sounds.add(x["sound"])
    turns = Counter(x["category"] for x in asked if x["side"] == "in")
    in_blocks = Counter(k for _row, sounds in so_far for k in {pack_key(x["path"]) for x in sounds if x["side"] != "random"})
    here: dict = {"in": set(), "out": set()}
    left = {c: {side: rng.sample(ps, len(ps)) for side, ps in pool.items()} for c, pool in doc["pools"].items()}
    block: list[dict] = []

    def take(c, side):
        for p in left[c][side]:
            k = pack_key(p)
            if k not in here[side] and in_blocks[k] < PACK_BLOCKS and (sound := heard.new(p)):
                return {"path": p, "sound": sound, "category": c, "side": side}
        return None
    with _limit_threads():
        order = rng.sample(sorted(left), len(left))
        while len(block) < 2 * SIDE:
            if not order:
                pool = [p for c in doc["pools"].values() for side in c.values() for p in side]
                if gone := [p for p in pool if p not in heard.vectors or not heard.files.hashed(p)]:     # (no reason to lose)
                    raise Unreadable(f"{contest}: {len(gone)} of its sounds can't be read or aren't in the CLAP index")
                report(contest, over=True)
                raise ValueError("no block to draw: lose. The sounds left to ask about don't fill one")
            c = min(order, key=turns.__getitem__)
            pair = [x for side in ("in", "out") if (x := take(c, side))]
            if len(pair) < 2:
                order.remove(c)
                continue
            turns[c] += 1
            for x in pair:
                here[x["side"]].add(pack_key(x["path"]))
                heard.add(x["path"])
                heard.sounds.add(x["sound"])
            block += pair
        for c, p in doc["random"]:
            if len(block) < 2 * SIDE + EXTRA and (sound := heard.new(p)):
                block.append({"path": p, "sound": sound, "category": c, "side": "random"})
                heard.add(p)
    heard.files.save()
    rng.shuffle(block)
    models.seal("block", f"blocks/{name}", {"block.json": json.dumps(block, ensure_ascii=False).encode()}, contest=contest)
    return name, [(x["path"], x["category"]) for x in block]


class Report(NamedTuple):
    """Where a contest stands."""
    says: str               # win, lose or "" (not yet)
    answers: int            # those the rule has read: whole blocks, in the order drawn
    waiting: int            # sounds of the blocks after them you haven't answered, the random ones too
    lead: float             # stars, what would come in less what would go
    without: float          # the same without the biggest vendor
    lows: list[int]         # 1s and 2s: coming in, going
    wrong: list[int]        # those you called the wrong kind, whatever their stars: coming in, going
    stars: list[float]      # the average of what would come in, of what would go, and of the random benched sounds,
    extras: int             # of which you've answered this many
    categories: dict[str, list[float]]      # pairs heard, and the lead


def _answers(rows, name, sounds) -> dict[str, tuple[float, bool]]:
    """{sound: (your stars on this block's list or nan, whether you called it the wrong kind there)}, as they stood when the last of its 24 was answered, whatever you said or took back since.
    The random sounds', which count for nothing, as they stand now."""
    random_ones = {x["sound"] for x in sounds if x["side"] == "random"}
    asked = {x["sound"] for x in sounds} - random_ones

    def stand(rows):
        dead = answers.undone(rows)
        out: dict[str, tuple[float, bool]] = {}
        for r in rows:
            if r.get("list") == name and r["act"] in ("rate", "misfiled") and r["by"] == "you" and r["id"] not in dead:
                stars, wrong = out.get(r["on"]["sound"], (float("nan"), False))
                out[r["on"]["sound"]] = r["is"].get("stars", stars), wrong or r["act"] == "misfiled"
        return out
    now = stand(rows)
    for i, r in enumerate(rows):
        if (r.get("list") == name or r["act"] == "undo") and asked <= (then := stand(rows[:i + 1])).keys():
            return {h: then[h] for h in asked} | {h: now[h] for h in random_ones & now.keys()}
    return {h: now[h] for h in (asked | random_ones) & now.keys()}


def report(contest: str, over: bool = False) -> Report:
    """Read your answers to a contest's lists, or its verdict once there is one. An answer counts on the list that asked, given after it was sealed.
    over: no sounds are left for another block, so no win is a loss."""
    blocks, verdict = _blocks(contest), f"verdicts/{contest}"
    if any(r["id"] == verdict for r in models.registry()):
        return Report(**json.loads(models.read(verdict, "report.json")))
    rows, biggest = _log(), json.loads(models.read(f"contests/{contest}", "contest.json"))["biggest"]
    heard: dict = {"in": [], "out": [], "random": []}      # (stars, from the biggest vendor, the wrong kind, category)
    waiting, says = 0, ""
    for row, sounds in blocks:
        asked = {x["sound"]: x for x in sounds}
        if early := [r["n"] for r in rows if r["on"].get("sound") in asked and r["n"] <= row["lines"]]:
            raise Unreadable(f"{row['id']}: line {early[0]} of your answers is about one of its sounds, from before it was sealed")
        said = _answers(rows, row["id"].split("/")[1], sounds)
        left = sum(h not in said for h in asked)
        if says or waiting or left:
            waiting += left
            continue
        for h, x in asked.items():
            stars, wrong = said[h]
            heard[x["side"]].append((stars, vendor_of(places.library_rel(x["path"])) == biggest, wrong, x["category"]))
        says = decide(*([h[:3] for h in heard[side]] for side in ("in", "out")))
    says = says or ("lose" if over else "")

    def average(side, keep=lambda h: True):
        got = [h[0] for h in heard[side] if keep(h) and not np.isnan(h[0])]
        return float(np.mean(got)) if got else 0.0

    def lead(keep=lambda h: True):
        return average("in", keep) - average("out", keep)
    got = Report(says, len(heard["in"]) + len(heard["out"]), waiting, lead(), lead(lambda h: not h[1]),
                 [sum(h[0] < 3 for h in heard[side]) for side in ("in", "out")],
                 [sum(h[2] for h in heard[side]) for side in ("in", "out")], [average(side) for side in heard], len(heard["random"]),
                 {c: [n, lead(lambda h, c=c: h[3] == c)] for c, n in sorted(Counter(h[3] for h in heard["in"]).items())})
    if says:
        models.seal("verdict", verdict, {"report.json": json.dumps(got._asdict()).encode()}, contest=contest)
    return got
