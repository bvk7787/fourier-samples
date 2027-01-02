"""Once enough of a category is rated, its room and picks follow the ratings (curate/taste.py).
Invented names only."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from fourier.packs import ratings as R
from fourier.packs.curate import families, taste
from helpers import save_store


def _rec(i, vendor="Acme", pack="One", bpm=170.0, **k):
    return dict(id=i, row=i, path=f"/lib/SampleLibrary/{vendor}/{pack}/Loop {i:03d}.wav", vendor=vendor, bpm=bpm,
                bpm_fold=bpm, clip=0, sup=1, qual=1.0, fav=0, **k)


@pytest.fixture(autouse=True)
def _packs(monkeypatch):
    monkeypatch.setattr(taste._vendors, "pack_key", lambda p: "/".join(p.split("/")[3:5]) if p else None)


def _facts(n, **k):
    return [dict(dict(bpm=170.0, vendor="Acme", pack="Acme/One"), **k)] * n


def test_chances_follow_tempo_then_vendor_then_pack():
    rated = (_facts(20) + _facts(20, bpm=100.0) + _facts(10, bpm=100.0, vendor="Qzv", pack="Qzv/A")
             + _facts(10, bpm=100.0, vendor="Qzv", pack="Qzv/B"))
    liked = [True] * 18 + [False] * 2 + [False] * 18 + [True] * 2 + [True] * 9 + [False] + [False] * 9 + [True]
    ask = [dict(bpm=b, vendor=v, pack=p) for b, v, p in [
        (170.0, "Acme", "Acme/One"), (171.0, "New", "New/X"), (100.0, "Acme", "Acme/One"), (100.0, "New", "New/X"),
        (100.0, "Qzv", "Qzv/A"), (100.0, "Qzv", "Qzv/B"), (100.0, "Qzv", "Qzv/C")]]
    fast, fast_new, slow, slow_new, qa, qb, qc = taste.chances(ask, rated, liked)
    assert fast > fast_new > 0.75 and slow < slow_new < 0.4         # a tempo speaks for a new vendor, less surely
    assert qa > qc > qb and qa > 0.6 and qb < 0.4                   # packs of one vendor can differ
    assert abs(taste.chances([dict(bpm=None, vendor=None, pack=None)], _facts(8, bpm=None), [True] * 6 + [False] * 2)[0]
               - 0.75) < 0.05                                       # one-shots: no tempo, everything counts


def _rated(n=80, seed=0, signal=2.0):
    """n rated loops over 8 packs; the sound says which are liked when signal > 0."""
    rng = np.random.default_rng(seed)
    liked = np.array([i % 2 == 0 for i in range(n)])
    X = rng.normal(size=(n + 200, 16)).astype("float32")
    X[:n, 0] += signal * np.where(liked, 1, -1)
    return [_rec(i, pack=f"P{i // 10}", bpm=100.0) for i in range(n)], np.where(liked, 4, 2), X


def test_the_model_acts_only_when_it_ranks_your_ratings_well():
    pool = [_rec(i, pack=f"N{i % 5}", bpm=100.0) for i in range(80, 280)]
    rated, stars, X = _rated()
    assert "counts too" in taste.read_ratings(pool, rated, stars, X, 100)
    chance = np.array([r["chance"] for r in pool])          # packs never rated, one tempo: the sound tells them apart
    assert np.corrcoef(chance, X[80:, 0])[0, 1] > 0.8 and chance.min() > 0.05 and chance.max() < 0.95
    pool = [_rec(i, pack=f"N{i % 5}", bpm=100.0) for i in range(80, 280)]
    rated, stars, X = _rated(signal=0.0, seed=3)
    said = taste.read_ratings(pool, rated, stars, X, 100)
    share, pairs = taste.model_test(np.stack([X[r["row"]] for r in rated]).astype(float), stars.astype(float),
                                    [taste._facts(r) for r in rated])
    assert pairs > 100 and (share >= taste.MODEL_PASS) == ("counts too" in said)
    assert "sits out" not in said or len({r["chance"] for r in pool}) == 1


def test_the_models_test_never_sees_the_pack_it_ranks(monkeypatch):
    rated, stars, X = _rated()
    seen = []
    real = taste._model
    monkeypatch.setattr(taste, "_model", lambda A, s, B: seen.append((len(A), len(B))) or real(A, s, B))
    taste.model_test(np.stack([X[r["row"]] for r in rated]).astype(float), stars.astype(float),
                     [taste._facts(r) for r in rated])
    assert seen == [(70, 80)] * 8


@pytest.mark.acceptance("A30")
@pytest.mark.parametrize("stars", [[4] * 30 + [2] * 20, [4] * 70 + [2] * 10, [2] * 70])
def test_too_few_ratings_change_nothing(stars):
    rated, _s, X = _rated()
    pool = [_rec(i) for i in range(80, 90)]
    before = [dict(r) for r in pool]
    assert taste.read_ratings(pool, rated[:len(stars)], stars, X, 100) is None and pool == before


def test_room_follows_the_weights_and_folders_keep_their_files():
    can, least = dict(fast=400, slow=400, whole=20, other=60), dict(fast=12, slow=12, whole=6, other=6)
    share = lambda budget: families._share_ranges(can, dict(fast=360.0, slow=80.0, whole=2.0, other=30.0), least,
                                                  {"whole"}, budget)
    got = share(300)
    assert sum(got.values()) == 300 and got["whole"] == 20
    assert abs(got["fast"] / got["slow"] - 4.5) < 0.2 and abs(got["fast"] / got["other"] - 12) < 1
    assert share(30) == dict(fast=12, slow=12, whole=20, other=6) and share(5000) == can      # its least, and its most
    divide = families._divide_range
    first = divide(100, [300, 40], [0, 0], [0, 0], 6, 120)
    assert sum(first) == 100 and first[0] > first[1] and divide(100, [310, 30], first, [0, 0], 6, 120) == first
    assert divide(100, [300, 40], [10, 38], [0, 0], 6, 120)[1] >= 38                      # room to spare: they stay
    assert divide(20, [300, 40], [10, 38], [0, 15], 6, 120) == [6, 15]                    # a floor, and the Keeps
    assert divide(500, [300, 40], [0, 0], [0, 0], 6, 120) == [120, 40]


def test_places_a_range_cant_hold_go_to_other_ranges():
    hand = families._hand_on
    assert hand([120, 40, 10], 200, [120, 90, 90], [0, 0, 0], [9.0, 6.0, 3.0]) == [120, 54, 26]
    assert hand([120, 40, 10], 200, [120, 90, 90], [120, 40, 40], [9.0, 6.0, 3.0]) == [120, 40, 40]    # as last time
    assert hand([120, 40, 10], 170, [120, 90, 90], [0, 0, 90], [1.0, 1.0, 1.0]) == [120, 40, 10]        # nothing over
    assert hand([5, 5], 30, [6, 7], [0, 0], [1.0, 1.0]) == [6, 7]


def test_a_likelier_file_is_picked_among_its_equals():
    P = np.zeros((20, 3))
    recs = [_rec(i, chance=0.9 if i == 13 else 0.1) for i in range(20)]
    assert families._stable_pick(list(range(20)), 1, recs, P) == [13]
    recs = [dict(r, level="good" if r["id"] == 2 else None) for r in recs]
    assert families._stable_pick(list(range(20)), 1, recs, P) == [2]      # a rating comes before a guess


def test_a_folder_picks_from_a_shortlist_of_the_likeliest():
    """Twenty sounds far apart, five places: variety alone would take from all of them."""
    P, ids = np.eye(20) * 10, list(range(20))
    recs = [_rec(i, chance=0.9 if i < 8 else 0.1) for i in ids]
    assert set(families._stable_pick(ids, 5, recs, P)) <= set(range(8))
    same = [_rec(i, chance=0.5) for i in ids]
    assert families._shortlist(ids, 5, same) == ids                         # as likely: the sound decides
    assert families._shortlist(ids, 5, [_rec(i) for i in ids]) == ids       # no ratings: as before


def test_an_unlikely_file_of_the_last_build_keeps_its_place():
    P, ids = np.eye(20) * 10, list(range(20))
    recs = [_rec(i, chance=0.9 - 0.04 * i, incumbent=i in (9, 15)) for i in ids]
    got = families._stable_pick(ids, 5, recs, P)
    assert {9, 15} <= set(got) and max(set(got) - {9, 15}) < 9        # a new one has to be among the likeliest
    recs = [dict(r, incumbent=r["id"] in got) for r in recs]
    assert set(families._stable_pick(ids, 5, recs, P)) == set(got)          # and a rebuild moves nothing
    rated = [dict(r, level="good" if r["id"] == 19 else None) for r in recs]
    assert 19 in families._stable_pick(ids, 5, rated, P)                    # a rating isn't a guess


def test_the_store_gives_the_four_ratings_only(tmp_path):
    p = tmp_path / "ratings.json"
    save_store({"ratings": {f"/l/{v}.wav": dict(verdict=v, category="KICKS")
                            for v in ("keep", "good", "fine", "drop", "misfiled")}}, str(p))
    assert R.stars_by_source(str(p)) == {"/l/keep.wav": (4, "KICKS"), "/l/good.wav": (3, "KICKS"),
                                         "/l/fine.wav": (2, "KICKS"), "/l/drop.wav": (1, "KICKS")}


def test_the_pack_limit_leaves_enough_to_fill_the_budget():
    assert taste.pack_limit({"A": 500, "B": 300, "C": 300, "D": 300, "E": 300}, 300) == 60       # 20%
    assert taste.pack_limit({"A": 400}, 300) == 300                                              # one pack: no limit
    assert taste.pack_limit({"A": 400, "B": 50}, 300) == 250
    assert taste.pack_limit({"A": 400, "B": 50, None: 400}, 300) == 60           # sounds in no pack aren't limited
    assert taste.pack_limit({"A": 3}, 300) == 60


def test_no_pack_crowds_out_the_rest_but_what_you_rated_stays():
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(240, 8)).astype("float32")

    def pool(prev=(), keeps=(3, 9), good=(5, 6)):
        return [_rec(i, pack="Big" if i < 200 else "Small", incumbent=i in prev, pin=i in keeps,
                     zone=("full", int(i % 4 == 0)), level="good" if i in good else None) for i in range(240)]

    def left(**k):
        out = taste.seat_packs(pool(**k), emb, 50)
        assert set(out.values()) == {"Acme/Big"}
        return set(range(200)) - set(out)
    big = left()
    ranges = lambda ids: [sum(i % 4 == 0 for i in ids), sum(i % 4 != 0 for i in ids)]
    assert len(big) == 50 and {3, 5, 6, 9} <= big and abs(ranges(big)[0] - 12) <= 2
    assert left(prev=big) == big
    assert set(range(100, 150)) <= left(prev=range(100, 150)) # the last build's picks all stay, whatever the limit
    assert set(range(40)) <= left(good=range(40))             # every 3 before any unrated file
    assert left(keeps=range(60)) == set(range(60))            # Keeps can pass the limit, and use it up
    assert taste.seat_packs(pool(), emb, 200) == {}


def test_a_pack_over_its_limit_gives_its_likeliest():
    emb = np.random.default_rng(0).normal(size=(200, 8)).astype("float32")
    recs = [_rec(i, chance=0.9 if i % 2 else 0.2) for i in range(200)]
    out = taste.seat_packs(recs, emb, 40)
    assert len(out) == 160 and all(i % 2 for i in set(range(200)) - set(out))


@pytest.mark.acceptance("A30")
def test_a_build_gives_room_to_what_you_like_and_then_stays_put(monkeypatch, tmp_path):
    """A whole drum loop build: fast loops are liked and slow ones aren't, and one pack holds most
    of the fast ones. Rebuilds move nothing, and neither do ratings of other loops."""
    from fourier.packs import curate as C
    from fourier.packs.curate import category, sticky
    from test_cloud_only import _cloud, _kicks
    N = 600
    paths, _build = _kicks(monkeypatch, tmp_path, n=N)
    _cloud(monkeypatch, [])
    monkeypatch.setattr("fourier.packs.curate.copies.CATEGORY_COPY_COS", 1.0)      # (_kicks' files hold one sound)
    fast = lambda i: i % 2 == 0
    pack = {p: "V/Big" if fast(i) and i < 400 else f"V/P{i % 7}" for i, p in enumerate(paths)}
    monkeypatch.setattr(taste._vendors, "pack_key", lambda p: pack.get(p, "V/Rated"))
    pool, said = category._select_records, []

    def loops(*a, **k):
        rec, fm, stats = pool(*a, **k)
        was = set().union(set(), *sticky._previous_families("DRUMLOOPS").values())
        out = []
        for r in rec:
            bpm = (170.0 if fast(r["id"]) else 100.0) + r["id"] % 15
            out.append(dict(r, vendor="V", bpm=bpm, bpm_fold=bpm, bpm_src="name", band="full", incumbent=r["path"] in was))
        return out, fm, dict(stats, gated_out=0)
    monkeypatch.setattr(category, "_select_records", loops)
    known = [_rec(i, vendor="V", bpm=170.0 if fast(i) else 100.0) for i in range(80)]
    stars, n = [4 if fast(i) != (i < 4) else 2 for i in range(80)], iter(range(9))

    def build(prev=(), rated=True):
        monkeypatch.setattr(category, "rated_records", lambda *a: (known, stars) if rated else ([], []))
        sticky._PREV_FAMS.clear()
        sticky._PREV_FAMS.update(doc={"categories": {"DRUMLOOPS": {"entries": prev}}}, moves={})
        _s, es = C.build_taxonomy(None, "DRUMLOOPS", str(tmp_path / f"m{next(n)}"), homes={}, support={}, votes={},
                                  loudness=False, return_entries=True, budget_override=240, log=said.append)
        return {e["src"]: e for e in es}
    count = lambda es, want: sum(want(paths.index(p)) for p in es)
    try:
        before = build(rated=False)
        assert 100 <= count(before, fast) <= 140 and not any("ratings" in m for m in said)
        assert set(build(list(before.values()))) == set(before)         # (rated since: only the picks a build makes anew follow it)
        first = build()
        assert len(first) == len(before) and count(first, fast) > count(before, fast)
        assert sum(pack[p] == "V/Big" for p in first) <= 48             # 20% of 240
        assert any("at most 48 files a pack" in m for m in said)
        again = build(list(first.values()))
        assert set(again) == set(first) == set(build(list(again.values())))
    finally:
        sticky._PREV_FAMS.clear()


class _Library:
    """A made-up library of drum loops in sixty packs of different appeal, and builds of it up to the
    picks. big: one pack holds 40% of it, and packs you like sound alike, so the sound counts."""

    def __init__(self, mp, tmp_path, seed, big=False, n=2400, heard=200, pairs=200):
        from fourier.packs.curate import category, prompts, sticky
        from test_cloud_only import _cloud
        self.mp, self.out, self.log, self.category, self.sticky = mp, tmp_path, [], category, sticky
        rng = np.random.default_rng(seed)
        emb, pk = rng.standard_normal((n, 16)).astype("float32"), rng.integers(0, 60, n)
        if big:
            pk[rng.random(n) < .4] = 0
        fast, appeal = rng.random(n) < .6, rng.random(60)
        if big:
            emb[:, 0] += 6 * (appeal[pk] - .5)
        bpm = [(170. if fast[i] else 100.) + i % 23 for i in range(n)]
        self.paths = paths = [f"/lib/SampleLibrary/V/P{pk[i]}/Loop {i:04d}.wav" for i in range(n)]
        self.rec = [dict(id=i, row=i, path=paths[i], pack=f"P{pk[i]}", clip=0, br=.5, atk=10., dec=300., sub=.1, noi=.3,
                         har=.7, cr=4., tune=None, bpm=bpm[i], bpm_fold=bpm[i], bpm_src="name", band="full", sup=1,
                         qual=1., fav=0, ab=[], vendor="V") for i in range(n)]
        self.rows = [SimpleNamespace(id=i, path=p) for i, p in enumerate(paths)]
        ids = [int(i) for i in rng.choice(n, heard, replace=False)]
        self.known = [_rec(i, vendor="V", pack=f"P{pk[i]}", bpm=170. if fast[i] else 100.) for i in ids]
        self.stars = [4 if rng.random() < appeal[pk[i]] else 2 for i in ids]
        for i, stars in zip(ids, self.stars):
            self.rec[i].update(dict(pin=True) if stars == 4 else dict(level="fine"))
        _cloud(mp, [])
        mp.setattr("fourier.packs.curate.copies.CATEGORY_COPY_COS", 1.0)
        mp.setattr(category, "index_stale", lambda s: (False, n, n))
        mp.setattr(category, "load_index", lambda: (np.arange(n), emb))
        mp.setattr(category, "_fetch_rows", lambda *a, **k: self.rows)
        mp.setattr(prompts, "embed_text", lambda t: np.random.default_rng(len(t)).standard_normal(16).astype("float32"))

        def pool(*a, **k):      # the first `pairs` files are near-copies in twos: the last build's stands for its pair
            was = set().union(set(), *sticky._previous_families("DRUMLOOPS").values())
            gone = lambda r: (r["id"] < pairs and not r.get("pin") and not r.get("level") and r["path"] not in was
                              and paths[r["id"] ^ 1] in was)
            return [dict(r) for r in self.rec if not gone(r)], set(), dict(twins=0, gated_out=0)
        mp.setattr(category, "_select_records", pool)

        def stop(b):
            raise _Picked(b)
        mp.setattr(category, "_name_folders", stop)

    def build(self, prev=None, stars=None, budget=480, **k):
        """The build after `prev`: a category of its manifest, with the state it was made from (b)."""
        from fourier.packs import curate as C
        stars = self.stars if stars is None else stars
        self.mp.setattr(self.category, "rated_records", lambda *a: (self.known, stars) if stars else ([], []))
        self.sticky._PREV_FAMS.clear()
        self.sticky._PREV_FAMS.update(doc={"categories": {"DRUMLOOPS": prev or {"entries": []}}}, moves={})
        try:
            with pytest.raises(_Picked) as e:
                C.build_taxonomy(None, "DRUMLOOPS", str(self.out / "m"), homes={}, support={}, votes={}, loudness=False,
                                 return_entries=True, budget_override=budget, log=self.log.append, **k)
        finally:
            self.sticky._PREV_FAMS.clear()
        b = e.value.args[0]
        got = dict(entries=[dict(src=b.rec[i]["path"], family=f"f{j}") for j, c in enumerate(b.clusters) for i in c["_pick"]])
        got["filled"] = b.filled
        if b.f is not None:
            got["budget"] = int(b.budget)
        self.b = b
        return got


class _Picked(Exception):
    """Stops a build once its files are picked."""


def _srcs(m):
    return {e["src"] for e in m["entries"]}


@pytest.mark.parametrize("seed, big", [(2, False), (0, True), (4, True)])
def test_a_rebuild_moves_no_loop_you_didnt_rate(monkeypatch, tmp_path, seed, big):
    """A loop nobody picked can change folders from build to build, a near-copy can stand in for another, and
    every rating changes the other loops' chances. The last build's loops stay through all of it."""
    lib = _Library(monkeypatch, tmp_path, seed, big)
    first = lib.build()
    assert len(_srcs(first)) == 480 and (not big or any("counts too" in m for m in lib.log))
    again = lib.build(first)
    assert _srcs(again) == _srcs(first) == _srcs(lib.build(again))
    assert _srcs(lib.build(again, stars=[2] * 20 + lib.stars[20:])) == _srcs(again)
    new = [dict(r, id=r["id"] + 5000, path=r["path"].replace("/V/", "/New/"), pin=None, level=None) for r in lib.rec[-300:]]
    lib.rec += new                                                      # (a new pack that sounds just like it)
    assert _srcs(lib.build(again)) == _srcs(again)


def test_a_rebuild_replaces_only_a_pick_that_is_gone(monkeypatch, tmp_path):
    lib = _Library(monkeypatch, tmp_path, 0, True)
    first = lib.build(lib.build(stars=[]))
    gone = next(e for e in first["entries"] if lib.paths.index(e["src"]) >= 200 and not lib.rec[lib.paths.index(e["src"])].get("pin"))
    lib.rec = [r for r in lib.rec if r["path"] != gone["src"]]
    again = lib.build(first)
    assert _srcs(first) - _srcs(again) == {gone["src"]} and len(_srcs(again)) == 480


@pytest.mark.parametrize("seed", [0, 2])
def test_a_scaled_rebuild_keeps_its_budget(monkeypatch, tmp_path, seed):
    """A scaled budget follows the gated pool's size, which near-copies change by themselves."""
    lib = _Library(monkeypatch, tmp_path, seed, True)
    scale = {"scale": {"factor": .2, "samples": 5000}}
    first = lib.build(lib.build(stars=[], **scale), **scale)
    again = lib.build(first, **scale)
    assert again["budget"] == first["budget"] and _srcs(again) == _srcs(first)


@pytest.mark.parametrize("seed", [0, 1])
def test_loops_rated_2_fill_only_what_the_others_cant(monkeypatch, tmp_path, seed):
    lib = _Library(monkeypatch, tmp_path, seed, n=500, heard=200, pairs=0)
    twos = {r["path"] for r in lib.rec if r.get("level") == "fine"}
    others = len(lib.rec) - len(twos)
    monkeypatch.setattr(taste, "INSTRUMENT_PACK_MAX_SHARE", 1.0)
    got = _srcs(lib.build(budget=others - 60))
    assert len(got) == others - 60 and not got & twos
    full = lib.build(budget=others + 5)
    assert len(_srcs(full)) == others + 5 and len(_srcs(full) & twos) == 5
    assert _srcs(lib.build(full, budget=others + 5)) == _srcs(full)         # (rated before that build, which took them all the same)


def test_one_2_doesnt_stop_a_pack_giving_its_likeliest():
    emb = np.random.default_rng(0).normal(size=(200, 8)).astype("float32")
    recs = [_rec(i, chance=0.9 if i % 2 else 0.2, level="fine" if i == 1 else None) for i in range(200)]
    kept = set(range(200)) - set(taste.seat_packs(recs, emb, 40))
    assert len(kept) == 40 and all(i % 2 for i in kept) and 1 not in kept
    recs = [_rec(i, chance=0.9 if i % 2 else 0.2, incumbent=i < 50) for i in range(200)]
    assert set(range(50)) <= set(range(200)) - set(taste.seat_packs(recs, emb, 40))      # the last build's all stay
    recs = [_rec(i, pack="A" if i < 100 else "B", level="fine" if 100 <= i < 190 else None) for i in range(200)]
    assert taste.pack_limit(taste.pack_supply(recs), 100) == 90         # B's 2s don't hold A's others back


def test_a_range_with_more_places_than_its_folders_hold_hands_them_on(monkeypatch, tmp_path):
    lib = _Library(monkeypatch, tmp_path, 0, True)
    lib.build(lib.build(stars=[]))
    b, total = lib.b, sum(lib.b.shares.values())
    held = [len(lib.category._open(b, c["idxs"])) for c in b.clusters]
    zone = [b.rec[c["idxs"][0]]["zone"] for c in b.clusters]
    room = lambda ceil, z=None: sum(min(ceil, n) for n, at in zip(held, zone) if z in (None, at))
    b.ceil = next(c for c in range(b.ceil, 0, -1) if any(room(c, z) < n for z, n in b.shares.items()))
    assert room(b.ceil) >= total
    got = lib.category._places_by_range(b)
    assert sum(got) == total and max(got) <= b.ceil


def test_many_unlikely_loops_dont_add_up_to_a_range_you_like():
    rated = [_rec(i, bpm=170.0 if i % 2 else 100.0, pack=f"P{i % 4}") for i in range(80)]
    stars = [(4 if i % 20 != 1 else 2) if i % 2 else (4 if i % 8 == 0 else 2) for i in range(80)]
    pool = [_rec(i, bpm=170.0 if i < 100 else 100.0, pack=f"P{i % 40}") for i in range(80, 480)]
    X = np.random.default_rng(0).normal(size=(480, 8)).astype("float32")
    taste.read_ratings(pool, rated, stars, X, 100)
    fast, slow = ([r for r in pool if r["bpm"] == b] for b in (170.0, 100.0))
    weigh = lambda rs, k: sum(r[k] for r in rs) / len(rs)
    assert weigh(fast, "chance") > 0.8 and 0.15 < weigh(slow, "chance") < 0.4
    # a likely loop counts for more than its chance says beside an unlikely one
    assert weigh(fast, "weight") / weigh(slow, "weight") > 1.4 * weigh(fast, "chance") / weigh(slow, "chance")


def _loops(slow_held=0, n_slow=120, n_fast=600):
    """Loops of forty packs, the slow ones unlikely to be liked; `slow_held` of them in the previous build."""
    recs = [dict(id=i, row=i, path=f"/l/Acme/Qzv {i % 40}/loop {i}.wav", vendor="Acme", band="full", clip=0, qual=0.0, sup=1,
                 bpm=(82.0 if i % 2 else 97.0) if i < n_slow else 170.0, bpm_fold=None, weight=0.05 if i < n_slow else 0.8, chance=0.5) for i in range(n_slow + n_fast)]
    for r in recs[:slow_held]:
        r["incumbent"] = True
    return recs


def _shares(monkeypatch, share, change=None, **k):
    from collections import Counter
    from types import SimpleNamespace

    from fourier.packs.curate import category as K
    from fourier.packs.curate_config import CATEGORIES
    monkeypatch.setattr(K, "SLOW_LOOP_SHARE", share)
    recs = _loops(**k)
    if change:
        change(recs)
    b = SimpleNamespace(cfg=CATEGORIES["DRUMLOOPS"], rec=recs, emb_n=np.eye(len(recs), 64, dtype=np.float32) + 0.01, budget=200, f=None, alloc_floor=6,
                        why={}, stats={}, category="DRUMLOOPS", log=lambda s: None, over_pack=set())
    K._share_room(b, lambda idx: 6)
    got = Counter()
    for (_band, z), places in b.shares.items():
        got["slow" if all((r["bpm"] or 999) <= 110 for r in recs if r.get("zone") == (_band, z)) else "fast"] += places
    return got, b.shares


def test_slow_loops_have_a_least_share_whatever_your_ratings_say(monkeypatch):
    """Ratings of breaks leave a dub groove almost no room (SLOW_LOOP_SHARE)."""
    before, _ = _shares(monkeypatch, 0.0)
    got, _ = _shares(monkeypatch, 0.25)
    assert before["slow"] < 20 and got == dict(slow=50, fast=150)
    assert _shares(monkeypatch, 0.5)[0]["slow"] == 100 and _shares(monkeypatch, 0.9)[0]["slow"] == 120      # never more than there are


def test_the_last_builds_slow_loops_keep_their_ranges_places(monkeypatch):
    def held(recs):
        for r in [r for r in recs if r["bpm"] == 97.0][:44] + [r for r in recs if r["bpm"] == 82.0][:6]:
            r["incumbent"] = True
    of = lambda shares: sorted(n for (_b, z), n in shares.items() if n < 100)  # noqa: E731
    assert of(_shares(monkeypatch, 0.25, change=held)[1]) == [6, 44] and of(_shares(monkeypatch, 0.25)[1]) == [25, 25]

    def keeps(recs):                            # eight you keep in the range that had six places
        held(recs)
        for r in [r for r in recs if r["bpm"] == 82.0][-8:]:
            r["pin"] = True
    assert min(of(_shares(monkeypatch, 0.25, change=keeps)[1])) >= 8


def test_a_slow_share_stands_a_loop_with_no_tempo_and_never_passes_the_budget(monkeypatch):
    def odd(recs):
        recs[-1].update(bpm=None, pin=True)
        recs[1]["bpm"] = 109.0
    got, zones = _shares(monkeypatch, 0.25, change=odd)
    assert sum(zones.values()) == 200 and got["slow"] >= 50
    for share in (0.65, 1.0, 25):
        assert sum(_shares(monkeypatch, share)[1].values()) == 200


def test_a_raised_slow_share_swaps_in_as_many_slow_loops_as_it_takes(monkeypatch, tmp_path):
    from fourier.packs.curate import settle
    lib = _Library(monkeypatch, tmp_path, 0, True)
    bpm = {p: r.get("bpm_fold") or r["bpm"] for p, r in zip(lib.paths, lib.rec)}
    slow = lambda doc: sum((bpm[p] or 999) < 110 for p in _srcs(doc))  # noqa: E731
    first = lib.build()

    def share(now, before):
        for m in (lib.category, settle):
            monkeypatch.setattr(m, "SLOW_LOOP_SHARE", now)
        monkeypatch.setattr(settle, "_previous_setting", lambda name, default: before if name == "SLOW_LOOP_SHARE" else default)
    share(0.4, 0.0)
    then = lib.build(first)
    out, came = _srcs(first) - _srcs(then), _srcs(then) - _srcs(first)
    assert slow(then) >= 0.39 * 480 > 2 * slow(first)
    assert len(out) == len(came) == slow(then) - slow(first) and all(bpm[p] >= 110 for p in out)
    by_id = {r["id"]: r["path"] for r in lib.rec}
    assert {by_id[i] for i in lib.b.why["slow_share"]} == out                # each one says why it left
    share(0.4, 0.4)
    assert _srcs(lib.build(then)) == _srcs(then)                             # done once
    share(0.1, 0.4)
    assert _srcs(lib.build(then)) == _srcs(then)                             # a lower least share pushes nothing out


@pytest.mark.parametrize("rated", [True, False])
def test_classic_breaks_split_by_tempo_keep_every_loop(monkeypatch, tmp_path, rated):
    """200 loops marked classic, 150 of them in one tempo range: every one stays, in folders of one range each and no fuller than any other."""
    from fourier.packs.curate_config import CATEGORIES
    lib = _Library(monkeypatch, tmp_path, 0, pairs=0)
    monkeypatch.setitem(CATEGORIES, "DRUMLOOPS", {**CATEGORIES["DRUMLOOPS"], "band_tempo": {**CATEGORIES["DRUMLOOPS"]["band_tempo"],
                                                                                          "classic": (0, 110, 130, 1000)}})
    for i in range(200):
        t = 95. if i < 20 else 120. if i < 50 else 131. + i % 40
        lib.rec[i].update(band="classic", bpm=t, bpm_fold=t)
        lib.rec[i].pop("level", None)               # (one you rated 2 comes in where there's room)
    got = lib.build(stars=None if rated else [], budget=900)
    mine = [[lib.rec[lib.paths.index(e["src"])]["bpm"] for e in got["entries"] if e["family"] == f and lib.paths.index(e["src"]) < 200]
            for f in sorted({e["family"] for e in got["entries"]})]
    mine = [m for m in mine if m]
    assert sum(map(len, mine)) == 200 and max(map(len, mine)) <= 120 and len(mine) == 4
    assert all(sum(lo <= t < hi for t in m) in (0, len(m)) for m in mine for lo, hi in ((0, 110), (110, 130), (130, 1000)))
