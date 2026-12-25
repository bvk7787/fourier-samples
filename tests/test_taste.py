"""Once enough of a category is rated, its room and picks follow the ratings (curate/taste.py).
Invented names only."""
from __future__ import annotations

import numpy as np
import pytest

from fourier.packs import ratings as R
from fourier.packs.curate import families, taste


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


def test_an_unlikely_file_of_the_last_build_gives_its_place_up():
    P, ids = np.eye(20) * 10, list(range(20))
    recs = [_rec(i, chance=0.9 - 0.04 * i, incumbent=i in (9, 15)) for i in ids]
    got = families._stable_pick(ids, 5, recs, P)
    assert 9 in got and 15 not in got and max(set(got) - {9}) < 9     # 9 is among the likeliest 10, 15 isn't
    recs = [dict(r, incumbent=r["id"] in got) for r in recs]
    assert set(families._stable_pick(ids, 5, recs, P)) == set(got)          # and a rebuild moves nothing
    rated = [dict(r, level="good" if r["id"] == 15 else None) for r in recs]
    assert 15 in families._stable_pick(ids, 5, rated, P)                    # a rating isn't a guess


def test_the_store_gives_the_four_ratings_only(tmp_path):
    p = tmp_path / "ratings.json"
    R.save_store({"ratings": {f"/l/{v}.wav": dict(verdict=v, category="KICKS")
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
    other = left(prev=range(100, 150))                        # another start: other files, as many of each range
    assert other != big and ranges(other) == ranges(big)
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
    of the fast ones. Rebuilds from their own picks move nothing."""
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
        first = build(list(before.values()))
        assert len(first) == len(before) and count(first, fast) > count(before, fast)
        assert sum(pack[p] == "V/Big" for p in first) <= 48             # 20% of 240
        assert any("at most 48 files a pack" in m for m in said)
        again = build(list(first.values()))
        assert set(again) == set(first) == set(build(list(again.values())))
    finally:
        sticky._PREV_FAMS.clear()


@pytest.mark.parametrize("seed, big", [(2, False), (0, True), (4, True)])
def test_a_rebuild_with_the_same_ratings_moves_nothing(monkeypatch, tmp_path, seed, big):
    """Sixty packs of different appeal, and tempo ranges of several folders. A loop nobody picked can
    change folders from build to build, so a place on a folder's shortlist can too: with the same
    ratings the last build's loops all stay."""
    from fourier.packs import curate as C
    from fourier.packs.curate import category, prompts, sticky
    from test_cloud_only import _cloud
    N, rng = 2400, np.random.default_rng(seed)
    emb = rng.standard_normal((N, 16)).astype("float32")
    pk = rng.integers(0, 60, N)
    if big:                             # one pack holds 40%, and packs you like sound alike: the sound counts
        pk[rng.random(N) < .4] = 0
    fast, appeal = rng.random(N) < .6, rng.random(60)
    if big:
        emb[:, 0] += 6 * (appeal[pk] - .5)
    paths = [f"/lib/SampleLibrary/V/P{pk[i]}/Loop {i:04d}.wav" for i in range(N)]
    rec = [dict(id=i, row=i, path=paths[i], pack=f"P{pk[i]}", clip=0, br=.5, atk=10., dec=300., sub=.1, noi=.3, har=.7,
                cr=4., tune=None, bpm=(170. if fast[i] else 100.) + i % 23, bpm_fold=(170. if fast[i] else 100.) + i % 23,
                bpm_src="name", band="full", sup=1, qual=1., fav=0, ab=[], vendor="V") for i in range(N)]
    heard = [int(i) for i in rng.choice(N, 200, replace=False)]
    known = [_rec(i, vendor="V", pack=f"P{pk[i]}", bpm=170. if fast[i] else 100.) for i in heard]
    stars = [4 if rng.random() < appeal[pk[i]] else 2 for i in heard]
    for i, n in zip(heard, stars):
        rec[i].update(dict(pin=True) if n == 4 else dict(level="fine"))
    _cloud(monkeypatch, [])
    monkeypatch.setattr("fourier.packs.curate.copies.CATEGORY_COPY_COS", 1.0)
    monkeypatch.setattr(category, "index_stale", lambda s: (False, N, N))
    monkeypatch.setattr(category, "load_index", lambda: (np.arange(N), emb))
    monkeypatch.setattr(category, "_fetch_rows", lambda *a, **k: [])

    def pool(*a, **k):          # near-copies: a file of the last build stands for its pair, the lower one otherwise
        was = set().union(set(), *sticky._previous_families("DRUMLOOPS").values())
        out = [dict(r) for r in rec if r["id"] >= 200 or r.get("pin") or r.get("level")
               or r["path"] == (paths[r["id"] ^ 1] if paths[r["id"] ^ 1] in was and paths[r["id"]] not in was else r["path"])]
        return out, set(), dict(twins=0, gated_out=0)
    monkeypatch.setattr(category, "_select_records", pool)
    monkeypatch.setattr(prompts, "embed_text", lambda t: np.random.default_rng(len(t)).standard_normal(16).astype("float32"))

    class Picked(Exception):
        pass

    def stop(b):
        raise Picked(b)
    monkeypatch.setattr(category, "_name_folders", stop)

    log = []

    def build(prev, said):
        monkeypatch.setattr(category, "rated_records", lambda *a: said)
        sticky._PREV_FAMS.clear()
        sticky._PREV_FAMS.update(doc={"categories": {"DRUMLOOPS": prev}}, moves={})
        with pytest.raises(Picked) as e:
            C.build_taxonomy(None, "DRUMLOOPS", str(tmp_path / "m"), homes={}, support={}, votes={}, loudness=False,
                             return_entries=True, budget_override=480, log=log.append)
        b = e.value.args[0]
        return dict(entries=[dict(src=b.rec[i]["path"], family=f"f{j}") for j, c in enumerate(b.clusters) for i in c["_pick"]],
                    **({"ratings": b.ratings, "pool": b.pool} if b.ratings else {}))
    srcs = lambda m: {e["src"] for e in m["entries"]}
    try:
        first = build(build({"entries": []}, ([], [])), (known, stars))
        assert len(srcs(first)) == 480 and first["ratings"]
        assert not big or any("counts too" in m for m in log)
        order = {r["path"]: r for r in rec}
        assert not [p for p in srcs(first) if order[p].get("level") == "fine"]           # a 2 isn't needed here
        again = build(first, (known, stars))
        assert srcs(again) == srcs(first) == srcs(build(again, (known, stars))) and again["ratings"] == first["ratings"]
        more = build(again, (known, [2] * 20 + stars[20:]))                 # new ratings: some give their places up
        assert more["ratings"] != again["ratings"] and srcs(more) != srcs(again)
    finally:
        sticky._PREV_FAMS.clear()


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
