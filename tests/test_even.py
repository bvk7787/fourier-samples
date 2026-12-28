"""Drum picks spread evenly over the sounds a library has (packs/curate/even.py). Every pack and file here is invented."""
import hashlib

import numpy as np
import pytest

from fourier.packs.curate import even as V
from fourier.packs.curate import families as F

draw = lambda d: hashlib.md5(d["path"].encode()).hexdigest()  # noqa: E731


def sounds(groups, seed=0):
    """(records, unit vectors): `groups` is [(how many, vendor, extra record keys)], each a crowd round a point of its own."""
    rng = np.random.default_rng(seed)
    rec, vec = [], []
    for g, (n, vendor, extra) in enumerate(groups):
        centre = rng.normal(size=32)
        for i in range(n):
            v = centre + rng.normal(size=32) * 0.35
            vec.append(v / np.linalg.norm(v))
            rec.append(dict(id=len(rec), row=len(rec), path=f"/l/{vendor}/Qzv {g}/k{i}.wav", vendor=vendor, clip=0, sup=1, qual=0.0, fav=0, **extra))
    return rec, np.array(vec, dtype=np.float32)


def taken(rec, n=40):
    return sorted((d for d in rec if d.get("even") is not None), key=lambda d: d["even"])[:n]


def far(rec, emb, picks):
    """The mean distance from each group's sounds to the nearest pick, a group counting once."""
    d = 1 - (emb @ emb[[p["row"] for p in picks]].T).max(1)
    groups = {}
    for r in rec:
        groups.setdefault(r["path"].rsplit("/", 1)[0], []).append(d[r["row"]])
    return np.mean([np.mean(v) for v in groups.values()])


@pytest.mark.acceptance("A34")
def test_a_crowd_of_one_sound_gets_no_more_places_than_it_needs():
    rec, emb = sounds([(600, "Acme", {})] + [(12, v, {}) for v in ("Northwind", "Qzv", "Zorbl") for _ in range(6)])
    V.spread("KICKS", rec, emb, draw, 40)
    got = taken(rec)
    assert len(got) == 40
    assert len({p["path"].rsplit("/", 1)[0] for p in got}) == 19          # every sound has a pick
    by_draw = sorted(rec, key=draw)[:40]
    P = emb - emb.mean(0)
    by_size = [rec[i] for i in F._spread_keep(P, 40)]
    assert far(rec, emb, got) < 0.9 * min(far(rec, emb, by_draw), far(rec, emb, by_size))


def test_they_are_spread_over_every_sound_named_not_only_the_ones_to_pick_from():
    rec, emb = sounds([(300, "Acme", {}), (100, "Acme", {}), (100, "Acme", {})])
    sure, odd = rec[:400], rec[400:]
    emb[odd[0]["row"]:] = emb[300:400] * 0.8 + emb[400:500] * 0.2       # the odd ones lie next to the second crowd
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    V.spread("KICKS", sure, emb, draw, 40)
    before = sum(d["id"] >= 300 for d in taken(sure))
    for d in sure:
        d.pop("even", None)
    V.spread("KICKS", sure, emb, draw, 40, rec)
    assert sum(d["id"] >= 300 for d in taken(sure)) > before and not any("even" in d for d in odd)


def test_no_vendor_passes_its_share_and_two_vendors_have_none():
    rec, emb = sounds([(100, "Acme", {}) for _ in range(5)] + [(30, "Northwind", {}), (30, "Zorbl", {})])
    V.spread("KICKS", rec, emb, draw, 40)
    assert sum(d["vendor"] == "Acme" for d in taken(rec)) <= 16           # 40% of 40
    rec, emb = sounds([(100, "Acme", {}) for _ in range(5)] + [(30, "Northwind", {})])
    V.spread("KICKS", rec, emb, draw, 40)
    assert sum(d["vendor"] == "Acme" for d in taken(rec)) > 16


def test_the_surest_come_first_then_the_last_builds():
    rec, emb = sounds([(30, "Acme", {}), (300, "Acme", dict(tier=1))])
    V.spread("KICKS", rec, emb, draw, 40)
    assert all(d.get("tier") is None for d in taken(rec, 30)) and len(taken(rec)) == 40
    rec, emb = sounds([(300, "Acme", {}), (25, "Acme", dict(incumbent=True, tier=0))])
    V.spread("KICKS", rec, emb, draw, 40)
    assert all(d.get("incumbent") for d in taken(rec, 25))
    again = [dict(d, incumbent=d.get("even") is not None and d["even"] < 40, even=None) for d in rec]
    V.spread("KICKS", again, emb, draw, 40)
    assert {d["id"] for d in taken(again)} == {d["id"] for d in taken(rec)}       # a rebuild takes the same


def test_a_pinned_sound_is_always_in_and_a_clipped_one_never():
    rec, emb = sounds([(300, "Acme", {})])
    rec[7]["pin"], rec[8]["clip"] = True, 1
    V.spread("KICKS", rec, emb, draw, 40)
    assert rec[7]["even"] == 0 and rec[8].get("even") is None


def test_a_small_category_is_left_as_it_is():
    rec, emb = sounds([(40, "Acme", {})])
    assert V.spread("KICKS", rec, emb, draw, 40) is False and not any("even" in d for d in rec)
    assert V.spread("KICKS", rec, emb, draw, 39) is True


def test_unusual_sounds_have_places_of_their_own_only_where_asked(monkeypatch):
    rec, emb = sounds([(300, "Acme", {}), (200, "Acme", dict(unusual=True, tier=2)), (30, "Zorbl", dict(unusual=True, tier=2))])
    V.spread("KICKS", rec, emb, draw, 40)
    assert not any(d.get("unusual") for d in taken(rec, 99))
    monkeypatch.setitem(V.UNUSUAL_SHARE, "KICKS", 0.15)
    for d in rec:
        d.pop("even", None)
    V.spread("KICKS", rec, emb, draw, 40)
    odd = [d for d in taken(rec) if d.get("unusual")]
    assert len(odd) == 6 and {d["vendor"] for d in odd} == {"Acme", "Zorbl"}
    again = [dict(d, incumbent=d.get("even") is not None and d["even"] < 40, even=None) for d in rec]
    V.spread("KICKS", again, emb, draw, 40)
    assert {d["id"] for d in taken(again)} == {d["id"] for d in taken(rec)}       # the share doesn't grow a build at a time


def test_the_order_of_the_records_doesnt_matter():
    rec, emb = sounds([(200, "Acme", {}), (90, "Northwind", {}), (90, "Zorbl", {})])
    V.spread("KICKS", rec, emb, draw, 40)
    turned = [{k: v for k, v in d.items() if k != "even"} for d in reversed(rec)]
    V.spread("KICKS", turned, emb, draw, 40)
    assert [d["id"] for d in taken(turned)] == [d["id"] for d in taken(rec)]


def test_a_folder_gets_the_places_its_picks_need_and_takes_them_in_order():
    rec, emb = sounds([(300, "Acme", {}), (60, "Northwind", {}), (60, "Zorbl", {})])
    V.spread("KICKS", rec, emb, draw, 40)
    groups = [list(range(0, 300)), list(range(300, 360)), list(range(360, 420))]
    n = V.places(rec, groups, [None] * 3, "KICKS", 40, 6, 120, [300, 60, 60])
    first = {d["id"] for d in taken(rec)}
    assert sum(n) == 40 and all(a == sum(i in first for i in g) for a, g in zip(n, groups) if a > 6)
    P = emb - emb.mean(0)
    for a, g in zip(n, groups):
        got = F._stable_pick(g, a, rec, P)
        assert len(got) == a and {i for i in g if i in first} <= set(got)
    assert V.places([dict(id=1)], [[0]], [None], "KICKS", 1, 1, 1, [1]) is None


def test_a_kick_with_another_drum_holds_no_place():
    rec, emb = sounds([(300, "Acme", {}), (10, "Acme", dict(incumbent=True, last=True, tier=4))])
    V.spread("KICKS", rec, emb, draw, 40)
    assert not any(d.get("last") for d in taken(rec))


def test_new_picks_go_where_the_ones_that_hold_their_places_are_not():
    rec, emb = sounds([(150, "Acme", {}), (150, "Acme", {}), (150, "Acme", {})])
    for d in rec[:30]:
        d["incumbent"] = True
    V.spread("KICKS", rec, emb, draw, 40)
    got = taken(rec)
    assert all(d["even"] < 30 for d in rec[:30]) and not any(30 <= d["id"] < 150 for d in got)


@pytest.mark.acceptance("A34")
def test_a_category_picked_afresh_keeps_only_what_you_rated_4_or_3(monkeypatch):
    from fourier.packs import ratings as R
    from fourier.packs.curate import sticky
    said = {"/l/a.wav": 1, "/l/b.wav": -1}
    monkeypatch.setattr(R, "leans", lambda s=None: said)
    monkeypatch.setattr(R, "keep_pins", lambda s=None: {"/l/c.wav": "KICKS"})
    monkeypatch.setattr(R, "levels", lambda s=None: {"/l/d.wav": "good", "/l/e.wav": "fine"})
    entries = [dict(family="x" if n < "d" else "y", src=f"/l/{n}.wav") for n in "abcdef"]
    doc = {"categories": {"KICKS": {"entries": entries}, "HATS": {"entries": entries}}}

    def had(category):
        monkeypatch.setattr(sticky, "_PREV_FAMS", {"doc": doc, "moves": {}})
        return {f: sorted(p[3] for p in got) for f, got in sticky._previous_families(category).items()}
    monkeypatch.delenv("FOURIER_REPICK", raising=False)
    assert had("KICKS") == {"x": ["a", "b", "c"], "y": ["d", "e", "f"]}
    monkeypatch.setenv("FOURIER_REPICK", "kicks, snares")
    assert had("KICKS") == {"x": ["a", "c"], "y": ["d"]} and had("HATS") == {"x": ["a", "b", "c"], "y": ["d", "e", "f"]}
    monkeypatch.setattr(R, "agreed", lambda s=None: {"/l/f.wav", "/l/b.wav"})     # (one you agreed to keep stays, unless rated low)
    assert had("KICKS") == {"x": ["a", "c"], "y": ["d", "f"]}
    monkeypatch.setattr(R, "agreed", lambda s=None: set())
    said["/l/a.wav"] = -1                           # it isn't a pin: another rating gives its place up
    assert had("KICKS") == {"x": ["c"], "y": ["d"]}
    monkeypatch.setenv("FOURIER_REPICK", "KICKZ")
    with pytest.raises(ValueError, match="KICKZ"):
        had("KICKS")


# --- a whole category, built three times ----------------------------------------

def build(category, rec, emb, budget, before=(), scale=None):
    """The steps from the listening step's end to the picks, on the module's own code. before: the last
    build's folders [[id, ...], ...]. Returns this one's."""
    from fourier.packs.curate import category as K
    from fourier.packs.curate import gate as G
    ids = {i for f in before for i in f}
    rec = [{**{k: v for k, v in d.items() if k not in ("even", "prev_family")}, "incumbent": d["id"] in ids, "pack": d["vendor"], "stood": False,
            "tune": None, "bpm": None, "dur": 0.3, "is_ab": False, "ab": [], **dict.fromkeys(("br", "atk", "dec", "sub", "noi", "har", "cr"), 0.5)} for d in rec]
    for j, f in enumerate(before):
        for d in rec:
            if d["id"] in f:
                d["prev_family"] = f"f{j}"
    path = {d["id"]: d["path"] for d in rec}
    with pytest.MonkeyPatch.context() as m:
        m.setattr(K, "_previous_families", lambda c: {f"f{j}": {path[i] for i in f} for j, f in enumerate(before)})
        b = K._Category(None, category, "/nowhere", False, None, lambda s: None, 0.0)
        K._set_budget(b, budget)
        b.emb, b.emb_n, b.why, b.stats, b.fm = emb, emb, {}, {}, {}
        b.prev_srcs = {path[i] for i in ids}
        V.spread(category, rec, emb, draw, b.budget)
        b.rec = G._cap_vendor_share(rec, emb, 0.4, keep=b.floor)
        K._cluster_families(b)
        K._shape_folders(b)
        K._describe_folders(b)
        K._allocate_files(b)
    return [[b.rec[i]["id"] for i in b.medoid_pick(c["idxs"], a)] for c, a in zip(b.clusters, b.allocs)], b


def crowds(seed, bands=False):
    """A library with a few big crowds, most of them one vendor's, and many small ones."""
    sizes = [(700, "Acme"), (400, "Acme"), (300, "Acme"), (250, "Northwind"), (200, "Zorbl")] + [(12, v) for v in ("Acme", "Northwind", "Zorbl", "Qzv") for _ in range(8)]
    return sounds([(n, v, {}) for n, v in sizes], seed)


@pytest.mark.acceptance("A34")
@pytest.mark.parametrize("category,budget", [("KICKS", 825), ("TOMS", 340), ("TOMS", 440)])
@pytest.mark.parametrize("seed", [0, 1])
def test_a_category_built_again_keeps_its_picks_its_folders_and_its_limits(category, budget, seed):
    from fourier.packs.curate_config import FOLDER_MIN_FILES
    rec, emb = crowds(seed)
    vendor = {d["id"]: d["vendor"] for d in rec}
    folders, b = build(category, rec, emb, budget)
    for _ in range(2):
        picks = [i for f in folders for i in f]
        assert len(picks) == len(set(picks)) == budget
        assert max(map(len, folders)) <= b.ceil and min(map(len, folders)) >= FOLDER_MIN_FILES
        assert sum(vendor[i] == "Acme" for i in picks) <= 0.4 * budget + 1
        again, b = build(category, rec, emb, budget, folders)
        assert {i for f in again for i in f} == set(picks)
        assert sorted(map(sorted, again)) == sorted(map(sorted, folders))
        folders = again


@pytest.mark.parametrize("rims", [20, 60, 200])
def test_what_a_short_band_cant_fill_goes_to_the_other(rims):
    rec, emb = sounds([(900, "Acme", dict(band="snare")), (900, "Northwind", dict(band="snare")), (200, "Zorbl", dict(band="snare")),
                       (rims, "Zorbl", dict(band="rim"))])
    folders, b = build("SNARES", rec, emb, 750)
    band = {d["id"]: d["band"] for d in rec}
    picks = [i for f in folders for i in f]
    assert len(picks) == 750 and sum(band[i] == "rim" for i in picks) == min(rims, 90)


def test_a_scaled_build_spreads_nothing():
    from fourier.packs.curate import listen as L
    from test_listen import gate
    files = [(f"Acme/Qzv/k{i}.wav", ("drum", "kick", 0.95), {}) for i in range(30)]
    g = gate("KICKS", files, budget=10)
    L.listen(g)
    assert any("even" in d for d in g.rec)
    g = gate("KICKS", files, budget=10)
    g.places = None
    L.listen(g)
    assert not any("even" in d for d in g.rec)


def test_a_scaled_build_lets_no_unusual_ones_in(monkeypatch):
    from fourier.packs.curate import listen as L
    from test_listen import gate
    monkeypatch.setitem(L.UNUSUAL_SHARE, "KICKS", 0.2)
    files = [(f"Acme/Qzv/k{i}.wav", ("drum", "kick", 0.95 if i < 40 else 0.6), {}) for i in range(200)]
    g = gate("KICKS", files, budget=10)
    L.listen(g)
    assert sum(d["id"] >= 40 for d in g.rec) == 2
    g = gate("KICKS", files, budget=10)
    g.places = None
    L.listen(g)
    assert not any(d["id"] >= 40 for d in g.rec)


def test_a_raised_budget_is_the_drums_only():
    from fourier.packs.curate import listen as L
    from types import SimpleNamespace as N
    assert L._budget(N(category="KICKS", places=99, cfg={"budget": 10})) == 99
    assert L._budget(N(category="SYNTH", places=99, cfg={"budget": 10})) == 10


def test_a_repicked_category_forgets_which_ratings_it_followed(monkeypatch):
    from fourier.packs.curate import sticky
    monkeypatch.setattr(sticky, "_PREV_FAMS", {"doc": {"categories": {"DRUMLOOPS": {"entries": [], "ratings": "x"}}}, "moves": {}})
    monkeypatch.delenv("FOURIER_REPICK", raising=False)
    assert sticky._previous_ratings("DRUMLOOPS")["ratings"] == "x"
    monkeypatch.setenv("FOURIER_REPICK", "DRUMLOOPS")
    assert sticky._previous_ratings("DRUMLOOPS") == {}


def test_a_hit_rated_3_goes_before_one_you_would_rate_4():
    rec, emb = sounds([(40, "Acme", {}), (80, "Northwind", {}), (40, "Qzv", {})])
    for d in rec[:120]:
        d.update(incumbent=True, lean=int(d["id"] >= 40), level="good" if d["id"] < 40 else None)
    V.spread("KICKS", rec, emb, draw, 60)
    got = {d["id"] for d in taken(rec, 60)}
    assert set(range(40)) <= got and all(40 <= i < 120 for i in got - set(range(40)))


def test_a_category_over_its_budget_gives_up_no_hit_you_would_rate_4():
    def build(liked=()):
        rec, emb = sounds([(30, v, {}) for v in ("Acme", "Northwind", "Qzv")])
        for d in rec:
            d.update(incumbent=d["id"] < 44, lean=int(d["id"] in liked))
        V.spread("KICKS", rec, emb, draw, 40)
        assert all(d["incumbent"] for d in taken(rec))
        return {d["id"] for d in taken(rec)}
    dropped = set(range(44)) - build()
    assert len(dropped) == 4 and dropped <= build(dropped)          # the ones it gave up, had you liked them
