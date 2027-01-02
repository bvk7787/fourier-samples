"""The 1 to 4 scale: 4 is a Keep and 1 a Drop; a 3 goes ahead of similar unrated sounds and a 2
comes in only where there's room. Invented names only."""
from __future__ import annotations

import json

import numpy as np
import pytest

from fourier.packs import identity as I
from fourier.packs import ratings as R
from fourier.packs import why as W
from fourier.packs.curate import families
from fourier.packs.curate import reach as curate_reach
from helpers import log_store, teach
from test_library_ratings import ROOT, lib  # noqa: F401 (a fixture)
from test_ratings_without_live import LIB, _cli, env  # noqa: F401 (a fixture)

KICK, KICK2 = f"{LIB}/Tone Kick 01.wav", f"{LIB}/Tone Kick 02.wav"


# --- giving them ------------------------------------------------------------------------------------

def _said(store):
    """What the store holds of the kick, whichever part."""
    s = R.load_store(store)
    return s["ratings"].get(KICK) or s["taught"].get(KICK)


@pytest.mark.parametrize("said, verdict, word", [
    ("4", "keep", "4 (the next build keeps it in KICKS)"),
    ("3", None, "3 (builds take it ahead of similar unrated sounds)"),
    ("2", None, "2 (builds take it only where there's room)"),
    ("1", "drop", "1 (the next build leaves it out)")])
def test_rate_takes_the_numbers(env, said, verdict, word):  # noqa: F811
    m, store = env
    r = _cli("rate", "Tone Kick 01", said, "--note", "short, dry")
    assert r.exit_code == 0 and word in " ".join(r.output.split())
    got = _said(store)
    assert (got.get("verdict"), got.get("stars", int(said)), got["notes"]) == (verdict, int(said), "short, dry")


def test_a_note_stays_through_a_new_rating_until_another_replaces_it(env):  # noqa: F811
    m, store = env
    note = lambda: _said(store).get("notes")
    _cli("rate", "Tone Kick 01", "3", "--note", "short")
    _cli("rate", "Tone Kick 01", "2")
    assert note() == "short"
    _cli("rate", "Tone Kick 01", "2", "--note", "boxy")
    assert note() == "boxy"
    assert _cli("rate", "Tone Kick 01", "undo").exit_code == 0 and note() == "short"


@pytest.mark.acceptance("A33")
def test_teaching_again_replaces_the_stars_and_keeps_the_note(env):  # noqa: F811
    m, store = env
    teach([(KICK, 4, "KICKS")])
    teach([(KICK, 2, "KICKS", "dull")])
    assert R.keep_pins(store) == {} and R.leans(store) == {KICK: -1}
    teach([(KICK, 3, "KICKS")])                              # its note stays until another replaces it
    assert R.load_store(store)["taught"][KICK]["notes"] == "dull"


def test_a_three_leaves_a_detected_misfile_alone(env):  # noqa: F811
    m, store = env
    log_store({"auto_misfiled": {KICK: dict(category="KICKS", other="PERC")}})
    _cli("rate", "Tone Kick 01", "3")
    assert R.misfiled_map(store) == {KICK: "KICKS"}
    _cli("rate", "Tone Kick 01", "4")
    assert R.misfiled_map(store) == {}


# --- what they do ----------------------------------------------------------------------------------

def _recs(n, good=(), fine=(), prev=(), low=()):          # (low: rated 2 since the last build)
    return [dict(id=i, row=i, path=f"/l/Kit {i:03d}.wav", clip=0, sup=1, qual=1.0, fav=0, tune=float(i % 12 + 40),
                 vendor="ABC"[(i >= 40) + (i >= 50)], pack="Orch", incumbent=i in prev,
                 level="good" if i in good else "fine" if i in (*fine, *low) else None, low=i in low) for i in range(n)]


P = np.random.default_rng(0).normal(size=(60, 6))
ALL = list(range(60))


def test_threes_come_first_and_twos_last():
    got = families._stable_pick(ALL, 10, _recs(60, good=range(4), fine=range(50, 60)), P)
    assert len(got) == len(set(got)) == 10 and set(range(4)) <= set(got) and max(got) < 50
    # ahead of the previous build's unrated files, and one of those you've rated 2 since gives way
    got = families._stable_pick(ALL, 10, _recs(60, good=range(4), low={20}, prev=range(20, 30)), P)
    assert set(range(4)) <= set(got) and 20 not in got and len(set(got) & set(range(21, 30))) == 6
    # a 2 fills a place nothing else wants
    got = families._stable_pick(list(range(12)), 11, _recs(60, fine=range(9, 12)), P)
    assert set(range(9)) < set(got) and len(set(got)) == 11
    assert sorted(families._stable_pick(list(range(3)), 3, _recs(60, fine=range(3)), P)) == [0, 1, 2]


@pytest.mark.parametrize("good, fine, want", [(range(15), (), 10), (range(5), range(5, 30), 10),
                                              (range(3), (), 12), ((), range(60), 7)])
def test_a_rebuild_with_the_same_ratings_picks_the_same_files(good, fine, want):
    prev = set(range(25, 35))
    first = set(families._stable_pick(ALL, want, _recs(60, good, fine, prev), P))
    again = first
    for _ in range(3):
        again = set(families._stable_pick(ALL, want, _recs(60, good, fine, again), P))
        assert again == first


def _capped(kind, recs, emb):
    """The ids one of the pool's limits leaves, of 60 records."""
    from fourier.packs.curate import copies, gate
    if kind == "group":
        got = gate._cap_group_spread(recs, emb, lambda d: "g" if d["id"] < 40 else None, 12)
    elif kind == "pack":
        import re
        got = gate._cap_instrument_packs(recs, emb, re.compile("Orch"), 12)
    elif kind == "vendor":
        got = gate._cap_vendor_share(recs, emb, 0.4)
    elif kind == "near-dup":
        got, _n = copies._prune_near_dups(recs, np.repeat(emb[:20], 3, axis=0), 0.97)
    else:
        got = [recs[i] for i in families._cap_siblings(list(range(60)), recs, 12, key=lambda p: "one set")]
    return got


@pytest.mark.parametrize("kind", ["group", "pack", "vendor", "near-dup", "siblings"])
def test_every_limit_takes_threes_first_twos_last_and_settles(kind):
    for seed in range(12):
        rng = np.random.default_rng(seed)
        emb = rng.normal(size=(60, 8))
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        build = lambda good, fine, prev: {
            pool[i]["id"] for pool in [_capped(kind, _recs(60, good, fine, prev), emb)]
            for i in families._stable_pick(range(len(pool)), 20, pool, emb[[r["row"] for r in pool]])}
        base = build((), (), build((), (), ()))
        assert build((), (), base) == base
        good = {3 * int(k) for k in rng.choice(13, 5, replace=False)}         # (no two of one near-dup trio)
        fine = {int(k) for k in rng.choice(sorted(set(range(40)) - good), 6, replace=False)}
        first = build(good, fine, base)
        assert good <= first
        again = build(good, fine, first)
        assert again == first == build(good, fine, again)
        many = set(range(0, 40, 2)) if kind != "near-dup" else set(range(0, 40, 3))   # more than there are places
        crowd = build(many, (), base)
        assert build(many, (), crowd) == crowd


def test_no_threes_or_twos_pick_what_they_did():
    recs = _recs(60, prev=range(5))
    bare = [{k: v for k, v in r.items() if k != "level"} for r in recs]
    assert families._stable_pick(ALL, 12, recs, P) == families._stable_pick(ALL, 12, bare, P)


def test_a_rating_covers_the_files_other_editions(monkeypatch):
    wav, aif = "/x/Acme/Drums/117/Qzv_Brk_7_117.wav", "/x/Acme/Drums/117/Qzv_Brk_7_117.aif"
    monkeypatch.setattr(R, "levels", lambda store_path=None: {wav: "good"})
    monkeypatch.setattr(curate_reach, "_rated_facts", lambda rated, sets=True: ({wav: ("h1", 4.0)}, {}, {}))
    monkeypatch.setattr("fourier.db.session.db_exists", lambda *a: True)
    level = curate_reach._levels()
    assert I.edition_key(wav) == I.edition_key(aif)
    assert (level(aif, None, 4.0), level("/x/Vqx/Copy.wav", "h1", 4.0)) == ("good", "good")
    assert level("/x/Vqx/Copy.wav", "h2", 4.0) is None
    monkeypatch.setattr(R, "levels", lambda store_path=None: {})
    assert curate_reach._levels() is None


# --- saying so -------------------------------------------------------------------------------------

def test_why_says_what_a_three_and_a_two_do():
    w = W.Why(path="/x/Acme/Loop 07.wav", rating=dict(verdict="good", category="DRUMLOOPS", notes="ghost notes"))
    out = "\n".join(W.format_short(w))
    assert "your rating: 3 (good), so it goes ahead of similar unrated sounds" in out
    assert "your note: ghost notes" in out
    w = W.Why(path="/x/Acme/Loop 08.wav", rating=dict(verdict="fine", category=None))
    out = "\n".join(W.format_why(w))
    assert "rating: 2 (fine), so it comes in only where there's room" in out and "None" not in out


def test_score_counts_threes_as_liked_and_says_when_keeps_crowd_a_category(env):  # noqa: F811
    m, store = env
    _cli("rate", "Tone Kick 01", "3")
    _cli("rate", "Tone Kick 02", "2")
    sc = R.scorecard(str(m), store)
    assert (sc["totals"]["good"], sc["totals"]["fine"], sc["totals"]["keep_rate"]) == (1, 1, 0.5)
    assert "keep% = rated 4 or 3" in R.format_scorecard(sc)
    json.dumps(sc)
    sc["categories"]["KICKS"].update(files=60, keep=20, held=20)
    assert any("20 of its 60 files are Keeps" in x for x in R.format_scorecard(sc))


# --- a build ---------------------------------------------------------------------------------------

@pytest.mark.acceptance("A29")
def test_a_build_takes_the_threes_first_and_the_twos_last_and_then_stays_put(monkeypatch, tmp_path):
    from fourier.packs import curate as C
    from fourier.packs.curate import category, sticky
    from test_cloud_only import _cloud, _kicks
    _paths, _build = _kicks(monkeypatch, tmp_path, n=40)
    _cloud(monkeypatch, [])
    said: dict = {}
    out: list = []
    pool, n = category._select_records, iter(range(9))

    def marked(*a, **k):                          # (_kicks stubs the gate, which marks these)
        rec, fm, stats = pool(*a, **k)
        return [dict(r, level=said.get(r["path"]), low=len(out) == 1 and said.get(r["path"]) == "fine", incumbent=r["path"] in out[-1] if out else False) for r in rec], fm, stats
    monkeypatch.setattr(category, "_select_records", marked)

    def build(prev=()):
        sticky._PREV_FAMS.clear()
        sticky._PREV_FAMS.update(doc={"categories": {"KICKS": {"entries": prev}}}, moves={})
        _s, entries = C.build_taxonomy(None, "KICKS", str(tmp_path / f"m{next(n)}"), homes={}, support={}, votes={},
                                       loudness=False, return_entries=True, budget_override=12, log=lambda m: None)
        out.append(srcs(entries))
        return entries
    srcs = lambda es: {e["src"] for e in es}
    try:
        first = build()
        left_out = sorted(set(map(str, _paths)) - srcs(first))
        liked, plain = left_out[:2], sorted(srcs(first))[:2]
        said.update({p: "good" for p in liked} | {p: "fine" for p in plain})
        second = build(first)
        assert set(liked) <= srcs(second) and not set(plain) & srcs(second)
        assert len(second) == len(first)
        # (the 3s take the places of the 2s: nothing else moves)
        assert srcs(first) - srcs(second) == set(plain)
        assert srcs(build(second)) == srcs(second)
    finally:
        sticky._PREV_FAMS.clear()


def test_the_gate_marks_the_pool_with_your_threes_and_twos(monkeypatch):
    from fourier.packs.curate import gate
    said = {"/l/a.wav": "good", "/l/b.wav": "fine"}
    monkeypatch.setattr(gate, "_previous_families", lambda c: {"f": {"/l/b.wav", "/l/c.wav"}})
    g = gate._Gate.__new__(gate._Gate)
    g.category, g.stats, g.held, g.floor, g.rows, g.kit_long = "SYNTH", {}, [], 0, [], None
    for levels, want in ((lambda: lambda p, h, s: said.get(p), [("good", False), ("fine", True), (None, True), (None, False)]),
                         (lambda: None, [(None, False), (None, True), (None, True), (None, False)])):
        monkeypatch.setattr(gate, "_levels", levels)
        g.rec = [dict(path=f"/l/{x}.wav", fhash=x, dur=1.0) for x in "abcd"]
        gate._settle_pool(g)
        assert [(r["level"], r["incumbent"]) for r in g.rec] == want


def test_a_held_sound_isnt_marked_down_for_another_key_of_its_patch(monkeypatch):
    from fourier.packs import ratings
    from fourier.packs.curate import gate
    monkeypatch.setattr(gate, "_previous_families", lambda c: {})
    monkeypatch.setattr(gate, "_patch_leans", lambda rec, c: {d["path"]: -1 for d in rec if not d["lean"]})
    monkeypatch.setattr(gate, "_leans", lambda: lambda p, h, s: -1 if p == "/l/c.wav" else None)
    monkeypatch.setattr(ratings, "agreed", lambda: {"/l/b.wav", "/l/c.wav"})
    g = gate._Gate.__new__(gate._Gate)
    g.category, g.stats, g.held, g.floor, g.rows, g.kit_long = "SYNTH", {}, [], 0, [], None
    g.rec = [dict(path=f"/l/{x}.wav", fhash=x, dur=1.0) for x in "abc"]
    gate._settle_pool(g)
    assert [r["lean"] for r in g.rec] == [-1, None, -1]         # (its own 2 still counts)
