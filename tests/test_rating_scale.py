"""The 1 to 4 scale: a 4 is in and stays, a 3 stays if it's in and wins a close call, a 2 never comes in
new and leaves when something good can replace it, and a 1 is out. Invented names only."""
from __future__ import annotations

import json

import numpy as np
import pytest

from fourier.packs import identity as I
from fourier.packs import ratings as R
from fourier.packs import why as W
from fourier.packs.curate import families
from fourier.packs.curate import reach as curate_reach
from helpers import log_store, rate
from test_library_ratings import ROOT, lib  # noqa: F401 (a fixture)
from test_ratings_without_live import LIB, _cli, env  # noqa: F401 (a fixture)

KICK, KICK2 = f"{LIB}/Tone Kick 01.wav", f"{LIB}/Tone Kick 02.wav"


# --- giving them ------------------------------------------------------------------------------------

def _said(store):
    """What the store holds of the kick."""
    return R.load_store(store)["ratings"].get(KICK)


@pytest.mark.parametrize("said, word", [
    ("4", "4 (the next build keeps it in KICKS)"),
    ("3", "3 (it stays if it's in, and wins when two sounds are close)"),
    ("2", "2 (it never comes in new, and leaves when something good can replace it)"),
    ("1", "1 (the next build leaves it out)")])
def test_rate_takes_the_numbers(env, said, word):  # noqa: F811
    m, store = env
    r = _cli("rate", "Tone Kick 01", said, "--note", "short, dry")
    assert r.exit_code == 0 and word in " ".join(r.output.split())
    got = _said(store)
    assert (got["stars"], got["notes"]) == (int(said), "short, dry")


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
def test_rating_again_replaces_the_stars_and_keeps_the_note(env):  # noqa: F811
    m, store = env
    rate([(KICK, 4, "KICKS")])
    rate([(KICK, 2, "KICKS", "dull")])
    assert R.pinned(store) == {} and R.leans(store) == {KICK: -1}
    rate([(KICK, 3, "KICKS")])                              # its note stays until another replaces it
    assert R.load_store(store)["ratings"][KICK]["notes"] == "dull"


def test_a_three_leaves_a_detected_misfile_alone(env):  # noqa: F811
    m, store = env
    log_store({"auto_misfiled": {KICK: dict(category="KICKS", other="PERC")}})
    _cli("rate", "Tone Kick 01", "3")
    assert R.misfiled_map(store) == {KICK: "KICKS"}
    _cli("rate", "Tone Kick 01", "4")
    assert R.misfiled_map(store) == {}


# --- what they do ----------------------------------------------------------------------------------

def _recs(n, good=(), fine=(), prev=()):
    return [dict(id=i, row=i, path=f"/l/Kit {i:03d}.wav", clip=0, sup=1, qual=1.0, fav=0, tune=float(i % 12 + 40),
                 vendor="ABC"[(i >= 40) + (i >= 50)], pack="Orch", incumbent=i in prev,
                 lean=1 if i in good else -1 if i in fine else None, low=i in fine) for i in range(n)]


P = np.random.default_rng(0).normal(size=(60, 6))
ALL = list(range(60))


@pytest.mark.parametrize("good, fine, want", [(range(15), (), 10), (range(5), range(5, 30), 10),
                                              (range(3), (), 12), ((), range(60), 7)])
def test_a_rebuild_with_the_same_ratings_picks_the_same_files(good, fine, want):
    prev = set(range(25, 35))
    first = set(families._stable_pick(ALL, want, _recs(60, good, fine, prev), P))
    again = first
    for _ in range(3):
        again = set(families._stable_pick(ALL, want, _recs(60, good, fine, again), P))
        assert again == first


def test_no_threes_or_twos_pick_what_they_did():
    recs = _recs(60, prev=range(5))
    bare = [{k: v for k, v in r.items() if k not in ("lean", "low")} for r in recs]
    assert families._stable_pick(ALL, 12, recs, P) == families._stable_pick(ALL, 12, bare, P)


def test_a_rating_covers_the_files_other_editions(monkeypatch):
    wav, aif = "/x/Acme/Drums/117/Qzv_Brk_7_117.wav", "/x/Acme/Drums/117/Qzv_Brk_7_117.aif"
    monkeypatch.setattr(R, "leans", lambda store_path=None: {wav: 1})
    monkeypatch.setattr(curate_reach, "_rated_facts", lambda rated, sets=True: ({wav: ("h1", 4.0)}, {}, {}))
    monkeypatch.setattr("fourier.db.session.db_exists", lambda *a: True)
    lean = curate_reach._leans()
    assert I.edition_key(wav) == I.edition_key(aif)
    assert (lean(aif, None, 4.0), lean("/x/Vqx/Copy.wav", "h1", 4.0)) == (1, 1)
    assert lean("/x/Vqx/Copy.wav", "h2", 4.0) is None
    monkeypatch.setattr(R, "leans", lambda store_path=None: {})
    assert curate_reach._leans() is None


# --- saying so -------------------------------------------------------------------------------------

def test_why_says_what_a_three_and_a_two_do():
    w = W.Why(path="/x/Acme/Loop 07.wav", rating=dict(stars=3, category="DRUMLOOPS", notes="ghost notes"))
    out = "\n".join(W.format_short(w))
    assert "your rating: 3, so it stays if it's in, and wins when two sounds are close" in out
    assert "your note: ghost notes" in out
    w = W.Why(path="/x/Acme/Loop 08.wav", rating=dict(stars=2, category=None))
    out = "\n".join(W.format_why(w))
    assert "rating: 2: it never comes in new, and leaves when something good can replace it" in out and "None" not in out


def test_score_counts_threes_as_liked_and_says_when_4s_crowd_a_category(env):  # noqa: F811
    m, store = env
    _cli("rate", "Tone Kick 01", "3")
    _cli("rate", "Tone Kick 02", "2")
    sc = R.scorecard(str(m), store)
    assert (sc["totals"]["3"], sc["totals"]["2"], sc["totals"]["liked"]) == (1, 1, 0.5)
    assert "4+3%" in R.format_scorecard(sc)[1]
    json.dumps(sc)
    sc["categories"]["KICKS"].update(files=60, held=20)
    assert any("20 of its 60 files are 4s" in x for x in R.format_scorecard(sc))


# --- a build ---------------------------------------------------------------------------------------

def test_the_gate_marks_the_pool_with_your_threes_and_twos(monkeypatch):
    from fourier.packs.curate import gate
    said = {"/l/a.wav": 1, "/l/b.wav": -1}
    monkeypatch.setattr(gate, "_previous_families", lambda c: {"f": {"/l/b.wav", "/l/c.wav"}})
    g = gate._Gate.__new__(gate._Gate)
    g.category, g.stats, g.held, g.floor, g.rows, g.kit_long = "SYNTH", {}, [], 0, [], None
    for g.lean, want in ((lambda p, h, s: said.get(p), [(1, False, False), (-1, True, True), (None, False, True), (None, False, False)]),
                         (None, [(None, False, False), (None, False, True), (None, False, True), (None, False, False)])):
        g.rec = [dict(path=f"/l/{x}.wav", fhash=x, dur=1.0) for x in "abcd"]
        gate._settle_pool(g)
        assert [(r["lean"], r["low"], r["incumbent"]) for r in g.rec] == want


def test_a_held_sound_isnt_marked_down_for_another_key_of_its_patch(monkeypatch):
    from fourier.packs import ratings
    from fourier.packs.curate import gate
    monkeypatch.setattr(gate, "_previous_families", lambda c: {})
    monkeypatch.setattr(gate, "_patch_leans", lambda rec, c: {d["path"]: -1 for d in rec if not d["lean"]})
    monkeypatch.setattr(ratings, "agreed", lambda: {"/l/b.wav", "/l/c.wav"})
    g = gate._Gate.__new__(gate._Gate)
    g.category, g.stats, g.held, g.floor, g.rows, g.kit_long = "SYNTH", {}, [], 0, [], None
    g.lean = lambda p, h, s: -1 if p == "/l/c.wav" else None
    g.rec = [dict(path=f"/l/{x}.wav", fhash=x, dur=1.0) for x in "abc"]
    gate._settle_pool(g)
    assert [r["lean"] for r in g.rec] == [-1, None, -1]         # (its own 2 still counts)
