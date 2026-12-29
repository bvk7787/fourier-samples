"""Sounds you rated 4 or 3 keep their places when a library grows, and packs whose numbers say nothing.
Every pack and file here is invented."""
import re

import numpy as np
import pytest

from fourier.packs import identity, patches
from fourier.packs.curate import families, motion, notes, taste
from fourier.packs.curate import listen as L

from .test_listen import SURE, gate, names

LIKED = dict(incumbent=True, heard=True, lean=1)


def test_a_pick_that_sits_still_stays(monkeypatch):
    monkeypatch.setattr(motion, "moving", lambda paths, cat: {p for p in paths if "Go" in p})
    files = [(f"/l/Acme/Go{i}x.wav", ("tone", "bass", SURE), {}) for i in range(9)] + \
        [("/l/Acme/Still ax.wav", ("tone", "bass", SURE), LIKED), ("/l/Acme/Still bx.wav", ("tone", "bass", SURE), dict(incumbent=True)),
         ("/l/Acme/Still cx.wav", ("tone", "bass", SURE), dict(incumbent=True, lean=1))]        # (its rating is another file's)
    g = gate("SUB", files, budget=5)
    L.listen(g)
    assert [n for n in names(g) if "Still" in n] == ["Still ax.wav", "Still bx.wav", "Still cx.wav"]
    files.append(("/l/Acme/Still new.wav", ("tone", "bass", SURE), {}))
    g = gate("SUB", files, budget=5)
    L.listen(g)
    assert "Still new.wav" not in names(g)              # (there is no room for one the last build didn't have)


def points(n):
    return np.random.default_rng(3).normal(size=(n, 6)).astype("float32")


def test_the_ones_you_rated_go_last_when_a_folder_has_fewer_places():
    inc = [True] * 10
    must = [i in (2, 3, 9) for i in range(12)]
    got = families._spread_keep(points(12), 5, inc + [False] * 2, must=must)
    assert len(got) == 5 and {2, 3, 9} <= set(got) and set(got) <= set(range(10))
    assert len(families._spread_keep(points(12), 2, inc + [False] * 2, must=must)) == 2
    assert families._spread_keep(points(12), 5, inc + [False] * 2) == families._spread_keep(points(12), 5, inc + [False] * 2, must=[False] * 12)


def test_a_picked_loop_stays_on_its_folders_shortlist_and_in_its_pack():
    rec = [dict(id=i, path=f"/l/Acme/Qzv/{i}.wav", row=i, chance=0.9 - i / 100, bpm=170, clip=0, sup=1, qual=1.0, fav=0) for i in range(40)]
    rec[39].update(LIKED, chance=0.1)
    rec[38].update(incumbent=True, chance=0.1)
    got = families._shortlist(list(range(40)), 4, rec)
    assert 39 in got and 38 in got and 37 not in got
    out = taste.seat_packs(rec, points(40), 4)
    assert not {38, 39} & set(out) and 37 in out


def test_held_is_your_own_rating_of_a_previous_pick():
    assert notes._held(LIKED)
    for other in (dict(incumbent=False), dict(heard=False), dict(lean=-1)):
        assert not notes._held({**LIKED, **other})


@pytest.fixture
def each(monkeypatch):
    monkeypatch.setattr(patches, "_NAMING", [(re.compile(rx, re.I), k) for rx, k in (("Vqx/Pieces/", "each"), ("Vqx/Kit/", "one"))])
    monkeypatch.setattr(patches, "library_rel", lambda p: p[3:])


def test_the_pieces_of_a_cd_are_no_set(each):
    a, b = "/l/Vqx/Pieces/Zorbl 1 33-07.wav", "/l/Acme/Pieces/Zorbl 1 33-07.wav"
    assert identity.patch_key(a) is None and identity.patch_key(b) is not None
    assert identity.set_key("/l/Vqx/Pieces/Zorbl C3 v2.wav") is None and identity.number_sets([(a, 60.0)]) == {}
    assert notes._sibling_key(a) is None and notes._sibling_key(b) is not None


def test_a_number_before_mono_closes_a_name(each):
    got = patches.table(["Vqx/Kit/ZORBL/ZORBL_4-Mono.wav", "Vqx/Kit/ZORBL/ZORBL_17-Mono.wav"])
    assert {p for p, _ in got.values()} == {"Vqx/Kit :: zorbl"}


@pytest.mark.parametrize("held, how", [(20, dict(heard=True, lean=1)), (55, dict(heard=True, lean=1)), (55, dict(agreed=True))])
def test_the_loops_you_rated_or_agreed_to_stay_within_the_budget_and_a_rebuild_moves_none(monkeypatch, tmp_path, held, how):
    from .test_taste import _Library, _srcs
    lib = _Library(monkeypatch, tmp_path, 5)
    first = lib.build()
    was = set(_srcs(first))
    mine = [r for r in lib.rec if r["path"] in was and r["bpm"] < 130 and not r.get("pin")][:held]       # tempos your ratings speak against
    assert len(mine) == held
    for r in mine:
        r.update(how)
    gone = next(r for r in lib.rec if r["path"] not in was)
    lib.rec.remove(gone)                                                # the library changed: ranges share the room afresh
    lib.rows = [r for r in lib.rows if r.path != gone["path"]]
    second = lib.build(first)
    assert len(_srcs(second)) == 480 and {r["path"] for r in mine} <= set(_srcs(second))
    assert _srcs(lib.build(second)) == _srcs(second)


def test_a_folders_places_go_to_the_rated_picks_before_the_others():
    rec = [dict(incumbent=True, clip=0) for _ in range(30)] + [dict(LIKED, clip=0) for _ in range(30)] + [dict(clip=0) for _ in range(60)]
    folders = [dict(idxs=list(range(a, b))) for a, b in ((0, 30), (30, 60), (60, 120))]
    got = families._allocs_for_incumbents([20, 20, 20], folders, rec, [30, 30, 60], 15, 120)
    assert got == [15, 30, 15] and sum(got) == 60
    assert families._divide_range(13, [20, 20], [12, 0], [0, 0], 6, 30, [12, 0]) == [7, 6]        # within the range's share
    assert families._divide_range(20, [20, 20], [16, 12], [0, 0], 6, 30, [0, 12]) == [8, 12]


def test_a_sets_places_go_to_the_rated_notes_before_the_others():
    rec = [dict(path=f"/l/Acme/Qzv/Zorbl {n}3.wav", tune=t, name_pc=None, incumbent=True, **(dict(heard=True, lean=1) if n in "DEF" else {})) for n, t in zip("CDEFG", (60, 62, 64, 65, 67))]
    assert {rec[i]["path"][-6] for i in families._cap_siblings(range(5), rec, 3)} == set("DEF")
    rec.append(dict(path="/l/Acme/Qzv/Zorbl A3.wav", tune=69, name_pc=None, level="fine"))             # (and with a 2 in the set)
    assert {rec[i]["path"][-6] for i in families._cap_siblings(range(6), rec, 3)} == set("DEF")


def test_two_takes_you_like_both_stay_however_alike(tmp_path):
    import soundfile as sf

    from fourier.packs.curate import copies
    rng, paths = np.random.default_rng(5), [str(tmp_path / f"{n}.wav") for n in "abc"]
    one = rng.normal(size=22050) * 0.1
    for p, y in zip(paths, (one, rng.normal(size=22050) * 0.1, one)):
        sf.write(p, y, 22050)
    emb = np.array([[1, 0], [1, 1e-3], [1, 2e-3]], dtype="float32")
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)

    def left(**how):
        rec = [dict(dict(id=i, row=i, path=p, qual=1.0, incumbent=True, agreed=True), **(how if i == 1 else {})) for i, p in enumerate(paths)]
        return [r["id"] for r in copies._prune_near_dups(rec, emb, 0.99, apart=copies._both_liked)[0]]
    assert left() == [0, 1]                                 # (c is a's recording)
    for how in (dict(heard=True, lean=1), dict(level="good"), dict(pin=True)):
        assert left(agreed=False, **how) == [0, 1]
    assert left(agreed=False) == [0] and left(agreed=False, lean=1) == [1]            # (a lean alone is another file's rating: one stays)
    assert left(level="fine") == [0] and left(lean=-1) == [0]


def test_a_rated_sound_wins_over_its_copy_and_its_sets_other_note():
    from fourier.packs.curate import copies
    group = [("SYNTH", "/l/Acme/a.wav"), ("SUB", "/l/Vqx/b.wav")]
    assert copies._copy_winner(group) == group[1] and copies._copy_winner(group, liked={"/l/Acme/a.wav"}) == group[0]
    rec = [dict(path=f"/l/Acme/Qzv/Zorbl {n}.wav", retune=r, root_src="name", tune=None, **x) for n, r, x in (("D3", -2.0, LIKED), ("B2", 1.0, {}))]
    assert notes._retune_conflicts([[0, 1]], rec) == {1: 0}


# --- picks you agreed to, unrated -----------------------------------------------------------------------

def test_a_pick_you_agreed_to_is_held_until_you_rate_it_low():
    was = dict(incumbent=True, agreed=True)
    assert notes._held(was) and notes._held({**was, "heard": True, "lean": 1})
    for other in (dict(incumbent=False), dict(agreed=False), dict(lean=-1), dict(level="fine")):
        assert not notes._held({**was, **other})


def test_agreed_picks_live_beside_the_ratings_and_teach_nothing(tmp_path):
    from fourier.packs import ratings
    store = str(tmp_path / "ratings.json")
    ratings.teach([("/l/a.wav", 4, "KICKS")], store)
    assert ratings.hold(["/l/a.wav", "/l/b.wav", "/l/b.wav"], "agreed", store) == 2 and ratings.hold(["/l/b.wav"], None, store) == 0
    assert ratings.agreed(store) == {"/l/a.wav", "/l/b.wav"}
    assert ratings.leans(store) == {"/l/a.wav": 1} and ratings.liked_sources(store) == {"/l/a.wav"} and set(ratings.stars_by_source(store)) == {"/l/a.wav"}
    assert ratings.keepers(store) == {"/l/a.wav", "/l/b.wav"}
    ratings.teach([("/l/b.wav", 2, "KICKS")], store)
    assert ratings.keepers(store) == {"/l/a.wav"}                       # a low rating since wins
    assert ratings.hold(["/l/a.wav", "/l/c.wav"], None, store, release=True) == 1 and ratings.agreed(store) == {"/l/b.wav"}

