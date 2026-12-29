"""The 1 to 4 scale: 4 is a Keep and 1 a Drop; a 3 goes ahead of similar unrated sounds and a 2
comes in only where there's room. Invented names only."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from fourier.packs import identity as I
from fourier.packs import ratings as R
from fourier.packs import why as W
from fourier.packs.curate import families
from fourier.packs.curate import reach as curate_reach
from helpers import read_folder_tags
from test_library_ratings import ROOT, lib  # noqa: F401 (a fixture)
from test_ratings_without_live import LIB, _cli, env  # noqa: F401 (a fixture)

KICK, KICK2 = f"{LIB}/Tone Kick 01.wav", f"{LIB}/Tone Kick 02.wav"


# --- giving them ------------------------------------------------------------------------------------

@pytest.mark.parametrize("said, verdict, word", [
    ("4", "keep", "Keep (the next build keeps it in KICKS)"),
    ("3", "good", "rated 3 (good) (builds take it ahead of similar unrated sounds)"),
    ("good", "good", "rated 3 (good)"),
    ("2", "fine", "rated 2 (fine) (builds take it only where there's room)"),
    ("1", "drop", "Drop (the next build leaves it out)")])
def test_rate_takes_the_numbers_and_their_names(env, said, verdict, word):  # noqa: F811
    m, store = env
    r = _cli("rate", "Tone Kick 01", said, "--note", "short, dry", "--from", str(m))
    assert r.exit_code == 0 and word in " ".join(r.output.split())
    got = R.load_store(store)["ratings"][KICK]
    assert (got["verdict"], got["notes"]) == (verdict, "short, dry")


def test_a_note_stays_through_a_new_rating_until_another_replaces_it(env):  # noqa: F811
    m, store = env
    note = lambda: R.load_store(store)["ratings"][KICK].get("notes")
    _cli("rate", "Tone Kick 01", "3", "--note", "short", "--from", str(m))
    _cli("rate", "Tone Kick 01", "2", "--from", str(m))
    assert note() == "short"
    _cli("rate", "Tone Kick 01", "2", "--note", "boxy", "--from", str(m))
    assert note() == "boxy"
    assert _cli("rate", "Tone Kick 01", "clear", "--note", "x", "--from", str(m)).exit_code == 2
    assert _cli("rate", "Tone Kick 01", "clear", "--from", str(m)).exit_code == 0
    assert R.load_store(store)["ratings"] == {}


def test_a_three_or_a_two_takes_no_category_and_no_set(env):  # noqa: F811
    m, store = env
    assert _cli("rate", "Tone Kick 01", "3", "--to", "CLAPS", "--from", str(m)).exit_code == 2
    assert _cli("rate", "Tone Kick 01", "2", "--set", "--from", str(m)).exit_code == 2
    assert _cli("rate", "Tone Kick 01", "5", "--from", str(m)).exit_code == 2
    assert R.load_store(store)["ratings"] == {}


def test_a_csv_of_numbers_and_notes_goes_in(lib, tmp_path):  # noqa: F811
    m, store = lib
    csv = tmp_path / "r.csv"
    csv.write_text("path,rating,round,notes\n"
                   "Acme/Breaks/Zorbl Loop 07.wav,4,b1,\"driving, ghost notes\"\n"
                   "Acme/Breaks/Zorbl Loop 08.wav,3,b1,\n"          # no home: a 3 needs none
                   "Tone Kick 01,2,b1,plain\n"
                   "Qzv/Again/Qzv Loop.wav,1,b1,\n"
                   "Tone Kick 02,0,b1,\n")
    r = _cli("import", str(csv), "--from", str(m))
    assert r.exit_code == 1 and "rating '0': one of 4, 3, 2, 1" in r.output
    assert "rated 4 files (1 keep, 1 good, 1 fine, 1 drop, 0 misfiled); 1 rows skipped" in r.output
    got = {k.removeprefix(f"{ROOT}/"): (v["verdict"], v.get("notes"))
           for k, v in R.load_store(store)["ratings"].items()}
    assert got == {"Acme/Breaks/Zorbl Loop 07.wav": ("keep", "driving, ghost notes"),
                   "Acme/Breaks/Zorbl Loop 08.wav": ("good", None),
                   KICK.removeprefix(f"{ROOT}/"): ("fine", "plain"), "Qzv/Again/Qzv Loop.wav": ("drop", None)}
    assert set(R.keep_pins(store)) == {f"{ROOT}/Acme/Breaks/Zorbl Loop 07.wav"}
    assert R.drop_set(store) == {f"{ROOT}/Qzv/Again/Qzv Loop.wav"}
    assert set(R.levels(store).values()) == {"good", "fine"}


def test_teaching_ratings_are_learned_from_and_choose_nothing(lib, tmp_path):  # noqa: F811
    m, store = lib
    csv = tmp_path / "r.csv"
    csv.write_text("path,rating,category\nAcme/Breaks/Zorbl Loop 07.wav,4,DRUMLOOPS\nTone Kick 01,1,\nTone Kick 02,misfiled,\n")
    r = _cli("import", str(csv), "--teach", "--from", str(m))
    assert r.exit_code == 1 and "taught with 2 files; 1 rows skipped" in r.output
    assert R.stars_by_source(store) == {f"{ROOT}/Acme/Breaks/Zorbl Loop 07.wav": (4, "DRUMLOOPS"), KICK: (1, "KICKS")}
    assert R.load_store(store)["ratings"] == {} and not R.keep_pins(store) and not R.drop_set(store) and not R.levels(store)
    _cli("rate", "Tone Kick 01", "3", "--from", str(m))              # a rating of the same file wins
    assert R.stars_by_source(store)[KICK] == (3, "KICKS") and R.levels(store) == {KICK: "good"}


@pytest.mark.acceptance("A33")
def test_unpin_leaves_nothing_pinned_and_keeps_what_a_one_and_a_misfiled_say(env):  # noqa: F811
    m, store = env
    _cli("rate", "Tone Kick 01", "4", "--from", str(m))
    _cli("rate", "Tone Kick 02", "misfiled", "--to", "PERC", "--from", str(m))
    assert KICK in R.keep_pins(store) and len(R.keep_pins(store)) == 2
    assert "would only teach: 1 rated 4" in _cli("unpin", "--dry-run").output and len(R.keep_pins(store)) == 2
    r = _cli("unpin")
    assert r.exit_code == 0 and "1 moves to a named category gone" in " ".join(r.output.split())
    assert R.keep_pins(store) == {} and list(R.misfiled_map(store).values()) == ["KICKS"]
    assert R.leans(store) == {KICK: 1} and R.liked_most(store) == {KICK}
    assert len(list(Path(store).parent.glob("ratings.json.2*"))) == 1


@pytest.mark.acceptance("A33")
def test_an_old_live_tag_doesnt_pin_an_unpinned_sound_again(env):  # noqa: F811
    m, store = env
    out = next(f"{c}/{e['out']}" for c, v in R._manifest(str(m))["categories"].items() for e in v["entries"] if e["src"] == KICK)
    folder, name = os.path.split(out)
    side = Path(m) / folder / "Ableton Folder Info" / R.LIVE_USER_XMP

    def tag(*words):
        side.parent.mkdir(parents=True, exist_ok=True)
        side.write_text(R._render_xmp({name: {"keywords": list(words), "colors": []}}, None))
    tag("Fourier|Keep", "Mine|dark")
    R.harvest(str(m), store, log=lambda *_: None)
    assert KICK in R.keep_pins(store)
    R.only_teach(store)
    R.harvest(str(m), store, log=lambda *_: None)
    assert R.keep_pins(store) == {} and R.leans(store) == {KICK: 1}
    R.apply_tags(str(m), store, log=lambda *_: None)                  # its tag goes, yours stay
    assert "Fourier|" not in side.read_text() and "Mine|dark" in side.read_text()
    R.harvest(str(m), store, log=lambda *_: None)
    tag("Fourier|Keep")                                               # a new one counts
    R.harvest(str(m), store, log=lambda *_: None)
    assert KICK in R.keep_pins(store)


def _tagged(m, src, *words, colors=()):
    """Live's own tags on a master file."""
    out = next(f"{c}/{e['out']}" for c, v in R._manifest(str(m))["categories"].items() for e in v["entries"] if e["src"] == src)
    folder, name = os.path.split(out)
    side = Path(m) / folder / "Ableton Folder Info" / R.LIVE_USER_XMP
    side.parent.mkdir(parents=True, exist_ok=True)
    side.write_text(R._render_xmp({name: {"keywords": list(words), "colors": list(colors)}}, None))


def _quiet_harvest(m, store):
    R.harvest(str(m), store, log=lambda *_: None)
    return R.keep_pins(store)


@pytest.mark.acceptance("A33")
def test_an_unpinned_move_stays_unpinned_and_still_says_wrong_here(env):  # noqa: F811
    m, store = env
    _tagged(m, KICK, "Fourier|Move-PERC")
    assert _quiet_harvest(m, store) == {KICK: "PERC"}
    R.only_teach(store)
    for _ in range(2):                                                # Live still says Move-PERC: old news
        assert _quiet_harvest(m, store) == {} and R.misfiled_map(store) == {KICK: "KICKS"}
    R.apply_tags(str(m), store, log=lambda *_: None)
    assert list(read_folder_tags(m).values()) == [["Fourier|Misfiled"]]
    _tagged(m, KICK, "Fourier|Move-PERC")                             # given again: it counts
    assert _quiet_harvest(m, store) == {KICK: "PERC"}


@pytest.mark.acceptance("A33")
def test_an_old_favorite_doesnt_pin_an_unpinned_sound(env):  # noqa: F811
    m, store = env
    _tagged(m, KICK, colors=[sorted(R.FAVORITE_COLORS)[0]])
    assert KICK in _quiet_harvest(m, store)
    _cli("rate", "Tone Kick 01", "3", "--from", str(m))
    R.only_teach(store)
    assert _quiet_harvest(m, store) == {} and R.leans(store) == {KICK: 1}
    _cli("rate", "Tone Kick 01", "clear", "--from", str(m))           # nor once its rating is cleared
    assert _quiet_harvest(m, store) == {} and R.leans(store) == {}
    _tagged(m, KICK, "Fourier|Keep", colors=[sorted(R.FAVORITE_COLORS)[0]])
    assert KICK in _quiet_harvest(m, store)                           # an explicit Keep does


def _next_master(m, stamp):
    """The same master as another build made it: a new stamp."""
    man = json.loads((Path(m) / "manifest.json").read_text())
    (Path(m) / "manifest.json").write_text(json.dumps(dict(man, generated=stamp)))


@pytest.mark.acceptance("A33")
def test_a_keep_given_after_an_unpin_and_a_build_counts(env):  # noqa: F811
    """A build harvests the old master, and applies the tags to the new one: it never harvests that one."""
    m, store = env
    _tagged(m, KICK, "Fourier|Keep")
    _quiet_harvest(m, store)
    R.only_teach(store)
    assert _quiet_harvest(m, store) == {}
    _next_master(m, "2031-01-01T00:00:00Z")                           # (the build carried the tag over)
    R.apply_tags(str(m), store, log=lambda *_: None)
    assert read_folder_tags(m) == {}
    _tagged(m, KICK, "Fourier|Keep")
    assert KICK in _quiet_harvest(m, store)
    R.apply_tags(str(m), store, log=lambda *_: None)
    assert list(read_folder_tags(m).values()) == [["Fourier|Keep"]]


@pytest.mark.acceptance("A33")
def test_another_master_without_the_tag_doesnt_make_the_old_one_new(env):  # noqa: F811
    m, store = env
    _tagged(m, KICK, "Fourier|Keep")
    _quiet_harvest(m, store)
    R.only_teach(store)
    stamp = R._manifest(str(m))["generated"]
    _next_master(m, "2031-01-01T00:00:00Z")
    _tagged(m, KICK)                                                  # another master, where Live shows no tag
    assert _quiet_harvest(m, store) == {}
    _next_master(m, stamp)
    _tagged(m, KICK, "Fourier|Keep")                                  # and the first one again
    assert _quiet_harvest(m, store) == {}


@pytest.mark.acceptance("A33")
def test_the_first_tag_in_a_master_live_hasnt_been_in_counts(env):  # noqa: F811
    m, store = env
    _cli("rate", "Tone Kick 01", "4", "--from", str(m))
    assert _cli("unpin", "--from", str(m)).exit_code == 0 and R.keep_pins(store) == {}
    _tagged(m, KICK, "Fourier|Keep")
    assert KICK in _quiet_harvest(m, store)


@pytest.mark.acceptance("A33")
def test_a_tag_in_a_new_review_queue_counts(env, monkeypatch):  # noqa: F811
    from fourier.packs import review
    m, store = env
    _tagged(m, KICK, "Fourier|Keep")
    _quiet_harvest(m, store)
    R.only_teach(store)
    monkeypatch.setattr(review, "_load_vectors", lambda srcs: {})
    monkeypatch.setattr(review, "select_queue", lambda entries, *a, **k: [(e, "random", None) for e in entries if e["src"] == KICK])
    index = review.build_queue(str(m), store_path=store, log=lambda *_: None)
    assert _quiet_harvest(m, store) == {}                             # the master's own tag is still old
    side = Path(m) / review.REVIEW_DIR / "Ableton Folder Info" / R.LIVE_USER_XMP
    side.parent.mkdir(parents=True)
    side.write_text(R._render_xmp({next(iter(index["items"])): {"keywords": ["Fourier|Keep"], "colors": []}}, None))
    assert KICK in _quiet_harvest(m, store)


@pytest.mark.acceptance("A33")
def test_a_new_tag_beside_an_old_one_counts_and_doesnt_clear_it(env):  # noqa: F811
    m, store = env
    _tagged(m, KICK, "Fourier|Keep")
    _quiet_harvest(m, store)
    R.only_teach(store)
    _tagged(m, KICK, "Fourier|Keep", "Fourier|Drop")
    _quiet_harvest(m, store)
    assert R.drop_set(store) == {KICK}
    _tagged(m, KICK, "Fourier|Keep")                                  # only the old tag is left: still no Keep, and the Drop stays
    assert _quiet_harvest(m, store) == {} and R.drop_set(store) == {KICK}


@pytest.mark.acceptance("A33")
def test_an_old_tag_in_another_sidecar_is_still_old(env):  # noqa: F811
    m, store = env
    _tagged(m, KICK, "Fourier|Keep")
    side = next(Path(m).rglob(R.LIVE_USER_XMP))
    side.rename(side.with_name("another-app.xmp"))
    assert KICK in _quiet_harvest(m, store)
    R.only_teach(store)
    R.apply_tags(str(m), store, log=lambda *_: None)                  # (it never touches that sidecar)
    assert _quiet_harvest(m, store) == {}


@pytest.mark.acceptance("A33")
def test_teaching_with_an_unpinned_sound_doesnt_let_its_old_tag_pin_it(env):  # noqa: F811
    """The order an import runs in: unpin, then teach with a newer rating of the same file."""
    m, store = env
    _tagged(m, KICK, "Fourier|Keep")
    R.harvest(str(m), store, log=lambda *_: None)
    R.only_teach(store)
    R.teach([(KICK, 2, "KICKS", "dull")], store)
    R.harvest(str(m), store, log=lambda *_: None)
    assert R.keep_pins(store) == {} and R.leans(store) == {KICK: -1}
    R.teach([(KICK, 3, "KICKS")], store)                              # its note stays until another replaces it
    assert R.load_store(store)["taught"][KICK]["notes"] == "dull"


@pytest.mark.acceptance("A33")
@pytest.mark.parametrize("taught_at, stars", [("2026-12-26T21:00:00-06:00", 2), ("2026-09-01T00:00:00+00:00", 4), (None, 4)])
def test_unpin_keeps_the_later_of_two_ratings_and_knows_the_tag(env, taught_at, stars):  # noqa: F811
    m, store = env
    _tagged(m, KICK, "Fourier|Keep")
    R.harvest(str(m), store, log=lambda *_: None)
    doc = R.load_store(store)
    doc["ratings"][KICK].update(rated_at="2026-12-27T02:59:59+00:00", notes="punchy")       # a second before the first case's
    doc["taught"] = {KICK: dict(stars=2, category="KICKS", **({"rated_at": taught_at} if taught_at else {}))}
    R.save_store(doc, store)
    R.only_teach(store)
    got = R.load_store(store)["taught"][KICK]
    assert (got["stars"], got["notes"]) == (stars, "punchy")
    R.harvest(str(m), store, log=lambda *_: None)
    assert R.keep_pins(store) == {}





# --- with Live --------------------------------------------------------------------------------------

def _tag(m, keywords=(), colors=()):
    info = m / "KICKS" / "round" / "Ableton Folder Info"
    info.mkdir(exist_ok=True)
    (info / R.LIVE_USER_XMP).write_text(R._render_xmp(
        {"Tone_Kick_01.wav": {"keywords": list(keywords), "colors": list(colors)}}, "Live"))


def test_a_three_takes_the_place_of_a_keep_tagged_in_live(env):  # noqa: F811
    m, store = env
    _tag(m, ["Fourier|Keep", "Mine|Dusty"], ["1"])              # a red Favorite too
    assert _cli("rate", "Tone Kick 01", "3", "--from", str(m)).exit_code == 0
    assert read_folder_tags(str(m))["KICKS/round/Tone_Kick_01.wav"] == ["Mine|Dusty"]
    for _ in range(2):                                          # the color it already had says nothing new
        R.harvest(str(m), store, log=lambda *a: None)
        assert R.load_store(store)["ratings"][KICK]["verdict"] == "good"


def test_a_favorite_or_a_tag_given_later_in_live_wins(env):  # noqa: F811
    m, store = env
    _tag(m, ["Mine|Dusty"])
    _cli("rate", "Tone Kick 01", "2", "--note", "plain", "--from", str(m))
    _tag(m, ["Mine|Dusty"], ["1"])
    R.harvest(str(m), store, log=lambda *a: None)
    got = R.load_store(store)["ratings"][KICK]
    assert (got["verdict"], got["source"], got["notes"]) == ("keep", "favorite", "plain")
    _cli("rate", "Tone Kick 01", "3", "--from", str(m))
    _tag(m, ["Fourier|Drop"], ["1"])
    R.harvest(str(m), store, log=lambda *a: None)
    assert R.load_store(store)["ratings"][KICK]["verdict"] == "drop"


def test_a_color_that_isnt_a_favorite_keeps_nothing_back(env):  # noqa: F811
    m, store = env
    _tag(m, colors=["3"])
    _cli("rate", "Tone Kick 01", "3", "--from", str(m))
    _tag(m, colors=["1", "3"])                                  # now a Favorite
    R.harvest(str(m), store, log=lambda *a: None)
    assert R.load_store(store)["ratings"][KICK]["verdict"] == "keep"


def test_a_three_leaves_a_detected_misfile_alone(env):  # noqa: F811
    m, store = env
    s = R.load_store(store)
    s["auto_misfiled"][KICK] = dict(category="KICKS", other="PERC")
    R.save_store(s, store)
    _cli("rate", "Tone Kick 01", "3", "--from", str(m))
    assert R.misfiled_map(store) == {KICK: "KICKS"}
    _cli("rate", "Tone Kick 01", "4", "--from", str(m))
    assert R.misfiled_map(store) == {}


# --- what they do ----------------------------------------------------------------------------------

def _recs(n, good=(), fine=(), prev=(), low=()):          # (low: rated 2 since the last build)
    return [dict(id=i, row=i, path=f"/l/Kit {i:03d}.wav", clip=0, sup=1, qual=1.0, fav=0, tune=float(i % 12 + 40),
                 vendor="ABC"[(i >= 40) + (i >= 50)], pack="Orch", incumbent=i in prev,
                 level="good" if i in good else "fine" if i in (*fine, *low) else None, said=-1 if i in low else None) for i in range(n)]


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
    _cli("rate", "Tone Kick 01", "3", "--from", str(m))
    _cli("rate", "Tone Kick 02", "2", "--from", str(m))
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
        new = {"good": 1, "fine": -1} if len(out) == 1 else {}        # (rated after the first build)
        return [dict(r, level=said.get(r["path"]), said=new.get(said.get(r["path"])), incumbent=r["path"] in out[-1] if out else False) for r in rec], fm, stats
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
        # (a 3 takes one place at most: nothing else moves)
        assert len(srcs(first) - set(plain) - srcs(second)) <= len(liked)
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
