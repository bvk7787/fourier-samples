"""A build after the first starts from the last one (curate/settle.py). Invented names only."""
from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from fourier.packs.curate import category, copies, notes, reach, settle, sticky
from test_cloud_only import _cloud, _kicks


class Kicks:
    """Builds of KICKS over 300 made-up files. The gate is stubbed: `said` is what you've rated
    ("keep", "good", "fine" or "drop"), `gone` the files no longer there or barred by a rule."""

    def __init__(self, mp, tmp_path):
        self.paths, _ = _kicks(mp, tmp_path, n=300)
        _cloud(mp, [])
        self.tmp, self.said, self.gone, self.n, self.teach = tmp_path, {}, set(), 0, False
        mp.setattr("fourier.packs.curate.copies.CATEGORY_COPY_COS", 1.0)         # (_kicks' files hold one sound)
        mp.setattr(category, "hear", lambda *a, **k: None)
        pool = category._select_records

        def marked(*a, **k):
            rec, fm, stats = pool(*a, **k)
            was, say = set().union(set(), *sticky._previous_families("KICKS").values()), self.said.get
            return [dict(r, incumbent=r["path"] in was, pin=say(r["path"]) == "keep", low=say(r["path"]) == "fine",
                         level=say(r["path"]) if say(r["path"]) in ("good", "fine") and not self.teach else None,
                         lean={"good": 1, "fine": -1}.get(say(r["path"])) if self.teach else None, heard=say(r["path"]) is not None)
                    for r in rec if r["path"] not in self.gone and say(r["path"]) != "drop"], fm, stats
        mp.setattr(category, "_select_records", marked)

    def build(self, prev=(), budget=90, moves=None, filled=90, was=None, overrides=None):
        from fourier.packs import curate
        self.n += 1
        sticky._PREV_FAMS.clear()
        sticky._PREV_FAMS.update(doc={"categories": {"KICKS": {"entries": list(prev), **(was or {"filled": filled})}}, "overrides": overrides}, moves=moves or {})
        try:
            self.summary, entries = curate.build_taxonomy(None, "KICKS", str(self.tmp / f"m{self.n}"), homes={}, support={}, votes={}, loudness=False,
                                                return_entries=True, budget_override=budget, log=lambda m: None)
        finally:
            sticky._PREV_FAMS.clear()
        return entries


@pytest.fixture
def kicks(monkeypatch, tmp_path):
    return Kicks(monkeypatch, tmp_path)


def folders(entries):
    return {e["src"]: e["family"] for e in entries}


def change(old, new):
    """(what left, what came), when nothing that stayed changed its folder or name."""
    a, b = folders(old), folders(new)
    names = lambda es: {e["src"]: e["out"] for e in es}     # noqa: E731
    assert all(a[s] == b[s] and names(old)[s] == names(new)[s] for s in a.keys() & b.keys())
    return a.keys() - b.keys(), b.keys() - a.keys()


@pytest.mark.acceptance("A41")
def test_a_rebuild_with_nothing_new_changes_nothing(kicks):
    first = kicks.build()
    second = kicks.build(first)
    assert change(first, second) == change(second, kicks.build(second)) == (set(), set())


@pytest.mark.acceptance("A41")
def test_ratings_change_only_what_you_rated_and_the_places_they_need(kicks):
    first = kicks.build()
    picks, others = sorted(folders(first)), sorted(set(kicks.paths) - set(folders(first)))
    kicks.said = {**dict.fromkeys(picks[:3], "drop"), **dict.fromkeys(picks[3:5], "fine"), **dict.fromkeys(others[:9], "keep")}
    second = kicks.build(first)
    left, came = change(first, second)
    assert set(picks[:5]) <= left and set(others[:9]) <= came and len(left) == len(came) == 9       # four more give a 4 their places
    kicks.said = {k: v for k, v in kicks.said.items() if v == "drop"}
    assert change(second, kicks.build(second)) == (set(), set())


def test_one_new_file_comes_in_for_one_that_left(kicks):
    first = kicks.build()
    kicks.gone = {sorted(folders(first))[7]}
    second = kicks.build(first)
    left, came = change(first, second)
    assert left == kicks.gone and len(came) == 1
    kicks.gone = set()                          # (it's back: its place is taken)
    assert change(second, kicks.build(second)) == (set(), set())


@pytest.mark.acceptance("A29")
def test_a_new_3_takes_an_open_place_and_nobody_elses(kicks):
    first = kicks.build()
    others = sorted(set(kicks.paths) - set(folders(first)))
    kicks.said = dict.fromkeys(others[:10], "good")
    assert change(first, kicks.build(first)) == (set(), set())
    kicks.gone = set(sorted(folders(first))[:3])
    left, came = change(first, kicks.build(first))
    assert left == kicks.gone and len(came) == 3 and came <= set(others[:10])


@pytest.mark.acceptance("A29")
@pytest.mark.parametrize("n", [1, 6, 12, 40])
def test_a_4_never_takes_the_place_of_a_3(kicks, n):
    first = kicks.build()
    others = sorted(set(kicks.paths) - set(folders(first)))
    for folder in sorted(set(folders(first).values())):
        threes = {s for s, f in folders(first).items() if f == folder}
        kicks.said = {**dict.fromkeys(threes, "good"), **dict.fromkeys(others[:n], "keep")}
        left, came = change(first, kicks.build(first))
        assert came == set(others[:n]) and len(left) == n and not left & threes


@pytest.mark.acceptance("A29")
def test_a_category_of_nothing_but_3s_grows_for_a_4(kicks):
    first = kicks.build()
    others = sorted(set(kicks.paths) - set(folders(first)))
    kicks.said = {**dict.fromkeys(folders(first), "good"), **dict.fromkeys(others[:2], "keep")}
    second = kicks.build(first)
    assert change(first, second) == (set(), set(others[:2]))
    assert change(second, kicks.build(second)) == (set(), set())


def test_a_category_that_lost_every_pick_is_built_anew(kicks):
    first = kicks.build()
    kicks.gone = set(folders(first))
    assert len(kicks.build(first)) == 90


@pytest.mark.parametrize("budget", [80, 100])
def test_a_new_budget_only_adds_or_only_takes(kicks, budget):
    first = kicks.build()
    second = kicks.build(first, budget)
    left, came = change(first, second)
    assert len(second) == budget and not (came if budget < 90 else left)
    assert change(second, kicks.build(second, budget, filled=kicks.summary["filled"])) == (set(), set())


def test_a_place_a_copy_left_empty_stays_empty_and_one_no_file_could_fill_doesnt(kicks):
    first = kicks.build()
    assert kicks.summary["filled"] == 90
    short = [e for e in first if e is not first[5]]             # (another category kept its recording)
    kicks.gone = {first[5]["src"]}
    assert change(short, kicks.build(short)) == (set(), set()) and kicks.summary["filled"] == 90
    kicks.gone = set(sorted(kicks.paths)[50:])
    few = kicks.build()
    assert len(few) == kicks.summary["filled"] == 50
    kicks.gone = set()                                          # a new pack
    left, came = change(few, kicks.build(few, filled=50))
    assert not left and len(came) == 40


def test_a_build_from_before_filled_was_saved_says_how_full_it_was(kicks):
    kicks.gone = set(sorted(kicks.paths)[50:])
    few = kicks.build()
    kicks.gone = set()
    left, came = change(few, kicks.build(few, was=dict(source_samples=50)))              # a new pack: its pool had held no more
    assert not left and len(came) == 40
    first = kicks.build()
    assert change(first, kicks.build(first, was=dict(source_samples=300))) == (set(), set())
    had = {"curate_config.BUDGETS": {"$dict": [["KICKS", 90]]}}
    left, came = change(first, kicks.build(first, 100, was=dict(source_samples=300), overrides=had))       # its budget raised in the same build
    assert not left and len(came) == 10


def test_a_2_stays_when_nothing_can_take_its_place(kicks):
    first = kicks.build()
    low = sorted(folders(first))[0]
    kicks.said, kicks.gone = {low: "fine"}, set(kicks.paths) - set(folders(first))
    assert change(first, kicks.build(first)) == (set(), set())
    kicks.gone = set(sorted(kicks.gone)[60:])     # some that can
    left, came = change(first, kicks.build(first))
    assert left == {low} and len(came) == 1


def test_a_2_goes_last_whichever_kind_of_rating_and_wherever_its_place_is(kicks):
    first = kicks.build()
    low = set(sorted(folders(first))[:4])
    kicks.teach, kicks.said = True, dict.fromkeys(low, "fine")          # (a 2 that only teaches, as the listening apps give)
    left, came = change(first, kicks.build(first))
    assert left == low and len(came) == 4
    kicks.gone = set(kicks.paths) - set(folders(first)) - came | set(sorted(came)[:3])
    left, came = change(first, kicks.build(first))
    assert len(left) == len(came) == 1 and left <= low


def test_a_moved_library_folder_keeps_its_picks(kicks):
    first = kicks.build()
    was = [dict(e, src="/old" + e["src"]) for e in first]
    assert change(first, kicks.build(was, moves={e["src"]: e["src"][4:] for e in was})) == (set(), set())


def loops(monkeypatch, tempos, was, new_folders, bands=None, most=120):
    """old_folders over loops of these tempos: {folder: the loops in it}. was: {folder: its loops in the last build}."""
    rec = [dict(path=f"/l/{i}.wav", row=i, band=(bands or {}).get(i, "full"), bpm=t) for i, t in enumerate(tempos)]
    monkeypatch.setattr(settle, "_previous_folders", lambda c: {f"/l/{i}.wav": (f, "full") for f, some in was.items() for i in some})
    b = SimpleNamespace(rec=rec, category="DRUMLOOPS", ceil=most, emb_n=np.eye(len(rec), dtype=np.float32),
                        clusters=[dict(name=f, idxs=list(some), _pick=list(some)) for f, some in new_folders.items()])
    settle.old_folders(b)
    assert b.allocs == [len(c["_pick"]) for c in b.clusters]
    return {c["name"]: c["_pick"] for c in b.clusters}


def test_picks_go_back_to_their_folders_and_new_ones_join_them(monkeypatch):
    got = loops(monkeypatch, [100, 101, 102, 171, 172, 173, 100], {"100-105bpm-dry": [0, 1, 2], "170-175bpm-hard": [3, 4, 5]},
                {"100-105bpm-wet": [0, 1, 6], "x": [2, 3], "170-175bpm-soft": [4, 5]})
    assert got == {"100-105bpm-dry": [0, 1, 2, 6], "170-175bpm-hard": [3, 4, 5]}


def test_a_loop_no_old_folder_can_take_gets_its_own(monkeypatch):
    was = {"165-170bpm-dry": [0, 1, 2]}
    assert loops(monkeypatch, [165, 166, 167, 164.2], was, {"165-170bpm-x": [0, 1, 2], "160-165bpm-y": [3]}) \
        == {"165-170bpm-dry": [0, 1, 2], "160-165bpm-y": [3]}                    # (verify holds a folder to its name's tempo)
    assert loops(monkeypatch, [165, 166, 167, 168], was, {"165-170bpm-dry": [0, 1, 2, 3]}, most=3) \
        == {"165-170bpm-dry": [0, 1, 2], "165-170bpm-dry-2": [3]}                # full
    assert loops(monkeypatch, [165, 166, 167], was, {"x": [0, 1], "tops": [2]}, bands={2: "tops"}) \
        == {"165-170bpm-dry": [0, 1], "tops": [2]}                               # another band now


def test_a_folder_name_too_long_for_a_new_limit_is_shortened(monkeypatch):
    """A device added can lower FAMILY_NAME_MAX, and verify holds every folder to it."""
    monkeypatch.setattr(settle, "FAMILY_NAME_MAX", 16)
    got = loops(monkeypatch, [165, 166, 170, 171], {"165-170bpm-rolling-dark": [0, 1], "short": [2, 3]}, {"x": [0, 1], "y": [2, 3]})
    assert got == {"165-170bpm": [0, 1], "short": [2, 3]}


def test_a_copy_that_came_back_corrects_the_why_log(monkeypatch):
    """An old pick lost its place to a new edition of it, and another file was left out as that one's copy."""
    rec = [dict(id=10 + i, path=f"/l/{i}.wav", row=i, clip=0, incumbent=i == 0) for i in range(4)]
    monkeypatch.setattr(settle, "_copies_within", lambda *a, **k: [(0, 1)])
    b = SimpleNamespace(rec=rec, category="KICKS", cfg=dict(kind="oneshot"), budget=2, ceil=120, prev_srcs={"/l/0.wav", "/l/9.wav"}, slow=(), note_ids={},
                        emb_n=np.eye(4), why={"copy": {12: 11}, "over_budget": {10: None}}, stats={"copy": 1}, log=lambda m: None,
                        clusters=[dict(idxs=[0, 1, 3], _pick=[1, 3])])
    settle.put_back(b)
    assert sorted(b.clusters[0]["_pick"]) == [0, 3] and b.why == {"copy": {}, "over_budget": {}} and b.stats == {"copy": 0}


def test_a_pick_stays_over_a_better_copy_and_one_you_like_stays_beside_a_keep(monkeypatch):
    monkeypatch.setattr(copies, "_copy_measure", lambda p: (9.0 if "long" in p else 1.0, 16))
    pick, long = dict(id=1, path="/l/a.wav", incumbent=True), dict(id=2, path="/l/long.wav")
    assert copies._copy_keepers([0, 1], [pick, long]) == {0}
    assert copies._copy_keepers([0, 1], [dict(pick, incumbent=False), long]) == {1}
    assert copies._copy_keepers([0, 1], [pick, dict(long, level="good", heard=True)]) == {0}         # (a 3 asks for no place)
    assert copies._copy_keepers([0, 1], [pick, dict(long, pin=True)]) == {1}
    assert copies._copy_keepers([0, 1], [dict(pick, level="good", heard=True), dict(long, pin=True)]) == {0, 1}


def test_only_what_you_rated_since_the_last_build_is_news(monkeypatch, tmp_path):
    from fourier.packs import ratings
    rated = lambda v, day: dict(verdict=v, category="KICKS", rated_at=f"2026-01-{day}T10:00:00+00:00")       # noqa: E731
    store = str(tmp_path / "ratings.json")
    ratings.save_store({"ratings": {"/l/old.wav": rated("fine", "01"), "/l/new.wav": rated("good", "03"), "/l/low.wav": rated("fine", "03"),
                                    "/l/kind.wav": rated("misfiled", "03")},
                        "taught": {"/l/taught.wav": dict(stars=2, category="KICKS", rated_at="2026-01-03T10:00:00+00:00")}}, store)
    doc = {"generated": "2026-01-04T00:00:00Z", "categories": {"KICKS": {"began": "2026-01-02T00:00:00Z", "entries": []}}}
    monkeypatch.setitem(sticky._PREV_FAMS, "doc", doc)
    low = reach._low_since("KICKS", store)
    assert [low(f"/l/{n}.wav") for n in ("old", "new", "low", "kind", "taught")] == [None, None, True, None, True]
    assert reach._low_since("SNARES", store) is None             # (no start of its own: the build's end)
    monkeypatch.setitem(sticky._PREV_FAMS, "doc", None)
    assert reach._low_since("KICKS", store) is None


def test_an_answer_the_last_build_didnt_know_is_news_whenever_you_gave_it(monkeypatch, tmp_path):
    """The answer log numbers its lines, and one can come in after a build with an earlier time on it."""
    from fourier.packs import ratings
    fine = lambda n, day: dict(verdict="fine", category="KICKS", n=n, rated_at=f"2026-01-{day}T10:00:00+00:00")       # noqa: E731
    store = str(tmp_path / "ratings.json")
    ratings.save_store({"ratings": {"/l/known.wav": fine(7, "03"), "/l/late.wav": fine(8, "01")}}, store)
    doc = {"categories": {"KICKS": {"began": "2026-01-02T00:00:00Z", "knew": 7, "entries": []}}}
    monkeypatch.setitem(sticky._PREV_FAMS, "doc", doc)
    low = reach._low_since("KICKS", store)
    assert low("/l/late.wav") and not low("/l/known.wav") and reach._knows(store) == 8
    ratings.save_store({"ratings": {"/l/a.wav": {k: v for k, v in fine(0, "03").items() if k != "n"}}}, store)
    assert reach._low_since("KICKS", store)("/l/a.wav") and reach._knows(store) is None         # (a store without a log: by its time)


def test_a_2_since_the_last_build_has_to_win_its_place_again():
    assert notes._stays(dict(incumbent=True, lean=-1)) and not notes._stays(dict(incumbent=True, lean=-1, low=True)) and not notes._stays(dict(level="good"))


def test_a_share_rule_touches_an_old_pick_only_in_a_sweep(monkeypatch):
    from fourier.packs.curate import gate, listen
    rec = [dict(id=i, path=f"/l/{i}.wav", incumbent=i < 2, low=i == 1) for i in range(4)]

    def left(rule):
        g = SimpleNamespace(category="SYNTH", rec=list(rec), stats={}, why={})
        listen._leave_out(g, {i: (rule, None) for i in range(3)})
        capped = gate._Gate.gone(g, rec, rec[3:], rule)
        assert capped == g.rec if rule in sticky.SHARES else len(capped) == 3
        return [d["id"] for d in g.rec]
    assert left("static") == [0, 1, 3] and left("sounds_like") == [3]      # (one rated 2 since stays in the pool: nothing may replace it)
    monkeypatch.setenv("FOURIER_SWEEP", "SYNTH:static, PADS:less_sure")
    assert left("static") == [3] and left("less_sure") == [0, 1, 3]
    for wrong in ("SYNHT:static", "SYNTH:sounds_like", "SYNTH"):
        monkeypatch.setenv("FOURIER_SWEEP", wrong)
        with pytest.raises(ValueError, match="FOURIER_SWEEP"):
            sticky._swept("SYNTH")


def test_a_repicked_category_is_refoldered(kicks, monkeypatch):
    first = kicks.build()
    monkeypatch.setattr(sticky, "_liked", lambda: set())
    monkeypatch.setenv("FOURIER_REPICK", "KICKS")
    assert Counter(folders(kicks.build([dict(e, family="old") for e in first])).values())["old"] == 0


def test_a_pick_you_like_is_never_the_copy_the_note_or_the_take_that_goes():
    """Beside a new Keep it repeats, a pick you rated 3 stays: in the pool, on its C and as a round robin."""
    v = np.ones((2, 4), dtype=np.float32) / 2
    three = dict(id=1, row=0, path="/l/Zorbl C2.wav", qual=0.5, incumbent=True, level="good")
    keep = dict(id=2, row=1, path="/l/Zorbl D2.wav", qual=0.5, pin=True)
    assert len(copies._prune_near_dups([three, keep], v, 0.9)[0]) == 2
    assert [d["id"] for d in copies._prune_near_dups([dict(three, level=None), keep], v, 0.9)[0]] == [2]
    takes = [dict(three, path="/l/Zorbl C2 rr1.wav"), dict(keep, path="/l/Zorbl C2 rr2.wav")]
    assert notes._one_per_round_robin([[0, 1]], takes) == ([[0, 1]], 0)
    assert notes._one_per_round_robin([[0, 1]], [dict(takes[0], level=None), takes[1]])[1] == 1


def test_a_pick_you_like_is_no_twin_of_a_keep(monkeypatch):
    from fourier.packs.curate import gate
    g = gate._Gate(*[None] * 5, "SNARES", *[None] * 10)
    g.pins, g.stats, g.seen_hash, g.seen_ck, g.fm, g.unpicked = {"/l/b/Zorbl.wav": "SNARES"}, dict(twins=0), gate._Seen(), set(), set(), []
    row = lambda i, d: SimpleNamespace(id=i, path=f"/l/{d}/Zorbl.wav", rel_path=f"Acme/P/{d}/Zorbl.wav", filename="Zorbl.wav", file_hash=f"h{i}", duration_s=1.0)       # noqa: E731
    monkeypatch.setattr(gate, "_not_to_pick", lambda g, r: False)
    g.liked_here = {"/l/a/Zorbl.wav"}
    assert [gate._copy_of_seen(g, row(i, d), "P") for i, d in enumerate("bac")] == [False, False, True]


def _across(monkeypatch, sitting, liked=()):
    """The previous build's picks, {category: sources}, for the passes across categories."""
    monkeypatch.setitem(sticky._PREV_FAMS, "doc", {"categories": {c: {"entries": [dict(family="f", src=s) for s in some]} for c, some in sitting.items()}})
    monkeypatch.setitem(sticky._PREV_FAMS, "moves", {})
    monkeypatch.setattr("fourier.packs.ratings.keepers", lambda *a: set(liked))


@pytest.mark.acceptance("A41")
def test_nothing_new_in_one_category_takes_a_pick_out_of_another(monkeypatch):
    from fourier.packs.curate import parallel
    _across(monkeypatch, {"PERC": ["/l/old.wav"], "SNARES": ["/l/two.wav"]}, liked=["/l/new.wav"])
    monkeypatch.setattr(copies, "_copy_vectors", lambda s: {})
    monkeypatch.setattr(copies, "_cross_copy_pairs", lambda m, v: [(0, 1)])
    made = lambda new="a", old="b": [("KICKS", {}, [dict(src="/l/new.wav", out_md5=new)]), ("PERC", {}, [dict(src="/l/old.wav", out_md5=old)])]     # noqa: E731
    assert copies._cross_copies(made())[0] == {"KICKS": {"/l/new.wav": ("PERC", "/l/old.wav")}}       # (even one you rated 3)
    pins = {"/l/new.wav": "KICKS"}
    assert copies._cross_copies(made(), pins=pins)[0] == {}                                          # both stay
    assert copies._cross_copies(made("a", "a"), pins=pins)[0] == {"PERC": {"/l/old.wav": ("KICKS", "/l/new.wav")}}     # one sound, which you want in KICKS
    monkeypatch.setattr("fourier.packs.ratings.keepers", lambda *a: {"/l/old.wav"})                  # (the pick is one you rated 3)
    assert copies._cross_copies(made(), pins=pins)[0] == {} and copies._cross_copies(made())[0] == {"KICKS": {"/l/new.wav": ("PERC", "/l/old.wav")}}
    # one file that two categories want
    assert parallel._dup_winner("/l/two.wav", ["KICKS", "SNARES"]) == "SNARES" and parallel._dup_winner("/l/x.wav", ["KICKS", "SNARES"]) == "KICKS"
    assert parallel._dup_winner("/l/two.wav", ["KICKS", "SNARES"], {"/l/two.wav": "KICKS"}) == "KICKS"


def test_a_4_whose_bands_folders_are_full_takes_a_place_there(monkeypatch):
    """Twelve folders is the most verify allows, so its band can't open another: an unrated pick of the band goes."""
    from fourier.packs.limits import FOLDER_MAX
    rec, was = [], {}
    for f in range(FOLDER_MAX):
        for _ in range(4 if f == 0 else 2):
            was[f"/l/{len(rec):02}.wav"] = (f"folder-{f}", f"band{f}")
            rec.append(dict(id=len(rec), row=len(rec), path=f"/l/{len(rec):02}.wav", band=f"band{f}", clip=0, incumbent=True))
    rec[0]["level"] = "good"
    keep, lost = len(rec), len(rec) - 1                         # (the steps before gave the Keep the last pick's place)
    rec.append(dict(id=keep, row=keep, path="/l/keep.wav", band="band0", clip=0, pin=True))
    monkeypatch.setattr(settle, "_previous_folders", lambda c: was)
    monkeypatch.setattr(settle, "_copies_within", lambda *a, **k: [])
    b = SimpleNamespace(rec=rec, category="FX", cfg=dict(kind="oneshot"), budget=lost + 1, ceil=4, prev_srcs=set(was), slow=(), note_ids={}, why={}, stats={},
                        emb_n=np.eye(len(rec), dtype=np.float32), log=lambda m: None, clusters=[dict(name="x", idxs=list(range(len(rec))), _pick=[*range(lost), keep])])
    settle.put_back(b)
    settle.old_folders(b)
    got = {c["name"]: c["_pick"] for c in b.clusters}
    assert len(got) == FOLDER_MAX and sorted(got["folder-0"]) == [0, 2, 3, keep] and lost in got[f"folder-{FOLDER_MAX - 1}"]


@pytest.mark.parametrize("why", ["quiet", "elsewhere"])
def test_a_2_comes_back_when_a_later_step_would_drop_what_replaced_it(monkeypatch, tmp_path, why):
    import soundfile as sf
    paths = [str(tmp_path / f"{n}.wav") for n in ("low", "new", "stays", "other")]
    rng = np.random.default_rng(0)
    for p in paths:
        sf.write(p, rng.normal(0, 0.1, 22050), 22050)
    y = rng.normal(0, 0.003, 22050)
    y[[0, -1]] = 0.9                                            # (two clicks and hiss)
    if why == "quiet":
        sf.write(paths[1], y, 22050)
    rec = [dict(id=i, row=i, path=p, clip=0, incumbent=i != 1, low=i == 0) for i, p in enumerate(paths[:3])]
    _across(monkeypatch, {"KICKS": [paths[0], paths[2]], "PERC": [paths[3]]})
    monkeypatch.setattr(settle, "_copy_vectors", lambda srcs: {p: (9, np.eye(4)[1]) for p in srcs})
    monkeypatch.setattr(settle, "_same_recording", lambda a, b: why == "elsewhere" and {a, b} == {paths[1], paths[3]})
    monkeypatch.setattr(settle, "_copies_within", lambda *a, **k: [])

    said: list = []

    def picks():
        b = SimpleNamespace(rec=rec, category="KICKS", cfg=dict(kind="oneshot"), budget=2, ceil=120, loudness=True, prev_srcs={paths[0], paths[2]}, slow=(), note_ids={},
                            why={}, stats={}, emb_n=np.eye(4), log=said.append, clusters=[dict(idxs=[0, 1, 2], _pick=[1, 2])])
        settle.put_back(b)
        return sorted(b.clusters[0]["_pick"])
    assert picks() == [0, 2]
    sf.write(paths[1], rng.normal(0, 0.1, 22050), 22050)
    monkeypatch.setattr(settle, "_same_recording", lambda a, b: False)
    assert picks() == [1, 2] and not any("can't be read" in m for m in said)       # (one that ships takes the place)
    with open(paths[1], "w") as f:
        f.write("no audio")
    assert picks() == [1, 2] and any(paths[1] in m and "can't be read" in m for m in said)
