"""The ratings as builds read them, and the scorecard."""
import json
import os

from fourier.packs.ratings import format_scorecard, pinned, misfiled_map, scorecard
from helpers import move_targets, save_store


def _master(root, stamp, entries):
    """entries: {cat: [(family, filename, src)]}"""
    cats = {c: {"entries": [{"family": f, "out": f"{f}/{n}", "src": s} for f, n, s in es]}
            for c, es in entries.items()}
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "manifest.json"), "w") as fh:
        json.dump({"generated": stamp, "categories": cats}, fh)
    return str(root)


ENTRIES = {"KICKS": [("808-sub", "BD 808.wav", "/lib/SampleLibrary/A/BD 808.wav")],
           "SNARES": [("crack", "SD 1.wav", "/lib/SampleLibrary/A/SD 1.wav")]}


def test_scorecard_counts_back_lost_and_rate(tmp_path):
    store = str(tmp_path / "ratings.json")
    entries1 = dict(ENTRIES, HATS=[("tick", "HH 1.wav", "/lib/SampleLibrary/A/HH 1.wav")])
    m1 = _master(tmp_path / "m1", "t1", entries1)
    save_store({"ratings": {es[0][2]: dict(stars=v, category=c, rated_in="t1") for (c, es), v in zip(entries1.items(), (4, 1, 4))}}, store)

    # rebuild keeps the dropped snare, loses the kept hat
    m2 = _master(tmp_path / "m2", "t2", ENTRIES)
    sc = scorecard(m2, store)
    assert sc["categories"]["KICKS"]["liked"] == 1.0
    assert sc["categories"]["SNARES"]["ones_back"] == 1
    assert sc["categories"]["HATS"]["fours_lost"] == 1
    assert sc["totals"]["rated"] == 2
    # a drop rated in the master being scored is not "back"
    assert scorecard(m1, store)["categories"]["SNARES"]["ones_back"] == 0
    assert any(line.startswith("TOTAL") for line in format_scorecard(sc))


BD_SRC = "/lib/SampleLibrary/A/BD 808.wav"


def test_pinned_and_the_misfiled(tmp_path):
    store = str(tmp_path / "ratings.json")
    a, b, c = (f"/lib/SampleLibrary/A/{n}.wav" for n in "abc")
    save_store({"ratings": {a: dict(stars=4, category="KICKS"), b: dict(stars=1, category="SNARES"),
                            c: dict(misfiled=True, category="KICKS", target="PERC")}}, store)
    assert pinned(store) == {a: "KICKS", c: "PERC"} and misfiled_map(store) == {c: "KICKS"} and move_targets(store) == {c: "PERC"}
    assert pinned(str(tmp_path / "missing.json")) == {}


def test_renamed_categories_map_on_load(tmp_path):
    import json
    from fourier.packs.ratings import pinned, load_store
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"version": 1, "ratings": {
        "/a.wav": {"category": "BELLS", "stars": 4, "out": "BELLS/x/a.wav"},
        "/b.wav": {"category": "ORCHESTRAL", "misfiled": True}}}))
    assert pinned(str(p)) == {"/a.wav": "ACOUSTIC"}
    st = load_store(str(p))
    assert st["ratings"]["/b.wav"]["category"] == "ACOUSTIC"
    assert st["ratings"]["/a.wav"]["out"] == "ACOUSTIC/x/a.wav"
