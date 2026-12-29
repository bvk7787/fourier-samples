"""Regressions: ratings harvest / write-back / scorecard / pin + misfile consumption.

Each test reproduces a defect the code must not bring back."""
import json
import os

import numpy as np
import pytest

from fourier.packs.ratings import (
    LIVE_USER_XMP, _render_xmp, apply_tags, harvest, load_store, save_store, scorecard,
)
from fourier.packs.review import REVIEW_DIR, REVIEW_INDEX


@pytest.fixture(autouse=True)
def _clap_model_present(monkeypatch):
    """The builds here stand in for curation, so they need no CLAP model (a build without one
    stops before curating)."""
    monkeypatch.setattr("fourier.cli.enrich.clap_model_missing", lambda: False, raising=False)


QUIET = lambda *_: None  # noqa: E731

SD_SRC = "/lib/SampleLibrary/V/P/SD 1.wav"
SD_OUT = "crack/SD 1.wav"
QNAME = "SNARES - crack - SD 1.wav"


def _write_manifest(root, stamp, entries):
    """entries: {cat: [(family, filename, src)]}"""
    os.makedirs(root, exist_ok=True)
    cats = {c: {"entries": [{"family": f, "out": f"{f}/{n}", "src": s} for f, n, s in es]}
            for c, es in entries.items()}
    with open(os.path.join(root, "manifest.json"), "w") as fh:
        json.dump({"fourier_manifest": 2, "generated": stamp, "categories": cats}, fh)
    return str(root)


def _sidecar(folder, items):
    info = os.path.join(folder, "Ableton Folder Info")
    os.makedirs(info, exist_ok=True)
    p = os.path.join(info, LIVE_USER_XMP)
    with open(p, "w") as fh:
        fh.write(_render_xmp(items, "Live"))
    return p


def _queue(root, qid, items):
    q = os.path.join(root, REVIEW_DIR)
    os.makedirs(q, exist_ok=True)
    with open(os.path.join(q, REVIEW_INDEX), "w") as fh:
        json.dump({"id": qid, "items": items}, fh)
    return q


SD_QITEM = {QNAME: {"src": SD_SRC, "category": "SNARES", "family": "crack",
                    "out": SD_OUT, "bucket": "random"}}


# ---------------------------------------------------------------------------
# Guards against: an unreadable sidecar is treated as "everything untagged" -> ratings cleared
# ---------------------------------------------------------------------------
def test_unreadable_sidecar_does_not_clear_ratings(tmp_path):
    store = str(tmp_path / "ratings.json")
    m = _write_manifest(tmp_path / "m", "t1", {"SNARES": [("crack", "SD 1.wav", SD_SRC)]})
    p = _sidecar(os.path.join(m, "SNARES", "crack"), {"SD 1.wav": ["Fourier|Keep"]})
    harvest(m, store, log=QUIET)
    assert load_store(store)["ratings"][SD_SRC]["verdict"] == "keep"
    # Live (or a sync client) leaves the sidecar truncated / mid-write
    with open(p) as fh:
        txt = fh.read()
    with open(p, "w") as fh:
        fh.write(txt[: len(txt) // 2])
    s = harvest(m, store, log=QUIET)
    assert s["untagged"] == 0
    assert load_store(store)["ratings"].get(SD_SRC, {}).get("verdict") == "keep"


# ---------------------------------------------------------------------------
# Guards against: a stale review-queue tag overrides a newer, conflicting master tag
# ---------------------------------------------------------------------------
def test_new_master_drop_not_overridden_by_stale_queue_keep(tmp_path):
    store = str(tmp_path / "ratings.json")
    m = _write_manifest(tmp_path / "m", "t1", {"SNARES": [("crack", "SD 1.wav", SD_SRC)]})
    q = _queue(m, "review-1", SD_QITEM)
    _sidecar(q, {QNAME: ["Fourier|Keep"]})          # rated Keep in the queue
    harvest(m, store, log=QUIET)
    apply_tags(m, store, log=QUIET)                  # write-back puts Keep on the master copy
    assert load_store(store)["ratings"][SD_SRC]["verdict"] == "keep"
    # later, browsing the master, the owner changes their mind: Drop (queue copy untouched)
    _sidecar(os.path.join(m, "SNARES", "crack"), {"SD 1.wav": ["Fourier|Drop"]})
    harvest(m, store, log=QUIET)
    # the new Drop must not be silently replaced by the old queue Keep (and pinned)
    assert load_store(store)["ratings"][SD_SRC]["verdict"] == "drop"


# ---------------------------------------------------------------------------
# Guards against: scorecard counts a Drop rated in the current master's review queue as "back"
# ---------------------------------------------------------------------------
def test_scorecard_review_drop_on_current_master_is_not_back(tmp_path):
    store = str(tmp_path / "ratings.json")
    m = _write_manifest(tmp_path / "m", "t1", {"SNARES": [("crack", "SD 1.wav", SD_SRC)]})
    q = _queue(m, "review-1", SD_QITEM)
    _sidecar(q, {QNAME: ["Fourier|Drop"]})
    harvest(m, store, log=QUIET)
    sc = scorecard(m, store)                 # no rebuild happened
    assert sc["categories"]["SNARES"]["drop"] == 1
    assert sc["categories"]["SNARES"]["drops_back"] == 0


# ---------------------------------------------------------------------------
# Guards against: harvesting a rebuilt master re-stamps written-back Drops -> "back" vanishes
# ---------------------------------------------------------------------------
def test_scorecard_drop_brought_back_stays_back_after_harvest(tmp_path):
    store = str(tmp_path / "ratings.json")
    ent = {"SNARES": [("crack", "SD 1.wav", SD_SRC)]}
    m1 = _write_manifest(tmp_path / "m1", "t1", ent)
    _sidecar(os.path.join(m1, "SNARES", "crack"), {"SD 1.wav": ["Fourier|Drop"]})
    harvest(m1, store, log=QUIET)
    # rebuild keeps the dropped snare; post-build write-back re-tags it Drop
    m2 = _write_manifest(tmp_path / "m2", "t2", ent)
    apply_tags(m2, store, log=QUIET)
    assert scorecard(m2, store)["categories"]["SNARES"]["drops_back"] == 1
    # `fourier review score` / the next build harvests the live master (m2) first
    harvest(m2, store, log=QUIET)
    assert scorecard(m2, store)["categories"]["SNARES"]["drops_back"] == 1


# ---------------------------------------------------------------------------
# _select_records harness (synthetic rows, no DB)
# ---------------------------------------------------------------------------
class _Row:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __getattr__(self, name):          # every other column: NULL
        return None


def _run_select(tmp_path, monkeypatch, rows, store_data, category="KICKS"):
    import fourier.db.session as dbs
    from fourier.packs.curate import gate

    store = str(tmp_path / "ratings.json")
    s = load_store(store)
    for k, v in store_data.items():
        s[k].update(v)
    save_store(s, store)
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path))          # the store: <home>/ratings.json

    class _S:
        def execute(self, *_a, **_k):
            return []

    class _CM:
        def __enter__(self):
            return _S()

        def __exit__(self, *a):
            return False
    monkeypatch.setattr(dbs, "session_scope", lambda: _CM())
    monkeypatch.setattr(dbs, "db_exists", lambda: False)
    rng = np.random.default_rng(0)
    E = rng.normal(size=(len(rows), 16)).astype("float32")
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    id2row = {r.id: i for i, r in enumerate(rows)}
    cfg = {"noise": r"^\b$", "kind": "oneshot", "loop_guard": False, "no_vendor_cap": True,
           "near_dup_cos": 1.0}
    rec, _fm, _st = gate._select_records(rows, cfg, E, id2row, homes=None, support=None,
                                           category=category)
    return [d["path"] for d in rec]


# ---------------------------------------------------------------------------
# Guards against: an auto-misfile call on an UNRATED sibling evicts a human Keep
# ---------------------------------------------------------------------------
def test_auto_misfile_on_sibling_does_not_evict_human_keep(tmp_path, monkeypatch):
    base = "/lib/SampleLibrary/V/Toy Piano/"
    a = base + "Toy Piano A#3 v1.wav"           # rated Keep in KICKS by the human
    b = base + "Toy Piano D#4 v2.wav"           # its sibling, flagged by the detector only
    rows = [_Row(id=1, path=a, filename=os.path.basename(a), rel_path="V/Toy Piano/x"),
            _Row(id=2, path=b, filename=os.path.basename(b), rel_path="V/Toy Piano/y")]
    got = _run_select(tmp_path, monkeypatch, rows, {
        "ratings": {a: {"verdict": "keep", "category": "KICKS"}},
        "auto_misfiled": {b: {"category": "KICKS", "other": "PERC", "margin": 0.5}}})
    assert b not in got           # the detector call itself is honored
    assert a in got               # ...but a human Keep always wins over a detector call


# ---------------------------------------------------------------------------
# Guards against: a pinned Keep is lost when an earlier, unpinned byte-identical twin wins dedup
# ---------------------------------------------------------------------------
def test_pinned_keep_survives_hash_twin_dedup(tmp_path, monkeypatch):
    twin = "/lib/SampleLibrary/V/PackA/Kick Big.wav"
    kept = "/lib/SampleLibrary/W/PackB/Kick Big Copy.wav"   # the file rated Keep
    rows = [_Row(id=1, path=twin, filename="Kick Big.wav", rel_path="V/PackA/Kick Big.wav",
                 file_hash="h1", duration_s=0.5),
            _Row(id=2, path=kept, filename="Kick Big Copy.wav",
                 rel_path="W/PackB/Kick Big Copy.wav", file_hash="h1", duration_s=0.5)]
    got = _run_select(tmp_path, monkeypatch, rows,
                      {"ratings": {kept: {"verdict": "keep", "category": "KICKS"}}})
    assert kept in got


# ---------------------------------------------------------------------------
# Guards against: build --out harvests a DIFFERENT master than the one it replaces
# ---------------------------------------------------------------------------
def test_build_taxonomy_harvests_the_master_it_replaces(tmp_path, monkeypatch):
    from click.testing import CliRunner
    import shutil
    from fourier import cli
    from fourier.packs import curate

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("FOURIER_CURATED_DIR", raising=False)
    store = str(tmp_path / "fhome" / "ratings.json")
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "fhome"))   # the store: <home>/ratings.json
    out = _write_manifest(tmp_path / "master", "t1",
                          {"KICKS": [("808", "BD.wav", "/lib/SampleLibrary/V/P/BD.wav")]})
    _sidecar(os.path.join(out, "KICKS", "808"), {"BD.wav": ["Fourier|Keep"]})

    def fake_build(session, cat, out_dir, **kw):   # a rebuild replaces the category folder
        shutil.rmtree(os.path.join(out_dir, cat), ignore_errors=True)
        _write_manifest(out_dir, "t2", {"KICKS": [("808", "BD.wav", "/lib/SampleLibrary/V/P/BD.wav")]})
    monkeypatch.setattr(curate, "build_taxonomy", fake_build)
    from fourier.cli import enrich
    monkeypatch.setattr(enrich, "clap_model_missing", lambda: False)    # curation is a stand-in
    r = CliRunner().invoke(cli.main, ["--db", str(tmp_path / "lib.db"), "build",
                                      "KICKS", "--no-scan", "--out", out])
    assert r.exit_code == 0, r.output
    assert load_store(store)["ratings"].get("/lib/SampleLibrary/V/P/BD.wav", {}).get("verdict") == "keep"


def test_drop_excludes_the_file_everywhere_and_only_that_file(tmp_path, monkeypatch):
    """A Drop keeps the file out of every category (not only out of the measurements);
    unrated files and Keeps are unaffected."""
    rows = [_Row(id=1, path="/l/P/Kick A.wav", filename="Kick A.wav", rel_path="P/Kick A.wav"),
            _Row(id=2, path="/l/P/Kick B.wav", filename="Kick B.wav", rel_path="P/Kick B.wav"),
            _Row(id=3, path="/l/P/Kick C.wav", filename="Kick C.wav", rel_path="P/Kick C.wav")]
    store = {"ratings": {
        "/l/P/Kick A.wav": dict(verdict="drop", category="SNARES"),   # dropped while in SNARES
        "/l/P/Kick C.wav": dict(verdict="keep", category="KICKS")}}
    got = _run_select(tmp_path, monkeypatch, rows, store, category="KICKS")
    assert "/l/P/Kick A.wav" not in got
    assert {"/l/P/Kick B.wav", "/l/P/Kick C.wav"} <= set(got)


# ---------------------------------------------------------------------------
# Guards against: the pitch cache, the audio cache, the archived builds and the scorecards
# sat beside the ratings store (dirname(ratings.default_store())), so a ratings file kept
# elsewhere ($FOURIER_RATINGS) moved them all out of the home
# ---------------------------------------------------------------------------
def test_the_homes_places_follow_fourier_home_alone(tmp_path, monkeypatch):
    from pathlib import Path

    from fourier.packs import audiocache, builddiff, ratings
    from fourier.packs.curate import notes
    home = tmp_path / "home"
    monkeypatch.setenv("FOURIER_HOME", str(home))
    monkeypatch.setenv("FOURIER_RATINGS", str(tmp_path / "elsewhere" / "ratings.json"))
    assert builddiff.builds_dir() == home / "builds"
    assert audiocache.cache_dir() == home / "cache" / "audio"
    assert notes._pitch_cache_dir() == home / "cache" / "pitch"
    assert Path(ratings.default_scorecards()) == home / "scorecards"
    assert Path(ratings.default_store()) == home / "ratings.json"


# ---------------------------------------------------------------------------
# Guards against: a build replaced the master's Live sidecars with ones holding only the
# ratings, so the user's own keywords and colors were lost
# ---------------------------------------------------------------------------
ZA, ZB, ZC = (f"/lib/Acme/{n}.wav" for n in ("za", "zb", "zc"))


def _with_files(root, stamp, entries):
    """_write_manifest, and each entry's file."""
    m = _write_manifest(root, stamp, entries)
    for cat, es in entries.items():
        for f, n, _s in es:
            os.makedirs(os.path.join(m, cat, f), exist_ok=True)
            with open(os.path.join(m, cat, f, n), "wb") as fh:
                fh.write(n.encode())
    return m


def test_a_whole_builds_swap_keeps_the_users_own_live_tags(tmp_path, monkeypatch):
    """Each file keeps its own keywords and colors, at its new path when the build moved or
    renamed it; one the build left out takes them with it."""
    from fourier.cli.build import _Build, _swap_next
    from fourier.packs.ratings import read_folder_items
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    m = _with_files(tmp_path / "master", "t1", {"KICKS": [
        ("fam", "za.wav", ZA), ("fam", "zb.wav", ZB), ("fam", "zc.wav", ZC)]})
    _sidecar(os.path.join(m, "KICKS", "fam"), {
        "za.wav": ["Fourier|Keep", "Zorbl|Qzvish"],
        "zb.wav": {"keywords": ["Zorbl|Dark"], "colors": ["3"]},
        "zc.wav": ["Zorbl|Gone"]})
    nxt = _with_files(tmp_path / "master.next", "t2", {"KICKS": [
        ("fam", "za.wav", ZA), ("fam-2", "zb 2.wav", ZB)]})     # zb moved and renamed; zc out
    b = _Build(None, m, ["KICKS"], False, 1, False)
    b.build_dir = nxt
    _swap_next(b)
    got = read_folder_items(m)
    assert sorted(got[os.path.join("KICKS", "fam", "za.wav")]["keywords"]) == [
        "Fourier|Keep", "Zorbl|Qzvish"]
    assert got[os.path.join("KICKS", "fam-2", "zb 2.wav")] == {"keywords": ["Zorbl|Dark"],
                                                                "colors": ["3"]}
    assert set(got) == {os.path.join("KICKS", "fam", "za.wav"),
                        os.path.join("KICKS", "fam-2", "zb 2.wav")}


def test_a_sidecar_fourier_cant_rewrite_is_kept_whole(tmp_path, monkeypatch):
    from fourier.cli.build import _Build, _swap_next
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    m = _with_files(tmp_path / "master", "t1", {"KICKS": [("fam", "za.wav", ZA)]})
    p = _sidecar(os.path.join(m, "KICKS", "fam"), {"za.wav": ["Zorbl|Qzvish"]})
    with open(p) as fh:
        text = fh.read().replace("</ablFR:filePath>", "</ablFR:filePath><ablFR:qzv>1</ablFR:qzv>")
    with open(p, "w") as fh:
        fh.write(text)                                  # a field Fourier doesn't read
    nxt = _with_files(tmp_path / "master.next", "t2", {"KICKS": [("fam", "za.wav", ZA)]})
    b = _Build(None, m, ["KICKS"], False, 1, False)
    b.build_dir = nxt
    _swap_next(b)
    with open(p) as fh:
        assert fh.read() == text


def test_a_one_category_build_keeps_the_users_own_live_tags(tmp_path, monkeypatch):
    from click.testing import CliRunner
    import shutil
    from fourier import cli
    from fourier.packs import curate
    from helpers import read_folder_tags
    monkeypatch.setenv("HOME", str(tmp_path / "h"))
    monkeypatch.delenv("FOURIER_CURATED_DIR", raising=False)
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "fhome"))
    out = _with_files(tmp_path / "master", "t1", {"KICKS": [("fam", "za.wav", ZA)]})
    _sidecar(os.path.join(out, "KICKS", "fam"), {"za.wav": ["Fourier|Keep", "Zorbl|Qzvish"]})

    def fake_build(session, cat, out_dir, **kw):   # the category's folder made anew
        shutil.rmtree(os.path.join(out_dir, cat))
        _with_files(out_dir, "t2", {"KICKS": [("fam-2", "za.wav", ZA)]})
    monkeypatch.setattr(curate, "build_taxonomy", fake_build)
    r = CliRunner().invoke(cli.main, ["--db", str(tmp_path / "lib.db"), "build",
                                      "KICKS", "--no-scan", "--out", out])
    assert r.exit_code == 0, r.output
    assert sorted(read_folder_tags(out)[os.path.join("KICKS", "fam-2", "za.wav")]) == [
        "Fourier|Keep", "Zorbl|Qzvish"]


def _unknown_field(p):
    """Give a sidecar's first item a field Fourier doesn't read."""
    with open(p) as fh:
        text = fh.read().replace("</ablFR:filePath>", "</ablFR:filePath><ablFR:qzv>1</ablFR:qzv>", 1)
    with open(p, "w") as fh:
        fh.write(text)


def _swap(m, nxt):
    from fourier.cli.build import _Build, _swap_next
    b = _Build(None, m, ["KICKS"], False, 1, False)
    b.build_dir = nxt
    _swap_next(b)


def test_a_whole_sidecar_never_lands_on_another_file(tmp_path, monkeypatch, capsys):
    """A sidecar copied whole would tag whatever file now has its paths: one whose path holds
    another source stays out, set aside in the home, and the build names it."""
    from fourier.packs.ratings import harvest, read_folder_items
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    zx = "/lib/Qzv/za.wav"
    m = _with_files(tmp_path / "master", "t1", {"KICKS": [("fam", "za.wav", ZA)]})
    p = _sidecar(os.path.join(m, "KICKS", "fam"), {"za.wav": ["Fourier|Drop", "Zorbl|Dark"]})
    _unknown_field(p)
    old = open(p, "rb").read()
    nxt = _with_files(tmp_path / "master.next", "t2", {"KICKS": [
        ("fam", "za.wav", zx), ("fam-2", "za.wav", ZA)]})          # another file at its path
    _swap(m, nxt)
    assert os.path.join("KICKS", "fam", "za.wav") not in read_folder_items(m)
    harvest(m, log=QUIET)
    assert zx not in load_store()["ratings"]
    out = " ".join(capsys.readouterr().out.split())
    assert "Live's tags in KICKS/fam weren't carried" in out, out
    aside = [os.path.join(d, f) for d, _, fs in os.walk(tmp_path / "home" / "live-tags-kept")
             for f in fs]
    assert len(aside) == 1 and open(aside[0], "rb").read() == old


def test_two_files_made_one_keep_the_tags_of_both(tmp_path, monkeypatch):
    """Their keywords together, and the first one's colors (a swap then writes the stored
    colors, which are both's)."""
    from fourier.packs.ratings import live_tags, read_folder_items, restore_live_tags
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    m = _with_files(tmp_path / "master", "t1", {"KICKS": [("fam", "za.wav", ZA)],
                                                "SNARES": [("fam", "za.wav", ZA)]})
    _sidecar(os.path.join(m, "KICKS", "fam"), {"za.wav": {"keywords": ["Zorbl|One"], "colors": ["2"]}})
    _sidecar(os.path.join(m, "SNARES", "fam"), {"za.wav": {"keywords": ["Zorbl|Two"], "colors": ["4"]}})
    nxt = _with_files(tmp_path / "master.next", "t2", {"SNARES": [("fam-2", "za.wav", ZA)]})
    restore_live_tags(live_tags(m), nxt, log=QUIET)
    assert read_folder_items(nxt)[os.path.join("SNARES", "fam-2", "za.wav")] == {
        "keywords": ["Zorbl|One", "Zorbl|Two"], "colors": ["2"]}


def test_a_folders_own_tags_stay_while_the_build_keeps_the_folder(tmp_path, monkeypatch):
    from fourier.packs.ratings import read_folder_items
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    m = _with_files(tmp_path / "master", "t1", {"KICKS": [("fam", "za.wav", ZA), ("gone", "zb.wav", ZB)]})
    _sidecar(os.path.join(m, "KICKS"), {"fam": {"keywords": ["Zorbl|Fav"], "colors": ["5"]},
                                        "gone": ["Zorbl|Old"]})
    _sidecar(m, {"KICKS": ["Zorbl|Top"]})
    nxt = _with_files(tmp_path / "master.next", "t2", {"KICKS": [("fam", "za.wav", ZA)]})
    _swap(m, nxt)
    assert read_folder_items(m) == {
        "KICKS": {"keywords": ["Zorbl|Top"], "colors": []},
        os.path.join("KICKS", "fam"): {"keywords": ["Zorbl|Fav"], "colors": ["5"]}}


def _build_kicks(tmp_path, monkeypatch, out, fake_build, cat="KICKS"):
    from click.testing import CliRunner
    from fourier import cli
    from fourier.packs import curate
    monkeypatch.setattr(curate, "build_taxonomy", fake_build)
    return CliRunner().invoke(cli.main, ["--db", str(tmp_path / "lib.db"), "build",
                                         cat, "--no-scan", "--out", out])


def _held(tmp_path):
    return sorted(p.name for p in (tmp_path / "fhome").glob("live-tags-*.json"))


def test_a_one_category_build_leaves_the_other_categories_tags_alone(tmp_path, monkeypatch):
    """Tags given in Live in another category while the build runs stay as given."""
    import shutil
    from helpers import read_folder_tags
    monkeypatch.setenv("HOME", str(tmp_path / "h"))
    monkeypatch.delenv("FOURIER_CURATED_DIR", raising=False)
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "fhome"))
    out = _with_files(tmp_path / "master", "t1", {"KICKS": [("fam", "za.wav", ZA)],
                                                  "SNARES": [("sf", "zb.wav", ZB)]})
    sp = _sidecar(os.path.join(out, "SNARES", "sf"), {"zb.wav": ["Zorbl|Old"]})

    def fake_build(session, cat, out_dir, **kw):
        _sidecar(os.path.join(out_dir, "SNARES", "sf"), {"zb.wav": ["Zorbl|New"]})    # in Live
        shutil.rmtree(os.path.join(out_dir, cat))
        _with_files(out_dir, "t2", {"KICKS": [("fam", "za.wav", ZA)],
                                    "SNARES": [("sf", "zb.wav", ZB)]})
    r = _build_kicks(tmp_path, monkeypatch, out, fake_build)
    assert r.exit_code == 0, r.output
    assert read_folder_tags(out)[os.path.join("SNARES", "sf", "zb.wav")] == ["Zorbl|New"], sp


def test_a_one_category_build_that_stopped_leaves_its_tags_for_the_next(tmp_path, monkeypatch):
    import shutil
    from helpers import read_folder_tags
    monkeypatch.setenv("HOME", str(tmp_path / "h"))
    monkeypatch.delenv("FOURIER_CURATED_DIR", raising=False)
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "fhome"))
    out = _with_files(tmp_path / "master", "t1", {"KICKS": [("fam", "za.wav", ZA)]})
    _sidecar(os.path.join(out, "KICKS", "fam"), {"za.wav": ["Zorbl|Qzvish"]})

    def stops(session, cat, out_dir, **kw):
        shutil.rmtree(os.path.join(out_dir, cat))
        raise KeyboardInterrupt
    assert _build_kicks(tmp_path, monkeypatch, out, stops).exit_code != 0
    r = _build_kicks(tmp_path, monkeypatch, out, lambda session, cat, out_dir, **kw: _with_files(
        out_dir, "t2", {"KICKS": [("fam", "za.wav", ZA)]}))
    assert r.exit_code == 0, r.output
    assert read_folder_tags(out)[os.path.join("KICKS", "fam", "za.wav")] == ["Zorbl|Qzvish"]
    assert _held(tmp_path) == []


def _single_env(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "h"))
    monkeypatch.delenv("FOURIER_CURATED_DIR", raising=False)
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "fhome"))


def _rebuilds(cat, src, fam="fam", name="za.wav"):
    import shutil

    def build(session, c, out_dir, **kw):
        shutil.rmtree(os.path.join(out_dir, c), ignore_errors=True)
        _with_files(out_dir, "t2", {cat: [(fam, name, src)]})
    return build


def _stops(session, cat, out_dir, **kw):
    import shutil
    shutil.rmtree(os.path.join(out_dir, cat))
    raise KeyboardInterrupt


def test_a_held_snapshot_adds_to_tags_given_since(tmp_path, monkeypatch):
    """A snapshot left by a build that stopped never hides what the master holds now; one
    that built nothing and left its folder as it was leaves none."""
    from fourier.packs.ratings import hold_live_tags, live_tags
    from helpers import read_folder_tags
    _single_env(tmp_path, monkeypatch)
    out = _with_files(tmp_path / "master", "t1", {"KICKS": [("fam", "za.wav", ZA)]})
    _sidecar(os.path.join(out, "KICKS", "fam"), {"za.wav": ["Zorbl|Old"]})

    def fails(session, cat, out_dir, **kw):
        raise RuntimeError("disk full")
    assert _build_kicks(tmp_path, monkeypatch, out, fails).exit_code == 1
    assert _held(tmp_path) == []
    hold_live_tags(live_tags(out, tops=["KICKS"]))                # as a stopped build left it
    _sidecar(os.path.join(out, "KICKS", "fam"), {"za.wav": ["Zorbl|Old", "Zorbl|New"]})  # in Live
    r = _build_kicks(tmp_path, monkeypatch, out, _rebuilds("KICKS", ZA))
    assert r.exit_code == 0, r.output
    assert read_folder_tags(out)[os.path.join("KICKS", "fam", "za.wav")] == ["Zorbl|Old", "Zorbl|New"]
    assert _held(tmp_path) == []


def test_a_whole_sidecar_changed_since_it_was_held_goes_back_as_the_master_has_it(
        tmp_path, monkeypatch):
    from fourier.packs.ratings import hold_live_tags, live_tags, restore_live_tags
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    m = _with_files(tmp_path / "master", "t1", {"KICKS": [("fam", "za.wav", ZA)]})
    p = _sidecar(os.path.join(m, "KICKS", "fam"), {"za.wav": ["Zorbl|Old"]})
    _unknown_field(p)
    hold_live_tags(live_tags(m, tops=["KICKS"]))
    _sidecar(os.path.join(m, "KICKS", "fam"), {"za.wav": ["Zorbl|New"]})
    _unknown_field(p)
    now = open(p, "rb").read()
    nxt = _with_files(tmp_path / "master.next", "t2", {"KICKS": [("fam", "za.wav", ZA)]})
    said = []
    restore_live_tags(live_tags(m), nxt, log=said.append)
    with open(os.path.join(nxt, "KICKS", "fam", "Ableton Folder Info", LIVE_USER_XMP), "rb") as fh:
        assert fh.read() == now
    assert said == [] and not (tmp_path / "home" / "live-tags-kept").exists()


def test_sidecars_set_aside_never_overwrite_each_other(tmp_path, monkeypatch):
    """Each gets a name of its own, saying whose it was, and the log names each."""
    import base64
    from fourier.packs.ratings import live_tags, restore_live_tags
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    m = _with_files(tmp_path / "master", "t1", {"KICKS": [("fam", "za.wav", ZA)]})
    p = _sidecar(os.path.join(m, "KICKS", "fam"), {"za.wav": ["Zorbl|Now"]})
    _unknown_field(p)
    kept = live_tags(m)
    folder, name, data, rels, _origin = kept["whole"][0]
    kept["whole"].append([folder, name, base64.b64encode(b"<held/>").decode(), rels, "held"])
    nxt = _with_files(tmp_path / "master.next", "t2", {"KICKS": [("fam", "za.wav", ZB)]})
    said = []
    restore_live_tags(kept, nxt, log=said.append)
    restore_live_tags(kept, nxt, log=said.append)            # again, within the same second
    aside = sorted(os.path.join(d, f) for d, _, fs in os.walk(tmp_path / "home" / "live-tags-kept")
                   for f in fs)
    assert len(aside) == 4 and len(said) == 4
    assert sum(a.endswith(".held.xmp") or a.endswith(".held-2.xmp") for a in aside) == 2
    for a in aside:
        assert any(a in " ".join(x.split()) for x in said), (a, said)
        assert open(a, "rb").read() in (open(p, "rb").read(), b"<held/>")


def test_a_tag_removed_in_live_after_a_build_stopped_stays_removed(tmp_path, monkeypatch):
    from helpers import read_folder_tags
    _single_env(tmp_path, monkeypatch)
    out = _with_files(tmp_path / "master", "t1", {"KICKS": [("fam", "za.wav", ZA)]})
    _sidecar(os.path.join(out, "KICKS", "fam"), {"za.wav": ["Zorbl|Keep", "Zorbl|Unwanted"]})

    def stops_early(session, cat, out_dir, **kw):
        raise KeyboardInterrupt                         # before the folder is cleared
    assert _build_kicks(tmp_path, monkeypatch, out, stops_early).exit_code != 0
    assert len(_held(tmp_path)) == 1
    _sidecar(os.path.join(out, "KICKS", "fam"), {"za.wav": ["Zorbl|Keep"]})          # in Live
    assert _build_kicks(tmp_path, monkeypatch, out, _rebuilds("KICKS", ZA)).exit_code == 0
    assert read_folder_tags(out)[os.path.join("KICKS", "fam", "za.wav")] == ["Zorbl|Keep"]


def _stops_after(layout, tags=None):
    """A build that clears KICKS, writes this much of it (and, Live, these tags), then stops."""
    import shutil

    def build(session, cat, out_dir, **kw):
        shutil.rmtree(os.path.join(out_dir, cat))
        _with_files(out_dir, "t2", layout)
        for folder, items in (tags or {}).items():
            _sidecar(os.path.join(out_dir, folder), items)
        raise KeyboardInterrupt
    return build


def test_held_tags_return_to_a_half_written_folder_entry_by_entry(tmp_path, monkeypatch):
    """The build stopped after writing some of KICKS/fam, and the user then tagged one file
    there: that file's entry is the master's, and the other file's held tags come back."""
    from fourier.packs.ratings import read_folder_items
    _single_env(tmp_path, monkeypatch)
    out = _with_files(tmp_path / "master", "t1", {"KICKS": [("fam", "za.wav", ZA), ("fam", "zb.wav", ZB)]})
    _sidecar(os.path.join(out, "KICKS", "fam"), {"za.wav": ["Zorbl|A"]})
    _sidecar(os.path.join(out, "KICKS"), {"fam": ["Zorbl|Fam"]})
    assert _build_kicks(tmp_path, monkeypatch, out, _stops_after(
        {"KICKS": [("fam", "za.wav", ZA), ("fam", "zb.wav", ZB)]})).exit_code != 0
    _sidecar(os.path.join(out, "KICKS", "fam"), {"zb.wav": ["Zorbl|B"]})            # in Live
    r = _build_kicks(tmp_path, monkeypatch, out, _rebuilds("KICKS", ZA))
    assert r.exit_code == 0, r.output
    got = read_folder_items(out)
    assert got[os.path.join("KICKS", "fam", "za.wav")]["keywords"] == ["Zorbl|A"]
    assert got[os.path.join("KICKS", "fam")]["keywords"] == ["Zorbl|Fam"]


def test_held_tags_follow_a_file_whose_old_path_is_another_files_now(tmp_path, monkeypatch):
    from fourier.packs.ratings import read_folder_items
    _single_env(tmp_path, monkeypatch)
    out = _with_files(tmp_path / "master", "t1", {"KICKS": [("fam", "za.wav", ZA)]})
    _sidecar(os.path.join(out, "KICKS", "fam"), {"za.wav": ["Zorbl|A"]})
    moved = {"KICKS": [("fam", "za.wav", ZB), ("fam2", "za.wav", ZA)]}
    assert _build_kicks(tmp_path, monkeypatch, out, _stops_after(
        moved, {os.path.join("KICKS", "fam"): {"za.wav": ["Zorbl|OnB"]}})).exit_code != 0

    def build(session, cat, out_dir, **kw):
        _with_files(out_dir, "t3", moved)
    assert _build_kicks(tmp_path, monkeypatch, out, build).exit_code == 0
    got = read_folder_items(out)
    assert got[os.path.join("KICKS", "fam2", "za.wav")]["keywords"] == ["Zorbl|A"]
    assert got[os.path.join("KICKS", "fam", "za.wav")]["keywords"] == ["Zorbl|OnB"]


def test_a_snapshot_of_a_master_that_moved_is_named_and_kept(tmp_path, monkeypatch):
    _single_env(tmp_path, monkeypatch)
    a = _with_files(tmp_path / "A", "t1", {"KICKS": [("fam", "za.wav", ZA)]})
    _sidecar(os.path.join(a, "KICKS", "fam"), {"za.wav": ["Zorbl|InA"]})
    assert _build_kicks(tmp_path, monkeypatch, a, _stops).exit_code != 0
    held = _held(tmp_path)
    moved = str(tmp_path / "A2")
    os.rename(a, moved)
    r = _build_kicks(tmp_path, monkeypatch, moved, _rebuilds("KICKS", ZA))
    out = "".join(r.output.split())                     # (the console wraps long paths)
    assert r.exit_code == 0 and held[0] in out, r.output
    assert "".join(f"Live's tags of {os.path.realpath(a)}".split()) in out, r.output
    assert "keptuntilthatmasterisbuilt" in out and _held(tmp_path) == held


def test_a_held_snapshot_stays_until_the_swap_lands(tmp_path, monkeypatch):
    """A swap that refuses keeps the snapshot a stopped one-category build held; the next
    whole build carries its tags in, and only then lets it go."""
    from helpers import read_folder_tags
    _single_env(tmp_path, monkeypatch)
    out = _with_files(tmp_path / "master", "t1", {"KICKS": [("fam", "za.wav", ZA)]})
    _sidecar(os.path.join(out, "KICKS", "fam"), {"za.wav": ["Zorbl|Kept"]})
    assert _build_kicks(tmp_path, monkeypatch, out, _stops).exit_code != 0
    with open(os.path.join(out, "mine.txt"), "w") as fh:
        fh.write("the user's")                          # the swap refuses a master holding it
    nxt = _with_files(tmp_path / "master.next", "t2", {"KICKS": [("fam", "za.wav", ZA)]})
    with pytest.raises(SystemExit):
        _swap(out, nxt)
    assert len(_held(tmp_path)) == 1
    os.remove(os.path.join(out, "mine.txt"))
    import shutil
    shutil.rmtree(nxt)
    nxt = _with_files(tmp_path / "master.next", "t3", {"KICKS": [("fam", "za.wav", ZA)]})
    _swap(out, nxt)
    assert read_folder_tags(out)[os.path.join("KICKS", "fam", "za.wav")] == ["Zorbl|Kept"]
    assert _held(tmp_path) == []


def test_each_master_holds_its_own_snapshot(tmp_path, monkeypatch):
    from helpers import read_folder_tags
    _single_env(tmp_path, monkeypatch)
    a = _with_files(tmp_path / "A", "t1", {"KICKS": [("fam", "za.wav", ZA)]})
    _sidecar(os.path.join(a, "KICKS", "fam"), {"za.wav": ["Zorbl|InA"]})
    b = _with_files(tmp_path / "B", "t1", {"SNARES": [("sf", "zb.wav", ZB)]})
    assert _build_kicks(tmp_path, monkeypatch, a, _stops).exit_code != 0
    assert _build_kicks(tmp_path, monkeypatch, b, _rebuilds("SNARES", ZB, "sf", "zb.wav"),
                        cat="SNARES").exit_code == 0
    assert len(_held(tmp_path)) == 1                    # A's
    assert _build_kicks(tmp_path, monkeypatch, a, _rebuilds("KICKS", ZA)).exit_code == 0
    assert read_folder_tags(a)[os.path.join("KICKS", "fam", "za.wav")] == ["Zorbl|InA"]


def test_a_kit_hit_in_two_kits_gets_its_tags_in_both(tmp_path, monkeypatch):
    from fourier.packs.ratings import live_tags, restore_live_tags
    from helpers import read_folder_tags
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))

    def kits(root, names):
        mp = os.path.join(root, "manifest.json")
        with open(mp) as fh:
            man = json.load(fh)
        man["sets"] = {"KITS": {"entries": [{"out": n, "came_from": "KICKS/fam/za.wav"}
                                            for n in names]}}
        with open(mp, "w") as fh:
            json.dump(man, fh)
        for n in names:
            os.makedirs(os.path.join(root, "KITS", os.path.dirname(n)), exist_ok=True)
            open(os.path.join(root, "KITS", n), "wb").close()
    m = _with_files(tmp_path / "m", "t1", {"KICKS": [("fam", "za.wav", ZA)]})
    kits(m, ["kit-01/01 kick.wav"])
    _sidecar(os.path.join(m, "KITS", "kit-01"), {"01 kick.wav": ["Zorbl|Kit"]})
    n = _with_files(tmp_path / "n", "t2", {"KICKS": [("fam", "za.wav", ZA)]})
    kits(n, ["kit-02/01 kick.wav", "kit-05/03 kick.wav"])
    restore_live_tags(live_tags(m), n, log=QUIET)
    assert read_folder_tags(n) == {os.path.join("KITS", "kit-02", "01 kick.wav"): ["Zorbl|Kit"],
                                   os.path.join("KITS", "kit-05", "03 kick.wav"): ["Zorbl|Kit"]}


LIVE_FOLDER_COLOR = os.path.join(os.path.dirname(__file__), "data", "live-12.4-folder-color.xmp")


def _colored_folder(root, folder=("KICKS", "fam")):
    """The sidecar Live 12.4 writes when a folder is colored in its browser: the folder's own,
    inside it, with the color on rdf:Description and no items."""
    import shutil
    info = os.path.join(root, *folder, "Ableton Folder Info")
    os.makedirs(info, exist_ok=True)
    shutil.copy(LIVE_FOLDER_COLOR, os.path.join(info, LIVE_USER_XMP))
    return os.path.join(info, LIVE_USER_XMP)


def test_a_folders_own_color_is_read_as_the_folders(tmp_path):
    from fourier.packs.ratings import OWN, _parse_sidecar, read_folder_items
    m = _with_files(tmp_path / "m", "t1", {"KICKS": [("fam", "za.wav", ZA)]})
    p = _colored_folder(m)
    assert _parse_sidecar(p) == ({OWN: {"keywords": [], "colors": ["3"]}}, "Ableton Index 12.4.16", False)
    own: dict = {}
    assert read_folder_items(m, own=own) == {} and own == {
        os.path.join("KICKS", "fam"): {"keywords": [], "colors": ["3"]}}


LIVE_FOLDER_COLOR_TAG = os.path.join(os.path.dirname(__file__), "data", "live-12.4-folder-color-tag.xmp")


def test_a_folders_own_tag_reads_and_round_trips_as_live_writes_it(tmp_path):
    """Live 12.4 puts a tag given to a folder beside its color on rdf:Description, as a Bag."""
    from fourier.packs.ratings import OWN, _parse_sidecar
    items, creator, unknown = _parse_sidecar(LIVE_FOLDER_COLOR_TAG)
    assert items == {OWN: {"keywords": ["Drums|Kick"], "colors": ["3"]}} and not unknown
    items["za.wav"] = {"keywords": ["Fourier|Keep"], "colors": []}
    q = tmp_path / "again.xmp"
    q.write_text(_render_xmp(items, creator))
    assert _parse_sidecar(str(q))[0] == items


def test_a_sidecar_with_a_folder_field_fourier_doesnt_read_is_left_alone(tmp_path):
    from fourier.packs.ratings import _parse_sidecar
    p = tmp_path / "s.xmp"
    with open(LIVE_FOLDER_COLOR) as fh:
        p.write_text(fh.read().replace("<ablFR:colors>", "<ablFR:qzv>1</ablFR:qzv><ablFR:colors>"))
    assert _parse_sidecar(str(p))[2] is True


def test_a_rating_written_into_a_colored_folder_keeps_its_color(tmp_path):
    from fourier.packs.ratings import OWN, _parse_sidecar
    store = str(tmp_path / "ratings.json")
    m = _with_files(tmp_path / "m", "t1", {"KICKS": [("fam", "za.wav", ZA)]})
    p = _colored_folder(m)
    save_store({"version": 1, "ratings": {ZA: dict(verdict="keep", category="KICKS", family="fam",
                                                    out="KICKS/fam/za.wav", master="t1")}}, store)
    apply_tags(m, store, log=QUIET)
    items, _creator, unknown = _parse_sidecar(p)
    assert items == {OWN: {"keywords": [], "colors": ["3"]},
                     "za.wav": {"keywords": ["Fourier|Keep"], "colors": []}} and not unknown
    items.pop("za.wav")                                     # with no items, it reads as Live's
    q = tmp_path / "again.xmp"
    q.write_text(_render_xmp(items, "Ableton Index 12.4.16"))
    assert "ablFR:items" not in q.read_text() and _parse_sidecar(str(q))[0] == {
        OWN: {"keywords": [], "colors": ["3"]}}


LIVE_FOLDER_HIDE = os.path.join(os.path.dirname(__file__), "data", "live-12.4-folder-hide.xmp")


def _hidden_tags(root):
    """KICKS/fam as Live leaves it once one of its own tags is hidden: on the folder (the
    sidecar Live 12.4 wrote) and on a file (the item shape factory packs use)."""
    import shutil
    info = os.path.join(root, "KICKS", "fam", "Ableton Folder Info")
    os.makedirs(info, exist_ok=True)
    p = os.path.join(info, LIVE_USER_XMP)
    shutil.copy(LIVE_FOLDER_HIDE, p)
    with open(p) as fh:
        text = fh.read()
    item = ('<ablFR:items><rdf:Bag><rdf:li rdf:parseType="Resource">'
            "<ablFR:filePath>zb.wav</ablFR:filePath>"
            "<ablFR:keywords><rdf:Bag><rdf:li>Zorbl|Qzv</rdf:li></rdf:Bag></ablFR:keywords>"
            "<ablFR:hideKeywords><rdf:Bag><rdf:li>Zorbl|Hum &amp; Qzv</rdf:li></rdf:Bag>"
            "</ablFR:hideKeywords></rdf:li></rdf:Bag></ablFR:items>")
    with open(p, "w") as fh:
        fh.write(text.replace("<xmp:CreatorTool>", item + "<xmp:CreatorTool>"))
    return p


HIDDEN = {"": {"keywords": [], "colors": [], "hideKeywords": ["Drums|Kick"]},
          "zb.wav": {"keywords": ["Zorbl|Qzv"], "colors": [], "hideKeywords": ["Zorbl|Hum & Qzv"]}}


def test_a_hidden_live_tag_is_read_and_a_rating_still_writes_beside_it(tmp_path):
    """Hiding one of Live's own tags, on a folder or a file, is an everyday browser action: the
    sidecar stays one Fourier writes ratings into, and keeps what was hidden, in Live's order."""
    from fourier.packs.ratings import _parse_sidecar
    store = str(tmp_path / "ratings.json")
    m = _with_files(tmp_path / "m", "t1", {"KICKS": [("fam", "za.wav", ZA), ("fam", "zb.wav", ZB)]})
    p = _hidden_tags(m)
    assert _parse_sidecar(p) == (HIDDEN, "Updated by Ableton Index 12.4.16", False)
    save_store({"version": 1, "ratings": {ZA: dict(verdict="keep", category="KICKS", family="fam",
                                                    out="KICKS/fam/za.wav", master="t1")}}, store)
    assert apply_tags(m, store, log=QUIET)["folders_written"] == 1
    items, _creator, unknown = _parse_sidecar(p)
    assert items == {**HIDDEN, "za.wav": {"keywords": ["Fourier|Keep"], "colors": []}} and not unknown
    with open(p) as fh:
        text = fh.read()
    assert text.index("<ablFR:hideKeywords>") < text.index("<ablFR:items>")      # the folder's
    assert text.index("Zorbl|Qzv") < text.index("Zorbl|Hum &amp; Qzv")          # the item's


def test_hidden_live_tags_survive_a_build(tmp_path, monkeypatch):
    from fourier.packs.ratings import _parse_sidecar
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    m = _with_files(tmp_path / "master", "t1", {"KICKS": [("fam", "za.wav", ZA), ("fam", "zb.wav", ZB)]})
    _hidden_tags(m)
    _swap(m, _with_files(tmp_path / "master.next", "t2", {"KICKS": [
        ("fam", "za.wav", ZA), ("fam", "zb 2.wav", ZB)]}))           # zb renamed
    items = _parse_sidecar(os.path.join(m, "KICKS", "fam", "Ableton Folder Info", LIVE_USER_XMP))[0]
    assert items == {"": HIDDEN[""], "zb 2.wav": HIDDEN["zb.wav"]}


def test_a_folders_own_color_survives_a_build(tmp_path, monkeypatch):
    """Through a whole build's swap, a one-category build, and a stopped one; a color Live
    removed since a build stopped stays removed."""
    from fourier.packs.ratings import read_folder_items
    _single_env(tmp_path, monkeypatch)

    def own(m):
        o: dict = {}
        read_folder_items(m, own=o)
        return o
    fam = os.path.join("KICKS", "fam")
    m = _with_files(tmp_path / "master", "t1", {"KICKS": [("fam", "za.wav", ZA)]})
    _colored_folder(m)
    _swap(m, _with_files(tmp_path / "master.next", "t2", {"KICKS": [("fam", "za.wav", ZA)]}))
    assert own(m)[fam]["colors"] == ["3"]
    assert _build_kicks(tmp_path, monkeypatch, m, _rebuilds("KICKS", ZA)).exit_code == 0
    assert own(m)[fam]["colors"] == ["3"]
    assert _build_kicks(tmp_path, monkeypatch, m, _stops).exit_code != 0
    assert _build_kicks(tmp_path, monkeypatch, m, _rebuilds("KICKS", ZA)).exit_code == 0
    assert own(m)[fam]["colors"] == ["3"]

    def stops_early(session, cat, out_dir, **kw):
        raise KeyboardInterrupt                         # before the folder is cleared
    assert _build_kicks(tmp_path, monkeypatch, m, stops_early).exit_code != 0
    with open(os.path.join(m, fam, "Ableton Folder Info", LIVE_USER_XMP)) as fh:
        text = fh.read()
    with open(os.path.join(m, fam, "Ableton Folder Info", LIVE_USER_XMP), "w") as fh:
        fh.write(text.replace("<rdf:li>3</rdf:li>", ""))             # uncolored in Live
    assert _build_kicks(tmp_path, monkeypatch, m, _rebuilds("KICKS", ZA)).exit_code == 0
    assert fam not in own(m)


def test_a_folders_fourier_tag_is_no_rating(tmp_path):
    from fourier.packs.ratings import OWN
    store = str(tmp_path / "ratings.json")
    m = _with_files(tmp_path / "m", "t1", {"KICKS": [("fam", "za.wav", ZA)]})
    info = os.path.join(m, "KICKS", "fam", "Ableton Folder Info")
    os.makedirs(info)
    with open(os.path.join(info, LIVE_USER_XMP), "w") as fh:
        fh.write(_render_xmp({OWN: {"keywords": ["Fourier|Drop"], "colors": []}}, "Live"))
    said = []
    harvest(m, store, log=said.append)
    assert load_store(store)["ratings"] == {}
    assert any("1 folder(s) carry a Fourier| tag" in x and os.path.join("KICKS", "fam") in x
               for x in said), said


# ---------------------------------------------------------------------------
# Guards against: `review rate` during a build's harvest: the harvest saved the store it had
# loaded before the rating, and the rating was lost
# ---------------------------------------------------------------------------
def test_a_rating_saved_during_a_harvest_is_kept(tmp_path, monkeypatch):
    import subprocess
    import sys
    from fourier.packs import ratings as RT
    store = str(tmp_path / "ratings.json")
    m = _write_manifest(tmp_path / "master", "t1", {"KICKS": [("fam", "za.wav", ZA)]})
    _sidecar(os.path.join(m, "KICKS", "fam"), {"za.wav": ["Fourier|Keep"]})
    rate = ("import sys; from fourier.packs import ratings as RT; "
            "t = RT.find_rateable(sys.argv[1], 'za')[0]; "
            "RT.set_ratings(sys.argv[1], [(t, 'drop', None)], store_path=sys.argv[2])")
    real, child = RT.read_folder_items, []

    def read_while_rating(master_dir, *a, **kw):           # another process rates meanwhile
        child.append(subprocess.Popen([sys.executable, "-c", rate, m, store]))
        try:
            child[0].wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass                                       # it waits for the store
        return real(master_dir, *a, **kw)
    monkeypatch.setattr(RT, "read_folder_items", read_while_rating)
    RT.harvest(m, store, log=QUIET)
    assert child[0].wait(timeout=30) == 0
    assert load_store(store)["ratings"][ZA]["verdict"] == "drop"
