"""The guards on commands that delete or replace files (fourier/safety.py)."""
import json
from pathlib import Path

import pytest

from fourier import safety


@pytest.fixture(autouse=True)
def _own_home(tmp_path, monkeypatch):
    """A Fourier home of this test's own (the sync records and published-releases list)."""
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "fourier-home"))


def test_the_home_folder_and_a_root_are_never_a_master(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    for bad in (tmp_path / "home", Path("/")):
        with pytest.raises(safety.UnsafePath):
            safety.check_master_dir(bad)


def test_a_master_must_be_new_empty_or_a_fourier_master(tmp_path):
    safety.check_master_dir(tmp_path / "new")                  # doesn't exist: fine
    (tmp_path / "empty").mkdir()
    safety.check_master_dir(tmp_path / "empty")
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "song.wav").write_bytes(b"x")
    with pytest.raises(safety.UnsafePath, match="isn't a Fourier master"):
        safety.check_master_dir(mine)
    (mine / "manifest.json").write_text(json.dumps({"fourier_manifest": 2, "categories": {}}))
    safety.check_master_dir(mine)


def test_a_master_never_overlaps_the_fourier_home_or_a_library(tmp_path, monkeypatch):
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "fhome"))
    with pytest.raises(safety.UnsafePath, match="the Fourier home"):
        safety.check_master_dir(tmp_path / "fhome" / "master")
    lib = tmp_path / "SampleLibrary"                            # conftest: FOURIER_LIBRARY=SampleLibrary
    (lib / "Vendor A").mkdir(parents=True)
    with pytest.raises(safety.UnsafePath, match="library"):
        safety.check_master_dir(lib / "Vendor A" / "out")


def test_sync_needs_a_card_folder_and_prunes_only_its_own(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    render = tmp_path / "render"
    (render / "01_KICKS").mkdir(parents=True)
    vol = tmp_path / "CARD"
    vol.mkdir()
    with pytest.raises(safety.UnsafePath, match="no card folder"):
        safety.check_card_dest(vol, vol, render, delete=True)
    with pytest.raises(safety.UnsafePath):
        safety.check_card_dest(tmp_path / "home" / "Fourier", tmp_path / "home", render, delete=True)
    card = vol / "Samples" / "Fourier"
    (card / "01_KICKS").mkdir(parents=True)
    safety.check_card_dest(card, vol, render, delete=True)      # only the render's own folders
    (card / "01_KICKS" / "kick.wav").write_bytes(b"x")          # in the render: fine
    (render / "01_KICKS" / "kick.wav").write_bytes(b"x")
    safety.check_card_dest(card, vol, render, delete=True)
    (card / "01_KICKS" / "mine.wav").write_bytes(b"x")          # a user's file, even inside
    with pytest.raises(safety.UnsafePath, match="neither this render nor an earlier sync"):
        safety.check_card_dest(card, vol, render, delete=True)
    safety.check_card_dest(card, vol, render, delete=False)     # without --delete: fine


def _sync(render, card, vol, delete=False, protected=(), stop=False):
    """A sync as `fourier sync` makes it: plan_sync, record_sync, the copies and deletes, then
    record_sync once they're done (stop: the copy stops before its first file)."""
    from fourier.packs.render import write_render_marker
    from fourier.platforms import copy_file_whole
    marker = write_render_marker(render, "m8_tracker")
    plan = safety.plan_sync("m8_tracker", render, marker["files"], card, vol, delete=delete,
                            protected=protected)
    safety.record_sync(plan)
    if stop:
        return plan
    for rel in plan.copy:
        copy_file_whole(render / rel, card / rel)
    for rel in plan.delete:
        (card / rel).unlink()
    safety.record_sync(plan, done=True)
    return plan


def _entry(device_id="m8_tracker"):
    (entry,) = json.loads(safety.card_record(device_id).read_text())["cards"].values()
    return entry


def test_a_file_an_earlier_sync_to_this_card_wrote_may_go(tmp_path, monkeypatch):
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "fhome"))
    render = tmp_path / "render"
    (render / "01_KICKS").mkdir(parents=True)
    (render / "01_KICKS" / "old.wav").write_bytes(b"x")
    vol = tmp_path / "CARD"
    card = vol / "Samples" / "Fourier"
    (card / "01_KICKS").mkdir(parents=True)
    _sync(render, card, vol)                                   # the last sync copied old.wav
    (render / "01_KICKS" / "old.wav").unlink()                 # this render retired it
    safety.check_card_dest(card, vol, render, delete=True, device_id="m8_tracker")
    with pytest.raises(safety.UnsafePath):                     # another device's record
        safety.check_card_dest(card, vol, render, delete=True, device_id="digitakt_2")
    other = tmp_path / "CARD2"                                 # the same folder on another card
    (other / "Samples" / "Fourier" / "01_KICKS").mkdir(parents=True)
    (other / "Samples" / "Fourier" / "01_KICKS" / "old.wav").write_bytes(b"x")
    with pytest.raises(safety.UnsafePath):
        safety.check_card_dest(other / "Samples" / "Fourier", other, render, delete=True,
                               device_id="m8_tracker")
    moved = vol / "Other"                                      # this card, another card folder
    (moved / "01_KICKS").mkdir(parents=True)
    (moved / "01_KICKS" / "old.wav").write_bytes(b"x")
    (moved / safety.CARD_MARK).write_text(safety.card_id(card))
    with pytest.raises(safety.UnsafePath):
        safety.check_card_dest(moved, vol, render, delete=True, device_id="m8_tracker")


def test_sync_records_merge_until_a_delete(tmp_path, monkeypatch):
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "fhome"))
    render, vol = tmp_path / "render", tmp_path / "CARD"
    card = vol / "Samples" / "Fourier"
    (render / "K").mkdir(parents=True)
    for n in ("a", "b"):
        (render / "K" / f"{n}.wav").write_bytes(n.encode())
    _sync(render, card, vol)
    (render / "K" / "b.wav").unlink()
    _sync(render, card, vol)                                    # without --delete: b stays known
    assert safety.synced_files("m8_tracker", card, vol) == {"K/a.wav", "K/b.wav"}
    assert set(_entry()["state"]) == {"K/a.wav", "K/b.wav"}
    plan = _sync(render, card, vol, delete=True)
    assert plan.delete == ["K/b.wav"] and not (card / "K" / "b.wav").exists()
    assert safety.synced_files("m8_tracker", card, vol) == {"K/a.wav"}
    entry = _entry()
    assert set(entry["state"]) == {"K/a.wav"}
    assert entry["card_dir"] == "/Samples/Fourier" and entry["dest"] == str(card.resolve())
    safety.card_record("m8_tracker").write_text(json.dumps({"render": str(render), "files": ["K/b.wav"]}))
    assert safety.synced_files("m8_tracker", card, vol) == set()        # the old format: not trusted


def test_a_sync_keeps_recording_the_files_it_left_on_the_card(tmp_path):
    """--delete leaves a file the device changed (kept_extra) and a locked file the render
    couldn't hold (locked): both stay Fourier's, with the record of what a sync wrote, so the
    next sync still knows them."""
    render, vol = tmp_path / "render", tmp_path / "CARD"
    card = vol / "Samples" / "Fourier"
    (render / "K").mkdir(parents=True)
    for n in ("a", "b", "c"):
        (render / "K" / f"{n}.wav").write_bytes(n.encode() * 4)
    _sync(render, card, vol)
    first = _entry()["state"]
    (card / "K" / "b.wav").write_bytes(b"b" * 4 + b"cue edit")     # the device saved an edit
    for n in ("b", "c"):
        (render / "K" / f"{n}.wav").unlink()                      # retired; c is locked
    for _ in range(2):
        plan = _sync(render, card, vol, delete=True, protected={"K/c.wav"})
        assert (plan.delete, plan.kept_extra, plan.locked) == ([], ["K/b.wav"], ["K/c.wav"])
        assert safety.synced_files("m8_tracker", card, vol) == {"K/a.wav", "K/b.wav", "K/c.wav"}
        assert _entry()["state"] == first
    assert (card / "K" / "b.wav").read_bytes() == b"b" * 4 + b"cue edit"


def test_a_locked_file_the_card_spells_otherwise_stays(tmp_path, monkeypatch):
    """On a card that ignores case, a locked file is the render's under any spelling: --delete
    keeps it as locked, never as one of its own to delete."""
    render, vol = tmp_path / "render", tmp_path / "CARD"
    card = vol / "Samples" / "Fourier"
    (render / "K").mkdir(parents=True)
    for n in ("a", "c"):
        (render / "K" / f"{n}.wav").write_bytes(n.encode() * 4)
    _sync(render, card, vol)
    (card / "K" / "c.wav").rename(card / "K" / "C.wav")           # the card's own spelling
    (render / "K" / "c.wav").unlink()                             # retired, and locked
    monkeypatch.setattr(safety, "ignores_case", lambda dest, names: True)
    plan = _sync(render, card, vol, delete=True, protected={"K/c.wav"})
    assert (plan.delete, plan.kept_extra, plan.locked) == ([], [], ["K/C.wav"])
    assert (card / "K" / "C.wav").read_bytes() == b"cccc"


def test_the_key_finds_every_spelling_a_card_may_fold(tmp_path, monkeypatch):
    """name_key folds at least as much as any card (FAT, exFAT, APFS, a Mac's NFD listing), so
    it finds every candidate; the card says which is one file. ignores_case probes by
    swapping one letter that swaps one to one."""
    k = safety.name_key
    assert k("kick_a.wav") == k("KICK_A.WAV") and k("Бас") == k("бас") and k("Šum") == k("šum")
    assert k("café") == k("CAFÉ") == k("cafe\u0301") and k("Kiß") == k("Kiss") == k("K\u0131ss")
    seen = []
    monkeypatch.setattr(safety.os.path, "samefile", lambda a, b: seen.append(Path(b).name) or True)
    assert safety.ignores_case(tmp_path, ["ßo.wav"]) and seen == ["ßO.wav"]


@pytest.mark.parametrize("fs,card_name,render_name", [
    ("exfat", "бас.wav", "Бас.wav"), ("exfat", "šum.wav", "Šum.wav"), ("exfat", "écho.wav", "Écho.wav"),
    ("fat", "écho.wav", "Écho.wav")])
def test_a_users_file_the_card_folds_onto_the_renders_is_left(tmp_path, monkeypatch, fs,
                                                               card_name, render_name):
    """exFAT (M8 cards over 32 GB) folds Cyrillic, Latin-1 and Latin Extended-A, as macOS's
    driver showed on a real volume: the user's бас.wav is the render's Бас.wav there, so it's
    the user's file, left alone, never a fresh copy that the card would write over it."""
    import hashlib

    from .squid_module_sim import fat_card
    render, card = tmp_path / "render", tmp_path / "card"
    (render / "Fourier").mkdir(parents=True)
    (card / "Fourier").mkdir(parents=True)
    (render / "Fourier" / render_name).write_bytes(b"render" * 100)
    (card / "Fourier" / card_name).write_bytes(b"Qzv own" * 100)
    rel = f"Fourier/{render_name}"
    fat_card(monkeypatch, fs)
    plan = safety.plan_sync("m8_tracker", render, {rel: [600, hashlib.md5(b"render" * 100).hexdigest()]},
                            card, tmp_path, roots=("Fourier",))
    assert plan.unknown == [rel] and plan.copy == []
    assert plan.card_names == {rel: f"Fourier/{card_name}"}


@pytest.mark.parametrize("linked", ["Pool", "Pool/Fourier", "Pool/Fourier/01_KICKS"])
@pytest.mark.parametrize("on_card", [False, True])
def test_a_sync_refuses_a_linked_folder_in_its_roots(tmp_path, linked, on_card):
    """The Squid's layout (paths.roots): a folder on the stick the sync would copy into that
    is a link, to a folder off the stick or elsewhere on it, stops the plan before anything is
    copied. (A link named like a bank set is someone's set, never written: test_squid_device.)"""
    import os
    render, card = tmp_path / "render", tmp_path / "stick"
    away = card / "Mine" if on_card else tmp_path / "away"
    files = {"Pool/Fourier/01_KICKS/a.wav": [1, "x"]}
    away.mkdir(parents=True)
    (card / linked).parent.mkdir(parents=True, exist_ok=True)
    os.symlink(away, card / linked)
    with pytest.raises(safety.UnsafePath, match="is a link to"):
        safety.plan_sync("squid_salmple", render, files, card, tmp_path, roots=("Pool/Fourier",))
    assert list(away.iterdir()) == []
    os.remove(card / linked)
    plan = safety.plan_sync("squid_salmple", render, files, card, tmp_path, roots=("Pool/Fourier",))
    assert plan.copy == ["Pool/Fourier/01_KICKS/a.wav"]


@pytest.mark.parametrize("theirs, link", [("01_kicks", "01_KICKS"), ("Straße", "Strasse")])
def test_a_link_to_another_spelling_is_another_folder_on_a_card_that_keeps_case(
        tmp_path, theirs, link, monkeypatch):
    """A card that tells case apart: a link to the same name in another spelling opens a
    different folder, the user's, so the sync stops before writing over its files. On a card
    that ignores case, the link opens what the card opens under either name, and passes."""
    import os
    render, card = tmp_path / "render", tmp_path / "card"
    files = {f"{link}/a.wav": [1, "x"]}
    (card / theirs).mkdir(parents=True)
    (card / theirs / "a.wav").write_bytes(b"theirs")
    os.symlink(theirs, card / link)
    monkeypatch.setattr(safety, "ignores_case", lambda *a: False)
    with pytest.raises(safety.UnsafePath, match="is a link to"):
        safety.plan_sync("m8_tracker", render, files, card, tmp_path)
    monkeypatch.setattr(safety, "ignores_case", lambda *a: True)
    safety.plan_sync("m8_tracker", render, files, card, tmp_path)
    assert (card / theirs / "a.wav").read_bytes() == b"theirs"


@pytest.mark.parametrize("twins", [False, True])
def test_a_pool_folders_count_leaves_out_the_twins_the_sync_sweeps(tmp_path, twins):
    """A Pool folder holding 200 WAVs, each maybe with the "._" twin macOS wrote: the render
    adds one. The twins are swept by this sync, so they don't count toward the 256."""
    render, card = tmp_path / "render", tmp_path / "stick"
    d = card / "Pool" / "Fourier" / "01_KICKS"
    d.mkdir(parents=True)
    files = {f"Pool/Fourier/01_KICKS/k{i:03}.wav": [1, "x"] for i in range(201)}
    for i in range(200):
        (d / f"k{i:03}.wav").write_bytes(b"x")
        if twins:
            (d / f"._k{i:03}.wav").write_bytes(b"\x00\x05\x16\x07" + bytes(60))
    plan = safety.plan_sync("squid_salmple", render, files, card, tmp_path,
                            roots=("Pool/Fourier",), bank_sets=True)
    assert len(plan.junk()) == (200 if twins else 0)


def test_a_copy_that_stops_leaves_its_files_pending_until_a_sync_finishes(tmp_path):
    """Before copying, record_sync records each file it will copy as pending, with the
    render's [size, mtime, md5]; the card file is then either the old one or the render's,
    and the next sync that finishes records it as the card holds it."""
    from fourier.digest import md5_file
    render, vol = tmp_path / "render", tmp_path / "CARD"
    card = vol / "Samples" / "Fourier"
    (render / "K").mkdir(parents=True)
    (render / "K" / "a.wav").write_bytes(b"old!")
    _sync(render, card, vol)
    assert _entry()["pending"] == {}
    (render / "K" / "a.wav").write_bytes(b"new!")                  # the same length
    plan = _sync(render, card, vol, stop=True)
    assert plan.copy == ["K/a.wav"]
    e = _entry()
    assert e["pending"]["K/a.wav"][2] == md5_file(render / "K" / "a.wav")
    assert e["state"]["K/a.wav"][2] == md5_file(card / "K" / "a.wav")  # still the old file
    plan = _sync(render, card, vol)
    assert plan.copy == ["K/a.wav"] and (card / "K" / "a.wav").read_bytes() == b"new!"
    e = _entry()
    assert e["pending"] == {} and e["state"]["K/a.wav"][2] == md5_file(card / "K" / "a.wav")


def test_the_guards_fail_closed(tmp_path, monkeypatch):
    cfg = tmp_path / "fourier.toml"
    cfg.write_text('[output]\nrenderz = "x"\n')                  # a typo in [output]
    monkeypatch.setenv("FOURIER_CONFIG", str(cfg))
    from fourier import places
    places.reset()
    with pytest.raises(safety.UnsafePath, match="can't tell where"):
        safety.check_master_dir(tmp_path / "out")
    with pytest.raises(safety.UnsafePath, match="can't tell where"):
        safety.check_card_dest(tmp_path / "CARD" / "F", tmp_path / "CARD", tmp_path / "r", delete=True)
    monkeypatch.setenv("FOURIER_CONFIG", "none")
    places.reset()
    safety.published_record().parent.mkdir(parents=True, exist_ok=True)
    safety.published_record().write_text("{not json")               # the published-releases list
    with pytest.raises(safety.UnsafePath, match="releases Fourier published"):
        safety.check_master_dir(tmp_path / "out")


def test_a_release_is_never_a_master(tmp_path):
    rel = tmp_path / "Somewhere" / "releases" / "v3"
    (rel / "KICKS").mkdir(parents=True)
    (rel / "manifest.json").write_text(json.dumps({"fourier_manifest": 2}))
    (rel.parent / "LATEST.txt").write_text("v3\n")                 # a vN beside LATEST.txt
    for bad in (rel, rel / "KICKS", rel.parent, rel.parent.parent):
        with pytest.raises(safety.UnsafePath, match="release"):
            safety.check_master_dir(bad)
    (rel.parent / "LATEST.txt").unlink()
    safety.check_master_dir(rel)                                   # nothing says it's a release
    (rel / "manifest.json").write_text(json.dumps({"fourier_manifest": 2, "release": "v3"}))
    with pytest.raises(safety.UnsafePath, match="release"):        # its manifest says so
        safety.check_master_dir(rel)
    (rel / "manifest.json").write_text(json.dumps({"fourier_manifest": 2}))
    safety.record_release_path(rel, "v3")                          # publish --to recorded it
    with pytest.raises(safety.UnsafePath, match="release"):
        safety.check_master_dir(rel / "KICKS")


def test_a_damaged_release_record_is_never_rewritten(tmp_path):
    """record_release_path on a record it can't read stops, and the record stays as it was:
    rewriting it would drop every release it lists from the guards."""
    safety.record_release_path(tmp_path / "a" / "releases" / "v1", "v1")
    f = safety.published_record()
    damaged = f.read_text()[:-3]
    f.write_text(damaged)
    with pytest.raises(safety.UnsafePath, match="is damaged"):
        safety.record_release_path(tmp_path / "b" / "releases" / "v2", "v2")
    assert f.read_text() == damaged


def test_a_file_is_never_a_master(tmp_path):
    (tmp_path / "notes.txt").write_text("x")
    with pytest.raises(safety.UnsafePath, match="is a file"):
        safety.check_master_dir(tmp_path / "notes.txt")


def _master(root, entries=("KICKS/fam/k1.wav",), sets=("KITS/kit/k1.wav",)):
    man = {"fourier_manifest": 2, "categories": {}, "sets": {}}
    for sect, paths in (("categories", entries), ("sets", sets)):
        for p in paths:
            cat, out = p.split("/", 1)
            man[sect].setdefault(cat, {"entries": []})["entries"].append({"out": out})
            (root / p).parent.mkdir(parents=True, exist_ok=True)
            (root / p).write_bytes(b"x")
    (root / "manifest.json").write_text(json.dumps(man))
    return root


def test_a_master_holds_only_what_fourier_made(tmp_path):
    m = _master(tmp_path / "M")
    for f in ("CHANGELOG.md", "loops.csv", "KICKS/_manifest.json", ".DS_Store", "KICKS/fam/._k1.wav",
              "KICKS/fam/k1.wav.asd", "KICKS/fam/Ableton Folder Info/dc66.xmp",
              "_REVIEW/KICKS - fam - k1.wav", "_REVIEW.new/x.wav"):
        (m / f).parent.mkdir(parents=True, exist_ok=True)
        (m / f).write_bytes(b"x")
    (m / "_REVIEW" / "_review.json").write_text(json.dumps({"items": {"KICKS - fam - k1.wav": {}}}))
    assert safety.unknown_master_files(m) == []
    safety.check_master_contents(m)
    for f in ("KICKS/fam/mine.wav", "MY SET/live.wav", "_REVIEW/keep.wav", "KICKS/fam/mine.wav.asd"):
        (m / f).parent.mkdir(parents=True, exist_ok=True)
        (m / f).write_bytes(b"x")
    assert safety.unknown_master_files(m) == ["KICKS/fam/mine.wav", "KICKS/fam/mine.wav.asd",
                                              "MY SET/live.wav", "_REVIEW/keep.wav"]
    with pytest.raises(safety.UnsafePath, match="4 file"):
        safety.check_master_contents(m)
    (m / "manifest.json").write_text("{broken")
    with pytest.raises(safety.UnsafePath, match="can't read"):
        safety.check_master_contents(m)


def test_the_card_folder_is_strictly_inside_the_volume():
    from pathlib import PurePosixPath as P
    assert safety._root_refused(P("/"))
    assert not safety._root_refused(P("/Volumes/CARD"))
    safety._card_layout(P("/Volumes/CARD/Samples/Fourier"), P("/Volumes/CARD"))
    for dest in ("/Volumes/CARD", "/Volumes/OTHER/Samples"):
        with pytest.raises(safety.UnsafePath):
            safety._card_layout(P(dest), P("/Volumes/CARD"))


def _ci_stat(p):
    """os.stat as a case-insensitive disk (APFS, FAT) answers it."""
    import os
    p = Path(p)
    cur = Path(p.anchor)
    for part in p.parts[1:]:
        try:
            m = next((n for n in os.listdir(cur) if n.casefold() == part.casefold()), None)
        except OSError:
            return None
        if m is None:
            return None
        cur = cur / m
    st = os.stat(cur)
    return (st.st_dev, st.st_ino)


@pytest.fixture
def case_insensitive(monkeypatch):
    monkeypatch.setattr(safety, "_stat", _ci_stat)
    monkeypatch.setattr(safety, "_case_insensitive", lambda d: True)


def test_places_compare_as_the_disk_does(tmp_path, monkeypatch, case_insensitive):
    home = tmp_path / "home"
    lib = home / "Music" / "Samples"
    lib.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("FOURIER_LIBRARY", str(lib))
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "fh"))
    from fourier import places
    places.reset()
    for out in ("~/music/samples/Curated", "~/MUSIC/Samples", "~/music/SAMPLES/Acme"):
        with pytest.raises(safety.UnsafePath, match="library"):
            safety.check_master_dir(out)
    with pytest.raises(safety.UnsafePath, match="the Fourier home"):
        safety.check_master_dir(tmp_path / "FH" / "master")
    with pytest.raises(safety.UnsafePath, match="pick a folder of its own"):
        safety.check_master_dir(tmp_path / "HOME")
    assert places.library_root_of(str(home / "music" / "SAMPLES" / "Acme" / "k.wav")) == str(lib)
    safety.check_master_dir("~/Music/FourierCurated")
    places.reset()


def test_the_sweep_takes_only_apple_double_twins_of_fouriers_folders(tmp_path):
    """A "._" file goes only when it is an AppleDouble twin (its first bytes), and a folder's
    twin only while the folder is Fourier's and there: a user's file named "._kick.wav", the
    twin of a set no longer there and the twins of the user's folders all stay."""
    dest = tmp_path / "ALM022"
    twin = safety.APPLE_DOUBLE + b"\0" * 28
    for d in ("Pool/Fourier", "Pool/Mine", "Set F-Kit/Bank 1", "Set F-Kit/Mine"):
        (dest / d).mkdir(parents=True)
    for f, data in (("Pool/._Fourier", twin), ("Pool/._Mine", twin), ("Pool/Fourier/._a.wav", twin),
                    ("Pool/Fourier/._kick.wav", b"RIFF the user's sample"), ("._Set F-Kit", twin),
                    ("._Set F-Gone", twin), ("._Set F-Kit2", b"the user's"),
                    ("Set F-Kit/._Bank 1", twin), ("Set F-Kit/._Mine", twin)):
        (dest / f).write_bytes(data)
    plan = safety.SyncPlan("squid_salmple", tmp_path / "render", dest, tmp_path, {}, False,
                           ("Pool/Fourier",))
    plan.sets, plan.banks = {"Set F-Kit", "Set F-Gone", "Set F-Kit2"}, {"Set F-Kit/Bank 1"}
    assert plan.junk() == ["._Set F-Kit", "Pool/._Fourier", "Pool/Fourier/._a.wav",
                           "Set F-Kit/._Bank 1"]


def test_a_name_a_disk_keeps_apart_is_never_removed_for_another(tmp_path):
    """remove_card_file tries the precomposed spelling only for a name the card still lists
    (macOS's exFAT): on a disk that keeps the two spellings apart, Café.wav stays when the
    decomposed one, not there, is removed."""
    import unicodedata
    nfc = tmp_path / unicodedata.normalize("NFC", "Café.wav")
    nfc.write_bytes(b"the user's")
    assert safety.remove_card_file(tmp_path / unicodedata.normalize("NFD", "Café.wav")) is False
    assert nfc.read_bytes() == b"the user's"
