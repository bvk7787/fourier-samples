"""The guards, as the commands run them: `fourier build --out`, `fourier sync [--delete]` and
`fourier publish --to`. Each refusal is checked by its message AND by every file still being
there, so a guard call removed from the CLI fails a test here."""
import hashlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from fourier import card as cardmod
from fourier import guards, safety, syncplan
from fourier.cli import main
from fourier.packs import manifests


def _flat(text: str) -> str:
    return " ".join(text.split())


def _files(root) -> dict[str, bytes]:
    root = Path(root)
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def env(tmp_path, monkeypatch):
    from fourier import places
    from fourier.db import session as sess
    home = tmp_path / "home"
    lib = home / "Music" / "Samples"
    (lib / "Acme").mkdir(parents=True)
    from fourier.synthlib import write_sononym_db
    write_sononym_db(lib / "sononym.db", lib, [])          # Sononym is required
    pub = tmp_path / "Pub"
    cfg = tmp_path / "fourier.toml"
    cfg.write_text(f'library = ["{lib}"]\n[output]\nmaster = "{home}/Music/FourierCurated"\n'
                   f'publish = "{pub}"\n')
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "fourier-home"))
    monkeypatch.setenv("FOURIER_CONFIG", str(cfg))
    monkeypatch.setenv("FOURIER_LOCK_DIR", str(pub / "devices"))
    monkeypatch.delenv("FOURIER_LIBRARY", raising=False)
    monkeypatch.delenv("FOURIER_CURATED_DIR", raising=False)
    # the tests' cards, as mounted volumes (sync refuses a folder that isn't one)
    import fourier.platforms as plat
    monkeypatch.setattr(plat, "mount_points", lambda: [tmp_path / n for n in ("CARD", "CARD_A", "CARD_B")])
    # the masters here hold stand-in bytes, so verify passes them (test_publish_refuses_an_
    # unverified_master runs the real gate)
    import fourier.cli.releases as rel
    monkeypatch.setattr(rel, "_run_verify", lambda *a, **k: True)
    places.reset()
    old = (sess._engine, sess._SessionLocal)
    yield SimpleNamespace(tmp=tmp_path, home=home, lib=lib, pub=pub, db=str(tmp_path / "lib.db"),
                          master=home / "Music" / "FourierCurated")
    sess._engine, sess._SessionLocal = old
    places.reset()


def _run(env, *args):
    return CliRunner().invoke(main, ["--db", env.db, *args])


def _master(root, files=(("KICKS", "fam", "k1.wav"),), user=()):
    """A Fourier master (manifest entries with md5s), plus the files a user added."""
    cats = {}
    for cat, fam, fn in files:
        p = Path(root, cat, fam, fn)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(f"{cat}/{fn}".encode())
        cats.setdefault(cat, {"entries": []})["entries"].append(
            dict(family=fam, out=f"{fam}/{fn}", src=f"/lib/{fn}",
                 out_md5=hashlib.md5(p.read_bytes()).hexdigest()))
    for c in cats.values():
        c["files"] = len(c["entries"])
        c["families"] = len({e["family"] for e in c["entries"]})
    Path(root, "manifest.json").write_text(json.dumps(
        dict(fourier_manifest=2, generated="2000-01-02T00:00:00Z", categories=cats)))
    for rel in user:
        Path(root, rel).parent.mkdir(parents=True, exist_ok=True)
        Path(root, rel).write_bytes(b"the user's own work")
    return Path(root)


# ---------------------------------------------------------------------------
# fourier build --out
# ---------------------------------------------------------------------------
@pytest.mark.acceptance("A13")
@pytest.mark.parametrize("args", [["build", "KICKS"], ["build", "--all"]])
def test_build_refuses_a_master_holding_a_user_file(env, args):
    m = _master(env.master, user=["KICKS/fam/my_resample.wav", "MY SET/live.wav"])
    for rel in ("KICKS/fam/Ableton Folder Info/x.xmp", "KICKS/fam/k1.wav.asd", ".DS_Store",
                "CHANGELOG.md", "KICKS/_manifest.json"):          # Live's and Fourier's own: fine
        (m / rel).parent.mkdir(parents=True, exist_ok=True)
        (m / rel).write_text("x")
    before = _files(m)
    res = _run(env, *args, "--out", str(m))
    out = _flat(res.output)
    assert res.exit_code == 1, res.output
    assert "2 file(s) Fourier didn't make" in out and "KICKS/fam/my_resample.wav" in out \
        and "MY SET/live.wav" in out and "k1.wav.asd" not in out
    assert _files(m) == before
    assert not Path(str(m) + ".next").exists() and not Path(str(m) + ".prev").exists()


def _says_release(text: str) -> bool:
    """The refusal names a release or the releases folder (not just a path that spells it)."""
    t = _flat(text)
    return "a release" in t or "the releases" in t


@pytest.mark.acceptance("A13")
def test_build_refuses_a_release(env):
    rel = _master(env.pub / "releases" / "v1")
    (env.pub / "releases" / "LATEST.txt").write_text("v1\n")
    before = _files(env.pub)
    for out in (rel, rel / "KICKS", env.pub / "releases"):
        res = _run(env, "build", "KICKS", "--out", str(out))
        assert res.exit_code == 1 and _says_release(res.output), res.output
    assert _files(env.pub) == before


def test_a_release_published_elsewhere_stays_protected(env, monkeypatch):
    m = _master(env.master)
    elsewhere = env.tmp / "Elsewhere"
    res = _run(env, "publish", "--from", str(m), "--to", str(elsewhere))
    assert res.exit_code == 0, res.output
    v1 = elsewhere / "releases" / "v1"
    assert manifests.read(v1 / "manifest.json")["release"] == "v1"
    assert str(v1.resolve()) in safety.published_record().read_text()
    moved = env.tmp / "Moved" / "v1"                          # a copy moved anywhere else
    moved.parent.mkdir()
    os.rename(v1, moved)
    os.makedirs(v1)
    for p in ("manifest.json", "KICKS/fam/k1.wav"):
        (v1 / p).parent.mkdir(parents=True, exist_ok=True)
        (v1 / p).write_bytes((moved / p).read_bytes())
    man = manifests.read(v1 / "manifest.json")
    del man["release"]                                        # only the publish record knows v1
    (v1 / "manifest.json").write_text(json.dumps(man))
    (elsewhere / "releases" / "LATEST.txt").unlink()
    before = (_files(v1), _files(moved))
    for out in (v1, v1 / "KICKS", moved):
        res = _run(env, "build", "KICKS", "--out", str(out))
        assert res.exit_code == 1 and _says_release(res.output), (out, res.output)
    render = _render(env)
    import fourier.platforms as plat
    monkeypatch.setattr(plat, "mount_points", lambda: [v1])   # as a card, so the release guard decides
    res = _run(env, "sync", "m8_tracker", str(v1), "--from", str(render), "--delete")
    assert res.exit_code == 1 and _says_release(res.output), res.output
    assert (_files(v1), _files(moved)) == before


@pytest.mark.acceptance("A13")
def test_build_refuses_the_library(env):
    before = _files(env.home)
    for out in (env.lib / "Curated", env.lib, env.lib.parent):
        res = _run(env, "build", "KICKS", "--out", str(out))
        # "a library folder", not "library": the test's own tmp path spells library
        assert res.exit_code == 1 and "a library folder" in _flat(res.output), (out, res.output)
    assert _files(env.home) == before and not (env.lib / "Curated").exists()


def test_build_refuses_the_library_spelled_in_another_case(env, monkeypatch):
    from tests.test_safety import _ci_stat
    monkeypatch.setattr(guards, "_stat", _ci_stat)            # as APFS and FAT compare names
    monkeypatch.setattr(guards, "_case_insensitive", lambda d: True)
    res = _run(env, "build", "KICKS", "--out", str(env.home / "music" / "SAMPLES" / "Curated"))
    assert res.exit_code == 1 and "a library folder" in _flat(res.output), res.output
    assert not (env.home / "music" / "SAMPLES" / "Curated").exists()   # case-insensitive disks too


def test_build_out_a_file_is_refused_without_a_traceback(env):
    f = env.tmp / "notes.txt"
    f.write_text("mine")
    res = _run(env, "build", "KICKS", "--out", str(f))
    assert res.exit_code == 1 and "is a file" in _flat(res.output), res.output
    assert isinstance(res.exception, SystemExit) and f.read_text() == "mine"


def test_a_symlinked_master_keeps_next_and_prev_beside_the_link(env):
    from fourier.cli.build import _check_build_target
    real = _master(env.tmp / "Disk" / "Curated")
    link = env.home / "Music" / "FourierCurated"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(real)
    assert _check_build_target(str(link)) == str(link)       # .next/.prev go beside the link
    bad = env.lib / "Curated"                                 # a link inside the library: its
    bad.symlink_to(real)                                      # .next would land in the library
    with pytest.raises(SystemExit):
        _check_build_target(str(bad))


def test_swap_in_never_deletes_a_user_file(env):
    from fourier.cli.build import _swap_in
    m = _master(env.master, user=["KICKS/fam/mine.wav"])
    nxt = _master(Path(str(m) + ".next"))
    before = _files(m)
    with pytest.raises(SystemExit):
        _swap_in(str(nxt), str(m))
    assert _files(m) == before and nxt.exists() and not Path(str(m) + ".prev").exists()
    (m / "KICKS" / "fam" / "mine.wav").unlink()
    _swap_in(str(nxt), str(m))                                # nothing of the user's: goes ahead
    assert Path(str(m) + ".prev").exists() and not nxt.exists()


def test_swap_in_keeps_the_users_dot_folders(env):
    """.git or .stfolder in the master, which the files check doesn't count, and dot files
    (.gitignore, a worktree's .git file, .gitkeep): two builds keep them whole, and still
    clean the .DS_Store and "._" files beside Fourier's."""
    from fourier.cli.build import _swap_in
    m = _master(env.master, files=(("KICKS", "fam", "k1.wav"), ("KICKS", "fam", "k0.wav")))
    (m / ".git" / "objects").mkdir(parents=True)
    (m / ".git" / "config").write_text("[core]\n")
    (m / ".git" / "objects" / "ab").write_bytes(b"blob")
    (m / ".stfolder").mkdir()
    (m / "KICKS" / ".mine").mkdir()
    (m / "KICKS" / ".mine" / "notes.txt").write_text("mine")
    (m / ".gitignore").write_text("*.asd\n")
    (m / "KICKS" / ".gitkeep").write_text("")
    (m / "KICKS" / "fam" / ".stignore").write_text("x\n")
    (m / "KICKS" / "fam" / ".DS_Store").write_bytes(b"finder")
    (m / "KICKS" / "fam" / "._k1.wav").write_bytes(b"\x00\x05\x16\x07")
    mine = {k: v for k, v in _files(m).items() if k.startswith((".", "KICKS/."))
            or k.endswith(".stignore")}
    assert {".gitignore", "KICKS/.gitkeep", "KICKS/fam/.stignore"} <= set(mine)
    for files in ((("KICKS", "fam", "k0.wav"),), (("KICKS", "fam", "k2.wav"),)):
        _swap_in(str(_master(Path(str(m) + ".next"), files=files)), str(m))
        assert {k: v for k, v in _files(m).items() if k.startswith((".", "KICKS/.")) or k.endswith(".stignore")} == mine
        assert (m / ".stfolder").is_dir()
    assert not (m / "KICKS" / "fam" / ".DS_Store").exists()
    assert not (m / "KICKS" / "fam" / "._k1.wav").exists()
    assert sorted(p for p in _files(m) if p.endswith(".wav")) == ["KICKS/fam/k2.wav"]


@pytest.fixture
def folding(monkeypatch):
    """The master's disk folds case, as APFS and FAT do: fold(path, name) gives the folder at
    path a second spelling, a link the listings leave out, so it's found under either and
    listed under its own. Renaming it to that spelling swaps the two, as the disk would."""
    aliases: set[str] = set()
    key = lambda p: os.path.abspath(os.fspath(p))
    real_scandir, real_listdir, real_rename, real_rmdir = os.scandir, os.listdir, os.rename, os.rmdir

    class Listing:
        def __init__(self, it):
            self.it = it

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.it.close()

        def __iter__(self):
            return self

        def __next__(self):
            e = next(self.it)
            while key(e.path) in aliases:
                e = next(self.it)
            return e

        def close(self):
            self.it.close()

    def scandir(path="."):
        it = real_scandir(path)
        return it if isinstance(path, int) else Listing(it)

    def listdir(path="."):
        names = real_listdir(path)
        return names if isinstance(path, int) else [
            n for n in names if key(os.path.join(path, n)) not in aliases]

    def rename(src, dst, *a, **k):
        if key(dst) in aliases and os.path.samefile(src, dst):
            os.unlink(dst)
            aliases.discard(key(dst))
            real_rename(src, dst, *a, **k)
            os.symlink(os.path.basename(dst), src)
            aliases.add(key(src))
            return None
        return real_rename(src, dst, *a, **k)

    def rmdir(path, *a, **k):
        real_rmdir(path, *a, **k)                  # the folder goes under either spelling
        for x in [x for x in aliases if os.path.dirname(x) == os.path.dirname(key(path))
                  and os.readlink(x) == os.path.basename(key(path))]:
            os.unlink(x)
            aliases.discard(x)

    def fold(path, name):
        other = Path(path).with_name(name)
        other.symlink_to(Path(path).name)
        aliases.add(key(other))

    monkeypatch.setattr(os, "scandir", scandir)
    monkeypatch.setattr(os, "listdir", listdir)
    monkeypatch.setattr(os, "rename", rename)
    monkeypatch.setattr(os, "rmdir", rmdir)
    return fold


def _disk_folds_case(d) -> bool:
    probe = Path(d, "Fold-Probe")
    probe.mkdir()
    try:
        return Path(d, "fold-probe").exists()
    finally:
        probe.rmdir()


def _swap_a_folder_renamed_by_case(env, fold=None):
    """A master whose family folder is "Fam", and a build that names it "fam" and keeps k0,
    adds k2 and drops k1."""
    from fourier.cli.build import _swap_in
    m = _master(env.master, files=(("KICKS", "Fam", "k0.wav"), ("KICKS", "Fam", "k1.wav")))
    if fold:
        fold(m / "KICKS" / "Fam", "fam")
    nxt = _master(Path(str(m) + ".next"), files=(("KICKS", "fam", "k0.wav"), ("KICKS", "fam", "k2.wav")))
    want = _files(nxt)
    _swap_in(str(nxt), str(m))
    assert os.listdir(m / "KICKS") == ["fam"]
    assert sorted(os.listdir(m / "KICKS" / "fam")) == ["k0.wav", "k2.wav"]
    assert _files(m) == want


@pytest.mark.needs_case_sensitive_tmp
def test_a_folder_renamed_by_case_keeps_its_files_on_a_disk_that_folds_case(env, folding):
    """makedirs found "fam" as the old "Fam", the build's files went into it, and the clean-up
    then deleted them as files of "Fam" the build doesn't have: the folder takes the new case."""
    _swap_a_folder_renamed_by_case(env, folding)


def test_a_folder_renamed_by_case_on_this_disk(env):
    """The same on a real disk that folds case (macOS's APFS: the macOS CI job runs it)."""
    if not _disk_folds_case(env.tmp):
        pytest.skip("this disk keeps case apart")
    _swap_a_folder_renamed_by_case(env)


def test_a_folder_renamed_by_case_on_a_disk_that_keeps_case(env):
    """Where "Fam" and "fam" are two folders, the same swap leaves only the new one."""
    if _disk_folds_case(env.tmp):
        pytest.skip("this disk folds case")
    _swap_a_folder_renamed_by_case(env)


def test_a_swap_stopped_after_a_folder_renamed_by_case_is_finished_on_a_disk_that_keeps_case(
        env, monkeypatch):
    """Where "Fam" and "fam" are two folders, the old one stays until the clean-up: a swap
    stopped before it is finished by the next build, which renaming "Fam" broke (its files
    then looked like the user's)."""
    from fourier.cli.build import _check_build_target, _swap_in
    if _disk_folds_case(env.tmp):
        pytest.skip("this disk folds case")
    m = _master(env.master, files=(("KICKS", "Fam", "k0.wav"), ("KICKS", "Fam", "k1.wav")))
    nxt = _master(Path(str(m) + ".next"), files=(("KICKS", "fam", "k0.wav"), ("KICKS", "fam", "k2.wav")))
    man = json.loads((nxt / "manifest.json").read_text())
    man["generated"] = "2000-01-03T00:00:00Z"
    (nxt / "manifest.json").write_text(json.dumps(man))
    want = _files(nxt)
    with monkeypatch.context() as mp:
        _stop_at(mp, "k2.wav")
        with pytest.raises(KeyboardInterrupt):
            _swap_in(str(nxt), str(m))
    assert (m / "KICKS" / "Fam" / "k1.wav").exists()
    _check_build_target(str(m))
    assert _files(m) == want


# (the master's files, the build's): one sound each, whose bytes are its number
RENAMES = {
    "case": ({"Fam/Kick.wav": 1}, {"fam/kick.wav": 1}),
    "accent": ({"Caf\u00e9/\u00e9.wav": 1}, {"Cafe\u0301/e\u0301.wav": 1}),
    "accent back": ({"Cafe\u0301/e\u0301.wav": 1}, {"Caf\u00e9/\u00e9.wav": 1}),
    "accent and case": ({"B\u00e9b\u00e9/\u00e9.wav": 1}, {"BE\u0301BE\u0301/E\u0301.wav": 1}),
    "sharp s": ({"Stra\u00dfe/ma\u00df.wav": 1}, {"Strasse/mass.wav": 1}),
    "capital sharp s": ({"f/ma\u00df.wav": 1}, {"f/MA\u1e9e.wav": 1}),
    "dotted I": ({"\u0130/\u0130.wav": 1}, {"i\u0307/i\u0307.wav": 1}),
    "new sound too": ({"f/\u00e9.wav": 1, "f/K.wav": 2}, {"f/e\u0301.wav": 3, "f/k.wav": 4}),
    "crossed case": ({"f/A.wav": 1, "f/b.wav": 2}, {"f/a.wav": 2, "f/B.wav": 1}),
    "crossed accent": ({"f/\u00e9.wav": 1, "f/u\u0308.wav": 2}, {"f/e\u0301.wav": 2, "f/\u00fc.wav": 1}),
    "crossed folders": ({"A/k.wav": 1, "\u00e9/k.wav": 2}, {"a/k.wav": 2, "e\u0301/k.wav": 1}),
}


def _sounds(root, sounds, when):
    m = _master(root, files=[("KICKS", *rel.split("/")) for rel in sounds])
    for rel, n in sounds.items():
        (m / "KICKS" / rel).write_bytes(b"sound %d" % n)
    man = json.loads((m / "manifest.json").read_text())
    (m / "manifest.json").write_text(json.dumps({**man, "generated": when}))
    return m


def _swap_stopped_at(monkeypatch, m, nxt, k) -> bool:
    """Put nxt in place, stopped (as Ctrl-C does) before its k-th change to a file or folder, and
    finish it as the next build does. False when the swap made no more than k changes."""
    from fourier.cli import build as B
    left = [k]

    def stops(real):
        def call(*a, **kw):
            if not left[0]:
                raise KeyboardInterrupt
            left[0] -= 1
            return real(*a, **kw)
        return call
    try:
        with monkeypatch.context() as mp:
            for name in ("rename", "replace", "link", "remove", "rmdir"):
                mp.setattr(os, name, stops(getattr(os, name)))
            B._swap_in(str(nxt), str(m))
        return False
    except KeyboardInterrupt:
        pass
    if B.pending_swap(str(m)):
        B._check_build_target(str(m))
    elif nxt.exists() and any(nxt.iterdir()):      # stopped before it began
        B._swap_in(str(nxt), str(m))
    return True


@pytest.mark.parametrize("what", RENAMES)
def test_every_sound_survives_a_rename_the_disk_may_not_see(env, monkeypatch, what):
    """Names that differ only in case, in how an accent is stored, or as "ß" and "ss" do: one
    name on APFS, two on most Linux disks. The master ends as the build either way, spelled as
    the build spells it, wherever the swap is stopped before the next build finishes it."""
    old, new = RENAMES[what]
    k, stopped = 0, True
    while stopped:
        top = env.tmp / f"stop{k}"
        m = _sounds(top / "M", old, "2000-01-02T00:00:00Z")
        nxt = _sounds(top / "M.next", new, "2000-01-03T00:00:00Z")
        before, want = _files(m), _files(nxt)
        stopped = _swap_stopped_at(monkeypatch, m, nxt, k)
        assert _files(m) == want, f"stopped before change {k}"
        assert _files(top / "M.prev") == before, f"stopped before change {k}"
        k += 1
    assert k > 5


def test_a_renamed_sound_linked_to_another_leaves_the_other_alone(env):
    """Two names of the master can be links to one file: only the one the disk takes for the new
    spelling is renamed."""
    from fourier.cli.build import _swap_in
    m = _sounds(env.master, {"f/A.wav": 1, "f/\u00e9.wav": 1}, "2000-01-02T00:00:00Z")
    (m / "KICKS" / "f" / "\u00e9.wav").unlink()
    os.link(m / "KICKS" / "f" / "A.wav", m / "KICKS" / "f" / "\u00e9.wav")
    nxt = _sounds(Path(str(m) + ".next"), {"f/A.wav": 1, "f/e\u0301.wav": 1}, "2000-01-03T00:00:00Z")
    want = _files(nxt)
    _swap_in(str(nxt), str(m))
    assert _files(m) == want


@pytest.mark.needs_case_sensitive_tmp
@pytest.mark.parametrize("fam, name", [("Caf\u00e9", "e\u0301.wav"), ("Cafe\u0301", "\u00e9.wav")],
                         ids=["file", "folder"])
def test_a_name_changing_only_in_unicode_form_keeps_its_sound_on_a_disk_that_folds(
        env, folding, fam, name):
    """The new spelling matched the old one, which the clean-up then deleted as dropped."""
    from fourier.cli.build import _swap_in
    m = _master(env.master, files=(("KICKS", "Caf\u00e9", "\u00e9.wav"),))
    old = m / "KICKS" / "Caf\u00e9"
    if fam == old.name:
        folding(old / "\u00e9.wav", name)
    else:
        folding(old, fam)
    nxt = _master(Path(str(m) + ".next"), files=(("KICKS", fam, name),))
    _swap_in(str(nxt), str(m))
    assert os.listdir(m / "KICKS") == [fam] and os.listdir(m / "KICKS" / fam) == [name]
    assert (m / "KICKS" / fam / name).read_bytes() == f"KICKS/{name}".encode()


def test_two_names_that_differ_only_in_case_both_stay_on_a_disk_that_keeps_case(env):
    """The second one put in place removed the first."""
    from fourier.cli.build import _swap_in
    if _disk_folds_case(env.tmp):
        pytest.skip("this disk folds case")
    m = _sounds(env.master, {"f/Kick.wav": 1}, "2000-01-02T00:00:00Z")
    nxt = _sounds(Path(str(m) + ".next"), {"f/Kick.wav": 1, "f/kick.wav": 2}, "2000-01-03T00:00:00Z")
    want = _files(nxt)
    _swap_in(str(nxt), str(m))
    assert _files(m) == want


def _old_and_new(env):
    """A master (k1) and a verified build in .next that drops k1 and adds k2."""
    m = _master(env.master, files=(("KICKS", "fam", "k1.wav"), ("KICKS", "fam", "k0.wav")))
    nxt = _master(Path(str(m) + ".next"), files=(("KICKS", "fam", "k0.wav"), ("KICKS", "fam", "k2.wav")))
    man = json.loads((nxt / "manifest.json").read_text())
    man["generated"] = "2000-01-03T00:00:00Z"
    (nxt / "manifest.json").write_text(json.dumps(man))
    return m, nxt, _files(m), _files(nxt)


def _stop_at(monkeypatch, name):
    """Stop the swap (as Ctrl-C does) when it's about to put `name` in place."""
    real = os.replace

    def replace(src, dst, *a, **k):
        if str(dst).endswith(name):
            raise KeyboardInterrupt
        return real(src, dst, *a, **k)
    monkeypatch.setattr(os, "replace", replace)


def test_a_swap_that_stops_is_finished_by_the_next_build(env, monkeypatch):
    from fourier.cli.build import _check_build_target, _swap_in
    m, nxt, old, new = _old_and_new(env)
    with monkeypatch.context() as mp:
        _stop_at(mp, "k2.wav")
        with pytest.raises(KeyboardInterrupt):
            _swap_in(str(nxt), str(m))
    assert _check_build_target(str(m)) == str(m)              # finished, never "didn't make"
    assert _files(m) == new and not nxt.exists()
    assert _files(Path(str(m) + ".prev")) == old


def test_a_swap_an_earlier_version_left_half_way_is_finished(env):
    """An earlier version replaced manifest.json first and left no record."""
    from fourier.cli.build import _check_build_target
    m, nxt, old, new = _old_and_new(env)
    import shutil
    shutil.copytree(m, Path(str(m) + ".prev"))
    os.remove(m / "manifest.json")
    os.link(nxt / "manifest.json", m / "manifest.json")      # the new manifest, the old files
    assert _check_build_target(str(m)) == str(m)
    assert _files(m) == new and not nxt.exists()


def test_a_swap_that_cant_be_finished_names_the_way_back(env, monkeypatch):
    from fourier.cli.build import _swap_in
    m, nxt, old, new = _old_and_new(env)
    with monkeypatch.context() as mp:
        _stop_at(mp, "k2.wav")
        with pytest.raises(KeyboardInterrupt):
            _swap_in(str(nxt), str(m))
    (nxt / "KICKS" / "fam" / "k2.wav").unlink()              # the new build lost a file
    before = _files(m)
    res = _run(env, "build", "KICKS", "--out", str(m))
    out = _flat(res.output)
    assert res.exit_code == 1 and "can't be finished" in out and ".prev" in out, out
    assert "didn't make" not in out and _files(m) == before


@pytest.mark.parametrize("prev_left", ["empty", "part", "whole"])
def test_a_swap_that_stopped_while_copying_to_prev_never_points_at_prev(env, monkeypatch, prev_left):
    """Stopped while the master was being copied to .prev, the master is unchanged and .prev
    may be unfinished. When .next has since lost a file, the advice never says to restore
    .prev: the master is unchanged, the swap is dropped (an unfinished .prev with it) and the
    build goes ahead."""
    import shutil
    from fourier.cli.build import SWAP_MARK, _swap_in
    m, nxt, old, new = _old_and_new(env)
    prev = Path(str(m) + ".prev")
    real = shutil.copytree

    def stops(src, dst, *a, **k):
        if Path(src) != m:                                  # copytree's own calls for subfolders
            return real(src, dst, *a, **k)
        if prev_left == "whole":
            real(src, dst, *a, **k)                         # the copy finished, the mark not yet moved
        else:
            os.makedirs(dst)
            if prev_left == "part":
                (Path(dst) / "KICKS").mkdir()
                shutil.copy2(Path(src) / "KICKS" / "fam" / "k1.wav", Path(dst) / "KICKS" / "k1.wav")
        raise KeyboardInterrupt
    with monkeypatch.context() as mp:
        mp.setattr(shutil, "copytree", stops)
        with pytest.raises(KeyboardInterrupt):
            _swap_in(str(nxt), str(m))
    assert _files(m) == old and json.loads((nxt / SWAP_MARK).read_text())["stage"] == "snapshot"
    (nxt / "KICKS" / "fam" / "k2.wav").unlink()              # the new build lost a file
    res = _run(env, "build", "KICKS", "--out", str(m), "--no-scan")
    out = _flat(res.output)
    assert f"{m} is unchanged" in out and f"rename {prev}" not in out and "go back" not in out, out
    assert _files(m) == old                                   # the swap never touched it
    assert not (nxt / SWAP_MARK).exists()                     # dropped: nothing pending
    assert prev.exists() == (prev_left == "whole"), out
    if prev_left == "whole":
        assert _files(prev) == old


@pytest.mark.parametrize("left_out", [("loops.csv", "phrases.csv"), ("CHANGELOG.md",)])
@pytest.mark.parametrize("stage", ["snapshot", "sync"])
def test_a_swap_whose_build_doesnt_write_a_file_the_master_has_is_finished(env, monkeypatch, stage, left_out):
    """A build may leave out files the master has from an earlier build (loops.csv and
    phrases.csv; a home with no archived build writes no CHANGELOG.md). A swap of it that
    stopped is finished: only a file the build held when its swap began counts as lost."""
    import shutil
    from fourier.cli.build import _swap_in, pending_swap
    m, nxt, old, new = _old_and_new(env)
    for f in left_out:
        (m / f).write_text("old " + f)
    real = shutil.copytree

    def stops(src, dst, *a, **k):
        if Path(src) != m:
            return real(src, dst, *a, **k)
        os.makedirs(dst)
        raise KeyboardInterrupt
    with monkeypatch.context() as mp:
        if stage == "sync":
            _stop_at(mp, "k2.wav")                           # Ctrl-C while the master is updated
        else:
            mp.setattr(shutil, "copytree", stops)            # ... while it's copied to .prev
        with pytest.raises(KeyboardInterrupt):
            _swap_in(str(nxt), str(m))
    assert pending_swap(str(m)) == stage
    res = _run(env, "build", "KICKS", "--out", str(m), "--no-scan")
    out = _flat(res.output)
    assert "finishing that first" in out and "can't be finished" not in out, out
    assert _files(m) == new and not nxt.exists()


def test_a_file_the_build_held_when_its_swap_began_counts_when_lost(env, monkeypatch):
    from fourier.cli.build import _swap_in
    m, nxt, old, new = _old_and_new(env)
    (nxt / "loops.csv").write_text("new loops")
    with monkeypatch.context() as mp:
        _stop_at(mp, "k2.wav")
        with pytest.raises(KeyboardInterrupt):
            _swap_in(str(nxt), str(m))
    (nxt / "loops.csv").unlink()
    res = _run(env, "build", "KICKS", "--out", str(m), "--no-scan")
    out = _flat(res.output)
    assert res.exit_code == 1 and "can't be finished" in out and "loops.csv" in out, out


@pytest.mark.parametrize("mark", ["snapshot", "sync"])
def test_a_stop_while_a_swap_mark_is_written_says_what_happened(env, monkeypatch, mark):
    """Stopped before a stage's mark is on disk, the message names the stage before it: no
    mark yet means nothing for the next build to finish, and the master is untouched until the
    sync mark is written."""
    from fourier.cli.build import SWAP_MARK, _swap_in
    from fourier.cli import build as B
    m, nxt, old, new = _old_and_new(env)
    real = os.replace

    def replace(src, dst, *a, **k):
        if str(dst).endswith(SWAP_MARK) and (mark == "snapshot" or (nxt / SWAP_MARK).exists()):
            raise KeyboardInterrupt
        return real(src, dst, *a, **k)
    said = []
    monkeypatch.setattr(B.console, "print", lambda *a, **k: said.append(" ".join(map(str, a))))
    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", replace)
        with pytest.raises(KeyboardInterrupt):
            _swap_in(str(nxt), str(m))
    out = _flat(" ".join(said))
    assert _files(m) == old and "only partly in place" not in out, out
    assert ("finishes putting it in place" in out) == (mark == "sync"), out


def test_a_folder_of_the_users_at_prev_stops_the_swap_before_it_starts(env):
    """A .prev that isn't a Fourier build stops the swap before its mark is written, so the
    next build has no swap to finish and never removes that folder."""
    from fourier.cli.build import SWAP_MARK, _check_build_target, _swap_in
    m, nxt, old, new = _old_and_new(env)
    prev = Path(str(m) + ".prev")
    (prev / "mine").mkdir(parents=True)
    (prev / "mine" / "notes.txt").write_text("mine")
    with pytest.raises(SystemExit):
        _swap_in(str(nxt), str(m))
    assert not (nxt / SWAP_MARK).exists()
    _check_build_target(str(m))
    assert (prev / "mine" / "notes.txt").read_text() == "mine" and _files(m) == old


def test_an_earlier_versions_half_swap_never_removes_files_written_beside_the_manifest(env):
    """An earlier version's removal of .next can stop after removing a category's
    _manifest.json or CHANGELOG.md and none of the listed audio. Finishing the swap from that
    .next would remove them from the master, so it isn't taken for a half swap."""
    import shutil
    from fourier.cli.build import _check_build_target, pending_swap
    m, nxt, old, new = _old_and_new(env)
    for f in ("KICKS/_manifest.json", "CHANGELOG.md", "loops.csv", "phrases.csv"):
        (nxt / f).write_text(f)
    shutil.copytree(m, Path(str(m) + ".prev"))
    shutil.rmtree(m)
    shutil.copytree(nxt, m)                                   # the old version's sync finished
    for gone in ("KICKS/_manifest.json", "CHANGELOG.md", "loops.csv", "phrases.csv"):
        (nxt / gone).unlink()                                 # then its rmtree(.next) stopped
        assert pending_swap(str(m)) is None, gone
        before = _files(m)
        _check_build_target(str(m))
        assert _files(m) == before
        (nxt / gone).write_text(gone)
    assert pending_swap(str(m)) == "sync"                     # whole again: finished as before


def test_a_finish_that_keeps_failing_names_the_error_to_fix(env, monkeypatch):
    """A permission error while the master is put in place says to fix it: building again
    without that fails the same way, so the advice never stops at "the next build finishes it"."""
    from fourier.cli.build import _swap_in
    m, nxt, old, new = _old_and_new(env)
    real = os.replace

    def denied(src, dst, *a, **k):
        if str(dst).endswith("k2.wav"):
            raise PermissionError(13, "Permission denied", str(dst))
        return real(src, dst, *a, **k)
    monkeypatch.setattr(os, "replace", denied)
    for first in (True, False):
        if first:
            with pytest.raises(SystemExit):
                _swap_in(str(nxt), str(m))
            continue
        res = _run(env, "build", "KICKS", "--out", str(m), "--no-scan")
        out = _flat(res.output)
        assert res.exit_code == 1 and f"can't write in {m / 'KICKS' / 'fam'}" in out, out
        assert "Make that folder writable for you, then run `fourier build`" in out, out
        assert "The next `fourier build` finishes" not in out, out
    monkeypatch.setattr(os, "replace", real)                   # fixed: the next build finishes it
    from fourier.cli.build import _check_build_target
    _check_build_target(str(m))
    assert _files(m) == new and not nxt.exists()


def test_a_whole_build_left_in_next_after_its_swap_is_never_synced_again(env):
    """.next whose manifest the master already has, but missing files (its removal stopped):
    nothing is removed from the master."""
    from fourier.cli.build import _check_build_target
    m, nxt, old, new = _old_and_new(env)
    import shutil
    shutil.rmtree(m)
    shutil.copytree(nxt, m)
    (nxt / "KICKS" / "fam" / "k2.wav").unlink()
    _check_build_target(str(m))
    assert _files(m) == new


def test_a_swap_that_stopped_while_removing_next_only_removes_it(env, monkeypatch):
    from fourier.cli.build import _check_build_target, _swap_in
    import shutil
    m, nxt, old, new = _old_and_new(env)
    with monkeypatch.context() as mp:
        mp.setattr(shutil, "rmtree", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
        with pytest.raises(KeyboardInterrupt):
            _swap_in(str(nxt), str(m))
    assert nxt.exists() and _files(m) == new
    _check_build_target(str(m))
    assert not nxt.exists() and _files(m) == new


def test_render_waits_for_a_swap_that_stopped(env, monkeypatch):
    from fourier.cli.build import _swap_in
    m, nxt, old, new = _old_and_new(env)
    with monkeypatch.context() as mp:
        _stop_at(mp, "k2.wav")
        with pytest.raises(KeyboardInterrupt):
            _swap_in(str(nxt), str(m))
    for args in (["render", "m8_tracker", "--out", str(env.tmp / "R")], ["publish"]):
        res = _run(env, *args)
        assert res.exit_code == 1 and "finishes that first" in _flat(res.output), res.output
    assert not (env.tmp / "R").exists() and not (env.pub / "releases").exists()


def test_next_and_prev_must_be_fourier_builds(env, tmp_path):
    from fourier.cli.build import _check_own
    d = tmp_path / "M.prev"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"name": "someone else's"}))
    with pytest.raises(SystemExit):
        _check_own(str(d))
    (d / "manifest.json").write_text(json.dumps({"fourier_manifest": 2}))
    _check_own(str(d))
    (tmp_path / "file.next").write_text("x")
    with pytest.raises(SystemExit):
        _check_own(str(tmp_path / "file.next"))


# ---------------------------------------------------------------------------
# fourier sync [--delete]
# ---------------------------------------------------------------------------
def _render(env, files=("01_KICKS/a.wav", "01_KICKS/b.wav", "02_SNARES/c.wav"), name="render"):
    r = env.tmp / name
    if r.exists():
        import shutil
        shutil.rmtree(r)
    r.mkdir()
    for f in files:
        (r / f).parent.mkdir(parents=True, exist_ok=True)
        (r / f).write_bytes(f.encode())
    from fourier.packs.render import write_render_marker
    write_render_marker(r, "m8_tracker")                      # a finished render
    return r


@pytest.fixture
def no_rsync(monkeypatch):
    """sync in Python, as on a system without rsync."""
    import fourier.platforms as plat
    real = plat.shutil.which
    monkeypatch.setattr(plat.shutil, "which", lambda n, *a, **k: None if n == "rsync" else real(n, *a, **k))


def test_sync_refuses_a_linked_folder_on_the_card(env, no_rsync):
    """A folder on the card that's a link to one elsewhere: the sync stops before it copies
    anything, and the files the link opens are as they were."""
    r = _render(env)
    vol = env.tmp / "CARD"
    card = vol / "Samples" / "Fourier"
    card.mkdir(parents=True)
    mine = env.tmp / "elsewhere" / "MyKicks"
    mine.mkdir(parents=True)
    (mine / "a.wav").write_bytes(b"USER AUDIO")
    os.symlink(mine, card / "01_KICKS")
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r))
    assert res.exit_code == 1 and "is a link to" in _flat(res.output), res.output
    assert "Nothing was copied" in _flat(res.output)
    assert _files(mine) == {"a.wav": b"USER AUDIO"}
    assert not (card / "02_SNARES").exists()


def test_a_sync_copy_never_writes_outside_the_card(tmp_path):
    """copy_file_whole with inside: a folder that opens outside it (a link made after the
    plan) stops the copy before a byte is written."""
    import fourier.platforms as plat
    card, away = tmp_path / "card", tmp_path / "away"
    card.mkdir()
    away.mkdir()
    (away / "a.wav").write_bytes(b"mine")
    os.symlink(away, card / "01_KICKS")
    (tmp_path / "src.wav").write_bytes(b"render")
    for dst in (card / "01_KICKS" / "a.wav", card / "01_KICKS" / "new" / "b.wav"):
        with pytest.raises(safety.UnsafePath, match="outside the card folder"):
            plat.copy_file_whole(tmp_path / "src.wav", dst, ".fourier-tmp", card)
    assert _files(away) == {"a.wav": b"mine"}
    plat.copy_file_whole(tmp_path / "src.wav", card / "02_SNARES" / "c.wav", ".fourier-tmp", card)
    assert (card / "02_SNARES" / "c.wav").read_bytes() == b"render"


def test_sync_delete_refuses_a_user_file_on_the_card(env, no_rsync):
    r = _render(env)
    vol = env.tmp / "CARD"
    card = vol / "Samples" / "Fourier"
    (card / "01_KICKS").mkdir(parents=True)
    (card / "01_KICKS" / "mine.wav").write_bytes(b"mine")
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--delete", "--preview")
    assert res.exit_code == 1 and "01_KICKS/mine.wav" in _flat(res.output), res.output
    assert _files(card) == {"01_KICKS/mine.wav": b"mine"}


def test_sync_prunes_what_earlier_syncs_put_there_in_python(env, no_rsync):
    r = _render(env)
    vol = env.tmp / "CARD"
    card = vol / "Samples" / "Fourier"
    vol.mkdir()
    assert _run(env, "sync", "m8_tracker", str(vol), "--from", str(r)).exit_code == 0
    r = _render(env, files=("01_KICKS/a.wav", "02_SNARES/c.wav"))
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r))      # b stays on the card
    assert res.exit_code == 0 and (card / "01_KICKS" / "b.wav").exists(), res.output
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--delete", "--preview")
    assert res.exit_code == 0, res.output
    assert set(_files(card)) == {"01_KICKS/a.wav", "02_SNARES/c.wav", safety.CARD_MARK}
    assert safety.synced_files("m8_tracker", card, vol) == {"01_KICKS/a.wav", "02_SNARES/c.wav"}


def test_a_record_from_another_card_is_not_trusted(env, no_rsync):
    r = _render(env)
    a, b = env.tmp / "CARD_A", env.tmp / "CARD_B"
    a.mkdir()
    assert _run(env, "sync", "m8_tracker", str(a), "--from", str(r)).exit_code == 0
    import shutil
    shutil.copytree(a / "Samples", b / "Samples", ignore=shutil.ignore_patterns(safety.CARD_MARK))
    r = _render(env, files=("01_KICKS/a.wav",))
    before = _files(b)
    res = _run(env, "sync", "m8_tracker", str(b), "--from", str(r), "--delete", "--preview")
    assert res.exit_code == 1 and "01_KICKS/b.wav" in _flat(res.output), res.output
    assert _files(b) == before
    assert _run(env, "sync", "m8_tracker", str(a), "--from", str(r), "--delete", "--preview").exit_code == 0


def test_a_copy_that_stops_half_way_leaves_its_files_recorded(env, no_rsync, monkeypatch):
    import fourier.platforms as plat
    r = _render(env, files=("01_KICKS/a.wav", "01_KICKS/b.wav"))
    vol = env.tmp / "CARD"
    card = vol / "Samples" / "Fourier"
    vol.mkdir()

    real = plat.copy_file_whole

    def half(src, dst, *a):                     # a.wav is copied, then the card goes
        if Path(dst).name == "b.wav":
            raise OSError("card removed")
        real(src, dst, *a)
    with monkeypatch.context() as mp:
        mp.setattr(plat, "copy_file_whole", half)
        res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r))
    assert res.exit_code == 1, res.output
    r = _render(env, files=("01_KICKS/b.wav",))               # the next version retired a.wav
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--delete", "--preview")
    assert res.exit_code == 0, res.output
    assert set(_files(card)) == {"01_KICKS/b.wav", safety.CARD_MARK}


@pytest.mark.parametrize("left", ["previous aside", "finished beside"])
def test_sync_puts_a_render_stopped_between_its_renames_in_place(env, no_rsync, left):
    from fourier.packs.render import _beside
    r = _render(env, files=("01_KICKS/a.wav",))
    if left == "previous aside":
        os.rename(r, _beside(r, "old"))
    else:                                       # the finished render never got moved in
        os.rename(r, _beside(r, "partial"))
    vol = env.tmp / "CARD"
    vol.mkdir()
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--dry-run")
    assert res.exit_code == 1 and "without --dry-run" in _flat(res.output), res.output
    assert not r.exists()                       # a dry run changes nothing
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r))
    assert res.exit_code == 0, res.output
    said = _flat(res.output)
    assert ("previous render is back at" if left == "previous aside" else "finished render is now at") in said
    assert (vol / "Samples" / "Fourier" / "01_KICKS" / "a.wav").read_bytes() == b"01_KICKS/a.wav"
    assert sorted(p.name for p in r.parent.iterdir() if p.name.startswith((".render", "render"))) == ["render"]


def _synced(env, files=("01_KICKS/a.wav", "01_KICKS/b.wav")):
    """A render synced once to a card: (render, volume, card folder)."""
    r = _render(env, files=files)
    vol = env.tmp / "CARD"
    vol.mkdir(exist_ok=True)
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r))
    assert res.exit_code == 0, res.output
    return r, vol, vol / "Samples" / "Fourier"


def test_a_preview_on_a_device_that_locks_its_paths_is_said_and_deletes_only_when_asked(
        env, no_rsync):
    """Songs on the M8 load samples by path, and the next build can move a preview's: a sync
    of one warns, and --delete from one refuses unless --preview."""
    from fourier.packs.render import write_render_marker
    r = _render(env, files=("01_KICKS/fam/a.wav",))
    vol = env.tmp / "CARD"
    vol.mkdir()
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r))
    out = _flat(res.output)
    assert res.exit_code == 0 and "WARNING" in out and "preview of the master" in out, out
    assert "`fourier render m8_tracker --release v1`" in out, out
    card = vol / "Samples" / "Fourier"
    before = _files(card)
    r = _render(env, files=("01_KICKS/fam-x/a.wav",))         # the next build moved it
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--delete")
    out = _flat(res.output)
    assert res.exit_code == 1 and "Nothing was copied" in out and "--preview" in out, out
    assert _files(card) == before
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--delete", "--preview")
    assert res.exit_code == 0 and "WARNING" not in _flat(res.output), res.output
    assert [k for k in _files(card) if k.endswith(".wav")] == ["01_KICKS/fam-x/a.wav"]
    write_render_marker(r, "m8_tracker", release="v1")       # a release's render: neither
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--delete")
    assert res.exit_code == 0 and "WARNING" not in _flat(res.output), res.output


def test_a_twin_gone_or_listed_decomposed_is_swept_without_a_stop(env, no_rsync, monkeypatch):
    """On a real exFAT card the sync stopped with a bug report: "._Café_X.wav doesn't exist".
    macOS removes a "._" twin itself when the file beside it is replaced, and lists an exFAT name
    decomposed while it looks names up precomposed. A twin already gone is swept; one listed
    decomposed is removed under its precomposed spelling."""
    import unicodedata
    r = _render(env, files=("01_KICKS/fam/Caf\u00e9.wav",))
    vol = env.tmp / "CARD"
    vol.mkdir()
    fam = vol / "Samples" / "Fourier" / "01_KICKS" / "fam"

    def junk(plan):                             # as the card lists it
        if fam.is_dir():
            (fam / "._Caf\u00e9.wav").write_bytes(b"\x00\x05\x16\x07")
        return ["01_KICKS/fam/" + unicodedata.normalize("NFD", "._Caf\u00e9.wav"),
                "01_KICKS/fam/._gone.wav"]
    monkeypatch.setattr(safety.SyncPlan, "junk", junk)
    listdir = os.listdir

    def listed(path="."):                       # the card lists the folder's names decomposed
        names = listdir(path)
        return [unicodedata.normalize("NFD", n) for n in names] if Path(path) == fam else names
    monkeypatch.setattr(cardmod.os, "listdir", listed)
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--preview")
    assert res.exit_code == 0, res.output
    assert not (fam / "._Caf\u00e9.wav").exists() and (fam / "Caf\u00e9.wav").is_file()


def test_two_render_names_a_card_opens_as_one_stop_the_sync(env, no_rsync):
    """A render made on a disk that minds case can hold Kick_Z.wav and KICK_Z.wav: a card opens
    them as one file, so the sync names both and copies nothing. Kiss_Z.wav and Kiß_Z.wav, which
    FAT and exFAT keep apart, are two files on the card."""
    vol = env.tmp / "CARD"
    vol.mkdir()
    for pair in (("Kick_Z.wav", "KICK_Z.wav"), ("Kiss_Z.wav", "Ki\u00df_Z.wav")):
        r = _render(env, files=tuple(f"01_KICKS/fam/{n}" for n in pair))
        if len(list((r / "01_KICKS" / "fam").iterdir())) < 2:
            pytest.skip("the render's own disk opens the two names as one file (a Mac's APFS)")
    r = _render(env, files=("01_KICKS/fam/Kick_Z.wav", "01_KICKS/fam/KICK_Z.wav"))
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--preview")
    out = _flat(res.output)
    assert res.exit_code == 1 and "KICK_Z.wav" in out and "Kick_Z.wav" in out, out
    assert "Nothing was copied" in out and not list(vol.rglob("*.wav"))
    r = _render(env, files=("01_KICKS/fam/Kiss_Z.wav", "01_KICKS/fam/Ki\u00df_Z.wav"))
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--preview")
    assert res.exit_code == 0, res.output
    assert sorted(p.name for p in vol.rglob("*.wav")) == ["Kiss_Z.wav", "Ki\u00df_Z.wav"]


def test_the_twin_macos_leaves_beside_the_card_folder_goes(env, no_rsync, monkeypatch):
    """Samples/._Fourier, the twin of the M8's card folder, is Fourier's; the user's twins and
    the one beside Samples (the card's folder) stay."""
    from . import squid_module_sim as sim
    r = _render(env, files=("01_KICKS/fam/a.wav",))
    vol = env.tmp / "CARD"
    vol.mkdir()
    (vol / "._Mine.wav").write_bytes(b"theirs")
    sim.apple_double(monkeypatch, vol)
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--preview")
    assert res.exit_code == 0, res.output
    assert sorted(p.relative_to(vol).as_posix() for p in vol.rglob("._*")) == ["._Mine.wav", "._Samples"]


def _rerender(r, rel, data):
    import time
    from fourier.packs.render import write_render_marker
    time.sleep(1.05)                                          # a newer file, as a later render writes
    (r / rel).write_bytes(data)
    write_render_marker(r, "m8_tracker")


def _device_edit(card, rel):
    """What the device does when it saves slice points: the same WAV, a chunk longer."""
    p = card / rel
    p.write_bytes(p.read_bytes() + b"cue \x04\x00\x00\x00edit")
    os.utime(p, (p.stat().st_atime, p.stat().st_mtime + 30))
    return p.read_bytes()


@pytest.mark.acceptance("A17")
@pytest.mark.parametrize("marker", [None, "m8_tracker\n", "m8_tracker (unfinished)\n", "changed"])
def test_sync_refuses_a_render_that_didnt_finish(env, no_rsync, marker):
    r, vol, card = _synced(env)
    before = _files(card)
    (r / "01_KICKS" / "a.wav").write_bytes(b"")               # what a full disk leaves
    if marker is None:
        (r / ".fourier-render").unlink()
    elif marker != "changed":
        (r / ".fourier-render").write_text(marker)
    for extra in ([], ["--delete"]):
        res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), *extra)
        out = _flat(res.output)
        assert res.exit_code == 1 and "fourier render m8_tracker" in out, out
    assert _files(card) == before


@pytest.mark.acceptance("A17")
def test_sync_keeps_a_file_the_device_changed(env, no_rsync):
    r, vol, card = _synced(env)
    edited = _device_edit(card, "01_KICKS/a.wav")
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r))
    out = _flat(res.output)
    assert res.exit_code == 0 and "1 file(s) changed on the card" in out and "01_KICKS/a.wav" in out, out
    assert (card / "01_KICKS" / "a.wav").read_bytes() == edited
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r))   # and on every later sync
    assert res.exit_code == 0 and (card / "01_KICKS" / "a.wav").read_bytes() == edited


def test_sync_keeps_a_file_changed_on_the_card_and_in_the_render(env, no_rsync):
    r, vol, card = _synced(env)
    edited = _device_edit(card, "01_KICKS/a.wav")
    _rerender(r, "01_KICKS/a.wav", b"new audio")
    _rerender(r, "01_KICKS/b.wav", b"new b")
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r))
    out = _flat(res.output)
    assert res.exit_code == 1 and "in the render too" in out and "--overwrite-changed" in out, out
    assert (card / "01_KICKS" / "a.wav").read_bytes() == edited
    assert (card / "01_KICKS" / "b.wav").read_bytes() == b"new b"      # unchanged on the card: copied
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--overwrite-changed")
    assert res.exit_code == 0, res.output
    assert (card / "01_KICKS" / "a.wav").read_bytes() == b"new audio"


def test_a_device_edit_after_a_stopped_copy_stays_kept_on_later_syncs(env, no_rsync, monkeypatch):
    """A copy that stops right after writing a file leaves it recorded as pending. When the
    device then changes it, every later sync keeps it as the device's edit of the render's
    file: never a conflict that suggests --overwrite-changed."""
    import fourier.platforms as plat
    r, vol, card = _synced(env)
    _rerender(r, "01_KICKS/a.wav", b"new audio")
    real = plat.copy_file_whole

    def stops_after(src, dst, *a):              # a.wav is copied, then the sync is stopped
        real(src, dst, *a)
        raise OSError("card removed")
    with monkeypatch.context() as mp:
        mp.setattr(plat, "copy_file_whole", stops_after)
        assert _run(env, "sync", "m8_tracker", str(vol), "--from", str(r)).exit_code == 1
    assert (card / "01_KICKS" / "a.wav").read_bytes() == b"new audio"
    edited = _device_edit(card, "01_KICKS/a.wav")
    for _ in range(3):
        res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r))
        out = _flat(res.output)
        assert res.exit_code == 0 and "1 file(s) changed on the card" in out, out
        assert "--overwrite-changed" not in out, out
        assert (card / "01_KICKS" / "a.wav").read_bytes() == edited


def test_sync_delete_refuses_a_new_only_folder_or_another_devices_render(env, no_rsync):
    """A --new-only folder holds a release's new files only: --delete from it would remove
    every other file on the card. A render for another device is never synced."""
    from fourier.packs.render import write_render_marker
    r, vol, card = _synced(env, files=("01_KICKS/a.wav", "01_KICKS/b.wav", "02_SNARES/c.wav"))
    before = _files(card)
    new = _render(env, files=("02_SNARES/d.wav",), name="render-new-in-v2")
    write_render_marker(new, "m8_tracker", release="v2", new_only=True)
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(new), "--delete")
    out = _flat(res.output)
    assert res.exit_code == 1 and "--new-only folder" in out and "without --delete" in out, out
    assert _files(card) == before
    other = _render(env, name="render-dt")
    write_render_marker(other, "digitakt_2")
    for extra in ([], ["--delete"]):
        res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(other), *extra)
        out = _flat(res.output)
        assert res.exit_code == 1 and "a render for digitakt_2" in out, out
    assert _files(card) == before
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(new))    # adds its files
    assert res.exit_code == 0 and set(_files(card)) == set(before) | {"02_SNARES/d.wav"}, res.output


@pytest.mark.acceptance("A17")
def test_sync_delete_removes_only_unchanged_files_a_sync_wrote(env, no_rsync):
    r, vol, card = _synced(env, files=("01_KICKS/a.wav", "01_KICKS/b.wav", "02_SNARES/c.wav"))
    edited = _device_edit(card, "01_KICKS/b.wav")
    r = _render(env, files=("01_KICKS/a.wav",))               # b and c retired
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--delete", "--preview")
    out = _flat(res.output)
    assert res.exit_code == 0 and "01_KICKS/b.wav" in out and "stayed on the card" in out, out
    assert (card / "01_KICKS" / "b.wav").read_bytes() == edited
    assert not (card / "02_SNARES").exists()
    assert set(_files(card)) == {"01_KICKS/a.wav", "01_KICKS/b.wav", safety.CARD_MARK}
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--delete", "--preview")   # still kept
    assert res.exit_code == 0 and (card / "01_KICKS" / "b.wav").read_bytes() == edited, res.output


def test_sync_takes_a_card_file_whose_time_alone_moved(env, no_rsync):
    """A card's file system can store another time than the one copied (FAT keeps even
    seconds): the same size and md5 is the file the sync wrote."""
    r, vol, card = _synced(env)
    p = card / "01_KICKS" / "a.wav"
    os.utime(p, (p.stat().st_atime, p.stat().st_mtime + 1))
    _rerender(r, "01_KICKS/a.wav", b"newer")
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--delete", "--preview")
    assert res.exit_code == 0 and "changed on the card" not in res.output, res.output
    assert p.read_bytes() == b"newer"


def test_sync_keeps_a_differing_file_no_sync_recorded_writing(env, no_rsync):
    """A card synced by a version that recorded names only: a file that differs from the
    render may be the device's edit, so it stays until --overwrite-changed."""
    r, vol, card = _synced(env)
    rec = json.loads(safety.card_record("m8_tracker").read_text())
    for e in rec["cards"].values():
        e.pop("state"), e.pop("pending")
    safety.card_record("m8_tracker").write_text(json.dumps(rec))
    edited = _device_edit(card, "01_KICKS/a.wav")
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--delete", "--preview")
    out = _flat(res.output)
    assert res.exit_code == 1 and "no sync recorded writing them" in out, out
    assert (card / "01_KICKS" / "a.wav").read_bytes() == edited
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--overwrite-changed")
    assert res.exit_code == 0 and (card / "01_KICKS" / "a.wav").read_bytes() == b"01_KICKS/a.wav"


T0 = 1_700_000_000         # the one second a render wrote its files in


def _one_second(r, *rels):
    """Give render files one mtime, as when the render pool converts them in the same second
    or a render-cache hit keeps the first conversion's time."""
    for rel in rels:
        os.utime(r / rel, (T0, T0))


def test_sync_replaces_audio_swapped_at_the_same_size_and_time(env, no_rsync):
    """Two paths trade their audio between renders: the same names, sizes and mtime, other
    bytes. Only the contents tell them apart, so the second sync puts the new audio on the
    card."""
    from fourier.packs.render import write_render_marker
    a, b = "01_KICKS/a.wav", "01_KICKS/b.wav"
    r = _render(env, files=(a, b))
    _one_second(r, a, b)
    write_render_marker(r, "m8_tracker")
    vol = env.tmp / "CARD"
    vol.mkdir()
    assert _run(env, "sync", "m8_tracker", str(vol), "--from", str(r)).exit_code == 0
    card = vol / "Samples" / "Fourier"
    x, y = (r / a).read_bytes(), (r / b).read_bytes()
    assert len(x) == len(y) and x != y
    (r / a).write_bytes(y)
    (r / b).write_bytes(x)
    _one_second(r, a, b)
    write_render_marker(r, "m8_tracker")
    assert {int((card / f).stat().st_mtime) for f in (a, b)} == {T0}
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r))
    assert res.exit_code == 0, res.output
    assert (card / a).read_bytes() == y and (card / b).read_bytes() == x


def test_resyncing_an_unchanged_render_reads_no_card_file(env, no_rsync, monkeypatch):
    """The usual re-sync: each card file's size and mtime are as the last sync recorded them
    with the render's md5, so nothing is hashed."""
    r, vol, card = _synced(env)
    hashed = []
    real = safety.md5_file
    monkeypatch.setattr(syncplan, "md5_file", lambda p: (hashed.append(p), real(p))[1])
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--delete", "--preview")
    assert res.exit_code == 0 and hashed == [], (res.output, hashed)


def _edit_in_place(card, rel):
    """Someone's change to a card file that keeps its size and mtime."""
    p = card / rel
    st = p.stat()
    p.write_bytes(bytes(reversed(p.read_bytes())))
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
    return p.read_bytes()


def _as_format2():
    f = safety.card_record("m8_tracker")
    rec = json.loads(f.read_text())
    rec["fourier_card_record"] = 2
    f.write_text(json.dumps(rec))


def test_a_card_an_older_version_synced_is_checked_by_hashing(env, no_rsync, monkeypatch):
    """Format 2 recorded the render's md5 for card files it took as the same by size and time
    alone, and the device can edit a file in place keeping both, so its record proves
    nothing. A file with its recorded size and time is hashed: the render's bytes are kept
    and recorded anew, the recorded bytes are replaced when the render changed, and other
    bytes (old audio, or an edit) are left and listed in red until --overwrite-changed. A file
    whose size or time moved is a change on the card, as before."""
    files = ("01_KICKS/a.wav", "01_KICKS/b.wav", "01_KICKS/c.wav", "01_KICKS/d.wav")
    r, vol, card = _synced(env, files=files)
    _as_format2()
    mine = _edit_in_place(card, "01_KICKS/a.wav")     # old audio, or the device's edit: can't tell
    edited = _device_edit(card, "01_KICKS/b.wav")
    _rerender(r, "01_KICKS/c.wav", b"01_KICKS/C.WAV")
    for args in (["--dry-run"], []):
        res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), *args)
        out = _flat(res.output)
        assert res.exit_code == (0 if args else 1), out              # a dry run lists, exits 0
        assert "Checking the 3 files an older Fourier recorded on this card" in out, out
        assert "(once)" not in out
    assert (f"1 files differ from what an older Fourier recorded (01_KICKS/a.wav): an older sync may "
            f"have left old audio there, or you edited them on the device. `fourier sync m8_tracker "
            f"{vol} --from {r} --overwrite-changed` replaces them") in out, out
    assert "replaced 1" in out and "1 file(s) changed on the card" in out and "01_KICKS/b.wav" in out, out
    assert (card / "01_KICKS" / "a.wav").read_bytes() == mine
    assert (card / "01_KICKS" / "b.wav").read_bytes() == edited
    assert (card / "01_KICKS" / "c.wav").read_bytes() == b"01_KICKS/C.WAV"
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--overwrite-changed")
    assert res.exit_code == 0 and (card / "01_KICKS" / "a.wav").read_bytes() == b"01_KICKS/a.wav", res.output
    assert (card / "01_KICKS" / "b.wav").read_bytes() == b"01_KICKS/b.wav"     # asked: replaced too
    hashed = []
    real = safety.md5_file
    monkeypatch.setattr(syncplan, "md5_file", lambda p: (hashed.append(p), real(p))[1])
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r))
    assert res.exit_code == 0 and hashed == [] and "Checking" not in res.output, res.output


@pytest.mark.parametrize("fmt", [2, 3])
def test_sync_delete_never_removes_a_dropped_file_edited_on_the_card(env, no_rsync, fmt):
    """A file the render dropped, edited on the card at the same size and time, stays with
    --delete and with --delete --overwrite-changed, whatever the record's format: there's
    no Trash on a card. It's listed as one to delete yourself, and nothing offers to replace
    it."""
    r, vol, card = _synced(env)
    if fmt == 2:
        _as_format2()
    mine = _edit_in_place(card, "01_KICKS/b.wav")
    r = _render(env, files=("01_KICKS/a.wav",))             # b retired
    for extra in ([], ["--overwrite-changed"]):
        res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--delete", "--preview", *extra)
        out = _flat(res.output)
        assert res.exit_code == 0 and (card / "01_KICKS" / "b.wav").read_bytes() == mine, out
        assert "1 file(s) the render no longer has stayed on the card" in out and "01_KICKS/b.wav" in out, out
        assert "Delete them from the card yourself" in out and "replaces them" not in out, out
        assert "deleted 0; kept 1 changed on the card" in out, out


def test_a_format2_file_no_sync_looks_at_isnt_checked(env, no_rsync):
    """A file the render dropped, synced without --delete, is never read: no line about it."""
    r, vol, card = _synced(env)
    _as_format2()
    r = _render(env, files=("01_KICKS/a.wav",))
    outs = [_flat(_run(env, "sync", "m8_tracker", str(vol), "--from", str(r), *a).output)
            for a in (["--dry-run"], [], [])]
    assert "Checking the 1 files" in outs[0] and "Checking the 1 files" in outs[1], outs
    assert "Checking" not in outs[2], outs


def _stop_before_the_last_record(monkeypatch):
    """The sync stops after its copies and deletes, before it records them (record_sync done)."""
    real = safety.record_sync

    def stop(plan, done=False):
        if done:
            raise KeyboardInterrupt
        real(plan, done)
    monkeypatch.setattr(syncplan, "record_sync", stop)


def test_a_copy_that_stopped_leaves_no_trusted_record(env, no_rsync, monkeypatch):
    """A swap at one size and second is copied, and the sync stops before recording it; then
    the render goes back. The card file is pending, so the old record can't vouch for it: it's
    hashed, and the first audio goes back on the card."""
    from fourier.packs.render import write_render_marker
    a, b = "01_KICKS/a.wav", "01_KICKS/b.wav"
    r = _render(env, files=(a, b))
    x, y = (r / a).read_bytes(), (r / b).read_bytes()

    def render(da, db):
        (r / a).write_bytes(da)
        (r / b).write_bytes(db)
        _one_second(r, a, b)
        write_render_marker(r, "m8_tracker")
    render(x, y)
    vol = env.tmp / "CARD"
    vol.mkdir()
    assert _run(env, "sync", "m8_tracker", str(vol), "--from", str(r)).exit_code == 0
    card = vol / "Samples" / "Fourier"
    render(y, x)
    with monkeypatch.context() as mp:
        _stop_before_the_last_record(mp)
        assert _run(env, "sync", "m8_tracker", str(vol), "--from", str(r)).exit_code != 0
    assert (card / a).read_bytes() == y
    render(x, y)
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r))
    assert res.exit_code == 0, res.output
    assert (card / a).read_bytes() == x and (card / b).read_bytes() == y


def test_a_delete_that_stopped_has_its_folders_removed_next_time(env, no_rsync, monkeypatch):
    r, vol, card = _synced(env, files=("01_KICKS/a.wav", "02_SNARES/c.wav"))
    (card / "MySongs").mkdir()
    r = _render(env, files=("01_KICKS/a.wav",))
    with monkeypatch.context() as mp:                   # stopped after its deletes
        mp.setattr(syncplan, "empty_folders_left", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
        assert _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--delete", "--preview").exit_code != 0
    assert not (card / "02_SNARES" / "c.wav").exists()
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--delete", "--preview")
    assert res.exit_code == 0, res.output
    assert {p.relative_to(card).as_posix() for p in card.rglob("*") if p.is_dir()} == {"01_KICKS", "MySongs"}


def test_a_record_under_another_case_is_found(env, no_rsync, monkeypatch):
    """A card's file system usually ignores case: the render renamed 01_kicks to 01_KICKS, the
    card kept 01_kicks, and the last sync recorded the file under the render's spelling."""
    from .squid_module_sim import fat_card
    fat_card(monkeypatch)                                           # a FAT card
    r, vol, card = _synced(env, files=("01_kicks/a.wav",))
    f = safety.card_record("m8_tracker")
    rec = json.loads(f.read_text())
    e = rec["cards"][safety.card_id(card)]
    e["state"] = {"01_KICKS/a.wav": e["state"]["01_kicks/a.wav"]}
    e["files"] = ["01_KICKS/a.wav"]
    f.write_text(json.dumps(rec))
    rendered = {"01_KICKS/a.wav": [len(b"01_kicks/a.wav"), safety.md5_file(card / "01_kicks/a.wav")]}
    plan = safety.plan_sync("m8_tracker", r, rendered, card, vol)
    # the card's 01_kicks/a.wav is the render's 01_KICKS/a.wav, bytes and all: nothing to copy
    assert plan.unknown == [] and plan.copy == [] and plan.same == ["01_KICKS/a.wav"]
    rendered["01_KICKS/a.wav"] = [5, "0" * 32]                 # new audio there: replaced
    plan = safety.plan_sync("m8_tracker", r, rendered, card, vol)
    assert plan.unknown == [] and plan.copy == plan.replaced == ["01_KICKS/a.wav"]


@pytest.mark.needs_case_sensitive_tmp
def test_an_m8_card_that_folds_all_of_unicode_keeps_the_users_file(env, no_rsync, monkeypatch):
    """On an exFAT card the user's бас.wav and the render's Бас.wav are one name: the sync
    leaves the user's file and says so, and writes nothing under the render's spelling."""
    from .squid_module_sim import fat_card
    r, vol, card = _synced(env)
    (card / "01_KICKS" / "бас.wav").write_bytes(b"Qzv own bass")
    r = _render(env, files=("01_KICKS/a.wav", "01_KICKS/b.wav", "01_KICKS/Бас.wav"))
    fat_card(monkeypatch, "exfat")
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r))
    out = _flat(res.output)
    assert res.exit_code == 1 and "left 1 that isn't Fourier's" in out, out
    assert (card / "01_KICKS" / "бас.wav").read_bytes() == b"Qzv own bass"
    assert not (card / "01_KICKS" / "Бас.wav").exists()


def test_a_sync_says_what_it_did(env, no_rsync):
    r, vol, card = _synced(env, files=("01_KICKS/a.wav", "01_KICKS/b.wav", "02_SNARES/c.wav"))
    _device_edit(card, "01_KICKS/b.wav")
    r = _render(env, files=("01_KICKS/a.wav", "01_KICKS/b.wav", "02_SNARES/d.wav"))
    _rerender(r, "01_KICKS/a.wav", b"new a")
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--delete", "--preview")
    out = _flat(res.output)
    assert res.exit_code == 0, out
    assert "Copied 1, replaced 1, deleted 1; kept 1 changed on the card" in out, out


def test_a_sync_says_whose_files_it_left(env, no_rsync):
    r, vol, card = _synced(env)
    (card / "02_SNARES").mkdir()
    (card / "02_SNARES" / "c.wav").write_bytes(b"my own snare")   # at a path the render has
    (card / "Mine.wav").write_bytes(b"my own song")               # and one it doesn't
    r = _render(env)
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r))
    out = _flat(res.output)
    assert res.exit_code == 1, out
    assert "Copied 0, replaced 0, deleted 0; left 1 that isn't Fourier's" in out, out
    assert "4 audio files on the card, 3 in the render (1 the render doesn't have: 1 that isn't Fourier's)" in out, out


@pytest.mark.needs_case_sensitive_tmp
def test_a_card_that_minds_case_keeps_records_apart(env, no_rsync):
    """On a card folder that tells b.wav from B.wav, B.wav never gets b.wav's record."""
    from fourier.packs.render import write_render_marker
    r, vol, card = _synced(env)
    _as_format2()
    shutil.copy2(card / "01_KICKS" / "b.wav", card / "01_KICKS" / "B.wav")
    mine = _edit_in_place(card, "01_KICKS/B.wav")           # the user's own, same size and time
    r = _render(env, files=("01_KICKS/a.wav", "01_KICKS/b.wav", "01_KICKS/B.wav"))
    (r / "01_KICKS" / "B.wav").write_bytes(b"render's new B")
    write_render_marker(r, "m8_tracker")
    assert not safety.ignores_case(card, ["01_KICKS/b.wav"])
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r))
    assert res.exit_code == 1 and (card / "01_KICKS" / "B.wav").read_bytes() == mine, res.output


@pytest.mark.parametrize("render", ["unchanged", "changed in the same second", "changed later"])
def test_a_card_file_edited_in_place_is_never_replaced_unasked(env, no_rsync, render):
    """A card file a sync wrote, changed on the card with its size and mtime kept. While the
    render's file is the one recorded, the record vouches for the card's bytes and the file is
    left as it is, unread. Once the render changes, the card file is hashed before it would be
    replaced: it's someone's change, so it's kept and listed, as any changed file is."""
    from fourier.packs.render import write_render_marker
    r, vol, card = _synced(env)
    a = "01_KICKS/a.wav"
    edited = _edit_in_place(card, a)
    if render != "unchanged":
        st = (r / a).stat()
        (r / a).write_bytes(b"01_KICKS/A.WAV")               # new audio, the same length
        t = st.st_mtime_ns + (0 if render == "changed in the same second" else 5 * 10**9)
        os.utime(r / a, ns=(t, t))
        write_render_marker(r, "m8_tracker")
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r))
    assert (card / a).read_bytes() == edited
    if render == "unchanged":
        assert res.exit_code == 0, res.output
        return
    out = _flat(res.output)
    assert res.exit_code == 1 and "in the render too" in out and a in out, out
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--overwrite-changed")
    assert res.exit_code == 0 and (card / a).read_bytes() == b"01_KICKS/A.WAV", res.output


def test_sync_delete_keeps_a_file_edited_in_place(env, no_rsync):
    r, vol, card = _synced(env)
    edited = _edit_in_place(card, "01_KICKS/b.wav")
    r = _render(env, files=("01_KICKS/a.wav",))               # b retired
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--delete", "--preview")
    out = _flat(res.output)
    assert res.exit_code == 0 and "01_KICKS/b.wav" in out and "stayed on the card" in out, out
    assert (card / "01_KICKS" / "b.wav").read_bytes() == edited


def test_sync_delete_removes_only_the_folders_it_emptied(env, no_rsync):
    r, vol, card = _synced(env, files=("01_KICKS/a.wav", "02_SNARES/c.wav", "03_PERC/deep/d.wav",
                                       "09_QZV/e.wav"))
    (card / "MySongs" / "wip").mkdir(parents=True)            # the user's own empty folders
    (card / "01_KICKS" / "my_empty").mkdir()
    (card / "09_QZV" / "mine").mkdir()                          # inside a folder the delete empties
    (card / "03_PERC" / "deep" / "._d.wav").write_bytes(safety.APPLE_DOUBLE)  # macOS's twin of a file that goes
    r = _render(env, files=("01_KICKS/a.wav",))
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--delete", "--preview")
    assert res.exit_code == 0, res.output
    folders = {p.relative_to(card).as_posix() for p in card.rglob("*") if p.is_dir()}
    assert folders == {"01_KICKS", "01_KICKS/my_empty", "MySongs", "MySongs/wip", "09_QZV", "09_QZV/mine"}
    assert set(_files(card)) == {"01_KICKS/a.wav", safety.CARD_MARK}


def test_sync_keeps_its_record_only_through_record_sync(env, no_rsync, monkeypatch):
    """The real sync makes its card record in syncplan.record_sync, before copying and after,
    so the tests of record_sync test what sync does."""
    calls, inside = [], []
    real_sync, real_card = safety.record_sync, safety.record_card

    def spy_sync(plan, done=False):
        inside.append(done)
        try:
            real_sync(plan, done)
        finally:
            inside.pop()
        calls.append(done)

    def spy_card(*a, **k):
        assert inside, "a card record made outside record_sync"
        real_card(*a, **k)
    monkeypatch.setattr(syncplan, "record_sync", spy_sync)
    monkeypatch.setattr(syncplan, "record_card", spy_card)
    r, vol, card = _synced(env)
    assert calls == [False, True]
    assert safety.synced_files("m8_tracker", card, vol) == {"01_KICKS/a.wav", "01_KICKS/b.wav"}


def test_a_profile_with_a_root_folder_renders_and_syncs_without_from(env, no_rsync, monkeypatch):
    """render writes <renders>/<device>/<paths.root>; sync, its recovery of a render stopped
    between its renames and a --new-only folder all look there."""
    import dataclasses
    from fourier.cli import releases as cli_rel
    from fourier.devices import loader
    from fourier.packs import device_lock
    from fourier.packs.render import _beside
    from tests.regressions.test_render_regressions import _master as _wav_master
    real = loader.DeviceLoader.load
    monkeypatch.setattr(loader.DeviceLoader, "load",
                        lambda self, d: dataclasses.replace(real(self, d), root="FOURIER"))
    _wav_master(env.master, {"KICKS/dark/BD_01.wav": ("src/x", 60), "KICKS/dark/BD_02.wav": ("src/y", 90)})
    res = _run(env, "render", "m8_tracker")
    assert res.exit_code == 0, res.output
    renders = env.home / "Music" / "FourierRenders" / "m8_tracker"
    base = renders / "FOURIER"
    assert (base / ".fourier-render").is_file()
    vol = env.tmp / "CARD"
    vol.mkdir()
    res = _run(env, "sync", "m8_tracker", str(vol))
    assert res.exit_code == 0, res.output
    card = vol / "Samples" / "Fourier" / "FOURIER"
    want = {"01_KICKS/dark__BD_01.wav", "01_KICKS/dark__BD_02.wav"}   # root is one of 2 levels
    assert set(_files(card)) == want | {safety.CARD_MARK}
    os.rename(base, _beside(base, "old"))                   # a render stopped between its renames
    res = _run(env, "sync", "m8_tracker", str(vol))
    assert res.exit_code == 0 and "previous render is back at" in _flat(res.output), res.output
    lock = SimpleNamespace(files={"k": {"path": "01_KICKS/dark__BD_02.wav", "release": "v2"}})
    monkeypatch.setattr(device_lock, "load_lock", lambda *a, **k: lock)
    cli_rel._new_only("m8_tracker", "v2", str(renders), str(base))
    new = Path(str(renders) + "-new-in-v2")
    assert (new / "FOURIER" / ".fourier-render").is_file()
    res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(new))
    assert res.exit_code == 0, res.output
    assert set(_files(card)) == want | {safety.CARD_MARK}


def test_a_card_copy_that_stops_leaves_the_file_whole(tmp_path, monkeypatch):
    import fourier.platforms as plat
    src, dst = tmp_path / "a.wav", tmp_path / "card" / "a.wav"
    src.write_bytes(b"new" * 1000)
    dst.parent.mkdir()
    dst.write_bytes(b"old")
    monkeypatch.setattr(plat.os, "replace", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        plat.copy_file_whole(src, dst)
    assert dst.read_bytes() == b"old" and sorted(p.name for p in dst.parent.iterdir()) == ["a.wav"]


@pytest.mark.parametrize("where", ["master", "library", "renders"])
def test_sync_never_writes_into_fouriers_places_or_the_library(env, where):
    r = _render(env)
    vol = {"master": _master(env.master), "library": env.lib,
           "renders": env.home / "Music" / "FourierRenders"}[where]
    vol.mkdir(parents=True, exist_ok=True)
    before = _files(vol)
    for extra in ([], ["--delete"]):
        res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), *extra)
        assert res.exit_code == 1 and "doesn't look like a card" in _flat(res.output), res.output
        # --force takes a folder that isn't a card, never one of these
        res = _run(env, "sync", "m8_tracker", str(vol), "--from", str(r), "--force", *extra)
        assert res.exit_code == 1 and "can't be, hold or sit in" in _flat(res.output), res.output
    assert _files(vol) == before and not (vol / "Samples").exists()


def test_sync_wants_a_card(env, monkeypatch):
    """A folder that isn't a mounted volume, nor a card an earlier sync wrote, is refused (the
    home folder above all); --force takes it; a card synced before is taken again."""
    import fourier.platforms as plat
    r = _render(env)
    for where in (env.home, env.tmp / "Somewhere"):
        where.mkdir(parents=True, exist_ok=True)
        res = _run(env, "sync", "m8_tracker", str(where), "--from", str(r))
        out = _flat(res.output)
        assert res.exit_code == 1 and "doesn't look like a card" in out and "--force" in out, out
        assert not (where / "Samples").exists()
    res = _run(env, "sync", "m8_tracker", str(env.tmp / "Somewhere"), "--from", str(r), "--force")
    assert res.exit_code == 0, res.output
    assert (env.tmp / "Somewhere" / "Samples" / "Fourier" / safety.CARD_MARK).exists()
    assert _run(env, "sync", "m8_tracker", str(env.tmp / "Somewhere"), "--from", str(r)).exit_code == 0
    # the home folder never counts as a volume, even as a mount point
    monkeypatch.setattr(plat, "mount_points", lambda: [env.home])
    assert not plat.is_volume_root(env.home) and not plat.is_volume_root("/")


def test_swap_in_never_replaces_a_prev_that_isnt_a_build(env):
    from fourier.cli.build import _swap_in
    m = _master(env.master)
    nxt = _master(Path(str(m) + ".next"))
    prev = Path(str(m) + ".prev")
    prev.mkdir()
    (prev / "manifest.json").write_text(json.dumps({"mine": True}))
    (prev / "set.wav").write_bytes(b"mine")
    with pytest.raises(SystemExit):
        _swap_in(str(nxt), str(m))
    assert (prev / "set.wav").read_bytes() == b"mine"


def test_build_never_clears_a_next_that_isnt_a_build(env):
    m = _master(env.master)
    nxt = Path(str(m) + ".next")
    nxt.mkdir()
    (nxt / "manifest.json").write_text(json.dumps({"mine": True}))   # a manifest, not Fourier's
    (nxt / "set.wav").write_bytes(b"mine")
    res = _run(env, "build", "--all", "--out", str(m))
    assert res.exit_code != 0
    assert "isn't a Fourier build" in _flat(res.output), res.output
    assert (nxt / "set.wav").read_bytes() == b"mine"


# ---------------------------------------------------------------------------
# where renders and releases may go
# ---------------------------------------------------------------------------
def _config(env, **output):
    """fourier.toml with these [output] folders (the master and publish root as the env's)."""
    from fourier import places
    out = dict(master=str(env.master), publish=str(env.pub), **output)
    (env.tmp / "fourier.toml").write_text(f'library = ["{env.lib}"]\n[output]\n'
                                         + "".join(f'{k} = "{v}"\n' for k, v in out.items()))
    places.reset()


def test_the_usual_layouts_are_fine(env):
    from fourier.safety import check_output_place
    _master(env.master)
    for out in (env.home / "Music" / "FourierRenders" / "m8_tracker", env.tmp / "R"):
        check_output_place(out, "the render folder", "renders")
    check_output_place(env.pub, "the publish root", "publish")
    one = env.tmp / "Fourier"                      # everything in one folder
    _config(env, renders=one / "renders")
    (env.tmp / "fourier.toml").write_text(
        f'library = ["{env.lib}"]\n[output]\nmaster = "{one}/master"\nrenders = "{one}/renders"\n'
        f'publish = "{one}"\n')
    from fourier import places
    places.reset()
    check_output_place(one / "renders" / "m8_tracker", "the render folder", "renders")
    check_output_place(one, "the publish root", "publish")


@pytest.mark.parametrize("where", ["master", "next", "prev", "home", "releases", "library"])
def test_render_refuses_a_folder_of_fouriers_own_or_in_the_library(env, where):
    m = _master(env.master)
    out = {"master": m / "Renders", "next": Path(str(m) + ".next") / "R",
           "prev": Path(str(m) + ".prev"), "home": env.tmp / "fourier-home" / "renders",
           "releases": env.pub / "releases" / "R", "library": env.lib / "Renders"}[where]
    before = _files(env.tmp)
    res = _run(env, "render", "m8_tracker", "--out", str(out))
    text = _flat(res.output)
    assert res.exit_code == 1 and ("can't be, hold or sit in" in text or "inside a library" in text), text
    assert not out.exists() and {k: v for k, v in _files(env.tmp).items() if "lib.db" not in k} == \
        {k: v for k, v in before.items() if "lib.db" not in k}


def test_renders_set_inside_the_library_are_skipped_by_the_scan_so_allowed(env):
    from fourier.safety import UnsafePath, check_output_place
    _config(env, renders=env.lib / "_Renders")
    check_output_place(env.lib / "_Renders" / "m8_tracker", "the render folder", "renders")
    with pytest.raises(UnsafePath, match="inside a library folder"):
        check_output_place(env.lib / "Elsewhere", "the render folder", "renders")
    with pytest.raises(UnsafePath, match="can't be or hold a library folder"):
        check_output_place(env.lib, "the render folder", "renders")


@pytest.mark.parametrize("where", ["master", "in-master", "prev", "home", "library"])
def test_publish_refuses_a_root_that_would_copy_the_master_into_itself(env, where):
    m = _master(env.master)
    to = {"master": m, "in-master": m / "Pub", "prev": Path(str(m) + ".prev"),
          "home": env.tmp / "fourier-home", "library": env.lib / "Pub"}[where]
    before = _files(m)
    res = _run(env, "publish", "--from", str(m), "--to", str(to))
    text = _flat(res.output)
    assert res.exit_code == 1 and ("can't be, hold or sit in" in text or "inside a library" in text), text
    assert _files(m) == before and not (to / "releases").exists()


def test_a_publish_root_set_inside_the_library_is_allowed(env):
    _master(env.master)
    _config(env)
    (env.tmp / "fourier.toml").write_text((env.tmp / "fourier.toml").read_text().replace(
        f'publish = "{env.pub}"', f'publish = "{env.lib}/_Releases"'))
    from fourier import places
    places.reset()
    res = _run(env, "publish")
    assert res.exit_code == 0 and (env.lib / "_Releases" / "releases" / "v1").is_dir(), res.output


# ---------------------------------------------------------------------------
# a release never changes
# ---------------------------------------------------------------------------
@pytest.mark.acceptance("A14")
def test_publish_never_overwrites_a_release(env):
    """Each publish cuts the next number, and anything already where the next one goes stops
    it (test_public_commands: no option replaces a release or picks its number)."""
    m = _master(env.master)
    assert _run(env, "publish", "--from", str(m)).exit_code == 0
    rel = env.pub / "releases"
    v1 = _files(rel / "v1")
    _master(m, files=(("KICKS", "fam", "k1.wav"), ("SNARES", "fam", "s1.wav")))
    res = _run(env, "publish", "--from", str(m))
    assert res.exit_code == 0 and "Released v2" in _flat(res.output), res.output
    assert _files(rel / "v1") == v1 and (rel / "LATEST.txt").read_text() == "v2\n"
    (rel / "v3").write_text("a file of yours")
    res = _run(env, "publish", "--from", str(m))
    assert res.exit_code == 1 and "in the way of release v3" in _flat(res.output), res.output
    assert (rel / "v3").read_text() == "a file of yours" and _files(rel / "v1") == v1


def test_publish_stops_on_a_damaged_release_record(env):
    """A releases.json publish can't read stops it before it copies anything, and is left as
    it was for the user to restore."""
    m = _master(env.master)
    assert _run(env, "publish", "--from", str(m)).exit_code == 0
    f = safety.published_record()
    damaged = f.read_text()[:-3]
    f.write_text(damaged)
    res = _run(env, "publish", "--from", str(m))
    assert res.exit_code == 1 and "is damaged" in _flat(res.output), res.output
    assert f.read_text() == damaged and not (env.pub / "releases" / "v2").exists()


def test_a_release_publish_cant_record_is_never_put_in_place(env, monkeypatch):
    """The record of published releases fails last (damaged while publish copied): the
    release isn't put in place unguarded, LATEST still names the last one, and the next
    publish takes its place."""
    m = _master(env.master)
    assert _run(env, "publish", "--from", str(m)).exit_code == 0
    real = safety.record_release_path

    def damaged(path, version):
        raise safety.UnsafePath("the record is damaged")
    monkeypatch.setattr(guards, "record_release_path", damaged)
    res = _run(env, "publish", "--from", str(m))
    rel = env.pub / "releases"
    assert res.exit_code == 1 and "v2 wasn't put in place" in _flat(res.output), res.output
    assert not (rel / "v2").exists() and (rel / "LATEST.txt").read_text() == "v1\n"
    monkeypatch.setattr(guards, "record_release_path", real)
    assert _run(env, "publish", "--from", str(m)).exit_code == 0
    assert (rel / "v2").is_dir() and (rel / "LATEST.txt").read_text() == "v2\n"
    assert [e["version"] for e in json.loads(safety.published_record().read_text())["releases"]][-1] == "v2"


@pytest.mark.acceptance("A14")
def test_publish_refuses_an_unverified_master(env, monkeypatch):
    """Publish runs the real verify first, every time: a master that fails it (this one's
    files aren't audio) is never released, and nothing is left in the releases folder."""
    import fourier.cli.build as B
    import fourier.cli.releases as rel
    monkeypatch.setattr(rel, "_run_verify", B._run_verify)
    m = _master(env.master)
    res = _run(env, "publish", "--from", str(m))
    out = _flat(res.output)
    assert res.exit_code == 1 and "verify: FAIL" in out and "not publishing" in out, out
    assert not [p for p in (env.pub / "releases").iterdir() if p.name != "LATEST.txt"]
    assert not (env.pub / "releases" / "LATEST.txt").exists()


# ---------------------------------------------------------------------------
# a publish that stopped
# ---------------------------------------------------------------------------
def test_a_publish_that_stops_leaves_nothing_in_the_way(env, monkeypatch):
    import fourier.platforms as plat
    m = _master(env.master)
    real = plat.copy_tree
    with monkeypatch.context() as mp:
        def stop(src, dst, **kw):
            real(src, dst, **kw)
            raise KeyboardInterrupt
        mp.setattr(plat, "copy_tree", stop)
        _run(env, "publish", "--from", str(m))
    assert not (env.pub / "releases" / "v1.partial").exists()
    res = _run(env, "publish", "--from", str(m))
    assert res.exit_code == 0 and (env.pub / "releases" / "v1").is_dir(), res.output


def test_a_publish_left_by_a_killed_run_is_removed_by_the_next(env):
    from fourier.cli.releases import PUBLISH_MARK
    m = _master(env.master)
    left = env.pub / "releases" / "v1.partial"                 # what a killed publish leaves
    (left / "KICKS").mkdir(parents=True)
    (left / PUBLISH_MARK).write_text("v1\n")
    res = _run(env, "publish", "--from", str(m))
    assert res.exit_code == 0 and "left by a publish that stopped" in _flat(res.output), res.output
    assert (env.pub / "releases" / "v1").is_dir() and not left.exists()
    assert not (env.pub / "releases" / "v1" / PUBLISH_MARK).exists()


def test_leftovers_publish_cant_prove_its_own_name_the_fix(env):
    m = _master(env.master)
    rel = env.pub / "releases"
    (rel / "v1.partial" / "KICKS").mkdir(parents=True)            # an earlier version's
    res = _run(env, "publish", "--from", str(m))
    text = _flat(res.output)
    assert res.exit_code == 1 and f"delete {rel / 'v1.partial'}" in text, text
    assert (rel / "v1.partial" / "KICKS").is_dir()               # never removed for the user
    import shutil
    shutil.rmtree(rel / "v1.partial")
    back = _master(rel / "v3.partial")                         # a release a sync client renamed back
    man = json.loads((back / "manifest.json").read_text())
    (back / "manifest.json").write_text(json.dumps(dict(man, release="v3")))
    res = _run(env, "publish", "--from", str(m))
    assert res.exit_code == 1 and "rename it to v3" in _flat(res.output), res.output
    assert (back / "KICKS").is_dir()


def test_a_publish_out_of_room_says_how_much_it_needs(env, monkeypatch):
    import fourier.platforms as plat
    m = _master(env.master)
    monkeypatch.setattr(plat, "copy_tree", lambda *a, **k: (1, ["[Errno 28] No space left on device"]))
    res = _run(env, "publish", "--from", str(m))
    text = _flat(res.output)
    assert res.exit_code == 1 and "No space left" in text and "A release needs about" in text, text
    assert not (env.pub / "releases" / "v1.partial").exists()


# ---------------------------------------------------------------------------
# db-stats --missing --prune
# ---------------------------------------------------------------------------
def _db(env, n_here, n_gone, where=None):
    from fourier.db import session as sess
    from fourier.db.models import Sample
    sess._engine = sess._SessionLocal = None
    sess.init_db(env.db)
    s = sess.get_session()
    where = where or env.lib / "Acme"
    for i in range(n_here):
        p = where / f"Kick {i:02}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"RIFF")
        s.add(Sample(path=str(p), filename=p.name))
    for i in range(n_gone):
        s.add(Sample(path=str(where / "Gone" / f"Snare {i:02}.wav"), filename=f"Snare {i:02}.wav"))
    s.commit()
    s.close()
    sess._engine = sess._SessionLocal = None


def _count(env):
    from sqlalchemy import text
    from fourier.db import session as sess
    sess._engine = sess._SessionLocal = None
    sess.init_db(env.db)
    s = sess.get_session()
    try:
        return s.execute(text("SELECT COUNT(*) FROM samples")).scalar()
    finally:
        s.close()
        sess._engine = sess._SessionLocal = None


def test_prune_refuses_while_a_library_folder_is_missing(env, monkeypatch):
    _db(env, 5, 0)
    import shutil
    shutil.move(str(env.lib), str(env.tmp / "unplugged"))       # the drive is gone
    res = _run(env, "tools", "db-stats", "--missing", "--prune")
    text = _flat(res.output)
    assert res.exit_code == 1 and "is missing" in text and "Nothing was removed" in text, text
    assert _count(env) == 5
    res = _run(env, "tools", "db-stats", "--missing", "--prune", "--force")
    assert res.exit_code == 1 and _count(env) == 5                # --force never prunes an absent drive


def test_prune_asks_before_removing_much_of_the_library(env):
    _db(env, 20, 12)
    res = _run(env, "tools", "db-stats", "--missing", "--prune")
    text = _flat(res.output)
    assert res.exit_code == 1 and "12 of 32 samples" in text and "--force" in text, text
    assert _count(env) == 32
    res = _run(env, "tools", "db-stats", "--missing", "--prune", "--force")
    assert res.exit_code == 0 and _count(env) == 20, res.output
    _db(env, 0, 2)                                              # a few: removed as before
    res = _run(env, "tools", "db-stats", "--missing", "--prune")
    assert res.exit_code == 0 and "Removed 2 samples" in res.output, res.output


# ---------------------------------------------------------------------------
# folders Fourier can't write in
# ---------------------------------------------------------------------------
def _as_a_user(monkeypatch):
    """Removing an entry needs its folder writable, as for any user but root (the tests may
    run as root, who may remove anything)."""
    import stat
    real_unlink, real_rmdir = os.unlink, os.rmdir

    def guard(real):
        def f(path, *a, dir_fd=None, **k):
            parent = os.stat(dir_fd) if dir_fd is not None else \
                os.stat(os.path.dirname(os.path.abspath(path)))
            if not parent.st_mode & stat.S_IWUSR:
                raise PermissionError(13, "Permission denied", path)
            return real(path, *a, dir_fd=dir_fd, **k)
        return f
    monkeypatch.setattr(os, "unlink", guard(real_unlink))
    monkeypatch.setattr(os, "remove", guard(real_unlink))
    monkeypatch.setattr(os, "rmdir", guard(real_rmdir))


def test_a_read_only_masters_snapshot_never_stops_a_later_build(env, monkeypatch):
    """The snapshot at .prev keeps the modes of the master it copied: a master whose folders
    were read-only left a .prev no later swap could replace, and every build stopped."""
    import shutil
    from fourier.cli.build import _swap_in
    m, nxt, old, new = _old_and_new(env)
    prev = Path(str(m) + ".prev")
    shutil.copytree(m, prev)                   # what an earlier swap left: folders read-only
    for d in (prev, *[p for p in prev.rglob("*") if p.is_dir()]):
        d.chmod(0o555)
    _as_a_user(monkeypatch)
    _swap_in(str(nxt), str(m))
    assert _files(m) == new and _files(prev) == old and not nxt.exists()


def test_publish_to_a_folder_it_cant_write_in_names_it_and_what_to_do(env, monkeypatch):
    m = _master(env.master)
    env.pub.mkdir()
    real = os.mkdir

    def mkdir(path, *a, **k):
        if Path(path).parent == env.pub:
            raise PermissionError(13, "Permission denied", str(path))
        return real(path, *a, **k)
    monkeypatch.setattr(os, "mkdir", mkdir)
    res = _run(env, "publish", "--from", str(m))
    out = _flat(res.output)
    assert res.exit_code == 1, out
    assert f"fourier publish stopped: Fourier can't write in {env.pub}: you don't have " \
           f"permission." in out, out
    assert "Make it writable for you, or choose another folder, then run this again." in out, out
    assert "bug report" not in out and "doctor" not in out and "Errno" not in out, out
    assert not list((env.tmp / "fourier-home").glob("logs/error-*"))


@pytest.mark.parametrize("err, says", [
    (PermissionError(13, "Permission denied"), "can't write in {where}: you don't have permission"),
    (OSError(30, "Read-only file system"), "{where} is on a drive that's read-only"),
])
def test_an_unwritable_place_is_named_by_the_nearest_folder_there(tmp_path, err, says):
    from fourier.safety import unwritable
    (tmp_path / "card").mkdir()
    err.filename = str(tmp_path / "card" / "Samples" / "Fourier")
    assert says.format(where=tmp_path / "card") in unwritable(err)[0]
    err.filename = "Kick.wav"                  # no folder to name: the error as it is
    assert unwritable(err) is None
    assert unwritable(OSError(28, "No space left on device", str(tmp_path))) is None


def _counted(env, rendered, on_card, delete=False, junk=0, kept_extra=(), known=()):
    """sync's _count_audio on a new card folder holding on_card, for a render of rendered."""
    from fourier.cli import releases as rel
    vol = env.tmp / f"CARD{len(list(env.tmp.glob('CARD*')))}"
    card = vol / "Samples" / "Fourier"
    for f in on_card:
        (card / f).parent.mkdir(parents=True, exist_ok=True)
        (card / f).write_bytes(b"x")
    card.mkdir(parents=True, exist_ok=True)
    plan = syncplan.SyncPlan("m8_tracker", env.tmp / "r", card, vol, {f: [1, "x"] for f in rendered},
                             delete)
    plan.kept_extra, plan.known = list(kept_extra), set(known)
    return rel._count_audio(rel._Sync("m8_tracker", str(vol), None, delete, False, False, False,
                                      False, plan=plan, junk=junk))


def test_the_audio_count_says_when_the_card_is_short_of_the_render(env):
    """The count a sync ends with: fewer audio files on the card than in the render fails, and
    so, with --delete, does any the sync didn't keep on purpose; dotfiles and other files
    don't count."""
    assert _counted(env, ["K/a.wav", "K/b.aif"], ["K/a.wav", "K/b.aif", "K/notes.txt", "K/.c.wav"],
                    junk=3) == ("2 audio files on the card, 2 in the render; removed 3 '._' / "
                                ".DS_Store files", False)
    msg, short = _counted(env, ["K/a.wav", "K/c.wav"], ["K/a.wav"])
    assert short and msg == "1 audio files on the card, 2 in the render", msg
    msg, short = _counted(env, ["K/a.wav"], ["K/a.wav", "K/mine.wav"], delete=True)
    assert short and "(1 the render doesn't have: 1 that isn't Fourier's)" in msg, msg
    msg, short = _counted(env, ["K/a.wav"], ["K/a.wav", "K/old.wav"], delete=True, kept_extra=["K/old.wav"],
                          known=["K/old.wav"])
    assert not short and "(1 the render doesn't have: 1 an earlier sync wrote)" in msg, msg
