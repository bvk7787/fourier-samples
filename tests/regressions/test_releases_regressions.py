"""Regression tests for releases / publish / plan.

Each test reproduces a defect the code must not bring back.
"""
import hashlib
import json
import os
import stat
import sys
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from fourier.packs import releases as R


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
_RSYNC_SHIM = r'''#!{py}
"""Minimal rsync stand-in: rsync -a [--delete] [--dry-run] SRC/ DST/"""
import os, shutil, sys
args = sys.argv[1:]
flags = [a for a in args if a.startswith("-")]
src, dst = [a for a in args if not a.startswith("-")][-2:]
if "--dry-run" in flags:
    sys.exit(0)
src, dst = src.rstrip("/"), dst.rstrip("/")
if os.path.realpath(src) == os.path.realpath(dst):
    sys.exit(0)
os.makedirs(dst, exist_ok=True)
if "--delete" in flags:
    for dp, dns, fns in os.walk(dst, topdown=False):
        rel = os.path.relpath(dp, dst)
        for f in fns:
            if not os.path.exists(os.path.join(src, rel, f)):
                os.remove(os.path.join(dp, f))
        for d in dns:
            p = os.path.join(dp, d)
            if not os.path.exists(os.path.join(src, rel, d)):
                shutil.rmtree(p, ignore_errors=True)
shutil.copytree(src, dst, dirs_exist_ok=True)
'''


@pytest.fixture
def fake_rsync(tmp_path, monkeypatch):
    b = tmp_path / "_bin"
    b.mkdir()
    p = b / "rsync"
    p.write_text(_RSYNC_SHIM.replace("{py}", sys.executable))
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{b}{os.pathsep}{os.environ.get('PATH', '')}")
    return str(p)


@pytest.fixture
def db(tmp_path):
    from fourier.db import session as sess
    sess._engine = None
    sess._SessionLocal = None
    path = tmp_path / "lib.db"
    sess.init_db(path)
    s = sess.get_session()
    yield SimpleNamespace(session=s, path=str(path))
    s.close()
    sess._engine = None
    sess._SessionLocal = None


@pytest.fixture(autouse=True)
def _isolated_ratings(tmp_path, monkeypatch):
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("FOURIER_CURATED_DIR", raising=False)


def _md5b(b):
    return hashlib.md5(b).hexdigest()


def _write_tree(root, generated, files, extra_entry=None):
    """files: {(cat, family, filename): (bytes, src)} -> tree + manifest.json"""
    cats = {}
    for (cat, fam, fn), (data, src) in files.items():
        d = os.path.join(root, cat, fam)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, fn), "wb") as f:
            f.write(data)
        e = dict(family=fam, out=f"{fam}/{fn}", src=src, out_md5=_md5b(data), support=2)
        e.update(extra_entry or {})
        cats.setdefault(cat, {"entries": []})["entries"].append(e)
    for c in cats.values():
        c["files"] = len(c["entries"])
        c["families"] = len({e["family"] for e in c["entries"]})
    with open(os.path.join(root, "manifest.json"), "w") as f:
        json.dump(dict(fourier_manifest=1, generated=generated, categories=cats), f)
    return str(root)


# ---------------------------------------------------------------------------
# Guards against: plan() says SAFE for a legacy (manifest-less) base whose audio changed
# ---------------------------------------------------------------------------
def test_plan_legacy_base_changed_audio_is_not_safe(tmp_path, db):
    root = tmp_path / "releases"
    v1 = root / "v1" / "KICKS" / "deep"
    v1.mkdir(parents=True)
    (v1 / "BD 1.wav").write_bytes(b"RIFF-old-audio")          # an older release format: no manifest

    master = _write_tree(tmp_path / "master", "2000-01-02T00:00:00Z",
                         {("KICKS", "deep", "BD 1.wav"): (b"RIFF-NEW-audio", "/lib/BD 1.wav")})
    r = R.plan("v1", master, log=lambda m: None, root=str(root))
    # same path, different bytes: a project pinned to v1 would play different audio
    assert r["safe"] is False
    assert r["changed"] == 1


# ---------------------------------------------------------------------------
# Publish is atomic and checked
# ---------------------------------------------------------------------------
def test_publish_checks_the_copy(tmp_path, db, fake_rsync, monkeypatch):
    from fourier import cli
    monkeypatch.setattr(cli.releases, "_run_verify", lambda *a, **k: True)    # fake audio bytes
    root = tmp_path / "Fourier"
    master = _write_tree(tmp_path / "master", "2000-01-02T00:00:00Z",
                         {("KICKS", "deep", "k.wav"): (b"kick", "/lib/k.wav")})
    args = ["--db", db.path, "publish", "--from", master, "--to", str(root)]
    res = CliRunner().invoke(cli.main, args)
    assert res.exit_code == 0, res.output
    rel = root / "releases"
    assert (rel / "v1" / "KICKS" / "deep" / "k.wav").exists() and not (rel / "v1.partial").exists()
    assert (rel / "LATEST.txt").read_text().strip() == "v1"
    # a copy that doesn't match the manifest never becomes a release
    man = json.load(open(os.path.join(master, "manifest.json")))
    man["categories"]["KICKS"]["entries"][0]["out_md5"] = "0" * 32
    json.dump(man, open(os.path.join(master, "manifest.json"), "w"))
    res = CliRunner().invoke(cli.main, args)
    assert res.exit_code == 1 and not (rel / "v2").exists() and (rel / "v2.partial").exists()
    # ...and the next publish removes that copy of its own before it tries again
    res = CliRunner().invoke(cli.main, args)
    out = " ".join(res.output.split())
    assert res.exit_code == 1 and "left by a publish that stopped" in out, out
    assert "doesn't match the manifest" in out and not (rel / "v2").exists()


def test_a_release_is_read_from_its_folder(tmp_path, db, fake_rsync, monkeypatch):
    """Publish keeps the notes in the release's manifest and writes no release table; `fourier
    releases` shows them, and the next dry run compares with the release on disk."""
    from sqlalchemy import text

    from fourier import cli
    monkeypatch.setattr(cli.releases, "_run_verify", lambda *a, **k: True)    # fake audio bytes
    root = tmp_path / "Fourier"
    master = _write_tree(tmp_path / "master", "2000-01-02T00:00:00Z",
                         {("KICKS", "deep", "k.wav"): (b"kick", "/lib/k.wav")})
    args = ["--db", db.path, "publish", "--from", master, "--to", str(root)]
    assert CliRunner().invoke(cli.main, args + ["--notes", "first set"]).exit_code == 0
    assert json.load(open(root / "releases" / "v1" / "manifest.json"))["notes"] == "first set"
    tables = {r[0] for r in db.session.execute(text("SELECT name FROM sqlite_master WHERE type = 'table'"))}
    assert not {"release", "release_file"} & tables
    res = CliRunner().invoke(cli.main, ["--db", db.path, "releases", "--to", str(root)])
    assert "v1 *LATEST" in res.output and "first set" in res.output, res.output
    res = CliRunner().invoke(cli.main, args + ["--dry-run"])
    out = " ".join(res.output.split())
    assert res.exit_code == 0 and "unchanged : 1" in out and "ADDITIVE" in out, out


def test_older_release_notes_come_from_the_database(tmp_path, db, fake_rsync, monkeypatch):
    """Releases published before #185 kept their notes only in the database's release table:
    `fourier releases` shows them from there, reads the database without changing it, skips
    the filler publish wrote when it had no notes, and a manifest's own notes win."""
    from sqlalchemy import text

    from fourier import cli
    monkeypatch.setattr(cli.releases, "_run_verify", lambda *a, **k: True)    # fake audio bytes
    root = tmp_path / "Fourier"
    master = _write_tree(tmp_path / "master", "2000-01-02T00:00:00Z",
                         {("KICKS", "deep", "k.wav"): (b"kick", "/lib/k.wav")})
    args = ["--db", db.path, "publish", "--from", master, "--to", str(root)]
    for notes in ([], [], ["--notes", "third set"]):
        assert CliRunner().invoke(cli.main, args + notes).exit_code == 0
    db.session.execute(text("CREATE TABLE release (id INTEGER PRIMARY KEY, version TEXT, notes TEXT)"))
    db.session.execute(text("INSERT INTO release (version, notes) VALUES ('v1', 'first set'), "
                            "('v2', 'released'), ('v3', 'an older note')"))
    db.session.commit()
    before = open(db.path, "rb").read()
    res = CliRunner().invoke(cli.main, ["--db", db.path, "releases", "--to", str(root)])
    shown = {ln.split()[0]: ln for ln in res.output.splitlines() if ln.strip()}
    assert shown["v1"].endswith("; first set"), res.output
    assert shown["v2"].endswith("2000-01-02"), res.output
    assert shown["v3"].endswith("; third set") and "older" not in res.output, res.output
    assert open(db.path, "rb").read() == before


def test_releases_folder_problems_block_publish_and_show_in_versions(tmp_path, db, fake_rsync, monkeypatch):
    """A sync client can turn a release back into vN.partial and leave empty "vN 2" folders
    from re-cuts: versions lists them, publish refuses until they're
    fixed, and a device lock serving a missing release is a problem too."""
    from fourier import cli
    root = tmp_path / "Fourier"
    rel = root / "releases"
    (rel / "v1.partial").mkdir(parents=True)
    (rel / "v1 2").mkdir()
    (rel / "LATEST.txt").write_text("v1\n")
    locks = tmp_path / "locks"
    locks.mkdir()
    (locks / "m8_tracker.lock.json").write_text(json.dumps({"files": {"k": {"release": "v1"}}}))
    monkeypatch.setenv("FOURIER_LOCK_DIR", str(locks))
    probs = cli.releases._release_problems(str(rel))
    assert any(p.startswith("leftover copy: v1.partial") for p in probs)
    assert "sync duplicate: 'v1 2'" in probs
    assert "LATEST.txt says v1, which isn't there" in probs
    assert "m8_tracker lock serves files from v1, which isn't there" in probs
    res = CliRunner().invoke(cli.main, ["--db", db.path, "releases", "--to", str(root)])
    assert "problem:" in res.output and "v1.partial" in res.output
    master = _write_tree(tmp_path / "master", "2000-01-02T00:00:00Z",
                         {("KICKS", "deep", "k.wav"): (b"kick", "/lib/k.wav")})
    monkeypatch.setattr(cli.releases, "_run_verify", lambda *a, **k: True)    # fake audio bytes
    res = CliRunner().invoke(cli.main, ["--db", db.path, "publish", "--from", master,
                                        "--to", str(root)])
    assert res.exit_code == 1 and "needs fixing first" in res.output and not (rel / "v2").exists()


def test_release_staged_outside_a_cloud_synced_folder(tmp_path, db, fake_rsync, monkeypatch):
    """A release bound for a cloud-synced folder is copied and
    checked in a local staging folder on the same volume, then moved in with one rename, so a
    sync client never sees a half-written release; elsewhere it stages beside the target."""
    from fourier import cli
    synced = tmp_path / "Dropbox" / "releases"
    synced.mkdir(parents=True)
    st = tmp_path / "staging"
    monkeypatch.setenv("FOURIER_STAGING_DIR", str(st))
    assert cli.releases._release_staging(str(synced)) == str(st)
    plain = tmp_path / "plain" / "releases"
    plain.mkdir(parents=True)
    assert cli.releases._release_staging(str(plain)) == str(plain)
    # end to end: the release appears whole under its name, nothing is left in staging
    root = tmp_path / "Dropbox" / "Fourier"
    master = _write_tree(tmp_path / "master", "2000-01-02T00:00:00Z",
                         {("KICKS", "deep", "k.wav"): (b"kick", "/lib/k.wav")})
    monkeypatch.setattr(cli.releases, "_run_verify", lambda *a, **k: True)    # fake audio bytes
    res = CliRunner().invoke(cli.main, ["--db", db.path, "publish", "--from", master,
                                        "--to", str(root)])
    assert res.exit_code == 0, res.output
    assert (root / "releases" / "v1" / "KICKS" / "deep" / "k.wav").exists()
    assert not list(st.iterdir()) and not list((root / "releases").glob("*.partial"))


def test_release_and_lock_folders_follow_the_config_after_import(tmp_path, monkeypatch):
    """releases.RELEASES_ROOT and device_lock.LOCK_DIR were read once, at import: a config or
    $FOURIER_LOCK_DIR set after that (a setup that rewrote fourier.toml, a test) was never seen,
    so a render looked for its release copies and locks in the old places."""
    from fourier.packs import device_lock, render, verify  # noqa: F401 (imported first)
    monkeypatch.setenv("FOURIER_LOCK_DIR", str(tmp_path / "locks"))
    assert device_lock.lock_path("m8_tracker") == tmp_path / "locks" / "m8_tracker.lock.json"
    pub = tmp_path / "pub"
    (pub / "releases" / "v1" / "KICKS").mkdir(parents=True)
    (pub / "releases" / "v1" / "KICKS" / "a.wav").write_bytes(b"RIFF")
    (tmp_path / "fourier.toml").write_text(f'[output]\npublish = "{pub}"\n')
    monkeypatch.setenv("FOURIER_CONFIG", str(tmp_path / "fourier.toml"))
    got = render._release_copy({"release": "v1", "master": "KICKS/a.wav"})
    assert got == pub / "releases" / "v1" / "KICKS" / "a.wav"
    said: list[str] = []
    assert R.plan("v9", tmp_path / "master", log=said.append) is None
    assert said == [f"no release v9 at {pub / 'releases' / 'v9'}"]


def test_latest_behind_the_newest_release_is_a_problem_and_publish_retries_it(tmp_path, monkeypatch):
    """Pre-cut review (2026-12-12): a publish whose LATEST.txt write hit an iCloud timeout
    left v3 in place with LATEST at v2, and `fourier releases` said nothing. Now it's a
    problem with its fix, and publish tries the write again before saying how to finish."""
    from fourier import cli
    rel = tmp_path / "releases"
    for v in ("v1", "v2", "v3"):
        (rel / v).mkdir(parents=True)
    (rel / "LATEST.txt").write_text("v2\n")
    monkeypatch.setenv("FOURIER_LOCK_DIR", str(tmp_path / "locks"))
    probs = cli.releases._release_problems(str(rel))
    assert any(p.startswith("LATEST.txt says v2, but v3 is the newest release") for p in probs), probs
    assert not cli.releases._release_problems(str(rel), behind=False)     # publish's own check
    (rel / "LATEST.txt").write_text("v3\n")
    assert not cli.releases._release_problems(str(rel))
    tries = []
    real_open = open

    def flaky(path, mode="r", *a, **k):
        if str(path).endswith((".writing", "LATEST.txt")) and "w" in mode and len(tries) < 2:
            tries.append(path)
            raise OSError(60, "Operation timed out")
        return real_open(path, mode, *a, **k)
    monkeypatch.setattr("builtins.open", flaky)
    cli.releases._write_latest(str(rel), "v4", wait_s=0)
    assert len(tries) == 2 and (rel / "LATEST.txt").read_text() == "v4\n"
    monkeypatch.setattr("builtins.open", lambda p, m="r", *a, **k: (_ for _ in ()).throw(
        OSError(60, "Operation timed out")) if str(p).endswith((".writing", "LATEST.txt")) and "w" in m
        else real_open(p, m, *a, **k))
    with pytest.raises(SystemExit):
        cli.releases._write_latest(str(rel), "v5", tries=2, wait_s=0)
    assert (rel / "LATEST.txt").read_text() == "v4\n"          # a failed write keeps the old one
    monkeypatch.setattr("builtins.open", real_open)
    (rel / "LATEST.txt").write_text("")
    assert any(p.startswith("LATEST.txt is empty") for p in cli.releases._release_problems(str(rel)))
