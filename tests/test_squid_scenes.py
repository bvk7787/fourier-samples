"""The Squid's scenes (packs/squid_scenes.py): what a scene holds, and the scenes lock that keeps
its picks across releases: pins reused, a lost file refilled in place, new material only
appended, a preview that never writes, and a render that stops before its lock is saved."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from fourier.devices import squid_meta as SM
from fourier.packs import render as R
from fourier.packs import squid as Q
from fourier.packs import squid_scenes as S

from .test_squid_device import _dev, _master, _write


def _manifest(master: Path) -> dict:
    return json.loads((master / "manifest.json").read_text())


def _edit(master: Path, drop=(), add=()) -> None:
    """The next build's master: master paths dropped (file and entry), and (category, family,
    name, seconds, entry fields) added."""
    man = _manifest(master)
    for rel in drop:
        cat, out = rel.split("/", 1)
        group = "sets" if cat in ("KITS", "SLICE") else "categories"
        es = man[group][cat]["entries"]
        es[:] = [e for e in es if e["out"] != out]
        (master / rel).unlink()
    for cat, fam, name, seconds, fields in add:
        rel = f"{fam}/{name}.wav"
        md5 = _write(master / cat / rel, seconds, fields.get("bpm"))
        man["categories"][cat]["entries"].append(dict(
            family=fam, out=rel, src=f"Acme/{cat}/{name}.wav", out_md5=md5, **fields))
    (master / "manifest.json").write_text(json.dumps(man))


def _scenes(out: Path) -> list[dict[int, str]]:
    """Each F-Scene bank's {channel: file name}, and its info.txt name under key 0."""
    banks = []
    for n in range(1, 99):
        b = out / "Set F-Scene" / f"Bank {n}"
        if not b.is_dir():
            break
        got = {int(c.name): next(c.iterdir()).name for c in b.iterdir() if c.is_dir()}
        got[0] = (b / "info.txt").read_text()
        banks.append(got)
    return banks


def _render(master, out, lock_dir, release=None, lines=None):
    return R.render_master_to_device(master, _dev(), out, release=release, lock_dir=lock_dir,
                                     log=(lines.append if lines is not None else lambda m: None))


@pytest.fixture
def first(tmp_path):
    """A master and its first release render, which saved the scenes lock."""
    master = _master(tmp_path / "master")
    locks = tmp_path / "locks"
    _render(master, tmp_path / "v1", locks, release="v1")
    return master, locks, _scenes(tmp_path / "v1")


def test_a_release_saves_the_scenes_lock_by_master_key(first, tmp_path):
    master, locks, banks = first
    doc = json.loads(S.lock_path("squid_salmple", locks).read_text())
    assert doc["fourier_scenes_lock"] == 1 and list(doc["sets"]) == ["F-Scene"]
    rec = doc["sets"]["F-Scene"][0]
    assert rec["tempo"] == 120.0 and rec["channels"]["1"] == ["DRUMLOOPS|Acme/DRUMLOOPS/Break_01.wav"]
    assert rec["channels"]["3"] == ["KITS|Acme/SNARES/Snare_A.wav"]
    assert [b[0] for b in banks] == ["S120 01", "S120 02", "S120 03", "S174 04"]
    assert not (tmp_path / "v1" / S.PENDING).exists()         # saved, its copy dropped
    assert "scenes_before" in R.read_render_marker(tmp_path / "v1")


def test_pinned_picks_are_reused_when_the_master_changes_its_order(first, tmp_path):
    """A new break that would sort first, and the family folders renamed: the scenes keep
    their picks, since the lock keys a file by its source."""
    master, locks, banks = first
    man = _manifest(master)
    es = man["categories"]["DRUMLOOPS"]["entries"]
    es.insert(0, es.pop(3))                                  # Break_04 now first
    (master / "manifest.json").write_text(json.dumps(man))
    _render(master, tmp_path / "v2", locks, release="v2")
    assert _scenes(tmp_path / "v2") == banks


def test_a_lost_file_is_refilled_in_place_from_its_band(first, tmp_path):
    """Break_03 (scene 2, channel 1) left the master: that channel takes an unused break of
    the scene's band, the lone 124, and every other channel and bank stays as it was."""
    master, locks, banks = first
    _edit(master, drop=["DRUMLOOPS/120-125bpm/Break_03.wav"])
    lines: list[str] = []
    _render(master, tmp_path / "v2", locks, release="v2", lines=lines)
    after = _scenes(tmp_path / "v2")
    assert after[1][1] == "B1_124_Break_06.wav"
    assert {k: v for k, v in after[1].items() if k != 1} == {k: v for k, v in banks[1].items() if k != 1}
    assert after[1][0] == "S120 02"                           # its tempo: Break_04's still
    assert after[0] == banks[0] and after[2:] == banks[2:]
    assert not [x for x in lines if "WARNING" in x]
    rec = json.loads(S.lock_path("squid_salmple", locks).read_text())["sets"]["F-Scene"][1]
    assert rec["channels"]["1"] == ["DRUMLOOPS|Acme/DRUMLOOPS/Break_06.wav"]


def test_a_lost_kit_hit_takes_the_scenes_other_kit_channels_kit_else_the_next(first, tmp_path):
    master, locks, banks = first
    _edit(master, drop=["KITS/kit-acme-a/Hat_A.wav"])        # kit A has no hat now
    _render(master, tmp_path / "v2", locks, release="v2")
    after = _scenes(tmp_path / "v2")
    for i in (0, 2):                                         # the scenes kit A is in
        assert after[i][3] == banks[i][3] == "S3_Snare_A.wav"
        assert after[i][4] == "H4_Hat_B.wav"                 # the next kit's
        assert {k: v for k, v in after[i].items() if k != 4} == {k: v for k, v in banks[i].items() if k != 4}
    assert after[1] == banks[1] and after[3] == banks[3]


def test_a_scene_kick_comes_with_its_kit_and_a_lost_one_takes_the_next_kits(first, tmp_path):
    """Channel 5 is the scene kit's kick, then kicks of its family; when the kit's kick leaves
    the master, the scenes it was in take the next kit's, and nothing else moves."""
    master, locks, banks = first
    assert [b[5] for b in banks] == ["K5_Kick_A.wav", "K5_Kick_B.wav"] * 2
    assert [b[3][:7] for b in banks] == ["S3_Snar", "S3_Clap"] * 2
    _edit(master, drop=["KITS/kit-acme-a/Kick_A.wav"])
    _render(master, tmp_path / "v2", locks, release="v2")
    after = _scenes(tmp_path / "v2")
    for i in (0, 2):
        assert after[i][5] == "K5_Kick_B.wav"
        assert {k: v for k, v in after[i].items() if k != 5} == {k: v for k, v in banks[i].items() if k != 5}
    assert after[1] == banks[1] and after[3] == banks[3]


def test_a_channel_nothing_refills_is_empty_with_a_warning(first, tmp_path):
    master, locks, banks = first
    _edit(master, drop=["DRUMLOOPS/170-175bpm/Amen_Zorbl.wav", "DRUMLOOPS/170-175bpm/Amen_Qzv.wav"])
    lines: list[str] = []
    _render(master, tmp_path / "v2", locks, release="v2", lines=lines)
    after = _scenes(tmp_path / "v2")
    assert len(after) == 4 and 1 not in after[3] and 2 not in after[3]
    assert after[3][0] == "S174 04" and after[3][3] == banks[3][3]
    b = tmp_path / "v2" / "Set F-Scene" / "Bank 4"
    assert SM.read_wav(b / "chan-001.wav")[0].size == 0
    assert ("  WARNING: Set F-Scene/Bank 4: channel 1 (break) left the master and nothing is "
            "left to refill it, so it's empty") in lines


def test_new_material_only_appends_scenes(first, tmp_path):
    """Two new 90 BPM breaks: a scene in the slower band goes after the locked four, which
    stay as they were, though the band sorts first."""
    master, locks, banks = first
    loop = dict(bpm=90.0, bpm_fold=90.0, bpm_bars=90.0, bars=2.0, bpm_src="name", loop_row=True)
    _edit(master, add=[("DRUMLOOPS", "090bpm", n, 60 / 90 * 8, loop) for n in ("Slow_A", "Slow_B")])
    _render(master, tmp_path / "v2", locks, release="v2")
    after = _scenes(tmp_path / "v2")
    assert after[:4] == banks and after[4][0] == "S90 05"
    assert (after[4][1], after[4][2]) == ("B1_90_Slow_A.wav", "B2_90_Slow_B.wav")
    assert len(json.loads(S.lock_path("squid_salmple", locks).read_text())["sets"]["F-Scene"]) == 5


def test_a_scenes_set_stops_at_its_banks(tmp_path):
    t = {x.name: x for x in Q.load_templates()}["Scenes"]
    man = _manifest(_master(tmp_path / "m"))
    have = {f"{c}/{e['out']}" for g in ("categories", "sets") for c, cd in man[g].items()
            for e in cd["entries"]}
    t.banks = 2
    got = S.fill(t, man, have, [], set(), log=lambda m: None)
    assert [s.tempo for s in got] == [120.0, 174.0]          # a scene a band, the band's share
    t.banks = 16
    pins = [s.keys for s in got]
    assert [s.tempo for s in S.fill(t, man, have, pins, set(), log=lambda m: None)] == [
        120.0, 174.0, 120.0, 120.0]                          # locked first, then appended


def test_keep_rated_breaks_come_first_in_their_band(tmp_path):
    t = {x.name: x for x in Q.load_templates()}["Scenes"]
    man = _manifest(_master(tmp_path / "m"))
    have = {f"{c}/{e['out']}" for g in ("categories", "sets") for c, cd in man[g].items()
            for e in cd["entries"]}
    rated = {"Acme/DRUMLOOPS/Break_05.wav", "Acme/DRUMLOOPS/Break_07.wav"}
    got = S.fill(t, man, have, [], rated, log=lambda m: None)
    assert (got[0].chans[1], got[0].chans[2]) == (
        ["DRUMLOOPS/120-125bpm/Break_05.wav"], ["DRUMLOOPS/120-125bpm/Break_07.wav"])
    plain = S.fill(t, man, have, [], set(), log=lambda m: None)
    assert plain[0].chans[1] == ["DRUMLOOPS/120-125bpm/Break_01.wav"]
    assert S.band_of([(85, 100), (125, 140), (160, 175)], 120.0) == 1
    assert S.band_of([(85, 100), (125, 140), (160, 175)], 150.0) == 1    # the nearer first


def test_a_preview_reads_the_lock_and_never_writes_it(first, tmp_path):
    master, locks, banks = first
    lock = S.lock_path("squid_salmple", locks)
    before = lock.read_bytes()
    _edit(master, drop=["DRUMLOOPS/120-125bpm/Break_03.wav"])
    _render(master, tmp_path / "preview", locks)
    assert lock.read_bytes() == before
    assert _scenes(tmp_path / "preview")[1][1] == "B1_124_Break_06.wav"     # read: refilled
    assert not (tmp_path / "preview" / S.PENDING).exists()
    fresh = tmp_path / "nolocks"
    _render(master, tmp_path / "preview2", fresh)
    assert not fresh.exists()


def test_a_render_that_stops_before_it_is_in_place_saves_no_lock(first, tmp_path, monkeypatch):
    master, locks, _banks = first
    lock = S.lock_path("squid_salmple", locks)
    before = lock.read_bytes()
    _edit(master, drop=["DRUMLOOPS/120-125bpm/Break_03.wav"])

    def stop(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(R, "put_render_in_place", stop)
    with pytest.raises(KeyboardInterrupt):
        _render(master, tmp_path / "v1", locks, release="v2")
    assert lock.read_bytes() == before
    assert not (tmp_path / "v1" / S.PENDING).exists()


def test_a_stop_between_the_move_and_the_save_is_settled_by_the_next_render(first, tmp_path,
                                                                            monkeypatch):
    """The render is in place with its lock in it (PENDING): the next render saves it first,
    when the lock is still the one the render was made against."""
    master, locks, _banks = first
    lock = S.lock_path("squid_salmple", locks)
    _edit(master, drop=["DRUMLOOPS/120-125bpm/Break_03.wav"])
    real = S.commit
    monkeypatch.setattr(S, "commit", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        _render(master, tmp_path / "v1", locks, release="v2")
    assert (tmp_path / "v1" / S.PENDING).is_file()
    pending = json.loads((tmp_path / "v1" / S.PENDING).read_text())
    assert json.loads(lock.read_text())["sets"] != pending["sets"]
    monkeypatch.setattr(S, "commit", real)
    said = S.settle(tmp_path / "v1", "squid_salmple", locks, act=False)
    assert said and said.endswith("a render or sync saves it first.")
    assert (tmp_path / "v1" / S.PENDING).is_file()               # a dry run saves nothing
    note = S.settle(tmp_path / "v1", None, locks)
    assert note and "saved it now" in note
    assert json.loads(lock.read_text())["sets"] == pending["sets"]
    assert not (tmp_path / "v1" / S.PENDING).exists()


def test_a_pending_lock_made_against_another_lock_is_dropped(first, tmp_path, monkeypatch):
    master, locks, _banks = first
    lock = S.lock_path("squid_salmple", locks)
    monkeypatch.setattr(S, "commit", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        _render(master, tmp_path / "v1", locks, release="v2")
    lock.write_text(lock.read_text().replace('"F-Scene"', '"F-Other"'))   # changed since
    before = lock.read_bytes()
    note = S.settle(tmp_path / "v1", None, locks)
    assert note.startswith("WARNING:") and lock.read_bytes() == before
    assert not (tmp_path / "v1" / S.PENDING).exists()


def test_sync_saves_a_pending_scenes_lock_first(first, tmp_path, monkeypatch):
    from click.testing import CliRunner

    import fourier.platforms as plat
    from fourier.cli import main
    master, _locks, _banks = first
    locks = Path(str(tmp_path / "cli-locks"))
    monkeypatch.setenv("FOURIER_LOCK_DIR", str(locks))
    real = S.commit
    monkeypatch.setattr(S, "commit", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        _render(master, tmp_path / "r", None, release="v1")
    monkeypatch.setattr(S, "commit", real)
    monkeypatch.setattr(plat, "mount_points", lambda: [tmp_path / "STICK"])
    (tmp_path / "STICK").mkdir()
    got = CliRunner().invoke(main, ["--db", str(tmp_path / "lib.db"), "sync", "squid_salmple",
                                    str(tmp_path / "STICK"), "--from", str(tmp_path / "r")])
    assert got.exit_code == 0, got.output
    assert "stopped before it saved the scenes lock; saved it now" in " ".join(got.output.split())
    assert S.lock_path("squid_salmple", locks).is_file()


def test_parts_bins_arent_locked(first, tmp_path):
    master, locks, _banks = first
    doc = json.loads(S.lock_path("squid_salmple", locks).read_text())
    assert set(doc["sets"]) == {"F-Scene"}
    digest = hashlib.sha256(S.lock_path("squid_salmple", locks).read_bytes()).hexdigest()
    assert digest == S.digest("squid_salmple", locks)


# --- round 1 review ---------------------------------------------------------------------------

def test_a_pinned_break_that_lost_its_tempo_is_refilled_and_nothing_crashes(first, tmp_path):
    """Break_03 stays in the master but a rebuild lost its tempo: every render, a preview
    too, stopped on a KeyError. It's refilled like a break that left."""
    master, locks, banks = first
    man = _manifest(master)
    e = next(x for x in man["categories"]["DRUMLOOPS"]["entries"] if x["out"].endswith("Break_03.wav"))
    for k in ("bpm", "bpm_fold", "bpm_bars"):
        e.pop(k, None)
    (master / "manifest.json").write_text(json.dumps(man))
    _render(master, tmp_path / "preview", locks)
    _render(master, tmp_path / "v2", locks, release="v2")
    after = _scenes(tmp_path / "v2")
    assert after[1][1] == "B1_124_Break_06.wav" and after[0] == banks[0]
    rec = json.loads(S.lock_path("squid_salmple", locks).read_text())["sets"]["F-Scene"][1]
    assert rec["channels"]["1"] == ["DRUMLOOPS|Acme/DRUMLOOPS/Break_06.wav"]


def test_settle_says_nothing_when_the_stop_came_after_the_save(first, tmp_path, monkeypatch):
    """A stop between commit's os.replace and its unlink left the copy beside a saved lock:
    settle warned that the lock had changed. Equal bytes: the copy goes, nothing is said."""
    master, locks, _banks = first
    monkeypatch.setattr(S, "commit", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        _render(master, tmp_path / "v2", locks, release="v2")
    pend = tmp_path / "v2" / S.PENDING
    S.lock_path("squid_salmple", locks).write_bytes(pend.read_bytes())     # os.replace done
    before = S.lock_path("squid_salmple", locks).read_bytes()
    assert S.settle(tmp_path / "v2", None, locks, act=False) is None and pend.is_file()
    assert S.settle(tmp_path / "v2", None, locks) is None and not pend.exists()
    assert S.lock_path("squid_salmple", locks).read_bytes() == before


def test_a_render_past_max_mb_keeps_every_locked_scene_in_the_lock(first, tmp_path):
    """--max-mb left scene banks out of the render, and the lock saved only the ones written,
    so those scenes lost their picks."""
    master, locks, _banks = first
    before = json.loads(S.lock_path("squid_salmple", locks).read_text())["sets"]["F-Scene"]
    full = tmp_path / "full"
    _render(master, full, tmp_path / "other-locks")
    pool = sum(p.stat().st_size for p in (full / "Pool").rglob("*.wav"))
    brk = sum(p.stat().st_size for p in (full / "Set F-Scene" / "Bank 1").rglob("*.wav"))
    lines: list[str] = []
    R.render_master_to_device(master, _dev(), tmp_path / "v2", release="v2", lock_dir=locks,
                              log=lines.append, max_mb=(pool + 1.5 * brk) / 2**20)
    assert len(_scenes(tmp_path / "v2")) == 1 and any("--max-mb is spent" in x for x in lines)
    after = json.loads(S.lock_path("squid_salmple", locks).read_text())["sets"]["F-Scene"]
    assert after == before


def test_a_release_dry_run_says_what_the_scenes_lock_would_keep(first, tmp_path, monkeypatch):
    from click.testing import CliRunner

    from fourier.cli import main
    master, locks, _banks = first
    monkeypatch.setenv("FOURIER_LOCK_DIR", str(locks))
    _edit(master, drop=["DRUMLOOPS/120-125bpm/Break_03.wav"],
          add=[("DRUMLOOPS", "090bpm", n, 60 / 90 * 8, dict(bpm=90.0, bpm_fold=90.0, bpm_bars=90.0,
                                                           bars=2.0, loop_row=True))
               for n in ("Slow_A", "Slow_B")])
    out = tmp_path / "renders"
    monkeypatch.setattr(S, "commit", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        _render(master, out, locks, release="v2")
    got = CliRunner().invoke(main, ["--db", str(tmp_path / "lib.db"), "render", "squid_salmple",
                                    "--from", str(master), "--out", str(out), "--dry-run"])
    said = " ".join(got.output.split())
    assert got.exit_code == 0, got.output
    assert "stopped before it saved the scenes lock; a render or sync saves it first." in said
    assert "Set F-Scene: 5 kept, 0 refilled, 0 new" in said      # from the pending lock
    assert S.lock_path("squid_salmple", locks).read_bytes() != (out / S.PENDING).read_bytes()
    (out / S.PENDING).unlink()
    got = CliRunner().invoke(main, ["--db", str(tmp_path / "lib.db"), "render", "squid_salmple",
                                    "--from", str(master), "--out", str(out), "--dry-run"])
    said = " ".join(got.output.split())
    assert f"squid_salmple: scenes lock {S.lock_path('squid_salmple', locks)}" in said
    assert "Set F-Scene: 3 kept, 1 refilled, 1 new" in said
