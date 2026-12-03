"""The Squid sync against a simulated module (tests/squid_module_sim.py).

Each scenario renders, syncs, lets the module (or the user on a computer) change the stick,
renders again (the same release or a new one) and syncs again, with and without --delete. The
proof is the stick's files by md5: the user's are byte-identical after the second sync, or the
sync refused with a message. Every sync must also leave a stick the module can load
(squid_module_sim.unloadable). A scenario that breaks this stays here as a strict xfail with
its SQ4 id, so the fix flips it."""
from __future__ import annotations

import hashlib
import os
import shutil
import traceback
from pathlib import Path

import pytest
from click.testing import CliRunner

from fourier.packs import render as R

from . import squid_module_sim as sim
from .test_squid_device import _dev, _master

FSETS = ("set f-jungle", "set f-kit", "set f-melody", "set f-brk5")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sq4")
    R.render_master_to_device(_master(tmp / "master"), _dev(), tmp / "out", log=lambda m: None)
    return tmp / "out"


@pytest.fixture
def stick(tmp_path, monkeypatch, built):
    """A stick the module has used: two default banks it saved in the older layout (lower-case
    chan-00x.wav at the bank root, an empty channel's 1900-byte file, info.txt ending in a
    newline), a user's own set and a user's file in the Pool. Returns (alm, render, module)."""
    import fourier.platforms as plat
    monkeypatch.setattr(plat, "mount_points", lambda: [tmp_path / "STICK"])
    alm = tmp_path / "STICK" / "ALM022"
    for b in (1, 2):
        bank = alm / f"Bank {b}"
        sim.plain_wav(bank / "chan-001.wav", seed=b)
        for ch in range(2, 9):
            (bank / f"chan-{ch:03d}.wav").write_bytes(sim.empty_wav(ch - 1))
        (bank / "info.txt").write_bytes(f"Qzv {b}\n".encode())
    sim.add_own_set(alm, "Northwnd")
    sim.plain_wav(alm / "Pool" / "Acme" / "acme_kick.wav", seed=7)
    render = tmp_path / "renders" / "squid_salmple"
    shutil.copytree(built, render)
    return alm, render, sim.Module(alm)


def _sync(tmp_path, alm, render, *extra):
    from fourier.cli import main
    return CliRunner().invoke(main, ["--db", str(tmp_path / "lib.db"), "sync", "squid_salmple",
                                     str(alm.parent), "--from", str(render), *extra])


def _flat(r) -> str:
    return " ".join(r.output.split())


def _md5s(root: Path) -> dict[str, str]:
    """Every file under root (dotfiles too, links left out) and its md5."""
    out = {}
    for dp, _dns, fns in os.walk(root):
        for f in fns:
            p = Path(dp) / f
            if not p.is_symlink():
                out[p.relative_to(root).as_posix()] = hashlib.md5(p.read_bytes()).hexdigest()
    return out


def _theirs(alm: Path, mod: sim.Module, also=()) -> dict[str, str]:
    """The user's files: everything outside Pool/Fourier and Fourier's sets, and everything in
    a bank the module wrote or in the folders `also` names (relative to alm)."""
    mine = {t.casefold() for t in (*mod.touched, *also)}
    out = {}
    for rel, m in _md5s(alm).items():
        low = rel.casefold()
        if any(low.startswith(t + "/") for t in mine) or not (
                low.startswith("pool/fourier/") or low.split("/")[0] in FSETS):
            out[rel] = m
    return out


def _ok(r, refused_ok: bool = False) -> None:
    """A sync that ended: no crash, and either done or (refused_ok) stopped with a message."""
    tb = "".join(traceback.format_exception(r.exception)) if r.exception and not isinstance(
        r.exception, SystemExit) else ""
    assert not tb, r.output + tb
    assert r.exit_code == 0 or refused_ok, r.output


def _render_files(render: Path) -> dict[str, str]:
    return {k: v for k, v in _md5s(render).items() if not k.startswith(".")}


def _new_release(render: Path, drop=("Set F-Kit/Bank 2",), swap=("Set F-Jungle/Bank 1/1",)) -> None:
    """The next release: banks dropped and channels holding other audio under another name
    (the render rewritten in place, its marker last)."""
    for d in drop:
        shutil.rmtree(render / d)
    for i, folder in enumerate(swap):
        f = next((render / folder).glob("*.wav"))
        data = bytearray(f.read_bytes())
        data[2000:2010] = b"\x11" * 10                 # other audio, same length
        f.unlink()
        (render / folder / f"Break_{19 + i}.wav").write_bytes(bytes(data))
    R.write_render_marker(render, "squid_salmple")


def _second_sync(tmp_path, alm, render, mod, release, delete, also=(), refused_ok=False):
    """Render again (release "same" or "new") and sync; the user's files must stay as they were
    and the stick must load. Returns the sync's result."""
    before = _theirs(alm, mod, also)
    if release == "new":
        _new_release(render)
    r = _sync(tmp_path, alm, render, *(["--delete"] if delete else []))
    _ok(r, refused_ok)
    assert _theirs(alm, mod, also) == before
    if r.exit_code == 0:
        assert sim.unloadable(alm) == []
    return r


both = pytest.mark.parametrize("release,delete", [("same", False), ("same", True),
                                                  ("new", False), ("new", True)])


# --- the simulator itself -----------------------------------------------------------------

def test_the_sims_save_looks_like_the_modules(stick, tmp_path):
    """The facts the sim rests on: an empty channel is a 1900-byte WAV with a version 116
    chunk, every channel is saved at speed 32750, cue sets end where the next starts, and the
    files load through squid_meta."""
    from fourier.devices import squid_meta as SM
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    bank = mod.save_bank("Set F-Kit", 1)
    assert sorted(p.relative_to(bank).as_posix() for p in bank.rglob("*") if p.is_file())[:3] == [
        "1/chan-001.wav", "2/chan-002.wav", "3/Kick_A.wav"]
    empty = bank / "1" / "chan-001.wav"
    assert empty.stat().st_size == 1900 and SM.find_busy(empty.read_bytes())[:4] == bytes.fromhex("74563412")
    for ch in range(1, 9):
        f = sim.channel_file(bank, ch)
        assert SM.read_wav(f, ch - 1)[1].speed == 32750
    sets = SM.read_wav(bank / "3" / "Kick_A.wav", 2)[1].cue_sets
    assert len(sets) > 1 and all(a.end == b.start for a, b in zip(sets, sets[1:]))
    assert sim.unloadable(alm) == []
    assert int(empty.stat().st_mtime) == sim.MODULE_MTIME


# --- 1. a bank Fourier wrote, saved on the module -------------------------------------------

@both
def test_1_a_bank_saved_on_the_module_is_kept(stick, tmp_path, release, delete):
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    mod.save_bank("Set F-Jungle", 1)
    r = _second_sync(tmp_path, alm, render, mod, release, delete)
    assert "Set F-Jungle/Bank 1: saved on the module; kept as it is" in _flat(r)


def test_1_a_saved_bank_stays_with_overwrite_changed(stick, tmp_path):
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    mod.save_bank("Set F-Kit", 2)
    before = _theirs(alm, mod)
    _new_release(render, drop=(), swap=("Set F-Kit/Bank 2/3",))
    _ok(_sync(tmp_path, alm, render, "--overwrite-changed", "--delete"))
    assert _theirs(alm, mod) == before


# --- 2. a channel's settings edited on the module --------------------------------------------

@both
def test_2_a_channel_edited_on_the_module_keeps_its_bank(stick, tmp_path, release, delete):
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    mod.edit_settings(next((alm / "Set F-Jungle" / "Bank 1" / "2").glob("*.wav")))
    r = _second_sync(tmp_path, alm, render, mod, release, delete)
    assert "Set F-Jungle/Bank 1: saved on the module" in _flat(r)


# --- 3. a new bank the module saved into a Fourier set ----------------------------------------

@both
def test_3_a_bank_the_module_added_to_a_fourier_set_is_kept(stick, tmp_path, release, delete):
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    n = mod.new_bank("Set F-Jungle", from_bank=("Set F-Jungle", 2))
    assert n == 4
    _second_sync(tmp_path, alm, render, mod, release, delete)
    assert (alm / "Set F-Jungle" / "Bank 4" / "1").is_dir()


@pytest.mark.parametrize("delete", [False, True])
def test_3_a_release_that_adds_the_bank_the_module_made_keeps_the_modules(stick, tmp_path, delete):
    alm, render, mod = stick
    shutil.rmtree(render / "Set F-Jungle" / "Bank 3")         # release 1: two Jungle banks
    R.write_render_marker(render, "squid_salmple")
    assert _sync(tmp_path, alm, render).exit_code == 0
    assert mod.new_bank("Set F-Jungle", from_bank=(None, 1)) == 3
    before = _theirs(alm, mod)
    shutil.copytree(tmp_path / "renders" / "squid_salmple" / "Set F-Jungle" / "Bank 1",
                    render / "Set F-Jungle" / "Bank 3")       # release 2 adds Bank 3
    R.write_render_marker(render, "squid_salmple")
    r = _sync(tmp_path, alm, render, *(["--delete"] if delete else []))
    _ok(r)
    assert _theirs(alm, mod) == before and sim.unloadable(alm) == []
    assert "Set F-Jungle/Bank 3: made on the module; kept as it is" in _flat(r)


# --- 4. a bank renamed or deleted by hand ----------------------------------------------------

@both
@pytest.mark.parametrize("how", ["deleted", "renamed", "info"])
def test_4_a_bank_renamed_or_deleted_by_hand(stick, tmp_path, release, delete, how):
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    also = ()
    if how == "deleted":
        sim.delete_bank(alm, "Set F-Jungle", 2)
    elif how == "renamed":
        also = (sim.rename_bank(alm, "Set F-Jungle", 2, 9),)
    else:
        also = (sim.rename_info(alm, "Set F-Jungle", 1, "MY BREAKS LONG"),)
    _second_sync(tmp_path, alm, render, mod, release, delete, also=also)
    if how != "info":                       # Fourier's Bank 2 comes back where it was
        assert sorted(_md5s(alm / "Set F-Jungle" / "Bank 2").values()) == sorted(
            _render_files(render / "Set F-Jungle" / "Bank 2").values())


# --- 5. the user's own sets beside Fourier's -------------------------------------------------

@both
def test_5_a_users_set_beside_fouriers_with_16_sets(stick, tmp_path, release, delete):
    alm, render, mod = stick
    for name in ("Acme", "Zorbl", "Qzv", "Acme2", "Zorbl2", "Qzv2", "Acme3", "Zorbl3", "Qzv3",
                 "Acme4"):
        sim.add_own_set(alm, name)                 # 11 of the user's, 4 of Fourier's, default
    assert _sync(tmp_path, alm, render).exit_code == 0
    assert len([p for p in alm.iterdir() if p.name.startswith("Set ")]) + 1 == 16
    _second_sync(tmp_path, alm, render, mod, release, delete)


def test_5_a_users_set_made_after_the_sync_with_a_release_adding_a_set(stick, tmp_path):
    alm, render, mod = stick
    for i in range(11):
        sim.add_own_set(alm, f"Qzv{i}")
    shutil.rmtree(alm / "Set Northwnd")
    (render / "Set F-Melody").rename(tmp_path / "melody")    # release 1: three sets
    R.write_render_marker(render, "squid_salmple")
    assert _sync(tmp_path, alm, render).exit_code == 0
    (tmp_path / "melody").rename(render / "Set F-Melody")     # release 2 adds the fourth
    R.write_render_marker(render, "squid_salmple")
    sim.add_own_set(alm, "Zorbl")                             # 16 on the stick already
    whole = _md5s(alm)
    for extra in ((), ("--delete",)):
        r = _sync(tmp_path, alm, render, *extra)
        _ok(r, refused_ok=True)
        assert r.exit_code == 1 and "the stick would end with 17 bank sets" in _flat(r)
        assert _md5s(alm) == whole


@pytest.mark.xfail(strict=True, reason="SQ4-3: a sync adds Pool/Fourier to a Pool folder that "
                                       "already holds 256 entries, the most the module lists")
def test_5_the_pool_folder_full_of_the_users_entries(stick, tmp_path):
    alm, render, mod = stick
    for i in range(255):                       # with Acme: 256 entries in Pool
        (alm / "Pool" / f"Zorbl_{i:03d}.wav").write_bytes(b"RIFF")
    whole = _md5s(alm)
    r = _sync(tmp_path, alm, render)
    _ok(r, refused_ok=True)
    assert (r.exit_code == 1 and _md5s(alm) == whole) or sim.unloadable(alm) == []


# --- 6. a Pool file saved into a bank through the module -------------------------------------

@both
@pytest.mark.parametrize("into", ["default", "fourier"])
def test_6_a_pool_file_saved_into_a_bank(stick, tmp_path, release, delete, into):
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    kick = next(p for p in (alm / "Pool" / "Fourier").rglob("Kick_B.wav"))
    rel = kick.relative_to(alm / "Pool").as_posix()

    def put(ram):
        mod.load_pool(3, rel)

    if into == "default":
        mod.save_bank(None, 2, tweak=put)
    else:
        mod.save_bank("Set F-Kit", 1, tweak=put)
    if release == "new":                       # the next release no longer has the Pool file
        (render / "Pool" / rel).unlink()
    _second_sync(tmp_path, alm, render, mod, release, delete)
    if release == "new" and delete:
        assert not kick.exists()               # Fourier's Pool copy goes, the bank's stays


# --- 7. FAT: case folding and 2-second times ---------------------------------------------------

@both
def test_7_fat_times_alone(stick, tmp_path, release, delete):
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    mod.save_bank("Set F-Kit", 1)
    sim.fat_touch(alm, fold=False)
    r = _second_sync(tmp_path, alm, render, mod, release, delete)
    if release == "same":
        assert "Copied 0, replaced 0, deleted 0" in _flat(r)


SQ4_1 = pytest.mark.xfail(strict=True, reason=(
    "SQ4-1: on a stick that ignores case, a card file spelled unlike the render whose time "
    "moved is hashed under the render's spelling (safety.plan_sync, card_md5(rel)): a KeyError, "
    "shown as 'fourier sync stopped: <path>'"))
SQ4_4 = pytest.mark.xfail(strict=True, reason=(
    "SQ4-4: check_card_dest compares --delete's card files with the render and the record by "
    "exact case, so a folded stick's own Fourier files are refused as someone else's (then SQ4-1)"))


@pytest.mark.parametrize("release,delete", [
    pytest.param("same", False, marks=SQ4_1), pytest.param("same", True, marks=SQ4_4),
    pytest.param("new", False, marks=SQ4_1), pytest.param("new", True, marks=SQ4_4)])
def test_7_fat_case_folding_and_times(stick, tmp_path, monkeypatch, release, delete):
    from fourier import safety
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    sim.fat_touch(alm, fold=True)
    monkeypatch.setattr(safety, "ignores_case", lambda dest, names: True)
    _second_sync(tmp_path, alm, render, mod, release, delete)


@pytest.mark.xfail(strict=True, reason="SQ4-2: bank_of matches 'Set '/'Bank ' by case, so on a "
                                       "stick whose folders read 'set f-kit/bank 1' a bank the "
                                       "module saved isn't seen as one and --overwrite-changed "
                                       "replaces its channels")
def test_7_a_saved_bank_in_folded_folders_stays_whole(stick, tmp_path, monkeypatch):
    """Only the set and bank folders fold (as the module or a copy tool might spell them), so
    the files keep the render's names and no KeyError (SQ4-1) hides this."""
    from fourier import safety
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    kit = alm / "Set F-Kit"
    (kit / "Bank 1").rename(kit / "bank 1")
    kit.rename(alm / "set f-kit")
    os.symlink("set f-kit", alm / "Set F-Kit")
    os.symlink("bank 1", alm / "set f-kit" / "Bank 1")
    monkeypatch.setattr(safety, "ignores_case", lambda dest, names: True)

    def shorter(ram):                          # the user moved the end cue in: the save clips
        from fourier.devices import squid_meta as SM
        for c in ram:
            if c:
                end = c.meta.cue_sets[-1].end - 2000
                c.meta.cue_sets = [s for s in c.meta.cue_sets if s.end <= end] or [SM.CueSet(0, 0, end)]

    mod.save_bank("set f-kit", 1, tweak=shorter)
    before = _theirs(alm, mod)
    r = _sync(tmp_path, alm, render, "--overwrite-changed")
    _ok(r)
    assert _theirs(alm, mod) == before
    assert "saved on the module" in _flat(r)


# --- 8. a sync killed half way ---------------------------------------------------------------

class Killed(BaseException):
    """The process killed between two files."""


@pytest.mark.parametrize("after", [1, 3])
@pytest.mark.parametrize("delete", [False, True])
def test_8_a_sync_killed_between_files_then_the_next(stick, tmp_path, monkeypatch, after, delete):
    import fourier.platforms as plat
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    mod.save_bank("Set F-Jungle", 2)
    before = _theirs(alm, mod)
    _new_release(render, swap=("Set F-Jungle/Bank 1/1", "Set F-Jungle/Bank 1/2",
                               "Set F-Brk5/Bank 1/1", "Set F-Brk5/Bank 1/2"))
    real, n = plat.copy_file_whole, [0]

    def dying(src, dst, tmp_suffix=".fourier-tmp"):
        if n[0] == after:
            raise Killed
        n[0] += 1
        real(src, dst, tmp_suffix)

    monkeypatch.setattr(plat, "copy_file_whole", dying)
    with pytest.raises(Killed):
        _sync(tmp_path, alm, render, *(["--delete"] if delete else []))
    assert n[0] == after and _theirs(alm, mod) == before
    monkeypatch.setattr(plat, "copy_file_whole", real)
    r = _sync(tmp_path, alm, render, *(["--delete"] if delete else []))
    _ok(r)
    assert _theirs(alm, mod) == before and sim.unloadable(alm) == []
    card = _md5s(alm)
    for rel, m in _render_files(render).items():     # Fourier's, but for the saved bank
        if not rel.startswith("Set F-Jungle/Bank 2/"):
            assert card.get(rel) == m, rel
    assert not (alm / "Set F-Jungle" / "Bank 1" / "1" / "Break_01.wav").exists()


# --- 9. a release that drops a set or a bank, with --delete ----------------------------------

def test_9_delete_takes_fouriers_banks_and_keeps_what_the_module_touched(stick, tmp_path):
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    mod.save_bank("Set F-Kit", 2)                                  # saved
    mod.edit_settings(next((alm / "Set F-Jungle" / "Bank 3" / "1").glob("*.wav")))   # edited
    added = mod.new_bank("Set F-Melody", from_bank=("Set F-Melody", 1))              # added
    before = _theirs(alm, mod)
    _new_release(render, drop=("Set F-Kit", "Set F-Melody", "Set F-Jungle/Bank 3",
                               "Set F-Jungle/Bank 2"), swap=())
    r = _sync(tmp_path, alm, render, "--delete")
    _ok(r)
    assert _theirs(alm, mod) == before and sim.unloadable(alm) == []
    assert not (alm / "Set F-Kit" / "Bank 1").exists()
    assert not (alm / "Set F-Melody" / "Bank 1").exists()
    assert not (alm / "Set F-Jungle" / "Bank 2").exists()
    assert (alm / "Set F-Melody" / f"Bank {added}").is_dir()
    assert {p.name for p in (alm / "Set F-Kit").iterdir()} == {"Bank 2"}


# --- 10. a stick from an older layout ----------------------------------------------------------

@both
@pytest.mark.parametrize("newline", [False, True])
def test_10_an_older_layout_on_the_stick(stick, tmp_path, release, delete, newline):
    """The default banks hold chan-00x.wav at the bank root (the fallback, p.22) and info.txt
    with or without a newline; the module loads one through the fallback and saves it into
    numbered folders, and a Fourier bank gets a fallback file by hand."""
    alm, render, mod = stick
    sim.rename_info(alm, None, 2, "Qzv OLD", newline=newline)
    assert _sync(tmp_path, alm, render).exit_code == 0
    mod.save_bank(None, 1)
    fb = alm / "Set F-Jungle" / "Bank 2"
    shutil.rmtree(fb / "2")
    sim.plain_wav(fb / "Chan-002.wav", seed=3)
    sim.rename_info(alm, "Set F-Jungle", 2, "OLD", newline=newline)
    r = _second_sync(tmp_path, alm, render, mod, release, delete,
                     also=("Set F-Jungle/Bank 2",))
    assert "Set F-Jungle/Bank 2: saved on the module" in _flat(r)


def test_8_a_delete_killed_between_removes_then_the_next(stick, tmp_path, monkeypatch):
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    mod.save_bank("Set F-Kit", 1)
    before = _theirs(alm, mod)
    _new_release(render, drop=("Set F-Jungle", "Set F-Kit"), swap=())
    real, n = os.remove, [0]

    def dying(path, *a, **k):
        if str(path).startswith(str(alm)):
            if n[0] == 2:
                raise Killed
            n[0] += 1
        real(path, *a, **k)

    monkeypatch.setattr(os, "remove", dying)
    with pytest.raises(Killed):
        _sync(tmp_path, alm, render, "--delete")
    monkeypatch.setattr(os, "remove", real)
    assert _theirs(alm, mod) == before
    r = _sync(tmp_path, alm, render, "--delete")
    _ok(r)
    assert _theirs(alm, mod) == before and sim.unloadable(alm) == []
    assert not (alm / "Set F-Jungle").exists() and not (alm / "Set F-Kit" / "Bank 2").exists()


def test_8_the_module_saves_into_a_set_a_killed_first_sync_left_half_made(stick, tmp_path, monkeypatch):
    """The first sync dies once Set F-Jungle/Bank 1 is on the stick; the user plays it and
    saves a new bank, which takes Bank 2, a bank the record already counts as Fourier's."""
    import fourier.platforms as plat
    alm, render, mod = stick
    first = sorted(k for k in _render_files(render) if k < "Set F-Jungle/Bank 2")
    real, n = plat.copy_file_whole, [0]

    def dying(src, dst, tmp_suffix=".fourier-tmp"):
        if n[0] == len(first):
            raise Killed
        n[0] += 1
        real(src, dst, tmp_suffix)

    monkeypatch.setattr(plat, "copy_file_whole", dying)
    with pytest.raises(Killed):
        _sync(tmp_path, alm, render)
    monkeypatch.setattr(plat, "copy_file_whole", real)
    assert (alm / "Set F-Jungle" / "Bank 1" / "info.txt").exists()
    assert not (alm / "Set F-Jungle" / "Bank 2").exists()
    assert mod.new_bank("Set F-Jungle", from_bank=("Set F-Jungle", 1)) == 2
    for extra in ((), ("--delete",)):
        before = _theirs(alm, mod)
        r = _sync(tmp_path, alm, render, *extra)
        _ok(r)
        assert _theirs(alm, mod) == before and sim.unloadable(alm) == []
        assert "Set F-Jungle/Bank 2: saved on the module; kept as it is" in _flat(r)
