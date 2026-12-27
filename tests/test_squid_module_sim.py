"""The Squid sync against a simulated module (tests/squid_module_sim.py).

Each scenario renders, syncs, lets the module (or the user on a computer) change the stick,
renders again (the same release or a new one) and syncs again, with and without --delete. The
proof is the stick's files by md5: the user's are byte-identical after the second sync, or the
sync refused with a message. Every sync must also leave a stick the module can load
(squid_module_sim.unloadable), on which squid_check, the model of the Squid's loader, finds no
ERROR."""
from __future__ import annotations

import hashlib
import os
import shutil
import traceback
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from fourier.devices import squid_check
from fourier.devices import squid_meta as SM
from fourier.packs import render as R
from fourier.packs import squid as Q

from . import squid_module_sim as sim
from .test_squid_device import _dev, _master

FSETS = ("set f-brk", "set f-dnb", "set f-drum", "set f-kit", "set f-scene", "set f-tone")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """The render these scenarios sync: the package's drum and tone sets and a kit bin (its
    sampler bins and F-Keys left out, so a stick holds the default set, the user's and Fourier's within 16 even when the
    simulated FAT card lists every one twice)."""
    import yaml

    from fourier.packs import squid as Q
    tmp = tmp_path_factory.mktemp("sq4")
    doc = yaml.safe_load(Q.TEMPLATES.read_text())
    for name in ("Waves", "Chops", "Rise", "Record", "Keys"):
        doc.pop(name)
    # a kit bin of two banks on the scenes' 3 to 5 (the retired F-Kit), which these scenarios
    # save into and drop banks from
    doc["Kits"] = {"set": "F-Kit", "bank": "KIT", "channels": [3, 4, 5]}
    (tmp / "devices").mkdir()
    (tmp / "devices" / "squid_templates.yaml").write_text(yaml.safe_dump(doc))
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FOURIER_DEVICES", str(tmp / "devices"))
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
    """Every file under root (dotfiles too, links and "._" twins left out) and its md5. On a
    real card macOS writes a twin beside each file and folder and rewrites a folder's whenever
    the folder changes, the user's included."""
    out = {}
    for dp, _dns, fns in os.walk(root):
        for f in fns:
            p = Path(dp) / f
            if not p.is_symlink() and not f.startswith("._"):
                out[p.relative_to(root).as_posix()] = hashlib.md5(p.read_bytes()).hexdigest()
    return out


def _theirs(alm: Path, mod: sim.Module, also=(), fsets=FSETS) -> dict[str, str]:
    """The user's files: everything outside Pool/Fourier and Fourier's sets (fsets), and
    everything in a bank the module wrote or in the folders `also` names (relative to alm)."""
    mine = {t.casefold() for t in (*mod.touched, *also)}
    out = {}
    for rel, m in _md5s(alm).items():
        low = rel.casefold()
        if any(low.startswith(t + "/") for t in mine) or not (
                low.startswith("pool/fourier/") or low.split("/")[0] in fsets):
            out[rel] = m
    return out


def _ok(r, refused_ok: bool = False) -> None:
    """A sync that ended: no crash, and either done or (refused_ok) stopped with a message."""
    tb = "".join(traceback.format_exception(r.exception)) if r.exception and not isinstance(
        r.exception, SystemExit) else ""
    assert not tb, r.output + tb
    assert r.exit_code == 0 or refused_ok, r.output


def _loads(alm: Path, mod: sim.Module) -> None:
    """The stick loads as Fourier and the user meant it: nothing the simulated module can't
    load, and no ERROR from squid_check."""
    assert sim.unloadable(alm) == []
    r = squid_check.check(alm.parent)
    assert r.count("ERROR") == 0, squid_check.summary(r)


def _render_files(render: Path) -> dict[str, str]:
    return {k: v for k, v in _md5s(render).items() if not k.startswith(".")}


def _new_release(render: Path, drop=("Set F-Kit/Bank 2",), swap=("Set F-Brk/Bank 1/1",)) -> None:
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
    _loads(alm, mod)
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
    assert sorted(p.relative_to(bank).as_posix() for p in bank.rglob("*")
                  if p.is_file() and not p.name.startswith("._"))[:3] == [
        "1/chan-001.wav", "2/chan-002.wav", "3/S3snare_a.wav"]
    empty = bank / "1" / "chan-001.wav"
    assert empty.stat().st_size == 1900 and SM.find_busy(empty.read_bytes())[:4] == bytes.fromhex("74563412")
    for ch in range(1, 9):
        f = sim.channel_file(bank, ch)
        assert SM.read_wav(f, ch - 1)[1].speed == 32750
    sets = SM.read_wav(bank / "5" / "K5kick_a.wav", 4)[1].cue_sets      # the kit's kicks
    assert len(sets) > 1 and all(a.end == b.start for a, b in zip(sets, sets[1:]))
    _loads(alm, mod)
    assert int(empty.stat().st_mtime) == sim.MODULE_MTIME


# --- 1. a bank Fourier wrote, saved on the module -------------------------------------------

# what os.path.samefile said on real volumes, macOS's msdos and exfat drivers (2026-12)
REAL_FOLDS = [("CAF\u00c9", "Caf\u00e9", True, True), ("KISS", "Kiss", True, True),
              ("Cafe\u0301", "Caf\u00e9", True, True), ("Ki\u00df", "Kiss", False, False),
              ("K\u0131ss", "Kiss", False, False), ("Ki\u017fs", "Kiss", False, False),
              ("\u00b5u", "\u039cu", False, False), ("\u0431\u0430\u0441", "\u0411\u0430\u0441", False, True),
              ("\u0161um", "\u0160um", False, True)]


@pytest.mark.parametrize("a,b,fat,exfat", REAL_FOLDS)
def test_the_sims_folds_are_the_real_drivers(a, b, fat, exfat):
    assert (sim.FOLDS["fat"](a) == sim.FOLDS["fat"](b)) == fat
    assert (sim.FOLDS["exfat"](a) == sim.FOLDS["exfat"](b)) == exfat


@both
def test_1_a_bank_saved_on_the_module_is_kept(stick, tmp_path, release, delete):
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    mod.save_bank("Set F-Brk", 1)
    r = _second_sync(tmp_path, alm, render, mod, release, delete)
    assert "Set F-Brk/Bank 1: saved on the module; kept as it is" in _flat(r)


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
    mod.edit_settings(next((alm / "Set F-Brk" / "Bank 1" / "2").glob("*.wav")))
    r = _second_sync(tmp_path, alm, render, mod, release, delete)
    assert "Set F-Brk/Bank 1: saved on the module" in _flat(r)


# --- 3. a new bank the module saved into a Fourier set ----------------------------------------

@both
def test_3_a_bank_the_module_added_to_a_fourier_set_is_kept(stick, tmp_path, release, delete):
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    n = mod.new_bank("Set F-Brk", from_bank=("Set F-Brk", 2))
    assert n == 5
    _second_sync(tmp_path, alm, render, mod, release, delete)
    assert (alm / "Set F-Brk" / "Bank 5" / "1").is_dir()


@pytest.mark.parametrize("delete", [False, True])
def test_3_a_release_that_adds_the_bank_the_module_made_keeps_the_modules(stick, tmp_path, delete):
    alm, render, mod = stick
    shutil.rmtree(render / "Set F-Brk" / "Bank 4")         # release 1: three Brk banks
    R.write_render_marker(render, "squid_salmple")
    assert _sync(tmp_path, alm, render).exit_code == 0
    assert mod.new_bank("Set F-Brk", from_bank=(None, 1)) == 4
    before = _theirs(alm, mod)
    shutil.copytree(tmp_path / "renders" / "squid_salmple" / "Set F-Brk" / "Bank 1",
                    render / "Set F-Brk" / "Bank 4")       # release 2 adds Bank 4
    R.write_render_marker(render, "squid_salmple")
    r = _sync(tmp_path, alm, render, *(["--delete"] if delete else []))
    _ok(r)
    assert _theirs(alm, mod) == before
    _loads(alm, mod)
    assert "Set F-Brk/Bank 4: made on the module; kept as it is" in _flat(r)


# --- 4. a bank renamed or deleted by hand ----------------------------------------------------

@both
@pytest.mark.parametrize("how", ["deleted", "renamed", "info"])
def test_4_a_bank_renamed_or_deleted_by_hand(stick, tmp_path, release, delete, how):
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    also = ()
    if how == "deleted":
        sim.delete_bank(alm, "Set F-Brk", 2)
    elif how == "renamed":
        also = (sim.rename_bank(alm, "Set F-Brk", 2, 9),)
    else:
        also = (sim.rename_info(alm, "Set F-Brk", 1, "MY BREAKS LONG"),)
    _second_sync(tmp_path, alm, render, mod, release, delete, also=also)
    if how != "info":                       # Fourier's Bank 2 comes back where it was
        assert sorted(_md5s(alm / "Set F-Brk" / "Bank 2").values()) == sorted(
            _render_files(render / "Set F-Brk" / "Bank 2").values())


# --- 5. the user's own sets beside Fourier's -------------------------------------------------

@both
def test_5_a_users_set_beside_fouriers_with_16_sets(stick, tmp_path, release, delete):
    alm, render, mod = stick
    for name in ("Acme", "Zorbl", "Qzv", "Acme2", "Zorbl2", "Qzv2", "Acme3", "Zorbl3"):
        sim.add_own_set(alm, name)                 # 9 of the user's, 6 of Fourier's, default
    assert _sync(tmp_path, alm, render).exit_code == 0
    assert len([p for p in alm.iterdir() if p.name.startswith("Set ")]) + 1 == 16
    _second_sync(tmp_path, alm, render, mod, release, delete)


def test_5_a_users_set_made_after_the_sync_with_a_release_adding_a_set(stick, tmp_path):
    alm, render, mod = stick
    for i in range(9):
        sim.add_own_set(alm, f"Qzv{i}")
    sim.rmtree(alm / "Set Northwnd")
    (render / "Set F-Tone").rename(tmp_path / "tone")      # release 1: five sets
    R.write_render_marker(render, "squid_salmple")
    assert _sync(tmp_path, alm, render).exit_code == 0
    (tmp_path / "tone").rename(render / "Set F-Tone")       # release 2 adds the sixth
    R.write_render_marker(render, "squid_salmple")
    sim.add_own_set(alm, "Zorbl")                             # 16 on the stick already
    whole = _md5s(alm)
    for extra in ((), ("--delete",)):
        r = _sync(tmp_path, alm, render, *extra)
        _ok(r, refused_ok=True)
        assert r.exit_code == 1 and "the stick would end with 17 bank sets" in _flat(r)
        assert _md5s(alm) == whole


@pytest.mark.parametrize("delete", [False, True])
def test_5_the_pool_folder_full_of_the_users_entries(stick, tmp_path, delete):
    """The module lists 256 entries a Pool folder (p.21): a sync that would add Pool/Fourier
    to a Pool already holding 256 stops before it writes anything."""
    alm, render, mod = stick
    for i in range(255):                       # with Acme: 256 entries in Pool
        sim.plain_wav(alm / "Pool" / f"Zorbl_{i:03d}.wav", frames=10, seed=i)
    whole = _md5s(alm)
    r = _sync(tmp_path, alm, render, *(["--delete"] if delete else []))
    _ok(r, refused_ok=True)
    assert r.exit_code == 1 and _md5s(alm) == whole
    assert "the Squid lists 256 entries a Pool folder" in _flat(r)
    assert "Pool: 256 entries now, 257 after" in _flat(r) and "Nothing was copied" in _flat(r)
    _loads(alm, mod)
    (alm / "Pool" / "Zorbl_000.wav").unlink()  # 255: Pool/Fourier fits
    _ok(_sync(tmp_path, alm, render))
    _loads(alm, mod)


def test_5_a_fourier_pool_folder_the_user_filled(stick, tmp_path):
    """The same holds in Fourier's own Pool folders: a family folder the user filled with
    folders of their own, which the render's files would take past 256."""
    alm, render, mod = stick
    kicks = alm / "Pool" / "Fourier" / "01_KICKS" / "kicks"
    for i in range(253):                       # and the render's 4 kicks: 257
        (kicks / f"Zorbl_{i:03d}").mkdir(parents=True)
    whole = _md5s(alm)
    r = _sync(tmp_path, alm, render)
    _ok(r, refused_ok=True)
    assert r.exit_code == 1 and _md5s(alm) == whole
    assert "Pool/Fourier/01_KICKS/kicks: 253 entries now, 257 after" in _flat(r)


def test_5_a_full_fourier_folder_a_delete_keeps_at_256(stick, tmp_path):
    """A family folder at 256, and a release that drops one kick and adds another: --delete
    leaves it at 256 and syncs; without --delete the old kick would stay, so it stops."""
    alm, render, mod = stick
    kicks = alm / "Pool" / "Fourier" / "01_KICKS" / "kicks"
    for i in range(252):                       # and the render's 4 kicks: 256
        (kicks / f"Zorbl_{i:03d}").mkdir(parents=True)
    _ok(_sync(tmp_path, alm, render))
    rkicks = render / "Pool" / "Fourier" / "01_KICKS" / "kicks"
    (rkicks / "kick_c.wav").rename(rkicks / "Kick_E.wav")
    R.write_render_marker(render, "squid_salmple")
    whole = _md5s(alm)
    r = _sync(tmp_path, alm, render)
    _ok(r, refused_ok=True)
    assert r.exit_code == 1 and _md5s(alm) == whole
    assert "Pool/Fourier/01_KICKS/kicks: 256 entries now, 257 after" in _flat(r)
    _ok(_sync(tmp_path, alm, render, "--delete"))
    names = [p.name for p in kicks.iterdir()]
    assert len(names) == 256 and "Kick_E.wav" in names and "kick_c.wav" not in names
    _loads(alm, mod)


# --- 6. a Pool file saved into a bank through the module -------------------------------------

@both
@pytest.mark.parametrize("into", ["default", "fourier"])
def test_6_a_pool_file_saved_into_a_bank(stick, tmp_path, release, delete, into):
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    kick = next(p for p in (alm / "Pool" / "Fourier").rglob("kick_b.wav"))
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


@pytest.mark.needs_case_sensitive_tmp
@both
def test_7_fat_case_folding_and_times(stick, tmp_path, monkeypatch, release, delete):
    """SQ4-1: the card's files are found, hashed and recorded under the card's spelling;
    SQ4-4: --delete takes them as Fourier's under any spelling."""
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    sim.fat_touch(alm, fold=True)
    sim.fat_card(monkeypatch)
    r = _second_sync(tmp_path, alm, render, mod, release, delete)
    if release == "same":
        assert "Copied 0, replaced 0, deleted 0" in _flat(r)
    elif not delete:                           # Set F-Kit/Bank 2, dropped, stays: Fourier's
        assert "(8 the render doesn't have: 8 an earlier sync wrote)" in _flat(r)


@pytest.mark.needs_case_sensitive_tmp
def test_7_a_new_release_replaces_a_file_under_the_cards_spelling(stick, tmp_path, monkeypatch):
    """A file the render changed is written over the card's spelling of it, so a folder never
    holds it twice."""
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    sim.fat_touch(alm, fold=True)
    sim.fat_card(monkeypatch)
    kick = render / "Pool" / "Fourier" / "01_KICKS" / "kicks" / "kick_c.wav"
    data = bytearray(kick.read_bytes())
    data[-10:] = b"\x22" * 10                  # other audio, same name
    kick.write_bytes(bytes(data))
    R.write_render_marker(render, "squid_salmple")
    r = _sync(tmp_path, alm, render)
    _ok(r)
    assert "Copied 0, replaced 1, deleted 0" in _flat(r)
    folder = alm / "pool" / "fourier" / "01_kicks" / "kicks"
    assert sorted(p.name for p in folder.iterdir()) == ["kick_a.wav", "kick_b.wav", "kick_c.wav",
                                                       "kick_d.wav"]
    assert (folder / "kick_c.wav").read_bytes() == bytes(data)
    _loads(alm, mod)


KICKS = Path("Pool/Fourier/01_KICKS/kicks")


def _beside(stick, tmp_path, ours, theirs, fat=True):
    """A release adds `ours` to Fourier's kicks beside the user's own `theirs`, a name FAT keeps
    apart from it: FatFs and macOS's msdosfs fold only a-z and Latin-1 letters, so "ß", "ı",
    "ſ" and "µ" stay themselves, as this disk keeps them."""
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    shutil.copy(render / KICKS / "kick_a.wav", render / KICKS / ours)
    R.write_render_marker(render, "squid_salmple")
    user = alm / KICKS / theirs
    sim.plain_wav(user, seed=99)
    return alm, render, mod, user


# "ß", "ſ" and "µ" fold on a Mac's APFS, so its temp disk can't stand in for the card there
_APFS_FOLDS = pytest.mark.needs_case_sensitive_tmp
APART = [pytest.param("Kiss_X.wav", "Kiß_X.wav", marks=_APFS_FOLDS),
         ("Kiss_X.wav", "K\u0131ss_X.wav"),
         pytest.param("Kiss_X.wav", "Ki\u017fs_X.wav", marks=_APFS_FOLDS),
         pytest.param("\u039cu_X.wav", "\u00b5u_X.wav", marks=_APFS_FOLDS)]


@pytest.mark.parametrize("ours,theirs", APART)
@pytest.mark.parametrize("extra", [(), ("--overwrite-changed",)])
def test_7_a_name_fat_keeps_apart_is_never_the_renders(stick, tmp_path, monkeypatch, extra,
                                                        ours, theirs):
    """Kiß_X.wav, Kıss_X.wav and Kiſs_X.wav aren't the card's spelling of Kiss_X.wav, nor µu_X
    of Μu_X (Python's upper() and casefold() would say they are): the user's file stays and
    the render's lands beside it."""
    alm, render, mod, user = _beside(stick, tmp_path, ours, theirs)
    sim.fat_card(monkeypatch)
    before = user.read_bytes()
    r = _sync(tmp_path, alm, render, *extra)
    _ok(r, refused_ok=True)
    assert user.read_bytes() == before
    assert (alm / KICKS / ours).read_bytes() == (render / KICKS / ours).read_bytes()


@pytest.mark.needs_case_sensitive_tmp
def test_7_a_pair_is_one_file_on_the_card_or_two(stick, tmp_path, monkeypatch):
    """The key folds Kiß_X.wav onto Kiss_X.wav, and this disk, asked itself (os.path.samefile),
    keeps them apart: the sync pairs a render file with another spelling only when the card
    opens both as one file."""
    from fourier import card
    alm, render, mod, user = _beside(stick, tmp_path, "Kiss_X.wav", "Kiß_X.wav")
    monkeypatch.setattr(card, "ignores_case", lambda dest, names: True)   # and this disk's
    before = user.read_bytes()
    _ok(_sync(tmp_path, alm, render, "--overwrite-changed"), refused_ok=True)
    assert user.read_bytes() == before and (alm / KICKS / "Kiss_X.wav").is_file()


@pytest.mark.needs_case_sensitive_tmp
def test_7_latin_1_letters_still_pair(stick, tmp_path, monkeypatch):
    """É is é's upper case on FAT: a card that spells Café_X.wav as CAFÉ_X.wav holds the
    render's file, and the sync finds it there."""
    alm, render, mod = stick
    shutil.copy(render / KICKS / "kick_a.wav", render / KICKS / "Café_X.wav")
    R.write_render_marker(render, "squid_salmple")
    assert _sync(tmp_path, alm, render).exit_code == 0
    (alm / KICKS / "Café_X.wav").rename(alm / KICKS / "CAFÉ_X.wav")
    sim.fat_card(monkeypatch)
    r = _sync(tmp_path, alm, render)
    _ok(r)
    assert "Copied 0, replaced 0, deleted 0" in _flat(r)
    assert not (alm / KICKS / "Café_X.wav").exists()


def test_7_a_name_the_card_lists_decomposed_is_the_renders(stick, tmp_path, monkeypatch):
    """macOS lists a FAT name decomposed (NFD) and looks it up precomposed (NFC): the render's
    Café_K.wav is the card's, so a module edit to it is kept, never copied over, and the card's
    listed spelling is the one written to."""
    import os
    import unicodedata

    from fourier import safety
    alm, render, mod = stick
    nfc = unicodedata.normalize("NFC", "Café_K.wav")
    shutil.copy(render / KICKS / "kick_a.wav", render / KICKS / nfc)
    R.write_render_marker(render, "squid_salmple")
    assert _sync(tmp_path, alm, render).exit_code == 0
    nfd = unicodedata.normalize("NFD", nfc)
    os.rename(alm / KICKS / nfc, alm / KICKS / nfd)
    with open(alm / KICKS / nfd, "ab") as f:
        f.write(b"\0" * 64)                     # the module saved an edit into it
    sim.fat_card(monkeypatch)
    plan = safety.plan_sync("squid_salmple", render, R.read_render_marker(render)["files"],
                            alm, alm.parent, roots=("Pool/Fourier",), bank_sets=True)
    rel = (KICKS / nfc).as_posix()
    assert rel in plan.kept and rel not in plan.copy
    assert plan.card_names[rel] == (KICKS / nfd).as_posix()


def test_7_the_twins_macos_leaves_beside_fouriers_folders_go(stick, tmp_path, monkeypatch):
    """macOS gives every file and folder it writes on FAT or exFAT a "._" twin. On real volumes
    the sweep left the folders' ones: ALM022/._Set F-Brk, Pool/._Fourier, Set F-Kit/._Bank 1.
    A sync sweeps the twins of Fourier's files and folders, a --delete's removed set's too, and
    never one of the user's."""
    alm, render, mod = stick
    users = [alm / "._Set Northwnd", alm / "Pool" / "._Acme", alm / "._Bank 1", alm / "._Pool"]
    for u in users:
        u.write_bytes(b"theirs")
    sim.apple_double(monkeypatch, alm.parent)

    def fouriers():                             # twins left of Fourier's files and folders
        out = []
        for p in alm.rglob("._*"):
            beside = p.with_name(p.name[2:]).relative_to(alm).as_posix().casefold()
            if beside.startswith("pool/fourier") or beside.split("/")[0] in FSETS:
                out.append(p.relative_to(alm).as_posix())
        return sorted(out)
    _ok(_sync(tmp_path, alm, render))
    assert fouriers() == [] and all(u.read_bytes() == b"theirs" for u in users)
    shutil.rmtree(render / "Set F-Kit")
    R.write_render_marker(render, "squid_salmple")
    _ok(_sync(tmp_path, alm, render, "--delete"))
    assert not (alm / "Set F-Kit").exists()
    assert fouriers() == [] and all(u.read_bytes() == b"theirs" for u in users)
    _loads(alm, mod)


def test_5_the_pool_counts_what_the_squid_lists(stick, tmp_path):
    """Text files in Pool aren't listed (squid_check, the model of the loader, leaves them out),
    so they don't count toward 256: 250 WAVs, Acme and 10 notes take Pool/Fourier."""
    alm, render, mod = stick
    for i in range(250):
        sim.plain_wav(alm / "Pool" / f"Zorbl_{i:03d}.wav", frames=10, seed=i)
    for i in range(10):
        (alm / "Pool" / f"notes_{i}.txt").write_text("Qzv")
    _ok(_sync(tmp_path, alm, render))
    pool = next(f for f in squid_check.check(alm.parent).pool if f.path == "Pool")
    assert len(pool.entries) == 252
    _loads(alm, mod)


def _bank_md5s(d: Path) -> dict[str, str]:
    return {k: v for k, v in _md5s(d).items()}


@pytest.mark.parametrize("twin", ["Set F-K\u0131t", "Set F-\u212ait"])   # dotless i, Kelvin sign
@pytest.mark.parametrize("fs", ["fat", "exfat"])
def test_7_a_users_set_alike_to_fouriers_is_another_folder(stick, tmp_path, monkeypatch, twin, fs):
    """The user's Set F-Kıt beside Fourier's Set F-Kit, two folders on the card: the sync finds
    Fourier's bank where the card has it, so a bank the module saved there stays, and the
    user's set is left alone."""
    alm, render, mod = stick
    _ok(_sync(tmp_path, alm, render))
    mod.save_bank("Set F-Kit", 2)
    saved = _bank_md5s(alm / "Set F-Kit" / "Bank 2")
    if sim.FOLDS[fs](twin) == sim.FOLDS[fs]("Set F-Kit"):
        pytest.skip("this file system folds them to one folder")
    sim.plain_wav(alm / twin / "Bank 7" / "1" / "mine.wav", seed=3)
    mine = _md5s(alm / twin)
    _new_release(render, drop=(), swap=("Set F-Kit/Bank 2/3",))
    sim.fat_card(monkeypatch, fs)
    r = _sync(tmp_path, alm, render)
    _ok(r)
    assert _bank_md5s(alm / "Set F-Kit" / "Bank 2") == saved
    assert _md5s(alm / twin) == mine and "Set F-Kit/Bank 2: saved on the module" in _flat(r)


@pytest.mark.parametrize("fs", ["fat", "exfat"])
def test_7_two_files_fourier_wrote_alike_keep_a_record_each(stick, tmp_path, monkeypatch, fs):
    """Fourier writes Kiss_X.wav and Kiß_X.wav, two files on the card. Each keeps its own
    record, so a module edit to Kiß_X.wav is kept when the next release changes Kiss_X.wav,
    and --delete never takes the user's Kiß_X.wav for Fourier's Kiss_X.wav."""
    from fourier import safety
    alm, render, mod = stick
    shutil.copy(render / KICKS / "kick_a.wav", render / KICKS / "Kiss_X.wav")
    shutil.copy(render / KICKS / "kick_b.wav", render / KICKS / "Kiß_X.wav")
    if os.path.samefile(render / KICKS / "Kiss_X.wav", render / KICKS / "Kiß_X.wav"):
        pytest.skip("the render's own disk opens Kiss_X.wav and Kiß_X.wav as one file (a Mac's "
                    "APFS folds ß), so the render can't hold both")
    R.write_render_marker(render, "squid_salmple")
    sim.fat_card(monkeypatch, fs)
    _ok(_sync(tmp_path, alm, render))
    state = safety.synced_state("squid_salmple", alm, alm.parent, ("Pool/Fourier",))[0]
    assert {(KICKS / n).as_posix() for n in ("Kiss_X.wav", "Kiß_X.wav")} <= set(state)
    with open(alm / KICKS / "Kiß_X.wav", "ab") as f:
        f.write(b"\0" * 64)                     # the module saved an edit into it
    edited = (alm / KICKS / "Kiß_X.wav").read_bytes()
    with open(render / KICKS / "Kiss_X.wav", "ab") as f:
        f.write(b"\1" * 64)                     # the next release changes Kiss_X
    R.write_render_marker(render, "squid_salmple")
    _ok(_sync(tmp_path, alm, render, "--delete"), refused_ok=True)
    assert (alm / KICKS / "Kiß_X.wav").read_bytes() == edited
    assert (alm / KICKS / "Kiss_X.wav").read_bytes() == (render / KICKS / "Kiss_X.wav").read_bytes()


@pytest.mark.needs_case_sensitive_tmp
@pytest.mark.parametrize("fs", ["fat", "exfat"])
def test_7_delete_takes_fouriers_file_and_not_the_users_alike(stick, tmp_path, monkeypatch, fs):
    """Fourier wrote Kiss_X.wav, the user adds Kiß_X.wav, the release drops Kiss_X: --delete
    names the user's file and stops, and never takes it for Fourier's."""
    alm, render, mod = stick
    shutil.copy(render / KICKS / "kick_a.wav", render / KICKS / "Kiss_X.wav")
    R.write_render_marker(render, "squid_salmple")
    _ok(_sync(tmp_path, alm, render))
    user = alm / KICKS / "Kiß_X.wav"
    sim.plain_wav(user, seed=77)
    before = user.read_bytes()
    (render / KICKS / "Kiss_X.wav").unlink()
    R.write_render_marker(render, "squid_salmple")
    sim.fat_card(monkeypatch, fs)
    for extra in ((), ("--overwrite-changed",)):       # refused: the user's file is in the way
        r = _sync(tmp_path, alm, render, "--delete", *extra)
        _ok(r, refused_ok=True)
        assert user.read_bytes() == before and "Kiß_X.wav" in _flat(r)


@pytest.mark.needs_case_sensitive_tmp
def test_7_a_saved_bank_in_folded_folders_stays_whole(stick, tmp_path, monkeypatch):
    """SQ4-2: a bank folder is one under any case, so a bank the module saved in 'set f-kit/bank
    1' stays whole with --overwrite-changed. Only the set and bank folders fold (as the module
    or a copy tool might spell them), so the files keep the render's names."""
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    kit = alm / "Set F-Kit"
    (kit / "Bank 1").rename(kit / "bank 1")
    kit.rename(alm / "set f-kit")
    os.symlink("set f-kit", alm / "Set F-Kit")
    os.symlink("bank 1", alm / "set f-kit" / "Bank 1")
    sim.fat_card(monkeypatch)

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
    mod.save_bank("Set F-Brk", 2)
    before = _theirs(alm, mod)
    _new_release(render, swap=("Set F-Brk/Bank 1/1", "Set F-Brk/Bank 1/2",
                               "Set F-Scene/Bank 1/1", "Set F-Scene/Bank 1/2"))
    real, n = plat.copy_file_whole, [0]

    def dying(src, dst, *a):
        if n[0] == after:
            raise Killed
        n[0] += 1
        real(src, dst, *a)

    monkeypatch.setattr(plat, "copy_file_whole", dying)
    with pytest.raises(Killed):
        _sync(tmp_path, alm, render, *(["--delete"] if delete else []))
    assert n[0] == after and _theirs(alm, mod) == before
    monkeypatch.setattr(plat, "copy_file_whole", real)
    r = _sync(tmp_path, alm, render, *(["--delete"] if delete else []))
    _ok(r)
    assert _theirs(alm, mod) == before
    _loads(alm, mod)
    card = _md5s(alm)
    for rel, m in _render_files(render).items():     # Fourier's, but for the saved bank
        if not rel.startswith("Set F-Brk/Bank 2/"):
            assert card.get(rel) == m, rel
    assert not (alm / "Set F-Brk" / "Bank 1" / "1" / "B1break_01.wav").exists()


# --- 9. a release that drops a set or a bank, with --delete ----------------------------------

def test_9_delete_takes_fouriers_banks_and_keeps_what_the_module_touched(stick, tmp_path):
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    mod.save_bank("Set F-Kit", 2)                                  # saved
    mod.edit_settings(next((alm / "Set F-Brk" / "Bank 3" / "1").glob("*.wav")))   # edited
    added = mod.new_bank("Set F-Tone", from_bank=("Set F-Tone", 1))              # added
    before = _theirs(alm, mod)
    _new_release(render, drop=("Set F-Kit", "Set F-Tone", "Set F-Brk/Bank 3",
                               "Set F-Brk/Bank 2"), swap=())
    r = _sync(tmp_path, alm, render, "--delete")
    _ok(r)
    assert _theirs(alm, mod) == before
    _loads(alm, mod)
    assert not (alm / "Set F-Kit" / "Bank 1").exists()
    assert not (alm / "Set F-Tone" / "Bank 1").exists()
    assert not (alm / "Set F-Brk" / "Bank 2").exists()
    assert (alm / "Set F-Tone" / f"Bank {added}").is_dir()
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
    fb = alm / "Set F-Brk" / "Bank 2"
    sim.rmtree(fb / "2")
    sim.plain_wav(fb / "Chan-002.wav", seed=3)
    sim.rename_info(alm, "Set F-Brk", 2, "OLD", newline=newline)
    r = _second_sync(tmp_path, alm, render, mod, release, delete,
                     also=("Set F-Brk/Bank 2",))
    assert "Set F-Brk/Bank 2: saved on the module" in _flat(r)


def test_8_a_delete_killed_between_removes_then_the_next(stick, tmp_path, monkeypatch):
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    mod.save_bank("Set F-Kit", 1)
    before = _theirs(alm, mod)
    _new_release(render, drop=("Set F-Brk", "Set F-Kit"), swap=())
    real, n = os.remove, [0]

    def dying(path, *a, **k):               # (a real card's "._" twins go too: not counted)
        if (os.path.realpath(path).startswith(os.path.realpath(alm))
                and not Path(path).name.startswith("._")):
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
    assert _theirs(alm, mod) == before
    _loads(alm, mod)
    assert not (alm / "Set F-Brk").exists() and not (alm / "Set F-Kit" / "Bank 2").exists()


def test_8_the_module_saves_into_a_set_a_killed_first_sync_left_half_made(stick, tmp_path, monkeypatch):
    """The first sync dies once Set F-Brk/Bank 1 is on the stick; the user plays it and
    saves a new bank, which takes Bank 2, a bank the record already counts as Fourier's."""
    import fourier.platforms as plat
    alm, render, mod = stick
    first = sorted(k for k in _render_files(render) if k < "Set F-Brk/Bank 2")
    real, n = plat.copy_file_whole, [0]

    def dying(src, dst, *a):
        if n[0] == len(first):
            raise Killed
        n[0] += 1
        real(src, dst, *a)

    monkeypatch.setattr(plat, "copy_file_whole", dying)
    with pytest.raises(Killed):
        _sync(tmp_path, alm, render)
    monkeypatch.setattr(plat, "copy_file_whole", real)
    assert (alm / "Set F-Brk" / "Bank 1" / "info.txt").exists()
    assert not (alm / "Set F-Brk" / "Bank 2").exists()
    assert mod.new_bank("Set F-Brk", from_bank=("Set F-Brk", 1)) == 2
    for extra in ((), ("--delete",)):
        before = _theirs(alm, mod)
        r = _sync(tmp_path, alm, render, *extra)
        _ok(r)
        assert _theirs(alm, mod) == before
        _loads(alm, mod)
        assert "Set F-Brk/Bank 2: saved on the module; kept as it is" in _flat(r)


# --- 11. the layout: a parts-bin channel into a scene, a Pool break at 0 V -------------------

def test_11_a_parts_channel_loaded_into_a_scene_keeps_the_layouts_settings(stick, tmp_path):
    """LOAD 1 of a kit's channel 3 into a loaded scene, then SAVE into a bank of the user's:
    the channel brings the same settings and CV map a scene's channel 3 has, so the scene
    plays the same with the other kit."""
    from fourier.devices import squid_meta as SM
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    mod.load_bank("Set F-Scene", 1)
    scene3 = mod.ram[2].meta
    mod.load_one(3, "Set F-Kit", 2)
    assert mod.ram[2].name == "S3clap_b.wav"
    got = mod.ram[2].meta
    assert (got.cv, got.channel_flags, got.choke, got.quant) == (
        scene3.cv, scene3.channel_flags, scene3.choke, scene3.quant)
    assert got.cv == {(3, 3): SM.CvAssign(True, 0, 40)}
    mod.new_bank("Northwnd")
    _loads(alm, mod)


def test_11_a_pool_break_loaded_into_channel_2_is_channel_2s(stick, tmp_path):
    """A Pool break has no busy chunk, so the channel it's loaded into keeps its own channel
    source, choke and record channel; its markers make its cue sets, cue set 0 its first beat
    (a bank's break has the whole loop first). A busy chunk made for channel 1 would bring
    channel 1's source with it, which is why the Pool carries none."""
    from fourier.devices import squid_meta as SM
    alm, render, mod = stick
    assert _sync(tmp_path, alm, render).exit_code == 0
    rel = "Fourier/08_DRUMLOOPS/120-125bpm/break_01.wav"
    assert SM.find_busy((alm / "Pool" / rel).read_bytes()) is None
    mod.load_pool(2, rel)
    got = mod.ram[1].meta
    assert (got.channel_source, got.choke, got.rec_dest) == (1, 1, 1)
    eighth = round(30 / 120 * 44100)
    assert got.cue_sets[0] == (0, 0, 2 * eighth) and len(got.cue_sets) == 16
    mod.load_bank("Set F-Brk", 1)
    assert mod.ram[0].meta.cue_sets[0] == (0, 0, 2 * len(mod.ram[0].samples))
    made_for_1 = tmp_path / "one.wav"                    # a file with channel 1's busy chunk
    SM.write_wav(made_for_1, mod.ram[0].samples, mod.ram[0].meta)
    shutil.copy(made_for_1, alm / "Pool" / "one.wav")
    mod.load_pool(2, "one.wav")
    assert mod.ram[1].meta.channel_source == 0          # still channel 1's: the hazard


# --- 12. a 0.2.0 stick: the retired sets go with --delete ------------------------------------

def test_12_a_020_stick_loses_the_retired_sets_with_delete_and_keeps_what_the_module_saved(
        stick, tmp_path, monkeypatch):
    """0.2.0 synced F-Jungle, F-Kit (kick, snare, hat on 3 to 5), F-Melody and F-Brk5. The
    new render has F-Scene, F-Brk, F-Kit (snare, hat, kick on 3 to 5) and F-Tone. Without
    --delete the retired sets stay; an F-Kit bank nobody touched is replaced whole, and when
    its new kit has no kick, its old channel 5 folder goes (it would hide the empty
    chan-005.wav). With --delete the retired sets go, but for a bank the module saved inside
    one, which stays whole with its set."""
    alm, render, mod = stick
    old = tmp_path / "old"
    devices = tmp_path / "devices"
    devices.mkdir()
    (devices / "squid_templates.yaml").write_text(
        (Path(__file__).parent / "data" / "squid" / "templates-0.2.0.yaml").read_text())
    monkeypatch.setenv("FOURIER_DEVICES", str(devices))
    from .test_squid_device import _dev, _master
    R.render_master_to_device(_master(tmp_path / "master"), _dev(), old, log=lambda m: None)
    monkeypatch.setenv("FOURIER_DEVICES", "none")
    assert sorted(p.name for p in old.glob("Set *")) == [
        "Set F-Brk5", "Set F-Jungle", "Set F-Kit", "Set F-Melody"]
    assert _sync(tmp_path, alm, old).exit_code == 0
    mod.save_bank("Set F-Jungle", 1)                         # the module saved these two
    mod.save_bank("Set F-Kit", 2)
    jungle, kit2 = _md5s(alm / "Set F-Jungle" / "Bank 1"), _md5s(alm / "Set F-Kit" / "Bank 2")
    assert (alm / "Set F-Kit" / "Bank 1" / "5").is_dir()
    fsets = (*FSETS, "set f-jungle", "set f-melody", "set f-brk5")
    before = _theirs(alm, mod, fsets=fsets)
    kickless = render / "Set F-Kit" / "Bank 1"            # this release's kit 1 has no kick
    shutil.rmtree(kickless / "5")
    SM.write_wav(kickless / "chan-005.wav", np.zeros(0, np.int16), Q.empty_channel(5))
    R.write_render_marker(render, "squid_salmple")
    r = _sync(tmp_path, alm, render)
    _ok(r)
    assert _theirs(alm, mod, fsets=fsets) == before
    _loads(alm, mod)
    assert sorted(p.name for p in alm.glob("Set F-*")) == [
        "Set F-Brk", "Set F-Brk5", "Set F-DnB", "Set F-Drum", "Set F-Jungle", "Set F-Kit",
        "Set F-Melody", "Set F-Scene", "Set F-Tone"]
    k1 = alm / "Set F-Kit" / "Bank 1"
    assert not (k1 / "5").exists() and (k1 / "chan-005.wav").is_file()
    assert sim.channel_file(k1, 5).name == "chan-005.wav"
    r = _sync(tmp_path, alm, render, "--delete")
    _ok(r)
    assert _theirs(alm, mod, fsets=fsets) == before
    _loads(alm, mod)
    assert sorted(p.name for p in alm.glob("Set F-*")) == [
        "Set F-Brk", "Set F-DnB", "Set F-Drum", "Set F-Jungle", "Set F-Kit", "Set F-Scene",
        "Set F-Tone"]
    assert [p.name for p in (alm / "Set F-Jungle").iterdir() if not p.name.startswith(".")] == ["Bank 1"]
    assert _md5s(alm / "Set F-Jungle" / "Bank 1") == jungle
    assert _md5s(alm / "Set F-Kit" / "Bank 2") == kit2
    assert "Set F-Jungle/Bank 1: saved on the module; kept as it is" in _flat(r)
