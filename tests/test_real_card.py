"""The card sync's scenarios (tests/test_squid_module_sim.py) with the stick on a real FAT32 or
exFAT volume, the one $FOURIER_TEST_REAL_CARD names (scripts/real_card_check.sh mounts one of
each from disk images on a Mac). The renders, the master and the database stay on the local
disk, as in real use. The simulator's stand-ins for FAT are off, so the sync's own
ignores_case and os.path.samefile meet the real file system, and macOS makes the "._" twins
itself. Skipped unless the variable is set."""
from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

import pytest

from . import squid_module_sim as sim
from .test_guards_cli import env  # noqa: F401  (a fixture)
from .test_squid_module_sim import *  # noqa: F401,F403  (the scenarios, collected again here)

CARD = os.environ.get("FOURIER_TEST_REAL_CARD")
# the stick is on that card, not the temp disk: conftest.py's needs_case_sensitive_tmp skip,
# for a card simulated on a temp disk that folds names itself, doesn't apply here
CARD_NOT_TMP = True
pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not CARD, reason="$FOURIER_TEST_REAL_CARD names no mounted card")]

# scenarios whose expectations hold only on the simulator
SIM_ONLY = {
    "test_7_latin_1_letters_still_pair":
        "a real card opens Café_X.wav under any case, so it still exists after the rename",
    "test_7_a_name_the_card_lists_decomposed_is_the_renders":
        "a real card decides how it lists a name, and NFC to NFD is no rename there",
    "test_7_a_saved_bank_in_folded_folders_stays_whole":
        "FAT and exFAT have no symlinks, which the simulator's folded folders are",
}


def _real_touch(root, fold: bool = True) -> None:
    """sim.fat_touch on a real card: times to FAT's 2 s and, with fold, names to lower case,
    with no links (the card finds the old spelling itself)."""
    root = Path(root)
    for dp, _dns, fns in os.walk(root):
        for f in fns:
            p = Path(dp) / f
            t = int(p.stat().st_mtime) // 2 * 2
            t = t - 2 if t == int(p.stat().st_mtime) else t
            os.utime(p, (t, t))
    if not fold:
        return
    for dp, dns, fns in os.walk(root, topdown=False):
        for name in [*fns, *dns]:
            if name != name.lower():
                p = Path(dp) / name
                st = p.stat()
                p.rename(p.with_name(name.lower()))
                os.utime(p.with_name(name.lower()), (st.st_atime, st.st_mtime))


@pytest.fixture(autouse=True)
def _real_card(request, monkeypatch):
    why = SIM_ONLY.get(request.node.originalname)
    if why:
        pytest.skip(why)
    monkeypatch.setattr(sim, "fat_card", lambda monkeypatch, fs="fat": None)
    monkeypatch.setattr(sim, "fat_touch", _real_touch)
    monkeypatch.setattr(sim, "apple_double", lambda monkeypatch, root: None)


@pytest.fixture
def stick(tmp_path, monkeypatch, built):  # noqa: F811  (this one, on the card, wins)
    """test_squid_module_sim's stick, in a folder of its own on the real card."""
    import fourier.platforms as plat
    root = Path(str(CARD)) / f"fourier-test-{uuid.uuid4().hex[:8]}" / "STICK"
    monkeypatch.setattr(plat, "mount_points", lambda: [root])
    alm = root / "ALM022"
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
    yield alm, render, sim.Module(alm)
    shutil.rmtree(root.parent, ignore_errors=True)


def test_frozen_sets_load_beside_a_render(env, monkeypatch):  # noqa: F811
    """tests/test_sync_sets.py's first scenario on the card: both folders load, a second sync has
    nothing to copy, and a file the device changed stays."""
    import fourier.platforms as plat

    from .test_guards_cli import _device_edit, _flat, _render, _run
    from .test_sync_sets import KELP, _audio, _export
    vol = Path(str(CARD)) / f"fourier-test-{uuid.uuid4().hex[:8]}"
    vol.mkdir()
    monkeypatch.setattr(plat, "mount_points", lambda: [vol])
    try:
        r, base = _render(env), _export(env)
        sync = ("sync", "m8_tracker", str(vol), "--from", str(r))
        res = _run(env, *sync)
        assert res.exit_code == 0, res.output
        folder, sets = vol / "Samples/Fourier", vol / "Samples/Fourier-Sets"
        assert _audio(folder) == _audio(r) and _audio(sets) == _audio(base)
        assert _flat(_run(env, *sync, "--dry-run").output).count("nothing to copy") == 2
        edited = _device_edit(sets, KELP)
        assert _run(env, *sync).exit_code == 0 and (sets / KELP).read_bytes() == edited
    finally:
        shutil.rmtree(vol, ignore_errors=True)
