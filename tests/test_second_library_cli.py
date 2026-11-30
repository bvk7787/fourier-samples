"""A second library in the same home, through the real CLI (the sandbox, stand-in Sononym and
stand-in CLAP of tests/test_first_run.py): another config (`--config`) with its own library and master scans
into the same database; a build, doctor and `build --dry-run` read only the samples under
its own library folders, and a build never writes into another library's master."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_first_run import SR, Sandbox, _flat, _sounds, sononym_entries  # noqa: E402
from fourier.synthlib import write_sononym_db
from fourier.packs import manifests
from childproc import run_child

# one sandbox, built once, that the tests below change in turn: one worker runs them all, in
# order (pytest -n: --dist loadgroup, conftest.py)
pytestmark = [pytest.mark.slow, pytest.mark.xdist_group("second_library_cli")]

OTHER = "Zeta Works"            # the second library's only vendor


def make_other(root: Path) -> int:
    kick, snare, hat, clap, loop, bass, pad = _sounds(np.random.default_rng(23))
    n = 0
    for i in range(6):
        for rel, y in ((f"{OTHER}/Kicks/Thump {i + 1}.wav", kick(i + 3)),
                       (f"{OTHER}/Pads/Haze {i + 1} A.wav", pad(i + 3)),
                       (f"{OTHER}/Unsorted/{i + 1:03d}.wav", snare(i + 3))):
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            sf.write(p, (0.8 * y / np.max(np.abs(y))).astype("float32"), SR, subtype="PCM_16")
            n += 1
    write_sononym_db(root / "sononym.db", root, sononym_entries(root))     # its own Sononym library
    return n


@pytest.fixture(scope="module")
def two(tmp_path_factory):
    b = Sandbox(tmp_path_factory.mktemp("second-library"))
    b.other = b.tmp / "other" / "SampleLibrary"
    b.n_other = make_other(b.other)
    b.master_b = b.tmp / "out-b" / "FourierCurated"
    b.cfg_b = b.tmp / "b.toml"
    b.cfg_b.write_text(f'library = ["{b.other}"]\ndevices = ["generic_folder"]\n'
                       f'[output]\nmaster = "{b.master_b}"\n')
    b.run("setup", "--yes", "--library", str(b.lib), "--device", "digitakt_2", "--no-clap")
    return b


def _run_b(b, *args, ok=True):
    """A command of the second library's config: its own master (the sandbox points
    $FOURIER_CURATED_DIR at the first one's)."""
    env = b.env()
    env["FOURIER_CURATED_DIR"] = str(b.master_b)
    r = run_child([sys.executable, str(b.runner), "--config", str(b.cfg_b), *args], env=env,
                  cwd=b.tmp, timeout=900)
    out = r.stdout + r.stderr
    assert "Traceback" not in out, out[-3000:]
    if ok is not None:
        assert (r.returncode == 0) == ok, out[-3000:]
    return out


def _srcs(master):
    man = manifests.read(master / "manifest.json")
    return [e["src"] for c in man["categories"].values() for e in c.get("entries") or ()]


def test_a_second_library_shares_the_home_and_stays_out(two):
    b = two
    out = _flat(_run_b(b, "tools", "scan"))
    assert f"{b.n_other} new" in out
    out = _flat(b.run("build", "--all", "-j", "1"))
    assert f"{b.n_other} samples from other libraries left out" in out, out[-3000:]
    assert f"Your library has {b.n_files} usable samples" in out
    srcs = _srcs(b.master)
    assert srcs and all(s.startswith(str(b.lib) + "/") for s in srcs)
    out = _flat(b.run("doctor"))
    assert f"OK samples in the database: {b.n_files}" in out
    assert f"INFO other libraries: {b.n_other} more samples" in out
    out = _flat(_run_b(b, "doctor", ok=None))
    assert f"samples in the database: {b.n_other}" in out and "other libraries" in out
    out = _flat(b.run("build", "--dry-run"))
    assert f"{b.n_other} samples from other libraries left out" in out
    assert f"Your library has {b.n_files} usable samples" in out


def _run_c(b, cfg, *args, ok=True):
    """A command of a config written by `setup --to`: its own [output] (no $FOURIER_CURATED_DIR)."""
    env = b.env()
    env["FOURIER_CURATED_DIR"] = ""
    r = run_child([sys.executable, str(b.runner), "--config", str(cfg), *args], env=env,
                  cwd=b.tmp, timeout=900)
    out = r.stdout + r.stderr
    assert "Traceback" not in out, out[-3000:]
    if ok is not None:
        assert (r.returncode == 0) == ok, out[-3000:]
    return out


def test_a_build_into_another_librarys_master_stops_before_anything_changes(two):
    """A config whose master is the first library's (an [output] left at the shared default):
    doctor FAILs it and its build stops before scanning, the first library's master as it was."""
    b = two
    if not (b.master / "manifest.json").exists():
        pytest.skip("needs the first library's build above")
    man = manifests.read(b.master / "manifest.json")
    assert man["library"]["folders"] == [str(b.lib)]           # recorded by the build
    before = (b.master / "manifest.json").read_bytes()
    cfg = b.tmp / "shared.toml"
    cfg.write_text(f'library = ["{b.other}"]\ndevices = ["generic_folder"]\n'
                   f'[output]\nmaster = "{b.master}"\n')
    out = _flat(_run_c(b, cfg, "doctor", ok=False))
    assert "FAIL output: master" in out and "holds another library's build" in out
    out = _flat(_run_c(b, cfg, "build", "--all", "-j", "1", ok=False))
    assert "holds another library's build" in out and "Build stopped: nothing in" in out
    assert "Scan the library" not in out
    assert (b.master / "manifest.json").read_bytes() == before
