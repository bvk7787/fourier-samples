"""The verifier against a built master: the synthetic library is built once, and each case
copies the master, breaks one outcome and checks that `fourier verify` fails it. The
unbroken copy passes."""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from childproc import run_child
from helpers import publish_at

from fourier.packs import manifests, why_log
from fourier.packs.verify import FAIL, verify_master, verify_render

ROOT = Path(__file__).resolve().parents[1]
# a build takes about a minute: CI runs these in the acceptance job, every case marked with the
# line it proves (A14 for the checks publish and the master swap rely on). One group, so one
# worker builds the library once for them all (conftest.py)
pytestmark = [pytest.mark.slow, pytest.mark.xdist_group("verify_mutations")]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """(work folder, database session) of one synthetic build."""
    from sqlalchemy import URL, create_engine
    from sqlalchemy.orm import Session
    work = tmp_path_factory.mktemp("synthetic")
    r = run_child([sys.executable, str(ROOT / "tests" / "golden" / "synthetic_build.py"), str(work)])
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    engine = create_engine(URL.create("sqlite", database=str(work / "home" / "library.db")))
    with Session(engine) as s:
        yield work, s
    engine.dispose()


class Copy:
    """A copy of the built master, its why logs and a ratings store, to break one thing in."""

    def __init__(self, built, tmp_path, monkeypatch):
        work, self.session = built
        src, self.root = work / "out" / "FourierCurated", tmp_path / "FourierCurated"
        monkeypatch.setenv("FOURIER_HOME", str(work / "home"))
        logs = why_log.folder(src)
        monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "home"))
        shutil.copytree(src, self.root)
        shutil.copytree(logs, why_log.folder(self.root))
        self.store = tmp_path / "ratings.json"
        self.rate({})
        self.raw = json.loads((self.root / "manifest.json").read_text())
        self.man = manifests.read(self.root)

    def entry(self, cat, pred=lambda e: True):
        """The first entry of cat that pred takes, as the manifest stores it (raw) and as
        verify reads it (absolute src)."""
        i = next(i for i, e in enumerate(self.man["categories"][cat]["entries"]) if pred(e))
        return self.raw["categories"][cat]["entries"][i], self.man["categories"][cat]["entries"][i]

    def rate(self, ratings):
        self.store.write_text(json.dumps({"version": 1, "ratings": ratings}))

    def save(self):
        (self.root / "manifest.json").write_text(json.dumps(self.raw))

    def rewrite(self, cat, e, y, sr):
        """New audio for an entry, its out_md5 recorded (so only what the audio breaks fails)."""
        p = self.root / cat / e["out"]
        sf.write(str(p), y, sr, subtype=sf.info(str(p)).subtype)
        e["out_md5"] = hashlib.md5(p.read_bytes()).hexdigest()
        self.save()

    def remove(self, cat, e):
        (self.root / cat / e["out"]).unlink()
        self.raw["categories"][cat]["entries"].remove(e)
        self.save()

    def fails(self):
        _ok, res = verify_master(self.root, session=self.session, store_path=str(self.store), log=lambda *a: None)
        return {r.check for r in res if r.level == FAIL}


@pytest.fixture
def copy(built, tmp_path, monkeypatch):
    return Copy(built, tmp_path, monkeypatch)


def _audio(c, cat, e):
    return sf.read(str(c.root / cat / e["out"]), always_2d=True)


@pytest.mark.acceptance("A14")
def test_the_built_master_passes(copy):
    assert not copy.fails()


# --- ratings -------------------------------------------------------------------------------------

@pytest.mark.acceptance("A14")
def test_a_1_in_the_master(copy):
    _raw, e = copy.entry("KICKS")
    copy.rate({e["src"]: {"category": "KICKS", "stars": 1}})
    assert "no sound rated 1 in the master" in copy.fails()


@pytest.mark.acceptance("A14")
def test_a_misfiled_file_still_in_its_old_category(copy):
    _raw, e = copy.entry("PADS")
    copy.rate({e["src"]: {"category": "PADS", "misfiled": True}})
    assert "no Misfiled file in the category it was rated out of" in copy.fails()


@pytest.mark.acceptance("A27")
def test_a_4_missing_from_the_master(copy):
    raw, e = copy.entry("SNARES")
    copy.rate({e["src"]: {"category": "SNARES", "stars": 4}})
    copy.remove("SNARES", raw)
    assert any(f.startswith("every sound you gave a place is in its category") for f in copy.fails())


@pytest.mark.acceptance("A28")
def test_a_4_given_since_the_build_waits_for_the_next_one(copy):
    from sqlalchemy import text
    held = {e["src"] for cd in copy.man["categories"].values() for e in cd["entries"]}
    src = next(p for (p,) in copy.session.execute(text("SELECT path FROM samples ORDER BY id")) if p not in held)
    keep = {"category": "KICKS", "stars": 4, "out": None, "rated_in": copy.man["generated"]}
    copy.rate({src: keep})
    assert not copy.fails()
    copy.rate({src: dict(keep, rated_in="1999-01-01T00:00:00Z")})      # a build since then missed it
    assert any(f.startswith("every sound you gave a place is in its category") for f in copy.fails())


# --- the why logs ----------------------------------------------------------------------------------

@pytest.mark.acceptance("A20")
def test_a_copy_left_out_for_a_keeper_the_master_doesnt_hold(copy):
    from sqlalchemy import text
    held = {e["src"] for cd in copy.man["categories"].values() for e in cd["entries"]}
    ids = [i for i, p in copy.session.execute(text("SELECT id, path FROM samples ORDER BY id")) if p not in held]
    doc = why_log.read(copy.root, "KICKS") or {"category": "KICKS"}
    doc.setdefault("out", {})["copy"] = {str(ids[0]): ids[1]}
    why_log.write(copy.root, "KICKS", doc)
    assert "every copy left out has its keeper in the master" in copy.fails()


@pytest.mark.acceptance("A23")
def test_a_note_left_for_a_keeper_the_master_doesnt_hold(copy):
    left = (why_log.read(copy.root, "SYNTH") or {})["out"]["one_note_per_c"]
    kept = next(iter(left.values()))[0]
    raw, _e = copy.entry("SYNTH", lambda e: os.path.basename(e["src"]) == kept)
    copy.remove("SYNTH", raw)
    assert any(f.startswith("a note left out for another note") for f in copy.fails())


# --- the files -------------------------------------------------------------------------------------

@pytest.mark.acceptance("A14")
def test_a_manifest_entry_whose_file_is_missing(copy):
    raw, _e = copy.entry("HATS")
    (copy.root / "HATS" / raw["out"]).unlink()
    assert "manifest matches disk" in copy.fails()


@pytest.mark.acceptance("A14")
def test_a_file_not_in_the_manifest(copy):
    raw, _e = copy.entry("HATS")
    shutil.copy(copy.root / "HATS" / raw["out"], copy.root / "HATS" / raw["family"] / "Stray.wav")
    assert "manifest matches disk" in copy.fails()


@pytest.mark.acceptance("A14")
def test_a_file_whose_audio_isnt_its_out_md5(copy):
    raw, _e = copy.entry("CLAPS")
    p = copy.root / "CLAPS" / raw["out"]
    x, sr = sf.read(str(p))
    sf.write(str(p), x * 0.5, sr)
    assert "every file's audio matches its out_md5" in copy.fails()


@pytest.mark.acceptance("A14")
def test_two_byte_identical_files(copy):
    a, _ = copy.entry("KICKS")
    b, _ = copy.entry("SNARES")
    shutil.copy(copy.root / "KICKS" / a["out"], copy.root / "SNARES" / b["out"])
    b["out_md5"] = a["out_md5"]
    copy.save()
    assert "no two files hold the same audio (byte copies of a source, or across categories)" in copy.fails()


@pytest.mark.acceptance("A26", "A27")
def test_a_folder_over_120_files(copy):
    raw, e = copy.entry("PERC")
    folder = copy.root / "PERC" / raw["family"]
    have = sum(1 for p in folder.iterdir() if p.suffix == ".wav")
    for i in range(121 - have):            # the extra files in the manifest too, every one a 4
        shutil.copy(copy.root / "PERC" / raw["out"], folder / f"Extra_{i:03d}.wav")
        copy.raw["categories"]["PERC"]["entries"].append(dict(raw, out=f"{raw['family']}/Extra_{i:03d}.wav"))
    copy.save()
    copy.rate({e["src"]: {"category": "PERC", "stars": 4}})
    fails = copy.fails()
    assert "no folder over 120 files" in fails and "manifest matches disk" not in fails


@pytest.mark.acceptance("A14")
def test_a_kit_without_its_open_hat(copy):
    kits = copy.raw["sets"]["KITS"]["entries"]
    hats = {e["out"] for e in copy.raw["categories"]["HATS"]["entries"] if e.get("band") == "open"}
    e = next(e for e in kits if e["came_from"].split("/", 1)[1] in hats)
    for k in [k for k in kits if k["family"] == e["family"] and k["came_from"].split("/", 1)[1] in hats]:
        (copy.root / "KITS" / k["out"]).unlink()
        kits.remove(k)
    copy.save()
    assert "every kit has a kick, a snare, a closed and an open hat" in copy.fails()


# --- the audio -------------------------------------------------------------------------------------

@pytest.mark.acceptance("A25")
def test_a_file_over_minus_1_dbfs(copy):
    raw, e = copy.entry("DRUMLOOPS")
    x, sr = _audio(copy, "DRUMLOOPS", raw)
    copy.rewrite("DRUMLOOPS", raw, x / np.abs(x).max() * 0.99, sr)
    assert "no file over -1 dBFS" in copy.fails()


@pytest.mark.acceptance("A21")
def test_a_one_shot_named_for_c_that_plays_d(copy):
    from scipy.signal import resample_poly
    raw, e = copy.entry("SYNTH", lambda e: e.get("root_src") in ("detect", "pyin")
                        and e["out"].endswith("_C.wav"))
    x, sr = _audio(copy, "SYNTH", raw)
    copy.rewrite("SYNTH", raw, resample_poly(x, 89, 100, axis=0), sr)        # 2 semitones up
    assert any(f.startswith("tuned one-shots tuned by their sound play C") for f in copy.fails())


@pytest.mark.acceptance("A21")
def test_a_build_that_gave_up_on_too_many_tunings(copy):
    """The build leaves alone a sound verify's own reading disagrees with. A few bells do that; many mean
    the tuning itself is wrong, where every file on its own looks fine."""
    c = copy
    es = c.raw["categories"]["SYNTH"]["entries"]
    for e in es[:5]:
        e["no_one_pitch"] = True
    c.save()
    assert not c.fails()
    for e in es[5:8]:
        e["no_one_pitch"] = True
    c.save()
    assert any("two readings disagree" in x for x in c.fails())


@pytest.mark.acceptance("A22")
def test_a_vocal_tuned_past_3_semitones(copy):
    raw, _e = copy.entry("VOX", lambda e: e.get("retune") is not None)
    raw["retune"] = 4.0
    copy.save()
    assert "tuning moves a one-shot at most a tritone (VOX, PIANO and ACOUSTIC 3 semitones)" in copy.fails()


@pytest.mark.acceptance("A24")
def test_a_drum_loop_30_ms_short_of_whole_beats(copy):
    raw, _e = copy.entry("DRUMLOOPS", lambda e: e.get("bpm_src") != "acid")
    x, sr = _audio(copy, "DRUMLOOPS", raw)
    copy.rewrite("DRUMLOOPS", raw, x[: len(x) - int(0.03 * sr)], sr)
    assert any(f.startswith("loops are whole beats") for f in copy.fails())


@pytest.mark.acceptance("A24")
def test_a_loop_outside_its_folders_tempo_range(copy):
    raw, _e = copy.entry("DRUMLOOPS")
    raw["bpm_fold"] = raw["bpm"] = 185.0
    copy.save()
    assert "loops inside their folder's tempo range" in copy.fails()


@pytest.mark.acceptance("A14")
def test_dc_a_click_and_a_flipped_stereo_file(copy):
    a, _ = copy.entry("PERC")
    x, sr = _audio(copy, "PERC", a)
    copy.rewrite("PERC", a, x * 0.8 + 0.1, sr)
    b, _ = copy.entry("KICKS")
    x, sr = _audio(copy, "KICKS", b)
    x[0] = np.abs(x).max()
    copy.rewrite("KICKS", b, x, sr)
    c, _ = copy.entry("PADS")
    x, sr = _audio(copy, "PADS", c)
    copy.rewrite("PADS", c, np.stack([x[:, 0], -x[:, 0]], axis=1), sr)
    assert {"no DC offset (under 2% of peak; WAVES 0.002)", "one-shots start and end quietly (faded, no click)",
            "no stereo file cancels in mono"} <= copy.fails()


@pytest.mark.acceptance("A14")
def test_a_single_cycle_a_sample_short(copy):
    raw, _e = copy.entry("WAVES")
    x, sr = _audio(copy, "WAVES", raw)
    copy.rewrite("WAVES", raw, x[:-1], sr)
    assert any(f.startswith("WAVES as long as their sources") for f in copy.fails())


# --- renders and locks -----------------------------------------------------------------------------

def _render(master, device_id, out, **kw):
    from fourier.devices.loader import DeviceLoader
    from fourier.packs.render import render_master_to_device
    dev = DeviceLoader().load(device_id)
    render_master_to_device(master, dev, out, log=lambda *a: None, **kw)
    return dev, Path(out) / (dev.root or "").strip("/")


def _render_fails(master, out, dev, lock=None):
    ok, res = verify_render(master, out, dev, lock=lock, log=lambda *a: None)
    return ok, {r.check for r in res if r.level == FAIL}


@pytest.mark.acceptance("A15")
def test_a_rendered_file_at_the_wrong_rate_and_depth(copy, tmp_path):
    dev, base = _render(copy.root, "digitakt_2", tmp_path / "render", lock=None)
    assert _render_fails(copy.root, tmp_path / "render", dev) == (True, set())
    f = next(base.rglob("*.wav"))
    x, _sr = sf.read(str(f))
    sf.write(str(f), x, 44100, subtype="PCM_24")
    assert "digitakt_2: device format 48000 Hz / 16-bit" in _render_fails(copy.root, tmp_path / "render", dev)[1]


@pytest.mark.acceptance("A16")
def test_a_release_render_missing_a_locked_path_or_changing_its_audio(copy, tmp_path, monkeypatch):
    from fourier.packs.device_lock import load_lock
    publish_at(monkeypatch, tmp_path)
    v1 = tmp_path / "releases" / "v1"
    shutil.copytree(copy.root, v1)
    dev, base = _render(v1, "m8_tracker", tmp_path / "render", release="v1", lock=None,
                        lock_dir=tmp_path / "locks")
    lock = load_lock("m8_tracker", tmp_path / "locks")
    assert len(lock.files) > 200
    assert _render_fails(v1, tmp_path / "render", dev, lock) == (True, set())
    paths = sorted(e["path"] for e in lock.files.values())
    shutil.copy(base / paths[1], base / paths[0])            # another file's audio at a locked path
    (base / paths[2]).unlink()                               # ...and a locked path gone
    fails = _render_fails(v1, tmp_path / "render", dev, lock)[1]
    assert {f"every locked path in the render ({len(lock.files)} locked)",
            "every locked path keeps the audio it was locked with"} <= fails
