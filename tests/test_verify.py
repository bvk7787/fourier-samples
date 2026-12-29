"""`fourier verify` (packs/verify): a clean master passes, and each outcome check catches the
violation it exists for. tests/test_verify_mutations.py does the same on a built master."""
import hashlib
import json
import os

import numpy as np
import pytest
import soundfile as sf

from fourier.packs.verify import FAIL, PASS, WARN, verify_master

SR = 44100
LIB = "/lib/SampleLibrary"


def _hit(seconds=0.4, dc=0.0):
    t = np.arange(int(SR * seconds)) / SR
    return (0.8 * np.exp(-12 * t) * np.sin(2 * np.pi * 60 * t) + dc).astype("float32")


def _master(tmp_path, files, ratings=None):
    """files: [(category, family, filename, audio, src_rel)] -> (master_dir, store_path)."""
    root = tmp_path / "master"
    cats, fams = {}, {}
    for cat, fam, fn, y, src_rel in files:
        d = root / cat / fam
        d.mkdir(parents=True, exist_ok=True)
        sf.write(d / fn, y, SR, subtype="PCM_24")
        md5 = hashlib.md5((d / fn).read_bytes()).hexdigest()
        cats.setdefault(cat, {"families": 0, "files": 0, "source_samples": 0, "entries": []})
        cats[cat]["entries"].append({"family": fam, "out": f"{fam}/{fn}", "src": f"{LIB}/{src_rel}",
                                     "out_md5": md5})
        fams.setdefault(cat, {}).setdefault(fam, 0)
        fams[cat][fam] += 1
    for cat, fl in fams.items():
        cats[cat]["families"] = len(fl)
        cats[cat]["files"] = len(cats[cat]["entries"])
        (root / cat / "_manifest.json").write_text(json.dumps(
            [{"family": f, "copied": n, "n": n * 3, "clap": None, "traits": []} for f, n in fl.items()]))
    (root / "manifest.json").write_text(json.dumps({"categories": cats}))
    store = tmp_path / "ratings.json"
    store.write_text(json.dumps({"version": 1, "ratings": ratings or {}}))
    return str(root), str(store)


def _clean():
    return [
        ("KICKS", "punchy-sub-heavy", "k1.wav", _hit(), "V1/Pack/k1.wav"),
        ("KICKS", "punchy-sub-heavy", "k2.wav", _hit(0.3), "V2/Pack/k2.wav"),
        ("PADS", "warm-analog-dark", "p1.wav", _hit(0.5), "V3/Pack/p1.wav"),   # decays to -50 dB by its end
    ]


def _results(tmp_path, files, ratings=None, **kw):
    root, store = _master(tmp_path, files, ratings)
    return verify_master(root, session=None, store_path=store, log=lambda *a: None, **kw)


def _fails(tmp_path, files, ratings=None):
    ok, res = _results(tmp_path, files, ratings)
    return ok, {r.check for r in res if r.level == FAIL}


def test_clean_master_passes(tmp_path):
    ok, fails = _fails(tmp_path, _clean())
    assert ok and not fails, fails


def test_drop_in_master_fails(tmp_path):
    ok, fails = _fails(tmp_path, _clean(), {f"{LIB}/V1/Pack/k1.wav": {"category": "KICKS", "verdict": "drop"}})
    assert not ok and "no Drop in the master" in fails


def test_lost_keep_and_misfile_back_fail(tmp_path):
    here = tmp_path / "lib" / "Kept.wav"            # a Keep whose source is there, not in the master
    here.parent.mkdir()
    sf.write(here, _hit(), SR)
    r = {str(here): {"category": "KICKS", "verdict": "keep"},
         f"{LIB}/V3/Pack/p1.wav": {"category": "PADS", "verdict": "misfiled"}}
    ok, fails = _fails(tmp_path, _clean(), r)
    assert "no Misfiled file in the category it was rated out of" in fails
    assert any(f.startswith("every Keep") for f in fails)
    # a Keep in the category a Misfiled names wins there, as in the build
    r[f"{LIB}/V3/Pack/p1.wav"] = {"category": "VOX", "verdict": "misfiled", "target": "PADS"}
    assert "no Misfiled file in the category it was rated out of" not in _fails(tmp_path / "k", _clean(), r)[1]


def test_a_keep_whose_source_is_gone_warns_and_passes(tmp_path):
    """A Keep whose file is gone (moved or deleted) can't be placed: verify warns, as the
    build does, rather than failing every build until the rating is cleared."""
    ok, res = _results(tmp_path, _clean(), {f"{LIB}/Gone/x.wav": {"category": "KICKS", "verdict": "keep"}})
    assert ok, [r.check for r in res if r.level == FAIL]
    warn = [r for r in res if r.check.startswith("Keeps whose source is gone")]
    assert warn and warn[0].level == WARN and "x.wav" in warn[0].detail


def test_manifest_disk_and_md5(tmp_path):
    root, store = _master(tmp_path, _clean())
    sf.write(os.path.join(root, "KICKS", "punchy-sub-heavy", "k1.wav"), _hit(0.5), SR, subtype="PCM_24")
    sf.write(os.path.join(root, "KICKS", "punchy-sub-heavy", "stray.wav"), _hit(), SR)
    ok, res = verify_master(root, session=None, store_path=store, log=lambda *a: None)
    fails = {r.check for r in res if r.level == FAIL}
    assert {"manifest matches disk", "every file's audio matches its out_md5"} <= fails


SAME = "no two files hold the same audio (byte copies of a source, or across categories)"


def test_the_same_audio_twice_or_a_source_in_two_categories_fails(tmp_path):
    y = _hit(0.35)
    files = _clean() + [("PERC", "cajon-hit-soft", "a.wav", y, "V7/Pack/a.wav"),
                        ("SNARES", "fat-soft", "b.wav", y, "V8/Pack/b.wav")]
    assert SAME in _fails(tmp_path, files)[1]
    # two packs' copies of one sound in one category (byte-identical once normalized): a warning
    files = _clean() + [("PERC", "cajon-hit-soft", "a.wav", y, "V7/Pack/a.wav"),
                        ("PERC", "cajon-hit-soft", "b.wav", y, "V8/Pack/b.wav")]
    ok, res = _results(tmp_path / "w", files)
    assert ok and [r.level for r in res if r.check.startswith("no two files in a category")] == [WARN]
    files = _clean() + [("PERC", "cajon-hit-soft", "k1.wav", _hit(0.35), "V1/Pack/k1.wav")]
    assert "every source in one category" in _fails(tmp_path / "s", files)[1]


def test_peak_dc_clicks_and_phase(tmp_path):
    t = np.arange(int(SR * 0.3)) / SR
    loud = (0.99 * np.exp(-12 * t) * np.sin(2 * np.pi * 60 * t)).astype("float32")
    hard = (0.8 * np.cos(2 * np.pi * 60 * t) * np.exp(-12 * t)).astype("float32")
    s = (0.7 * np.exp(-12 * t) * np.sin(2 * np.pi * 300 * t)).astype("float32")
    ok, fails = _fails(tmp_path, _clean() + [
        ("KICKS", "punchy-sub-heavy", "loud.wav", loud, "V1/Pack/loud.wav"),
        ("KICKS", "punchy-sub-heavy", "hard.wav", hard, "V1/Pack/hard.wav"),
        ("PERC", "cajon", "dc.wav", _hit(0.3, dc=0.2), "V1/Pack/dc.wav"),
        ("CLAPS", "gated-snappy", "flip.wav", np.stack([s, -s], axis=1), "V1/Pack/flip.wav")])
    assert {"no file over -1 dBFS", "one-shots start and end quietly (faded, no click)",
            "no DC offset (under 2% of peak; WAVES 0.002)", "no stereo file cancels in mono"} <= fails


@pytest.mark.needs_case_sensitive_tmp        # "Dark" and "dark"
def test_folder_limits(tmp_path):
    files = _clean() + [("SNARES", f"f{i:02d}", "s.wav", _hit(0.2 + i / 100), f"V{i}/s.wav") for i in range(13)]
    files += [("PERC", "Dark", "a.wav", _hit(0.31), "V1/a.wav"), ("PERC", "dark", "b.wav", _hit(0.32), "V1/b.wav")]
    fails = _fails(tmp_path, files)[1]
    assert {"no category over 12 folders (loops aside)", "no two folders differ only by letter case"} <= fails


def test_detail_names_every_offender(tmp_path):
    files = _clean() + [("PERC", "cajon", f"s{i}.wav", _hit(0.3 + i / 100), f"V1/s{i}.wav") for i in range(12)]
    root, store = _master(tmp_path, files)
    for i in range(12):
        os.remove(os.path.join(root, "PERC", "cajon", f"s{i}.wav"))
    for detail, shown in ((False, 10), (True, 12)):
        _ok, res = verify_master(root, session=None, store_path=store, log=lambda *a: None, detail=detail)
        r = next(r for r in res if r.check == "manifest matches disk")
        assert r.level == FAIL and r.detail.startswith("12:") and r.detail.count("missing") == shown


def test_quick_reads_only_the_records(tmp_path):
    t = np.arange(int(SR * 0.3)) / SR
    hard = (0.8 * np.cos(2 * np.pi * 60 * t) * np.exp(-12 * t)).astype("float32")
    files = _clean() + [("KICKS", "punchy-sub-heavy", "hard.wav", hard, "V1/Pack/hard.wav")]
    ok, res = _results(tmp_path, files, quick=True)
    assert ok and not any(r.check.startswith("one-shots start") for r in res)


def _render_master(tmp_path):
    t = np.arange(int(SR * 0.3)) / SR
    s = (0.7 * np.exp(-6 * t) * np.sin(2 * np.pi * 300 * t)).astype("float32")
    s[:22] *= np.linspace(0, 1, 22, endpoint=False).astype("float32")
    wide = np.stack([s, 0.5 * s], axis=1)
    cyc = (0.8 * np.sin(2 * np.pi * np.arange(2048) / 2048)).astype("float32")
    return _master(tmp_path, _clean() + [
        ("CLAPS", "gated-snappy", "Clap Wide.wav", wide, "V1/Pack/Clap Wide.wav"),
        ("WAVES", "cycle-saw-bright", "SAW-C3.wav", cyc, "Vendor A/WAVETABLES/Synth A/SAW-C3.wav"),
    ])


def test_render_verify_m8_and_digitakt(tmp_path):
    from fourier.packs.verify import render_and_verify
    root, _ = _render_master(tmp_path)
    ok, res = render_and_verify(root, ["m8_tracker", "digitakt_2"], log=lambda *a: None)
    assert ok, [(r.check, r.detail) for r in res if r.level == FAIL]
    checks = {r.check: r.level for r in res}
    assert checks["digitakt_2: WAVES keep every sample"] == PASS
    assert checks["digitakt_2: every master file rendered"] == PASS


def test_m8_render_keeps_stereo(tmp_path):
    from fourier.devices.loader import DeviceLoader
    from fourier.packs.render import render_master_to_device
    root, _ = _render_master(tmp_path)
    out = tmp_path / "r"
    render_master_to_device(root, DeviceLoader().load("m8_tracker"), out, log=lambda *a: None, lock=None)
    f = next(out.rglob("*Wide*"))
    assert sf.info(str(f)).channels == 2 and sf.info(str(f)).samplerate == 44100


def test_render_verify_catches_resampled_waves(tmp_path, monkeypatch):
    from fourier.packs import render as R
    from fourier.packs.verify import render_and_verify
    root, _ = _render_master(tmp_path)
    monkeypatch.setattr(R, "CYCLE_CATEGORIES", set())                      # waves resampled
    ok, res = render_and_verify(root, ["digitakt_2"], log=lambda *a: None)
    assert not ok and "digitakt_2: WAVES keep every sample" in {r.check for r in res if r.level == FAIL}


def test_publish_refuses_a_master_that_fails_verify(tmp_path, monkeypatch):
    from click.testing import CliRunner
    from fourier.cli import main
    monkeypatch.setenv("HOME", str(tmp_path))                     # scratch DB + ratings store
    root, _ = _master(tmp_path, _clean())
    sf.write(os.path.join(root, "KICKS", "punchy-sub-heavy", "stray.wav"), _hit(), SR)
    dest = tmp_path / "publish"
    r = CliRunner().invoke(main, ["--db", str(tmp_path / "lib.db"), "publish",
                                  "--from", root, "--to", str(dest)])
    assert r.exit_code == 1, r.output
    assert "not publishing" in r.output
    assert not (dest / "releases" / "v1").exists()


def test_a_keep_is_held_by_a_file_with_exactly_its_audio(tmp_path):
    from fourier.packs import ratings
    lib = tmp_path / "SampleLibrary" / "V"
    lib.mkdir(parents=True)
    for name, y in (("a", _hit()), ("same", _hit()), ("other", _hit(0.3))):
        sf.write(lib / f"{name}.wav", y, SR, subtype="PCM_24")
    root, store = _master(tmp_path, [("KICKS", "f", "a.wav", _hit(), "x.wav")])
    man = json.loads(open(f"{root}/manifest.json").read())
    for rated, fails in (("same", False), ("other", True)):
        man["categories"]["KICKS"]["entries"][0].update(src=str(lib / "a.wav"), same_as=f"V/{rated}.wav")
        open(f"{root}/manifest.json", "w").write(json.dumps(man))
        ratings.save_store({"ratings": {str(lib / f"{rated}.wav"): dict(verdict="keep", category="KICKS")}}, store)
        _ok, got = verify_master(root, session=None, store_path=store, log=lambda *a: None)
        assert any(r.level == FAIL and "every Keep" in r.check for r in got) == fails
