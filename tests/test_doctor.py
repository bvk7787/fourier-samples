"""fourier doctor (fourier/cli/doctor.py)."""
import sys

import pytest
from click.testing import CliRunner

from fourier import places
from fourier.cli import enrich as E
from fourier.cli import main
from fourier.cli import doctor as S



@pytest.fixture(autouse=True)
def same_machine(monkeypatch, tmp_path):
    """The same machine everywhere: no CLAP extra or model, and a home folder of
    the test's own (so Live's index, the default output folders and anything else under ~
    come from the test, not from the machine running it)."""
    from fourier.cli import enrich as E
    monkeypatch.setattr(E, "clap_extra_missing", lambda: ["torch", "transformers"])
    monkeypatch.setattr(S, "clap_model_cached", lambda: False)
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "fourier-home"))


def _run(tmp_path, monkeypatch, *args, input=None, config=None):
    monkeypatch.setenv("FOURIER_CONFIG", str(config or tmp_path / "fourier.toml"))
    monkeypatch.delenv("FOURIER_LIBRARY", raising=False)
    places.reset()
    try:
        return CliRunner().invoke(main, ["--db", str(tmp_path / "t.db"), *args], input=input)
    finally:
        places.reset()


def _flat(out):
    return " ".join(out.split())


def _has(out, text):
    """Whether out says text, wherever a terminal or Rich wrapped either (a long temporary
    path, as macOS's /private/var/folders/..., is folded mid-path at the console's width)."""
    return "".join(text.split()) in "".join(out.split())


def _lib(tmp_path, n=3, sononym=True):
    """A library folder of n (empty) kicks, with Sononym's database in it (sononym.db: a
    stand-in in Sononym's own schema) unless sononym is False."""
    lib = tmp_path / "Samples"
    (lib / "Acme" / "Kicks").mkdir(parents=True)
    for i in range(n):
        (lib / "Acme" / "Kicks" / f"Kick {i}.wav").write_bytes(b"")
    (lib / "notes.txt").write_text("not audio")
    if sononym:
        from fourier.synthlib import write_sononym_db
        write_sononym_db(lib / "sononym.db", lib, [])
    return lib


# --- the CLAP install --------------------------------------------------------------------
def _which(monkeypatch, **found):
    monkeypatch.setattr(S.shutil, "which", lambda name: found.get(name.replace("-", "_")))


def _LIB(tmp_path):
    return ("--library", str(_lib(tmp_path)), "--device", "m8_tracker")


# --- doctor ------------------------------------------------------------------------------
def test_doctor_passes_a_fresh_install_and_fails_what_blocks_a_build(tmp_path, monkeypatch):
    lib = _lib(tmp_path)
    monkeypatch.setattr(E, "clap_extra_missing", lambda: False)        # a correct, fresh install
    monkeypatch.setattr(S, "clap_model_cached", lambda: True)
    cfg = tmp_path / "fourier.toml"
    monkeypatch.setenv("FOURIER_CURATED_DIR", str(tmp_path / "out" / "master"))
    cfg.write_text(f'library = ["{lib}"]\ndevices = ["generic_folder"]\n'
                   f'[output]\npublish = "{tmp_path}/pub"\n')
    res = _run(tmp_path, monkeypatch, "doctor")
    out = _flat(res.output)
    # what the first build does itself is NEXT, not a failure: doctor passes
    assert res.exit_code == 0, res.output
    assert "OK    config:" in res.output and "OK    library folder" in res.output
    assert f"OK config: {cfg} (`fourier config show` prints what it sets)" in out and "tunables differ" not in out
    # a new machine: doctor says there's no database yet, and doesn't create one
    assert "NEXT samples in the database: none yet" in out and "NEXT CLAP index: none yet" in out
    assert not (tmp_path / "t.db").exists() and "FAIL" not in out
    assert "NEXT lines are what the first `fourier build` does itself" in out
    # one line on a first build's time, from the file count
    assert "INFO first build: a first build of 3 samples takes under half an hour" in out
    # a generic profile is unverified by design: for information, not a warning
    assert "INFO  device: generic_folder" in res.output and "unverified by design" in out
    # three files in one pack: a small library, and what to expect
    assert "WARN library size: a small library (3 audio files in 1 pack folder)" in out
    assert "the master scales down to it" in out and "names the categories it leaves empty" in out
    assert "OK master size: Your library has 3 audio files: the master will hold up to about" in out
    # the model not downloaded: a build never downloads it, so that would stop it
    monkeypatch.setattr(S, "clap_model_cached", lambda: False)
    res = _run(tmp_path, monkeypatch, "doctor")
    out = _flat(res.output)
    assert res.exit_code == 1 and ("FAIL CLAP model: the software is installed; the model isn't "
                                   "downloaded: `uvx --from huggingface_hub hf download ") in out, out
    assert "first build" not in out.split("CLAP model:")[1].split("CLAP index")[0]


def test_doctor_fails_what_blocks_a_build(tmp_path, monkeypatch):
    lib = tmp_path / "Samples"
    lib.mkdir()
    cfg = tmp_path / "fourier.toml"
    monkeypatch.setenv("FOURIER_CURATED_DIR", str(tmp_path / "out" / "master"))
    cfg.write_text(f'library = ["{lib}"]\ndevices = ["generic_folder"]\n')
    res = _run(tmp_path, monkeypatch, "doctor")       # no CLAP install, no audio files
    out = _flat(res.output)
    assert res.exit_code == 1, res.output
    assert "FAIL CLAP model: not installed" in out and "FAIL audio files: none in the library" in out
    cfg.write_text(f'library = ["{tmp_path}/gone"]\ndevices = ["generic_folder"]\nmystery = 1\n')
    res = _run(tmp_path, monkeypatch, "doctor")
    assert res.exit_code == 1
    assert "FAIL  library folder" in res.output and "not keys fourier reads: mystery" in res.output
    # a folder it can't read
    cfg.write_text(f'library = ["{_lib(tmp_path)}"]\ndevices = ["generic_folder"]\n')
    real = S.os.access
    monkeypatch.setattr(S.os, "access", lambda p, mode: False if str(p).endswith("Samples") else real(p, mode))
    res = _run(tmp_path, monkeypatch, "doctor")
    assert res.exit_code == 1 and "can't be read" in _flat(res.output)


def test_doctor_in_the_demo_checks_what_the_demo_needs(tmp_path, monkeypatch):
    """In a shell pointed at the demo (`. demo.env`), doctor applies the demo's rules: no CLAP
    model (its CLAP is a stand-in), no analysis to run (a demo build analyzes nothing), no
    Live index, and its small library is no warning. It passes without the CLAP extra."""
    from fourier import demo as D
    root = D.prepare(tmp_path / "demo")
    lib = root / "library"
    for i in range(3):
        _wav(lib / "Acme" / "Kicks" / f"Kick {i}.wav")
    from fourier.synthlib import write_sononym_db
    write_sononym_db(lib / "sononym.db", lib, sorted(p.relative_to(lib).as_posix() for p in lib.rglob("*.wav")))
    (root / "fourier.toml").write_text(f'library = ["{lib}"]\ndevices = ["generic_folder"]\n'
                                       f'[output]\nmaster = "{root}/master"\npublish = "{root}/publish"\n')
    live = tmp_path / "home" / "Library" / "Application Support" / "Ableton" / "Live Database"
    live.mkdir(parents=True)
    (live / "Live-files-1.db").write_bytes(b"")                 # this Mac's Live index
    cfg = root / "fourier.toml"
    assert "3 new" in _flat(_run(tmp_path, monkeypatch, "tools", "scan", config=cfg).output)
    # the demo's stand-in analysis: a CLAP embedding each, and the index (demo.add_analysis)
    from fourier.analysis.clap_features import build_index, embedding_to_bytes
    from fourier.db import session as DS
    from fourier.db.models import Sample, SampleFeatures
    DS._engine = DS._SessionLocal = None
    DS.init_db(tmp_path / "t.db")
    try:
        with DS.session_scope() as s:
            for (sid,) in s.query(Sample.id):
                s.add(SampleFeatures(sample_id=sid, clap_embedding=embedding_to_bytes(D.unit("f", sid)),
                                     clap_model="stand-in"))
        with DS.session_scope() as s:
            build_index(s)
    finally:
        DS._engine = DS._SessionLocal = None
    res = _run(tmp_path, monkeypatch, "doctor", config=cfg)      # no CLAP extra (same_machine)
    out = _flat(res.output)
    assert res.exit_code == 0, res.output
    assert "FAIL" not in out and "NEXT" not in out and "analyzes the rest" not in out, out
    assert "INFO CLAP model: the demo needs none: its CLAP is a stand-in" in out
    assert "INFO analysis: the demo's stand-in data" in out
    assert "INFO Live's file index: the demo doesn't use one" in out
    assert "library size" not in out
    # outside the demo, the same library gets the real rules
    plain = tmp_path / "fourier.toml"
    plain.write_text(cfg.read_text())
    out = _flat(_run(tmp_path, monkeypatch, "doctor", config=plain).output)
    assert "FAIL CLAP model: not installed" in out and "analyzes the rest first" in out, out
    # a demo that never got its database: run the demo again, as no build would scan it
    # (and no first-build estimate: a demo build doesn't scan or analyze), nor after a demo
    # build that failed and left an empty database
    (tmp_path / "empty").mkdir()
    DS.init_db(tmp_path / "empty" / "t.db")
    DS._engine = DS._SessionLocal = None
    for home in ("elsewhere", "empty"):
        res = _run(tmp_path / home, monkeypatch, "doctor", config=cfg)
        out = _flat(res.output)
        assert res.exit_code == 1, (home, out)
        assert "FAIL samples in the database: none: the demo didn't finish. `fourier demo --dir" in out, out
        assert "first build" not in out and "scans the library" not in out, (home, out)


# --- messages and warnings ----------------------------------------------------------------
def test_no_message_says_pip_install():
    """What to install is the README's job: no message tells a user to pip install something."""
    root = S.Path(__file__).parents[1] / "src" / "fourier"
    hits = [f"{p.relative_to(root)}:{i}" for p in root.rglob("*.py") for i, line in enumerate(p.read_text().splitlines(), 1) if "pip install" in line]
    assert not hits, hits


@pytest.mark.parametrize("verbose", [False, True])
def test_librosa_and_numba_warnings_stay_out_unless_verbose(verbose):
    import os
    import subprocess
    code = ("import fourier, warnings\n"
            "warnings.warn_explicit('n_fft=1024 is too large', UserWarning, 'spectrum.py', 1, "
            "module='librosa.core.spectrum')\n"
            "warnings.warn_explicit('reflected list', Warning, 'core.py', 1, module='numba.core')\n"
            "warnings.warn_explicit('a real one', UserWarning, 'x.py', 1, module='fourier.x')\n"
            # a librosa that warns at its caller (stacklevel=2) names Fourier's module
            "warnings.warn_explicit('n_fft=2048 is too large for input signal of length=1985', "
            "UserWarning, 'librosa_features.py', 241, module='fourier.analysis.librosa_features')\n"
            "warnings.warn_explicit('Trying to estimate tuning from empty frequency set.', "
            "UserWarning, 'librosa_features.py', 1, module='fourier.analysis.librosa_features')\n")
    env = {k: v for k, v in os.environ.items() if k != "FOURIER_VERBOSE"}
    if verbose:
        env["FOURIER_VERBOSE"] = "1"
    err = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env).stderr
    assert "a real one" in err
    assert ("n_fft" in err and "reflected list" in err) == verbose, err
    assert ("length=1985" in err and "empty frequency set" in err) == verbose, err


def test_check_lines_never_break_mid_path(monkeypatch, capsys):
    """Doctor's check lines aren't hard-wrapped: a long path stays whole in narrow
    or piped output."""
    path = "/Users/someone/Library/Mobile Documents/com~apple~CloudDocs/Music/SampleLibrary/Some Vendor/Pack"
    monkeypatch.setattr(S.console, "width", 40)
    S.print_rows([(S.OK, "library", f"1,234 audio files in {path}")])
    assert path in capsys.readouterr().out


# --- unreadable files, the layout line, a small library's words ---------------------------

def _wav(p, seconds=0.2):
    import numpy as np
    import soundfile as sf
    p.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(44100 * seconds)) / 44100
    sf.write(p, (0.5 * np.sin(2 * np.pi * 110 * t) * np.exp(-t / 0.05)).astype("float32"), 44100)


def test_a_first_build_takes_three_times_as_long_without_a_gpu(monkeypatch):
    assert S.first_build_time(36_000) == "about an hour"
    assert S.first_build_time(36_000, gpu=False) == "about 3 hours"
    monkeypatch.setattr(S.sys, "platform", "linux")
    monkeypatch.setattr(S.shutil, "which", lambda name: None)              # no nvidia-smi
    assert not S.has_gpu()


def test_unreadable_files_are_errors_not_files_waiting_for_analysis(tmp_path, monkeypatch):
    """Files an analysis step left out as unreadable (importer.leave_out_unreadable): doctor
    warns about them, and its estimate doesn't count them as files waiting for analysis."""
    lib = tmp_path / "SampleLibrary"
    for i in range(3):
        _wav(lib / "Kicks" / f"Kick {i}.wav")
    bad = [lib / "Kicks" / "Zorbl Bad.wav", lib / "Kicks" / "Kick Broken.wav"]
    for b in bad:
        _wav(b)
    cfg = tmp_path / "fourier.toml"
    cfg.write_text(f'library = ["{lib}"]\ndevices = ["generic_folder"]\n')
    from fourier.synthlib import write_sononym_db
    write_sononym_db(lib / "sononym.db", lib, [])           # a Sononym that hasn't indexed them
    monkeypatch.setattr(E, "clap_extra_missing", lambda: False)
    monkeypatch.setattr(S, "clap_model_cached", lambda: True)
    monkeypatch.setenv("FOURIER_CONFIG", str(cfg))
    places.reset()
    from fourier.db import session as DS
    from fourier.ingest import importer as I
    DS._engine = DS._SessionLocal = None
    DS.init_db(tmp_path / "t.db")
    try:
        with DS.session_scope() as s:
            I.leave_out_unreadable(s, [(i + 1, str(b)) for i, b in enumerate(bad)], "can't be read")
    finally:
        DS._engine = DS._SessionLocal = None
    assert {p.rsplit("/", 1)[-1] for p in I.scan_errors([lib])} == {"Zorbl Bad.wav", "Kick Broken.wav"}
    out = _flat(_run(tmp_path, monkeypatch, "doctor").output)
    assert "WARN unreadable files: 2 audio files the analysis couldn't read" in out, out
    assert "Kick Broken.wav" in out
    # the first build's line counts the three readable files, not five
    assert "a first build of 3 samples takes" in out


def test_the_layout_line_is_the_same_before_and_after_the_scan(tmp_path, monkeypatch):
    lib = tmp_path / "SampleLibrary"
    for kind in ("Kicks", "Snares", "Hats"):
        for i in range(2):
            _wav(lib / kind / f"{kind[:-1]} {i}.wav")
    cfg = tmp_path / "fourier.toml"
    cfg.write_text(f'library = ["{lib}"]\ndevices = ["generic_folder"]\n')
    from fourier.synthlib import write_sononym_db
    write_sononym_db(lib / "sononym.db", lib, sorted(p.relative_to(lib).as_posix() for p in lib.rglob("*.wav")))
    from fourier.packs import curate_config as cc
    monkeypatch.setattr(cc, "VENDORS", "auto")             # vendors = "auto"
    line = lambda out: next(x for x in out.splitlines() if "library layout" in x)
    before = line(_run(tmp_path, monkeypatch, "doctor").output)
    assert "folders by sound type" in before
    assert "6 new" in _run(tmp_path, monkeypatch, "tools", "scan").output
    assert line(_run(tmp_path, monkeypatch, "doctor").output) == before
    # a small library by sound type is counted in its own words, not "pack folders"
    out = _flat(_run(tmp_path, monkeypatch, "doctor").output)
    assert "a small library (6 audio files in 3 sound-type folders)" in out


def test_a_dry_run_before_the_first_scan_sizes_from_the_files(tmp_path, monkeypatch):
    lib = _lib(tmp_path, n=5)
    cfg = tmp_path / "fourier.toml"
    cfg.write_text(f'library = ["{lib}"]\ndevices = ["generic_folder"]\n')
    out = _flat(_run(tmp_path, monkeypatch, "build", "--dry-run").output)
    assert "Your library has 5 audio files: the master will hold up to about" in out
    assert "from the files in the library folders" in out and "11,388" not in out
    empty = tmp_path / "Empty"
    empty.mkdir()
    cfg.write_text(f'library = ["{empty}"]\ndevices = ["generic_folder"]\n')
    monkeypatch.delenv("FOURIER_RESOLVED_CONFIG", raising=False)   # (the dry run above removed its own)
    out = _flat(_run(tmp_path, monkeypatch, "build", "--dry-run").output)
    assert "Can't size the master before the first scan" in out


def test_why_limit_help_and_rated_when():
    from fourier.packs.why import _rated_when
    res = CliRunner().invoke(main, ["why", "--help"])
    flat = _flat(res.output)
    assert "(default 5)" in flat and "--unrecognized" not in flat
    assert _rated_when({"rated_at": "2026-01-02T03:04:05+00:00", "source": "cli"}) == \
        " (on 2026-01-02, by fourier review rate)"
    assert _rated_when({"source": "tag"}) == " (by a Live tag)"


# --- help that names the right places --------------------------------------------------
@pytest.mark.parametrize("args, says, never", [
    (["publish", "--help"], "Master dir (default: $FOURIER_CURATED_DIR, else [output] master, else "
     "~/Music/FourierCurated)", "or ~/Music/FourierCurated"),
    (["tools", "audit", "--help"], "Master to audit (default: $FOURIER_CURATED_DIR, else [output] "
     "master, else ~/Music/FourierCurated)", None),
    (["diff", "--help"], "($FOURIER_HOME/builds)", "~/.fourier"),
    (["render", "--help"], "the device profile's paths.card_dir", None),
])
def test_help_names_the_places_the_command_reads(args, says, never):
    out = _flat(CliRunner().invoke(main, args).output)
    assert says in out, out
    assert never is None or never not in out, out


def test_devices_list_needs_no_checkout(tmp_path, monkeypatch):
    """`devices list` sent you to docs/usage.md, a path in the source repository that an
    installed copy doesn't have."""
    res = CliRunner().invoke(main, ["devices", "list"])
    out = _flat(res.output)
    assert res.exit_code == 0 and "docs/usage.md" not in out, out
    assert ("Copy a profile's file (`fourier devices show generic_sd_card` says where it is) "
            "to ~/.config/fourier/devices/<id>.yaml") in out, out
