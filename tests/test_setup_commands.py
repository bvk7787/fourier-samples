"""fourier setup and fourier doctor (fourier/cli/setup.py). Nothing here touches the
network: the installers and the model download are stand-ins."""
import sys
import tomllib

import pytest
from click.testing import CliRunner

from fourier import places
from fourier.cli import enrich as E
from fourier.cli import main
from fourier.cli import setup as S

PY = sys.executable
REAL_UV_TOOL_RECEIPT = S.uv_tool_receipt
REAL_UV_PROJECT_ROOT = S.uv_project_root


@pytest.fixture(autouse=True)
def same_machine(monkeypatch, tmp_path):
    """The same machine everywhere: no CLAP extra or model, and a home folder of
    the test's own (so Live's index, the default output folders and anything else under ~
    come from the test, not from the machine running it)."""
    from fourier.cli import enrich as E
    monkeypatch.setattr(E, "clap_extra_missing", lambda: ["torch", "transformers"])
    monkeypatch.setattr(S, "clap_model_cached", lambda: False)
    monkeypatch.setattr(S, "uv_tool_receipt", lambda prefix=None: None)    # not a uv tool
    monkeypatch.setattr(S, "uv_project_root", lambda prefix=None: None)    # not a checkout's .venv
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


def test_setup_yes_writes_the_answers(tmp_path, monkeypatch):
    lib, cfg = _lib(tmp_path), tmp_path / "fourier.toml"
    res = _run(tmp_path, monkeypatch, "setup", "--yes", "--library", str(lib),
               "--device", "m8_tracker, generic_folder", "--no-clap")
    assert res.exit_code == 0, res.output
    assert tomllib.loads(cfg.read_text()) == {
        "library": [str(lib)], "sononym_db": str(lib / "sononym.db"),
        "devices": ["m8_tracker", "generic_folder"], "vendors": "auto"}
    out = _flat(res.output)
    assert "Found 3 audio files." in out and f"Wrote {cfg}." in out
    assert f"Sononym's database: {lib / 'sononym.db'}" in out
    assert "Skipped: nothing was downloaded. A build needs it" in out
    assert "CLAP model" in out and "would stop a build" in out
    assert "fourier devices show <id>" in cfg.read_text() and "config/devices" not in cfg.read_text()
    res = _run(tmp_path, monkeypatch, "setup", "--yes", "--force", "--library", str(lib),
               "--device", "m8_tracker", "--size", "starter", "--no-clap")
    assert res.exit_code == 0 and tomllib.loads(cfg.read_text())["size"] == "1GB", res.output


def test_setup_writes_the_config_fourier_reads(tmp_path, monkeypatch):
    """--config, else $FOURIER_CONFIG, else ./fourier.toml when there is one, else
    ~/.config/fourier/fourier.toml: what setup writes is what the next command reads."""
    lib = _lib(tmp_path)
    args = ("setup", "--yes", "--library", str(lib), "--device", "m8_tracker", "--no-clap")
    given = tmp_path / "given.toml"
    res = _run(tmp_path, monkeypatch, "--config", str(given), *args)
    assert res.exit_code == 0 and given.exists() and not (tmp_path / "fourier.toml").exists(), res.output
    assert f"config: {given}" in _flat(res.output)                    # and checked
    folder = tmp_path / "qxvwz-project"
    folder.mkdir()
    (folder / "fourier.toml").write_text(f'library = ["{lib}"]\n')
    home_cfg = tmp_path / "home" / ".config" / "fourier" / "fourier.toml"
    monkeypatch.chdir(folder)

    def setup(*more):
        monkeypatch.delenv("FOURIER_CONFIG", raising=False)
        places.reset()
        try:
            return CliRunner().invoke(main, ["--db", str(tmp_path / "t.db"), "setup", "--yes",
                                             "--no-clap", *more])
        finally:
            places.reset()
    res = setup()                                    # this folder's: kept, and checked
    assert res.exit_code == 0 and _has(res.output, f"Kept the config at {folder / 'fourier.toml'}")
    assert not home_cfg.exists()
    monkeypatch.chdir(tmp_path / "home")
    res = setup("--library", str(lib), "--device", "m8_tracker")
    assert res.exit_code == 0 and home_cfg.exists(), res.output


def test_setup_refuses_to_overwrite_a_config(tmp_path, monkeypatch):
    lib, cfg = _lib(tmp_path), tmp_path / "fourier.toml"
    base = ("setup", "--yes", "--library", str(lib), "--device", "m8_tracker", "--no-clap")
    assert _run(tmp_path, monkeypatch, *base).exit_code == 0
    before = cfg.read_text()
    res = _run(tmp_path, monkeypatch, *base)
    assert res.exit_code == 1 and cfg.read_text() == before
    assert _has(_flat(res.output), f"A config exists at {cfg}; --force rewrites it (saving it "
                                   f"first as fourier.toml.bak)")
    # asked: no, keep it
    res = _run(tmp_path, monkeypatch, "setup", "--no-clap", input="n\n")
    assert res.exit_code == 0 and "Rewrite it?" in res.output and cfg.read_text() == before, res.output
    # --yes with no options keeps it and runs the other steps
    res = _run(tmp_path, monkeypatch, "setup", "--yes", "--no-clap")
    assert res.exit_code == 0 and cfg.read_text() == before and _has(res.output, f"Kept the config at {cfg}")
    res = _run(tmp_path, monkeypatch, *base[:-2], "generic_folder", "--no-clap", "--force")
    assert res.exit_code == 0 and tomllib.loads(cfg.read_text())["devices"] == ["generic_folder"]


def test_setup_stops_in_a_shell_pointed_at_the_demo(tmp_path, monkeypatch):
    """After `. demo.env`, or in a demo's folder, the check would read the demo's home and
    config: setup stops before writing anything and says how to get back to your own."""
    from fourier import demo
    d = tmp_path / "qxvwz-demo"
    (d / "home").mkdir(parents=True)
    (d / demo.MARKER).write_text("a demo\n")
    (d / "fourier.toml").write_text('library = ["/nowhere"]\n')
    before = (d / "fourier.toml").read_text()
    home_cfg = tmp_path / "home" / ".config" / "fourier" / "fourier.toml"
    args = ("setup", "--yes", "--force", "--library", str(_lib(tmp_path)), "--device",
            "m8_tracker", "--no-clap")
    monkeypatch.setenv("FOURIER_HOME", str(d / "home"))                   # `. demo.env`
    res = _run(tmp_path, monkeypatch, *args)
    assert res.exit_code == 1, res.output
    assert ("This shell points Fourier at the demo (`. demo.env`). Open a new Terminal window, "
            "or `unset FOURIER_CONFIG FOURIER_HOME`, then `fourier setup`.") in _flat(res.output)
    assert not (tmp_path / "fourier.toml").exists() and not home_cfg.exists()
    # in an older demo's folder (its config is ./fourier.toml) or a demo's now (demo.toml):
    # neither is read as ./fourier.toml, so setup writes your own config, the demo's untouched
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "fourier-home"))
    monkeypatch.chdir(d)
    res = _run(tmp_path, monkeypatch, *args, config="none")
    assert res.exit_code == 0 and home_cfg.exists(), res.output
    assert (d / "fourier.toml").read_text() == before and not (d / "fourier.toml.bak").exists()
    home_cfg.unlink()
    (d / "fourier.toml").rename(d / "demo.toml")
    res = _run(tmp_path, monkeypatch, *args, config="none")
    assert res.exit_code == 0 and home_cfg.exists(), res.output
    assert (d / "demo.toml").read_text() == before and not (d / "fourier.toml").exists()


def test_setup_refuses_what_it_cant_use(tmp_path, monkeypatch):
    lib, cfg = _lib(tmp_path), tmp_path / "fourier.toml"
    for args, why in (([f"--library={tmp_path}/nope", "--device=m8_tracker"], "not folders"),
                      ([f"--library={lib}", "--device=walkman"], "unknown devices")):
        res = _run(tmp_path, monkeypatch, "setup", "--yes", "--no-clap", *args)
        assert res.exit_code == 1 and why in res.output
        assert not cfg.exists()
    res = _run(tmp_path, monkeypatch, "setup", "--yes", "--library", str(lib))
    assert res.exit_code == 2 and "needs --library and --device" in res.output and not cfg.exists()


def test_setup_asks_and_asks_again(tmp_path, monkeypatch):
    lib, cfg = _lib(tmp_path), tmp_path / "fourier.toml"
    empty = tmp_path / "Empty"
    empty.mkdir()
    answers = [f"{tmp_path}/nope", str(empty), str(lib),   # not a folder, no audio, then one
               "walkman", "m8_tracker, generic_folder",     # not a device, then two
               "x", "2",                                    # not a size, then standard
               "n"]                                         # no CLAP for now
    res = _run(tmp_path, monkeypatch, "setup", input="\n".join(answers) + "\n")
    assert res.exit_code == 0, res.output
    out = _flat(res.output)
    assert "not folders" in out and "No audio files there" in out and "unknown devices: walkman" in out
    assert "Elektron Digitakt 2" in out and "Drag your sample folder" in out and "not a size: x" in out
    assert tomllib.loads(cfg.read_text()) == {
        "library": [str(lib)], "sononym_db": str(lib / "sononym.db"),
        "devices": ["m8_tracker", "generic_folder"], "vendors": "auto", "size": "3GB"}


def test_setup_asks_for_sononyms_database(tmp_path, monkeypatch):
    """No sononym.db in the library folder: setup asks for one, as it asks for the library
    (a path that isn't one is asked again; a folder holding sononym.db is taken), and writes
    sononym_db. --sononym gives it up front; skipped, the config has none and doctor FAILs."""
    from fourier.synthlib import write_sononym_db
    lib, cfg = _lib(tmp_path, sononym=False), tmp_path / "fourier.toml"
    elsewhere = tmp_path / "Sononym Libraries" / "Main"
    elsewhere.mkdir(parents=True)
    sdb = write_sononym_db(elsewhere / "sononym.db", lib, [])
    (tmp_path / "broken.db").write_bytes(b"not a database")
    answers = [str(lib), f"{tmp_path}/nope.db", str(tmp_path / "broken.db"), str(elsewhere).replace(" ", "\\ "),
               "m8_tracker", "", "n"]              # the full size; no CLAP
    res = _run(tmp_path, monkeypatch, "setup", input="\n".join(answers) + "\n")
    assert res.exit_code == 0, res.output
    out = _flat(res.output)
    assert "There's no sononym.db in the library folder" in out and "drag its sononym.db" in out
    assert f"{tmp_path}/nope.db isn't there" in out and "broken.db can't be read as Sononym's database" in out
    assert f"Sononym's database: {sdb}" in out
    assert tomllib.loads(cfg.read_text())["sononym_db"] == str(sdb)
    # --yes with none found: the config has no sononym_db, and the check says what stops a build
    other = tmp_path / "other.toml"
    res = _run(tmp_path, monkeypatch, "setup", "--yes", "--library", str(lib),
               "--device", "m8_tracker", "--no-clap", config=other)
    out = _flat(res.output)
    assert "No Sononym database yet: a build stops until sononym_db in the config names one" in out
    assert "sononym_db" not in tomllib.loads(other.read_text())
    assert "FAIL Sononym: No Sononym database: Fourier looked for" in out and "would stop a build (" in out
    # --sononym names it, the database or the folder that holds it
    res = _run(tmp_path, monkeypatch, "setup", "--yes", "--force", "--library", str(lib),
               "--device", "m8_tracker", "--no-clap", "--sononym", str(elsewhere), config=other)
    assert res.exit_code == 0 and tomllib.loads(other.read_text())["sononym_db"] == str(sdb), res.output



# --- the CLAP install --------------------------------------------------------------------
def _which(monkeypatch, **found):
    monkeypatch.setattr(S.shutil, "which", lambda name: found.get(name.replace("-", "_")))


def test_clap_requirements_are_the_extras():
    with open(S.Path(__file__).parents[1] / "pyproject.toml", "rb") as f:
        extra = tomllib.load(f)["project"]["optional-dependencies"]["clap"]
    assert sorted(S.clap_requirements()) == sorted(extra) == sorted(S.CLAP_REQUIREMENTS)


def test_cpu_index_on_linux_without_nvidia(monkeypatch):
    monkeypatch.setattr(S.sys, "platform", "linux")
    monkeypatch.setattr(S, "installed_from_url", lambda: True)
    _which(monkeypatch, uv="/bin/uv")
    monkeypatch.setattr(S, "uv_has_torch_backend", lambda uv, group="pip": True)
    tool, cmds = S.clap_install(PY)
    assert tool == "uv" and cmds == [["/bin/uv", "pip", "install", "--python", PY, "--torch-backend", "cpu",
                                      *S.clap_requirements()]]
    monkeypatch.setattr(S, "uv_has_torch_backend", lambda uv, group="pip": False)    # an older uv
    # PyTorch's CPU index beside PyPI, each package's best version from either: by default uv
    # takes a package from the first index that has it (an old packaging or urllib3)
    tool, cmds = S.clap_install(PY)
    assert cmds == [["/bin/uv", "pip", "install", "--python", PY, "--extra-index-url", S.TORCH_CPU_INDEX,
                     "--index-strategy", "unsafe-best-match", *S.clap_requirements()]]
    _which(monkeypatch)                                                 # pip, no uv
    monkeypatch.setattr(S, "has_pip", lambda: True)
    tool, cmds = S.clap_install(PY)
    assert tool == "pip" and cmds == [[PY, "-m", "pip", "install", "--index-url", S.TORCH_CPU_INDEX, "torch>=2.2"],
                                      [PY, "-m", "pip", "install", *S.clap_requirements()]]
    _which(monkeypatch, nvidia_smi="/bin/nvidia-smi")                   # a GPU: the default index
    tool, cmds = S.clap_install(PY)
    assert cmds == [[PY, "-m", "pip", "install", *S.clap_requirements()]]


def test_clap_install_in_a_uv_tool_reinstalls_the_tool_with_it(monkeypatch, tmp_path):
    """In a uv tool environment the [clap] requirements go in as --with on a reinstall from
    the receipt's source, so `uv tool upgrade` keeps them."""
    (tmp_path / S.UV_RECEIPT).write_text(
        '[tool]\nrequirements = [{ name = "fourier-samples", git = "https://example.org/acme/fs?rev=abc" },'
        ' { name = "rich" }]\n')
    monkeypatch.setattr(S, "uv_tool_receipt", lambda prefix=None: REAL_UV_TOOL_RECEIPT(tmp_path))
    monkeypatch.setattr(S.sys, "platform", "darwin")
    _which(monkeypatch, uv="/bin/uv")
    tool, (cmd,) = S.clap_install(PY)
    py = f"{S.sys.version_info.major}.{S.sys.version_info.minor}"
    assert tool == "uv tool" and cmd == [
        "/bin/uv", "tool", "install", "--reinstall", "--python", py,
        *[a for r in S.clap_requirements() for a in ("--with", r)], "--with", "rich",
        "fourier-samples @ git+https://example.org/acme/fs@abc"]
    # Linux without a GPU: the CPU build, by --torch-backend or the CPU index
    monkeypatch.setattr(S.sys, "platform", "linux")
    monkeypatch.setattr(S, "uv_has_torch_backend", lambda uv, group="pip": group == "tool")
    assert S.clap_install(PY)[1][0][6:8] == ["--torch-backend", "cpu"]
    monkeypatch.setattr(S, "uv_has_torch_backend", lambda uv, group="pip": False)
    assert S.clap_install(PY)[1][0][6:10] == ["--index", S.TORCH_CPU_INDEX, "--index-strategy",
                                              "unsafe-best-match"]
    # a receipt's other sources
    assert S._requirement({"name": "fourier-samples", "specifier": ">=0.3"}) == ["fourier-samples>=0.3"]
    assert S._requirement({"name": "fourier-samples", "editable": "/src/fs"}) == ["--editable", "/src/fs"]
    assert S._requirement({"name": "fourier-samples", "directory": "/src/fs"}) == ["fourier-samples @ file:///src/fs"]



def test_setup_says_only_what_it_downloads(tmp_path, monkeypatch, clap_env):
    """The model already downloaded: setup says so, installs only PyTorch and Transformers,
    and loads the model without downloading it."""
    _which(monkeypatch)
    monkeypatch.setattr(S, "has_pip", lambda: True)
    monkeypatch.setattr(S, "clap_model_cached", lambda: True)
    res = _run(tmp_path, monkeypatch, "setup", "--yes", *_LIB(tmp_path))
    out = _flat(res.output)
    assert res.exit_code == 0, res.output
    assert "the model is downloaded already" in out and "600 MB" not in out and "Downloading" not in out
    assert clap_env["downloaded"] == 0 and clap_env["loaded"] == 1 and "The CLAP model is ready." in out



def test_clap_install_from_an_index_installs_the_package(monkeypatch):
    monkeypatch.setattr(S.sys, "platform", "darwin")
    monkeypatch.setattr(S, "installed_from_url", lambda: False)
    _which(monkeypatch, uv="/bin/uv")
    tool, cmds = S.clap_install(PY)
    assert cmds == [["/bin/uv", "pip", "install", "--python", PY, f"fourier-samples[clap]=={S._version()}"]]


def test_installed_from_url_reads_direct_url(monkeypatch):
    class Dist:
        def __init__(self, text):
            self.text = text

        def read_text(self, name):
            return self.text if name == "direct_url.json" else None
    monkeypatch.setattr(S.importlib.metadata, "distribution", lambda name: Dist('{"url": "git+https://x"}'))
    assert S.installed_from_url()
    monkeypatch.setattr(S.importlib.metadata, "distribution", lambda name: Dist(None))
    assert not S.installed_from_url()



def _LIB(tmp_path):
    return ("--library", str(_lib(tmp_path)), "--device", "m8_tracker")


@pytest.fixture
def clap_env(monkeypatch):
    """The CLAP extra missing until an install runs; the download and load recorded."""
    state = {"installed": False, "ran": [], "downloaded": 0, "loaded": 0}
    monkeypatch.setattr(E, "clap_extra_missing", lambda: not state["installed"])
    monkeypatch.setattr(S, "clap_model_cached", lambda: state["downloaded"] > 0)

    def run(cmd):
        state["ran"].append(cmd)
        state["installed"] = True
        return 0
    monkeypatch.setattr(S, "_run", run)
    monkeypatch.setattr(S, "download_clap_model", lambda: state.__setitem__("downloaded", state["downloaded"] + 1))
    monkeypatch.setattr(S, "load_clap_model", lambda: state.__setitem__("loaded", state["loaded"] + 1))
    monkeypatch.setattr(S, "cpu_only_torch", lambda: False)
    monkeypatch.setattr(S, "installed_from_url", lambda: True)
    return state


def test_setup_installs_clap_and_downloads_the_model(tmp_path, monkeypatch, clap_env):
    _which(monkeypatch)
    monkeypatch.setattr(S, "has_pip", lambda: True)
    res = _run(tmp_path, monkeypatch, "setup", "--yes", *_LIB(tmp_path))
    assert res.exit_code == 0, res.output
    assert clap_env["ran"] == [[PY, "-m", "pip", "install", *S.clap_requirements()]]
    assert clap_env["downloaded"] == 1 and clap_env["loaded"] == 1
    out = _flat(res.output)
    assert "The CLAP model is ready." in out and "Next: fourier build (it can stop" in out
    nxt = out[out.index("Next: fourier build"):]
    assert nxt.index("fourier publish") < nxt.index("fourier render <device> --release v1")  # the docs' order


def test_setup_prints_the_command_when_nothing_can_install(tmp_path, monkeypatch, clap_env):
    _which(monkeypatch)
    monkeypatch.setattr(S, "has_pip", lambda: False)
    monkeypatch.setattr(S, "cpu_only_torch", lambda: True)
    res = _run(tmp_path, monkeypatch, "setup", "--yes", *_LIB(tmp_path))
    assert res.exit_code == 0, res.output
    assert clap_env["ran"] == [] and clap_env["downloaded"] == 0
    out = _flat(res.output)
    assert "Neither uv nor pip" in out and _has(out, f"uv pip install --python {PY} --torch-backend cpu")
    assert "install.sh" in out and "Check:" in out


def test_setup_says_so_when_the_install_fails(tmp_path, monkeypatch, clap_env):
    _which(monkeypatch, uv="/bin/uv")
    monkeypatch.setattr(S, "_run", lambda cmd: clap_env["ran"].append(cmd) or 1)
    res = _run(tmp_path, monkeypatch, "setup", "--yes", *_LIB(tmp_path))
    out = _flat(res.output)
    assert res.exit_code == 0 and clap_env["downloaded"] == 0
    assert _has(out, f"$ {S.shlex.join(clap_env['ran'][0])}") and "The install failed" in out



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
                                   "downloaded: `fourier setup` downloads it") in out, out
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
    """What to install is `fourier setup`'s job (or a reinstall, for a library every install
    has): no message tells a user to pip install something. setup.py builds the installer's
    own commands."""
    root = S.Path(__file__).parents[1] / "src" / "fourier"
    hits = [f"{p.relative_to(root)}:{i}" for p in root.rglob("*.py") if p.name != "setup.py"
            for i, line in enumerate(p.read_text().splitlines(), 1) if "pip install" in line]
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
    """Doctor's and setup's check lines aren't hard-wrapped: a long path stays whole in narrow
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
    monkeypatch.setattr(cc, "VENDORS", "auto")             # vendors = "auto", as setup writes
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


# --- setup --force ---------------------------------------------------------------------
def test_setup_force_saves_the_old_config_and_keeps_what_it_does_not_ask(tmp_path, monkeypatch):
    """--force rewrote fourier.toml from setup's answers alone: [output] (where the master,
    releases and device locks are), the overlay and every other key went, with no copy."""
    lib = _lib(tmp_path)
    cfg = tmp_path / "fourier.toml"
    old = (f'library = ["{tmp_path / "gone"}"]\ndevices = ["m8_tracker"]\nvendors = "first-folder"\n'
           f'overlay = "~/.config/fourier/zorbl.yaml"   # my packs\n'
           f'[output]\nmaster = "{tmp_path / "Big" / "Master"}"\npublish = "{tmp_path / "Big" / "Pub"}"\n')
    cfg.write_text(old)
    res = _run(tmp_path, monkeypatch, "setup", "--yes", "--force", "--library", str(lib),
               "--device", "digitakt_2", "--no-clap")
    out = _flat(res.output)
    assert (tmp_path / "fourier.toml.bak").read_text() == old
    assert f"Saved the old config as {tmp_path / 'fourier.toml.bak'}." in out, out
    assert "Kept from it: vendors, overlay, [output]." in out and f"Wrote {cfg}." in out, out
    doc = tomllib.loads(cfg.read_text())
    assert doc["library"] == [str(lib)] and doc["devices"] == ["digitakt_2"]
    assert doc["vendors"] == "first-folder" and doc["overlay"] == "~/.config/fourier/zorbl.yaml"
    assert doc["output"] == {"master": str(tmp_path / "Big" / "Master"),
                             "publish": str(tmp_path / "Big" / "Pub")}
    assert "# my packs" in cfg.read_text()
    # a config that doesn't read: saved, and nothing carried
    cfg.write_text("library = [\n")
    res = _run(tmp_path, monkeypatch, "setup", "--yes", "--force", "--library", str(lib),
               "--device", "digitakt_2", "--no-clap")
    out = _flat(res.output)
    assert (tmp_path / "fourier.toml.bak.2").read_text() == "library = [\n"
    assert f"Saved the old config as {tmp_path / 'fourier.toml.bak.2'}." in out, out   # never over
    assert (tmp_path / "fourier.toml.bak").read_text() == old                          # the first
    assert "doesn't read as TOML" in out and "Kept from it" not in out, out
    assert "carried over" in out.split("doesn't read as TOML")[1] and out.count("carried over") == 1
    assert tomllib.loads(cfg.read_text())["vendors"] == "auto"


def test_setup_force_help_says_what_it_keeps():
    res = CliRunner().invoke(main, ["setup", "--help"])
    out = _flat(res.output)
    assert "Replace an existing config" not in out
    assert "saved first as <name>.bak (or <name>.bak.2 and on" in out and "carries over" in out, out
    assert "what this run doesn't give" in out, out


def test_setup_refuses_a_config_in_a_demo_folder(tmp_path, monkeypatch):
    """--config naming a file in a demo folder: setup says where the file is (the shell isn't
    pointed at the demo)."""
    from fourier import demo
    folder = tmp_path / "fourier-demo"
    folder.mkdir()
    (folder / demo.MARKER).write_text("")
    target = folder / "mine.toml"
    monkeypatch.delenv("FOURIER_CONFIG", raising=False)
    res = CliRunner().invoke(main, ["--config", str(target), "setup", "--yes", "--library",
                                    str(_lib(tmp_path)), "--device", "digitakt_2", "--no-clap"])
    out = _flat(res.output)
    assert res.exit_code == 1 and f"{target} is in a demo folder ({folder})" in out, out
    assert "This shell points Fourier at the demo" not in out and not target.exists()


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


def test_setup_force_yes_keeps_the_size_it_was_not_given(tmp_path, monkeypatch):
    """`setup --force --yes` without --size wrote the default over the old size: a value
    this run doesn't give carries over."""
    lib = _lib(tmp_path)
    cfg = tmp_path / "fourier.toml"
    cfg.write_text(f'library = ["{tmp_path / "gone"}"]\ndevices = ["m8_tracker"]\nsize = "4GB"\n')
    res = _run(tmp_path, monkeypatch, "setup", "--yes", "--force", "--library", str(lib),
               "--device", "digitakt_2", "--no-clap")
    doc = tomllib.loads(cfg.read_text())
    assert doc["size"] == "4GB" and doc["library"] == [str(lib)], cfg.read_text()
    assert "Kept from it: size." in _flat(res.output), res.output
    res = _run(tmp_path, monkeypatch, "setup", "--yes", "--force", "--library", str(lib),
               "--device", "digitakt_2", "--size", "starter", "--no-clap")
    assert tomllib.loads(cfg.read_text())["size"] == "1GB", res.output


def test_setup_finds_the_new_librarys_sononym_database_first(tmp_path, monkeypatch):
    """`setup --yes --force --library NEW` kept the old library's sononym_db. The database in
    the libraries given wins; the old one carries over only when none is found there and no
    --library named new folders (an answer typed in at the question)."""
    from fourier.synthlib import write_sononym_db
    old_lib = tmp_path / "OldLib"
    old_lib.mkdir()
    write_sononym_db(old_lib / "sononym.db", old_lib, [])
    cfg = tmp_path / "fourier.toml"
    old = (f'library = ["{old_lib}"]\nsononym_db = "{old_lib / "sononym.db"}"\n'
           f'devices = ["m8_tracker"]\n')
    cfg.write_text(old)
    lib = _lib(tmp_path)                                  # holds its own sononym.db
    res = _run(tmp_path, monkeypatch, "setup", "--yes", "--force", "--library", str(lib),
               "--device", "digitakt_2", "--no-clap")
    assert tomllib.loads(cfg.read_text())["sononym_db"] == str(lib / "sononym.db"), res.output
    # the library answered at the question, none found in it: the old database carries over
    bare = tmp_path / "Bare"
    (bare / "Acme").mkdir(parents=True)
    (bare / "Acme" / "Kick.wav").write_bytes(b"")
    cfg.write_text(old)
    res = _run(tmp_path, monkeypatch, "setup", "--force", "--device", "digitakt_2", "--size",
               "full", "--no-clap", input=f"{bare}\n")
    doc = tomllib.loads(cfg.read_text())
    assert doc["library"] == [str(bare)] and doc["sononym_db"] == str(old_lib / "sononym.db"), res.output
    assert "Kept from it: sononym_db" in _flat(res.output), res.output


def test_clap_install_in_a_checkouts_uv_environment_syncs_the_lock(monkeypatch, tmp_path):
    """Run from a checkout with `uv run`, the [clap] extra comes from uv.lock: `uv sync
    --locked --inexact --extra clap`, which keeps the dev tools and installs the versions CI
    tests (a `uv pip install` there would take the newest instead)."""
    root = tmp_path / "fs"
    (root / ".venv").mkdir(parents=True)
    (root / "pyproject.toml").write_text('[project]\nname = "fourier-samples"\n')
    assert REAL_UV_PROJECT_ROOT(str(root / ".venv")) is None           # no lock: not the project's
    (root / "uv.lock").write_text("version = 1\n")
    assert REAL_UV_PROJECT_ROOT(str(root / ".venv")) == root
    assert REAL_UV_PROJECT_ROOT(str(root)) is None                        # not its .venv
    (tmp_path / "other" / ".venv").mkdir(parents=True)
    (tmp_path / "other" / "pyproject.toml").write_text('[project]\nname = "acme"\n')
    (tmp_path / "other" / "uv.lock").write_text("version = 1\n")
    assert REAL_UV_PROJECT_ROOT(str(tmp_path / "other" / ".venv")) is None   # another project
    monkeypatch.setattr(S, "uv_project_root", lambda prefix=None: root)
    monkeypatch.setattr(S, "cpu_only_torch", lambda: False)   # a Mac, or Linux with a GPU
    _which(monkeypatch, uv="/bin/uv")
    assert S.clap_install(PY) == ("uv sync", [["/bin/uv", "sync", "--project", str(root), "--locked",
                                               "--inexact", "--extra", "clap"]])
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(tmp_path / "elsewhere"))   # sync goes there
    assert S.clap_install(PY)[0] == "uv"
    monkeypatch.delenv("UV_PROJECT_ENVIRONMENT")
    monkeypatch.setattr(S, "cpu_only_torch", lambda: True)   # the lock's PyTorch is CUDA's
    assert S.clap_install(PY)[0] == "uv"
    _which(monkeypatch)                                                    # no uv: as before
    monkeypatch.setattr(S, "has_pip", lambda: True)
    assert S.clap_install(PY)[0] == "pip"
