"""One writing run at a time per home: a second build, scan, analyze, render, sync or publish
stops at once and names the run that holds the home; read-only commands and dry runs don't
wait, and a lock left by a process that's gone is taken over."""
import json
import os
import subprocess
import sys

import pytest
from click.testing import CliRunner

from fourier import homelock
from fourier.cli import ingest as I
from fourier.cli import main
from fourier.paths import fourier_home

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")

# a real `fourier tools scan` in another process, held inside its scan until stdin closes
_CHILD = """
import sys
from fourier.cli import ingest as I
from fourier.cli import main
def held(*a, **k):
    print("scanning", flush=True)
    sys.stdin.read()
I.run_scan = held
I.require_sononym = lambda *a, **k: None
main(["tools", "scan"], standalone_mode=False)
"""


def _env() -> dict:
    """This checkout's fourier for the child, ahead of whatever it has on its path."""
    return dict(os.environ, PYTHONPATH=os.pathsep.join(
        [SRC, *filter(None, [os.environ.get("PYTHONPATH")])]))


@pytest.fixture(autouse=True)
def _sononym_there(monkeypatch):
    """The lock is what these tests are about: Sononym's check passes (test_sononym_required.py)."""
    monkeypatch.setattr(I, "require_sononym", lambda *a, **k: None)


@pytest.fixture
def other_scan():
    """A `fourier tools scan` running in another process on this home."""
    p = subprocess.Popen([sys.executable, "-c", _CHILD], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env=_env())
    try:
        line = p.stdout.readline()
        assert "scanning" in line, line + p.stdout.read()
        yield p
    finally:
        p.stdin.close()
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def _scan(monkeypatch, tmp_path):
    ran = []
    monkeypatch.setattr(I, "run_scan", lambda *a, **k: ran.append(1))
    r = CliRunner().invoke(main, ["--db", str(tmp_path / "t.db"), "tools", "scan"])
    return r, ran


def test_a_second_writer_stops_and_names_the_first(other_scan, monkeypatch, tmp_path):
    r, ran = _scan(monkeypatch, tmp_path)
    out = " ".join(r.output.split())
    assert r.exit_code == 1, r.output
    assert not ran                                    # it never started scanning
    assert "`fourier tools scan` (pid " in out and f"pid {other_scan.pid}" in out, out
    assert "started " in out and str(fourier_home()) in out
    assert "run this again once it finishes" in out


def test_a_build_stops_too(other_scan, monkeypatch, tmp_path):
    from fourier.cli import enrich as E
    monkeypatch.setattr(E, "run_analysis", lambda *a, **k: pytest.fail("analysis ran"))
    r = CliRunner().invoke(main, ["--db", str(tmp_path / "t.db"), "build", "--all",
                                  "--out", str(tmp_path / "m")])
    assert r.exit_code == 1, r.output
    assert f"fourier build stopped: `fourier tools scan` (pid {other_scan.pid}" in \
        " ".join(r.output.split())


def test_read_only_commands_run_meanwhile(other_scan, tmp_path):
    r = CliRunner().invoke(main, ["--db", str(tmp_path / "t.db"), "tools", "analyze",
                                  "--status"])
    assert "already writing" not in r.output, r.output


def test_the_lock_goes_with_its_process(monkeypatch, tmp_path):
    """Once the other run has ended (here: killed), its lock file is taken over."""
    p = subprocess.Popen([sys.executable, "-c", _CHILD], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True, env=_env())
    assert "scanning" in p.stdout.readline()
    p.kill()
    p.wait()
    assert json.loads(homelock.lock_path().read_text())["pid"] == p.pid    # left behind
    r, ran = _scan(monkeypatch, tmp_path)
    assert r.exit_code == 0 and ran, r.output
    assert homelock.holder() is None                  # and let go when the command ended


_FORKS = """
import os, sys, time
from fourier import homelock
homelock.hold("fourier build")
if os.fork() == 0:                  # a pool worker, forked while the run holds the lock
    print(os.getpid(), flush=True)  # (said once it runs: its fork handlers have run)
    time.sleep(60)
    os._exit(0)
sys.stdin.read()
"""


def test_a_worker_left_by_a_killed_run_doesnt_keep_the_lock(monkeypatch, tmp_path):
    """A run killed outright (kill -9, the OOM killer) can leave forked pool workers behind;
    they don't hold its lock, so the next run goes ahead."""
    p = subprocess.Popen([sys.executable, "-c", _FORKS], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True, env=_env())
    worker = int(p.stdout.readline())
    try:
        p.kill()
        p.wait()
        assert homelock.pid_alive(worker)
        r, ran = _scan(monkeypatch, tmp_path)
        assert r.exit_code == 0 and ran, r.output
    finally:
        os.kill(worker, 9)


def test_a_holder_thats_gone_is_named_as_gone(tmp_path):
    """When the lock's recorded process has ended (a worker it left holds the lock), the stop
    line says so and how to find the leftover."""
    gone = homelock.describe(tmp_path, {"pid": 2 ** 22 + 7, "command": "fourier build"})
    assert "has ended" in gone and "pgrep -fl fourier" in gone


def test_one_run_after_another(monkeypatch, tmp_path):
    for _ in range(2):
        r, ran = _scan(monkeypatch, tmp_path)
        assert r.exit_code == 0 and ran, r.output


def test_a_home_that_cant_lock_stops_with_one_line(monkeypatch, tmp_path):
    def fail(fd, shared=False):
        raise OSError(37, "No locks available")
    monkeypatch.setattr(homelock, "_os_lock", fail)
    with pytest.raises(homelock.NoLocks, match="No locks available.*local disk"):
        homelock.hold("fourier build", tmp_path / "home")


@pytest.mark.parametrize("args", [["sync", "m8_tracker", "{tmp}/card"],
                                  ["publish", "--from", "{tmp}/master", "--to", "{tmp}/pub"]])
def test_sync_and_publish_stop_too(other_scan, tmp_path, args):
    (tmp_path / "master").mkdir()
    r = CliRunner().invoke(main, ["--db", str(tmp_path / "t.db"),
                                  *[a.format(tmp=tmp_path) for a in args]])
    assert r.exit_code == 1, r.output
    assert f"fourier {args[0]} stopped: `fourier tools scan` (pid {other_scan.pid}" in \
        " ".join(r.output.split())
    assert not (tmp_path / "pub").exists()


def test_their_dry_runs_dont_wait(other_scan, tmp_path):
    r = CliRunner().invoke(main, ["--db", str(tmp_path / "t.db"), "sync", "m8_tracker",
                                  str(tmp_path / "card"), "--dry-run"])
    assert "already writing" not in r.output, r.output


# a real `fourier render m8_tracker` in another process, held inside its render until stdin closes
_RENDER_CHILD = """
import sys
from fourier.packs import render as R
from fourier.cli import main
def held(*a, **k):
    print("rendering", flush=True)
    sys.stdin.read()
    return {"failed": 0, "missing": 0, "out": ""}
R.render_device = held
main(["render", "m8_tracker"], standalone_mode=False)
"""


def _outputs(tmp_path, name) -> str:
    """A fourier.toml whose [output] folders are all under tmp_path/name; returns its path."""
    d = tmp_path / name
    d.mkdir()
    cfg = d / "fourier.toml"
    cfg.write_text(f'[output]\nmaster = "{d}/master"\nrenders = "{d}/renders"\n'
                   f'publish = "{d}/publish"\n')
    return str(cfg)


@pytest.fixture
def render_elsewhere(tmp_path):
    """Start a `fourier render` in another process with its own home and the config given;
    yields a function taking the config (and lock folder) that returns the process."""
    procs = []

    def start(config, lock_dir):
        (tmp_path / "homeA").mkdir(exist_ok=True)
        env = dict(_env(), FOURIER_HOME=str(tmp_path / "homeA"), FOURIER_CONFIG=config,
                   FOURIER_LOCK_DIR=lock_dir)
        p = subprocess.Popen([sys.executable, "-c", _RENDER_CHILD], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        procs.append(p)
        said = []
        while not said or ("rendering" not in said[-1] and said[-1]):
            said.append(p.stdout.readline())
        assert "rendering" in said[-1], "".join(said)
        return p
    yield start
    for p in procs:
        p.stdin.close()
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def _render_here(monkeypatch, tmp_path, config):
    """`fourier render m8_tracker` in this process, with home B and the config given."""
    from fourier.packs import render as R
    ran = []
    monkeypatch.setattr(R, "render_device",
                        lambda *a, **k: ran.append(1) or {"failed": 0, "missing": 0, "out": ""})
    (tmp_path / "homeB").mkdir(exist_ok=True)
    monkeypatch.setenv("FOURIER_HOME", str(tmp_path / "homeB"))
    monkeypatch.setenv("FOURIER_CONFIG", config)
    r = CliRunner().invoke(main, ["--db", str(tmp_path / "t.db"), "render", "m8_tracker"])
    return r, ran


def test_another_home_with_the_same_outputs_stops(render_elsewhere, monkeypatch, tmp_path):
    """Two homes, one fourier.toml: the second run would write the same master, renders and
    releases, so it stops at once and names the run (and home) that holds them."""
    config = _outputs(tmp_path, "one")
    other = render_elsewhere(config, os.environ["FOURIER_LOCK_DIR"])
    r, ran = _render_here(monkeypatch, tmp_path, config)
    out = " ".join(r.output.split())
    assert r.exit_code == 1, r.output
    assert not ran
    assert f"fourier render stopped: `fourier render` (pid {other.pid}, started " in out, out
    assert f"home {tmp_path / 'homeA'}) is already writing to {tmp_path / 'one'}" in out, out
    assert "run this again once it finishes" in out
    assert homelock.holder(tmp_path / "homeB") is None     # it let go of its own home's lock


def test_another_home_with_other_outputs_runs(render_elsewhere, monkeypatch, tmp_path):
    render_elsewhere(_outputs(tmp_path, "one"), str(tmp_path / "one" / "locks"))
    r, ran = _render_here(monkeypatch, tmp_path, _outputs(tmp_path, "two"))
    assert r.exit_code == 0, r.output
    assert ran


def test_a_given_out_folder_is_held_too(tmp_path):
    """`--out` / `--to` folders count as outputs: one spelled another way is the same folder."""
    (tmp_path / "x").mkdir()
    homelock.hold("fourier build", tmp_path / "homeA", outputs=[str(tmp_path / "x")])
    try:
        code = ("import sys; from fourier import homelock\n"
                "try:\n    homelock.hold('fourier publish', sys.argv[1], outputs=[sys.argv[2]])\n"
                "except homelock.HomeBusy as e:\n    print(e)\n")
        r = subprocess.run([sys.executable, "-c", code, str(tmp_path / "homeB"),
                            str(tmp_path / "x" / ".." / "x")], capture_output=True, text=True,
                           env=_env())
        assert "`fourier build`" in r.stdout and "the same folders" in r.stdout, r.stdout + r.stderr
    finally:
        homelock.release()


def test_the_run_locks_are_the_same_whatever_the_environment(monkeypatch, tmp_path):
    """They sat under $HOME/.cache: a run with another HOME (a cron or launchd job) took
    other locks, and an unwritable HOME stopped every run."""
    monkeypatch.delenv("FOURIER_RUNS_DIR")                   # the suite's own: see below
    monkeypatch.setattr(homelock, "RUNS_ROOT", str(tmp_path))   # /tmp, for a run
    first = homelock.output_lock_path(tmp_path / "m")
    for k in ("HOME", "XDG_CACHE_HOME", "TMPDIR"):
        monkeypatch.setenv(k, str(tmp_path / "elsewhere" / k))
    assert homelock.output_lock_path(tmp_path / "m") == first
    assert first.parent == homelock.Path(homelock.RUNS_ROOT) / f"fourier-runs-{os.getuid()}"


def test_a_runs_folder_that_isnt_yours_stops_with_one_line(monkeypatch, tmp_path):
    monkeypatch.delenv("FOURIER_RUNS_DIR")
    monkeypatch.setattr(homelock, "RUNS_ROOT", str(tmp_path))
    (tmp_path / "theirs").mkdir()
    (tmp_path / f"fourier-runs-{os.getuid()}").symlink_to(tmp_path / "theirs")
    with pytest.raises(homelock.NoLocks, match="isn't a private folder of yours.*remove it"):
        homelock.hold("fourier build", tmp_path / "home", outputs=[str(tmp_path / "m")])
    assert homelock.holder(tmp_path / "home") is None          # the home's lock let go too
    (tmp_path / f"fourier-runs-{os.getuid()}").unlink()
    (tmp_path / f"fourier-runs-{os.getuid()}").mkdir(mode=0o777)
    os.chmod(tmp_path / f"fourier-runs-{os.getuid()}", 0o777)  # others could plant links in it
    with pytest.raises(homelock.NoLocks, match="isn't a private folder"):
        homelock.hold("fourier build", tmp_path / "home", outputs=[str(tmp_path / "m")])


def test_a_new_runs_folder_is_private_and_a_planted_link_isnt_followed(monkeypatch, tmp_path):
    monkeypatch.delenv("FOURIER_RUNS_DIR")
    monkeypatch.setattr(homelock, "RUNS_ROOT", str(tmp_path))
    d = homelock.runs_dir()
    assert oct(d.stat().st_mode & 0o777) == "0o700"
    mine = tmp_path / "mine.txt"
    mine.write_text("keep")
    homelock.output_lock_path(tmp_path / "m").symlink_to(mine)
    with pytest.raises(homelock.NoLocks, match="is a link where a run lock should be"):
        homelock.hold("fourier build", tmp_path / "home", outputs=[str(tmp_path / "m")])
    assert mine.read_text() == "keep"


def test_the_busy_line_shows_the_folder_as_given(monkeypatch, tmp_path):
    """On macOS the folder is matched in any case, but the line printed it lowercased."""
    code = ("import sys; sys.platform = 'darwin'; from fourier import homelock\n"
            "homelock.hold('fourier build', sys.argv[1], outputs=[sys.argv[2]])\n"
            "print('held', flush=True); sys.stdin.read()\n")
    p = subprocess.Popen([sys.executable, "-c", code, str(tmp_path / "homeA"),
                          str(tmp_path / "mixed" / "out")], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True, env=_env())
    try:
        assert p.stdout.readline().strip() == "held"
        monkeypatch.setattr(sys, "platform", "darwin")
        given = tmp_path / "Mixed" / "Out"
        with pytest.raises(homelock.HomeBusy) as e:
            homelock.hold("fourier render", tmp_path / "homeB", outputs=[str(given)])
        assert f"is already writing to {given}." in str(e.value), str(e.value)
    finally:
        p.stdin.close()
        p.wait(timeout=30)


def test_a_build_holds_only_the_master_it_builds(monkeypatch, tmp_path):
    """A build held the configured renders and publish root too, so the synthetic golden and
    the golden harness held the user's real publish root while they built."""
    held = []

    def hold(command, home=None, outputs=(), reads=()):
        held.extend(outputs)
        raise homelock.HomeBusy(tmp_path, {})
    monkeypatch.setattr(homelock, "hold", hold)
    out = tmp_path / "work" / "out" / "FourierCurated"
    r = CliRunner().invoke(main, ["--db", str(tmp_path / "t.db"), "build", "--all", "--no-scan",
                                  "--out", str(out)])
    assert r.exit_code == 1, r.output
    assert held == [str(out)], held


def test_the_synthetic_golden_names_only_its_own_outputs(tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(SRC), "tests", "golden"))
    try:
        import synthetic_build as SB
    finally:
        sys.path.pop(0)
    from fourier import places
    cfg = SB.work_config(tmp_path)
    old = os.environ.get("FOURIER_CONFIG")
    os.environ["FOURIER_CONFIG"] = str(cfg)
    try:
        folders = [places.master_dir(), places.renders_dir(), places.publish_root()]
    finally:
        os.environ["FOURIER_CONFIG"] = old or "none"
    assert all(f.startswith(str(tmp_path / "out")) for f in folders), folders


def test_the_suites_run_locks_stay_in_its_own_places(tmp_path):
    """The tests' lock files went to the user's run-lock folder (and, before that, to the
    real ~/.cache): every test's go with the worker's places, removed when it ends."""
    import fourier_test_places
    homelock.hold("fourier build", tmp_path / "home", outputs=[str(tmp_path / "m")])
    try:
        path = homelock.output_lock_path(tmp_path / "m")
        assert path.is_file() and path.is_relative_to(fourier_test_places.root), path
        assert oct(path.parent.stat().st_mode & 0o777) == "0o700"
    finally:
        homelock.release()


_HOLD = ("import sys; from fourier import homelock\n"
         "homelock.hold(sys.argv[1], sys.argv[2], **{sys.argv[3]: [sys.argv[4]]})\n"
         "print('held', flush=True); sys.stdin.read()\n")


@pytest.fixture
def held_elsewhere(tmp_path):
    """hold(command, home, kind, folder): another process holding a place, until the test ends."""
    procs = []

    def hold(command, kind, folder):
        p = subprocess.Popen([sys.executable, "-c", _HOLD, command, str(tmp_path / "homeA"), kind,
                              str(folder)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             text=True, env=_env())
        procs.append(p)
        assert p.stdout.readline().strip() == "held"
        return p
    yield hold
    for p in procs:
        p.stdin.close()
        p.wait(timeout=30)


def test_readers_run_together_and_a_writer_waits_for_them(held_elsewhere, tmp_path):
    """A release was held exclusively, so an M8 render stopped a Digitakt render of the same
    release, and the busy line said the reader was writing to it."""
    rel = tmp_path / "releases" / "v4"
    held_elsewhere("fourier render", "reads", rel)
    try:
        homelock.hold("fourier render", tmp_path / "homeB", reads=[str(rel)])   # a second reader
    finally:
        homelock.release()
    with pytest.raises(homelock.HomeBusy) as e:
        homelock.hold("fourier build", tmp_path / "homeB", outputs=[str(rel)])
    assert "`fourier render` (pid" in str(e.value) and f"is already reading {rel}." in str(e.value)


def test_a_build_cant_swap_a_master_a_render_reads(held_elsewhere, monkeypatch, tmp_path):
    master = tmp_path / "work" / "FourierCurated"
    held_elsewhere("fourier render", "reads", master)
    r = CliRunner().invoke(main, ["--db", str(tmp_path / "t.db"), "build", "--all", "--no-scan",
                                  "--out", str(master)])
    out = " ".join(r.output.split())
    assert r.exit_code == 1 and f"is already reading {master}." in out, out


def test_a_reader_waits_for_a_writer(held_elsewhere, tmp_path):
    master = tmp_path / "FourierCurated"
    held_elsewhere("fourier build", "outputs", master)
    with pytest.raises(homelock.HomeBusy, match="is already writing to"):
        homelock.hold("fourier render", tmp_path / "homeB", reads=[str(master)])


def test_a_held_lock_file_stays_fresh_and_comes_back_if_removed(monkeypatch, tmp_path):
    """A cleanup of old /tmp files (a computer asleep over a weekend) removed a held lock file,
    and the next run took a new one at the same path while the first still ran."""
    homelock.hold("fourier build", tmp_path / "home", outputs=[str(tmp_path / "m")])
    try:
        assert homelock._FRESH and homelock._FRESH[0].daemon and homelock._FRESH[0].is_alive()
        path = homelock.output_lock_path(tmp_path / "m")
        old = path.stat().st_mtime - 4 * 86400
        os.utime(path, (old, old))
        homelock.refresh()
        assert path.stat().st_mtime > old + 3 * 86400               # touched
        path.unlink()                                                # removed all the same
        homelock.refresh()
        assert path.exists()
        code = ("import sys; from fourier import homelock\n"
                "try:\n    homelock.hold('fourier build', sys.argv[1], outputs=[sys.argv[2]])\n"
                "except homelock.HomeBusy as e:\n    print('busy', e)\n")
        r = subprocess.run([sys.executable, "-c", code, str(tmp_path / "homeB"), str(tmp_path / "m")],
                           capture_output=True, text=True, env=_env())
        assert r.stdout.startswith("busy"), r.stdout + r.stderr
    finally:
        homelock.release()


def test_a_reader_that_left_isnt_named_while_another_reads(held_elsewhere, tmp_path):
    """A reader left its record when it finished; a writer refused later named its dead pid
    and said one of its processes still held the lock."""
    rel = tmp_path / "releases" / "v4"
    still = held_elsewhere("fourier render", "reads", rel)
    code = ("import os, sys; from fourier import homelock\n"
            "homelock.hold('fourier sync', sys.argv[1], reads=[sys.argv[2]]); print(os.getpid())\n")
    gone = int(subprocess.run([sys.executable, "-c", code, str(tmp_path / "homeC"), str(rel)],
                              capture_output=True, text=True, env=_env()).stdout)
    with pytest.raises(homelock.HomeBusy) as e:
        homelock.hold("fourier build", tmp_path / "homeB", outputs=[str(rel)])
    said = str(e.value)
    assert f"pid {still.pid}" in said and f"is already reading {rel}." in said, said
    assert f"pid {gone}" not in said and "has ended" not in said, said


def test_a_lock_file_put_back_holds_the_whole_record(monkeypatch, tmp_path):
    """Put back over a file another run had made, it kept that file's tail and lost its
    start time, so the busy line said "another fourier command"."""
    homelock.hold("fourier build", tmp_path / "home", outputs=[str(tmp_path / "m")])
    try:
        path = homelock.output_lock_path(tmp_path / "m")
        path.unlink()
        path.write_text("x" * 500 + "\n")                 # another run's, longer than ours
        homelock.refresh()
        rec = json.loads(path.read_text())
        assert rec["pid"] == os.getpid() and rec["started"] and rec["command"] == "fourier build"
        code = ("import sys; from fourier import homelock\n"
                "try:\n    homelock.hold('fourier render', sys.argv[1], outputs=[sys.argv[2]])\n"
                "except homelock.HomeBusy as e:\n    print(e)\n")
        r = subprocess.run([sys.executable, "-c", code, str(tmp_path / "homeB"), str(tmp_path / "m")],
                           capture_output=True, text=True, env=_env())
        assert f"`fourier build` (pid {os.getpid()}, started " in r.stdout, r.stdout + r.stderr
    finally:
        homelock.release()
