"""The command surface: every command by name, what `fourier --help` lists and in which
sections, the removed names staying gone, and the commands that stand for several steps
(build, verify, render, publish, tools analyze, tools scan)."""
import json

import click
import pytest
from click.testing import CliRunner

from fourier.cli import _app, main
from fourier.cli import build as B
from fourier.cli import enrich as E
from fourier.cli import ingest as I
from fourier.cli import releases as R

TOP = {"demo", "doctor", "build", "trial", "render", "sync", "sets", "publish", "releases", "open", "why", "verify",
       "diff", "config", "devices", "review", "tools"}
SUBGROUPS = {
    "sets": {"list", "check", "freeze", "update", "export"},
    "tools": {"scan", "analyze", "audit", "db-stats", "squid-check"},
    "config": {"show", "edit", "explain"},
    "devices": {"list", "show"},
    "review": {"rate", "import", "ratings", "score", "queue", "misfiles", "unpin", "hold", "log"},
}
REMOVED = ("setup", "init", "plan", "scan", "analyze", "pack", "import", "enrich", "db", "library",
           "categories", "play", "search")


def _walk(cmd, path="fourier"):
    yield path, cmd
    if isinstance(cmd, click.Group):
        for name, sub in cmd.commands.items():
            yield from _walk(sub, f"{path} {name}")


def test_every_command_by_name():
    assert set(main.commands) == TOP
    groups = {n for n, c in main.commands.items() if isinstance(c, click.Group)}
    assert groups == set(SUBGROUPS)
    for name, subs in SUBGROUPS.items():
        assert set(main.commands[name].commands) == subs, name
        assert not any(isinstance(c, click.Group) for c in main.commands[name].commands.values())
    assert [p for p, c in _walk(main) if c.hidden] == []           # no hidden aliases


def test_help_lists_the_commands_in_sections():
    out = CliRunner().invoke(main, ["--help"], terminal_width=100).output
    titles = [t for t, _names in _app.SECTIONS]
    assert titles == ["Get started", "Build and load", "Releases", "Look inside", "Settings",
                      "Listen and rate", "Advanced"]
    at = [out.index(f"\n{t}:\n") for t in titles]
    assert at == sorted(at) and "Commands:" not in out and "Other:" not in out
    for (title, names), start, end in zip(_app.SECTIONS, at, at[1:] + [len(out)]):
        block = out[start:end]
        assert [ln.split()[0] for ln in block.strip().splitlines()[1:] if ln.strip()] == list(names), title
    assert {n for _t, names in _app.SECTIONS for n in names} == TOP
    # one column for every section
    cols = {ln.index(ln.split()[1]) for ln in out.split("Get started:")[1].splitlines()
            if ln.startswith("  ") and len(ln.split()) > 1}
    assert len(cols) == 1


@pytest.mark.parametrize("name", REMOVED)
def test_the_removed_names_are_gone(tmp_path, name):
    r = CliRunner().invoke(main, ["--db", str(tmp_path / "t.db"), name, "--help"])
    assert r.exit_code == 2 and "No such command" in r.output


def test_every_command_has_a_whole_line_in_the_help():
    """Each help listing shows a command's short help: a whole sentence, not one click cut
    at an abbreviation's period ("(e.g.") or at its width ("...")."""
    for path, cmd in _walk(main):
        if path == "fourier":
            continue
        line = cmd.get_short_help_str(limit=200)
        assert line.endswith(".") and "..." not in line and not line.endswith("e.g."), (path, line)
        assert "..." not in cmd.get_short_help_str(limit=80), path


def test_version():
    from importlib.metadata import version
    r = CliRunner().invoke(main, ["--version"])
    assert r.exit_code == 0 and r.output.strip() == f"fourier (Fourier Samples) {version('fourier-samples')}"


def test_help_examples_keep_their_lines():
    r = CliRunner().invoke(main, ["render", "--help"], terminal_width=80)
    assert "\n    fourier render m8_tracker --check" in r.output


def _record(monkeypatch, module, name, result=None):
    """Replace module.name with a function that records its arguments."""
    calls = []

    def fake(*a, **kw):
        calls.append((a, kw))
        return result
    monkeypatch.setattr(module, name, fake)
    return calls


def test_verify_quick_reads_only_the_records(monkeypatch, tmp_path):
    ver = _record(monkeypatch, B, "_run_verify", result=True)
    monkeypatch.setattr(B, "_need_master", lambda d: None)
    db = ["--db", str(tmp_path / "t.db")]
    CliRunner().invoke(main, [*db, "verify", "--quick", "--no-db"], catch_exceptions=False)
    CliRunner().invoke(main, [*db, "verify", "--render", "m8_tracker", "--detail"], catch_exceptions=False)
    assert ver[0][1]["quick"] and not ver[0][1]["use_db"] and ver[0][0][1] == ()
    assert ver[1][0][1] == ("m8_tracker",) and ver[1][1]["detail"] and not ver[1][1]["quick"]


@pytest.mark.acceptance("A16")
def test_render_check_dry_run_and_release(monkeypatch, tmp_path):
    from fourier.packs import render as PR
    chk = _record(monkeypatch, R, "_check_paths")
    ren = _record(monkeypatch, PR, "render_device", result={})
    plan = _record(monkeypatch, PR, "device_plan", result={"safe": False})
    monkeypatch.setattr(R, "need_master", lambda d: d or str(tmp_path / "master"))
    db = ["--db", str(tmp_path / "t.db")]
    CliRunner().invoke(main, [*db, "render", "m8_tracker", "--check"], catch_exceptions=False)
    r = CliRunner().invoke(main, [*db, "render", "m8_tracker", "--dry-run"], catch_exceptions=False)
    assert r.exit_code == 1                       # a path on the device would lose its audio
    CliRunner().invoke(main, [*db, "render", "m8_tracker", "--release", "v1"], catch_exceptions=False)
    assert chk[0][0][0] == "m8_tracker" and len(chk) == 1
    assert plan[0][0][1].device_id == "m8_tracker" and len(plan) == 1
    assert ren[0][1]["release"] == "v1" and len(ren) == 1


@pytest.mark.acceptance("A14", "A16")
def test_no_option_gets_around_a_release():
    """A release is never overwritten or published unverified, and rendering one always locks
    its paths: no option of publish or render skips any of that."""
    opts = {name: {o for p in main.commands[name].params for o in p.opts} for name in ("publish", "render")}
    assert not opts["publish"] & {"--force", "--no-verify", "--as-version"}
    assert "--no-lock" not in opts["render"]


def _master(root):
    root.mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps({"fourier_manifest": 2, "categories": {}}))
    return root


def test_publish_dry_run_previews_against_the_latest_release(monkeypatch, tmp_path):
    from fourier.packs import releases as PRel
    master = _master(tmp_path / "master")
    pub = tmp_path / "pub"
    args = ["--db", str(tmp_path / "t.db"), "publish", "--from", str(master), "--to", str(pub),
            "--dry-run"]
    monkeypatch.setattr(R, "_run_verify", lambda *a, **k: True)
    plan = _record(monkeypatch, PRel, "plan", result={"safe": True})
    r = CliRunner().invoke(main, args)
    assert r.exit_code == 0 and "No release yet" in r.output and plan == [], r.output
    (pub / "releases" / "v3").mkdir(parents=True)
    r = CliRunner().invoke(main, args)
    assert r.exit_code == 0 and plan[0][0] == ("v3", str(master)), r.output
    plan.clear()
    monkeypatch.setattr(PRel, "plan", lambda base, m, log, root: plan.append(base) or {"safe": False})
    r = CliRunner().invoke(main, args + ["--base", "v2"])
    assert r.exit_code == 0 and plan == ["v2"], r.output        # moves and removals are a plan
    monkeypatch.setattr(PRel, "plan", lambda base, m, log, root: None)     # no such release
    assert CliRunner().invoke(main, args + ["--base", "v9"]).exit_code == 1
    assert not (pub / "releases" / "v4").exists()


def test_tools_analyze_runs_the_steps_in_order(monkeypatch, tmp_path):
    ran = []
    for step in E.ANALYZE_STEPS:
        monkeypatch.setattr(E.steps.commands[step], "callback",
                            lambda _s=step, **kw: ran.append((_s, kw)))
    db = ["--db", str(tmp_path / "t.db")]
    CliRunner().invoke(main, [*db, "tools", "analyze", "--workers", "8"], catch_exceptions=False)
    assert [s for s, _ in ran] == list(E.ANALYZE_STEPS)
    kw = dict(ran)
    assert kw["librosa"]["workers"] == 8 and kw["clap"]["build_index_flag"] is True
    assert "workers" not in kw["derived"]
    ran.clear()
    CliRunner().invoke(main, [*db, "tools", "analyze", "--only", "own", "--only", "derived"],
                       catch_exceptions=False)
    assert [s for s, _ in ran] == ["derived", "own"]


def test_tools_scan_with_a_library_named_by_name_only(monkeypatch, tmp_path):
    from fourier import places
    from fourier.ingest import ableton_tags
    from fourier.synthlib import write_sononym_db
    sdb = write_sononym_db(tmp_path / "sononym.db", tmp_path, [])
    cfg = tmp_path / "fourier.toml"
    cfg.write_text(f'library = ["SampleLibrary"]\nsononym_db = "{sdb}"\n')
    monkeypatch.setenv("FOURIER_CONFIG", str(cfg))
    monkeypatch.delenv("FOURIER_LIBRARY", raising=False)
    places.reset()
    monkeypatch.setattr(ableton_tags, "latest_live_db", lambda: None)
    son = _record(monkeypatch, I, "_sononym_sync")
    r = CliRunner().invoke(main, ["--db", str(tmp_path / "t.db"), "tools", "scan"])
    places.reset()
    assert r.exit_code == 0 and son, r.output


def test_build_refuses_without_a_library(monkeypatch, tmp_path):
    # without `library` the build would read packs from the database's paths and verify from
    # the master's absolute paths, and every pack rule would disagree
    from fourier import places
    monkeypatch.delenv("FOURIER_LIBRARY", raising=False)
    monkeypatch.setenv("FOURIER_CONFIG", "none")
    places.reset()
    try:
        r = CliRunner().invoke(main, ["build", "KICKS", "--out", str(tmp_path / "m")])
    finally:
        places.reset()
    assert r.exit_code == 2, r.output
    assert "No sample folder set up yet" in r.output


@pytest.fixture
def stages(monkeypatch, tmp_path):
    """A build's scan and analysis recorded instead of run; the CLAP model there."""
    from fourier import places
    lib = tmp_path / "Samples"
    (lib / "Acme").mkdir(parents=True)          # a build stops on an empty library folder
    from fourier.synthlib import write_sononym_db
    write_sononym_db(lib / "sononym.db", lib, [])
    monkeypatch.setenv("FOURIER_LIBRARY", str(lib))
    places.reset()
    ran = []
    monkeypatch.setattr(I, "run_scan", lambda *a, **k: ran.append("scan"))
    monkeypatch.setattr(E, "run_analysis", lambda *a, **k: ran.append("analyze"))
    monkeypatch.setattr(E, "clap_extra_missing", lambda: False)
    monkeypatch.setattr(E, "clap_model_missing", lambda: False)            # and its model
    yield ran
    places.reset()


def _build(tmp_path, *args):
    return CliRunner().invoke(main, ["--db", str(tmp_path / "t.db"), "build", *args,
                                     "--out", str(tmp_path / "m")])


@pytest.mark.parametrize("args", [["--all"], ["KICKS"]])
def test_build_scans_and_analyzes_first(stages, tmp_path, args):
    r = _build(tmp_path, *args)
    assert stages == ["scan", "analyze"], r.output
    out = " ".join(r.output.split())
    assert "1/4 Scan the library" in out and "2/4 Analyze what's new" in out and "3/4 Build" in out


@pytest.mark.parametrize("args", [["--all"], ["KICKS"]])
def test_build_no_scan_builds_the_database_as_it_is(stages, tmp_path, args):
    r = _build(tmp_path, *args, "--no-scan")
    assert stages == [] and "1/2  Build" in r.output, r.output


def test_build_dry_run_reads_only(stages, tmp_path):
    r = _build(tmp_path, "--all", "--dry-run")
    assert r.exit_code == 0 and stages == [], r.output
    assert not (tmp_path / "t.db").exists() and not (tmp_path / "m").exists()


def test_build_without_the_clap_model_stops_before_scanning(stages, monkeypatch, tmp_path):
    monkeypatch.setattr(E, "clap_extra_missing", lambda: True)
    r = _build(tmp_path, "--all")
    assert r.exit_code == 1 and stages == [], r.output
    assert '`uv tool install "fourier-samples[clap]"` installs it' in " ".join(r.output.split())


def test_build_counts_what_it_analyzes(stages, monkeypatch, tmp_path):
    from fourier.cli import doctor as S
    monkeypatch.setattr(S, "pending_analysis", lambda session=None: {"derived": 1200, "librosa": 1200,
                                                                      "clap": 1200})
    r = _build(tmp_path, "--all")
    assert "1,200 new samples to analyze." in " ".join(r.output.split()), r.output


def _options(cmd) -> set:
    return {o for p in cmd.params for o in (*getattr(p, "opts", ()), *getattr(p, "secondary_opts", ()))}


def test_the_docs_name_only_commands_and_options_that_exist():
    """usage.md's command table, and every `fourier <command> --option` the docs and the help
    texts show, name commands, subcommands, `open` places and options the CLI has: a removed
    one (`open report`) goes from the docs with it. The CHANGELOG and design history keep
    theirs."""
    import re
    from pathlib import Path

    from fourier.cli.opener import PLACES
    root = Path(__file__).resolve().parents[1]
    tree = {tuple(p.split()[1:]): c for p, c in _walk(main)}
    rows = [ln for ln in (root / "docs" / "usage.md").read_text().splitlines()
            if re.match(r"\|[^|]*\| `[a-z-]+` \|", ln)]
    assert {re.search(r"\| `([a-z-]+)` \|", ln).group(1) for ln in rows} == TOP
    for ln in rows:
        name, text = re.search(r"\| `([a-z-]+)` \|(.*)\|", ln).groups()
        cmd = main.commands[name]
        for token in re.findall(r"`([^`]+)`", text):
            word = token.split()[0]
            if word.startswith("-"):
                assert word in _options(cmd), (name, token)
            elif word.islower() and isinstance(cmd, click.Group):
                assert word in cmd.commands, (name, token)
            elif word.islower() and name == "open":
                assert word in PLACES, (name, token)
        if name == "open":
            assert "`config`" in text
    files = [*root.glob("*.md"), *(root / "docs").glob("*.md"), *(root / "skills").rglob("*.md"),
             *(root / "src" / "fourier").rglob("*.py")]
    for f in files:
        if f.name in ("CHANGELOG.md", "design-history.md"):
            continue
        for m in re.finditer(r"\bfourier((?: +[a-z][\w-]*)+)((?: +(?:-[\w-]+|[\w<>\"./*-]+))*)",
                             f.read_text()):
            path = ()
            for w in m.group(1).split():
                if path + (w,) not in tree:
                    break
                path += (w,)
            if not path:
                continue
            for flag in re.findall(r"(?<!\S)(--?[a-z][\w-]*)", m.group(1) + m.group(2)):
                assert flag in _options(tree[path]) | _options(main) | {"--help"}, (f.name, m.group(0))
