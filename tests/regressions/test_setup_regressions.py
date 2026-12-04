"""Regressions: setup, the demo, the build's model check and its spinner.

Each test reproduces a defect the code must not bring back.
"""
import tomllib
from pathlib import Path

import pytest

from fourier.cli import setup as S


# ---------------------------------------------------------------------------
# setup --force kept nothing of the config it replaced
# ---------------------------------------------------------------------------
OLD = '''# Fourier config, written by fourier setup on 2026-01-01.
# fourier config show prints what it resolves to; fourier doctor checks it.
library = [
  "/Volumes/Acme/Samples",   # the big drive
  "/Users/qzv/More",
]
"devices" = ["m8_tracker"]
vendors = "first-folder"   # mine
tempo = [120, 140]
size = "4GB"
# my own note
[output]
master = "/Volumes/Big/Master"
publish = "/Volumes/Big/Pub"

[advanced]
BUDGETS = {KICKS = 3}
'''


def test_a_replaced_config_keeps_what_setup_does_not_ask_about():
    """`setup --force` rewrote fourier.toml from its answers alone: [output] (the master,
    the releases and the device locks' folder) and the overlay went with no copy kept."""
    kept, names = S.kept_part(OLD)
    assert names == ["vendors", "tempo", "[output]", "[advanced]"]
    doc = tomllib.loads(kept)
    assert doc == {"vendors": "first-folder", "tempo": [120, 140],
                   "output": {"master": "/Volumes/Big/Master", "publish": "/Volumes/Big/Pub"},
                   "advanced": {"BUDGETS": {"KICKS": 3}}}
    assert "# my own note" in kept and "# mine" in kept           # comments stay
    assert "written by fourier setup" not in kept                  # setup's header is its own
    new = S.config_text(["/new"], ["digitakt_2"], vendors=False) + f"\n{S.KEPT_NOTE}\n{kept}\n"
    assert tomllib.loads(new)["library"] == ["/new"] and tomllib.loads(new)["vendors"] == "first-folder"
    # a second replacement keeps the same, once
    again, _ = S.kept_part(new)
    assert again.count("[output]") == 1 and S.KEPT_NOTE not in again


def test_a_value_setup_was_not_given_is_kept():
    """`setup --force --yes` without --size wrote the default over the old size."""
    kept, names = S.kept_part(OLD, keep={"size"})
    assert tomllib.loads(kept)["size"] == "4GB" and "size" in names
    assert "library" not in tomllib.loads(kept) and "devices" not in names


def test_a_config_that_does_not_parse_is_not_carried():
    with pytest.raises(tomllib.TOMLDecodeError):
        S.kept_part('library = [\n')


# ---------------------------------------------------------------------------
# the demo's config was found as ./fourier.toml
# ---------------------------------------------------------------------------
def test_a_demo_folder_is_not_a_config_folder(tmp_path, monkeypatch):
    """Inside ~/fourier-demo without demo.env, `./fourier.toml` was the demo's config while
    $FOURIER_HOME was the real home: a build wrote the demo's library into the real home."""
    from fourier import demo, layers
    root = tmp_path / "fourier-demo"
    root.mkdir()
    where = demo.layout(root)
    assert where["config"].name != "fourier.toml"
    where["config"].write_text(demo.config_text(where))
    (root / demo.MARKER).write_text("")
    monkeypatch.delenv("FOURIER_CONFIG", raising=False)
    monkeypatch.chdir(root)
    assert layers.find_config() is None
    assert "fourier.toml" in demo.CONTENTS            # an older demo's config: a rerun removes it


def test_an_older_demos_config_is_not_read_either(tmp_path, monkeypatch):
    """An older demo wrote fourier.toml: after an upgrade, a command run in its folder still
    read it as ./fourier.toml. It's passed over, with a note, and setup writes your own."""
    from fourier import demo, layers
    root = tmp_path / "fourier-demo"
    root.mkdir()
    (root / demo.MARKER).write_text("")
    (root / "fourier.toml").write_text('library = ["/demo/library"]\n')
    monkeypatch.delenv("FOURIER_CONFIG", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.chdir(root)
    assert layers.find_config() is None
    assert "is an older demo's config, so it isn't read here" in layers.demo_config_note()
    other = tmp_path / "project"
    other.mkdir()
    (other / "fourier.toml").write_text("")
    monkeypatch.chdir(other)
    assert layers.find_config() == other / "fourier.toml" and layers.demo_config_note() is None


def test_an_earlier_backup_is_never_overwritten(tmp_path):
    cfg = tmp_path / "zorbl.toml"
    cfg.write_text("")
    assert S.backup_path(cfg).name == "zorbl.toml.bak"
    (tmp_path / "zorbl.toml.bak").write_text("first")
    assert S.backup_path(cfg).name == "zorbl.toml.bak.2"
    (tmp_path / "zorbl.toml.bak.2").write_text("second")
    assert S.backup_path(cfg).name == "zorbl.toml.bak.3"


def test_fourier_demo_is_ignored_by_git():
    lines = (Path(__file__).resolve().parents[2] / ".gitignore").read_text().splitlines()
    assert "fourier-demo/" in lines


# ---------------------------------------------------------------------------
# a build downloaded the CLAP model; without it, it stops only where it can't run at all
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("missing, texts, embedded, scanning, stops", [
    (False, 9, False, True, None),                         # the model is there
    (True, 0, True, True, None),                           # new samples alone: it goes on
    (True, 0, False, False, None),                         # --no-scan: no analysis to run
    (True, 0, False, True, "the library isn't analyzed yet"),
    (True, 3, True, True, "3 text prompts to encode"),
    (True, 1, True, False, "1 text prompt to encode"),
])
def test_a_build_stops_without_the_model_only_when_it_cannot_run(monkeypatch, missing, texts,
                                                                 embedded, scanning, stops):
    """A build without the model stopped for samples it could never embed (a file that
    failed to load, a cloud-only placeholder). It stops only with no embeddings at all or
    prompts to encode; doctor FAILs the same cases (model_need)."""
    from fourier.cli import enrich as E
    from fourier.db import session as DS
    from fourier.packs.curate import prompts
    monkeypatch.setattr(E, "clap_model_missing", lambda: missing)
    monkeypatch.setattr(prompts, "uncached_prompts", lambda: ["p"] * texts)
    monkeypatch.setattr(DS, "peek", lambda sql: 1 if embedded else None)
    got = E.model_stop(scanning)
    if stops is None:
        assert got is None
    else:
        assert got == (f"The CLAP model isn't downloaded, and this build needs it ({stops}): run "
                       f"`fourier setup`, which downloads it (about 600 MB, once).")
        assert E.model_need(scanning) == stops


# ---------------------------------------------------------------------------
# the spinner said "0 of N categories" all through verify
# ---------------------------------------------------------------------------
def test_the_spinner_says_finishing_once_the_categories_are_built():
    """The progress files the spinner counts are removed before verify runs: the count went
    back to 0 and the spinner said "0 of 19 categories" until the build ended."""
    from fourier.cli.quiet import Quiet
    q = Quiet()
    assert q.spun.what(0, 19) == "0 of 19 categories"
    assert q.spun.what(0, 19, {"done": 32, "total": 600}).startswith("CLAP text prompts, 32 of 600")
    assert q.spun.what(7, 19) == "7 of 19 categories"
    q.finishing()                                   # the build: every category is built
    assert q.spun.what(0, 19) == "checking and finishing"
    q = Quiet()
    assert q.spun.what(19, 19) == "checking and finishing"
    assert q.spun.what(0, 19) == "checking and finishing"        # the count is gone: still
    assert Quiet().spun.what(0, 1) == "checking and finishing"
    # a one-category build still shows the prompts being encoded first
    q = Quiet()
    assert q.spun.what(0, 1, {"done": 3, "total": 40}).startswith("CLAP text prompts, 3 of 40")
    assert q.spun.what(0, 1) == "checking and finishing"
