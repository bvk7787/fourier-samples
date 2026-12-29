"""Regressions: the demo, the build's model check and its spinner.

Each test reproduces a defect the code must not bring back.
"""
from pathlib import Path

import pytest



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
    from fourier.analysis.clap_features import MODEL_GET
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
        assert got == (f"The CLAP model isn't downloaded, and this build needs it ({stops}): "
                       f"{MODEL_GET}.")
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
