"""Regressions for `fourier why` (packs/why.py): it explains routing from the routes the build
recorded (curate.homes.compute_homes), and the modules curation imports load without it.

Each test reproduces a defect the code must not bring back.
"""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fourier.packs import why as W
from fourier.packs import why_log
from fourier.packs.curate import homes, prompts

ROOT = Path(__file__).resolve().parents[2]


def _row(i, fn, cats="[]", tags="[]", h=None):
    return SimpleNamespace(id=i, rel_path=f"Acme/Qzv/{fn}", path=f"/lib/SampleLibrary/Acme/Qzv/{fn}", filename=fn,
                           categories=cats, classes='["OneShot"]', ableton_tags=tags, harmonicity=0.2,
                           chroma_concentration=None, n_events=1, duration_s=0.4, file_hash=h or f"h{i}", bpm=None,
                           tempo_bpm=None)


# rows whose home a rule decides that why used to skip, so it named other candidates or the
# votes: (row, the home, the rule that decided, the earlier steps)
ROWS = [
    # a drum by Sononym whose only FX evidence is Live's catch-all "Sound FX": no FX (_fx_drum_leak),
    # and Live's fx family vetoes SNARES (_family_veto): no home. why said FX and SNARES voted.
    (_row(1, "Qzv Riser 3.wav", '["Perc Snares"]', '["Sound FX"]'), None, "fx_drum_leak",
     [["family", ["SNARES"]]]),
    # Sononym's stab label alone isn't STABS (the named-only rule): no home. why said STABS voted.
    (_row(2, "Qzv Hit 4.wav", '["Tone Stabs & Orch. Hits"]'), None, "stabs_named", []),
    # keys never home in SYNTH (_is_keys): no home. why said the votes decided (SYNTH).
    (_row(3, "Piano 01.wav", '["Tone Leads & MidHiKeys"]'), None, "keys", []),
    # Live's tonal "Synth Bass" vetoes Sononym's KICKS (_family_veto): SUB. why gave KICKS and SUB a vote each.
    (_row(4, "Qzv 12.wav", '["Perc Kicks"]', '["Synth Bass"]'), "SUB", "votes", [["family", ["KICKS"]]]),
    # KICKS' noise words ("low tune") veto it (_name_filter_veto): PERC. why gave KICKS and PERC a vote each.
    (_row(5, "Qzv Low Tune 3.wav", '["Perc Kicks"]', '["Conga"]'), "PERC", "votes", [["noise", ["KICKS"]]]),
    # a byte-identical copy takes its twin's home (_unify_twin_homes): the lowest id's, KICKS.
    # why said SNARES by the votes.
    (_row(6, "Kick Zorbl.wav", '["Perc Kicks"]', h="same"), "KICKS", "drum_name", []),
    (_row(7, "Qzv 7.wav", '["Perc Snares"]', h="same"), "KICKS", "twin", []),
]


def test_why_explains_the_home_the_build_gave(monkeypatch, tmp_path):
    """Guards against: why ran its own copy of compute_homes' rules, which skipped the family,
    noise, FX-leak, keys and named-stab rules, so it named homes and candidates the build never
    gave, and it ignored the twin pass. It reads the build's record now, so the two can't
    disagree."""
    monkeypatch.setattr(prompts, "embed_text", lambda t: np.ones(512, dtype="float32"))
    rows = [r[0] for r in ROWS]
    monkeypatch.setattr(homes, "fetch", lambda session, q: rows)
    monkeypatch.setattr(homes, "_with_name_tags", lambda session, got: got)
    monkeypatch.setattr(homes, "sample_select", lambda *a, **k: None)
    monkeypatch.setattr(homes, "_mirror_dups", lambda session: set())
    routes: dict = {}
    built, _support, _votes = homes.compute_homes(
        None, np.ones((len(rows), 512), "float32") / np.sqrt(512), {r.id: i for i, r in enumerate(rows)},
        log=lambda *a: None, routes=routes)
    routes = json.loads(json.dumps({str(k): v for k, v in routes.items()}))      # as written and read
    for r, home, rule, steps in ROWS:
        assert built.get(r.id) == home, r.filename
        route = why_log.route_of(routes, r.id)
        assert route[5] == steps, (r.filename, route)
        assert rule != "twin" or route[2] == 6
        w = W.explain_row(r, route, manifest={"categories": {}}, store_path=str(tmp_path / "none.json"))
        assert (w.home, w.decided) == (home, (rule, home)), (r.filename, w.matched)
        said = W.headline(w)
        assert said.startswith("Not in the master: routing gave it no home") if home is None else \
            "(home " + home + " but not in the master" in "\n".join(W.format_why(w)), said


def test_every_module_imports_first_and_curation_imports_nothing_that_imports_it_back():
    """Guards against: rules.py and metadata/resolve.py imported the curate package from inside a
    function (_NOTE_TOKEN, _resolve_tempo) while curation imports both, a cycle only the lazy
    imports kept from failing. Each module now imports first in a fresh module table, and of
    the modules curation loads only identity.py still reaches back into it (its _C(), for
    helpers that live in curate/notes.py and copies.py)."""
    child = r'''
import importlib, pkgutil, sys, fourier
mods = sorted(m.name for m in pkgutil.walk_packages(fourier.__path__, "fourier.") if not m.name.endswith("__main__"))
bad = []
for m in mods:
    for k in [k for k in sys.modules if k == "fourier" or k.startswith("fourier.")]:
        del sys.modules[k]
    try:
        importlib.import_module(m)
    except Exception as e:
        bad.append(f"{m}: {e!r}")
for k in [k for k in sys.modules if k == "fourier" or k.startswith("fourier.")]:
    del sys.modules[k]
import fourier.packs.curate
loaded = sorted(k for k in sys.modules if k.startswith("fourier.") and not k.startswith("fourier.packs.curate"))
print(len(mods)); print("\n".join(bad)); print("LOADED " + " ".join(loaded))
'''
    r = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True, cwd=ROOT,
                       env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    assert r.returncode == 0, r.stderr[-3000:]
    lines = r.stdout.strip().splitlines()
    assert int(lines[0]) > 80 and not [x for x in lines[1:-1] if x], lines[1:-1]
    back = []
    for mod in lines[-1].split()[1:]:
        f = ROOT / "src" / Path(*mod.split("."))
        src = (f.with_suffix(".py") if f.with_suffix(".py").exists() else f / "__init__.py").read_text()
        if "import curate" in src.replace("import curate_config", "") or "packs.curate import" in src \
                or "from .curate import" in src:
            back.append(mod)
    assert back == ["fourier.packs.identity"], back


@pytest.mark.parametrize("mod, name", [("fourier.packs.rules", "_NOTE_TOKEN"),
                                       ("fourier.metadata.resolve", "_resolve_tempo")])
def test_the_names_the_cycle_needed_import_at_the_top(mod, name):
    """...and the two names it was for come from leaf modules, at the top of the file."""
    src = (ROOT / "src" / Path(*mod.split("."))).with_suffix(".py").read_text()
    top = src[:src.index("\ndef ")]
    assert f"import {name}" in top or f", {name}" in top or f"{name}," in top, mod
