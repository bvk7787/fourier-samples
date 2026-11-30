"""verify checks outcomes, so it imports none of the build's logic (packs/verify/__init__.py): a
bug in a build helper would otherwise pass both the build and verify."""
import ast
from pathlib import Path

VERIFY = Path(__file__).resolve().parents[1] / "src" / "fourier" / "packs" / "verify"
FORBIDDEN = {"fourier.packs.curate", "fourier.packs.curate_config", "fourier.packs.rules",
             "fourier.packs.naming", "fourier.packs.sets", "fourier.packs.identity",
             "fourier.packs.scale", "fourier.metadata.names"}


def imports(path: Path) -> set[str]:
    """Every module a file imports, absolute (`from .. import x` names fourier.packs.x too)."""
    package = "fourier.packs.verify"
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")[: len(package.split(".")) - node.level + 1]
                base = ".".join(parts + ([node.module] if node.module else []))
            out.add(base)
            out |= {f"{base}.{a.name}" for a in node.names}
    return out


def test_verify_imports_nothing_of_the_builds_logic():
    files = sorted(VERIFY.rglob("*.py"))
    assert len(files) >= 4
    bad = {(f.name, m) for f in files for m in imports(f)
           if any(m == x or m.startswith(x + ".") for x in FORBIDDEN)}
    assert not bad, bad


def test_the_check_sees_a_forbidden_import(tmp_path):
    p = tmp_path / "x.py"
    p.write_text("from ..curate import _is_ir\nfrom .. import naming\nimport fourier.metadata.names\n")
    assert {"fourier.packs.curate", "fourier.packs.naming", "fourier.metadata.names"} <= imports(p)


CHILD = r'''
import importlib.abc, inspect, json, sys
import numpy as np, soundfile as sf
FORBIDDEN = set(json.loads(sys.argv[2]))
loads = []

class Watch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name in FORBIDDEN:
            via = any(f.filename.replace("\\", "/").endswith("fourier/packs/ratings.py") for f in inspect.stack())
            loads.append((name, via))
        return None

sys.meta_path.insert(0, Watch())
from pathlib import Path
from fourier.devices.loader import DeviceLoader
from fourier.packs.verify import verify_master, verify_render
root = Path(sys.argv[1]) / "master"
(root / "KICKS" / "k").mkdir(parents=True)
t = np.arange(4410) / 44100
sf.write(root / "KICKS" / "k" / "a.wav", (0.5 * np.sin(2 * np.pi * 60 * t) * np.exp(-9 * t)).astype("float32"), 44100)
(root / "manifest.json").write_text(json.dumps({"categories": {"KICKS": {"entries": [
    {"family": "k", "out": "k/a.wav", "src": "/lib/SampleLibrary/Acme/a.wav", "retune": 0.0}]}}}))
store = Path(sys.argv[1]) / "ratings.json"
store.write_text(json.dumps({"version": 1, "ratings": {"/lib/SampleLibrary/Acme/b.wav": {"category": "BELLS", "verdict": "keep"}}}))
verify_master(root, store_path=str(store), log=lambda *a: None)
(Path(sys.argv[1]) / "render").mkdir()
verify_render(root, Path(sys.argv[1]) / "render", DeviceLoader().load("m8_tracker"), log=lambda *a: None)
print(json.dumps(loads))
'''


def test_running_verify_loads_build_modules_only_through_the_ratings_reader(tmp_path):
    """What runs, not only what's written: a check of the master and of a render loads no build
    module but through the shared ratings reader (packs/ratings.py: retired category names,
    mirror folders), the one exemption. (A scratch render, render_and_verify, runs the
    renderer itself: that is the thing it checks.)"""
    import json
    import sys

    from childproc import run_child
    r = run_child([sys.executable, "-c", CHILD, str(tmp_path), json.dumps(sorted(FORBIDDEN))])
    assert r.returncode == 0, r.stderr[-3000:]
    loads = json.loads(r.stdout.strip().splitlines()[-1])
    assert loads, "the ratings reader loads curate_config: the watch saw nothing"
    assert all(via for _name, via in loads), loads
