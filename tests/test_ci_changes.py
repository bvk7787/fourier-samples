"""scripts/ci_changes.py: which CI checks a pull request's files need."""
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "ci_changes.py"


def _pattern():
    parts = re.findall(r'r"([^"]*)"', SCRIPT.read_text(encoding="utf-8").split("NOT_DISK = ")[1].split("def ")[0])
    return "".join(parts)


def _needed(*paths):
    out = subprocess.run([sys.executable, str(SCRIPT)], input="\n".join(paths), text=True,
                         capture_output=True, check=True).stdout
    return tuple(line.split("=")[1] == "true" for line in out.split())        # (code, disk)


@pytest.mark.parametrize("paths, want", [
    (["docs/usage.md", "CHANGELOG.md", ".github/pull_request_template.md"], (False, False)),
    (["README.md"], (True, False)),                                 # the package's description
    (["docs/usage.md", "src/fourier/packs/naming.py", "tests/test_naming.py"], (True, False)),
    (["src/fourier/packs/curate/gate.py", "tests/golden/synthetic-linux.json"], (True, False)),
    (["src/fourier/packs/naming.py", "src/fourier/card.py"], (True, True)),
    (["src/fourier/packs/curate/audio.py"], (True, True)),
    (["src/fourier/packs/curate/category.py"], (True, True)),       # these clear or replace files
    (["src/fourier/packs/curate/parallel.py"], (True, True)),       # in the master
    (["src/fourier/packs/review.py"], (True, False)), (["src/fourier/packs/ratings.py"], (True, True)),
    (["src/fourier/cli/build.py"], (True, True)), (["tests/test_safety.py"], (True, True)),
    (["tests/conftest.py"], (True, True)), (["uv.lock"], (True, True)),
    ([".github/workflows/ci.yml"], (True, True)), (["scripts/ci_changes.py"], (True, True)),
    (["scripts/disk_tests.sh"], (True, True)), (["scripts/ci_watch.py"], (True, False)),
    (["src/fourier/packs/anything_new.py"], (True, True)),          # not known: both
    ([], (True, True))])
def test_what_each_change_needs(paths, want):
    assert _needed(*paths) == want


def test_every_test_the_macos_job_runs_counts_as_disk():
    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]
    assert "bash scripts/disk_tests.sh" in [s.get("run") for s in jobs["macos"]["steps"]]
    ran = set(re.findall(r"tests/test_\w+\.py", (ROOT / "scripts/disk_tests.sh").read_text(encoding="utf-8")))
    listed = re.search(r"tests/test_\(\?!\(([^)]*)\)", _pattern()).group(1)       # NOT_DISK's own list
    assert ran == {f"tests/test_{name}.py" for name in listed.split("|")}
    assert all((ROOT / t).exists() and _needed(t) == (True, True) for t in ran)


def test_an_error_in_the_changes_job_skips_nothing():
    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]
    for name in ("golden", "tests", "acceptance", "macos", "package"):
        assert jobs[name]["needs"] == "changes" and "!cancelled()" in jobs[name]["if"], name
        assert "outputs" not in jobs[name]["if"] or "!= 'false'" in jobs[name]["if"], name
    assert set(jobs["gate"]["needs"]) == {"changes", "tests", "golden"} and "always()" in jobs["gate"]["if"]
