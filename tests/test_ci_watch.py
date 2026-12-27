"""scripts/ci_watch.py: which CI jobs run again and which failures on main are reported."""
import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("ci_watch", ROOT / "scripts" / "ci_watch.py")
ci_watch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ci_watch)

# as GitHub's API returns them
OK = {"id": 1, "name": "gate", "conclusion": "success", "runner_id": 7, "steps": [{}]}
DROPPED = {"id": 2, "name": "macos", "conclusion": "cancelled", "runner_id": 0, "steps": []}
FAILED = {"id": 3, "name": "tests", "conclusion": "failure", "runner_id": 7, "steps": [{}]}
TIMED_OUT = {"id": 4, "name": "macos", "conclusion": "cancelled", "runner_id": 7, "steps": [{}]}
SKIPPED = {"id": 5, "name": "package", "conclusion": "skipped", "runner_id": None, "steps": []}


def _run(event="push", branch="main", attempt=1):
    return {"event": event, "head_branch": branch, "run_attempt": attempt}


PR = {"event": "pull_request", "branch": "a-change"}


@pytest.mark.parametrize("run, jobs, current, retry, reported", [
    (_run(**PR), [OK, DROPPED, SKIPPED], True, 2, None),
    (_run(**PR), [OK, DROPPED], False, None, None),             # a newer commit, or merged
    (_run(**PR, attempt=5), [OK, DROPPED], True, None, None),
    (_run(**PR), [FAILED, OK], True, None, None),               # the pull request shows it
    (_run("pull_request"), [FAILED], True, None, None),         # a fork's branch named main
    (_run(), [OK, DROPPED], True, 2, None),
    (_run(), [OK, DROPPED], False, None, None),                 # main has moved on
    (_run(attempt=5), [OK, DROPPED], True, None, "no machine after 5 tries: macos"),
    (_run(), [FAILED, DROPPED], True, 2, "failed: tests"),
    (_run(), [OK, FAILED], False, None, "failed: tests"),
    (_run("schedule"), [TIMED_OUT, SKIPPED], True, None, "failed: macos"),
])
def test_what_each_run_gets(run, jobs, current, retry, reported):
    assert ci_watch.plan(run, jobs, current) == (retry, reported)


def test_one_run_is_reported_once(monkeypatch):
    run = {"html_url": "https://example.test/runs/9", "head_sha": "abcdef0123", "event": "push"}
    calls = []

    def gh(*args):
        calls.append(args[:2])
        return issues if args[:2] == ("issue", "list") else ""

    monkeypatch.setattr(ci_watch, "gh", gh)
    issues = '[{"number": 4, "state": "CLOSED", "body": "https://example.test/runs/9", "comments": []}]'
    ci_watch.report(run, "failed: tests")
    assert calls == [("issue", "list")]
    issues = '[{"number": 5, "state": "OPEN", "body": "another run", "comments": []}]'
    ci_watch.report(run, "failed: tests")
    assert calls[-1] == ("issue", "comment")
    issues = "[]"
    ci_watch.report(run, "failed: tests")
    assert calls[-1] == ("issue", "create")


def test_the_watch_follows_both_workflows_from_main():
    flows = ROOT / ".github" / "workflows"
    watch = yaml.safe_load((flows / "watch.yml").read_text(encoding="utf-8"))
    names = [yaml.safe_load((flows / w).read_text(encoding="utf-8"))["name"] for w in ci_watch.WORKFLOWS]
    assert watch[True]["workflow_run"]["workflows"] == names            # YAML reads `on` as True
    assert watch["jobs"]["watch"]["steps"][0]["with"]["ref"] == "main"
