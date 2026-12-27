"""scripts/ci_watch.py: which CI jobs run again and which failures on main are reported."""
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
FLOWS = ROOT / ".github" / "workflows"
_spec = importlib.util.spec_from_file_location("ci_watch", ROOT / "scripts" / "ci_watch.py")
ci_watch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ci_watch)

# as GitHub's API returns them
OK = {"id": 1, "name": "package", "conclusion": "success", "runner_id": 7, "steps": [{}]}
DROPPED = {"id": 2, "name": "macos", "conclusion": "cancelled", "runner_id": 0, "steps": []}
FAILED = {"id": 3, "name": "tests", "conclusion": "failure", "runner_id": 7, "steps": [{}]}
STOPPED = {"id": 4, "name": "macos", "conclusion": "cancelled", "runner_id": 7, "steps": [{}]}
SKIPPED = {"id": 5, "name": "golden", "conclusion": "skipped", "runner_id": None, "steps": []}
GATE = {"id": 6, "name": "gate", "conclusion": "failure", "runner_id": 7, "steps": [{}]}
TIMED_OUT = {**STOPPED, "timed_out": True}


def _run(event="push", branch="main", attempt=1, conclusion="failure", id=9, sha="abcdef0123"):
    return {"id": id, "event": event, "head_branch": branch, "run_attempt": attempt, "head_sha": sha,
            "conclusion": conclusion, "html_url": f"https://example.test/runs/{id}",
            "head_repository": {"owner": {"login": "someone"}}}


PR = {"event": "pull_request", "branch": "a-change"}


@pytest.mark.parametrize("run, jobs, current, retry, reported", [
    (_run(**PR), [OK, DROPPED, SKIPPED], True, 2, None),
    (_run(**PR), [OK, DROPPED], False, None, None),             # a newer commit, or merged
    (_run(**PR, attempt=4), [DROPPED], True, 2, None),
    (_run(**PR, attempt=5), [DROPPED], True, None, None),
    (_run(**PR), [FAILED], True, None, None),                   # the pull request shows it
    (_run("pull_request"), [FAILED], True, None, None),         # a fork's branch named main
    (_run("pull_request_review"), [FAILED], True, None, None),  # nor any other event
    (_run("workflow_dispatch", "a-change"), [FAILED], True, None, None),
    (_run(), [OK, DROPPED], True, 2, None),
    (_run(), [OK, DROPPED], False, None, None),                 # main has moved on
    (_run(attempt=5), [DROPPED], True, None, "no machine after 5 tries: macos"),
    (_run(attempt=5), [DROPPED], False, None, None),
    (_run(attempt=5), [DROPPED, FAILED], True, None, "failed: tests; no machine after 5 tries: macos"),
    (_run(), [FAILED, DROPPED], True, 2, "failed: tests"),
    (_run(), [OK, FAILED, GATE], False, None, "failed: tests, gate"),
    (_run(), [{**DROPPED, "name": "tests"}, GATE], True, 2, None),      # gate fails only for want of tests
    (_run("schedule", conclusion="cancelled"), [TIMED_OUT, SKIPPED], True, None, "failed: macos"),
    (_run(conclusion="cancelled"), [STOPPED, DROPPED], True, None, None),       # cancelled by hand
])
def test_what_each_run_gets(run, jobs, current, retry, reported):
    assert ci_watch.plan(run, jobs, current) == (retry, reported)


@pytest.mark.parametrize("job", [{**DROPPED, "runner_id": 7}, {**DROPPED, "steps": [{}]},
                                 {**DROPPED, "conclusion": "skipped"}])
def test_a_job_that_had_a_machine_was_not_dropped(job):
    assert ci_watch.was_dropped(DROPPED) and not ci_watch.was_dropped(job)


class GitHub:
    """`gh`, answering from the lists a test fills in, and keeping every write."""

    def __init__(self):
        self.runs, self.jobs, self.pulls, self.issues, self.notes = [], {}, [], [], {}
        self.writes, self.refuse = [], ()

    def __call__(self, *args):
        if args[:2] == ("issue", "list"):
            assert args[args.index("--state") + 1] == "all"
            return json.dumps(self.issues)
        if args[0] != "api":
            self.writes.append(args)
            return ""
        path = args[3].removeprefix("repos/me/it/")
        if args[2] == "POST":
            if path in self.refuse:
                raise subprocess.CalledProcessError(1, "gh", stderr="HTTP 403: no rerun")
            self.writes.append(path)
            return ""
        query = dict(f.split("=", 1) for f in args[5::2])
        if path.endswith("/jobs"):
            return json.dumps({"jobs": self.jobs[int(path.split("/")[2])]})
        if path.endswith("/annotations"):
            return json.dumps([{"message": self.notes.get(int(path.split("/")[1]), "")}])
        if path == "pulls":
            return json.dumps(self.pulls if query["head"] == "someone:a-change" else [])
        keys = {"status": "conclusion", "branch": "head_branch", "event": "event", "head_sha": "head_sha"}
        found = [r for r in self.runs if path.split("/")[2] == r.get("workflow", "ci.yml")
                 and all(r[keys[k]] == v for k, v in query.items() if k in keys)]
        return json.dumps({"workflow_runs": found[:int(query["per_page"])]})


@pytest.fixture
def github(monkeypatch):
    fake = GitHub()
    monkeypatch.setattr(ci_watch, "gh", fake)
    monkeypatch.setenv("GH_REPO", "me/it")
    return fake


@pytest.mark.parametrize("newer, pulls, want", [
    ([], ["abcdef0123"], True),
    ([], ["another"], False),                                   # a newer commit
    ([], [], False),                                            # merged or closed
    ([_run(**PR, id=10)], ["abcdef0123"], False),               # closed and opened again
    ([_run(**PR, id=10, sha="another")], ["abcdef0123"], True),
])
def test_only_the_last_run_of_an_open_pull_request_is_current(github, newer, pulls, want):
    run = _run(**PR)
    github.runs, github.pulls = [*newer, run], [{"head": {"sha": s}} for s in pulls]
    assert ci_watch.is_current(run, "ci.yml") is want


@pytest.mark.parametrize("newer, want", [
    ([], True), ([_run(id=10)], False), ([_run("schedule", id=10)], True), ([_run(branch="x", id=10)], True)])
def test_only_the_newest_run_on_main_is_current(github, newer, want):
    github.runs = [*newer, _run()]
    assert ci_watch.is_current(_run(), "ci.yml") is want


def test_a_pass_reports_what_failed_and_runs_the_dropped_job_again(github):
    github.runs, github.jobs = [_run()], {9: [OK, FAILED, DROPPED]}
    assert ci_watch.main() == 0
    assert github.writes[-1] == "actions/jobs/2/rerun"
    assert github.writes[-2][:2] == ("issue", "create") and "failed: tests\n" in github.writes[-2][-1]


def test_a_timeout_ends_its_run_cancelled_and_is_reported(github):
    github.runs = [_run("schedule", conclusion="cancelled") | {"workflow": "full.yml"}]
    github.jobs = {9: [STOPPED]}
    assert ci_watch.main() == 0 and not github.writes           # cancelled by hand
    github.notes = {4: "The job has exceeded the maximum execution time of 30m0s"}
    assert ci_watch.main() == 0
    assert "failed: macos\n" in github.writes[-1][-1]


def test_one_refused_rerun_does_not_stop_the_pass(github, capsys):
    github.runs = [_run(), _run("schedule", id=8)]
    github.jobs = {9: [DROPPED], 8: [FAILED]}
    github.refuse = ("actions/jobs/2/rerun",)
    assert ci_watch.main() == 1
    assert "HTTP 403: no rerun" in capsys.readouterr().out
    assert "runs/8" in github.writes[-1][-1]


def _said(what, login="github-actions"):
    return {"author": {"login": login},
            "body": f"CI on `abcdef0` (push) {what}\r\n\r\nhttps://example.test/runs/9"}


@pytest.mark.parametrize("issues, writes", [
    ([{"state": "CLOSED", "comments": [], **_said("failed: tests", "app/github-actions")}], None),
    ([{"state": "OPEN", "comments": [_said("failed: tests")], **_said("other")}], None),
    ([{"state": "OPEN", "comments": [_said("failed: tests, macos")], **_said("other")}], "comment"),
    ([{"state": "OPEN", "comments": [_said("failed: tests", "passer-by")], **_said("other")}], "comment"),
    ([{"state": "CLOSED", "comments": [], **_said("other")}], "create"),
    ([], "create"),
])
def test_each_failure_of_a_run_is_reported_once(github, issues, writes):
    github.issues = [{"number": 4, **i} for i in issues]
    ci_watch.report(_run(), "failed: tests")
    assert [w[1] for w in github.writes if w[0] == "issue"] == ([writes] if writes else [])


def _flow(name):
    return yaml.safe_load((FLOWS / name).read_text(encoding="utf-8"))       # `on` reads as True


def test_the_watch_follows_both_workflows_from_main():
    watch = _flow("watch.yml")
    assert watch[True]["workflow_run"]["workflows"] == [_flow(w)["name"] for w in ci_watch.WORKFLOWS]
    assert watch["jobs"]["watch"]["steps"][0]["with"]["ref"] == "main"


def test_only_macos_runs_on_a_plain_night():
    full = _flow("full.yml")
    monday, nights = (s["cron"] for s in full[True]["schedule"])
    assert monday.endswith("* * 1") and nights.endswith("* * 0,2-6")
    for name, job in full["jobs"].items():
        assert (f"github.event.schedule != '{nights}'" in job["if"]) == (name != "macos"), name
    assert "github.event_name != 'push'" in full["jobs"]["macos"]["if"]


def test_a_release_waits_for_macos():
    assert "macos" in _flow("release.yml")["jobs"]["publish"]["needs"]
