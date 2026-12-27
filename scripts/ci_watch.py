#!/usr/bin/env python3
"""Retry the CI jobs GitHub dropped, and report what failed on main (.github/workflows/watch.yml).

GitHub gives up on a job after 15 minutes without a free machine, mostly a Mac. Such a job ends
cancelled with no runner and no steps, and its run ends failed. This looks at the last day's runs
of ci.yml and full.yml: a dropped job runs again, up to ATTEMPTS times, and anything else that
failed on main goes in one open "CI failing on main" issue. A job past its time limit ends its run
cancelled, as a hand-cancelled one does; only its annotation tells them apart. Standard library
and `gh` only.
"""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timedelta, timezone

WORKFLOWS = ("ci.yml", "full.yml")
ATTEMPTS = 5
LABEL = "ci-main"
ON_MAIN = ("push", "schedule", "workflow_dispatch")
BOT = ("github-actions", "app/github-actions")       # as gh names it on a comment, on an issue


def was_dropped(job: dict) -> bool:
    return job["conclusion"] == "cancelled" and not job.get("runner_id") and not job.get("steps")


def plan(run: dict, jobs: list[dict], current: bool) -> tuple[int | None, str | None]:
    """(the job to run again, what to report on main), either of them None.

    `current`: nothing newer replaced this run. Running an old one again would cancel the newer
    run of its concurrency group."""
    dropped = [j for j in jobs if was_dropped(j)] if run["conclusion"] == "failure" else []
    broken = [j["name"] for j in jobs if j["conclusion"] == "failure" or j.get("timed_out")]
    if dropped:         # `gate` fails when a job it waits on was dropped
        broken = [name for name in broken if name != "gate"]
    left = run["run_attempt"] < ATTEMPTS
    retry = dropped[0]["id"] if dropped and current and left else None
    if run["event"] not in ON_MAIN or run["head_branch"] != "main":
        return retry, None
    said = []
    if broken:
        said.append("failed: " + ", ".join(broken))
    if dropped and current and not left:
        said.append(f"no machine after {ATTEMPTS} tries: " + ", ".join(j["name"] for j in dropped))
    return retry, "; ".join(said) or None


def gh(*args: str) -> str:
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def get(path: str, **query: str) -> dict | list:
    fields = [x for k, v in query.items() for x in ("-f", f"{k}={v}")]
    return json.loads(gh("api", "-X", "GET", f"repos/{os.environ['GH_REPO']}/{path}", *fields))


def is_current(run: dict, workflow: str) -> bool:
    which = {"branch": run["head_branch"]}
    if run["event"] == "pull_request":      # the last commit of an open pull request
        owner = (run.get("head_repository") or {}).get("owner", {}).get("login")
        pulls = get("pulls", state="open", head=f"{owner}:{run['head_branch']}") if owner else []
        if not any(p["head"]["sha"] == run["head_sha"] for p in pulls):
            return False
        which = {"head_sha": run["head_sha"]}       # closed and opened again: two runs
    newest = get(f"actions/workflows/{workflow}/runs", event=run["event"], per_page="1",
                 **which)["workflow_runs"]
    return bool(newest) and newest[0]["id"] == run["id"]


def timed_out(job: dict) -> bool:
    if job["conclusion"] != "cancelled" or was_dropped(job):
        return False
    return any("exceeded the maximum execution time" in (a.get("message") or "")
               for a in get(f"check-runs/{job['id']}/annotations"))


def report(run: dict, what: str) -> None:
    """Once per run and per thing that went wrong: a retried job can fail later in the same run."""
    body = f"CI on `{run['head_sha'][:7]}` ({run['event']}) {what}\n\n{run['html_url']}"
    issues = json.loads(gh("issue", "list", "--label", LABEL, "--state", "all", "--limit", "30",
                           "--json", "number,state,author,body,comments"))
    said = [x["body"].replace("\r", "").strip() for i in issues for x in (i, *i["comments"])
            if (x.get("author") or {}).get("login") in BOT]
    if body in said:
        return
    number = next((i["number"] for i in issues if i["state"] == "OPEN"), None)
    if number:
        gh("issue", "comment", str(number), "--body", body)
    else:
        gh("label", "create", LABEL, "--color", "B60205", "--description", "CI failing on main", "--force")
        gh("issue", "create", "--title", "CI failing on main", "--label", LABEL, "--body", body)


def look_at(run: dict, workflow: str) -> None:
    jobs = get(f"actions/runs/{run['id']}/jobs", per_page="100")["jobs"]
    for job in jobs:
        job["timed_out"] = timed_out(job)
    retry, what = plan(run, jobs, is_current(run, workflow))
    print(f"{run['html_url']} attempt {run['run_attempt']}: retry {retry}, report {what}")
    if what:
        report(run, what)
    if retry:
        gh("api", "-X", "POST", f"repos/{os.environ['GH_REPO']}/actions/jobs/{retry}/rerun")


def main() -> int:
    since = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    errors = 0
    for workflow in WORKFLOWS:
        path = f"actions/workflows/{workflow}/runs"
        runs = get(path, status="failure", created=f">={since}", per_page="100")["workflow_runs"]
        runs += [r for r in get(path, status="cancelled", branch="main", created=f">={since}",
                                per_page="100")["workflow_runs"] if r["event"] in ON_MAIN]
        for run in runs:
            try:
                look_at(run, workflow)
            except subprocess.CalledProcessError as e:      # the other runs still get their turn
                errors += 1
                print(f"::error::{run['html_url']}: {(e.stderr or str(e)).strip()}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
