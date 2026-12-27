#!/usr/bin/env python3
"""Retry the CI jobs GitHub dropped, and report what failed on main (.github/workflows/watch.yml).

GitHub gives up on a job after 15 minutes without a free machine, mostly a Mac. Such a job ends
cancelled with no runner and no steps, and its run ends failed. This looks at the last day's
failed runs of ci.yml and full.yml: a dropped job runs again, up to ATTEMPTS times, and anything
else that failed on main goes in one open "CI failing on main" issue, once per run. Standard
library and `gh` only.
"""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timedelta, timezone

WORKFLOWS = ("ci.yml", "full.yml")
ATTEMPTS = 5
LABEL = "ci-main"


def was_dropped(job: dict) -> bool:
    return job["conclusion"] == "cancelled" and not job.get("runner_id") and not job.get("steps")


def plan(run: dict, jobs: list[dict], current: bool) -> tuple[int | None, str | None]:
    """(the job to run again, what to report on main), either of them None.

    `current`: nothing newer replaced this run. Running an old one again would cancel the newer
    run of its concurrency group."""
    dropped = [j for j in jobs if was_dropped(j)]
    # a job past its time limit ends cancelled too, but it had a runner
    broken = [j["name"] for j in jobs if j["conclusion"] in ("failure", "timed_out", "cancelled")
              and not was_dropped(j)]
    left = run["run_attempt"] < ATTEMPTS
    retry = dropped[0]["id"] if dropped and current and left else None
    on_main = run["event"] != "pull_request" and run["head_branch"] == "main"
    if on_main and broken:
        return retry, "failed: " + ", ".join(broken)
    if on_main and dropped and current and not left:
        return None, f"no machine after {ATTEMPTS} tries: " + ", ".join(j["name"] for j in dropped)
    return retry, None


def gh(*args: str) -> str:
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def get(path: str, **query: str) -> dict | list:
    fields = [x for k, v in query.items() for x in ("-f", f"{k}={v}")]
    return json.loads(gh("api", "-X", "GET", f"repos/{os.environ['GH_REPO']}/{path}", *fields))


def is_current(run: dict, workflow: str) -> bool:
    if run["event"] == "pull_request":      # the open pull request's last commit
        owner = (run.get("head_repository") or {}).get("owner", {}).get("login")
        pulls = get("pulls", state="open", head=f"{owner}:{run['head_branch']}") if owner else []
        return any(p["head"]["sha"] == run["head_sha"] for p in pulls)
    newest = get(f"actions/workflows/{workflow}/runs", branch=run["head_branch"],
                 event=run["event"], per_page="1")["workflow_runs"]
    return bool(newest) and newest[0]["id"] == run["id"]


def report(run: dict, what: str) -> None:
    issues = json.loads(gh("issue", "list", "--label", LABEL, "--state", "all", "--limit", "30",
                           "--json", "number,state,body,comments"))
    said = [i["body"] for i in issues] + [c["body"] for i in issues for c in i["comments"]]
    if any(run["html_url"] in text for text in said):
        return
    body = f"CI on `{run['head_sha'][:7]}` ({run['event']}) {what}\n\n{run['html_url']}"
    number = next((i["number"] for i in issues if i["state"] == "OPEN"), None)
    if number:
        gh("issue", "comment", str(number), "--body", body)
    else:
        gh("label", "create", LABEL, "--color", "B60205", "--description", "CI failing on main", "--force")
        gh("issue", "create", "--title", "CI failing on main", "--label", LABEL, "--body", body)


def main() -> None:
    since = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    for workflow in WORKFLOWS:
        runs = get(f"actions/workflows/{workflow}/runs", status="failure", created=f">={since}",
                   per_page="100")["workflow_runs"]
        for run in runs:
            jobs = get(f"actions/runs/{run['id']}/jobs", per_page="100")["jobs"]
            retry, what = plan(run, jobs, is_current(run, workflow))
            print(f"{run['html_url']} attempt {run['run_attempt']}: retry {retry}, report {what}")
            if what:
                report(run, what)
            if retry:
                gh("api", "-X", "POST", f"repos/{os.environ['GH_REPO']}/actions/jobs/{retry}/rerun")


if __name__ == "__main__":
    main()
