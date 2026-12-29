#!/usr/bin/env python3
"""Which CI checks a pull request's files need (.github/workflows/ci.yml, the `changes` job).

Reads one changed path a line and prints `code=` and `disk=` lines, true or false. A path it
doesn't recognize needs both. Standard library only: it runs before anything is installed.
"""
from __future__ import annotations

import re
import sys

# nothing in these reaches the package, a build or a workflow
DOCS = re.compile(r"docs/|[^/]+\.md$|\.github/(ISSUE_TEMPLATE/|[^/]+\.md$)")
# (README.md is the package's description, so the package check reads it)
NOT_DOCS = {"README.md"}

# what the macos job's tests don't rest on: choosing and naming sounds, and the tests it doesn't
# run. Everything else counts, the code that clears or replaces files in the master included
# (curate's audio, category and parallel, review, ratings), and main runs that job after every merge
NOT_DISK = re.compile(
    r"src/fourier/(analysis|metadata)/|src/fourier/packs/curate/(?!(audio|category|parallel)\.py$)"
    r"|src/fourier/packs/(curate_config|identity|keys|library_ratings|mpc|naming|rules"
    r"|scale|tempo|vendors|why|why_log)\.py$"
    r"|src/fourier/cli/(review|why)\.py$|config/taxonomy\.yaml$"
    r"|scripts/(?!ci_changes|disk_tests)|tests/(golden|regressions|data)/"
    r"|tests/test_(?!(safety|guards_cli|ctrl_c|device_lock|home_lock|platforms|squid_device"
    r"|squid_module_sim|taxonomy|cloud_only|build_hygiene|review|ratings"
    r"|audiocache|copies|sync_sets)\.py$)\w+\.py$")


def needed(paths) -> dict[str, bool]:
    """{"code", "disk"}: whether these files need the checks of each kind. No files: all of them."""
    paths = [p.strip() for p in paths if p.strip()]
    if not paths:
        return {"code": True, "disk": True}
    code = [p for p in paths if p in NOT_DOCS or not DOCS.match(p)]
    return {"code": bool(code), "disk": any(p not in NOT_DOCS and not NOT_DISK.match(p) for p in code)}


if __name__ == "__main__":
    for name, yes in needed(sys.stdin).items():
        print(f"{name}={'true' if yes else 'false'}")
