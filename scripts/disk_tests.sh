#!/bin/bash
# The fast tests whose answer depends on the disk: card sync and its guards, the master swap,
# the device and home locks, the Squid stick, and what a build, the review queue and ratings
# clear or replace inside the master. CI's `macos` job runs this file, and so does whoever
# merges a change to that code, on a Mac, because the job is not a required check:
#   uv run --locked --extra dev bash scripts/disk_tests.sh
set -euo pipefail
cd "$(dirname "$0")/.."
echo "commit $(git rev-parse --short HEAD), $(git status --porcelain --untracked-files=no | wc -l | tr -d ' ') uncommitted files, $(uname -sm)"
# the tests that need a disk that folds case skip on one that doesn't: fail instead, so this
# runs them and skips the simulated cards (needs_case_sensitive_tmp, conftest.py)
python -c "import os, tempfile; d = tempfile.mkdtemp(); os.mkdir(os.path.join(d, 'Fold')); assert os.path.isdir(os.path.join(d, 'fold')), 'this disk keeps case apart: run it on a Mac'"
pytest -q -n auto -m "not slow" tests/test_safety.py tests/test_guards_cli.py \
  tests/test_ctrl_c.py tests/test_device_lock.py tests/test_home_lock.py \
  tests/test_platforms.py tests/test_squid_device.py tests/test_squid_module_sim.py \
  tests/test_cloud_only.py tests/test_build_hygiene.py tests/test_review.py tests/test_ratings.py \
  tests/test_audiocache.py tests/test_copies.py tests/test_sync_sets.py
pytest -q tests/test_taxonomy.py -k swap_in
