#!/bin/bash
# The card sync's scenarios on real FAT32 and exFAT volumes (macOS only): makes a disk image of
# each with hdiutil, mounts it out of Finder's sight, runs tests/test_real_card.py with the
# stick on it, and detaches it. Nothing touches a real card. Run it from the repo before
# merging any change to sync; extra arguments go to pytest (-n 4, -k ...). CI's macos job runs
# the simulator's scenarios on APFS only, not on these.
set -u
[ "$(uname)" = Darwin ] || { echo "real_card_check.sh runs on macOS only (it needs hdiutil)"; exit 2; }
cd "$(dirname "$0")/.." || exit 2
# the checkout's locked versions through uv, unless PYTHON names another interpreter
if [ -n "${PYTHON:-}" ]; then PY=("$PYTHON"); else PY=(uv run --locked --extra dev python); fi
W=$(mktemp -d -t fourier-real-card) || exit 2
mounted=""
trap '[ -n "$mounted" ] && hdiutil detach -force -quiet "$mounted"; rm -rf "$W"' EXIT
status=0
for fs in "MS-DOS FAT32" "ExFAT"; do
  name=${fs##* }; img="$W/$name.dmg"; mnt="$W/$name"
  mkdir -p "$mnt"
  hdiutil create -quiet -size 1g -fs "$fs" -volname FTEST -layout MBRSPUD "$img" || exit 2
  hdiutil attach -quiet -nobrowse -mountpoint "$mnt" "$img" || exit 2
  mounted=$mnt
  echo "== $name ($(stat -f %T "$mnt"))"
  FOURIER_TEST_REAL_CARD="$mnt" "${PY[@]}" -m pytest -q -p no:cacheprovider tests/test_real_card.py \
    -rfEs "$@" || status=1
  hdiutil detach -quiet "$mnt" || hdiutil detach -force -quiet "$mnt"
  mounted=""
done
exit $status
