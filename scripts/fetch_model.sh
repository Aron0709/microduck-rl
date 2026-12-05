#!/usr/bin/env bash
# Fetch Pollen Robotics' Microduck robot description (MJCF + meshes) at a pinned commit.
# The model is NOT redistributed in this repository:
#   - code and MJCF (.xml) files: Apache License 2.0
#   - STL meshes: CC BY-NC-SA 4.0 (non-commercial, share-alike), Copyright Pollen Robotics
# See third_party/microduck_rl/LICENSE and LICENSE-MODELS.md after fetching.
set -euo pipefail

REPO_URL="https://github.com/pollen-robotics/microduck_rl"
COMMIT="29fe1f1a50ba2f05f196c3979da8b42622413d21"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${MICRODUCK_DIR:-$ROOT/third_party/microduck_rl}"

if [ -d "$DEST/.git" ] && [ "$(git -C "$DEST" rev-parse HEAD)" = "$COMMIT" ]; then
  echo "microduck_rl already at $COMMIT in $DEST"
  exit 0
fi

rm -rf "$DEST"
mkdir -p "$DEST"
git -C "$DEST" init -q
git -C "$DEST" remote add origin "$REPO_URL"
git -C "$DEST" fetch -q --depth 1 origin "$COMMIT"
git -C "$DEST" checkout -q FETCH_HEAD
echo "fetched microduck_rl $COMMIT into $DEST"
