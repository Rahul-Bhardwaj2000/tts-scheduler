#!/usr/bin/env bash
# Apply the buffer-aware scheduling patch to a pristine llama.cpp checkout at
# the pinned commit, then rebuild llama-server.
#
# The change is: one new header (server-buffer-aware.h, copied in) plus a
# 92-line diff to tools/server/server-context.cpp (hooks only). Review the
# diff; the policy itself lives in the header and is unit-tested in ../tests.
set -euo pipefail
cd "$(dirname "$0")/.."

PIN=7b923e60af99239b876f33c192b736623ab573cf   # v1.2.0
LLAMA=third_party/llama.cpp

test -d "$LLAMA" || { echo "clone llama.cpp v1.2.0 into $LLAMA first"; exit 1; }
cd "$LLAMA"
test "$(git rev-parse HEAD)" = "$PIN" || { echo "checkout is not at pinned $PIN"; exit 1; }

cp ../../patches/server-buffer-aware.h tools/server/server-buffer-aware.h
git apply --check ../../patches/buffer-aware-scheduling.diff
git apply ../../patches/buffer-aware-scheduling.diff
echo "patch applied; rebuilding llama-server"
cmake --build build --target llama-server -j3
