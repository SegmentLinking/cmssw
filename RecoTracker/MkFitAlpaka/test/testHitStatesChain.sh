#!/bin/bash
# Per-hit states of the final fit: MkFitCore's on synthetic tracks, then the device fit's on every available Alpaka
# backend (a backend without a device prints a skip line and passes).
# No pipe on the comparators: under "set -e" their exit code (FAIL or a crash) is the test result.
set -e
workdir=$(mktemp -d "${TMPDIR:-/tmp}/hitstatestest.XXXXXX")
trap 'rm -rf "$workdir"' EXIT
testMkFitAlpakaHitStatesMkFitCoreRef "$workdir/mkfitcore_ref.bin" 2000 4242
for backend in SerialSync CudaAsync ROCmAsync; do
  if command -v "testMkFitAlpakaHitStates$backend" > /dev/null; then
    "testMkFitAlpakaHitStates$backend" "$workdir/mkfitcore_ref.bin"
  elif [ "$backend" = SerialSync ]; then
    echo "FAIL: testMkFitAlpakaHitStatesSerialSync not found"
    exit 1
  fi
done
