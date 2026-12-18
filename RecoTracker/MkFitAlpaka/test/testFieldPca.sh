#!/bin/bash
# The device field and beam-line PCA against the host code they transliterate (test/fieldpca_cfg.py): serial backend,
# then CUDA when a device is present.
cfg=${LOCALTOP:-$CMSSW_BASE}/src/RecoTracker/MkFitAlpaka/test/fieldpca_cfg.py
cmsRun $cfg backend=serial_sync || { echo "FAIL: serial"; exit 1; }
if ! cudaIsEnabled; then
  echo "no CUDA device: CUDA part skipped"
  exit 0
fi
cmsRun $cfg backend=cuda_async || { echo "FAIL: CUDA"; exit 1; }
echo PASS
