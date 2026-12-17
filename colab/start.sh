#!/usr/bin/env bash
# Wait for a free GPU (40 GB or more), then get the model and run the server.
# Compute units start to run the moment a GPU is free, so stop this loop if you no longer need it.
set -euo pipefail
cd "$(dirname "$0")"
SESSION="${1:-qwen}"

# Get and check the A100 build before a GPU starts to cost units.
[[ -f basalt-a100.tar.gz ]] || gh release download -p basalt-a100.tar.gz
sha256sum --quiet -c basalt-a100.tar.gz.sha256

get_gpu() {
  local gpu out
  for gpu in A100 G4; do
    if out=$(colab new -s "$SESSION" --gpu "$gpu" 2>&1); then
      echo "$out"
      return 0
    fi
    echo "$(date +%T) $gpu: $out" >&2
    [[ $out == *"HTTP 503"* ]] || exit 1 # only a full GPU pool is worth a retry
  done
  return 1
}

until get_gpu; do sleep 60; done
colab upload -s "$SESSION" basalt-a100.tar.gz /content/basalt-a100.tar.gz # serve.py uses it only on an A100
# DRIVE=1 mounts Google Drive, so prepare_model.py can take the Q8_0 pack from it.
# The mount waits for a browser sign-in and for Enter here. When it fails, prepare_model.py uses the NVFP4 pack.
if [[ ${DRIVE:-} == 1 ]]; then
  colab drivemount -s "$SESSION" || echo "Drive not mounted" >&2
fi
colab exec -s "$SESSION" --timeout 0 -f prepare_model.py
colab exec -s "$SESSION" --timeout 0 -f serve.py
