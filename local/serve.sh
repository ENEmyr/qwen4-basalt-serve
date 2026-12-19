#!/usr/bin/env bash
# Run Qwen4 with Basalt on a local Blackwell GPU, at http://localhost:8001/v1.
# The flags are set for an RTX 5070 Ti 16 GB and 64 GB of RAM.
set -euo pipefail
BASALT="$HOME/models/basalt-v0.7.3-linux-x64"
export LD_LIBRARY_PATH="$BASALT/.venv/lib/python3.12/site-packages/nvidia/cu13/lib" # CUDA 13 from pip

# Memory targets: at most 18 GB of RAM reserved (17.5 GB measured, with a 515k chat parked in RAM) and about 2 GB of VRAM free.
# --resident-budget-gib 7 keeps 7 GiB of experts in RAM. Basalt reads the experts that do not fit from the SSD.
# --kv nvfp4 is the KV format that fits 524288 tokens beside the 2 GB of free VRAM. int8 does not fit.
# The pack's Thai head (tools/thai_head.py) and the last line of options keep foreign letters out of Thai answers:
# 1 and 2 of 32 answers had them, against 18 and 12 of 32 with the filter alone (thinking high and off).
exec "$BASALT/bin/basalt" serve "$HOME/models/qwen4-basalt/OpenUncensored_Qwen4-35B-A3B-Uncensored-NVFP4-ThaiHead.basalt" \
  --alias qwen4-35b-a3b-uncensored \
  --kv nvfp4 --max-context 524288 --vision dynamic \
  --resident-budget-gib 7 --vram-reserve-mib 2048 \
  --host 127.0.0.1 --port 8001 \
  --script-filter auto --temperature 0.7 --top-p 0.8 "$@"
