# qwen4-basalt-serve

This repo serves Qwen4-35B-A3B-Uncensored with the Basalt engine. `local/` runs the server on a local machine. `colab/` runs it on a Colab GPU VM. README.md has the run steps and the error table for people. This file does not repeat them. Each folder has its own CLAUDE.md for the facts that apply only there.

## Before you change something

- Git ignores `adr/` and `.claude/`, so they exist only on the machine that wrote them. If `adr/` exists, read the records that touch your change: they say why each server flag has its value, and which measurements back it. If `.claude/skills/` holds a skill for the machine that runs this repo, load it before you start a server or change a flag.
- Record a new decision, with its measurements, as a new record in `adr/`. Follow `adr/CLAUDE.md` if it exists. A CLAUDE.md holds only facts that stay true: no dates, no measurements, no decisions. No tracked file names one person's tools or says whose limits a value holds: put those facts in the untracked skill. The hardware that a script was tested on may stay in tracked files as the tested setup.
- Both servers use the same alias and sampling flags: `--alias qwen4-35b-a3b-uncensored --script-filter auto --temperature 0.7 --top-p 0.8`. When you change them in one server, change them in the other. A shared flag file does not work, because `colab exec -f` sends one file to the VM.
- A client that stores the model's context window must match `--max-context`. When you change `--max-context`, change it in the client config too.

## Verify

Run these from the repo root after every change to a script:

```bash
shellcheck local/*.sh colab/*.sh
python3 -m py_compile colab/*.py tools/*.py
```

They do not start a server. A change to a server flag also needs a real run. The CLAUDE.md of each folder says what to measure.

## Basalt

- An official Basalt release starts only when the main GPU is a Blackwell card (sm_120). Any other card stops it with `the main card must be sm_120`.
- A `.basalt` pack with an `hc_fp8` section needs FP8 instructions. An A100 (sm_80) has none, so it cannot run such a pack.
- `basalt serve` starts a Python server (`serve.server`), and that server starts the `basalt` engine again when the engine stops. To stop Basalt, kill the Python server: `pkill -f "[s]erve.server"`. The brackets stop `pkill -f` from matching the shell that runs it.
- The `--kv` format sets how many tokens of context fit in the VRAM that the weights leave free. `nvfp4` needs the least memory for each token, `int8` more, and `fp16` the most.
- `--script-filter auto` samples a token again when its script is in neither the system prompt nor the last user message. The model puts stray Chinese and Russian words in Thai answers with any engine, so keep the filter on.
- `local/serve.sh` serves, and `colab/serve.py` serves first, a pack that `tools/thai_head.py` wrote. Its output head lowers the score of other scripts in Thai text. The filter catches what the head lets through, so keep both.
