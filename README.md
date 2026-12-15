# qwen4-basalt-serve

Scripts that serve `OpenUncensored/Qwen4-35B-A3B-Uncensored` with the [Basalt](https://github.com/jesdga95/basalt) engine, on a local GPU or on a Colab GPU. The server answers the OpenAI and Anthropic APIs.

| Where | GPU | Engine build | Context | Endpoint | Start |
|---|---|---|---|---|---|
| Local | RTX 5070 Ti 16 GB | Basalt 0.7.3, official | 524288 | `http://localhost:8001/v1` | `./local/serve.sh` |
| Colab | A100 40 GB | Basalt-Ampere 0.7.2, built for the A100 | 1048576 | `http://localhost:8000/v1`, through the tunnel | `./colab/start.sh qwen` |
| Colab | G4 96 GB | Basalt 0.7.3, official | 1048576 | the same | the same |

Official Basalt runs only on NVIDIA Blackwell cards. `colab/build_a100.sh` compiles the [Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere) fork for the A100 with an 8-line patch. The build is an asset of this repo's latest release.

| File | Runs on | Does |
|---|---|---|
| `local/serve.sh` | Local machine | Runs Basalt on a local Blackwell GPU. Its flags are set for an RTX 5070 Ti 16 GB. No Colab. |
| `colab/start.sh` | Local machine | Gets the A100 build and checks its hash. Asks for an A100, then a G4, until one is free. Then uploads the build and runs `prepare_model.py` and `serve.py` on the VM. |
| `colab/prepare_model.py` | VM, by `colab exec` | Gets the model file (46.5 GB) to `/content/models` from local disk, Drive or Hugging Face, and checks its sha256. |
| `colab/serve.py` | VM, by `colab exec` | Installs the Basalt build that fits the GPU, stops an old server, then serves on `127.0.0.1:8000` in the foreground. |
| `colab/tunnel.sh` | Local machine | Forwards `localhost:8000` to the VM through `colab ssh --proxy-mode`. |
| `colab/build_a100.sh` | VM, by hand | Builds `basalt-a100.tar.gz` again. It takes about 10 minutes on an A100. |
| `colab/basalt-a100.tar.gz.sha256` | Local machine | The hash that `start.sh` checks. |

```mermaid
flowchart LR
  A[start.sh, terminal 1: wait for A100 or G4] --> C[prepare_model.py]
  C --> D[serve.py]
  D --> E[tunnel.sh, terminal 2]
  E --> F[API client or curl on localhost:8000/v1]
  F --> G[colab stop]
```

## Install for a local run

`local/serve.sh` expects Basalt in `~/models/basalt-v0.7.3-linux-x64` and the model in `~/models/qwen4-basalt`. It needs `gh`, `uv` and `hf` (the Hugging Face CLI).

```bash
cd ~/models
gh release download v0.7.3 -R jesdga95/basalt -p basalt-v0.7.3-linux-x64.tar.gz
echo "800395a6520157e02096d9397548e8da0f492077e13b4c8fbc409659132852a3  basalt-v0.7.3-linux-x64.tar.gz" | sha256sum -c
tar xzf basalt-v0.7.3-linux-x64.tar.gz
cd basalt-v0.7.3-linux-x64
uv venv -q --python 3.12 .venv
uv pip install -q --python .venv/bin/python -r requirements.txt nvidia-cublas==13.11.0.59 nvidia-cuda-runtime==13.5.76
hf download geoffsym/OpenUncensored_Qwen4-35B-A3B-Uncensored-basalt OpenUncensored_Qwen4-35B-A3B-Uncensored-NVFP4.basalt \
  --revision e0f6a50acbec19a729fda6b23aa62726a79693c5 --local-dir ~/models/qwen4-basalt
echo "ec1fc2e08c70c121be1e1eb425a25e789d1f25fdaabe05a9c07e7c612567e0f6  $HOME/models/qwen4-basalt/OpenUncensored_Qwen4-35B-A3B-Uncensored-NVFP4.basalt" | sha256sum -c
```

The release has no CUDA runtime. The two `nvidia-*` packages supply `libcudart.so.13` and cuBLAS, and `serve.sh` adds them to `LD_LIBRARY_PATH`.

## Run it locally

```bash
./local/serve.sh
```

In any OpenAI client, set `base_url="http://localhost:8001/v1"` and the model `qwen4-35b-a3b-uncensored`.

`serve.sh` reserves at most 18 GB of RAM and leaves about 2 GB of VRAM free. A process list shows more RAM than that, because it counts the pages of the model file that Linux keeps in its cache. Linux gives those pages back when another program needs them.

| To get | Change in `local/serve.sh` |
|---|---|
| Less RAM | Lower `--resident-budget-gib`. Answers get slower, because more experts come from the SSD. |
| More free VRAM | Raise `--vram-reserve-mib`, and lower `--max-context` if a long prompt fails with `exceeds the context the KV pool has room for`. |

## Run it on Colab

You need the `colab` CLI with a signed-in account, and `gh`, signed in. Run all commands from the repo root.

1. **Get a GPU and start the server (terminal 1).**
   ```bash
   ./colab/start.sh qwen
   ```
   The script tries again only when Colab returns `503`, which means that no GPU is free. Compute units start to run the moment a GPU is free, also when you are away. Press Ctrl-C to stop the wait.

   Wait for the log line `weights  loaded`. It comes about 13 minutes after the GPU is free. The server runs on the VM and stays up after the log view closes.

2. **Open the tunnel (terminal 2, keep it open).**
   ```bash
   ./colab/tunnel.sh qwen
   ```

3. **Use it.** With curl:
   ```bash
   curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
     "model": "qwen4-35b-a3b-uncensored",
     "messages": [{"role": "user", "content": "Say hello in one sentence."}],
     "reasoning_effort": "off"
   }'
   ```
   In any OpenAI client, set `base_url="http://localhost:8000/v1"` and use any value for `api_key`.

4. **Change a setting (optional).** Edit `colab/serve.py`, then run only the server step. It stops the old server first.
   ```bash
   colab exec -s qwen --timeout 0 -f colab/serve.py
   ```
   Always pass `--timeout 0` to `colab exec` here. With the default timeout, a long step fails with no output.

5. **Stop the session when you finish.** An idle GPU session still uses compute units.
   ```bash
   colab stop -s qwen
   ```
   Do not use `colab stop --all`. It stops every session on the account, also the sessions that do not run this server.

**Keep a copy on Google Drive (optional).** Stop the server, run `colab drivemount -s qwen` in your own terminal (it waits for a browser sign-in and for Enter), then run `colab exec -s qwen --timeout 0 -f colab/prepare_model.py`. The copy goes to `MyDrive/models/qwen4-35b-a3b-uncensored-basalt`. Drive unmounts before the upload ends, so stop the session only after no `/opt/google/drive/drive` process is left on the VM.

## Settings that both servers share

Both servers start with `--script-filter auto --temperature 0.7 --top-p 0.8`. The model puts stray Chinese or Russian words in Thai answers, with any engine, and these flags stop most of them.

## Measured on 2026-12-15

Speeds in tokens/s. Each long prompt hid one code, and the model returned it every time.

| Test | A100, Basalt | RTX 5070 Ti, Basalt |
|---|---|---|
| Prose | 143 | 157 |
| Code | 281 | 178 |
| Read a prompt of about 90k | 8042 | 15562 |
| Longest prompt that passed | 1000056 in 147 s | 515056 in 44 s |

The A100 answers 4 requests at the same time, at 333 tokens/s in total.

## If something fails

| Symptom | Do this |
|---|---|
| `colab new` returns 400 | No quota for that GPU. Remove it from the list in `colab/start.sh`. |
| `start.sh` stops at `sha256sum` | The A100 build does not match `basalt-a100.tar.gz.sha256`. Delete `colab/basalt-a100.tar.gz` and run again. |
| `the main card must be sm_120` | Official Basalt started on a card that is not Blackwell. Use the A100 build. |
| `download failed, next try in` | Hugging Face limits the VM (`429`). The script tries 5 times. |
| Stop the server, but keep the VM | `colab ssh -s qwen -- 'pkill -f "[s]erve.server"' </dev/null`. If you kill only `basalt`, the server starts it again. |
| Server output is gone, or the kernel is stuck | `colab restart-kernel -s qwen`, then run step 4 again. |
| `tunnel.sh` or `colab ssh` returns 429 | The runtime takes one SSH connection at a time, and the open tunnel uses it. Close the tunnel first. |
| `colab exec` says session not found | Colab took back the VM. Run `colab sessions`, then start again from step 1. |

## Not tested

- The server on a G4. The install step ran on an A100 VM, and the official build then refused the A100, as expected.
- The Drive copy of the model file.
- How long Colab keeps the VM when no client sends requests.
- `build_a100.sh` from start to end in its current form. Its patch steps ran on the fork's source and gave the same patch as the shipped build.
