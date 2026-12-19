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
| `colab/prepare_model.py` | VM, by `colab exec` | Gets a model file to `/content/models` and checks its sha256: a Q8_0 pack (62.6 GB) from local disk or Drive, the one with the Thai head first, else the NVFP4 pack (46.5 GB) from local disk, Drive or Hugging Face. |
| `colab/serve.py` | VM, by `colab exec` | Installs the Basalt build that fits the GPU, stops an old server, then serves the first verified pack (Q8_0 with the Thai head, Q8_0, NVFP4) on `127.0.0.1:8000` in the foreground. |
| `colab/tunnel.sh` | Local machine | Forwards `localhost:8000` to the VM through `colab ssh --proxy-mode`. |
| `colab/build_a100.sh` | VM, by hand | Builds `basalt-a100.tar.gz` again. It takes about 10 minutes on an A100. |
| `colab/basalt-a100.tar.gz.sha256` | Local machine | The hash that `start.sh` checks. |
| `tools/thai_head.py` | Local machine or VM | Writes a copy of a pack with the Thai guard of `thai_head_factors.npz` in its output head. See [The Thai head](#the-thai-head). |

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

Then add the [Thai head](#the-thai-head) from the repo root. The tool downloads the official output head, about 1 GB, from Hugging Face. It needs about 9 GiB of RAM and 34.4 GB of free disk, and takes about 2 minutes:

```bash
uv run --with numpy --with gguf==0.19.0 python tools/thai_head.py \
  ~/models/qwen4-basalt/OpenUncensored_Qwen4-35B-A3B-Uncensored-NVFP4.basalt \
  ~/models/qwen4-basalt/OpenUncensored_Qwen4-35B-A3B-Uncensored-NVFP4-ThaiHead.basalt
echo "ec5c10856fe43231d1c688ac589e47424e21442c956b48911f1f2a857533b530  $HOME/models/qwen4-basalt/OpenUncensored_Qwen4-35B-A3B-Uncensored-NVFP4-ThaiHead.basalt" | sha256sum -c
```

`serve.sh` reads only the `-ThaiHead` file, so you can delete the first file after the check.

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

   If your Drive has the Q8_0 pack, run `DRIVE=1 ./colab/start.sh qwen` and stay at the terminal. When the GPU is free, the script waits for a browser sign-in and for Enter. See [The Q8_0 pack](#the-q8_0-pack).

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

## The Q8_0 pack

A pack with Q8_0 experts gives answers closer to the BF16 model than the NVFP4 pack, but it is slower. Measured on one A100 VM on 2026-12-18:

| Measure | NVFP4 pack | Q8_0 pack |
|---|---|---|
| File size | 46.5 GB | 62.6 GB |
| KLD to the official BF16 model, lower is better (21 conversations, Basalt's reference) | 0.1075 | 0.0771 |
| Top token the same as BF16 | 91.7% | 92.9% |
| Prose, tokens/s | 145 | 135 |
| Code, tokens/s | 280 | 240 |
| 4 requests at the same time, tokens/s in total | 348 | 276 |
| Answer after a 1M-token prompt, tokens/s | 94 | 63 |
| Load time | about 2.5 minutes | about 5.5 minutes |
| Highest RAM that Basalt reserves | 50 GiB | 71 GiB |

No Hugging Face repo has this pack. Build it on the A100 VM after `serve.py` has installed the A100 build. The GGUF is 59.4 GB, and the build takes about 8 minutes:

```bash
hf download OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF Qwen4-35B-A3B-Uncensored-Q8_0.gguf \
  --revision 81a0b3d826fcfb27cdc3a04ee91df94218a451d7 --local-dir /content/q8src
echo "5bfd1e957ebb901c1737ba6253f1fa1aa4bf1047355a06c4903d48028eb3580f  /content/q8src/Qwen4-35B-A3B-Uncensored-Q8_0.gguf" | sha256sum -c
rm -f /content/models/Qwen4-35B-A3B-OpenUncensored-Q8_0-DFlash2.basalt.sha256  # an old marker would certify the new file
cd /content/basalt-a100
.venv/bin/python tools/convert/convert.py --gguf /content/q8src/Qwen4-35B-A3B-Uncensored-Q8_0.gguf --compat-bf16 \
  --sections-from /content/models/Qwen4-35B-A3B-OpenUncensored-Calib-NVFP4-Q8Dense-DFlash2.basalt \
  --name "Qwen4-35B-A3B OpenUncensored Q8_0" \
  --out /content/models/Qwen4-35B-A3B-OpenUncensored-Q8_0-DFlash2.basalt
```

The experts and the dense weights come from the GGUF. `--sections-from` takes the drafters and the vision encoder from the NVFP4 pack. `Q8_PACKS` in `prepare_model.py` holds the size and the sha256 of the tested builds. If your build has a different hash, put your values there.

A new VM has no copy of the pack, so keep one on Google Drive. Your Drive needs 62.6 GB free. Until the upload ends, DriveFS also keeps a copy of about 58 GB on the VM disk, so delete `/content/q8src` first.

1. Close the tunnel, then stop the server. `colab drivemount` runs in the VM's kernel, and the server keeps the kernel busy.
   ```bash
   colab ssh -s qwen -- 'pkill -f "[s]erve.server"' </dev/null
   ```
2. Mount Drive in your own terminal. Sign in with the account that `colab whoami` shows, then press Enter.
   ```bash
   colab drivemount -s qwen
   ```
3. Copy the pack to `MyDrive/models/qwen4-35b-a3b-uncensored-basalt`, then start the server again.
   ```bash
   colab exec -s qwen --timeout 0 -f colab/prepare_model.py
   colab exec -s qwen --timeout 0 -f colab/serve.py
   ```

`prepare_model.py` waits while Drive uploads the pack, at about 69 MB/s, so the copy takes about 20 minutes. Stop the session only after no `/opt/google/drive/drive` process is left on the VM. On the next VM, `DRIVE=1 ./colab/start.sh qwen` gets the pack from Drive.

## Settings that both servers share

Both servers start with `--script-filter auto --temperature 0.7 --top-p 0.8`. The model puts stray Chinese or Russian words in Thai answers, with any engine, and these flags stop most of them. The [Thai head](#the-thai-head) stops most of the rest.

## The Thai head

`tools/thai_head.py` adds the Thai script guard of [centillex/Qwen4-35B-A3B-GSQ-RCO-TH-GGUF](https://huggingface.co/centillex/Qwen4-35B-A3B-GSQ-RCO-TH-GGUF) to a pack. That model changes only the output head of the official model. The change is 4 directions plus rounding noise. `tools/thai_head_factors.npz` holds the 4 directions, taken from centillex's head and the ISTA-DASLab head it was made from, both Apache-2.0. The tool adds them to the official BF16 head and rounds the sum to the pack's head format. All other bytes of the pack stay the same. The OpenUncensored head is the official head, and the uncensoring is in the weights that the tool does not change.

The tool stops when the pack's head is not the official head rounded the same way. It writes a new file and leaves the input file as it is.

On the A100 VM, after `serve.py` has installed the A100 build, make the Q8_0 pack with the Thai head. The VM needs 62.6 GB of free disk. Close the tunnel first, because the commands stop the server and use SSH:

```bash
colab upload -s qwen tools/thai_head.py /content/thai_head.py
colab upload -s qwen tools/thai_head_factors.npz /content/thai_head_factors.npz
colab ssh -s qwen -- 'pkill -f "[s]erve.server"; rm -f /content/models/Qwen4-35B-A3B-OpenUncensored-Q8_0-DFlash2-ThaiHead.basalt.sha256
  pip install -q gguf==0.19.0 && python3 /content/thai_head.py \
  /content/models/Qwen4-35B-A3B-OpenUncensored-Q8_0-DFlash2.basalt \
  /content/models/Qwen4-35B-A3B-OpenUncensored-Q8_0-DFlash2-ThaiHead.basalt' </dev/null
colab exec -s qwen --timeout 0 -f colab/prepare_model.py
colab exec -s qwen --timeout 0 -f colab/serve.py
```

`prepare_model.py` checks the new file and writes its marker. When Drive is mounted, it also keeps a copy there, so Drive needs 62.6 GB more. If your Q8_0 build has another hash, the tool prints another sha256 too. Put that value in `Q8_PACKS`: `prepare_model.py` skips a pack with an unknown hash, and `serve.py` then serves the Q8_0 pack without the head.

Measured on 2026-12-19, with `--script-filter auto` on both packs:

| Measure | RTX 5070 Ti, NVFP4: without / with the head | A100, Q8_0: without / with the head |
|---|---|---|
| Thai answers with letters of another script, of 32, thinking high | 18 / 1 | 11 / 0 |
| The same, thinking off | 12 / 2 | 12 / 0 |
| KLD to BF16, 21 conversations | 0.102 / 0.109 | 0.076 / 0.079 |
| KLD to BF16, 70 conversations in 17 languages | 0.225 / 0.246 | 0.171 / 0.193 |
| Exact tool calls from Thai requests, of 20 | 20 / 20 | 20 / 20 |
| Python functions from Thai requests that pass their tests, of 16 | 16 / 16 | 16 / 16 |
| English terms kept in Thai technical answers, of 78 | 67 / 65 | 65 / 64 |
| Prose and Thai, tokens/s | 213 and 165 / 220 and 159 | not measured |

The head costs most in Russian and Ukrainian text: on the RTX 5070 Ti, their KLD rose by 0.16 and 0.09. Translations from Thai to Russian, Japanese, Chinese and Korean, and Chinese strings asked for in Thai answers, still came out right, 12 of 12. Thai answers have about half as many English words as before.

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
- A new VM that gets the Q8_0 pack with the Thai head from Drive. The Q8_0 pack without it came from Drive to a new VM once.
- The Q8_0 pack on a G4. With `DRIVE=1`, a G4 serves it too.
- How long Colab keeps the VM when no client sends requests.
- `build_a100.sh` from start to end in its current form. Its patch steps ran on the fork's source and gave the same patch as the shipped build.
