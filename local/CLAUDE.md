# local/

`serve.sh` runs the server on the local machine at `http://127.0.0.1:8001/v1`. It reads Basalt and the model pack from `~/models`. README.md has the install steps.

## Memory targets of serve.sh

The flags in `serve.sh` hold two targets:

- Basalt reserves 18 GB of RAM or less.
- About 2 GB of VRAM stays free for other programs.

After each change to a flag, run the server and send a prompt of about 500k tokens. Then start a new chat, so that Basalt moves the long chat to RAM. Check both targets during the long prompt and after the new chat.

## Facts

- Reserved RAM is `RssAnon + RssShmem` in `/proc/<pid>/status` of the `basalt` process. Do not use RSS. RSS also counts `RssFile`: the pages of the model pack in the page cache, which Linux takes back when another program needs memory.
- `--resident-budget-gib` sets how much RAM holds experts. Basalt reads the other experts from the SSD, so a lower value saves RAM and makes answers slower.
- `--vram-reserve-mib` keeps that much VRAM free. Basalt sizes the KV pool from the VRAM that is left. If a long prompt fails with `exceeds the context the KV pool has room for`, lower `--max-context` or use a smaller `--kv` format.
- When a new chat starts, Basalt moves the KV of the last chat to RAM. `--conversation-cache-slots 0` does not stop this.
- The Basalt release has no CUDA runtime. `serve.sh` sets `LD_LIBRARY_PATH` to the CUDA 13 libraries that pip put in the release's `.venv`. When the NVIDIA driver library is in the linker cache (`ldconfig -p | grep libcuda`), Basalt finds it without that variable, so replacing the variable is safe. On the Colab VM it is not.
