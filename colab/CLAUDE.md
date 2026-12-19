# colab/

These scripts get a Colab GPU and run the server on it. `start.sh` and `tunnel.sh` run on the local machine. `prepare_model.py`, `serve.py` and `build_a100.sh` run on the VM. README.md has the run steps and the Colab error table.

## Rules for the VM scripts

- `colab exec -f FILE` sends one file and runs it in the VM's Python kernel. The file cannot import a file beside it, so each VM script keeps its own helpers. Do not move shared code into a module.
- `serve.py` must run in the foreground. The busy kernel keeps Colab from taking the VM back. Ctrl-C stops only the local CLI, and the server keeps running.
- Do not replace `LD_LIBRARY_PATH` on the VM. The NVIDIA driver library is in a folder on that path, and Basalt cannot load it without that folder. Add to the path instead.
- The server listens on `127.0.0.1` only. `tunnel.sh` is the only way in. Keep it so: the VM has no other access control.
- When `serve.py` stops an old server, the port stays busy until the old `basalt` process ends. `serve.py` waits for that process before it starts the new one.
- `serve.py` serves the first pack in its `PACKS` list that has a `.sha256` marker beside it. `prepare_model.py` writes the marker only after the hash check, so a half-copied file is never served. When you add a pack, add it to both scripts.
- `prepare_model.py` gets a Q8_0 pack only from local disk or Drive (`on_hf=False`), and takes the first pack in `Q8_PACKS` that it finds. When a copy of one fails the hash check, the script deletes only the local copy. The Drive copy stays, because it can be the only one.

## Colab CLI

- Give `colab ssh -s NAME -- 'command'` a `< /dev/null`. Without it, the command waits for input.
- `colab drivemount` runs in the VM's kernel, so it waits while `serve.py` keeps the kernel busy. Before you mount Drive, stop the server process with `pkill -f "[s]erve.server"`. Do not stop the session. The mount also waits for a browser sign-in and for Enter on a terminal, so the user runs it, not an agent's shell.
- `start.sh` asks for GPUs in a loop, and a session spends compute units from the moment it gets a GPU until `colab stop -s NAME`, also when it is idle. Ask the user before you run `start.sh` or `colab new`.

## The A100 build

- `basalt-a100.tar.gz` is the Basalt-Ampere fork, built for sm_80 by `build_a100.sh`. Git ignores the file. It is an asset of this repo's latest GitHub release, and `start.sh` downloads it when it is missing.
- `basalt-a100.tar.gz.sha256` holds its hash. `start.sh` checks the hash before it asks for a GPU, so a bad file costs no compute units. After a new build, write the new hash and upload the file to the release. The usage lines at the top of `build_a100.sh` give the commands.
- The patch in `build_a100.sh` changes the `BASALT_CUDA_CC >= 86` checks to 80, and adds 80 to the architectures that `cmake/target_arch.cmake` accepts. Before you move to a newer fork commit, run the patch steps on that commit and compare the diff with `a100.patch` in the current archive.
- `serve.py` picks the build from the GPU's compute capability: 12 or more gets the official release, and anything lower gets the A100 build.
- Basalt's kernels use `cp.async` and bf16 `mma.sync`, which need compute capability 8.0 or newer. No Basalt build runs on a T4 (7.5).
- The fork builds for one compute capability at a time. Its `cmake/target_arch.cmake` accepts 8.6, 8.9, 12.0 and 12.1 with no patch, so an L4 (8.9) needs its own build, not the A100 build.
