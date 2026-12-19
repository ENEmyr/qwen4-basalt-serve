# Install Basalt and serve the model in the foreground.
# Run with: colab exec -s qwen --timeout 0 -f serve.py
# The foreground run keeps the kernel busy, so Colab keeps the VM alive.
# Ctrl-C only detaches the local CLI; the server keeps running on the VM.
import hashlib
import os
import subprocess
import time
import urllib.request

PORT = 8000
CTX = 1048576
# The first pack that prepare_model.py verified. It writes the .sha256 marker only after the hash check.
PACKS = ["Qwen4-35B-A3B-OpenUncensored-Q8_0-DFlash2-ThaiHead.basalt",
         "Qwen4-35B-A3B-OpenUncensored-Q8_0-DFlash2.basalt",
         "Qwen4-35B-A3B-OpenUncensored-Calib-NVFP4-Q8Dense-DFlash2.basalt"]
MODEL = next((p for p in (f"/content/models/{n}" for n in PACKS) if os.path.exists(p) and os.path.exists(p + ".sha256")), None)
if MODEL is None:
    raise SystemExit("no verified pack in /content/models. Run prepare_model.py first")

# An official Basalt release runs only on Blackwell (compute capability 12.x), such as the G4.
# The A100 is 8.0 and needs the build that build_a100.sh makes. start.sh uploads it.
RELEASE = "basalt-v0.7.3-linux-x64"
RELEASE_URL = f"https://github.com/jesdga95/basalt/releases/download/v0.7.3/{RELEASE}.tar.gz"
RELEASE_SHA256 = "800395a6520157e02096d9397548e8da0f492077e13b4c8fbc409659132852a3"
A100_ARCHIVE = "/content/basalt-a100.tar.gz"


def install():
    cap = float(subprocess.check_output(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]))
    if cap >= 12:
        root, archive = f"/content/{RELEASE}", f"/content/{RELEASE}.tar.gz"
        if not os.path.exists(archive):
            urllib.request.urlretrieve(RELEASE_URL, archive)
        with open(archive, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != RELEASE_SHA256:
                os.remove(archive)
                raise SystemExit(f"sha256 mismatch for {RELEASE_URL}; deleted the bad copy, run again")
    else:
        root, archive = "/content/basalt-a100", A100_ARCHIVE
        if not os.path.exists(archive):
            raise SystemExit(f"no {archive}. Run: colab upload -s qwen colab/basalt-a100.tar.gz {archive}")
    subprocess.run(["tar", "xzf", archive, "-C", "/content"], check=True)
    subprocess.run(["uv", "venv", "-q", "--allow-existing", "--python", "3.12", f"{root}/.venv"], check=True)
    subprocess.run(["uv", "pip", "install", "-q", "--python", f"{root}/.venv/bin/python",
                    "-r", f"{root}/requirements.txt"], check=True)
    return root


# A server from an earlier run holds the GPU and the port. The Python server restarts an engine that dies, so stop it first.
subprocess.run(["pkill", "-f", "serve.server"])
while subprocess.run(["pgrep", "-x", "basalt"], stdout=subprocess.DEVNULL).returncode == 0:
    time.sleep(1)
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"])

cmd = [
    f"{install()}/bin/basalt", "serve", MODEL,
    "--alias", "qwen4-35b-a3b-uncensored",
    "--kv", "int8",
    "--max-context", str(CTX),
    "--max-running", "4",  # agent clients send requests at the same time; one request can still use all of CTX
    "--ple-io", "ram",  # the n-gram table takes 20 GB of RAM, because the VM disk is slow
    "--vision", "dynamic",
    # These three stop stray Chinese words in Thai answers.
    "--script-filter", "auto", "--temperature", "0.7", "--top-p", "0.8",
    "--host", "127.0.0.1",  # reachable only through the SSH tunnel
    "--port", str(PORT),
]
print(" ".join(cmd), flush=True)
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
try:
    for line in proc.stdout:
        print(line, end="", flush=True)
finally:
    proc.terminate()
raise SystemExit(proc.wait())
