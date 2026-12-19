#!/usr/bin/env python3
"""Add the Thai script guard of centillex/Qwen4-35B-A3B-GSQ-RCO-TH-GGUF to a Qwen4-35B-A3B Basalt pack.

Run: uv run --with numpy --with gguf==0.19.0 python tools/thai_head.py PACK OUT [--basalt DIR]

The guard changes only the output head. It lowers the score of foreign-script tokens (Chinese, Russian, Vietnamese and
others) while the model writes Thai. centillex's head (revision 65483043f33ee4cff1c323aeca6355aa4b2381df) minus the head
it was made from (ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF, revision 38e9fe264223145a2c0b52e77d569da0a1161e9f) is a rank-4
change plus rounding noise. thai_head_factors.npz holds that change as us [248320, 4] and v [4, 2048], with the rows
under 0.02 set to zero. Both models are Apache-2.0. This script adds us @ v to the official BF16 head and rounds the sum
to the pack's head format: `head_i8` (int8 rows) or `output.weight` Q8_0 in the `gguf` section.

The script stops when the pack's head is not the official head rounded the same way, so it changes only packs whose head
it was made for. Every other section of OUT is a byte copy of PACK. Peak RAM is about 9 GiB."""
import argparse, hashlib, json, os, struct, sys, urllib.request
import numpy as np
from gguf import GGMLQuantizationType, quants

HF = "https://huggingface.co"
# (repo, revision, file, sha256 of the lm_head.weight bytes)
OFFICIAL = ("Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8",
            "model-00032-of-00033.safetensors", "a29b3d574cd7253a4c0dee370b69f27ce6cfbed69bc537c6680423ed0e4d54e3")
FACTORS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "thai_head_factors.npz")
CHUNK = 64 << 20


def get(url, start, length):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + length - 1}"})
    with urllib.request.urlopen(req, timeout=900) as r:
        data = r.read()
    if len(data) != length:
        raise SystemExit(f"{url}: got {len(data)} bytes, asked for {length}")
    return data


def official_head():
    url = f"{HF}/{OFFICIAL[0]}/resolve/{OFFICIAL[1]}/{OFFICIAL[2]}"
    n = struct.unpack("<Q", get(url, 0, 8))[0]
    t = json.loads(get(url, 8, n))["lm_head.weight"]
    s, e = t["data_offsets"]
    raw = get(url, 8 + n + s, e - s)
    if hashlib.sha256(raw).hexdigest() != OFFICIAL[3]:
        raise SystemExit(f"{OFFICIAL[0]}@{OFFICIAL[1]}: lm_head.weight does not match the pinned sha256")
    return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(t["shape"])


def patch():
    f = np.load(FACTORS)
    us, v = f["us"], f["v"]
    # Elementwise, in a fixed order: a matmul rounds differently on each BLAS kernel, and the pinned hashes need equal bits.
    p = us[:, :1] * v[0]
    for k in range(1, len(v)):
        p += us[:, k:k + 1] * v[k]
    return p


def int8_rows(W):
    scales = (np.abs(W).max(axis=1) / 127).astype(np.float32)
    scales[scales == 0] = 1
    return np.clip(np.rint(W / scales[:, None]), -127, 127).astype(np.int8), scales


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack"); ap.add_argument("out")
    ap.add_argument("--basalt", help="a Basalt tree with tools/model_file.py (default: ~/models/basalt-v0.7.3-linux-x64 or /content/basalt-a100)")
    a = ap.parse_args()
    for d in [a.basalt] if a.basalt else [os.path.expanduser("~/models/basalt-v0.7.3-linux-x64"), "/content/basalt-a100"]:
        if os.path.exists(f"{d}/tools/model_file.py"):
            sys.path.insert(0, f"{d}/tools")
            break
    from model_file import ModelFile, ModelWriter

    m = ModelFile(a.pack)
    meta = json.loads(m.read("meta"))
    W = official_head()
    if "head_i8" in meta and "output.weight" in meta.get("tensors", {}):
        raise SystemExit("the pack has two heads, head_i8 and output.weight: this script patches only one")
    if "head_i8" in meta:
        h = meta["head_i8"]
        n, sc = h["out"] * h["in"], h["scales_offset"]
        section = bytearray(m.read("head_i8"))
        codes, scales = int8_rows(W)
        if section[:n] != codes.tobytes() or section[sc:sc + h["out"] * 4] != scales.tobytes():
            raise SystemExit("the pack's head_i8 is not the official head: this script cannot patch it")
        codes, scales = int8_rows(W + patch())
        section[:n], section[sc:sc + h["out"] * 4] = codes.tobytes(), scales.tobytes()
        head_name, new = "head_i8", bytes(section)
    else:
        t = meta.get("tensors", {}).get("output.weight")
        if not t or t["type"] != "Q8_0":
            raise SystemExit("the pack has neither head_i8 nor a Q8_0 output.weight")
        g_off, g_size = m.section("gguf")
        with open(a.pack, "rb") as f:
            f.seek(g_off + t["offset"])
            if f.read(t["bytes"]) != quants.quantize(W, GGMLQuantizationType.Q8_0).tobytes():
                raise SystemExit("the pack's output.weight is not the official head: this script cannot patch it")
        head_name, new = "gguf", quants.quantize(W + patch(), GGMLQuantizationType.Q8_0).tobytes()
        assert len(new) == t["bytes"]

        def copy(f, left):
            while left:
                b = f.read(min(CHUNK, left))
                if not b:
                    raise SystemExit(f"{a.pack}: the gguf section ends past the end of the file")
                left -= len(b)
                yield b

        def gguf_chunks():
            with open(a.pack, "rb") as f:
                f.seek(g_off)
                yield from copy(f, t["offset"])
                yield new
                f.seek(g_off + t["offset"] + len(new))
                yield from copy(f, g_size - t["offset"] - len(new))
    del W

    w = ModelWriter(a.out, exclusive=True)
    for name in m.names():
        if name != head_name:
            w.add_file(name, a.pack, *m.section(name))
        elif name == "head_i8":
            w.add_bytes(name, new)
        else:
            w.add_chunks(name, gguf_chunks())
    w.close()

    m2 = ModelFile(a.out)
    changed = [n for n in m.names() if m.sections[n][1:] != m2.sections[n][1:]]  # (size, digest); offsets can move
    bad = [n for n in m2.names() if not m2.verify(n)]
    if changed != [head_name] or bad:
        raise SystemExit(f"check failed: changed sections {changed}, bad hashes {bad}")
    with open(a.out, "rb") as f:
        print(f"{a.out}: {head_name} patched, the other sections unchanged, sha256 {hashlib.file_digest(f, 'sha256').hexdigest()}")


if __name__ == "__main__":
    main()
