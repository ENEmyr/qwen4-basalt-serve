# Put a verified model file on the VM's local disk, and keep a copy on Google Drive.
# Run with: colab exec -s qwen --timeout 0 -f prepare_model.py
# It takes a Q8_0 pack from local disk or Drive, the one with the Thai head first. With no Q8_0 pack,
# it takes the NVFP4 pack from local disk, Drive or Hugging Face.
import hashlib
import json
import os
import shutil
import time
import urllib.request

# OpenUncensored/Qwen4-35B-A3B-Uncensored in Basalt's format. This file runs on the A100 and on Blackwell cards.
# Packs with an hc_fp8 section need FP8 instructions that the A100 does not have.
REPO = "sandpies/Qwen4-35B-A3B-OpenUncensored-Calib-NVFP4-Basalt"
REVISION = "97e566ab167c1be88b283f49664120a2bf679214"
FILES = ["Qwen4-35B-A3B-OpenUncensored-Calib-NVFP4-Q8Dense-DFlash2.basalt"]
# Q8_0 experts, converted from the GGUF as README.md says, then the same pack after tools/thai_head.py.
# No Hugging Face repo has these files. The first one found is used.
Q8_PACKS = [("Qwen4-35B-A3B-OpenUncensored-Q8_0-DFlash2-ThaiHead.basalt", 62587133204,
             "7cb324d430329ad4cbbf69da569cb0d03af8308875e567c1eff3f2284e84ead8"),
            ("Qwen4-35B-A3B-OpenUncensored-Q8_0-DFlash2.basalt", 62587133204,
             "773d3a6cf51adca4a8f39e11be65b06632117a68ddb1a8f3274e76cc49afcdce")]
LOCAL_DIR = "/content/models"
DRIVE_DIR = "/content/drive/MyDrive/models/qwen4-35b-a3b-uncensored-basalt"


def expected_hashes():
    url = f"https://huggingface.co/api/models/{REPO}/tree/{REVISION}"
    with urllib.request.urlopen(url, timeout=60) as r:
        tree = json.load(r)
    return {x["path"]: (x["size"], x["lfs"]["oid"]) for x in tree if x["path"] in FILES}


def is_verified(path, size, oid):
    # The marker holds the hash, so a later run skips re-hashing the big model.
    marker = path + ".sha256"
    if not os.path.exists(path) or os.path.getsize(path) != size:
        return False
    if os.path.exists(marker) and open(marker).read().strip() == oid:
        return True
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != oid:
            return False
    with open(marker, "w") as f:
        f.write(oid)
    return True


def download(name):
    from huggingface_hub import hf_hub_download
    for wait in (30, 60, 120, 240, None):  # Hugging Face answers 429 to a VM that downloads a lot
        try:
            return hf_hub_download(REPO, name, revision=REVISION, local_dir=LOCAL_DIR)
        except Exception as e:
            if wait is None:
                raise
            print(f"download failed, next try in {wait} s: {str(e)[-200:]}", flush=True)
            time.sleep(wait)


# Put a verified copy of name on local disk and on Drive. Return False when no source has it.
def get(name, size, oid, drive_mounted, on_hf):
    local = os.path.join(LOCAL_DIR, name)
    drive_path = os.path.join(DRIVE_DIR, name)
    on_drive = drive_mounted and os.path.exists(drive_path) and os.path.getsize(drive_path) == size
    if is_verified(local, size, oid):
        print(f"[local ok] {name}")
    elif not (on_drive or on_hf):
        return False
    else:
        free, need = shutil.disk_usage(LOCAL_DIR).free, size * 1.05
        if free < need:
            raise SystemExit(f"local disk has {free / 1e9:.0f} GB free, need {need / 1e9:.0f} GB")
        if os.path.exists(local + ".sha256"):
            os.remove(local + ".sha256")  # it certifies the old file, not the new copy
        if on_drive:
            print(f"[copy from Drive] {name}")
            shutil.copyfile(drive_path, local)
        else:
            print(f"[download from HF] {name}")
            download(name)
        if not is_verified(local, size, oid):
            os.remove(local)
            if not on_drive:
                raise SystemExit(f"sha256 mismatch for {name}; deleted the bad download, run again")
            if not on_hf:  # the Drive copy can be the only one, so it stays
                raise SystemExit(f"sha256 mismatch for {name}: the Drive copy is bad. Replace {drive_path}")
            os.remove(drive_path)  # else every run copies the same bad file again
            raise SystemExit(f"sha256 mismatch for {name}; deleted the bad Drive copy, run again")
        print(f"[verified] {name}")

    if drive_mounted and not on_drive:
        print(f"[save to Drive] {name}")
        os.makedirs(DRIVE_DIR, exist_ok=True)
        shutil.copyfile(local, drive_path + ".part")
        os.replace(drive_path + ".part", drive_path)
    return True


def main():
    os.makedirs(LOCAL_DIR, exist_ok=True)
    drive_mounted = os.path.isdir("/content/drive/MyDrive")

    if not any(get(*pack, drive_mounted, on_hf=False) for pack in Q8_PACKS):
        print(f"[no Q8_0 pack on local disk{' or Drive' if drive_mounted else ', Drive not mounted'}] use the NVFP4 pack")
        want = expected_hashes()
        assert set(want) == set(FILES), f"missing in repo: {set(FILES) - set(want)}"
        for name, (size, oid) in want.items():
            get(name, size, oid, drive_mounted, on_hf=True)

    if drive_mounted:
        from google.colab import drive
        drive.flush_and_unmount()  # waits for the Drive upload, and serve.py needs no Drive access
        print("Drive flushed and unmounted")
    print("model ready in", LOCAL_DIR)


if __name__ == "__main__":
    main()
