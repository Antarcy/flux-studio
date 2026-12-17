"""Trellis Studio — model manifest + resumable downloader.

Shared by server.py (API-driven downloads with live progress) and runnable
standalone for a first-time setup:

    C:\\Users\\louis\\ComfyUI\\venv\\Scripts\\python.exe trellis_setup.py

Downloads the TRELLIS.2 model files (Comfy-Org/TRELLIS.2 on Hugging Face)
into the existing ComfyUI install's model folders, plus the optional BiRefNet
background-removal model. Files are written as <name>.part and renamed on
completion; interrupted downloads resume with HTTP Range requests.
"""
from __future__ import annotations

import os
import sys
import time
import urllib.request
from pathlib import Path

COMFY_ROOT = Path(r"C:\Users\louis\ComfyUI")
MODELS_DIR = COMFY_ROOT / "models"

# key, HF repo, path inside repo, destination folder, required?, human label
MANIFEST: list[dict] = [
    {"key": "flow",        "repo": "Comfy-Org/TRELLIS.2",
     "path": "diffusion_models/trellis_2_int8_convrot.safetensors",
     "dest": MODELS_DIR / "diffusion_models", "required": True,
     "label": "TRELLIS.2 flow model (int8)"},
    {"key": "shape_vae",   "repo": "Comfy-Org/TRELLIS.2",
     "path": "vae/trellis_2_shape_vae_bf16.safetensors",
     "dest": MODELS_DIR / "vae", "required": True,
     "label": "TRELLIS.2 shape VAE"},
    {"key": "texture_vae", "repo": "Comfy-Org/TRELLIS.2",
     "path": "vae/trellis_2_texture_vae_bf16.safetensors",
     "dest": MODELS_DIR / "vae", "required": True,
     "label": "TRELLIS.2 texture VAE"},
    {"key": "clip_vision", "repo": "Comfy-Org/TRELLIS.2",
     "path": "clip_vision/dino_v3_vit_l.safetensors",
     "dest": MODELS_DIR / "clip_vision", "required": True,
     "label": "DINOv3 ViT-L image encoder"},
    {"key": "birefnet",    "repo": "Comfy-Org/BiRefNet",
     "path": "background_removal/birefnet.safetensors",
     "dest": MODELS_DIR / "background_removal", "required": False,
     "label": "BiRefNet background removal (optional)"},
]

# expected sizes in bytes (from the HF repos, 2026-12) — used for progress
# totals and a sanity check after download.
EXPECTED_BYTES = {
    "flow": 5_253_048_192,
    "shape_vae": 1_095_844_024,
    "texture_vae": 948_461_364,
    "clip_vision": 1_212_559_776,
    "birefnet": 444_473_596,
}

USER_AGENT = "flux-studio/1.0"
CHUNK = 1024 * 1024          # 1 MiB read chunks
RETRIES = 4
RETRY_WAIT_S = 5.0


def model_status() -> dict:
    """Presence + size of every manifest file (no network)."""
    out = {}
    for m in MANIFEST:
        p = m["dest"] / Path(m["path"]).name
        size = p.stat().st_size if p.is_file() else 0
        out[m["key"]] = {
            "file": str(p),
            "name": p.name,
            "present": size >= EXPECTED_BYTES.get(m["key"], 0) and size > 0,
            "bytes": size,
            "expected": EXPECTED_BYTES.get(m["key"]),
            "required": m["required"],
            "label": m["label"],
        }
    out["all_required"] = all(out[m["key"]]["present"]
                              for m in MANIFEST if m["required"])
    return out


def _resolve_url(repo: str, path: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/main/{path}"


def download_file(key: str, progress=None, cancel=None) -> tuple[bool, str]:
    """Download one manifest file with resume + retry.

    progress(done_bytes, total_bytes) is called periodically; cancel() may
    return True to abort. Returns (ok, message).
    """
    m = next((x for x in MANIFEST if x["key"] == key), None)
    if m is None:
        return False, f"unknown model key {key!r}"
    dest_dir = m["dest"]
    dest_dir.mkdir(parents=True, exist_ok=True)
    final = dest_dir / Path(m["path"]).name
    part = final.with_suffix(final.suffix + ".part")

    total = EXPECTED_BYTES.get(key) or 0
    for attempt in range(1, RETRIES + 1):
        if cancel is not None and cancel():
            return False, "cancelled"
        start = part.stat().st_size if part.is_file() else 0
        req = urllib.request.Request(_resolve_url(m["repo"], m["path"]),
                                     headers={"User-Agent": USER_AGENT})
        if start > 0:
            req.add_header("Range", f"bytes={start}-")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                code = resp.getcode()
                if code == 206:                       # resume accepted
                    if total:
                        total = max(total, start)     # keep full-file total
                    # server confirmed the range; total stays the file size
                else:                                 # 200: full body
                    start = 0
                    cl = resp.headers.get("Content-Length")
                    if cl:
                        total = int(cl)
                mode = "ab" if (code == 206 and start > 0) else "wb"
                done = start
                last_report = 0.0
                with open(part, mode) as fh:
                    while True:
                        if cancel is not None and cancel():
                            return False, "cancelled"
                        buf = resp.read(CHUNK)
                        if not buf:
                            break
                        fh.write(buf)
                        done += len(buf)
                        now = time.monotonic()
                        if progress and now - last_report >= 0.5:
                            last_report = now
                            progress(done, total)
                if total and done < total:
                    raise IOError(f"incomplete download ({done}/{total} bytes)")
                if total == 0 and done == 0:
                    raise IOError("empty download")
                os.replace(part, final)               # atomic finish
                if progress:
                    progress(done, total or done)
                return True, f"{m['label']} ready ({done / 2**30:.2f} GB)"
        except Exception as exc:
            if attempt == RETRIES:
                return False, f"{m['label']}: {exc}"
            time.sleep(RETRY_WAIT_S * attempt)
    return False, "unreachable"


def download_all(progress=None, cancel=None, only: list[str] | None = None):
    """Download every missing manifest file (sequentially). Yields per file.

    Returns list of (key, ok, message).
    """
    results = []
    status = model_status()
    todo = [m for m in MANIFEST
            if (only is None or m["key"] in only) and not status[m["key"]]["present"]]
    for m in todo:
        ok, msg = download_file(m["key"], progress=progress, cancel=cancel)
        results.append((m["key"], ok, msg))
        if not ok and m["required"]:
            break
        if not ok and cancel is not None and cancel():
            break
    return results


def main() -> int:
    def prog(done: int, total: int) -> None:
        if total:
            pct = done * 100 / total
            bar = "#" * int(pct // 4) + "-" * (25 - int(pct // 4))
            print(f"\r  [{bar}] {pct:5.1f}%  {done / 2**30:6.2f}/{total / 2**30:.2f} GB",
                  end="", flush=True)
        else:
            print(f"\r  {done / 2**30:6.2f} GB", end="", flush=True)

    print("Trellis Studio — model setup")
    status = model_status()
    for m in MANIFEST:
        s = status[m["key"]]
        mark = "OK " if s["present"] else ("-- " if not s["required"] else "MISSING")
        print(f"  [{mark}] {m['label']}")
    if status["all_required"]:
        print("All required models are present.")
        return 0
    print("Downloading missing files (resumable)…")
    results = download_all(progress=prog)
    print()
    for key, ok, msg in results:
        print(("  OK   " if ok else "  FAIL ") + msg)
    return 0 if all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())