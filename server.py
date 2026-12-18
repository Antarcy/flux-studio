"""Flux Studio — a clean, optimized image-generation platform for FLUX.2 Klein.

Runs *alongside* the existing ComfyUI install (C:\\Users\\louis\\ComfyUI) and provides:

  * prompt -> image            (text-to-image)
  * prompt + image(s) -> image (reference / edit generation, up to 4 refs)
  * image -> 3D asset          (TRELLIS.2 image-to-3D forge at /3d: one
    picture in, a game-ready GLB out, with Draft/Standard/High fidelity)
  * one job queue at a time (GPU friendly), live progress, gallery,
    automatic engine lifecycle (ComfyUI is started lazily on first use and
    is NEVER killed if you started it yourself).

Everything this platform produces lives next to this file:

  gallery\\   generated images + index.json metadata (auto-pruned)
  logs\\      studio.log and comfy.log
  tmp\\       staging for reference-image uploads and the engine's output dir

Run:      start.bat          (no console window, uses ComfyUI's venv python)
Stop:     stop.bat
Direct:   C:\\Users\\louis\\ComfyUI\\venv\\Scripts\\pythonw.exe server.py

Dependencies: none beyond what ComfyUI's venv already ships (aiohttp).
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import random
import re
import socket
import struct
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout, FormData, WSMsgType, web

try:  # Pillow (present in the ComfyUI venv) powers gallery thumbnails; optional
    import io
    from PIL import Image
except Exception:
    Image = None

try:  # psutil (present in the ComfyUI venv): per-process CPU/RAM telemetry
    import psutil
except Exception:
    psutil = None

try:  # TRELLIS.2 model manifest + resumable downloader (same folder)
    import trellis_setup
except Exception:
    trellis_setup = None

# --------------------------------------------------------------- config ----
ROOT       = Path(__file__).resolve().parent
COMFY_ROOT = Path(r"C:\Users\louis\ComfyUI")
COMFY_PY   = COMFY_ROOT / "venv" / "Scripts" / "python.exe"
COMFY_PORT = 8188
COMFY_BASE = f"http://127.0.0.1:{COMFY_PORT}"
STUDIO_PORT = 8777

GALLERY_DIR  = ROOT / "gallery"
GALLERY_DB   = GALLERY_DIR / "index.json"
GALLERY3D_DIR = ROOT / "gallery3d"               # TRELLIS.2 assets (GLB + thumbs)
GALLERY3D_DB  = GALLERY3D_DIR / "index.json"
TMP_DIR      = ROOT / "tmp"
COMFY_OUT    = TMP_DIR / "comfy_output"          # engine output stays in our folder
LOG_DIR      = ROOT / "logs"
PID_FILE     = ROOT / "studio.pid"
WEB_DIR      = ROOT / "web"

GALLERY_LIMIT  = 300          # max images kept, oldest pruned
GALLERY3D_LIMIT = 100         # max 3D assets kept, oldest pruned
MAX_UPLOAD_MB  = 20           # reference image size cap
MAX_BODY_MB    = 128          # HTTP body cap (up to 4 reference images go in
                              # as data URLs; 4 base64 images can exceed 64 MB)
AUTO_FP8_MB    = 4096         # below this free VRAM, fp8 is forced on for safety
JOB_TIMEOUT_S  = 30 * 60      # hard cap per generation
MAX_JOBS_KEPT  = 100
IDLE_HOLD_S    = int(os.environ.get("FLUX_STUDIO_IDLE_S", "300"))  # park engine after idle
MAX_SIDE       = 4096         # hard cap for native width/height
K4_TARGET      = 3840         # longest side when the 4K option is on
TRELLIS_VRAM_MB = 5120        # free VRAM we like to see before a 3D job starts

# Models installed for FLUX.2 Klein Base 4B (verified on this machine).
UNET_NAME = "flux-2-klein-base-4b.safetensors"
CLIP_NAME = "qwen_3_4b_fp4_flux2.safetensors"
VAE_NAME  = "flux2-vae.safetensors"

# TRELLIS.2 models (Comfy-Org/TRELLIS.2 — see trellis_setup.py for the
# one-time download). int8 flow model: half the VRAM of bf16, same quality
# tier on a 16 GB card.
TRELLIS_FLOW      = "trellis_2_int8_convrot.safetensors"
TRELLIS_SHAPE_VAE = "trellis_2_shape_vae_bf16.safetensors"
TRELLIS_TEX_VAE   = "trellis_2_texture_vae_bf16.safetensors"
TRELLIS_CLIP      = "dino_v3_vit_l.safetensors"
BIREFNET_NAME     = "birefnet.safetensors"

# Simple fidelity tiers for the 3D forge. Everything the pipeline needs is
# derived from these few knobs — the UI stays a 3-way switch.
#   cascade      — run the 512 -> target-resolution shape refinement pass
#   steps_*      — sampler steps per stage
#   texture_size — baked texture resolution (also the UV unwrap resolution)
#   remesh_res   — voxel resolution of the cleanup remesh (0 = skip)
#   decimate     — target face count (after remesh; on the raw mesh for the
#                  no-bake draft path. 0 = skip)
#   bake         — unwrap + bake PBR textures (vs vertex-colour paint)
#   maps         — also bake normal + ambient-occlusion maps (High only)
TRELLIS_FIDELITY: dict[str, dict] = {
    "draft": {
        "label": "Draft", "cascade": False, "target_res": 512,
        "steps_structure": 10, "steps_shape": 12, "steps_shape2": 0,
        "steps_texture": 10, "texture_size": 1024,
        "remesh_res": 0, "decimate": 150_000, "bake": False, "maps": False,
        "blurb": "fast geometry preview — ~1-2 min",
    },
    "standard": {
        "label": "Standard", "cascade": True, "target_res": 1024,
        "steps_structure": 12, "steps_shape": 20, "steps_shape2": 12,
        "steps_texture": 12, "texture_size": 2048,
        "remesh_res": 512, "decimate": 250_000, "bake": True, "maps": False,
        "blurb": "game-ready mesh + baked PBR textures — ~3-5 min",
    },
    "high": {
        "label": "High", "cascade": True, "target_res": 1536,
        "steps_structure": 12, "steps_shape": 20, "steps_shape2": 12,
        "steps_texture": 16, "texture_size": 4096,
        "remesh_res": 768, "decimate": 700_000, "bake": True, "maps": True,
        "blurb": "max detail, normal + AO maps — ~5-8 min",
    },
}

CLIENT_ID = uuid.uuid4().hex
DATAURL_RE = re.compile(r"^data:image/(png|jpeg|jpg|webp);base64,([A-Za-z0-9+/=\s]+)$")
CREATE_NO_WINDOW = 0x08000000

log = logging.getLogger("flux-studio")

MODEL_MB: float | None = None   # total on-disk size of the three model files


def compute_model_mb() -> None:
    """Sum the three model file sizes once so the UI can show model footprint."""
    global MODEL_MB
    want = {UNET_NAME, CLIP_NAME, VAE_NAME}
    total = 0
    try:
        for p in (COMFY_ROOT / "models").rglob("*"):
            try:
                if p.is_file() and p.name in want:
                    total += p.stat().st_size
            except OSError:
                pass
    except Exception:
        return
    MODEL_MB = round(total / 1e6, 1) if total else None


# --------------------------------------------------------------- helpers ---
def png_size(data: bytes) -> tuple[int, int]:
    """Read width/height straight out of a PNG IHDR — no image library needed."""
    try:
        if data[:8] != b"\x89PNG\r\n\x1a\n":
            return 0, 0
        w, h = struct.unpack(">II", data[16:24])
        return int(w), int(h)
    except Exception:
        return 0, 0


def image_size(data: bytes) -> tuple[int, int]:
    """PNG + JPEG dimensions without PIL (WEBP/unknown -> 0,0)."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return png_size(data)
    if data[:2] == b"\xff\xd8":                     # walk JPEG markers to a SOF
        i, n = 2, len(data)
        try:
            while i < n - 9:
                if data[i] != 0xFF:
                    i += 1
                    continue
                marker = data[i + 1]
                if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                    i += 2
                    continue
                seg = int.from_bytes(data[i + 2:i + 4], "big")
                if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                    return (int.from_bytes(data[i + 7:i + 9], "big"),
                            int.from_bytes(data[i + 5:i + 7], "big"))
                i += 2 + seg
        except Exception:
            pass
    return 0, 0


def write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


_gallery_cache: tuple[float, list[dict] | None] = (-1.0, None)
_gallery_lock = threading.RLock()


def load_gallery() -> list[dict]:
    """Read index.json, memoised on the file mtime (status polls hit this)."""
    global _gallery_cache
    with _gallery_lock:
        try:
            mt = GALLERY_DB.stat().st_mtime
        except OSError:
            return []
        if _gallery_cache[1] is not None and _gallery_cache[0] == mt:
            return list(_gallery_cache[1])
        try:
            records = json.loads(GALLERY_DB.read_text(encoding="utf-8-sig"))
        except Exception:
            records = []
        for rec in records:
            t = rec.get("thumb")
            # thumbs are stored as bare filenames; the grid needs a URL
            if t and not t.startswith("/"):
                rec["thumb"] = "/gallery/" + t
        _gallery_cache = (mt, records)
        return list(records)


def make_thumb(data: bytes, src: Path) -> str:
    """Small JPEG preview for the grid (returns '' when Pillow is absent)."""
    if Image is None:
        return ""
    try:
        im = Image.open(io.BytesIO(data))
        im.thumbnail((640, 640))
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        out = src.with_suffix(".jpg")
        im.save(out, "JPEG", quality=82, optimize=True)
        return out.name
    except Exception:
        return ""


def save_gallery(records: list[dict]) -> None:
    with _gallery_lock:
        _save_gallery_locked(records)


def _save_gallery_locked(records: list[dict]) -> None:
    # prune oldest entries beyond the limit, then persist atomically
    if len(records) > GALLERY_LIMIT:
        for old in records[:-GALLERY_LIMIT]:
            try:
                (GALLERY_DIR / old["file"]).unlink(missing_ok=True)
                (GALLERY_DIR / old["file"]).with_suffix(".jpg").unlink(missing_ok=True)
            except Exception:
                pass
        records = records[-GALLERY_LIMIT:]
    write_json_atomic(GALLERY_DB, records)


# ------------------------------------------------------- 3D asset gallery ----
def load_gallery3d() -> list[dict]:
    GALLERY3D_DIR.mkdir(parents=True, exist_ok=True)
    if not GALLERY3D_DB.is_file():
        return []
    try:
        recs = json.loads(GALLERY3D_DB.read_text(encoding="utf-8-sig"))
        return recs if isinstance(recs, list) else []
    except Exception:
        log.exception("gallery3d index unreadable — starting fresh")
        return []


def save_gallery3d(records: list[dict]) -> None:
    """Prune beyond GALLERY3D_LIMIT (deleting files) and persist atomically."""
    if len(records) > GALLERY3D_LIMIT:
        for old in records[:-GALLERY3D_LIMIT]:
            for key in ("glb", "thumb", "source"):
                try:
                    (GALLERY3D_DIR / old[key]).unlink(missing_ok=True)
                except Exception:
                    pass
        records = records[-GALLERY3D_LIMIT:]
    write_json_atomic(GALLERY3D_DB, records)


def glb_stats(data: bytes) -> tuple[int, int]:
    """(faces, verts) parsed straight out of a GLB's JSON chunk — cheap, no
    full mesh decode. Returns (0, 0) on anything unexpected."""
    try:
        if len(data) < 20 or data[:4] != b"glTF":
            return 0, 0
        off = 12
        js = None
        while off + 8 <= len(data):
            clen, ctype = struct.unpack_from("<II", data, off)
            off += 8
            if ctype == 0x4E4F534A:                    # "JSON"
                js = json.loads(data[off:off + clen].decode("utf-8"))
                break
            off += clen
        if not js:
            return 0, 0
        acc = js.get("accessors", [])
        faces = verts = 0
        for mesh in js.get("meshes", []):
            for prim in mesh.get("primitives", []):
                ia = prim.get("indices")
                if ia is not None and ia < len(acc):
                    faces += acc[ia].get("count", 0) // 3
                pos = (prim.get("attributes") or {}).get("POSITION")
                if pos is not None and pos < len(acc):
                    verts += acc[pos].get("count", 0)
        return faces, verts
    except Exception:
        return 0, 0


# --------------------------------------------------- TRELLIS.2 graph builder --
def build_trellis_workflow(image_name: str, fidelity: str, seed: int,
                           remove_bg: bool, job_id: str) -> tuple[dict, dict]:
    """API-format ComfyUI prompt for one TRELLIS.2 image->GLB run, plus a
    node-id -> (label, weight_start, weight_end) map used to turn the
    engine's per-node progress events into one smooth overall bar.

    Mirrors the official 3d_pixal3d_trellis2 template with the TRELLIS.2
    branch only (no Pixal3D / MoGe / switch nodes):
      LoadImage -> [BiRefNet mask] -> ImageCropToMask -> Trellis2Conditioning
      structure KSampler -> VaeDecodeStructureTrellis2 -> Trellis2ShapeStage
      -> shape KSampler (-> upsample -> shape KSampler) -> VaeDecodeShape
      -> Trellis2TextureStage -> texture KSampler -> VaeDecodeTexture
      -> [remesh/decimate/unwrap/bake] -> MeshToFile3D -> Save3DAdvanced
    """
    p = TRELLIS_FIDELITY[fidelity]
    cascade = p["cascade"]
    g: dict[str, dict] = {}          # node id -> prompt entry
    stages: dict[str, tuple[str, float, float]] = {}   # id -> (label, w0, w1)

    def node(nid: str, cls: str, /, **inputs) -> str:
        g[nid] = {"class_type": cls, "inputs": inputs}
        return nid

    # -- weights: (label, start%, end%) per pipeline stage ------------------
    if not cascade:
        W = [("prep", 0, 4), ("struct", 4, 22), ("shape1", 27, 52),
             ("shape_dec", 52, 58), ("tex", 58, 76), ("tex_dec", 76, 82),
             ("post", 82, 100)]
    elif not p["maps"]:
        W = [("prep", 0, 3), ("struct", 3, 14), ("shape1", 18, 34),
             ("upsample", 34, 37), ("shape2", 37, 53), ("shape_dec", 53, 58),
             ("tex", 58, 72), ("tex_dec", 72, 77), ("post", 77, 100)]
    else:
        W = [("prep", 0, 3), ("struct", 3, 13), ("shape1", 17, 32),
             ("upsample", 32, 35), ("shape2", 35, 50), ("shape_dec", 50, 55),
             ("tex", 55, 68), ("tex_dec", 68, 72), ("post", 72, 100)]
    wmap = {name: (s, e) for name, s, e in W}
    LABELS = {"prep": "preparing image…", "struct": "scanning structure…",
              "shape1": "sculpting shape…", "upsample": "refining detail…",
              "shape2": "sculpting fine shape…", "shape_dec": "building mesh…",
              "tex": "weaving textures…", "tex_dec": "baking colours…",
              "post": "finishing the asset…"}

    def stage(nid: str, key: str) -> str:
        stages[nid] = (LABELS[key], wmap[key][0], wmap[key][1])
        return nid

    # -- loaders --------------------------------------------------------------
    node("unet", "UNETLoader", unet_name=TRELLIS_FLOW, weight_dtype="default")
    node("vae_shape", "VAELoader", vae_name=TRELLIS_SHAPE_VAE)
    node("vae_tex", "VAELoader", vae_name=TRELLIS_TEX_VAE)
    node("clipv", "CLIPVisionLoader", clip_name=TRELLIS_CLIP)
    node("load", "LoadImage", image=image_name)

    # -- input image: optional background removal, then square crop ----------
    mask_src = ["load", 1]                       # LoadImage's (empty) mask
    if remove_bg:
        node("bgm", "LoadBackgroundRemovalModel", bg_removal_name=BIREFNET_NAME)
        node("rmbg", "RemoveBackground",
             bg_removal_model=["bgm", 0], image=["load", 0])
        mask_src = ["rmbg", 0]
    node("crop", "ImageCropToMask", images=["load", 0], masks=mask_src,
         width=1024, height=1024, pad_factor=1.0, grow_mask=0,
         background="#000000")
    node("cond", "Trellis2Conditioning",
         clip_vision_model=["clipv", 0], image=["crop", 0])
    node("empty", "EmptyTrellis2LatentStructure", batch_size=1)
    for nid in ("unet", "vae_shape", "vae_tex", "clipv", "load", "crop",
                "cond", "empty"):
        stages.setdefault(nid, (LABELS["prep"], 0, wmap["prep"][1]))
    if remove_bg:
        stages["bgm"] = stages["rmbg"] = stages["crop"]

    # -- model conditioning chains (match the official template) -------------
    node("cfg1", "CFGOverride", model=["unet", 0], cfg=1.0,
         start_percent=0.667, end_percent=1.0)
    node("res1", "RescaleCFG", model=["cfg1", 0], multiplier=0.7)
    node("ms3", "ModelSamplingSD3", model=["res1", 0], shift=5.0)
    node("cfg2", "CFGOverride", model=["unet", 0], cfg=1.0,
         start_percent=0.769, end_percent=1.0)
    node("res2", "RescaleCFG", model=["cfg2", 0], multiplier=0.5)

    # -- stage 1: structure ----------------------------------------------------
    node("ks_struct", "KSampler", model=["ms3", 0],
         positive=["cond", 0], negative=["cond", 1], latent_image=["empty", 0],
         seed=seed, steps=p["steps_structure"], cfg=7.5,
         sampler_name="euler", scheduler="normal", denoise=1.0)
    node("dec_struct", "VaeDecodeStructureTrellis2", samples=["ks_struct", 0],
         vae=["vae_shape", 0], resolution="32")
    node("shape_stage", "Trellis2ShapeStage", positive=["cond", 0],
         negative=["cond", 1], voxel=["dec_struct", 0])
    stage("ks_struct", "struct")
    stage("dec_struct", "shape_dec")
    stage("shape_stage", "shape_dec")

    # -- stage 2: shape (512, then optional cascade to target resolution) -----
    node("ks_shape1", "KSampler", model=["res2", 0],
         positive=["shape_stage", 0], negative=["shape_stage", 1],
         latent_image=["shape_stage", 2], seed=seed, steps=p["steps_shape"],
         cfg=7.5, sampler_name="euler", scheduler="normal", denoise=1.0)
    stage("ks_shape1", "shape1")
    if cascade:
        node("upsample", "Trellis2UpsampleStage",
             positive=["shape_stage", 0], negative=["shape_stage", 1],
             shape_latent=["ks_shape1", 0], vae=["vae_shape", 0],
             target_resolution=p["target_res"])
        node("ks_shape2", "KSampler", model=["res2", 0],
             positive=["upsample", 0], negative=["upsample", 1],
             latent_image=["upsample", 2], seed=seed, steps=p["steps_shape2"],
             cfg=7.5, sampler_name="euler", scheduler="simple", denoise=1.0)
        stage("upsample", "upsample")
        stage("ks_shape2", "shape2")
        final_latent = ["ks_shape2", 0]
        final_pos, final_neg = ["upsample", 0], ["upsample", 1]
    else:
        final_latent = ["ks_shape1", 0]
        final_pos, final_neg = ["shape_stage", 0], ["shape_stage", 1]

    # -- stage 3: texture ------------------------------------------------------
    node("tex_stage", "Trellis2TextureStage", positive=final_pos,
         negative=final_neg, shape_latent=final_latent)
    node("ks_tex", "KSampler", model=["unet", 0], positive=["tex_stage", 0],
         negative=["tex_stage", 1], latent_image=["tex_stage", 2],
         seed=seed, steps=p["steps_texture"], cfg=1.0,
         sampler_name="euler", scheduler="normal", denoise=1.0)
    node("dec_shape", "VaeDecodeShapeTrellis", samples=final_latent,
         vae=["vae_shape", 0])
    node("dec_tex", "VaeDecodeTextureTrellis", samples=["ks_tex", 0],
         vae=["vae_tex", 0], shape_subdivides=["dec_shape", 1])
    stage("tex_stage", "tex")
    stage("ks_tex", "tex")
    stage("dec_shape", "shape_dec")
    stage("dec_tex", "tex_dec")

    # -- stage 4: mesh postprocess + save --------------------------------------
    prefix = f"trellis3d/{job_id}"
    node("m2f", "MeshToFile3D",
         mesh=["paint", 0] if not p["bake"] else ["smooth2", 0])
    node("save", "Save3DAdvanced", model_3d=["m2f", 0],
         filename_prefix=prefix, viewport_state="", width=1024, height=1024)
    stage("m2f", "post")
    stage("save", "post")
    stages["post"] = stages["save"]   # canonical post-process stage tuple

    if p["bake"]:
        node("info", "GetMeshInfo", mesh=["dec_shape", 0])
        node("remesh", "RemeshMesh", mesh=["info", 0],
             resolution=p["remesh_res"], sign_mode="solid",
             band=1.0, project_back=0.0, fix_poles=False,
             smooth_iters=0, drop_small_components=0.01,
             precluster_max_verts=20_000_000)
        # sign_mode is a COMFY_DYNAMICCOMBO_V3: the "solid" option requires the
        # fill + qef sub-inputs, which the API format carries as dotted flat
        # keys (ComfyUI validates them as "sign_mode.fill" / "sign_mode.qef").
        g["remesh"]["inputs"]["sign_mode.fill"] = 20.0
        g["remesh"]["inputs"]["sign_mode.qef"] = False
        node("decim", "DecimateMesh", mesh=["remesh", 0],
             target_face_count=p["decimate"], placement_mode="midpoint")
        node("smooth", "MeshSmoothNormals", mesh=["decim", 0], crease_angle=180.0)
        node("unwrap", "UnwrapMesh", mesh=["smooth", 0], segmenter="pec",
             resolution=p["texture_size"], padding=1, weld_distance=0.0002)
        node("bake", "BakeTextureFromVoxel", mesh=["unwrap", 0],
             voxel_colors=["dec_tex", 0], reference_mesh=["dec_shape", 0],
             texture_size=p["texture_size"])
        node("apply", "ApplyTextureToMesh", mesh=["unwrap", 0],
             base_color=["bake", 0], metallic=["bake", 1], roughness=["bake", 2])
        if p["maps"]:
            node("nrm", "BakeNormalMapFromMesh", low_poly=["unwrap", 0],
                 high_poly=["remesh", 0], resolution=2048, cage_distance=0.05,
                 ignore_backfaces=True)
            node("ao", "BakeAmbientOcclusion", low_poly=["unwrap", 0],
                 high_poly=["remesh", 0], resolution=1024, samples=64,
                 max_distance=0.71, strength=1.0, bias=0.01)
            g["apply"]["inputs"]["occlusion"] = ["ao", 0]
            g["apply"]["inputs"]["normal_map"] = ["nrm", 0]
        node("smooth2", "MeshSmoothNormals", mesh=["apply", 0], crease_angle=180.0)
        for nid in ("info", "remesh", "decim", "smooth", "unwrap", "bake",
                    "apply", "smooth2"):
            stages[nid] = stages.get("post", ("", 72, 100))
        if p["maps"]:
            stages["nrm"] = stages["ao"] = stages["post"]
    else:
        # no-bake draft path: decimate the raw decoded mesh down to a light
        # preview, then vertex-paint it (no unwrap/bake).
        src = ["dec_shape", 0]
        if p["decimate"]:
            node("decim", "DecimateMesh", mesh=src,
                 target_face_count=p["decimate"], placement_mode="midpoint")
            src = ["decim", 0]
            stages["decim"] = stages["post"]
        node("paint", "PaintMesh", mesh=src, voxel_colors=["dec_tex", 0])
        stages["paint"] = stages["post"]

    return g, stages


async def gpu_free_mb() -> int | None:
    """Free VRAM in MiB via nvidia-smi (hidden window, cached by the caller)."""
    def _query():
        kwargs = dict(capture_output=True, timeout=6)
        if os.name == "nt":
            # nvidia-smi is a console app; from a pythonw parent Windows would
            # allocate a fresh console window (the "flashing terminal" bug).
            kwargs["creationflags"] = CREATE_NO_WINDOW
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.free",
                 "--format=csv,noheader,nounits"], **kwargs)
            return int(proc.stdout.decode().splitlines()[0].strip())
        except Exception:
            return None
    try:
        return await asyncio.to_thread(_query)
    except Exception:
        return None


# ---------------------------------------------------------------- engine ----
class Engine:
    """Owns the ComfyUI process: lazy start, attach-if-running, careful stop."""

    def __init__(self, session: ClientSession):
        self.session = session
        self.proc: subprocess.Popen | None = None
        self.spawned = False            # True only when WE started it
        self.state = "off"              # off | starting | running
        self._probe_ok_at = 0.0
        self._port_memo_at = 0.0
        self._port_memo_ok = False
        self._log_file = None
        self._ensure_lock = asyncio.Lock()

    def port_open(self) -> bool:
        """TCP probe, memoised 1s so status polls never stall the event loop."""
        now = time.monotonic()
        if now - self._port_memo_at < 1.0:
            return self._port_memo_ok
        with socket.socket() as s:
            s.settimeout(0.25)
            ok = s.connect_ex(("127.0.0.1", COMFY_PORT)) == 0
        self._port_memo_at, self._port_memo_ok = now, ok
        return ok

    async def probe(self) -> bool:
        """HTTP-level check (cache 2s to stay cheap on the status endpoint)."""
        now = time.monotonic()
        if now - self._probe_ok_at < 2.0:
            return True
        try:
            async with self.session.get(COMFY_BASE + "/system_stats",
                                        timeout=ClientTimeout(total=2.5)) as r:
                if r.status == 200:
                    self._probe_ok_at = now
                    return True
                return False
        except Exception:
            return False

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    async def ensure(self) -> None:
        """Serialised wrapper so a wake and a queued job never double-spawn."""
        async with self._ensure_lock:
            await self._ensure_inner()

    async def _ensure_inner(self) -> None:
        """Make sure the engine is up; start it if needed. Raises on timeout."""
        if self.port_open():
            self.state = "starting"
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                if await self.probe():
                    self.state = "running"
                    return
                if not self.port_open():
                    break  # port died; fall through to spawn below
                await asyncio.sleep(1.0)
            if self.port_open():
                raise RuntimeError("port 8188 is open but ComfyUI is not "
                                   "responding; close whatever holds it")
        if not self.port_open():
            self.state = "starting"
            self._spawn()
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                if await self.probe():
                    self.state = "running"
                    return
                if self.proc and self.proc.poll() is not None:
                    raise RuntimeError("ComfyUI process exited during startup "
                                       "(see logs\\comfy.log)")
                await asyncio.sleep(1.0)
            raise RuntimeError("ComfyUI did not become ready in 5 minutes "
                               "(see logs\\comfy.log)")
        self.state = "running"

    def _spawn(self) -> None:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        COMFY_OUT.mkdir(parents=True, exist_ok=True)
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
        self._log_file = open(LOG_DIR / "comfy.log", "ab", buffering=0)
        log_file = self._log_file
        kwargs = dict(cwd=str(COMFY_ROOT), stdout=log_file, stderr=log_file,
                      stdin=subprocess.DEVNULL)
        if os.name == "nt":
            kwargs["creationflags"] = CREATE_NO_WINDOW
        self.proc = subprocess.Popen(
            [str(COMFY_PY), "main.py", "--port", str(COMFY_PORT),
             "--output-directory", str(COMFY_OUT)],
            **kwargs)
        self.spawned = True
        log.info("started ComfyUI pid=%s", self.proc.pid)

    async def shutdown(self) -> None:
        """Stop the engine ONLY if we started it ourselves."""
        if self.spawned and self.alive() and os.name == "nt":
            kill_kwargs = dict(capture_output=True, timeout=10)
            if os.name == "nt":
                kill_kwargs["creationflags"] = CREATE_NO_WINDOW
            try:
                await asyncio.to_thread(
                    subprocess.run,
                    ["taskkill", "/PID", str(self.proc.pid), "/T", "/F"],
                    **kill_kwargs)
                log.info("stopped ComfyUI tree pid=%s", self.proc.pid)
            except Exception:
                pass
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None
        self._port_memo_at = 0.0   # force a fresh probe next time
        self.proc = None
        self.spawned = False
        self.state = "off"


# ------------------------------------------------------------ workflows ----
STYLES = {
    "none":       "",
    "photoreal":  "photorealistic, natural light, true-to-life textures, 50mm lens, shallow depth of field",
    "cinematic":  "cinematic film still, dramatic lighting, anamorphic lens, subtle film grain, color graded",
    "anime":      "anime key visual, clean lineart, vibrant cel shading, studio quality",
    "watercolor": "soft watercolor painting, paper texture, gentle washes of color",
    "oil":        "oil painting, visible brushstrokes, rich impasto texture, classical palette",
    "render3d":   "polished 3D render, global illumination, soft studio lighting, high detail materials",
    "pixel":      "detailed pixel art, crisp pixels, retro game aesthetic",
    "sketch":     "pencil sketch, graphite shading, hand-drawn linework, sketchbook paper",
    "neon":       "neon cyberpunk, glowing signs, high contrast neon light, rainy atmosphere",
}


def enhance_prompt(prompt: str, style: str, realism: int) -> tuple[str, str]:
    """Fold the style preset and the realism slider into prompt + negative."""
    parts = [prompt]
    if STYLES.get(style):
        parts.append(STYLES[style])
    negative = ""
    if realism >= 75:
        parts.append("photorealistic, ultra-detailed, natural lighting, realistic materials")
        negative = "cartoon, anime, painting, illustration, low quality, blurry"
    elif realism <= 25:
        parts.append("stylized artistic interpretation, soft painterly light, expressive colors")
    return ", ".join(parts), negative


def upscale_factor(w: int, h: int) -> float:
    """ImageScaleBy factor that lands the longest side on ~3840 (4K)."""
    if w <= 0 or h <= 0:
        return 3.0
    return max(1.0, min(8.0, K4_TARGET / max(w, h)))


def edit_scaled_size(w: int, h: int) -> tuple[int, int]:
    """What ImageScaleToTotalPixels(1 MP) will produce for a w×h reference."""
    if w <= 0 or h <= 0:
        return 0, 0
    f = (1_000_000 / (w * h)) ** 0.5
    return max(256, int(w * f)), max(256, int(h * f))


def _base_nodes(dtype: str) -> dict:
    """Loader + prompt-encoding nodes shared by both modes."""
    return {
        "1": {"class_type": "UNETLoader",
              "inputs": {"unet_name": UNET_NAME, "weight_dtype": dtype}},
        "2": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": CLIP_NAME, "type": "flux2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE_NAME}},
        "4": {"class_type": "CLIPTextEncode",
              "inputs": {"text": "{PROMPT}", "clip": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode",
              "inputs": {"text": "{NEG}", "clip": ["2", 0]}},
        "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
    }


def _sampler_chain(latent_id: str, w, h, steps: int, cfg: float, seed: int,
                   batch: int = 1) -> dict:
    """Noise + scheduler + sampler + decode + save (mirrors the official
    'Flux.2 Klein' blueprint: euler, Flux2Scheduler, CFGGuider)."""
    return {
        "6":  {"class_type": "EmptyFlux2LatentImage",
               "inputs": {"width": w, "height": h, "batch_size": batch}},
        "7":  {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "9":  {"class_type": "Flux2Scheduler",
               "inputs": {"steps": steps, "width": w, "height": h}},
        "10": {"class_type": "CFGGuider",
               "inputs": {"model": ["1", 0], "positive": ["{POS}", 0],
                          "negative": ["{NEG_C}", 0], "cfg": cfg}},
        "11": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["7", 0], "guider": ["10", 0],
                          "sampler": ["8", 0], "sigmas": ["9", 0],
                          "latent_image": [latent_id, 0]}},
        "12": {"class_type": "VAEDecode",
               "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
        "99": {"class_type": "SaveImage",
               "inputs": {"images": ["12", 0], "filename_prefix": "fluxstudio"}},
    }


def build_t2i(prompt: str, negative: str, width: int, height: int,
              steps: int, cfg: float, seed: int, low_vram: bool,
              batch: int = 1, upscale4k: bool = False) -> dict:
    wf = _base_nodes("fp8_e4m3fn_fast" if low_vram else "default")
    wf.update(_sampler_chain("6", width, height, steps, cfg, seed, batch))
    wf["4"]["inputs"]["text"] = prompt
    wf["5"]["inputs"]["text"] = negative
    # text mode: the guider uses the plain conditionings
    wf["10"]["inputs"]["positive"] = ["4", 0]
    wf["10"]["inputs"]["negative"] = ["5", 0]
    if upscale4k:
        wf["13"] = {"class_type": "ImageScaleBy",
                    "inputs": {"image": ["12", 0], "upscale_method": "lanczos",
                               "scale_by": round(upscale_factor(width, height), 3)}}
        wf["99"]["inputs"]["images"] = ["13", 0]
    return wf


def build_edit(prompt: str, negative: str, image_names: list[str],
               steps: int, cfg: float, seed: int, low_vram: bool,
               batch: int = 1, upscale4k: bool = False,
               ref_w: int = 0, ref_h: int = 0) -> dict:
    """Prompt + picture(s): every picture becomes a ReferenceLatent chained
    onto both conditionings (official 'Image Edit (Flux.2 Klein 4B)' pattern);
    the output size follows the FIRST picture (scaled to ~1 MP, like the
    blueprint). Image i uses node ids 20+10i / 21+10i / 23+10i; the positive
    ReferenceLatent chain runs 24, 34, 44... and the negative mirrors with
    25, 35, 45... With one image the graph is identical to the old single
    reference build."""
    if not image_names:
        raise ValueError("build_edit needs at least one reference image")
    wf = _base_nodes("fp8_e4m3fn_fast" if low_vram else "default")
    pos_prev, neg_prev = "4", "5"          # plain CLIPTextEncode conditionings
    for i, image_name in enumerate(image_names):
        load, scale, enc = str(20 + 10 * i), str(21 + 10 * i), str(23 + 10 * i)
        wf[load] = {"class_type": "LoadImage", "inputs": {"image": image_name}}
        wf[scale] = {"class_type": "ImageScaleToTotalPixels",
                     "inputs": {"image": [load, 0], "upscale_method": "nearest-exact",
                                "megapixels": 1.0, "resolution_steps": 1}}
        wf[enc] = {"class_type": "VAEEncode",
                   "inputs": {"pixels": [scale, 0], "vae": ["3", 0]}}
        if i == 0:                         # output size follows the first image
            wf["22"] = {"class_type": "GetImageSize", "inputs": {"image": [scale, 0]}}
        pos_id, neg_id = str(24 + 10 * i), str(25 + 10 * i)
        wf[pos_id] = {"class_type": "ReferenceLatent",
                      "inputs": {"conditioning": [pos_prev, 0], "latent": [enc, 0]}}
        wf[neg_id] = {"class_type": "ReferenceLatent",
                      "inputs": {"conditioning": [neg_prev, 0], "latent": [enc, 0]}}
        pos_prev, neg_prev = pos_id, neg_id
    wf.update(_sampler_chain("6", ["22", 0], ["22", 1], steps, cfg, seed, batch))
    wf["4"]["inputs"]["text"] = prompt
    wf["5"]["inputs"]["text"] = negative
    # route the guider at the LAST node of each reference chain
    wf["10"]["inputs"]["positive"] = [pos_prev, 0]
    wf["10"]["inputs"]["negative"] = [neg_prev, 0]
    if upscale4k:
        sw, sh = edit_scaled_size(ref_w, ref_h)
        wf["13"] = {"class_type": "ImageScaleBy",
                    "inputs": {"image": ["12", 0], "upscale_method": "lanczos",
                               "scale_by": round(upscale_factor(sw, sh), 3)}}
        wf["99"]["inputs"]["images"] = ["13", 0]
    return wf


# ------------------------------------------------------------------ jobs ----
@dataclass
class Job:
    id: str
    params: dict
    state: str = "queued"            # queued|running|done|error|cancelled
    progress: float | None = None
    phase: str = "waiting in line"
    images: list = field(default_factory=list)
    error: str | None = None
    prompt_id: str | None = None
    cancelled: bool = False
    usage: dict | None = None         # live per-generation process usage (sampler)
    # 3D jobs: node-id -> (label, weight_start, weight_end) for the stage bar
    stages: dict | None = None
    stage_w: tuple = (0.0, 1.0)       # current stage's weight window (fractions)
    asset: dict | None = None         # 3D jobs: gallery record once finished
    created: float = field(default_factory=time.time)

    def public(self) -> dict:
        is3d = self.params.get("kind") == "3d2"
        out = {"job_id": self.id, "state": self.state, "progress": self.progress,
               "phase": self.phase, "error": self.error, "images": self.images,
               "usage": self.usage, "kind": "3d2" if is3d else "image"}
        if is3d:
            out["asset"] = self.asset
        return out


class Studio:
    def __init__(self):
        self.session: ClientSession | None = None
        self.engine: Engine | None = None
        self.queue: asyncio.Queue[Job] = asyncio.Queue()
        self.jobs: dict[str, Job] = {}
        self.current: Job | None = None
        self._gpu_cache: tuple[float, int | None] = (0.0, None)
        self.last_active: float = time.monotonic()
        self.last_usage: dict | None = None

    # ---- engine / progress plumbing -------------------------------------
    async def _ws_relay(self) -> None:
        """One persistent websocket to ComfyUI; progress events feed the
        active job (jobs are serialized, so routing is unambiguous)."""
        assert self.session is not None
        url = COMFY_BASE + f"/ws?clientId={CLIENT_ID}"
        while True:
            try:
                async with self.session.ws_connect(url, heartbeat=30) as ws:
                    log.info("engine websocket connected")
                    async for msg in ws:
                        if msg.type is not WSMsgType.TEXT:
                            break
                        self._on_event(msg.data)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.debug("engine websocket retrying: %s", exc)
            await asyncio.sleep(2.0)

    def _on_event(self, raw: str) -> None:
        try:
            ev = json.loads(raw)
        except Exception:
            return
        etype, data = ev.get("type"), ev.get("data") or {}
        log.info("ws event: %s", etype)
        job = self.current
        if job is None or job.state != "running":
            return
        is3d = job.params.get("kind") == "3d2"
        if etype == "progress":
            mx = data.get("max") or data.get("max_value") or 0
            if mx > 0:
                frac = max(0.0, min(1.0, data.get("value", 0) / mx))
                if is3d:
                    # map this sampler's fraction onto the stage's weight window
                    w0, w1 = job.stage_w
                    job.progress = w0 + frac * (w1 - w0)
                else:
                    job.progress = frac
                    job.phase = f"dreaming… {job.progress * 100:.0f}%"
        elif etype == "execution_error":
            job.error = data.get("exception_message") or "generation failed"
        elif etype == "executing":
            nid = data.get("node")
            if nid is None:
                job.phase = "finishing up…"
            elif is3d and job.stages:
                st = job.stages.get(nid)
                if st:
                    label, w0, w1 = st
                    job.stage_w = (w0 / 100.0, w1 / 100.0)
                    job.phase = label

    async def _worker(self) -> None:
        while True:
            job = await self.queue.get()
            self.current = job
            try:
                if job.cancelled or job.state == "cancelled":
                    continue
                await self._run(job)
            except asyncio.CancelledError:
                raise
            except _Cancelled:
                job.state = "cancelled"
                job.phase = "cancelled"
            except Exception as exc:
                log.exception("job %s failed", job.id)
                job.state = "error"
                job.error = str(exc)
                job.phase = "failed"
            finally:
                self.current = None
                self.last_active = time.monotonic()
                self._prune_jobs()

    async def _idle_watch(self) -> None:
        """Park the engine after IDLE_HOLD_S of no work (VRAM back to the
        other apps). Only ever stops an engine this platform started."""
        while True:
            await asyncio.sleep(15)
            eng = self.engine
            if (eng and eng.spawned and eng.state == "running"
                    and self.current is None and self.queue.empty()
                    and time.monotonic() - self.last_active >= IDLE_HOLD_S):
                log.info("engine idle %ss — parking it (VRAM released)", IDLE_HOLD_S)
                await eng.shutdown()
                self.last_active = time.monotonic()

    def _prune_jobs(self) -> None:
        if len(self.jobs) <= MAX_JOBS_KEPT:
            return
        done = [j for j in sorted(self.jobs.values(), key=lambda j: j.created)
                if j.state in ("done", "error", "cancelled")]
        for j in done[:len(self.jobs) - MAX_JOBS_KEPT]:
            self.jobs.pop(j.id, None)

    # ---- comfy api -------------------------------------------------------
    async def _upload_image(self, dataurl: str) -> str:
        m = DATAURL_RE.match(dataurl)
        if not m:
            raise ValueError("unsupported image (use PNG/JPG/WEBP)")
        raw = base64.b64decode(m.group(2))
        if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
            raise ValueError(f"image too large (max {MAX_UPLOAD_MB} MB)")
        ext = {"png": "png", "jpeg": "jpg", "jpg": "jpg", "webp": "webp"}[m.group(1)]
        form = FormData()
        form.add_field("image", raw,
                       filename=f"studio_{uuid.uuid4().hex[:8]}.{ext}",
                       content_type=f"image/{m.group(1)}")
        form.add_field("overwrite", "true")
        form.add_field("type", "input")
        async with self.session.post(COMFY_BASE + "/upload/image", data=form,
                                     timeout=ClientTimeout(total=120)) as r:
            body = await r.json(content_type=None)
            if r.status != 200 or "name" not in body:
                raise RuntimeError(f"upload failed: {body}")
            return body["name"], *image_size(raw)

    async def _queue_prompt(self, workflow: dict) -> str:
        async with self.session.post(
                COMFY_BASE + "/prompt",
                json={"prompt": workflow, "client_id": CLIENT_ID},
                timeout=ClientTimeout(total=120)) as r:
            body = await r.json(content_type=None)
            if r.status != 200:
                err = body.get("error") or {}
                msg = err.get("message") if isinstance(err, dict) else str(err)
                raise RuntimeError(f"engine rejected the job: {msg or body}")
            pid = body.get("prompt_id")
            if not pid:
                raise RuntimeError(f"engine returned no prompt_id: {body}")
            return pid

    async def _history(self, prompt_id: str) -> dict | None:
        async with self.session.get(
                f"{COMFY_BASE}/history/{prompt_id}?max_items=1",
                timeout=ClientTimeout(total=15)) as r:
            body = await r.json(content_type=None)
            return body.get(prompt_id) if isinstance(body, dict) else None

    async def _interrupt(self) -> None:
        try:
            async with self.session.post(COMFY_BASE + "/interrupt",
                                         timeout=ClientTimeout(total=10)):
                pass
        except Exception:
            pass

    def engine_pid(self) -> int | None:
        """PID of the ComfyUI process to measure (ours, or one the user started)."""
        eng = self.engine
        if eng is not None and eng.proc is not None and eng.proc.poll() is None:
            return eng.proc.pid
        if psutil is None:
            return None
        try:
            for c in psutil.net_connections(kind="inet"):
                if (c.laddr and c.laddr.port == COMFY_PORT
                        and c.status == psutil.CONN_LISTEN and c.pid):
                    return c.pid
        except Exception:
            return None
        return None

    async def _download(self, img: dict) -> bytes:
        url = (f"{COMFY_BASE}/view?filename={img['filename']}"
               f"&subfolder={img.get('subfolder', '')}&type={img.get('type', 'output')}")
        async with self.session.get(url, timeout=ClientTimeout(total=120)) as r:
            if r.status != 200:
                raise RuntimeError(f"could not fetch result image ({r.status})")
            return await r.read()

    async def _usage_sampler(self, job: Job) -> None:
        """Sample the engine process' real CPU/RAM plus the VRAM this generation
        adds, every 2 s, into job.usage (and last_usage for the idle chip)."""
        if psutil is None:
            return
        try:
            pid = self.engine_pid()
            if not pid:
                return
            proc = psutil.Process(pid)
            proc.cpu_percent(None)            # prime the counter
            base_free = await gpu_free_mb()   # VRAM before the model lands
            cores = psutil.cpu_count() or 1
        except Exception as e:
            log.warning("usage sampler off (no engine process?): %s", e)
            return
        peak_vram = 0
        while job.state not in ("done", "error", "cancelled"):
            try:
                await asyncio.sleep(2)
                cpu = proc.cpu_percent(None)
                rss_mb = proc.memory_info().rss / 1e6
                free = await gpu_free_mb()
                vram = (max(0, base_free - free)
                        if free is not None and base_free is not None else None)
                if vram is not None:
                    peak_vram = max(peak_vram, vram)
                job.usage = {"vram_mb": vram, "vram_peak_mb": peak_vram or vram,
                             "ram_mb": round(rss_mb),
                             "cpu_pct": round(cpu / cores)}   # % of total CPU
                self.last_usage = job.usage
            except Exception as e:
                log.warning("usage sampler stopped: %s", e)
                return

    # ---- job execution ----------------------------------------------------
    async def _run(self, job: Job) -> None:
        p = job.params
        assert self.engine is not None and self.session is not None

        if p.get("kind") == "3d2":
            await self._run_trellis(job)
            return

        await self.engine.ensure()
        job.state = "running"
        job.phase = "warming up models ✨"

        # VRAM-pressure guard: on a tight GPU the bf16 model can exhaust
        # system+video memory mid-render; fp8 halves the footprint.
        free = await gpu_free_mb()
        if free is not None and free < AUTO_FP8_MB and not p["low_vram"]:
            p = dict(p, low_vram=True)
            log.info("auto fp8 engaged: only %d MB VRAM free", free)

        usage_task = asyncio.create_task(self._usage_sampler(job))

        seed = p["seed"] if p["seed"] >= 0 else random.randrange(0, 2**31)
        eff_prompt, auto_neg = enhance_prompt(p["prompt"], p.get("style", "none"),
                                              p.get("realism", 50))
        negative = ", ".join(s for s in (p["negative"], auto_neg) if s)
        images = p.get("images") or ([p["image"]] if p.get("image") else [])
        if images:
            names, rw, rh = [], 0, 0
            for i, dataurl in enumerate(images):   # sequential: one at a time
                name, w, h = await self._upload_image(dataurl)
                names.append(name)
                if i == 0:                         # first image drives the size
                    rw, rh = w, h
            wf = build_edit(eff_prompt, negative, names,
                            p["steps"], p["cfg"], seed, p["low_vram"],
                            p["batch"], p.get("upscale4k", False), rw, rh)
            mode = "edit"
        else:
            wf = build_t2i(eff_prompt, negative, p["width"], p["height"],
                           p["steps"], p["cfg"], seed, p["low_vram"],
                           p["batch"], p.get("upscale4k", False))
            mode = "text"

        job.prompt_id = await self._queue_prompt(wf)
        entry = await self._await_completion(job)

        # pull every image the run produced and file it in the gallery
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        records = load_gallery()
        idx = 0
        for node_out in (entry.get("outputs") or {}).values():
            for img in node_out.get("images", []):
                data = await self._download(img)
                fname = f"fluxstudio_{stamp}_{seed}_{idx}.png"
                thumb, w, h = await asyncio.to_thread(_save_result,
                                                      data, GALLERY_DIR / fname)
                records.append({
                    "file": fname, "url": f"/gallery/{fname}", "thumb": thumb,
                    "prompt": p["prompt"], "negative": p["negative"],
                    "mode": mode, "seed": seed, "steps": p["steps"],
                    "cfg": p["cfg"], "width": w, "height": h,
                    "style": p.get("style", "none"),
                    "realism": p.get("realism", 50),
                    "upscale4k": p.get("upscale4k", False),
                    "usage": job.usage,
                    "created": datetime.now().isoformat(timespec="seconds"),
                })
                job.images.append({"file": fname, "url": f"/gallery/{fname}",
                                   "width": w, "height": h})
                idx += 1
        await asyncio.to_thread(save_gallery, records)
        if not job.images:
            raise RuntimeError("generation finished but produced no image")
        usage_task.cancel()
        job.progress = 1.0
        job.phase = "done ✨"
        job.state = "done"
        log.info("job %s done: %d image(s), seed=%s", job.id, idx, seed)

    async def _run_trellis(self, job: Job) -> None:
        """TRELLIS.2 image -> game-ready GLB.

        One picture in: structure sampling, shape sampling (with the optional
        cascade refinement pass), texture sampling, then mesh cleanup + PBR
        bake. The GLB lands in gallery3d\\ with parsed face/vertex counts."""
        p = job.params
        assert self.engine is not None and self.session is not None

        fidelity = p.get("fidelity", "standard")
        if fidelity not in TRELLIS_FIDELITY:
            raise ValueError(f"unknown fidelity {fidelity!r}")

        # models present? (the 3D page offers a one-click download otherwise)
        if trellis_setup is None:
            raise RuntimeError("trellis_setup.py is missing — cannot verify models")
        status = trellis_setup.model_status()
        missing = [m["label"] for m in trellis_setup.MANIFEST
                   if m["required"] and not status[m["key"]]["present"]]
        if missing:
            raise RuntimeError("TRELLIS.2 models not installed yet: "
                               + ", ".join(missing)
                               + " — use the download button on the 3D page")

        job.phase = "starting engine…"
        await self.engine.ensure()

        # VRAM courtesy window: ComfyUI unloads its own models the moment a
        # prompt is queued, so we only pause briefly in case another app is
        # about to release memory. Then proceed — ComfyUI offloads to RAM if
        # VRAM stays tight, so a long pre-wait is just dead time.
        free = await gpu_free_mb()
        waited = 0
        while (free is not None and free < TRELLIS_VRAM_MB
               and waited < 15 and not job.cancelled):
            job.phase = f"waiting for GPU memory… ({free} MB free)"
            await asyncio.sleep(5)
            waited += 5
            free = await gpu_free_mb()

        usage_task = asyncio.create_task(self._usage_sampler(job))

        # upload the source image into ComfyUI's input dir
        m = DATAURL_RE.match(p["image"])
        if not m:
            usage_task.cancel()
            raise ValueError("unsupported image (use PNG/JPG/WEBP)")
        raw = base64.b64decode(m.group(2))
        img_name = f"trellis_{job.id}.png"
        in_dir = COMFY_ROOT / "input"
        in_dir.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread((in_dir / img_name).write_bytes, raw)

        seed = p["seed"] if p["seed"] >= 0 else random.randrange(0, 2**31)
        remove_bg = (bool(p.get("remove_bg"))
                     and status.get("birefnet", {}).get("present", False))

        workflow, stages = build_trellis_workflow(img_name, fidelity, seed,
                                                  remove_bg, job.id)
        job.stages = stages
        job.state = "running"
        job.phase = "queuing…"
        job.prompt_id = await self._queue_prompt(workflow)
        job.phase = "warming up…"
        await self._await_completion(job)

        # find the GLB the engine saved under tmp\comfy_output\trellis3d\
        cands = sorted((COMFY_OUT / "trellis3d").glob(f"{job.id}_*.glb"),
                       key=lambda f: f.stat().st_mtime)
        if not cands:
            raise RuntimeError("generation finished but no GLB appeared "
                               "in the output folder")
        glb_path = cands[-1]
        data = await asyncio.to_thread(glb_path.read_bytes)
        faces, verts = glb_stats(data)

        # file it in the 3D gallery
        asset_id = uuid.uuid4().hex[:10]
        rec = {
            "id": asset_id,
            "glb": f"asset_{asset_id}.glb",
            "thumb": f"asset_{asset_id}.png",
            "source": f"source_{asset_id}.png",
            "fidelity": fidelity,
            "seed": seed,
            "remove_bg": remove_bg,
            "faces": faces,
            "verts": verts,
            "size_mb": round(len(data) / 2**20, 2),
            "usage": job.usage,
            "created": datetime.now().isoformat(timespec="seconds"),
        }
        GALLERY3D_DIR.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread((GALLERY3D_DIR / rec["glb"]).write_bytes, data)
        await asyncio.to_thread((GALLERY3D_DIR / rec["source"]).write_bytes, raw)
        records = load_gallery3d()
        records.insert(0, rec)
        await asyncio.to_thread(save_gallery3d, records)

        # clean up engine-side copies
        try:
            glb_path.unlink(missing_ok=True)
            (in_dir / img_name).unlink(missing_ok=True)
        except OSError:
            pass

        usage_task.cancel()
        job.asset = rec
        job.progress = 1.0
        job.phase = "done ✨"
        job.state = "done"
        log.info("job %s done: 3D asset %s (%d faces, %d verts, seed=%s)",
                 job.id, asset_id, faces, verts, seed)

    async def _await_completion(self, job: Job,
                                timeout_s: float = JOB_TIMEOUT_S) -> dict:
        """History is the source of truth; the websocket gives fast progress
        and early errors. Jobs are serialized so there is nothing to disambiguate.
        3D jobs pass a scaled timeout (one budget per angle render)."""
        deadline = time.monotonic() + timeout_s
        while True:
            if job.cancelled:
                await self._interrupt()
                job.state = "cancelled"
                job.phase = "cancelled"
                raise _Cancelled()
            if job.error:
                raise RuntimeError(job.error)
            entry = await self._history(job.prompt_id)
            if entry is not None:
                status = (entry.get("status") or {})
                if status.get("status_str") == "success":
                    return entry
                raise RuntimeError(self._history_error(entry))
            if time.monotonic() > deadline:
                await self._interrupt()
                raise RuntimeError(f"generation timed out ({timeout_s / 60:.0f} min)")
            await asyncio.sleep(0.8)

    @staticmethod
    def _history_error(entry: dict) -> str:
        for msg in (entry.get("status") or {}).get("messages", []):
            if isinstance(msg, list) and msg and msg[0] == "execution_error":
                return msg[1].get("exception_message", "generation failed")
        return "generation failed (see logs\\comfy.log)"

    # ---- status -----------------------------------------------------------
    async def status(self) -> dict:
        assert self.engine is not None
        now, cached = self._gpu_cache
        if now and time.monotonic() - now > 10:
            self._gpu_cache = (time.monotonic(), await gpu_free_mb())
        elif not now:
            self._gpu_cache = (time.monotonic(), await gpu_free_mb())
        engine = ("running" if self.engine.state == "running"
                  else "starting" if self.engine.state == "starting"
                  else "off")
        if engine == "off" and self.engine.port_open():
            engine = "running"   # user started ComfyUI themselves
        return {"engine": engine, "gpu_free_mb": self._gpu_cache[1],
                "queued": self.queue.qsize(), "gallery": len(load_gallery()),
                "model_mb": MODEL_MB, "usage": self.last_usage}


class _Cancelled(Exception):
    pass


# ----------------------------------------------------------------- routes ---
def _err(msg: str, code: int = 400) -> web.Response:
    return web.json_response({"error": msg}, status=code)


async def route_index(request: web.Request) -> web.Response:
    page = WEB_DIR / "index.html"
    if not page.exists():
        return _err("web/index.html is missing", 500)
    return web.FileResponse(page, headers={"Cache-Control": "no-store"})


async def route_gallery_file(request: web.Request) -> web.Response:
    name = request.match_info["name"]
    if "/" in name or "\\" in name or ".." in name:
        return _err("bad name", 400)
    path = GALLERY_DIR / name
    if not path.is_file():
        return _err("not found", 404)
    return web.FileResponse(path, headers={"Cache-Control": "public, max-age=86400"})


async def route_status(request: web.Request) -> web.Response:
    studio: Studio = request.app["studio"]
    return web.json_response(await studio.status())


async def route_gallery(request: web.Request) -> web.Response:
    return web.json_response(load_gallery()[-60:][::-1])  # newest first


async def route_generate(request: web.Request) -> web.Response:
    studio: Studio = request.app["studio"]
    try:
        body = await request.json()
    except Exception:
        return _err("expected JSON body")
    if not isinstance(body, dict):
        return _err("expected a JSON object")

    prompt = str(body.get("prompt") or "").strip()
    if not prompt:
        return _err("prompt is required")
    if len(prompt) > 4000:
        return _err("prompt too long (max 4000 chars)")
    if studio.queue.qsize() >= 8:
        return _err("queue is full — wait for the current batch", 429)
    negative = str(body.get("negative") or "")[:2000]

    def clamp_int(v, lo, hi, default):
        try:
            return max(lo, min(hi, int(v)))
        except (TypeError, ValueError):
            return default

    def clamp_float(v, lo, hi, default):
        try:
            return max(lo, min(hi, float(v)))
        except (TypeError, ValueError):
            return default

    def snap16(v):  # Flux2 latents like multiples of 16
        v = clamp_int(v, 256, MAX_SIDE, 1024)
        return max(256, min(MAX_SIDE, round(v / 16) * 16))

    # image: a single data-URL string OR a list of 1..4 data URLs (or null)
    image = body.get("image")
    if isinstance(image, str):
        images = [image]
    elif isinstance(image, list):
        images = image
    elif image is None:
        images = []
    else:
        return _err("image must be a data URL string or a list of 1..4 data URLs")
    if len(images) > 4:
        return _err("too many reference images (max 4)")
    for du in images:
        if not isinstance(du, str) or not DATAURL_RE.match(du):
            return _err("each image must be a PNG/JPG/WEBP data URL")

    style = str(body.get("style") or "none")
    if style not in STYLES:
        style = "none"

    params = {
        "prompt": prompt,
        "negative": negative,
        "image": image,           # kept for backwards compatibility
        "images": images,         # normalized list (possibly empty)
        "width": snap16(body.get("width", 1024)),
        "height": snap16(body.get("height", 1024)),
        "steps": clamp_int(body.get("steps", 20), 1, 50, 20),
        "cfg": clamp_float(body.get("cfg"), 0.0, 20.0, 5.0),
        "seed": clamp_int(body.get("seed", -1), -1, 2**31 - 1, -1),
        "batch": clamp_int(body.get("batch", 1), 1, 4, 1),
        "low_vram": bool(body.get("low_vram", False)),
        "style": style,
        "realism": clamp_int(body.get("realism", 50), 0, 100, 50),
        "upscale4k": bool(body.get("upscale4k", False)),
    }
    job = Job(id=uuid.uuid4().hex[:12], params=params)
    studio.jobs[job.id] = job
    studio.last_active = time.monotonic()
    await studio.queue.put(job)
    log.info("queued job %s (%s, %dx%d, steps=%d)", job.id,
             f"edit x{len(images)}" if images else "text",
             params["width"], params["height"], params["steps"])
    return web.json_response({"job_id": job.id})


# ------------------------------------------------------------- 3D routes ----
# Model download state (one at a time; the 3D page polls /api/3d/status).
_DL_LOCK = threading.Lock()
_DL_STATE: dict = {"active": False, "done": False, "error": None, "files": {}}


def _dl_snapshot() -> dict:
    with _DL_LOCK:
        return json.loads(json.dumps(_DL_STATE))


def _dl_thread(only: list[str] | None) -> None:
    """Background worker: fetch missing TRELLIS.2 models (resumable)."""
    try:
        status = trellis_setup.model_status()
        keys = [m["key"] for m in trellis_setup.MANIFEST
                if (only is None or m["key"] in only)
                and m["required"] and not status[m["key"]]["present"]]
        for key in keys:
            with _DL_LOCK:
                _DL_STATE["files"][key] = {"done": 0, "total": 0,
                                           "state": "downloading"}

            def _prog(done: int, total: int, k: str = key) -> None:
                with _DL_LOCK:
                    f = _DL_STATE["files"].setdefault(k, {})
                    f["done"], f["total"] = done, total

            ok, msg = trellis_setup.download_file(key, progress=_prog)
            with _DL_LOCK:
                _DL_STATE["files"][key]["state"] = "done" if ok else "error"
                _DL_STATE["files"][key]["msg"] = msg
            if not ok:
                with _DL_LOCK:
                    _DL_STATE["error"] = msg
                return
    except Exception as exc:
        log.exception("model download failed")
        with _DL_LOCK:
            _DL_STATE["error"] = str(exc)
    finally:
        with _DL_LOCK:
            _DL_STATE["active"] = False
            _DL_STATE["done"] = True


async def route_3d_status(request: web.Request) -> web.Response:
    """Everything the 3D page needs to render its setup state. Never starts
    the engine — TRELLIS stays hidden until a generation is requested."""
    studio: Studio = request.app["studio"]
    eng = studio.engine
    state = eng.state if eng else "off"
    if state == "off" and eng is not None and eng.port_open():
        state = "running"          # user started ComfyUI themselves
    models = trellis_setup.model_status() if trellis_setup else {}
    return web.json_response({
        "engine": state,
        "gpu_free_mb": await gpu_free_mb(),
        "models": models,
        "all_present": bool(models.get("all_required", False)),
        "birefnet_present": bool(models.get("birefnet", {}).get("present")),
        "download": _dl_snapshot(),
        "gallery": len(load_gallery3d()),
        "fidelity": {k: {"label": v["label"], "blurb": v["blurb"]}
                     for k, v in TRELLIS_FIDELITY.items()},
    })


async def route_3d_download(request: web.Request) -> web.Response:
    """Start (or report) the TRELLIS.2 model download. Idempotent."""
    if trellis_setup is None:
        return _err("trellis_setup.py is missing", 500)
    body = {}
    try:
        body = await request.json()
    except Exception:
        pass
    with _DL_LOCK:
        if _DL_STATE["active"]:
            return web.json_response({"ok": True, "already": True})
        _DL_STATE.update(active=True, done=False, error=None, files={})
    only = body.get("only") if isinstance(body.get("only"), list) else None
    threading.Thread(target=_dl_thread, args=(only,), daemon=True).start()
    return web.json_response({"ok": True})


async def route_generate_3d(request: web.Request) -> web.Response:
    """POST /api/3d/generate — {image, fidelity, seed, remove_bg} -> job.

    The engine is woken lazily inside the worker, so this returns instantly
    and TRELLIS only loads into VRAM when a job actually runs."""
    studio: Studio = request.app["studio"]
    try:
        body = await request.json()
    except Exception:
        return _err("expected JSON body")
    if not isinstance(body, dict):
        return _err("expected a JSON object")
    if studio.queue.qsize() >= 4:
        return _err("queue is full — wait for the current asset", 429)

    img = body.get("image")
    if not isinstance(img, str) or not DATAURL_RE.match(img):
        return _err("an image is required (PNG/JPG/WEBP data URL)")
    raw = base64.b64decode(DATAURL_RE.match(img).group(2))
    if len(raw) > MAX_UPLOAD_MB * 2**20:
        return _err(f"image too large (max {MAX_UPLOAD_MB} MB)")

    fidelity = str(body.get("fidelity") or "standard")
    if fidelity not in TRELLIS_FIDELITY:
        return _err("fidelity must be draft, standard or high")
    try:
        seed = max(-1, min(2**31 - 1, int(body.get("seed", -1))))
    except (TypeError, ValueError):
        seed = -1
    remove_bg = bool(body.get("remove_bg", True))

    params = {"kind": "3d2", "image": img, "fidelity": fidelity,
              "seed": seed, "remove_bg": remove_bg}
    job = Job(id=uuid.uuid4().hex[:12], params=params)
    studio.jobs[job.id] = job
    studio.last_active = time.monotonic()
    await studio.queue.put(job)
    log.info("queued 3D job %s (TRELLIS.2 %s, bg=%s, seed=%s)",
             job.id, fidelity, remove_bg, seed)
    return web.json_response({"job_id": job.id})


async def route_3d_gallery(request: web.Request) -> web.Response:
    return web.json_response(load_gallery3d())


async def route_gallery3d_file(request: web.Request) -> web.Response:
    """Serve a gallery3d file (GLB / thumb / source). GLBs download inline."""
    name = request.match_info["name"]
    if "/" in name or "\\" in name or ".." in name:
        return _err("bad name", 400)
    path = GALLERY3D_DIR / name
    if not path.is_file():
        return _err("not found", 404)
    ctype = {"glb": "model/gltf-binary", "png": "image/png",
             "json": "application/json"}.get(path.suffix.lstrip("."),
                                             "application/octet-stream")
    headers = {"Cache-Control": "public, max-age=86400",
               "Content-Type": ctype}
    if path.suffix == ".glb":
        headers["Content-Disposition"] = f'attachment; filename="{name}"'
    return web.FileResponse(path, headers=headers)


async def route_vendor(request: web.Request) -> web.Response:
    """Serve the vendored three.js build (and its jsm addons) to /3d."""
    rel = request.match_info["path"]
    if ".." in rel or rel.startswith(("/", "\\")):
        return _err("bad path", 400)
    root = (WEB_DIR / "vendor").resolve()
    path = (root / rel).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        return _err("not found", 404)
    ctype = {"js": "text/javascript", "mjs": "text/javascript",
             "map": "application/json"}.get(path.suffix.lstrip("."),
                                             "application/octet-stream")
    return web.FileResponse(path, headers={
        "Content-Type": ctype, "Cache-Control": "public, max-age=86400"})


async def route_3d_thumb(request: web.Request) -> web.Response:
    """POST /api/3d/thumb — {id, dataurl}: store a client-rendered preview."""
    try:
        body = await request.json()
    except Exception:
        return _err("expected JSON body")
    aid = str(body.get("id") or "")
    m = DATAURL_RE.match(str(body.get("dataurl") or "").strip())
    if not aid or not m:
        return _err("id and a PNG data URL are required")
    raw = base64.b64decode(m.group(2))
    if len(raw) > 8 * 2**20:
        return _err("thumbnail too large")
    recs = load_gallery3d()
    rec = next((r for r in recs if r["id"] == aid), None)
    if rec is None:
        return _err("unknown asset", 404)
    name = rec.get("thumb") or f"asset_{aid}.png"
    await asyncio.to_thread((GALLERY3D_DIR / name).write_bytes, raw)
    rec["thumb"] = name
    await asyncio.to_thread(write_json_atomic, GALLERY3D_DB, recs)
    return web.json_response({"ok": True, "thumb": name})


async def route_3d_delete(request: web.Request) -> web.Response:
    try:
        body = await request.json()
    except Exception:
        return _err("expected JSON body")
    aid = str(body.get("id") or "")
    recs = load_gallery3d()
    rec = next((r for r in recs if r["id"] == aid), None)
    if rec is None:
        return _err("unknown asset", 404)
    for key in ("glb", "thumb", "source"):
        try:
            (GALLERY3D_DIR / rec[key]).unlink(missing_ok=True)
        except OSError:
            pass
    recs = [r for r in recs if r["id"] != aid]
    await asyncio.to_thread(write_json_atomic, GALLERY3D_DB, recs)
    return web.json_response({"ok": True})


async def route_3d(request: web.Request) -> web.Response:
    page = WEB_DIR / "3d.html"
    if not page.exists():
        return _err("web/3d.html is missing", 500)
    return web.FileResponse(page, headers={"Cache-Control": "no-store"})


async def route_job(request: web.Request) -> web.Response:
    studio: Studio = request.app["studio"]
    job = studio.jobs.get(request.match_info["id"])
    if job is None:
        return _err("unknown job", 404)
    return web.json_response(job.public())


async def route_active_job(request: web.Request) -> web.Response:
    """The job a freshly-loaded page should re-attach to: the one running now,
    else the oldest still-queued one. Null when nothing is in flight. This is
    what lets a page switch / reload resume tracking instead of losing the job.
    Registered BEFORE /api/job/{id} so 'active' isn't swallowed as an id."""
    studio: Studio = request.app["studio"]
    job = studio.current
    if job is not None and job.state in ("done", "error", "cancelled"):
        job = None
    if job is None:
        queued = [j for j in studio.jobs.values() if j.state == "queued"]
        if queued:
            job = min(queued, key=lambda j: j.created)
    return web.json_response({"job": job.public() if job else None})


async def route_cancel(request: web.Request) -> web.Response:
    studio: Studio = request.app["studio"]
    job = studio.jobs.get(request.match_info["id"])
    if job is None:
        return _err("unknown job", 404)
    if job.state in ("done", "error", "cancelled"):
        return web.json_response({"ok": True, "state": job.state})
    job.cancelled = True
    if job.state == "queued":
        job.state = "cancelled"
        job.phase = "cancelled"
    return web.json_response({"ok": True})


async def route_engine_stop(request: web.Request) -> web.Response:
    studio: Studio = request.app["studio"]
    if studio.current is not None:
        return _err("a job is running; cancel it before stopping the engine", 409)
    if studio.engine and studio.engine.spawned:
        await studio.engine.shutdown()
        return web.json_response({"ok": True, "engine": "off"})
    return web.json_response({"ok": False,
                              "engine": "running",
                              "note": "engine was started outside Flux Studio; leaving it alone"})


async def route_engine_start(request: web.Request) -> web.Response:
    """Wake the engine on demand (non-blocking; status flips to starting)."""
    studio: Studio = request.app["studio"]
    eng = studio.engine
    if eng is None:
        return _err("engine not initialised", 500)
    studio.last_active = time.monotonic()   # don't idle-park right after waking
    if eng.state == "running":
        return web.json_response({"ok": True, "engine": "running"})
    if eng.state == "starting":
        return web.json_response({"ok": True, "engine": "starting"})
    if eng.state == "off" and eng.port_open():
        eng.state = "running"   # user's own ComfyUI is already up
        return web.json_response({"ok": True, "engine": "running"})

    async def _wake() -> None:
        try:
            await eng.ensure()
            log.info("engine woken via /api/engine/start")
        except Exception as exc:
            eng.state = "off"
            log.warning("engine wake failed: %s", exc)

    asyncio.create_task(_wake())
    return web.json_response({"ok": True, "engine": "starting"})


def _save_result(data: bytes, dest: Path) -> tuple[str, int, int]:
    """Write a result image + preview off the event loop."""
    dest.write_bytes(data)
    return make_thumb(data, dest), *png_size(data)


def _prune_stale_uploads() -> None:
    """Reference uploads pile up in ComfyUI's input dir; drop old ones."""
    cutoff = time.time() - 86400
    try:
        for f in (COMFY_ROOT / "input").glob("studio_*"):
            try:
                if f.stat().st_mtime < cutoff:
                    f.unlink(missing_ok=True)
            except OSError:
                pass
    except OSError:
        pass


def _backfill_thumbs_sync() -> None:
    """Give older gallery entries a grid thumbnail (runs off the event loop)."""
    _prune_stale_uploads()
    records = load_gallery()
    changed = False
    for rec in records:
        if rec.get("thumb"):
            continue
        src = GALLERY_DIR / rec.get("file", "")
        try:
            rec["thumb"] = make_thumb(src.read_bytes(), src)
            changed = True
        except OSError:
            pass
    if changed:
        save_gallery(records)


# ------------------------------------------------------------------- app ---
def build_app() -> web.Application:
    app = web.Application(client_max_size=MAX_BODY_MB * 1024 * 1024)
    app.router.add_get("/", route_index)
    app.router.add_get("/gallery/{name}", route_gallery_file)
    app.router.add_get("/api/status", route_status)
    app.router.add_get("/api/gallery", route_gallery)
    app.router.add_get("/3d", route_3d)
    app.router.add_post("/api/generate", route_generate)
    app.router.add_post("/api/3d/generate", route_generate_3d)
    app.router.add_get("/api/3d/status", route_3d_status)
    app.router.add_post("/api/3d/download", route_3d_download)
    app.router.add_get("/api/3d/gallery", route_3d_gallery)
    app.router.add_post("/api/3d/thumb", route_3d_thumb)
    app.router.add_post("/api/3d/delete", route_3d_delete)
    app.router.add_get("/gallery3d/{name}", route_gallery3d_file)
    app.router.add_get("/vendor/{path:.*}", route_vendor)
    app.router.add_get("/api/job/active", route_active_job)   # before {id}!
    app.router.add_get("/api/job/{id}", route_job)
    app.router.add_post("/api/job/{id}/cancel", route_cancel)
    app.router.add_post("/api/engine/stop", route_engine_stop)
    app.router.add_post("/api/engine/start", route_engine_start)

    studio = Studio()
    app["studio"] = studio

    async def start(_app):
        studio.session = ClientSession(timeout=ClientTimeout(total=600))
        studio.engine = Engine(studio.session)
        GALLERY_DIR.mkdir(parents=True, exist_ok=True)
        TMP_DIR.mkdir(parents=True, exist_ok=True)
        _app["ws_task"] = asyncio.create_task(studio._ws_relay())
        _app["worker_task"] = asyncio.create_task(studio._worker())
        _app["idle_task"] = asyncio.create_task(studio._idle_watch())
        asyncio.create_task(asyncio.to_thread(_backfill_thumbs_sync))
        asyncio.create_task(asyncio.to_thread(compute_model_mb))
        log.info("Flux Studio ready on http://127.0.0.1:%d (idle park after %ss)",
                 STUDIO_PORT, IDLE_HOLD_S)

    async def stop(_app):
        tasks = (_app["ws_task"], _app["worker_task"], _app["idle_task"])
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if studio.session:
            await studio.session.close()
        if studio.engine:
            await studio.engine.shutdown()

    app.on_startup.append(start)
    app.on_cleanup.append(stop)
    return app


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [
        logging.FileHandler(LOG_DIR / "studio.log", encoding="utf-8")]
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler(sys.stderr))
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=handlers)
    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    try:
        web.run_app(build_app(), host="127.0.0.1", port=STUDIO_PORT,
                    print=None, shutdown_timeout=8)
    finally:
        PID_FILE.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
