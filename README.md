# Flux Studio ✨

A clean, optimized local platform for generating pictures with the installed
**FLUX.2 Klein Base 4B** model (via your existing ComfyUI at
`C:\Users\louis\ComfyUI`). It runs *alongside* everything else on the machine:

* **Prompt → image** (text-to-image)
* **Prompt + pictures → image** (up to **4 reference pictures** guide the generation)
* **3D asset sheets** (`/3d`): multi-angle snapshots of an object from one picture —
  front/back/sides/top/bottom/3-4 — plus **multi-part assets** (doors, sliding doors,
  character arms…) with per-part angle sets, ready to assemble in Blender.
* Hover any setting for an explanation (tooltips), cute animated loading bar with
  live progress, gallery, seed control, batches.

## Screenshots

**Home — Flux image generation**

![Flux Studio home — prompt, controls and gallery](assets/home.png)

**3D Studio — TRELLIS 2 image-to-3D asset generator**

![Flux Studio 3D Studio — generator panel, stage and asset library](assets/3d.png)

Everything the platform creates lives in this folder:

```
flux-studio\
├── Flux Studio.exe   ← double-click this: joins the site, starts the server only if needed
├── launcher.cs       source of the exe (rebuild: see "Rebuilding the exe")
├── server.py         the whole backend (async aiohttp, no extra dependencies)
├── web\index.html    the main frontend (single file, works offline)
├── web\3d.html       the 3D asset page (single file, works offline)
├── start.bat         same as the exe but from a console-free script
├── stop.bat          stop platform + the engine it started
├── gallery\          generated images + index.json (auto-pruned to 300)
├── logs\             studio.log (platform) + comfy.log (engine)
└── tmp\              reference-image uploads + engine output dir
```

## How it works

1. **Flux Studio.exe** (or `start.bat`) checks port 8777. If the server is
   already running it just opens the website; otherwise it starts `server.py`
   hidden, waits for the port, then opens the browser.
2. `server.py` serves the UI on **http://127.0.0.1:8777** and a small JSON API.
3. On the first generation it **auto-starts ComfyUI** (hidden window, port 8188)
   and waits until the engine is ready. If you already run ComfyUI yourself,
   it simply attaches to it and never kills it.
4. **Idle hold:** when the engine has been unused for 5 minutes, Flux Studio
   parks it (frees the VRAM for your other apps). The next generation wakes it
   up automatically. A ComfyUI *you* started yourself is never touched.
   (Test with `FLUX_STUDIO_IDLE_S` environment variable, e.g. `=20`.)
5. Jobs run **one at a time** (GPU friendly). Progress is streamed from
   ComfyUI's websocket → the cute loading bar.
6. Finished images are copied into `gallery\` with metadata and shown in the UI.

## Controls

| Setting | Meaning |
|---|---|
| Resolution | 30 standard sizes: square 512→2048, portrait & landscape up to 21:9 / 9:16 (all ×16 multiples) |
| Steps | 4–40 (20 is the model's sweet spot) |
| Guidance (CFG) | 1–10 (5 default, matches the official Flux.2 Klein blueprint) |
| Realism | 0–100: high = photoreal keywords + anti-cartoon negatives; low = painterly/stylized |
| Look & style | 10 presets: photoreal, cinematic, anime, watercolor, oil, 3D render, pixel art, sketch, neon cyberpunk |
| Negative prompt | things to avoid (blurry, extra fingers…) |
| Seed | `-1` = random; fix a seed to reproduce an image |
| Batch | 1–4 images per click |
| Low VRAM (fp8) | ~half the model memory, slightly faster — **switches on by itself** when the GPU is tight |
| 4K output | upscales the result to ~3840px (lanczos) after generation |

**About 4K:** native 3840px *diffusion* does not fit in the free VRAM of this
GPU (other apps keep ~11–13 GB busy), so the platform generates at the chosen
native size (up to 2048, which is also the model's comfort zone) and then
upscales to ~3840px in one fast lanczos step — the "4K output" tick. The API
also accepts native sizes up to 4096 if you ever want to try.

In **image mode** (a picture is attached) the output follows the picture's own
shape (scaled to ~1 MP automatically), and the 4K tick upscales that result.

## API (for scripting)

```
POST /api/generate   {"prompt","negative","image"(dataURL | [dataURL x4] | null),
                      "width","height","steps","cfg","seed","batch","low_vram",
                      "style","realism","upscale4k"}  -> {"job_id"}
POST /api/3d/generate {"prompt","image"(dataURL|null),"angles"(subset of
                      front/back/left/right/top/bottom/left34/right34),
                      "white_bg","steps","cfg","seed","low_vram",
                      "parts":[{"name","image","angles"|null} x8]}  -> {"job_id"}
GET  /api/job/<id>   -> {"state","progress","phase","error","images":[...]}
POST /api/job/<id>/cancel
GET  /api/gallery    -> newest first
GET  /api/status     -> {"engine","gpu_free_mb","queued","gallery"}
POST /api/engine/start   wake the engine now (non-blocking)
POST /api/engine/stop    park it (only if Flux Studio started it)
GET  /3d             -> the 3D asset page
```

## 3D asset sheets (`/3d`)

Give it one picture of an object (a door, a robot arm, a prop…) and it renders the
same object from every angle you tick — front, back, left, right, top, bottom and
both 3/4 views — all sharing **one seed** so the design stays consistent. No
picture? Fine — the whole set can be generated **from the prompt alone**.

The **🧩 Generate in parts** option splits an asset into named parts (car wheels,
door panels, character arms…). The page **auto-detects the asset type** from your
prompt (CAR / HUMAN / MONSTER / ROBOT / DOOR / GUN / GENERIC — with a manual
override) and shows a checkbox grid of that type's parts. Tick a box and it either
**auto-cuts that region from your reference picture** (adjustable with the ✂ crop
tool) or, with no picture, **generates the part from the prompt** — the backend
renders a base image of the part first, then its angle snapshots from it. Each
part gets its own angle set, and the finished set can be downloaded as a
`manifest.json` for assembling in Blender. Every snapshot is also filed in the
gallery tagged with its asset/part/angle.

The UI has a **⏻ Wake engine** button (top bar) and a little green server
light at the top-right; Generate always works — a parked engine wakes on the
first image automatically.

Example (PowerShell):

```powershell
$b = @{prompt="a tiny dragon sleeping on a stack of books"; steps=20; style="cinematic"; realism=80; upscale4k=$true} | ConvertTo-Json
$j = Invoke-RestMethod -Uri http://127.0.0.1:8777/api/generate -Method Post -Body $b -ContentType "application/json"
Invoke-RestMethod "http://127.0.0.1:8777/api/job/$($j.job_id)"
```

## Notes

* First generation after boot takes longer (models load into VRAM/RAM once,
  then stay cached for fast repeats). After an idle park, expect a ~30–60 s
  wake-up on the next image.
* The engine is only stopped by the idle park, `stop.bat`, and only if Flux
  Studio started it.
* Logs: `logs\studio.log`, `logs\comfy.log`.

## Optimisation pass (v1.1)

Robustness & speed work, verified with live renders:

* **Auto-fp8 guard** — before every job the server checks free VRAM; if it is
  under 4 GB it switches the model to fp8 automatically (logged as
  "auto fp8 engaged"). This keeps big renders (e.g. 2048×1152) stable even
  when other apps hog the GPU, and is the fix for the mid-render crash.
* **64 MB request bodies** — reference pictures up to 15 MB upload cleanly
  (the old 1 MB aiohttp default caused "expected JSON body" errors).
* **Gallery thumbnails** — every image gets a 640 px JPEG (~40 KB vs ~2 MB),
  generated on save and backfilled for old ones; the grid loads thumbs with
  lazy-loading and 1-day cache headers, so the gallery opens instantly.
* **Queue & lifecycle safety** — max 8 queued jobs (then HTTP 429 instead of
  unbounded memory), engine-stop refuses (409) while a job is running, stale
  reference uploads are pruned after 24 h.
* **Event-loop hygiene** — all blocking work (image save, thumbnailing,
  taskkill, gallery writes) runs in worker threads; the UI never stutters.
* **No stray console windows** — helper processes (`nvidia-smi`, `taskkill`)
  run windowless, so the 10-second status poll never flashes a terminal.
* **Frontend** — job polling is a self-rescheduling chain that pauses while
  the tab is hidden and catches up on return; the gallery only rebuilds its
  DOM when the file list actually changed; one delegated click listener for
  the whole grid; the lightbox manages keyboard focus and real alt text;
  clearing a reference frees its multi-MB data URL from memory.

## Usage telemetry (v1.2)

The top-left chip now shows what each generation really costs, measured live:

* **Per generation** — a sampler runs during every job, sampling every 2 s:
  VRAM the generation adds on the GPU (free-memory delta around the job, with
  peak), RAM of the ComfyUI process (`psutil`), and CPU as % of total cores.
  It updates live under the chip, is kept after the job, and is stored per
  image — the lightbox meta shows "VRAM peak … · RAM …" for that picture.
* **Total model** — the combined on-disk size of the three model files
  (UNET + text encoder + VAE, ~11.7 GB on this machine), computed once at
  startup and shown next to the per-gen line.

Note: per-process VRAM from `nvidia-smi` is `[N/A]` on this machine (WDDM
driver), so the GPU figure is the free-memory delta around the job — the part
the generation actually adds.

## Rebuilding the exe

```powershell
& "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /target:winexe `
  /out:"Flux Studio.exe" /r:System.Windows.Forms.dll /r:System.Drawing.dll launcher.cs
```