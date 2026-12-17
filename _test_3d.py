"""Backend-only end-to-end test: image -> TRELLIS.2 draft -> GLB in gallery3d."""
import base64, json, time, urllib.request, urllib.error, sys
from pathlib import Path

BASE = "http://127.0.0.1:8777"
IMG = Path(r"C:\Users\louis\Documents\Strata\Image Generation\flux-studio\nian-cat.png")

def post(path, obj):
    req = urllib.request.Request(BASE + path, data=json.dumps(obj).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())

def get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return json.loads(r.read().decode())

raw = IMG.read_bytes()
dataurl = "data:image/png;base64," + base64.b64encode(raw).decode()
print(f"image: {len(raw)} bytes -> data URL {len(dataurl)} chars", flush=True)

# status snapshot (must NOT wake engine)
st = get("/api/3d/status")
print(f"status: engine={st['engine']} all_present={st['all_present']} "
      f"birefnet={st['birefnet_present']} gpu_free={st['gpu_free_mb']}", flush=True)

fid = sys.argv[1] if len(sys.argv) > 1 else "draft"
print(f"fidelity: {fid}", flush=True)
resp = post("/api/3d/generate", {"image": dataurl, "fidelity": fid,
                                 "seed": -1, "remove_bg": True})
jid = resp["job_id"]
print(f"queued job {jid}", flush=True)

t0 = time.time()
last_phase = None
while True:
    time.sleep(2)
    j = get(f"/api/job/{jid}")
    state, phase, prog = j["state"], j["phase"], j["progress"]
    if phase != last_phase:
        print(f"[{time.time()-t0:6.1f}s] state={state} phase={phase} "
              f"progress={prog if prog is None else round(prog,3)}", flush=True)
        last_phase = phase
    if state in ("done", "error", "cancelled"):
        print(f"FINAL state={state}", flush=True)
        if j.get("error"):
            print("ERROR:", j["error"], flush=True)
        if j.get("asset"):
            a = j["asset"]
            print("ASSET:", json.dumps({k: a[k] for k in
                  ("id","glb","fidelity","faces","verts","size_mb","seed","remove_bg")}), flush=True)
            glb = Path(r"C:\Users\louis\Documents\Strata\Image Generation\flux-studio\gallery3d") / a["glb"]
            print(f"GLB on disk: {glb.exists()} ({glb.stat().st_size if glb.exists() else 0} bytes)", flush=True)
        sys.exit(0 if state == "done" else 1)
    if time.time() - t0 > 600:
        print("TIMEOUT after 600s", flush=True)
        sys.exit(2)