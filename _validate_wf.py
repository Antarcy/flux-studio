"""Offline validation: build each fidelity's TRELLIS workflow and check every
node class_type + input name against ComfyUI's live /object_info schema."""
import json, sys, urllib.request
sys.path.insert(0, r"C:\Users\louis\Documents\Strata\Image Generation\flux-studio")
import server

with urllib.request.urlopen("http://127.0.0.1:8188/object_info", timeout=30) as r:
    OBJ = json.loads(r.read().decode())

def schema(cls):
    info = OBJ.get(cls)
    if info is None:
        return None
    inp = info.get("input", {}) or {}
    req = set((inp.get("required") or {}).keys())
    opt = set((inp.get("optional") or {}).keys())
    return req, opt

problems = 0
for fid in ("draft", "standard", "high"):
    wf, stages = server.build_trellis_workflow("test.png", fid, 123, True, "jobtest")
    print(f"\n=== fidelity={fid}: {len(wf)} nodes, {len(stages)} stage-mapped ===")
    ids = set(wf)
    for nid, spec in wf.items():
        cls = spec["class_type"]
        sch = schema(cls)
        if sch is None:
            print(f"  [MISSING NODE TYPE] {nid}: {cls}"); problems += 1; continue
        req, opt = sch
        names = req | opt
        for k, v in spec["inputs"].items():
            if k not in names:
                print(f"  [BAD INPUT] {nid} ({cls}).{k} = {v!r}"); problems += 1
            # validate link references
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], int):
                if v[0] not in ids:
                    print(f"  [DANGLING LINK] {nid} ({cls}).{k} -> {v}"); problems += 1
        for k in req:
            if k not in spec["inputs"]:
                print(f"  [MISSING REQUIRED] {nid} ({cls}).{k}"); problems += 1
    # every stage-mapped node must exist ("post" is an internal ref tuple, not a node)
    for nid in stages:
        if nid == "post":
            continue
        if nid not in ids:
            print(f"  [STAGE->MISSING NODE] {nid}"); problems += 1
    print(f"  nodes: {sorted(ids)}")

print("\n" + ("ALL OK — no schema problems" if problems == 0 else f"{problems} PROBLEM(S) FOUND"))
sys.exit(1 if problems else 0)