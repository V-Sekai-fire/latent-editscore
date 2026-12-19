# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
# SPDX-License-Identifier: MIT
"""Phase A: ANNY neutral head export + ground-truth .target deltas.
Trusted repo code (anny on the drive). Writes head GLB + head vertex set + delta report."""
import os, sys, json
sys.path.insert(0, os.environ["ANNY_ROOT"])  # naver/anny checkout src dir
import numpy as np, torch, trimesh, yaml
import anny
from anny.face_segmentation import get_face_segmentation_mask

OUT = os.environ.get("FRONTIER_IT1", "")
ANNY_DATA = os.path.join(os.environ["ANNY_ROOT"], "anny", "data")

m = anny.Anny(local_changes="default", facial_actions="all").to(dtype=torch.float32)
faces = np.asarray(m.faces)
nb = m.bone_count

def forward(facial_actions=None):
    pose = torch.eye(4)[None, None].repeat(1, nb, 1, 1)
    pheno = {k: 0.5 for k in m.phenotype_labels}
    out = m(pose_parameters=pose, phenotype_kwargs=pheno,
            local_changes_kwargs={}, facial_actions=facial_actions or {})
    return out["vertices"].squeeze(0).detach().cpu().numpy()

# --- neutral mesh ---
V0 = forward(None)
print("full body bbox dims (m):", (V0.max(0) - V0.min(0)))
print("full body n_verts:", V0.shape[0])

# --- head face mask (external skin) and cavity exclusions ---
head_fmask = get_face_segmentation_mask(m, ["head"])
head_faces = faces[head_fmask]
head_vids = np.unique(head_faces.reshape(-1))
# cavity/internal verts to exclude from the measurement vertex set
cavity_labels = ["mouth_cavity", "tongue", "eye_cavity.R", "eye_cavity.L",
                 "eye_back.L", "eye_back.R"]
cav_fmask = get_face_segmentation_mask(m, cavity_labels)
cav_vids = np.unique(faces[cav_fmask].reshape(-1)) if cav_fmask.any() else np.array([], dtype=int)
head_ext_vids = np.setdiff1d(head_vids, cav_vids)
print("head faces:", head_fmask.sum(), "head verts:", len(head_vids),
      "cavity verts:", len(cav_vids), "head ext verts:", len(head_ext_vids))

Vh = V0[head_vids]
print("head crop bbox dims (m):", (Vh.max(0) - Vh.min(0)),
      "-> longest side mm:", float((Vh.max(0) - Vh.min(0)).max()) * 1000)

# --- textured head GLB (remap faces to local vertex indices) ---
remap = -np.ones(V0.shape[0], dtype=np.int64); remap[head_vids] = np.arange(len(head_vids))
head_faces_local = remap[head_faces]
# simple vertex color so the GLB carries a non-flat texture-ish attr (neutral grey, slight gradient)
tm = trimesh.Trimesh(vertices=Vh, faces=head_faces_local, process=False)
# give it a plain base color material (grey) so o_voxel texture volume is defined
tm.visual = trimesh.visual.TextureVisuals(
    material=trimesh.visual.material.PBRMaterial(baseColorFactor=[180,180,180,255],
                                                 metallicFactor=0.0, roughnessFactor=0.7))
tm.export(f"{OUT}/anny_head_neutral.glb")
np.save(f"{OUT}/head_vids.npy", head_vids)
np.save(f"{OUT}/head_ext_vids.npy", head_ext_vids)
np.save(f"{OUT}/V0_full.npy", V0)
print("wrote anny_head_neutral.glb")

# --- .target deltas: forward-pass method (authoritative, in ANNY output frame) ---
labels = list(m.facial_action_labels)
rows = []
for lab in labels:
    Vj = forward({lab: 1.0})
    d = np.linalg.norm(Vj - V0, axis=1)           # per-vertex displacement over ALL verts
    dh = d[head_ext_vids]                          # restricted to head-ext verts
    rows.append(dict(label=lab,
                     max_mm=float(d.max()) * 1000,
                     max_mm_headext=float(dh.max()) * 1000,
                     nverts_moved=int((d > 1e-6).sum())))

# cross-check jawOpen against raw .target file (indices + displacement norms)
def raw_target_max_mm(name):
    path = f"{ANNY_DATA}/faceunits01/targets/faceunits/{name}.target"
    disp = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 4:
                disp.append([float(p[1]), float(p[2]), float(p[3])])
    disp = np.asarray(disp)
    return float(np.linalg.norm(disp, axis=1).max()), len(disp)

for nm in ["jawOpen", "mouthFunnel"]:
    try:
        rmx, nraw = raw_target_max_mm(nm)
        print(f"RAW .target {nm}: max_norm={rmx:.5f} (file units), nverts={nraw}")
    except Exception as e:
        print("raw target err", nm, e)

rows_sorted = sorted(rows, key=lambda r: r["max_mm"])
report = dict(
    head_crop_longest_side_m=float((Vh.max(0) - Vh.min(0)).max()),
    head_n_verts=int(len(head_vids)),
    head_ext_n_verts=int(len(head_ext_vids)),
    deltas=rows,
)
json.dump(report, open(f"{OUT}/anny_target_deltas.json", "w"), indent=1)

# print summary: jaw + smallest lip/cheek
print("\n=== facial action max displacement (forward-pass, mm) ===")
for r in sorted(rows, key=lambda r: -r["max_mm"])[:3]:
    print(f"  LARGEST {r['label']}: max={r['max_mm']:.3f} mm (headext {r['max_mm_headext']:.3f})")
lipcheek = [r for r in rows if any(t in r["label"].lower() for t in ["lip","cheek","mouth","funnel","nostril","nose"])]
print("--- lip/cheek/mouth family, ascending ---")
for r in sorted(lipcheek, key=lambda r: r["max_mm"])[:8]:
    print(f"  {r['label']}: max={r['max_mm']:.3f} mm (headext {r['max_mm_headext']:.3f})")
print("jawOpen:", [r for r in rows if r["label"]=="jawOpen"])
print("DONE_PHASE_A")
