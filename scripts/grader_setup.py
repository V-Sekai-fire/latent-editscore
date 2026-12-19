# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
# SPDX-License-Identifier: MIT
"""Build grader reference: regions from ANNY jawOpen deltas, GT meshes in the neutral reference frame,
and the self-normalized control input meshes (neutral, jawOpen=P1, browInnerUp=c). No GPU."""
import os, sys, numpy as np, torch
sys.path.insert(0, os.environ["ANNY_ROOT"])  # naver/anny checkout src dir
import anny
from anny.face_segmentation import get_face_segmentation_mask
OUT = os.environ.get("FRONTIER_IT1", "")

m = anny.Anny(local_changes="default", facial_actions="all").to(dtype=torch.float32)
faces = np.asarray(m.faces); nb = m.bone_count

def fwd(fa=None):
    pose = torch.eye(4)[None, None].repeat(1, nb, 1, 1)
    pheno = {k: 0.5 for k in m.phenotype_labels}
    return m(pose_parameters=pose, phenotype_kwargs=pheno, local_changes_kwargs={},
             facial_actions=fa or {})["vertices"].squeeze(0).detach().cpu().numpy()

V0 = fwd(None)
Vjaw = fwd({"jawOpen": 1.0})
Vbrow = fwd({"browInnerUp": 1.0})

hf = get_face_segmentation_mask(m, ["head"]); head_faces = faces[hf]
head_vids = np.unique(head_faces.reshape(-1))
cav = get_face_segmentation_mask(m, ["mouth_cavity","tongue","eye_cavity.R","eye_cavity.L","eye_back.L","eye_back.R"])
cav_vids = np.unique(faces[cav].reshape(-1)) if cav.any() else np.array([],int)
ext_vids = np.setdiff1d(head_vids, cav_vids)
remap = -np.ones(V0.shape[0], np.int64); remap[head_vids] = np.arange(len(head_vids))
head_faces_local = remap[head_faces]
ext_local = remap[ext_vids]  # local indices (into head_vids) of head-ext verts

def normc(V):  # center+scale by own bbox -> [-0.5,0.5] cube (dump rule)
    mn, mx = V.min(0), V.max(0); c = (mn+mx)/2; s = 0.99999/max((mx-mn).max(),1e-8)
    return ((V-c)*s).astype(np.float32), c, float(s)

# reference frame = neutral self-normalization
Vn_neutral, cN, sN = normc(V0[head_vids])
# jawOpen GT placed in the NEUTRAL reference frame (same c,s -> displacement preserved)
Vjaw_in_nframe = ((Vjaw[head_vids]-cN)*sN).astype(np.float32)
# per head-ext vertex jawOpen delta in mm (native meters)
jaw_delta_mm = np.linalg.norm(Vjaw[ext_vids]-V0[ext_vids], axis=1)*1000.0
jaw_local = ext_local[jaw_delta_mm > 1.0]       # jaw region (moves)
align_local = ext_local[jaw_delta_mm < 0.1]     # alignment region (stable)
# L/R split of jaw region by x sign in neutral frame
jaw_x = Vn_neutral[jaw_local][:,0]
jaw_L = jaw_local[jaw_x > 0]; jaw_R = jaw_local[jaw_x < 0]

scale_mm = 1000.0 / sN  # 1 normalized unit -> mm (==244.5)
print(f"head_ext {len(ext_local)} jaw {len(jaw_local)} align {len(align_local)} "
      f"jaw_L {len(jaw_L)} jaw_R {len(jaw_R)} scale_mm {scale_mm:.3f}")
print(f"jaw_delta over jaw region: mean {jaw_delta_mm[jaw_delta_mm>1].mean():.2f}mm max {jaw_delta_mm.max():.2f}mm")

# neck-cut boundary ring of the head submesh (open edges = used by one face), to exclude from alignment
_F = head_faces_local
_e = np.sort(np.concatenate([_F[:, [0, 1]], _F[:, [1, 2]], _F[:, [2, 0]]], axis=0), axis=1)
_uniq, _cnt = np.unique(_e, axis=0, return_counts=True)
_bverts = np.unique(_uniq[_cnt == 1])                      # boundary verts (neck hole, eye/mouth rims)
_z = Vn_neutral[:, 2]                                      # neck hole = lowest-z boundary band
_neck = _bverts[_z[_bverts] < np.percentile(_z[_bverts], 60)]
ring_local = np.intersect1d(_neck, ext_local)
align_noring = np.setdiff1d(align_local, ring_local)
print(f"boundary verts {len(_bverts)} neck-ring (ext) {len(ring_local)} align_noring {len(align_noring)}")

# nose direction check: centroid of noseSneer-moved verts vs head centre (native frame)
Vnose = fwd({"noseSneerLeft": 1.0})
_moved = np.linalg.norm(Vnose[head_vids]-V0[head_vids], axis=1) > 1e-4
_nose_c = V0[head_vids][_moved].mean(0); _head_c = V0[head_vids].mean(0)
print(f"nose centroid - head centre (native m) = {(_nose_c-_head_c).round(4)}  (axis of max |.| is the facing axis)")

# control INPUT meshes (self-normalized on own bbox), for the null lane
Vn_jaw_self, _, sJ = normc(Vjaw[head_vids])          # P1: jawOpen self-norm (taller) -> tests scale ICP
Vn_brow_ref = ((Vbrow[head_vids]-cN)*sN).astype(np.float32)  # c: brow in reference frame

np.savez(f"{OUT}/grader_ref.npz",
         Vn_neutral=Vn_neutral, Vjaw_in_nframe=Vjaw_in_nframe, head_faces_local=head_faces_local,
         ext_local=ext_local, jaw_local=jaw_local, align_local=align_local,
         jaw_L=jaw_L, jaw_R=jaw_R, scale_mm=np.float64(scale_mm), sN=np.float64(sN), sJ=np.float64(sJ),
         Vn_jaw_self=Vn_jaw_self, Vn_brow_ref=Vn_brow_ref,
         ring_local=ring_local, align_noring=align_noring)
print("wrote grader_ref.npz  sJ(jawOpen self-scale)=%.4f sN=%.4f ratio=%.4f" % (sJ, sN, sJ/sN))
