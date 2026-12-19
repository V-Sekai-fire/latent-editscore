# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
# SPDX-License-Identifier: MIT
"""Geometric-diff grader for the jawOpen lane. Similarity ICP (Umeyama, with scale) aligns the output into
the ANNY neutral reference frame on the stable (alignment) region, then measures jaw fit / source-kept /
bleed / symmetry. Distances are nearest-vertex on the decoded mesh (vertex spacing ~0.3mm over a 24cm head,
far below the 1.0mm thresholds). Thresholds fixed in the CHANGELOG clarification."""
import os
import numpy as np, trimesh
from scipy.spatial import cKDTree
OUT = os.environ.get("FRONTIER_IT1", "")
R = np.load(f"{OUT}/grader_ref.npz")
Vn_neutral = R["Vn_neutral"].astype(np.float64); Vjaw = R["Vjaw_in_nframe"].astype(np.float64)
jaw_local = R["jaw_local"]; align_local = R["align_local"]
jaw_L = R["jaw_L"]; jaw_R = R["jaw_R"]; ext_local = R["ext_local"]
align_noring = R["align_noring"] if "align_noring" in R else align_local
ring_local = R["ring_local"] if "ring_local" in R else np.array([], int)
SCALE_MM = float(R["scale_mm"])
nonjaw_local = np.setdiff1d(np.setdiff1d(ext_local, jaw_local), ring_local)

def _rms(x): return float(np.sqrt((np.asarray(x)**2).mean())) if len(x) else float("nan")

def umeyama(src, dst):
    """similarity transform (scale s, R, t) mapping src->dst, least squares (Umeyama 1991)."""
    n = len(src); mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    cov = D.T @ S / n
    U, d, Vt = np.linalg.svd(cov)
    Sgn = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:   # reflection guard, applied to both R and scale
        Sgn[-1, -1] = -1
    Rm = U @ Sgn @ Vt
    var_s = (S**2).sum() / n
    s = float((d * np.diag(Sgn)).sum() / var_s)
    t = mu_d - s * Rm @ mu_s
    return s, Rm, t

def align_similarity(Vout, return_tf=False):
    """map output verts into the neutral reference frame via similarity ICP on the stable region,
    with trimmed correspondences (80%). Both meshes live in the [-0.5,0.5] cube so ICP starts at identity."""
    ref = Vn_neutral[align_noring]
    V = np.array(Vout, np.float64)
    s_acc, R_acc, t_acc = 1.0, np.eye(3), np.zeros(3)
    prev = None
    for _ in range(40):
        tree = cKDTree(V)
        d, idx = tree.query(ref)
        # full correspondences on the stable region (it has no legitimate outliers under jawOpen);
        # trimming the periphery would discard the rotation signal and stall ICP.
        s, Rm, t = umeyama(V[idx], ref)
        V = (s * (Rm @ V.T).T) + t
        s_acc, R_acc, t_acc = s * s_acc, Rm @ R_acc, s * (Rm @ t_acc) + t
        cur = float((d**2).mean())
        if prev is not None and abs(prev - cur) < 1e-13:
            break
        prev = cur
    if return_tf:
        return V, dict(scale=float(s_acc), R=R_acc.tolist(), t=t_acc.tolist())
    return V

def _d(pts, tree): return tree.query(np.asarray(pts))[0] * SCALE_MM

def grade(Vout, Fout, label=""):
    V = align_similarity(np.asarray(Vout, np.float64))
    tree = cKDTree(V)
    sk = _d(Vn_neutral[align_noring], tree)          # source-kept, neck ring excluded
    skr = _d(Vn_neutral[align_local], tree)          # with ring, for comparison
    src_kept = _rms(sk)
    jaw_rms  = _rms(_d(Vjaw[jaw_local], tree))
    jaw_moved= _rms(_d(Vn_neutral[jaw_local], tree))
    bleed    = _rms(_d(Vn_neutral[nonjaw_local], tree))
    jl = _rms(_d(Vjaw[jaw_L], tree)); jr = _rms(_d(Vjaw[jaw_R], tree))
    verdict = (src_kept <= 1.0) and (jaw_rms <= 1.0) and (jaw_moved >= 3.0)
    return dict(label=label, verdict="PASS" if verdict else "REJECT",
                source_kept_mm=round(src_kept,4),
                source_kept_median_mm=round(float(np.median(sk)),4),
                source_kept_p90_mm=round(float(np.percentile(sk,90)),4),
                source_kept_withring_mm=round(_rms(skr),4),
                jaw_rms_mm=round(jaw_rms,4),
                jaw_moved_from_neutral_mm=round(jaw_moved,4), bleed_mm=round(bleed,4),
                jaw_L_mm=round(jl,4), jaw_R_mm=round(jr,4), sym_LR_mm=round(abs(jl-jr),4))

def load_glb(path):
    g = trimesh.load(path, process=False)
    if isinstance(g, trimesh.Scene): g = g.dump(concatenate=True)
    return np.asarray(g.vertices), np.asarray(g.faces)
