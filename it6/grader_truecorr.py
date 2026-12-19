# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
# SPDX-License-Identifier: MIT
"""
Gate-0 TRUE correspondence grader (CPU, numpy/trimesh/scipy only).

The Iteration-4 stitch wall: a jaw edit changes decoded occupancy, so the edited
decode has a DIFFERENT vertex set than the neutral decode (787,615 vs 785,333 v on
disk). A correspondence built on the neutral decode and reused by vertex index is
invalid; nearest-surface pullback in DEFORMED space collapsed to 15.9 mm because a
frozen-neutral vertex finds the nearest point on the open-jaw surface, not the
anatomical match.

The fix graded here (the "attribute-carried id field"): a smooth 3-channel id
coordinate = ANNY NEUTRAL REST POSITION is baked into the texture attribute at
encode time, so every decoded vertex carries its ANNY-rest coordinate. To grade per
ANNY vertex we invert that map:

    1. Re-embed the decoded mesh in id space: vertices := ID_dec, faces := F_dec.
    2. For each ANNY rest vertex r_i, find the closest point on that id-space mesh
       -> a triangle + barycentric weights. This is nearest-point in REST/ID space
       (a stable common frame), which is legitimate -- unlike It4's nearest-point in
       the deformed surface.
    3. Apply those weights to the decoded POSITIONS of the same triangle -> the
       decoded position that corresponds to ANNY vertex i.
    4. Compare to the faceunit .target position -> a TRUE per-vertex mm error.

mm = normalized-frame distance / scale * 1000 (scale from a3d_nb.normalize_to_cube).

Controls (frontier-learning calibration, must all resolve before a grade counts):
  * id-shuffle  -> permuted id labels MUST fail (catches a corr that passes any map)
  * similarity  -> a planted scale/rot/trans is recovered (umeyama scale reported)
  * identity-as-edit -> neutral mesh labelled "jaw open" MUST reject (jaw_moved<3mm)
"""
from __future__ import annotations
import numpy as np
import trimesh
from scipy.spatial import cKDTree


def _rms(x):
    x = np.asarray(x)
    return float(np.sqrt((x ** 2).mean())) if x.size else float("nan")


def id_correspondence(P_dec, ID_dec, F_dec, r_anny):
    """Return (pred_pos [N,3], id_residual_mm_frame [N]) for each ANNY rest vertex.

    pred_pos[i] = decoded position corresponding to ANNY rest vertex r_anny[i], via
    closest-point-in-id-space barycentric transfer.
    """
    P_dec = np.asarray(P_dec, np.float64)
    ID_dec = np.asarray(ID_dec, np.float64)
    F_dec = np.asarray(F_dec, np.int64)
    r_anny = np.asarray(r_anny, np.float64)

    id_mesh = trimesh.Trimesh(vertices=ID_dec, faces=F_dec, process=False)
    pq = trimesh.proximity.ProximityQuery(id_mesh)
    closest, dist, tri_id = pq.on_surface(r_anny)
    tris_id = ID_dec[F_dec[tri_id]]                # [N,3,3]
    with np.errstate(invalid="ignore", divide="ignore"):
        bary = trimesh.triangles.points_to_barycentric(tris_id, closest)  # [N,3]
    # 8-bit id quantization collapses nearby id verts, giving DEGENERATE id-space
    # triangles -> NaN/ill-posed barycentrics. Repair by falling back to the nearest
    # of the triangle's three id vertices (a valid vertex-level transfer). G0-repr's
    # mm error then reflects the real quantum, not a NaN.
    bad = ~np.isfinite(bary).all(axis=1) | (np.abs(bary.sum(axis=1) - 1.0) > 1e-3)
    if bad.any():
        d2 = ((tris_id[bad] - closest[bad][:, None, :]) ** 2).sum(-1)   # [K,3]
        onehot = np.zeros((bad.sum(), 3))
        onehot[np.arange(bad.sum()), d2.argmin(axis=1)] = 1.0
        bary = bary.copy()
        bary[bad] = onehot
    tris_pos = P_dec[F_dec[tri_id]]                # [N,3,3]
    pred = (bary[:, :, None] * tris_pos).sum(axis=1)                   # [N,3]
    return pred, dist


def umeyama(src, dst):
    """similarity (s, R, t) mapping src->dst (Umeyama 1991), reflection-guarded."""
    src = np.asarray(src, np.float64); dst = np.asarray(dst, np.float64)
    n = len(src); mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    cov = D.T @ S / n
    U, d, Vt = np.linalg.svd(cov)
    Sgn = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        Sgn[-1, -1] = -1
    Rm = U @ Sgn @ Vt
    s = float((d * np.diag(Sgn)).sum() / ((S ** 2).sum() / n))
    t = mu_d - s * Rm @ mu_s
    return s, Rm, t


def grade(P_dec, ID_dec, F_dec, scale, Vneutral, Vtarget,
          moved_idx, kept_idx, label="", moved_min_mm=3.0, bar_mm=1.0):
    """Full Gate-0 / Milestone-A verifiable grade through the TRUE correspondence.

    P_dec, ID_dec, F_dec : decoded positions, baked id (ANNY rest), faces.
    scale                : normalize_to_cube scale (mm = dist/scale*1000).
    Vneutral, Vtarget    : ANNY neutral and faceunit-posed rest-topology verts.
    moved_idx, kept_idx  : PER-LEVEL region this faceunit moves, and its complement
                           (data_build.moved_region_from_target). For jawOpen these
                           are the jaw / non-jaw masks; for browInnerUp the brow / rest.
    moved_min_mm         : per-level 'it actually moved' guard (jawOpen 3.0; smaller
                           shapes pin a smaller guard in levels.json).
    """
    pred, id_res = id_correspondence(P_dec, ID_dec, F_dec, Vneutral)
    mm = lambda a, b: np.linalg.norm(np.asarray(a) - np.asarray(b), axis=1) / scale * 1000.0

    jaw_rms = _rms(mm(pred[moved_idx], Vtarget[moved_idx]))
    src_kept = _rms(mm(pred[kept_idx], Vneutral[kept_idx]))
    jaw_moved = _rms(mm(pred[moved_idx], Vneutral[moved_idx]))
    # diagnostic: It1 both-ways GT<->surface distance to split geometry vs corr error
    dec_tree = cKDTree(np.asarray(P_dec, np.float64))
    gt2surf = _rms(dec_tree.query(np.asarray(Vtarget, np.float64))[0] * scale ** 0 / scale * 1000.0)

    verdict = (jaw_rms <= bar_mm) and (src_kept <= bar_mm) and (jaw_moved >= moved_min_mm)
    return dict(
        label=label, verdict="PASS" if verdict else "REJECT",
        moved_region_rms_mm=round(jaw_rms, 4), source_kept_mm=round(src_kept, 4),
        moved_from_neutral_mm=round(jaw_moved, 4),
        id_residual_frame_p90=round(float(np.percentile(id_res, 90)), 6),
        diag_gt_to_decsurface_mm=round(gt2surf, 4),
    )


# -- calibration controls -------------------------------------------------------
def control_id_shuffle(P_dec, ID_dec, F_dec, scale, Vneutral, Vtarget, moved_idx, kept_idx):
    """Permuting the id labels must DESTROY the correspondence (grade REJECT)."""
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(ID_dec))
    g = grade(P_dec, ID_dec[perm], F_dec, scale, Vneutral, Vtarget, moved_idx, kept_idx,
              label="id_shuffle")
    return g, (g["verdict"] == "REJECT")


def control_similarity(P_dec, ID_dec, F_dec, scale, Vneutral, Vtarget, moved_idx, kept_idx,
                       s=1.07, deg=5.0):
    """A planted similarity on the decoded positions must be recovered by umeyama
    (reported scale ~= planted scale). Confirms the grader measures real geometry,
    not an alignment artifact."""
    th = np.deg2rad(deg)
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    P2 = (s * (R @ np.asarray(P_dec, np.float64).T).T) + np.array([0.01, -0.02, 0.03])
    pred, _ = id_correspondence(P2, ID_dec, F_dec, Vneutral)
    pred0, _ = id_correspondence(P_dec, ID_dec, F_dec, Vneutral)
    # umeyama(original -> planted) recovers the planted similarity scale.
    s_rec, _, _ = umeyama(pred0, pred)
    return dict(planted_scale=s, recovered_scale=round(s_rec, 4)), abs(s_rec - s) < 0.02


def control_identity_as_edit(P_neutral, ID_dec, F_dec, scale, Vneutral, Vtarget,
                             moved_idx, kept_idx):
    """Neutral decode labelled as the edit must REJECT (moved < moved_min)."""
    g = grade(P_neutral, ID_dec, F_dec, scale, Vneutral, Vtarget, moved_idx, kept_idx,
              label="identity_as_edit")
    return g, (g["verdict"] == "REJECT")


def quantize_id_uint8(id01):
    """Single 8-bit channel round-trip (tex = pbr_attr/255). Over the 244.5 mm head
    the quantum is ~0.96 mm -- nearly the whole 1.0 mm budget -- so this FAILS the bar
    and is kept only as the documented caveat; the id uses coarse+fine below."""
    q = np.clip(np.round(np.asarray(id01) * 255.0), 0, 255).astype(np.uint8)
    return q.astype(np.float64) / 255.0


def encode_id_coarse_fine(id01):
    """Pack id in [0,1]^3 into the 6 tex channels at ~0.004 mm effective precision:
    coarse xyz (8-bit) in base_color(3), fine residual xyz (8-bit) in
    metallic/roughness/alpha(3). This is the design doc's resolution of the 8-bit
    quantum (sub-0.1 mm) with FULL-HEAD coverage -- no jaw-clamp, so source-kept stays
    well defined. Returns a [N,6] attribute in [0,1]."""
    id01 = np.clip(np.asarray(id01, np.float64), 0, 1)
    coarse = np.round(id01 * 255.0) / 255.0
    resid = (id01 - coarse) * 255.0            # in [-0.5, 0.5]
    fine = np.clip(resid + 0.5, 0, 1)          # -> [0,1]
    fine_q = np.round(fine * 255.0) / 255.0
    return np.concatenate([coarse, fine_q], axis=1)


def decode_id_coarse_fine(attr6):
    """Invert encode_id_coarse_fine -> id in [0,1]^3."""
    attr6 = np.asarray(attr6, np.float64)
    coarse, fine = attr6[:, :3], attr6[:, 3:6]
    resid = (fine - 0.5) / 255.0
    return np.clip(coarse + resid, 0, 1)
