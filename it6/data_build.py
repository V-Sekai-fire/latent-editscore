# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
# SPDX-License-Identifier: MIT
"""
Milestone-A training-pair builder (GPU-time; CUDA-blocked today, so written to run
on the freed 4090, not now). Grounded in the trusted ANNY repo code (It1
phaseA_anny.py) and the It1 no-Blender encode (a3d_nb.py).

For each (phenotype p, faceunit f, weight w) it produces the supervised pair the
Milestone-A LoRA imitates:

    neutral head at p            --encode--> source (shape_slat, ss_latent)
    same head with {f: w}        --encode--> target (shape_slat, ss_latent)
    condition                     = 52-d ARKit weight vector (one-hot f * w)

Axes (iteration6-latent-editscore.md Stage A1):
  * phenotype = head identity (vary m.phenotype_labels) -- the split axis;
  * intensity = continuous facial-action weight w -- the knob text lacked;
  * faceunit is NOT a split axis for Milestone A (a supervised LoRA can't produce an
    unseen condition; faceunit-holdout is Milestone B).

Per-head cube normalization (It1): the NEUTRAL head's (center, scale) is applied to
BOTH neutral and posed meshes, so the jaw displacement is preserved in the
normalized frame (a per-mesh renormalization would erase it). res 512 -> ~0.48 mm
voxel.

The id field for Gate 0 (ANNY rest coordinate baked in the tex channel) is produced
by ``bake_id_field`` and stored per sample; the tex-flow that must REGENERATE it for
a LoRA output (G0-edit) is trained from these id-baked target tex SLATs. The exact
tex-attribute sampling is the one pinned code-read the design doc flagged; G0-repr
measures the 8-bit tex quantum error explicitly and reports it.

NOTE: token counts / o_voxel dual-grid are read at runtime (CUDA-blocked on CPU);
nothing here hardcodes them.
"""
from __future__ import annotations
import os
import sys
import json
import numpy as np

ANNY_SRC = os.environ.get("ANNY_ROOT", "")  # naver/anny checkout src dir (user-supplied)
IT1_SCRIPTS = os.path.join(os.environ.get("FRONTIER_IT1", ""), "scripts")
ANNY_DATA = os.path.join(ANNY_SRC, "anny", "data") if ANNY_SRC else ""
FACEUNIT_DIR = f"{ANNY_DATA}/faceunits01/targets/faceunits"


def _import_anny():
    if ANNY_SRC not in sys.path:
        sys.path.insert(0, ANNY_SRC)
    import anny
    from anny.face_segmentation import get_face_segmentation_mask
    return anny, get_face_segmentation_mask


class AnnyHeadSource:
    """Trusted ANNY head generator (phaseA_anny.py conventions)."""

    def __init__(self, dtype=None):
        import torch
        anny, seg = _import_anny()
        self.torch = torch
        self.m = anny.Anny(local_changes="default", facial_actions="all").to(
            dtype=dtype or torch.float32)
        self.seg = seg
        self.faces_full = np.asarray(self.m.faces)
        self.nb = self.m.bone_count
        head_fmask = seg(self.m, ["head"])
        self.head_faces = self.faces_full[head_fmask]
        self.head_vids = np.unique(self.head_faces.reshape(-1))
        cav = ["mouth_cavity", "tongue", "eye_cavity.R", "eye_cavity.L",
               "eye_back.L", "eye_back.R"]
        cfm = seg(self.m, cav)
        cav_vids = np.unique(self.faces_full[cfm].reshape(-1)) if cfm.any() else np.array([], int)
        self.head_ext_vids = np.setdiff1d(self.head_vids, cav_vids)
        remap = -np.ones(self.faces_full.max() + 1, np.int64)
        remap[self.head_vids] = np.arange(len(self.head_vids))
        self.head_faces_local = remap[self.head_faces]
        self.faceunit_labels = list(self.m.facial_action_labels)
        self.phenotype_labels = list(self.m.phenotype_labels)
        # jaw/chin/face identity lives in LOCAL CHANGES, not phenotype, so a phenotype
        # that only moves `age` would give 8 near-identical heads (8 noise samples of
        # one problem -- the exact thing the method forbids). Vary both axes.
        self.local_change_labels = list(getattr(self.m, "local_change_labels", []))

    def forward(self, phenotype: dict, facial_actions: dict | None = None,
                local_changes: dict | None = None):
        torch = self.torch
        pose = torch.eye(4)[None, None].repeat(1, self.nb, 1, 1)
        out = self.m(pose_parameters=pose, phenotype_kwargs=phenotype,
                     local_changes_kwargs=local_changes or {},
                     facial_actions=facial_actions or {})
        V = out["vertices"].squeeze(0).detach().cpu().numpy()
        return V[self.head_vids]              # head crop, local vertex order

    def head_faces_local_arr(self):
        return self.head_faces_local

    def assert_arkit52(self):
        assert len(self.faceunit_labels) == 52, \
            f"expected ARKit-52, got {len(self.faceunit_labels)} facial actions"


def make_identities(src, n, seed):
    """n DISTINCT head identities as {'phenotype':..,'local_changes':..}. Seeds are
    DISTINCT PROBLEMS (frontier-learning): each draws independent values across ALL
    phenotype labels AND all local-change labels (which carry jaw width / chin
    projection / face length), so no two heads coincide. Neutral baseline 0.5 (It1).
    """
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        ph = {k: float(np.clip(rng.uniform(0.0, 1.0), 0, 1)) for k in src.phenotype_labels}
        lc = {k: float(np.clip(rng.uniform(0.0, 1.0), 0, 1)) for k in src.local_change_labels}
        out.append(dict(phenotype=ph, local_changes=lc, seed=int(seed + i)))
    return out


def normalize_pair(Vn, Vt):
    """Per-head cube norm using the NEUTRAL head's transform for both meshes."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("a3d_nb", f"{IT1_SCRIPTS}/a3d_nb.py")
    a3d_nb = importlib.util.module_from_spec(spec); spec.loader.exec_module(a3d_nb)
    Vn_n, (center, scale) = a3d_nb.normalize_to_cube(Vn)
    Vt_n = ((np.asarray(Vt, np.float64) - center) * scale).astype(np.float32)
    return Vn_n, Vt_n, float(scale), a3d_nb


def faceunit_cond_vector(src, faceunit: str, w: float):
    """52-d ARKit weight vector: the faceunit's slot = w, rest 0 (A2 primary cond).
    If a combined label is split L/R in facial_action_labels (e.g. mouthLowerDown ->
    mouthLowerDownLeft/Right), set both slots."""
    v = np.zeros(len(src.faceunit_labels), np.float32)
    if faceunit in src.faceunit_labels:
        v[src.faceunit_labels.index(faceunit)] = float(w)
    else:
        sides = [l for l in src.faceunit_labels if l.startswith(faceunit)]
        if not sides:
            raise KeyError(f"faceunit {faceunit!r} not in facial_action_labels "
                           f"(e.g. {src.faceunit_labels[:5]}...)")
        for l in sides:
            v[src.faceunit_labels.index(l)] = float(w)
    return v


def faceunit_actions(src, faceunit: str, w: float):
    """facial_actions dict for src.forward, handling combined/split labels."""
    if faceunit in src.faceunit_labels:
        return {faceunit: w}
    sides = [l for l in src.faceunit_labels if l.startswith(faceunit)]
    return {l: w for l in sides}


def bake_id_field(Vn_norm):
    """Smooth 3-channel id coordinate = ANNY NEUTRAL REST POSITION over the WHOLE
    head bbox (NOT jaw-clamped: clamping collapses every non-jaw vertex onto the jaw
    bbox face, making the id non-injective and source-kept meaningless). The ~0.96 mm
    8-bit quantum over the 244.5 mm head is accepted and measured explicitly by
    G0-repr. NOT a normalized vertex index (non-smooth -> interpolates to garbage).

    Returns (id01 in [0,1]^3, (lo, span)) so readback inverts to the normalized frame.
    """
    lo = Vn_norm.min(0)
    hi = Vn_norm.max(0)
    span = np.maximum(hi - lo, 1e-6)
    return (Vn_norm - lo) / span, (lo, span)


_ALLOWED_CACHE = {}


def gradeable_vertices():
    """ANNY head-ext verts MINUS the neck ring: ext_local \\ ring_local. Cavity/
    tongue/eye-back verts are already excluded from ext_local (phaseA_anny), and the
    neck ring is excluded here (It1 excluded it: it is not a legitimate edit region
    and inflates source-kept)."""
    if "idx" not in _ALLOWED_CACHE:
        R = np.load(os.path.join(os.environ.get("FRONTIER_IT1", ""), "grader_ref.npz"))
        ext = R["ext_local"].astype(np.int64)
        ring = R["ring_local"].astype(np.int64) if "ring_local" in R.files else np.array([], np.int64)
        _ALLOWED_CACHE["idx"] = np.setdiff1d(ext, ring).astype(np.int64)
    return _ALLOWED_CACHE["idx"]


def moved_region_from_target(src, faceunit, Vn_norm, Vt_norm, scale, thresh_mm=0.5,
                             allowed_idx=None):
    """Per-level grading region = the vertices THIS faceunit's .target actually moves
    (>= thresh_mm), with source-kept measured on the complement -- BOTH restricted to
    the gradeable set (ext \\ ring; no cavity, no neck ring). Fixes grading every level
    with the jaw mask (a perfect browInnerUp would otherwise dump brow motion into
    source-kept and REJECT). Returns (moved_idx, kept_idx, moved_max_mm)."""
    allowed = gradeable_vertices() if allowed_idx is None else np.asarray(allowed_idx, np.int64)
    disp = np.linalg.norm(Vt_norm - Vn_norm, axis=1) / scale * 1000.0
    moved = np.intersect1d(np.where(disp >= thresh_mm)[0], allowed).astype(np.int64)
    kept = np.setdiff1d(allowed, moved).astype(np.int64)
    return moved, kept, float(disp[moved].max() if len(moved) else 0.0)


def build_sample(pipe, src: AnnyHeadSource, identity: dict, faceunit, w, with_id=True):
    """One training pair + the Gate-0 id bake. GPU-time (encode uses o_voxel+CUDA).

    ``identity`` = {'phenotype':..,'local_changes':..} from make_identities.
    The id field (with_id) is baked into the tex channel via encode_with_id (below);
    that encode variant is GPU-time and UNVERIFIED on CPU -- flagged in the report."""
    ph, lc = identity["phenotype"], identity["local_changes"]
    Vn = src.forward(ph, {}, lc)
    Vt = src.forward(ph, faceunit_actions(src, faceunit, w), lc)
    F = src.head_faces_local_arr()
    Vn_n, Vt_n, scale, a3d_nb = normalize_pair(Vn, Vt)
    pack_src = a3d_nb.encode_noblender(pipe, Vn_n, F, encode_ss=True)
    pack_tgt = a3d_nb.encode_noblender(pipe, Vt_n, F, encode_ss=True)
    sample = dict(
        identity=identity, faceunit=faceunit, w=float(w), scale=scale,
        Vn_norm=Vn_n, Vt_norm=Vt_n, faces=F,
        cond_w=faceunit_cond_vector(src, faceunit, w),
        source=pack_src, target=pack_tgt,
    )
    if with_id:
        idf, meta = bake_id_field(Vn_n)
        sample["id_field"] = idf
        sample["id_meta"] = meta
        # id-baked TARGET tex SLAT (G0-repr) via the id encode variant (GPU-time).
        # NB: pass RAW Vn_n (rest coords) + meta; encode_with_id interpolates id at the
        # posed surface Vt_n and normalizes with meta internally.
        sample["target"]["tex_slat_id"] = encode_with_id(pipe, a3d_nb, Vt_n, F, Vn_n, meta, mode="xyz3")
    sample["n_shape_tokens_src"] = int(pack_src["shape_slat"].coords.shape[0])
    sample["n_shape_tokens_tgt"] = int(pack_tgt["shape_slat"].coords.shape[0])
    return sample


RES, SS_RES = 512, 64
AABB = [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]]


def compute_voxel_id01(pbr_coords, mesh_V, F, Vn_norm, lo, span, res=RES, aabb_lo=-0.5):
    """FAITHFUL, UV-FREE id field (CPU-testable). For each tex voxel the texture
    voxelizer found (pbr_coords, grid indices in [0,res)), compute its center
    position in the normalized cube, find the nearest point on the posed surface
    (mesh_V, F), and read the ANNY-REST id there by barycentric interpolation of
    Vn_norm -> the smooth 3-channel id coordinate the design doc specifies (NOT a
    vertex index). Returns id01 [M,3] in [0,1] and per-voxel surface distance (frame).
    """
    import trimesh
    pbr_coords = np.asarray(pbr_coords, np.int64)
    pos = aabb_lo + (pbr_coords.astype(np.float64) + 0.5) / res      # [M,3] in [-0.5,0.5]
    idmesh = trimesh.Trimesh(np.asarray(mesh_V, np.float64), np.asarray(F, np.int64), process=False)
    pq = trimesh.proximity.ProximityQuery(idmesh)
    closest, dist, tri = pq.on_surface(pos)
    tris = np.asarray(mesh_V, np.float64)[F[tri]]                    # [M,3,3]
    with np.errstate(invalid="ignore", divide="ignore"):
        bary = trimesh.triangles.points_to_barycentric(tris, closest)
    bad = ~np.isfinite(bary).all(1) | (np.abs(bary.sum(1) - 1) > 1e-3)
    if bad.any():
        d2 = ((tris[bad] - closest[bad][:, None, :]) ** 2).sum(-1)
        oh = np.zeros((bad.sum(), 3)); oh[np.arange(bad.sum()), d2.argmin(1)] = 1.0
        bary = bary.copy(); bary[bad] = oh
    id_rest = (bary[:, :, None] * Vn_norm[F[tri]]).sum(1)           # ANNY rest coord [M,3]
    id01 = np.clip((id_rest - lo) / span, 0, 1)
    return id01.astype(np.float64), dist


def encode_with_id(pipe, a3d_nb, V_norm, F, Vn_norm, id_meta, mode="xyz3"):
    """torch.no_grad() wrapper (encode_noblender is @torch.no_grad; fp32 encoders at
    512 res must not build autograd graphs -> OOM risk)."""
    import torch
    with torch.no_grad():
        return _encode_with_id_impl(pipe, a3d_nb, V_norm, F, Vn_norm, id_meta, mode=mode)


def _encode_with_id_impl(pipe, a3d_nb, V_norm, F, Vn_norm, id_meta, mode="xyz3"):
    """FAITHFUL id bake, grounded in a3d_nb.encode_noblender + o_voxel (GPU-time).
    Mirrors encode_noblender EXACTLY for shape+ss, and for tex builds the SAME flat
    base feats from _pbr_attr, then OVERWRITES ONLY the id channels with the geometric
    per-voxel id (compute_voxel_id01). The tex SLAT is encoded by the REAL
    tex_slat_encoder on the REAL pbr_coords; It5 proved an encoded tex SLAT decodes
    through decode_latent. Returns a pack dict incl. 'tex_slat_id'.

      mode='xyz3'       : base_color(0:3) = id01; metallic/roughness/alpha = ANNY's
                          flat PBR (unchanged). Full-precision float (no 8-bit) ->
                          isolates the tex-VAE round-trip error. PRIMARY G0-repr arm.
      mode='coarsefine' : all 6 channels carry coarse(0:3)+fine(3:6) id. Diagnostic
                          only (the fine channels are sawtooth; a VAE blurs them).

    This carries the id through the real tex VAE with NO UV unwrap and NO uint8 texture
    quantization, so G0-repr isolates exactly the tex-VAE round-trip error.
    """
    import torch
    from . import grader_truecorr as GT
    SparseTensor, sparse_cat, o_voxel = a3d_nb.SparseTensor, a3d_nb.sparse_cat, a3d_nb.o_voxel
    _RES, _SS_RES, _AABB = a3d_nb.RES, a3d_nb.SS_RES, a3d_nb.AABB
    lo, span = id_meta
    mesh = a3d_nb.make_trimesh(V_norm, F)
    vertices = torch.as_tensor(np.asarray(V_norm), dtype=torch.float32)
    faces = torch.as_tensor(np.asarray(F), dtype=torch.int64)
    voxel_indices, dual_vertices, intersected = o_voxel.convert.mesh_to_flexible_dual_grid(
        vertices, faces, grid_size=_RES, aabb=_AABB,
        face_weight=1.0, boundary_weight=0.2, regularization_weight=1e-2, timing=False)
    dual_local = (dual_vertices * _RES - voxel_indices).clamp(0, 1).float()
    pbr_coords, _pbr_attr = o_voxel.convert.textured_mesh_to_volumetric_attr(
        mesh, grid_size=_RES, aabb=_AABB, mip_level_offset=0, verbose=False)
    # base tex feats EXACTLY as encode_noblender (flat ANNY PBR), in [-1,1]
    tex_feats = torch.cat([_pbr_attr[k] for k in ("base_color", "metallic", "roughness", "alpha")],
                          dim=-1).float() / 255.0 * 2 - 1
    # --- the ONLY change vs encode_noblender: overwrite id channels with geometric id
    id01, id_dist = compute_voxel_id01(pbr_coords.cpu().numpy(), V_norm, F, Vn_norm, lo, span,
                                       res=_RES, aabb_lo=_AABB[0][0])
    if mode == "xyz3":
        tex_feats[:, 0:3] = torch.as_tensor(id01 * 2 - 1, dtype=torch.float32)  # base_color only
    elif mode == "coarsefine":
        tex_feats = torch.as_tensor(GT.encode_id_coarse_fine(id01) * 2 - 1, dtype=torch.float32)
    else:
        raise ValueError(mode)
    # ---
    shape_coords = torch.cat([torch.zeros_like(voxel_indices[:, :1]), voxel_indices], dim=-1).int()
    shape_vertices = SparseTensor(dual_local, shape_coords)
    guide = shape_vertices.replace(intersected.bool())
    tex_part = SparseTensor(tex_feats, torch.cat([torch.zeros_like(pbr_coords[:, :1]), pbr_coords], dim=-1).int())
    out = {
        "shape_slat": pipe.shape_slat_encoder(
            sparse_cat([shape_vertices], 0).to(pipe.device), sparse_cat([guide], 0).to(pipe.device),
            sample_posterior=False),
        "tex_slat_id": pipe.tex_slat_encoder(sparse_cat([tex_part], 0).to(pipe.device), sample_posterior=False),
    }
    ss_coords = torch.div(voxel_indices.long(), _RES // _SS_RES, rounding_mode="floor")
    ss = torch.zeros(1, 1, _SS_RES, _SS_RES, _SS_RES)
    ss[:, :, ss_coords[:, 0], ss_coords[:, 1], ss_coords[:, 2]] = 1.0
    out["ss_latent"] = pipe.sparse_structure_encoder(ss.to(pipe.device), sample_posterior=False)
    out["id_dist_frame_p90"] = float(np.percentile(id_dist, 90))
    return out


def cache_pairs(pipe, src, identities, faceunit, intensities, out_dir, tag, with_id=False):
    """Encode all pairs ONCE to out_dir (the frozen 'encoded latents' artifact), then
    the encoders can be offloaded. Avoids re-encoding every training step and the
    offload/re-encode device mismatch."""
    import pickle
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for i, idn in enumerate(identities):
        for w in intensities:
            smp = build_sample(pipe, src, idn, faceunit, w, with_id=with_id)
            p = f"{out_dir}/{tag}_{faceunit}_id{i}_w{w}.pkl"
            with open(p, "wb") as f:
                pickle.dump(smp, f)
            paths.append(p)
    return paths
