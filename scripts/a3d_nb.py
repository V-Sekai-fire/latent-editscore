# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
# SPDX-License-Identifier: MIT
"""No-Blender encode for Alchemy3D, replicating base.py Pipeline.encode but using
o_voxel.convert.textured_mesh_to_volumetric_attr instead of dump_pbr+blender_dump_to_volumetric_attr.
Also helpers to normalize an ANNY head into the generator unit cube and to measure point-to-surface mm."""
import numpy as np, torch, trimesh, o_voxel
from alchemy3d.modules.sparse import SparseTensor, sparse_cat

AABB = [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]]
RES, SS_RES = 512, 64


def normalize_to_cube(V):
    """center + scale longest side to 0.99999 (matches dump_pbr). Returns Vn, (center, scale)."""
    V = np.asarray(V, dtype=np.float64)
    mn, mx = V.min(0), V.max(0)
    center = (mn + mx) / 2.0
    scale = 0.99999 / max((mx - mn).max(), 1e-8)
    return ((V - center) * scale).astype(np.float32), (center, scale)


def make_trimesh(Vn, F):
    m = trimesh.Trimesh(vertices=np.asarray(Vn, np.float64), faces=np.asarray(F, np.int64), process=False)
    m.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        baseColorFactor=[180, 180, 180, 255], metallicFactor=0.0, roughnessFactor=0.7))
    return m


@torch.no_grad()
def encode_noblender(pipe, Vn, F, encode_ss=True):
    """Vn: (N,3) float32 already in the [-0.5,0.5] cube. F: (M,3). Returns pack dict like base.encode."""
    mesh = make_trimesh(Vn, F)
    vertices = torch.as_tensor(np.asarray(Vn), dtype=torch.float32)   # CPU (base.py keeps CPU for the dual grid)
    faces = torch.as_tensor(np.asarray(F), dtype=torch.int64)
    voxel_indices, dual_vertices, intersected = o_voxel.convert.mesh_to_flexible_dual_grid(
        vertices, faces, grid_size=RES, aabb=AABB,
        face_weight=1.0, boundary_weight=0.2, regularization_weight=1e-2, timing=False)
    dual_local = (dual_vertices * RES - voxel_indices).clamp(0, 1).float()
    pbr_coords, pbr_attr = o_voxel.convert.textured_mesh_to_volumetric_attr(
        mesh, grid_size=RES, aabb=AABB, mip_level_offset=0, verbose=False)
    tex_feats = torch.cat([pbr_attr[k] for k in ('base_color', 'metallic', 'roughness', 'alpha')], dim=-1).float() / 255.0 * 2 - 1

    shape_coords = torch.cat([torch.zeros_like(voxel_indices[:, :1]), voxel_indices], dim=-1).int()
    shape_vertices = SparseTensor(dual_local, shape_coords)
    guide = shape_vertices.replace(intersected.bool())
    tex_part = SparseTensor(tex_feats, torch.cat([torch.zeros_like(pbr_coords[:, :1]), pbr_coords], dim=-1).int())

    out = {
        'shape_slat': pipe.shape_slat_encoder(
            sparse_cat([shape_vertices], 0).to(pipe.device), sparse_cat([guide], 0).to(pipe.device),
            sample_posterior=False),
        'tex_slat': pipe.tex_slat_encoder(sparse_cat([tex_part], 0).to(pipe.device), sample_posterior=False),
    }
    if encode_ss:
        ss_coords = torch.div(voxel_indices.long(), RES // SS_RES, rounding_mode='floor')
        ss = torch.zeros(1, 1, SS_RES, SS_RES, SS_RES)
        ss[:, :, ss_coords[:, 0], ss_coords[:, 1], ss_coords[:, 2]] = 1.0
        out['ss_latent'] = pipe.sparse_structure_encoder(ss.to(pipe.device), sample_posterior=False)
    return out


def ptsurf_mm(src_pts_norm, dec_mesh, scale):
    """point->surface distances (mm) from src points (normalized frame) to decoded trimesh surface.
    mm = norm_dist / scale * 1000."""
    pq = trimesh.proximity.ProximityQuery(dec_mesh)
    _, dist, _ = pq.on_surface(np.asarray(src_pts_norm, np.float64))
    return dist / scale * 1000.0
