#!/usr/bin/env python
# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
# SPDX-License-Identifier: MIT
"""
Gate 0 -- G0-repr (representation floor), REAL run on the freed 4090.

Question: does the attribute-carried id field survive encode -> (real tex VAE) ->
decode to give a TRUE per-vertex correspondence <= 1.0 mm on the PERFECT target
(ANNY's own jawOpen)? If it cannot, the latent-id correspondence route is dead and
Gate 0 FAILS -- a real negative, STOP (covered shapes then use .target +
robust-weight-transfer directly, no latent round-trip).

Faithful chain (grounded in pinned Alchemy3D 0d74142 + a3d_nb):
  * id is injected per tex-voxel at the REAL pbr_coords (data_build.encode_with_id),
    NOT via a UV texture (o_voxel has no vertex-color path and xatlas is absent; the
    per-voxel injection is the exact input any UV bake would feed the encoder, minus
    seams/filtering/uint8 -- documented substitution for the spec's UV unwrap).
  * encoded by the REAL tex_slat_encoder; decoded by decode_latent (It5 proved an
    encoded tex SLAT decodes); read back with the pipeline's OWN trilinear sampler
    MeshWithVoxel.query_attrs (grid_sample_3d).
  * graded through grader_truecorr's closest-point-in-id-space true correspondence.

PRE-REGISTERED (see levels.json / iteration6-latent-editscore.md, written BEFORE this
run): primary arm = xyz3 (id in base_color, full-precision float, no 8-bit quantum);
coarsefine = diagnostic only. Bar 1.0 mm, moved_min 3.0 mm (jawOpen), 8/8 held-out.

NOT run here: G0-edit requires a TRAINED tex-id LoRA (the tex flow must regenerate the
id from the neutral source); that is a training build, reported as the gated next step.
G0-repr is the cheaper, decisive representation-floor gate and runs first.
"""
import os
import sys
import json
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from it6 import a3d_env
from it6 import gpu_common as GC
from it6 import data_build as DB
from it6 import grader_truecorr as GT

HELDOUT_SEED = 60006             # levels.json test_phenotype_seed (pre-registered held-out)
N = 8
FACEUNIT, W = "jawOpen", 1.0
MOVED_MIN_MM, BAR_MM = 3.0, 1.0
COARSEFINE_ON = (0, 1)           # diagnostic arm: only these identities (cost)
OUT = os.path.join(HERE, "gate0_repr_results.json")


def attr6_to_id01(attr6, mode):
    if mode == "xyz3":
        return np.clip(np.asarray(attr6)[:, :3], 0.0, 1.0)
    return GT.decode_id_coarse_fine(attr6)


def floor_no_vae(a3d_nb, Vt_n, F, Vn_n, meta, scale):
    """No-VAE bake+readback floor (upper bound): bake id at the REAL pbr_coords, read
    it back at the posed head's own vertices by NEAREST voxel, invert, mm vs the true
    rest coord. The real run reads back with trilinear query_attrs (strictly better),
    so this bounds the non-VAE error. If this is << 1 mm, a G0-repr FAIL is the VAE."""
    import torch
    from scipy.spatial import cKDTree
    o_voxel = a3d_nb.o_voxel
    mesh = a3d_nb.make_trimesh(Vt_n, F)
    with torch.no_grad():
        pbr_coords, _ = o_voxel.convert.textured_mesh_to_volumetric_attr(
            mesh, grid_size=a3d_nb.RES, aabb=a3d_nb.AABB, mip_level_offset=0, verbose=False)
    pbr = pbr_coords.cpu().numpy()
    lo, span = meta
    id01, _ = DB.compute_voxel_id01(pbr, Vt_n, F, Vn_n, lo, span,
                                    res=a3d_nb.RES, aabb_lo=a3d_nb.AABB[0][0])
    centers = a3d_nb.AABB[0][0] + (pbr.astype(np.float64) + 0.5) / a3d_nb.RES
    _, idx = cKDTree(centers).query(np.asarray(Vt_n, np.float64))
    id_read = id01[idx] * span + lo                       # back to rest frame
    allowed = DB.gradeable_vertices()
    err_mm = np.linalg.norm(id_read[allowed] - np.asarray(Vn_n, np.float64)[allowed], axis=1) / scale * 1000.0
    voxel_mm = (1.0 / a3d_nb.RES) / scale * 1000.0
    return dict(nearest_floor_rms_mm=round(float(np.sqrt((err_mm ** 2).mean())), 4),
                nearest_floor_p90_mm=round(float(np.percentile(err_mm, 90)), 4),
                voxel_edge_mm=round(float(voxel_mm), 4),
                note="upper bound; real readback is trilinear query_attrs")


def main():
    t0 = time.time()
    print("[seal] verifying A3D pin + inputs ...", flush=True)
    a3d_env.assert_seal()
    print("[guard] checking the 4090 is free of ML compute ...", flush=True)
    GC.assert_gpu_free()

    src = DB.AnnyHeadSource()
    src.assert_arkit52()
    ids = DB.make_identities(src, N, HELDOUT_SEED)
    F = src.head_faces_local_arr()

    print("[load] loading Alchemy3D-Instruct pipeline (fp32) ...", flush=True)
    pipe, a3d_nb = GC.load_pipeline()
    # G0-repr is a VAE round-trip (encode + decode), NOT a flow sample -> park the two
    # large flow denoisers on CPU to free VRAM. Encoders/decoders/VAEs stay on GPU, so
    # there is no offload/re-encode device mismatch (we never call the flow here).
    import torch as _torch
    for _k in ("shape_slat_flow_model", "sparse_structure_flow_model", "tex_slat_flow_model"):
        if _k in pipe.models:
            pipe.models[_k].to("cpu")
    _torch.cuda.empty_cache()

    results = dict(
        meta=dict(seed=HELDOUT_SEED, seed_src="levels.json:test_phenotype_seed", n=N, faceunit=FACEUNIT, w=W,
                  bar_mm=BAR_MM, moved_min_mm=MOVED_MIN_MM,
                  primary_arm="xyz3", diagnostic_arm="coarsefine",
                  pin=a3d_env.A3D_COMMIT, started=time.strftime("%Y-%m-%d %H:%M:%S")),
        floor=None, xyz3=[], coarsefine=[], controls=None)

    def flush():
        with open(OUT, "w") as f:
            json.dump(results, f, indent=1, default=float)

    for i, idn in enumerate(ids):
        ti = time.time()
        Vn = src.forward(idn["phenotype"], {}, idn["local_changes"])
        Vt = src.forward(idn["phenotype"], DB.faceunit_actions(src, FACEUNIT, W), idn["local_changes"])
        Vn_n, Vt_n, scale, a3d_nb = DB.normalize_pair(Vn, Vt)
        idf, meta = DB.bake_id_field(Vn_n)
        moved, kept, mmax = DB.moved_region_from_target(None, FACEUNIT, Vn_n, Vt_n, scale)
        # target (jawOpen) shape SLAT -- the geometry decode floor
        pack = a3d_nb.encode_noblender(pipe, Vt_n, F, encode_ss=False)
        shape_slat = pack["shape_slat"]

        if i == 0:
            print(f"[floor] identity 0 no-VAE bake floor ...", flush=True)
            results["floor"] = floor_no_vae(a3d_nb, Vt_n, F, Vn_n, meta, scale)
            flush()

        modes = ["xyz3"] + (["coarsefine"] if i in COARSEFINE_ON else [])
        decoded = {}
        for mode in modes:
            packed = DB.encode_with_id(pipe, a3d_nb, Vt_n, F, Vn_n, meta, mode=mode)
            V, Fd, attr6 = GC.decode_with_id(pipe, shape_slat, packed["tex_slat_id"], 512)
            IDn = attr6_to_id01(attr6, mode) * meta[1] + meta[0]
            g = GT.grade(V, IDn, Fd, scale, Vn_n, Vt_n, moved, kept,
                         label=f"G0repr_{mode}_id{i}", moved_min_mm=MOVED_MIN_MM, bar_mm=BAR_MM)
            g["identity"] = i
            g["moved_max_mm"] = round(mmax, 4)
            g["id_dist_frame_p90"] = packed.get("id_dist_frame_p90")
            results[mode].append(g)
            decoded[mode] = (V, IDn, Fd)
            print(f"  id{i} {mode}: {g['verdict']} moved_rms={g['moved_region_rms_mm']} "
                  f"kept={g['source_kept_mm']} moved_from_neutral={g['moved_from_neutral_mm']}", flush=True)
        flush()

        # controls on the PRIMARY arm, identity 0 only (calibration is a grader property)
        if i == 0:
            print("[controls] resolving grader controls on real xyz3 output ...", flush=True)
            V, IDn, Fd = decoded["xyz3"]
            c_shuf, ok_shuf = GT.control_id_shuffle(V, IDn, Fd, scale, Vn_n, Vt_n, moved, kept)
            c_sim, ok_sim = GT.control_similarity(V, IDn, Fd, scale, Vn_n, Vt_n, moved, kept)
            # identity-as-edit needs a NEUTRAL decode (neutral id on neutral shape)
            packn = a3d_nb.encode_noblender(pipe, Vn_n, F, encode_ss=False)
            tex_idn = DB.encode_with_id(pipe, a3d_nb, Vn_n, F, Vn_n, meta, mode="xyz3")
            Vnn, Fnn, attr6n = GC.decode_with_id(pipe, packn["shape_slat"], tex_idn["tex_slat_id"], 512)
            IDnn = attr6_to_id01(attr6n, "xyz3") * meta[1] + meta[0]
            c_id, ok_id = GT.control_identity_as_edit(Vnn, IDnn, Fnn, scale, Vn_n, Vt_n, moved, kept)
            results["controls"] = dict(
                id_shuffle=c_shuf, id_shuffle_ok=bool(ok_shuf),
                similarity=c_sim, similarity_ok=bool(ok_sim),
                identity_as_edit=c_id, identity_as_edit_ok=bool(ok_id),
                all_resolved=bool(ok_shuf and ok_sim and ok_id))
            print(f"  controls: shuffle={ok_shuf} similarity={ok_sim} identity_as_edit={ok_id}", flush=True)
            flush()
        print(f"[id{i}] done in {time.time()-ti:.0f}s", flush=True)

    xyz3_pass = all(g["verdict"] == "PASS" for g in results["xyz3"])
    controls_ok = bool(results["controls"] and results["controls"]["all_resolved"])
    results["summary"] = dict(
        xyz3_pass_8of8=bool(xyz3_pass), controls_resolved=controls_ok,
        verdict=("PASS" if (xyz3_pass and controls_ok) else
                 ("UNCALIBRATED_NO_VERDICT" if (xyz3_pass and not controls_ok) else "FAIL")),
        elapsed_s=round(time.time() - t0, 1))
    flush()
    print(f"[done] G0-repr verdict={results['summary']['verdict']} "
          f"xyz3_8of8={xyz3_pass} controls={controls_ok} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
