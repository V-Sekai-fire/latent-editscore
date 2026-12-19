#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
# SPDX-License-Identifier: MIT
"""
CPU self-test (numpy/trimesh/scipy, NO GPU) for the Gate-0 TRUE correspondence
grader, now exercising the FULL id round-trip the GPU path will use:

    ANNY-rest id -> bake_id_field (full head, [0,1]^3) -> 8-BIT QUANTIZE (the real
    tex channel is pbr_attr/255) -> readback -> _id01_to_norm -> grade.

This catches the id-bake precision (the ~0.96 mm 8-bit quantum over the 244.5 mm
head) that the earlier perfect-float test could not. Builds a SYNTHETIC decoded mesh
with CHANGED TOPOLOGY (midpoint-subdivided) and grades a perfect jawOpen decode on
the per-level moved region (jaw), plus the three controls.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from it6 import grader_truecorr as GT
from it6 import data_build as DB

REF = os.path.join(os.environ.get("FRONTIER_IT1", ""), "grader_ref.npz")  # real-data smoke; see test_grader_synthetic.py for the hermetic check
R = np.load(REF)
Vn = R["Vn_neutral"].astype(np.float64)
Vj = R["Vjaw_in_nframe"].astype(np.float64)
F = R["head_faces_local"].astype(np.int64)
jaw = R["jaw_local"].astype(np.int64)
ext = R["ext_local"].astype(np.int64)
SCALE_MM = float(R["scale_mm"])
scale = 1000.0 / SCALE_MM

# per-level region via the PRODUCTION function (ext \ ring, moved vs complement)
moved, kept, moved_max = DB.moved_region_from_target(None, "jawOpen", Vn, Vj, scale)


def subdivided_decode(pos_verts):
    n = len(Vn)
    cen_id = Vn[F].mean(axis=1)
    cen_pos = pos_verts[F].mean(axis=1)
    ID = np.concatenate([Vn, cen_id], axis=0)
    P = np.concatenate([pos_verts, cen_pos], axis=0)
    Fnew = []
    for fi, (a, b, c) in enumerate(F):
        cc = n + fi
        Fnew += [[a, b, cc], [b, c, cc], [c, a, cc]]
    return P, ID, np.asarray(Fnew, np.int64)


def main():
    print(f"ANNY ref: {len(Vn)} verts, scale_mm={SCALE_MM:.4f}; moved(jaw)={len(moved)} kept={len(kept)}")
    P_dec, ID_rest, F_dec = subdivided_decode(Vj)

    id01, (lo, span) = DB.bake_id_field(ID_rest)
    quantum_mm = (span.max() / 255.0) / scale * 1000.0
    print(f"single 8-bit channel quantum over head bbox ~ {quantum_mm:.3f} mm")

    # (a) single-channel 8-bit: DOCUMENTED to fail the 1.0 mm bar (pinned caveat)
    ID_1ch = GT.quantize_id_uint8(id01) * span + lo
    g1 = GT.grade(P_dec, ID_1ch, F_dec, scale, Vn, Vj, moved, kept,
                  label="single-8bit", moved_min_mm=3.0)
    print(f"  single-8bit id -> moved_rms={g1['moved_region_rms_mm']} mm  verdict={g1['verdict']}")
    assert g1["moved_region_rms_mm"] > 1.0, "single 8-bit should be marginal/fail (caveat)"

    # (b) coarse+fine over the 6 tex channels: sub-mm, PASS (the chosen id scheme)
    attr6 = GT.encode_id_coarse_fine(id01)
    ID_back = GT.decode_id_coarse_fine(attr6) * span + lo
    g = GT.grade(P_dec, ID_back, F_dec, scale, Vn, Vj, moved, kept,
                 label="G0-repr-synth-coarsefine", moved_min_mm=3.0)
    print("grade(perfect jawOpen, coarse+fine id):", g)
    assert g["verdict"] == "PASS", f"coarse+fine should PASS: {g}"
    assert g["moved_region_rms_mm"] <= 1.0 and g["moved_from_neutral_mm"] >= 3.0

    cg, ok = GT.control_id_shuffle(P_dec, ID_back, F_dec, scale, Vn, Vj, moved, kept)
    print("control id_shuffle -> REJECT?", ok, cg["moved_region_rms_mm"])
    assert ok
    cs, ok = GT.control_similarity(P_dec, ID_back, F_dec, scale, Vn, Vj, moved, kept)
    print("control similarity:", cs, "-> recovered?", ok)
    assert ok
    P_neu, ID_neu, F_neu = subdivided_decode(Vn)
    id01n, (lo2, span2) = DB.bake_id_field(ID_neu)
    ID_neu_back = GT.decode_id_coarse_fine(GT.encode_id_coarse_fine(id01n)) * span2 + lo2
    ci, ok = GT.control_identity_as_edit(P_neu, ID_neu_back, F_neu, scale, Vn, Vj, moved, kept)
    print("control identity_as_edit -> REJECT?", ok, ci["moved_from_neutral_mm"])
    assert ok

    print("\nGRADER SELF-TEST PASSED (true corr survives topology change; id survives "
          "the 8-bit quantum; all 3 controls resolve)")


if __name__ == "__main__":
    main()
