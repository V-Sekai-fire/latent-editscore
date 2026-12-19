#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
# SPDX-License-Identifier: MIT
"""Hermetic CPU self-test for the Gate-0 TRUE-correspondence grader.

Unlike smoke_grader_cpu.py (which reads the ANNY-derived grader_ref.npz from
FRONTIER_IT1), this test builds a SYNTHETIC head-like mesh from scratch, so it runs
with no external inputs, no GPU and no restricted data -- it is the check wired into
`nix flake check`. It exercises the same grader surface the GPU run uses:

  * the attribute-carried id field (neutral rest position baked into the texture),
  * closest-point-in-id-space barycentric transfer across a CHANGED topology
    (midpoint-subdivided "decode", a different vertex set than the fixture),
  * the coarse+fine 6-channel id round-trip,
  * all three frontier-learning calibration controls (id-shuffle, similarity,
    identity-as-edit).

numpy / trimesh / scipy only.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys
import numpy as np
import trimesh

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)  # repo root, so `from it6 import ...` resolves
from it6 import grader_truecorr as GT

# Normalized-frame -> mm scale (mm = dist / scale * 1000). Picked so one normalized
# unit == 244.5 mm, matching the real head span the grader was tuned on.
SCALE = 1000.0 / 244.5


def bake_id_field(id_rest):
    """Neutral rest position -> id in [0,1]^3 (the GPU path's data_build.bake_id_field)."""
    lo = id_rest.min(0)
    span = id_rest.max(0) - lo
    span[span == 0] = 1.0
    return (id_rest - lo) / span, (lo, span)


def synthetic_head():
    """An icosphere standing in for the head, with a lower 'jaw' region opened
    downward+forward. Returns neutral verts, jaw-open verts, faces, and the jaw/
    non-jaw index masks."""
    m = trimesh.creation.icosphere(subdivisions=3, radius=0.4)
    Vn = np.asarray(m.vertices, np.float64)
    F = np.asarray(m.faces, np.int64)
    jaw = np.where(Vn[:, 2] < -0.12)[0].astype(np.int64)      # lower cap = "jaw"
    nonjaw = np.setdiff1d(np.arange(len(Vn)), jaw).astype(np.int64)
    Vj = Vn.copy()
    Vj[jaw, 2] -= 0.03                                        # open ~7.3 mm down
    Vj[jaw, 1] += 0.012                                       # ~2.9 mm forward
    return Vn, Vj, F, jaw, nonjaw


def subdivided_decode(pos_verts, Vn, F):
    """A CHANGED-topology 'decode': midpoint-subdivide each face. Carries id = neutral
    rest at the originals and the id-midpoint at the inserted centroids."""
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
    Vn, Vj, F, jaw, nonjaw = synthetic_head()
    print(f"synthetic head: {len(Vn)} verts, jaw={len(jaw)} nonjaw={len(nonjaw)}, "
          f"scale={SCALE:.4f} (1 unit = 244.5 mm)")

    # "Perfect decode" of the jaw-open target, with a different vertex set.
    P_dec, ID_rest, F_dec = subdivided_decode(Vj, Vn, F)
    id01, (lo, span) = bake_id_field(ID_rest)

    # coarse+fine 6-channel id round-trip (the chosen scheme) -> sub-mm -> PASS.
    attr6 = GT.encode_id_coarse_fine(id01)
    ID_back = GT.decode_id_coarse_fine(attr6) * span + lo
    g = GT.grade(P_dec, ID_back, F_dec, SCALE, Vn, Vj, jaw, nonjaw,
                 label="synthetic-coarsefine", moved_min_mm=3.0)
    print("grade(perfect jaw-open, coarse+fine id):", g)
    assert g["verdict"] == "PASS", f"coarse+fine should PASS on a perfect decode: {g}"
    assert g["moved_region_rms_mm"] <= 1.0, g
    assert g["source_kept_mm"] <= 1.0, g
    assert g["moved_from_neutral_mm"] >= 3.0, g

    # single 8-bit id is strictly worse than coarse+fine (the documented quantum).
    ID_1ch = GT.quantize_id_uint8(id01) * span + lo
    g1 = GT.grade(P_dec, ID_1ch, F_dec, SCALE, Vn, Vj, jaw, nonjaw, label="single-8bit")
    print(f"  single-8bit moved_rms={g1['moved_region_rms_mm']} "
          f">= coarse+fine {g['moved_region_rms_mm']}?")
    assert g1["moved_region_rms_mm"] >= g["moved_region_rms_mm"]

    # controls: all three must resolve before a grade counts.
    cg, ok = GT.control_id_shuffle(P_dec, ID_back, F_dec, SCALE, Vn, Vj, jaw, nonjaw)
    print("control id_shuffle -> REJECT?", ok, cg["moved_region_rms_mm"])
    assert ok, "id-shuffle must destroy the correspondence"

    cs, ok = GT.control_similarity(P_dec, ID_back, F_dec, SCALE, Vn, Vj, jaw, nonjaw)
    print("control similarity:", cs, "-> recovered?", ok)
    assert ok, "planted similarity scale must be recovered"

    P_neu, ID_neu, F_neu = subdivided_decode(Vn, Vn, F)
    id01n, (lo2, span2) = bake_id_field(ID_neu)
    ID_neu_back = GT.decode_id_coarse_fine(GT.encode_id_coarse_fine(id01n)) * span2 + lo2
    ci, ok = GT.control_identity_as_edit(P_neu, ID_neu_back, F_neu, SCALE, Vn, Vj, jaw, nonjaw)
    print("control identity_as_edit -> REJECT?", ok, ci["moved_from_neutral_mm"])
    assert ok, "neutral-as-edit must reject (nothing moved)"

    print("\nSYNTHETIC GRADER SELF-TEST PASSED "
          "(true corr survives topology change; coarse+fine id is sub-mm; 3 controls resolve)")


if __name__ == "__main__":
    main()
