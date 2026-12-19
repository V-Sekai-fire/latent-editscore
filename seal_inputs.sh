#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
# SPDX-License-Identifier: MIT
# Freeze the Milestone-A inputs (frontier-learning: pin the commit, freeze inputs,
# keep it resumable on the drive). Writes SHA256SUMS of everything the scored run
# consumes, so a resume on another machine can verify it has the same inputs.
# Run from the drive; writes frontier-it6/SHA256SUMS.
set -euo pipefail
# All inputs are user-supplied and external to this repo (see README):
IT6="${IT6:-$(cd "$(dirname "$0")" && pwd)}"          # this it6/ dir (SHA256SUMS written here)
A3D="${A3D_ROOT:?set A3D_ROOT to the Alchemy3D checkout}"
SNAP="${A3D_INSTRUCT_SNAPSHOT:?set A3D_INSTRUCT_SNAPSHOT to the HF snapshot dir of libadi/Alchemy3D-Instruct}"
IT1="${FRONTIER_IT1:?set FRONTIER_IT1 to the regenerated Iteration-1 inputs}"
ANNY_T="${ANNY_ROOT:?set ANNY_ROOT to the naver/anny checkout}/anny/data/faceunits01/targets/faceunits"

echo "# Iteration 6 Milestone A seal  (generated $(date -u +%FT%TZ))" > "$IT6/SHA256SUMS"
echo "# Alchemy3D HEAD: $(git -C "$A3D" rev-parse HEAD)" >> "$IT6/SHA256SUMS"
echo "# Alchemy3D dirty (tracked): $(git -C "$A3D" status --porcelain | grep -E '^ ?[MDRA]' | tr '\n' ';')" >> "$IT6/SHA256SUMS"
# record the exact dirty content, not just the names (the run may touch pipelines/base.py)
git -C "$A3D" diff > "$IT6/a3d_dirty.patch"
echo "# a3d_dirty.patch sha: $(sha256sum "$IT6/a3d_dirty.patch" | cut -d' ' -f1)" >> "$IT6/SHA256SUMS"

# required inputs: a missing one FAILS the seal (no '|| true'). ANNY splits
# mouthLowerDown into Left/Right .target files.
{
  sha256sum "$SNAP/pipeline.json" \
            "$SNAP/ckpts/shape_slat_denoiser.json" \
            "$SNAP/ckpts/sparse_structure_denoiser.json"
  sha256sum "$IT1/grader_ref.npz"
  for n in jawOpen mouthLowerDownLeft mouthLowerDownRight browInnerUp mouthPucker; do
    sha256sum "$ANNY_T/$n.target"
  done
  find "$IT6/it6" -name '*.py' -print0 | sort -z | xargs -0 sha256sum
  sha256sum "$IT6/levels.json" "$IT6/run_milestone_a.py" \
            "$IT6/smoke_cpu.py" "$IT6/smoke_grader_cpu.py"
} >> "$IT6/SHA256SUMS"

echo "wrote $IT6/SHA256SUMS"; wc -l "$IT6/SHA256SUMS"
