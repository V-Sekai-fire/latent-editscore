# Licenses and notices

Original code in this repository is licensed **MIT** (`LICENSES/MIT.txt`), © 2026
K. S. Ernest (iFire) Lee. Every source file carries an SPDX header; non-code files are
annotated in `REUSE.toml`. The repository aims to be [REUSE](https://reuse.software/)-compliant
(`reuse lint` runs in CI).

## Dependencies and external inputs

| Component | Where | License | Notes |
|-----------|-------|---------|-------|
| Alchemy3D | github.com/libd1/Alchemy3D @ `0d74142` | Apache-2.0 | fetched by the flake; `a3d_dirty.patch` is a recorded diff of it |
| ANNY | github.com/naver/anny | Apache-2.0 | © NAVER Corporation; used by `scripts/` to regenerate inputs |
| flex_gemm | github.com/JeffreyXiang/FlexGEMM | MIT | CUDA extension, built from source |
| cumesh | github.com/JeffreyXiang/CuMesh | MIT | CUDA extension, built from source |
| o_voxel | Microsoft TRELLIS.2 | MIT | © Microsoft Corporation; CUDA extension |
| Mitsuba 3 / Dr.Jit | mitsuba-renderer | BSD-3-Clause | © Wenzel Jakob / EPFL; optional preview only |

## Not distributed here (user-supplied, under the publishers' terms)

Model **weights** are not redistributed in this repository. Obtain them yourself under the
publishers' terms, in particular:

- `briaai/RMBG-2.0` — **non-commercial** license.
- `facebook/dinov3-*` — **research-only** license.
- Microsoft TRELLIS.2 weights, `Qwen/*`, and any other checkpoints the pipeline loads.

## Deliberately replaced

**nvdiffrast** and **nvdiffrec** (NVIDIA Source Code License, non-commercial) are **not** used.
The FOSS `uvraster/` stand-in (MIT) and the optional Mitsuba 3 preview (BSD-3) replace them.
