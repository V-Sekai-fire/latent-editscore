# latent-editscore — Iteration 6, Milestone A: "LoRA the latent"

A reproducible research harness for a **supervised flow-matching LoRA editor over a 3D
sparse latent**, gated by a **verifiable, geometry-based Gate-0 "representation floor"**
rather than a learned reward. It is built on the Alchemy3D / TRELLIS.2 sparse-structure +
structured-latent flow stack and graded against ANNY face-unit `.target` ground truth
through a **true id-field correspondence** that survives the topology change a jaw edit
causes.

This is frontier-learning work: **success is fixed before the run** (`levels.json`),
**measurement decides**, and **a clean negative is a valid outcome**.

## Status (honest)

The on-card Gate-0 bring-up has run, but the last recorded Gate-0 pass is
**`UNCALIBRATED_NO_VERDICT`** — it covered identity 0 of 8 and its calibration controls
had not completed (`controls: null`). Under the pre-registration that is **not** a result
and **not** a negative; it is an uncalibrated bring-up measurement. The primary readback
arm measured 1.28 mm against a 1.0 mm bar with the voxel/readback floor itself at 0.47 mm.
A scored verdict requires all 8 held-out identities and the calibration controls.

## What is here

| Path | Role |
|------|------|
| `it6/grader_truecorr.py` | Gate-0 **true id-field correspondence** grader + 3 calibration controls (CPU; numpy/trimesh/scipy) |
| `it6/flow_lora.py` | flow-matching LoRA trainer (native adapters on the shape + sparse-structure flows, 52-d condition MLP, rectified-flow loss) |
| `it6/data_build.py` | ANNY phenotype×intensity pair builder |
| `it6/gate0.py`, `it6/gpu_common.py`, `it6/a3d_env.py` | Gate-0 driver, GPU helpers + id readback, the sealed import harness + pins |
| `run_milestone_a.py` | orchestrator: seal → Gate 0 → train 3 levels → grade 8 held-out → regret + 3-way winner rule |
| `gate0_repr_run.py` | the Gate-0 representation-floor run |
| `smoke_cpu.py`, `smoke_grader_cpu.py` | CPU self-tests (the grader smoke reads regenerated inputs; see below) |
| `it6/tests/test_grader_synthetic.py` | **hermetic** grader self-test on a synthetic fixture — no external inputs, no GPU |
| `scripts/` | input regenerators (`phaseA_anny.py`, `grader_setup.py`, `a3d_nb.py`, `grader.py`) |
| `uvraster/` | the FOSS renderer replacement (see below) |
| `levels.json` | the pre-registration (levels, held-out phenotypes, success criteria, winner rule) |
| `flake.nix`, `nix/` | the Nix build (see Reproducibility) |

## External inputs you supply (not in this repo)

This repo contains **only original code**. It deliberately ships **no model weights, no
meshes, and no model-derived binaries.** To run the GPU pipeline you provide, on your own
machine and under the publishers' terms:

- **Alchemy3D** — `github.com/libd1/Alchemy3D` @ `0d74142` (Apache-2.0). Fetched by the flake.
- **ANNY** — `github.com/naver/anny` (Apache-2.0). Needed by `scripts/` to regenerate inputs.
- **Model weights**, via your own Hugging Face account and the publishers' terms — these are
  **not redistributed here**. The pipeline pulls, among others, `briaai/RMBG-2.0`
  (**non-commercial** license) and `facebook/dinov3-*` (**research-only** license), plus
  Microsoft TRELLIS.2 and Qwen. Point `HF_HOME` at a cache you populated yourself.
- **Regenerated Iteration-1 inputs** — run `scripts/phaseA_anny.py` and
  `scripts/grader_setup.py` against your ANNY checkout to produce `grader_ref.npz` etc.,
  then set `FRONTIER_IT1` to that directory.

Locations are read from the environment: `A3D_ROOT`, `HF_HOME`, `FRONTIER_IT1`, `ANNY_ROOT`.

## FOSS renderer (no NVIDIA Source Code License)

nvdiffrast and nvdiffrec are under the **NVIDIA Source Code License (non-commercial)**, so
they are **not** used. Instead:

- `uvraster/` is a **plain-torch, MIT, zero-NVIDIA-code** `nvdiffrast.torch` stand-in
  (`RasterizeCudaContext` / `rasterize` / `interpolate`) — enough for `o_voxel.postprocess`'s
  UV texture bake, which is the measurement-critical path (forward-only, no gradients).
  Put it on `PYTHONPATH` ahead of any NVIDIA nvdiffrast.
- `uvraster/shims/nvdiffrec_render/` is an empty stand-in (Alchemy3D imports it only for HDRI
  shading, which the optional Mitsuba preview replaces).
- `uvraster/render_mitsuba.py` renders optional previews with **Mitsuba 3** (BSD-3). Preview
  only — not on the Gate-0 measurement path.

## Reproducibility (Nix, GPU-first)

The core GPU stack is pinned and built hermetically: nixpkgs' CUDA-enabled `torch` and
`cudaPackages_13`, plus the three MIT CUDA extensions `flex_gemm`, `cumesh`, `o_voxel`
(built from their public sources).

```sh
nix flake check          # hermetic, no GPU: CPU grader (synthetic) + uvraster tests
                         # + byte-compile + the three extension derivations build
nix develop              # a CUDA-13 shell with torch + extensions + uvraster
nix run .#milestone-a    # the GPU run — needs a CUDA GPU, A3D_ROOT, HF_HOME, FRONTIER_IT1
```

`nix flake check` / CI run in a sandbox with no GPU and no weights, so they validate the
**restriction-free surface**: the synthetic Gate-0 grader, the uvraster shim, and
byte-compilation. The full `nix run .#milestone-a` needs a real CUDA GPU and the user-supplied
inputs above. Mitsuba 3 is not in nixpkgs; the optional preview is available via the
`withPreview` flag (a pinned Mitsuba/Dr.Jit wheel).

**Status of the GPU build.** The three CUDA extensions (`flex_gemm`, `cumesh`, `o_voxel`) are
pinned by commit in `nix/extensions.nix` and built from source against nixpkgs' CUDA-13 torch.
Getting them to compile hermetically (and validating the full GPU run on a 4090) is the active
hardening target; treat those derivations as work-in-progress until this note says otherwise.
The hermetic non-GPU checks above are green.

## License

Original code here is **MIT** (see `LICENSES/`, SPDX headers, and `LICENSES.md`). It builds on
and credits Alchemy3D and ANNY (Apache-2.0), flex_gemm / cumesh / o_voxel / TRELLIS.2 (MIT),
and Mitsuba 3 / Dr.Jit (BSD-3). Model weights are the publishers' and are not distributed here.
