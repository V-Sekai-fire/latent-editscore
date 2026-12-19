# Methodology — Iteration 6, Milestone A

This is a frontier-learning iteration: the success criteria are **pre-registered before the
run** (`levels.json`), **measurement decides the outcome**, and **a clean negative is a valid
result**. This document summarises the method; the machine-readable contract is `levels.json`.

## The question

Can a small supervised **LoRA on the sparse-latent flow** learn to apply a localized face edit
(e.g. `jawOpen`) to an identity it has never seen, such that the decoded geometry matches the
ANNY face-unit `.target` ground truth to within a **1.0 mm** bar on the region the face unit
actually moves, while leaving the rest of the head within 1.0 mm of neutral?

## Why the grader is geometric, not learned

A jaw edit changes decoded occupancy, so the edited decode has a **different vertex set** than
the neutral decode. A correspondence built on the neutral decode and reused by vertex index is
invalid, and nearest-surface pullback in deformed space collapses (it matches a neutral vertex
to the nearest point on the open-jaw surface, not the anatomical match).

The grader instead carries a **smooth 3-channel id field = the ANNY neutral rest position**,
baked into the texture attribute at encode time, so every decoded vertex carries its ANNY-rest
coordinate. To grade per ANNY vertex the map is inverted by **closest-point-in-id-space
barycentric transfer** (a stable common frame), then compared to the face-unit `.target`
position — a true per-vertex mm error. The id is stored **coarse+fine over 6 texture channels**
(sub-0.1 mm), because a single 8-bit channel over a ~244.5 mm head leaves a ~0.96 mm quantum
that nearly exhausts the 1.0 mm budget.

## Calibration controls (all must resolve before a grade counts)

- **id-shuffle** — permuting the id labels must destroy the correspondence (REJECT).
- **similarity** — a planted scale/rotation/translation must be recovered by Umeyama.
- **identity-as-edit** — a neutral decode labelled as the edit must REJECT (nothing moved).

A run whose controls have not been resolved is recorded as `UNCALIBRATED_NO_VERDICT`, never as
a negative.

## Gates and the three-way verdict

1. **Gate 0 (representation floor).** Before any training, confirm the pipeline can *represent*
   the edit through the true correspondence within the bar on 8 held-out identities. If Gate 0
   fails, the latent route is abandoned in favour of the `.target`-based robust-weight-transfer
   route (`NEGATIVE_USE_TARGET_RWT`).
2. **Training.** One shared LoRA per flow across three levels (jawOpen, mouthLowerDown, a mid
   face unit), supervised on ANNY phenotype×intensity pairs.
3. **Held-out grade.** Grade the 8 held-out identities at the held-out intensity on each level's
   own moved region, run the calibration controls, and emit a verdict:
   `KEEP_LORA_LATENT` / `NEGATIVE_USE_TARGET_RWT` / `UNCALIBRATED_NO_VERDICT`.

## Reproducibility and sealing

The run is pinned to a specific Alchemy3D commit and a specific set of input hashes
(`seal_inputs.sh` writes a manifest), and it is resumable via per-stage done-markers and
per-level checkpoints. The hermetic, restriction-free surface — the true-correspondence grader
and its controls — is exercised on a synthetic fixture in `it6/tests/test_grader_synthetic.py`
and wired into `nix flake check`.
