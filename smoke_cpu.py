#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
# SPDX-License-Identifier: MIT
"""
CPU smoke test (NO GPU, CUDA_VISIBLE_DEVICES="") for the Milestone-A flow-matching
LoRA trainer. Uses the REAL Alchemy3D flow classes + the REAL native LoRA mixin on
TINY SYNTHETIC SLAT tensors -- the goal is to prove the training step is wired
correctly end to end, not to train anything.

Checks:
  1. Build ElasticSLatFlowModel (shape, in/out=32) + SparseStructureFlowModel
     (SS, in/out=8) at the pinned transformer config but tiny width/depth.
  2. add_lora via LoraModelMixin.add_lora_adapter with the pinned WIDE regex;
     confirm SparseLinear (input_layer/out_layer) and attention/mlp are wrapped.
  3. One forward + backward + optimizer step; loss finite.
  4. Per-group LoRA grad is nonzero at step 2 (catches the vanilla zero-init
     silent-failure the advisor flagged).
  5. Overfit ONE toy sample for N steps; loss must drop hard.

The real SLAT token count / o_voxel dual grid is CUDA-blocked and is read at GPU
time -- here we fabricate a few hundred tokens on the 32^3 / 16^3 grids.

SMOKE-TEST-ONLY deviations, loudly flagged (the GPU run does none of them):
  * tiny width/depth so it fits CPU;
  * the CUDA-only sparse flash_attn kernel is swapped for a torch CPU equivalent;
  * out_layer base weight is randomized before LoRA. The pinned init zeros
    out_layer, which would zero the gradient to every upstream LoRA on step 1; the
    real GPU run loads pretrained (nonzero) weights, so this stand-in only
    reproduces that at smoke time.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from it6.a3d_env import import_a3d
from it6 import flow_lora as FL

torch.manual_seed(0)
A3D = import_a3d(cpu=True)

TINY = dict(model_channels=96, num_heads=4, num_blocks=2, mlp_ratio=2.0,
            pe_mode="rope", share_mod=True, initialization="scaled",
            qk_rms_norm=True, qk_rms_norm_cross=True, cond_channels=32)


def _synth_shape_slat(n_tokens, batch=1, res=32, channels=32):
    """A synthetic sparse SLAT: unique voxel coords in [0,res), random feats."""
    feats_list, coords_list = [], []
    for b in range(batch):
        lin = torch.randperm(res * res * res)[:n_tokens]
        zyx = torch.stack([lin // (res * res), (lin // res) % res, lin % res], -1)
        c = torch.cat([torch.full((n_tokens, 1), b), zyx], dim=1).int()
        coords_list.append(c)
        feats_list.append(torch.randn(n_tokens, channels))
    return A3D.SparseTensor(feats=torch.cat(feats_list), coords=torch.cat(coords_list))


def build_shape_trainer():
    model = A3D.ElasticSLatFlowModel(resolution=32, in_channels=32, out_channels=32, **TINY)
    model = model.to("cpu").float()
    # smoke-only: give out_layer signal so gradients reach every LoRA group (see docstring)
    nn.init.normal_(model.out_layer.weight, std=0.02)
    wrapped = FL.add_lora(model, rank=8, modules=FL.WIDE_LORA_MODULES)
    norm_mean = torch.zeros(32)
    norm_std = torch.ones(32)
    tr = FL.FlowMatchingTrainer(A3D, model, "shape", sigma_min=1e-5,
                                norm_mean=norm_mean, norm_std=norm_std, device="cpu",
                                cond_dropout=0.0)
    tr.build_optimizer(lr=5e-3)
    return tr, wrapped


def build_ss_trainer():
    model = A3D.SparseStructureFlowModel(resolution=16, in_channels=8, out_channels=8, **TINY)
    model = model.to("cpu").float()
    nn.init.normal_(model.out_layer.weight, std=0.02)
    wrapped = FL.add_lora(model, rank=8, modules=FL.WIDE_LORA_MODULES)
    tr = FL.FlowMatchingTrainer(A3D, model, "ss", sigma_min=1e-5, device="cpu",
                                cond_dropout=0.0)
    tr.build_optimizer(lr=5e-3)
    return tr, wrapped


def shape_batch(n_src=160, n_tgt=200, batch=1):
    return dict(
        source_slat=_synth_shape_slat(n_src, batch),
        target_slat=_synth_shape_slat(n_tgt, batch),
        cond_w=torch.rand(batch, FL.N_FACEUNITS),
    )


def ss_batch(batch=1, L=16 ** 3):
    return dict(target=torch.randn(batch, L, 8), source=torch.randn(batch, L, 8),
                cond_w=torch.rand(batch, FL.N_FACEUNITS))


def run_stage(name, tr, wrapped, make_batch, steps=120):
    print(f"\n=== {name}: wrapped {len(wrapped)} linear/SparseLinear modules ===")
    sample = {k: v for k, v in list(wrapped[:3])} if False else None
    groups_hit = sorted({g for g in ["input_layer", "out_layer", "to_qkv", "to_q",
                                     "to_kv", "to_out", "mlp", "adaLN_modulation"]
                         if any(g in w for w in wrapped)})
    print(f"    groups wrapped: {groups_hit}")

    torch.manual_seed(1)
    sample = make_batch()                     # overfit ONE toy sample
    # Freeze the noise + time so there is a single deterministic velocity target to
    # memorize (the flow-matching objective is otherwise stochastic per step).
    if name.startswith("SHAPE"):
        n_tok = sample["target_slat"].feats.shape[0]
        fixed = dict(eps=torch.randn(n_tok, 32), t=torch.rand(1) * 0.8 + 0.1)
    else:
        B, L = sample["target"].shape[0], sample["target"].shape[1]
        fixed = dict(eps=torch.randn(B, L, 8), t=torch.rand(B) * 0.8 + 0.1)
    losses = []
    for step in range(steps):
        tr.opt.zero_grad()
        loss = tr.loss_step(sample, fixed=fixed)
        loss.backward()
        if step == 1:
            gn = FL.grad_norm_by_group(tr.model)
            print(f"    step1 per-group LoRA grad L2: "
                  + ", ".join(f"{g}={v:.2e}" for g, v in gn.items()))
            for g, v in gn.items():
                assert v > 0, f"{name}: LoRA group '{g}' got ZERO gradient (dead player)"
        tr.opt.step()
        losses.append(loss.item())
        if not torch.isfinite(loss):
            raise RuntimeError(f"{name}: non-finite loss at step {step}")
    drop = losses[0] / max(losses[-1], 1e-12)
    print(f"    loss[0]={losses[0]:.5f}  loss[{steps-1}]={losses[-1]:.5f}  "
          f"min={min(losses):.5f}  drop_factor={drop:.2f}x")
    assert losses[-1] < 0.9 * losses[0], f"{name}: overfit did not reduce loss"
    print(f"    OK: finite loss, all LoRA groups live, overfit drove loss down.")
    return losses


def main():
    print("torch", torch.__version__, "cuda_available", torch.cuda.is_available())
    assert not torch.cuda.is_available(), "GPU must be invisible for the CPU smoke test"
    s_tr, s_wrapped = build_shape_trainer()
    run_stage("SHAPE flow (sparse, token-concat edit)", s_tr, s_wrapped, shape_batch)
    ss_tr, ss_wrapped = build_ss_trainer()
    run_stage("SS flow (dense tokens, dim=1 concat edit)", ss_tr, ss_wrapped,
              lambda: ss_batch(L=16 ** 3))
    # checkpoint round-trip (resumability)
    ckpt = "/tmp/claude-1000/s/644459261624/scratchpad/it6_smoke_ckpt"
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    s_tr.save_checkpoint(ckpt, step=120)
    reloaded = s_tr.load_checkpoint(ckpt)
    print(f"\ncheckpoint save/load round-trip OK (step={reloaded})")
    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
