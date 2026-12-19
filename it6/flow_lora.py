# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
# SPDX-License-Identifier: MIT
"""
Milestone-A flow-matching LoRA trainer for the SLAT shape flow + sparse-structure
flow, built on Alchemy3D's NATIVE modules (NOT PEFT/trl/unsloth -- those don't fit
sparse-3D flows; SparseLinear subclasses nn.Linear so the native mixin wraps it,
PEFT would miss it).

What this file is, grounded in the pinned source (commit 0d74142):

  * LoRA attaches through ``LoraModelMixin.add_lora_adapter`` (models/mixins/lora.py)
    on both ``ElasticSLatFlowModel`` (shape, in=out=32) and ``SparseStructureFlowModel``
    (SS, in=out=8). ``freeze_base=True`` trains only lora_A/lora_B.

  * The edit source enters by TOKEN-SEQUENCE CONCAT, not channel-concat and not CFG.
    This is the detail the design doc left as a "pinned code-read"; the code resolves
    it: ``FlowEulerSparseEditSampler._inference_model`` does
    ``x_in = _sparse_token_cat(x_t, source)`` ... ``model(x_in, t, cond=...,
    rfe_source=source)`` ... ``_sparse_token_prefix(pred, x_t)`` -- so ``input_layer``
    stays in_features=32/8 (confirmed on disk) and ``concat_cond`` is None for the
    shape edit. We reuse the sampler's own static token-cat / prefix helpers so
    training is bit-for-bit the same token handling as inference. ``rfe_source`` is
    swallowed by ``SLatFlowModel.forward(**kwargs)`` at this checkpoint, so we omit it.

  * The faceunit + intensity condition is the A2 *primary* encoding: a 52-d ARKit
    weight vector -> small MLP -> cond_channels (1024) cross-attention context. It is
    a SEPARATE module from the frozen flow (so freeze_base doesn't freeze it, it goes
    in the optimizer, and it is checkpointed separately from save_lora_weights).

  * Objective = rectified flow-matching exactly as the pinned sampler parameterizes it
    (samplers/flow_euler.py). With sigma_min and t in [0,1], t=1 the noise end:
        x_t = (1-t)*x0 + (sigma_min + (1-sigma_min)*t)*eps
        v   = (1-sigma_min)*eps - x0          # target velocity the model predicts
    the model receives 1000*t. Shape loss is in the normalized latent (per-channel
    mean/std from pipeline.json); SS loss is unnormalized. fp32 throughout, never
    bf16 weight cast (bf16 is control (d), run last).
"""
from __future__ import annotations
import os
import torch
import torch.nn as nn

# Pinned LoRA module regexes (iteration6-latent-editscore.md Stage A2).
WIDE_LORA_MODULES = ["to_qkv|to_q|to_kv|to_out", r"\.mlp\.[02]$",
                     "adaLN_modulation", "input_layer|out_layer"]
ATTN_ONLY_LORA_MODULES = ["to_qkv|to_q|to_kv|to_out"]
N_FACEUNITS = 52


class ConditionEncoder(nn.Module):
    """52-d faceunit weight vector -> cond_channels cross-attention context [B,1,C].

    A single cross-attn token is sufficient (the flow cross-attends to it); the
    intensity/combination axes text lacked ride directly in the input magnitudes.
    """

    def __init__(self, cond_channels: int, n_faceunits: int = N_FACEUNITS,
                 hidden: int = 1024, n_tokens: int = 1):
        super().__init__()
        self.n_tokens = n_tokens
        self.net = nn.Sequential(
            nn.Linear(n_faceunits, hidden), nn.SiLU(),
            nn.Linear(hidden, cond_channels * n_tokens),
        )
        self.cond_channels = cond_channels

    def forward(self, w: torch.Tensor) -> torch.Tensor:        # w: [B, 52]
        h = self.net(w)
        return h.reshape(w.shape[0], self.n_tokens, self.cond_channels)

    def null(self, batch: int, device, dtype) -> torch.Tensor:
        """Zero-condition context (for the null lane / CFG-off training)."""
        return torch.zeros(batch, self.n_tokens, self.cond_channels,
                           device=device, dtype=dtype)


def add_lora(model, rank: int = 32, modules=None, adapter_name: str = "milestoneA"):
    """Attach a LoRA adapter through the native mixin; returns the wrapped names."""
    modules = WIDE_LORA_MODULES if modules is None else modules
    wrapped = model.add_lora_adapter(
        rank=rank, modules=modules, adapter_name=adapter_name, freeze_base=True)
    return wrapped


def lora_parameters(model):
    return [p for n, p in model.named_parameters()
            if (".lora_A." in n or ".lora_B." in n) and p.requires_grad]


class FlowMatchingTrainer:
    """Trains one flow (shape or SS) with its condition encoder.

    stage: "shape" (sparse, token-concat edit via sampler statics) or
           "ss"    (dense tokens, dim=1 concat edit).
    """

    def __init__(self, a3d, model, stage: str, sigma_min: float,
                 norm_mean=None, norm_std=None, device="cpu",
                 cond_dropout: float = 0.1):
        assert stage in ("shape", "ss")
        self.a3d = a3d
        self.model = model
        self.stage = stage
        self.sigma_min = float(sigma_min)
        self.device = device
        self.cond_dropout = cond_dropout
        self.cond_enc = ConditionEncoder(model.cond_channels).to(device)
        # mean/std are per-channel [C] tensors for the shape stage, None for SS.
        if norm_mean is not None:
            norm_mean = torch.as_tensor(norm_mean, dtype=torch.float32, device=device).reshape(1, -1)
            norm_std = torch.as_tensor(norm_std, dtype=torch.float32, device=device).reshape(1, -1)
        self.norm_mean, self.norm_std = norm_mean, norm_std
        # Reuse the sampler's EXACT token helpers so training matches inference.
        self._tok_cat = a3d.FlowEulerSparseEditSampler._sparse_token_cat
        self._tok_prefix = a3d.FlowEulerSparseEditSampler._sparse_token_prefix

    # -- normalization (shape only) --------------------------------------------
    def _normalize(self, feats):
        if self.norm_mean is None:
            return feats
        return (feats - self.norm_mean) / self.norm_std

    # -- edit-path forward: predict velocity on the TARGET tokens only ----------
    def _forward_shape(self, x_t_st, source_st, t_model, cond_ctx):
        x_in = self._tok_cat(x_t_st, source_st)                # [noisy_tgt ; source]
        pred_full = self.model(x_in, t_model, cond=cond_ctx)   # concat_cond=None
        return self._tok_prefix(pred_full, x_t_st)             # target tokens

    def _forward_ss(self, x_t, source, t_model, cond_ctx):
        x_in = torch.cat([x_t, source], dim=1)                 # [B, 2L, 8] tokens
        pred_full = self.model(x_in, t_model, cond=cond_ctx)   # [B, 2L, 8]
        return pred_full[:, :x_t.shape[1], :]                  # target prefix

    def _sample_t(self, batch):
        return torch.rand(batch, device=self.device)           # U(0,1), t=1 is noise

    def loss_step(self, batch, fixed=None):
        """batch dict:
            shape stage: target_slat, source_slat (SparseTensor, 32-ch, raw latent),
                         cond_w [B,52]
            ss stage:    target [B,L,8], source [B,L,8], cond_w [B,52]
        Returns a scalar flow-matching loss (velocity MSE on target tokens).

        ``fixed`` (optional): dict with pre-drawn ``eps`` and ``t`` [B] in [0,1]. The
        training loop draws fresh noise/time each step; the overfit sanity check
        freezes them so a single deterministic velocity target can be memorized.
        """
        sig = self.sigma_min
        w = batch["cond_w"].to(self.device)
        B = w.shape[0]
        cond_ctx = self.cond_enc(w)
        if self.training_cond_dropout() and fixed is None:
            mask = (torch.rand(B, device=self.device) < self.cond_dropout)
            if mask.any():
                cond_ctx = cond_ctx.clone()
                cond_ctx[mask] = 0.0                            # null condition

        if self.stage == "shape":
            tgt = batch["target_slat"]
            src = batch["source_slat"]
            x0 = self._normalize(tgt.feats)                    # [T_tgt, 32]
            src_feats = self._normalize(src.feats)
            src_st = src.replace(src_feats)
            eps = fixed["eps"] if fixed else torch.randn_like(x0)
            # one t per batch item, broadcast to that item's tokens
            t = fixed["t"] if fixed else self._sample_t(B)     # [B]
            bmap = tgt.batch_boardcast_map                     # token -> batch idx
            t_tok = t[bmap].unsqueeze(-1)                       # [T_tgt,1]
            x_t = (1 - t_tok) * x0 + (sig + (1 - sig) * t_tok) * eps
            v = (1 - sig) * eps - x0
            x_t_st = tgt.replace(x_t)
            t_model = 1000.0 * t                               # model sees 1000*t
            pred = self._forward_shape(x_t_st, src_st, t_model, cond_ctx)
            return ((pred.feats - v) ** 2).mean()

        # SS stage (dense tokens)
        tgt = batch["target"].to(self.device)                  # [B,L,8]
        src = batch["source"].to(self.device)
        x0 = tgt
        eps = fixed["eps"] if fixed else torch.randn_like(x0)
        t = (fixed["t"] if fixed else self._sample_t(B)).reshape(B, 1, 1)
        x_t = (1 - t) * x0 + (sig + (1 - sig) * t) * eps
        v = (1 - sig) * eps - x0
        t_model = 1000.0 * t.reshape(B)
        pred = self._forward_ss(x_t, src, t_model, cond_ctx)
        return ((pred - v) ** 2).mean()

    _in_training = True

    def training_cond_dropout(self):
        return self._in_training and self.cond_dropout > 0.0

    # -- optimizer / checkpoint -------------------------------------------------
    def build_optimizer(self, lr: float = 1e-4, weight_decay: float = 0.0):
        params = lora_parameters(self.model) + list(self.cond_enc.parameters())
        self.opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        return self.opt

    def save_checkpoint(self, path: str, step: int, adapter_name="milestoneA"):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.model.save_lora_weights(path + ".lora.safetensors", adapter_name=adapter_name)
        torch.save(dict(
            cond_enc=self.cond_enc.state_dict(),
            opt=self.opt.state_dict(),
            step=step,
            torch_rng=torch.get_rng_state(),
            sigma_min=self.sigma_min, stage=self.stage,
        ), path + ".trainer.pt")

    def load_checkpoint(self, path: str, adapter_name="milestoneA"):
        self.model.load_lora_weights(path + ".lora.safetensors", adapter_name=adapter_name)
        st = torch.load(path + ".trainer.pt", map_location=self.device, weights_only=False)
        self.cond_enc.load_state_dict(st["cond_enc"])
        self.opt.load_state_dict(st["opt"])
        torch.set_rng_state(st["torch_rng"])
        return st["step"]


def grad_norm_by_group(model):
    """Per-group LoRA grad L2 (catches the vanilla-zero-init silent-failure: if a
    group reads 0, that player gets no learning signal)."""
    groups = {"attn": ["to_qkv", "to_q", "to_kv", "to_out"],
              "mlp": [".mlp."], "adaLN": ["adaLN_modulation"],
              "in_out": ["input_layer", "out_layer"]}
    out = {g: 0.0 for g in groups}
    for n, p in model.named_parameters():
        if p.grad is None or (".lora_A." not in n and ".lora_B." not in n):
            continue
        for g, keys in groups.items():
            if any(k in n for k in keys):
                out[g] += float(p.grad.detach().pow(2).sum())
    return {g: v ** 0.5 for g, v in out.items()}
