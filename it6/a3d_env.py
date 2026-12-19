# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
# SPDX-License-Identifier: MIT
"""
Sealed import harness for the pinned Alchemy3D checkout.

Two entry points:
  * ``import_a3d(cpu=False)``  -- import the real flow models / samplers / sparse
    modules / LoRA mixin from the pinned checkout. On GPU (cpu=False) this is a
    plain import. On CPU (cpu=True) it (a) stops the eager ``alchemy3d.__init__``
    and ``alchemy3d.modules.__init__`` from pulling flex_gemm / the heavy
    text-image extractors (which call ``torch.cuda`` at import), (b) forces the
    pure-python SparseTensor backend (SPARSE_CONV_BACKEND=none), and (c) swaps the
    CUDA-only sparse attention kernel for a numerically-equivalent CPU one so a
    forward/backward can run with NO GPU. Nothing about the math of the flow
    models, the LoRA, or the edit token-concat path is changed.

  * ``PINS`` / ``assert_seal()`` -- the frozen commit + HF snapshot the run is
    pinned to (frontier-learning: run from the pinned commit, freeze inputs).

The CPU attention shim is SMOKE-TEST ONLY and is loudly announced. The scored GPU
run imports with cpu=False and uses the real flash_attn kernel (the pin).
"""
from __future__ import annotations
import os
import sys
import types

# ---- the seal (iteration6-latent-editscore.md "Pin & seal") -------------------
# A3D_ROOT may be overridden to a pinned read-only copy made with
#   git -C <shared> archive 0d74142 | tar -x -C <pinned>
# so the scored run never imports from the shared checkout Iteration 5 is live on
# (frontier-learning: "shared checkout changed mid-run" is a known failure).
A3D_ROOT = os.environ.get("A3D_ROOT", "")  # Alchemy3D checkout (user-supplied; see README)
A3D_COMMIT = "0d74142b83ea4f7a24c0c417de769a3489332a3f"
HF_HUB = os.path.join(os.environ.get("HF_HOME", ""), "hub") if os.environ.get("HF_HOME") else ""
INSTRUCT_REPO = "libadi/Alchemy3D-Instruct"
INSTRUCT_SNAPSHOT = "a84a84b9d03fe0ea3dd57f62ffc456673d4b7234"
IT1 = os.environ.get("FRONTIER_IT1", "")  # regenerated Iteration-1 inputs (see scripts/)

PINS = dict(
    a3d_root=A3D_ROOT, a3d_commit=A3D_COMMIT, hf_hub=HF_HUB,
    instruct_repo=INSTRUCT_REPO, instruct_snapshot=INSTRUCT_SNAPSHOT,
)

# The pinned shape / sparse-structure denoiser configs, read off the pinned HF
# snapshot (ckpts/*.json). Kept here so the CPU smoke test can build a faithful
# (but tiny) model without the GPU, and so the GPU run asserts them against disk.
SHAPE_FLOW_ARGS = dict(
    resolution=32, in_channels=32, out_channels=32, model_channels=1536,
    cond_channels=1024, num_blocks=30, num_heads=12, mlp_ratio=5.3334,
    pe_mode="rope", share_mod=True, initialization="scaled",
    qk_rms_norm=True, qk_rms_norm_cross=True,
)
SS_FLOW_ARGS = dict(
    resolution=16, in_channels=8, out_channels=8, model_channels=1536,
    cond_channels=1024, num_blocks=30, num_heads=12, mlp_ratio=5.3334,
    pe_mode="rope", share_mod=True, initialization="scaled",
    qk_rms_norm=True, qk_rms_norm_cross=True,
)
# Sampler params as pinned in pipeline.json (Alchemy3D-Instruct).
SIGMA_MIN = 1e-5
SHAPE_SAMPLER = "FlowEulerSparseEditGuidanceIntervalSampler"
SS_SAMPLER = "FlowEulerEditGuidanceIntervalSampler"


def assert_seal():
    """Raise unless A3D_ROOT is the pinned commit. Handles BOTH a git checkout (HEAD
    must equal the pin; dirty tracked files are reported, not fatal) AND a pinned
    read-only copy made with ``git archive`` (no .git -- then a ``.pinned_commit``
    marker file must equal the pin)."""
    import subprocess
    if os.path.isdir(os.path.join(A3D_ROOT, ".git")):
        head = subprocess.check_output(
            ["git", "-C", A3D_ROOT, "rev-parse", "HEAD"]).decode().strip()
        if head != A3D_COMMIT:
            raise RuntimeError(
                f"Alchemy3D HEAD {head} != pinned {A3D_COMMIT}. Use the pinned copy "
                f"(git archive {A3D_COMMIT}) or a worktree at the pin.")
        dirty = subprocess.check_output(
            ["git", "-C", A3D_ROOT, "status", "--porcelain"]).decode().strip()
        tracked = [l for l in dirty.splitlines() if l[:2].strip() in ("M", "D", "R", "A")]
        return dict(head=head, dirty_tracked=tracked, source="git_checkout")
    marker = os.path.join(A3D_ROOT, ".pinned_commit")
    if not os.path.exists(marker):
        raise RuntimeError(
            f"A3D_ROOT {A3D_ROOT} is not a git checkout and has no .pinned_commit "
            f"marker; cannot verify the seal. Create it with "
            f"`git -C <shared> archive {A3D_COMMIT} | tar -x -C {A3D_ROOT}` and "
            f"`echo {A3D_COMMIT} > {A3D_ROOT}/.pinned_commit`.")
    head = open(marker).read().strip()
    if head != A3D_COMMIT:
        raise RuntimeError(f"pinned copy marker {head} != {A3D_COMMIT}")
    return dict(head=head, dirty_tracked=[], source="pinned_archive_copy")


# ---- CPU-safe import ----------------------------------------------------------
def _install_cpu_shims():
    """Stub the eager package __init__ files and CUDA-only deps so the pure-torch
    flow modules import on a machine with no GPU. Must run BEFORE any alchemy3d
    import."""
    os.environ.setdefault("SPARSE_CONV_BACKEND", "none")   # SparseTensor -> plain dict
    os.environ.setdefault("ATTN_BACKEND", "sdpa")          # dense SS attention -> torch sdpa

    # flex_gemm's package __init__ autotunes against a live GPU at import; we never
    # call its kernels in the flow forward (no sparse conv), so a dummy is safe.
    if "flex_gemm" not in sys.modules:
        fg = types.ModuleType("flex_gemm")
        fg.__path__ = []  # mark as package so submodule imports degrade gracefully
        sys.modules["flex_gemm"] = fg

    # Replace the eager package __init__s with bare namespace packages pointed at
    # the real source dir. Submodule imports (alchemy3d.models.*, .modules.sparse.*)
    # still resolve via __path__, but ``from . import representations`` /
    # ``from .flux2 import ...`` in the stubbed __init__ never run.
    def _bare(name, path):
        m = types.ModuleType(name)
        m.__path__ = [path]
        m.__package__ = name
        sys.modules[name] = m

    pkg = os.path.join(A3D_ROOT, "alchemy3d")
    _bare("alchemy3d", pkg)
    _bare("alchemy3d.modules", os.path.join(pkg, "modules"))
    # utils/__init__.py eagerly imports render_utils -> renderers -> representations
    # -> flex_gemm (CUDA). The flow models only need utils.elastic_utils (pure torch),
    # imported as a submodule, so a bare namespace package is enough.
    _bare("alchemy3d.utils", os.path.join(pkg, "utils"))


def _patch_sparse_attention_for_cpu():
    """Swap the flash_attn-only sparse SDPA for a per-batch torch implementation.
    Identical math (block-diagonal attention over the VarLen layout), runs on CPU.
    Patches both the defining module and the name already imported into modules.py.
    """
    import torch
    import torch.nn.functional as F
    from alchemy3d.modules.sparse import VarLenTensor
    from alchemy3d.modules.sparse.attention import full_attn as _fa

    def _attn_blocks(q_list, k_list, v_list):
        outs = []
        for q, k, v in zip(q_list, k_list, v_list):   # each [L, H, C]
            qh = q.permute(1, 0, 2).unsqueeze(0)       # [1,H,Lq,C]
            kh = k.permute(1, 0, 2).unsqueeze(0)
            vh = v.permute(1, 0, 2).unsqueeze(0)
            oh = F.scaled_dot_product_attention(qh, kh, vh)   # [1,H,Lq,Cv]
            outs.append(oh.squeeze(0).permute(1, 0, 2))       # [Lq,H,Cv]
        return torch.cat(outs, dim=0)

    def naive_sparse_sdpa(*args, **kwargs):
        n = len(args) + len(kwargs)
        if n == 1:
            qkv = args[0] if args else kwargs["qkv"]           # VarLen [T,3,H,C]
            lay = qkv.layout
            q_list, k_list, v_list = [], [], []
            for sl in lay:
                blk = qkv.feats[sl]                            # [L,3,H,C]
                q_list.append(blk[:, 0]); k_list.append(blk[:, 1]); v_list.append(blk[:, 2])
            out = _attn_blocks(q_list, k_list, v_list)
            return qkv.replace(out)
        if n == 2:
            q = args[0] if args else kwargs["q"]
            kv = args[1] if len(args) > 1 else kwargs["kv"]
            q_list = _split_q(q)
            k_list, v_list = _split_kv(kv, len(q_list))
            out = _attn_blocks(q_list, k_list, v_list)
            return q.replace(out) if isinstance(q, VarLenTensor) else _redense(out, q)
        if n == 3:
            q = args[0] if args else kwargs["q"]
            k = args[1] if len(args) > 1 else kwargs["k"]
            v = args[2] if len(args) > 2 else kwargs["v"]
            q_list = _split_q(q)
            k_list = _split_simple(k, len(q_list))
            v_list = _split_simple(v, len(q_list))
            out = _attn_blocks(q_list, k_list, v_list)
            return q.replace(out) if isinstance(q, VarLenTensor) else _redense(out, q)
        raise ValueError(f"naive_sparse_sdpa: bad arg count {n}")

    def _split_q(q):
        if isinstance(q, VarLenTensor):
            return [q.feats[sl] for sl in q.layout]            # [L,H,C]
        N, L = q.shape[0], q.shape[1]
        return [q[i] for i in range(N)]                        # [L,H,C]

    def _split_kv(kv, N):
        if isinstance(kv, VarLenTensor):
            ks, vs = [], []
            for sl in kv.layout:
                blk = kv.feats[sl]                             # [L,2,H,C]
                ks.append(blk[:, 0]); vs.append(blk[:, 1])
            return ks, vs
        # dense [N,L,2,H,C]
        return [kv[i, :, 0] for i in range(N)], [kv[i, :, 1] for i in range(N)]

    def _split_simple(x, N):
        if isinstance(x, VarLenTensor):
            return [x.feats[sl] for sl in x.layout]
        return [x[i] for i in range(N)]                        # dense [N,L,H,C]

    def _redense(out, q):
        N, L = q.shape[0], q.shape[1]
        return out.reshape(N, L, *out.shape[1:])

    _fa.sparse_scaled_dot_product_attention = naive_sparse_sdpa
    # modules.py did `from .full_attn import sparse_scaled_dot_product_attention`
    import alchemy3d.modules.sparse.attention.modules as _m
    _m.sparse_scaled_dot_product_attention = naive_sparse_sdpa
    print("[a3d_env] CPU sparse-attention shim installed (SMOKE TEST ONLY; "
          "GPU run uses the pinned flash_attn kernel).", flush=True)


_IMPORTED = {}


def import_a3d(cpu: bool = False):
    """Return a namespace with the pinned flow / sampler / sparse / lora symbols."""
    key = "cpu" if cpu else "gpu"
    if key in _IMPORTED:
        return _IMPORTED[key]
    if A3D_ROOT not in sys.path:
        sys.path.insert(0, A3D_ROOT)
    # HF_HOME must be set by the caller to a cache holding the user-supplied weights (see README).
    if cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        _install_cpu_shims()

    from alchemy3d.models.structured_latent_flow import ElasticSLatFlowModel, SLatFlowModel
    from alchemy3d.models.sparse_structure_flow import SparseStructureFlowModel
    from alchemy3d.modules.sparse import SparseTensor, VarLenTensor, sparse_cat
    from alchemy3d.samplers.flow_euler import (
        FlowEulerSparseEditSampler, FlowEulerEditSampler,
    )
    if cpu:
        _patch_sparse_attention_for_cpu()

    ns = types.SimpleNamespace(
        ElasticSLatFlowModel=ElasticSLatFlowModel,
        SLatFlowModel=SLatFlowModel,
        SparseStructureFlowModel=SparseStructureFlowModel,
        SparseTensor=SparseTensor, VarLenTensor=VarLenTensor, sparse_cat=sparse_cat,
        FlowEulerSparseEditSampler=FlowEulerSparseEditSampler,
        FlowEulerEditSampler=FlowEulerEditSampler,
    )
    _IMPORTED[key] = ns
    return ns
