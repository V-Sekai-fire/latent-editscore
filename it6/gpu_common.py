# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
# SPDX-License-Identifier: MIT
"""
GPU-time helpers (run on the freed 4090; CUDA-blocked today). Pipeline load exactly
as It1/It5, the fp32 / no-bf16-weight-cast precision pins, the A3D_OFFLOAD dance, a
4090-BUSY GUARD that refuses to start while another ML process holds the card, and
the decoded-vertex id readback for the true correspondence.
"""
from __future__ import annotations
import os
import sys
import types
import numpy as np

A3D_ROOT = os.environ.get("A3D_ROOT", "")  # Alchemy3D checkout (user-supplied; see README)
IT1_SCRIPTS = os.path.join(os.environ.get("FRONTIER_IT1", ""), "scripts")


# Desktop/display processes legitimately hold a CUDA/GL context but are NOT ML
# compute competitors; they must not trip the It5-protection guard. Matched as
# case-insensitive substrings of the process comm.
_DESKTOP_COMMS = ("discord", "nautilus", "1password", "ptyxis", "xorg", "xwayland",
                  "gnome-shell", "gnome-", "mutter", "kwin", "firefox", "chrome",
                  "chromium", "electron", "code", "slack", "obs", "steam", "spotify",
                  "plasmashell", "gjs", "Xorg")


def assert_gpu_free(max_other_mem_mb=500):
    """Refuse to run while ANOTHER ML process holds the 4090 (protects It5). A process
    in _DESKTOP_COMMS (Discord, nautilus, 1password, terminal, compositor, ...) is a
    display client, not a compute competitor, and is ignored regardless of VRAM. Only a
    non-desktop process over max_other_mem_mb blocks -- that is what an It5 training run
    looks like. We do NOT kill anything."""
    import subprocess
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception as e:
        raise RuntimeError(f"nvidia-smi unavailable; refusing to start blind: {e}")
    mine = os.getpid()
    others = []
    for line in out.splitlines():
        if not line.strip():
            continue
        pid, mem = [x.strip() for x in line.split(",")]
        if int(pid) == mine or float(mem) <= max_other_mem_mb:
            continue
        try:
            comm = subprocess.check_output(["ps", "-o", "comm=", "-p", pid],
                                           stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            comm = ""
        if any(d in comm.lower() for d in _DESKTOP_COMMS):
            continue  # desktop app, not an ML run
        others.append((pid, mem, comm))
    if others:
        raise RuntimeError(
            f"4090 is BUSY (non-desktop compute apps {others}). Iteration 5 may be "
            f"running -- refusing to start so its run is not disturbed.")
    return True


def set_precision_env():
    """fp32 denoisers, never bf16 weight cast (bf16 is control (d), run last)."""
    os.environ.setdefault("A3D_OFFLOAD", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("ATTN_BACKEND", "sdpa")
    os.environ.setdefault("SPARSE_ATTN_BACKEND", "flash_attn")
    # alchemy3d.utils.dump_pbr asserts BLENDER_PATH at IMPORT, but the noblender encode
    # path never calls dump_pbr(). Satisfy the import assert only (real binary present).
    os.environ.setdefault("BLENDER_PATH", "/usr/bin/blender")


def load_pipeline():
    if A3D_ROOT not in sys.path:
        sys.path.insert(0, A3D_ROOT)
    if IT1_SCRIPTS not in sys.path:
        sys.path.insert(0, IT1_SCRIPTS)
    set_precision_env()
    import torch
    import a3d_nb
    from alchemy3d.pipelines import Alchemy3DInstructPipeline
    pipe = Alchemy3DInstructPipeline.from_pretrained(model_name_or_path="libadi/Alchemy3D-Instruct")
    pipe.cuda()
    # keep fp32 denoiser weights; the only bf16 is the unchanged autocast wrapper
    for k in ("shape_slat_flow_model", "sparse_structure_flow_model"):
        pipe.models[k].float()
    pipe._cur = None

    def _enc(self, source, encode_ss=True):
        Vv, Ff = self._cur
        return a3d_nb.encode_noblender(self, Vv, Ff, encode_ss=encode_ss)
    pipe.encode = types.MethodType(_enc, pipe)
    return pipe, a3d_nb


def offload(pipe):
    if os.environ.get("A3D_OFFLOAD"):
        import gc
        import torch
        for k, m in pipe.models.items():
            if "encoder" in k:
                m.to("cpu")
        if hasattr(pipe, "text_cond_model"):
            pipe.text_cond_model.to("cpu")
        gc.collect(); torch.cuda.empty_cache()


def decode_with_id(pipe, shape_slat, tex_slat, resolution=512):
    """Decode and read back the per-decoded-vertex tex attribute using the pipeline's
    OWN sampler -- MeshWithVoxel.query_attrs -> flex_gemm grid_sample_3d, mode='trilinear'
    (representations/mesh/base.py:222). This is the faithful readback the decoder uses to
    texture the mesh (NOT a hand-rolled nearest/KDTree), so the measured error is the
    tex-VAE + decode floor, not a readback artifact. Returns (V, F, attr6 in [0,1]) with
    attr6 = base_color(0:3) + metallic/roughness/alpha(3:6) per pbr_attr_layout.
    """
    import torch
    mesh = pipe.decode_latent(shape_slat, tex_slat, resolution)[0]
    with torch.no_grad():
        vattr = mesh.query_attrs(mesh.vertices)            # trilinear, [Nverts, C] float
    V = mesh.vertices.detach().cpu().numpy().astype(np.float64)
    F = mesh.faces.detach().cpu().numpy().astype(np.int64)
    attr = vattr.detach().cpu().numpy()
    # pbr_attr_layout orders base_color first; slice the first 6 channels explicitly
    attr6 = np.clip(attr[:, 0:6], 0.0, 1.0)
    return V, F, attr6
