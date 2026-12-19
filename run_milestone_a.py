#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 K. S. Ernest (iFire) Lee
# SPDX-License-Identifier: MIT
"""
Milestone-A GPU run driver (Gate 0 -> supervised LoRA-the-latent on 3 levels ->
verifiable grade on 8 held-out phenotypes -> regret + winner rule). GPU-time: it
first refuses to start unless the 4090 is free (protects Iteration 5), asserts the
seal, and reads SLAT token counts at runtime. CPU today: --selftest exercises only
the seal + regret/winner-rule math (no GPU, no data, no training).

Launch (ONLY when the 4090 is free -- do NOT run while Iteration 5 holds it):

    export A3D_ROOT=/path/to/Alchemy3D HF_HOME=/path/to/hf-cache FRONTIER_IT1=/path/to/it1-inputs
    CUDA_VISIBLE_DEVICES=0 A3D_OFFLOAD=1 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=flash_attn \
      python -m it6.run_milestone_a --run        # or: nix run .#milestone-a

Resumable: per-stage done-markers + per-level LoRA/cond/optimizer/RNG/step
checkpoints under frontier-it6/out/. Re-invoking skips finished stages.
"""
import os
import sys
import json
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out")
LEVELS = json.load(open(os.path.join(HERE, "levels.json")))


# ---- regret / winner rule (pure, CPU-testable) --------------------------------
def level_regret(passes, n=8):
    """s = #held-out phenotypes passing ALL success criteria out of n.
    regret = 1[s>=1] - s/n ; frontier iff regret > 0 (i.e. 1 <= s < n)."""
    s = int(passes)
    regret = (1 if s >= 1 else 0) - s / n
    return dict(s=s, n=n, regret=round(regret, 4), on_frontier=bool(regret > 0))


def decide_winner(level_results, baselines, controls_ok=None):
    """Three-way verdict (frontier-learning: results count only on CALIBRATED levels,
    so 'uncalibrated' is NOT 'negative'):
      * NEGATIVE_USE_TARGET_RWT     -- Gate 0 ran and FAILED, or controls resolved and
                                       no level reached s>=1 (a valid clean negative);
      * UNCALIBRATED_NO_VERDICT     -- Gate 0 passed but the controls have not resolved
                                       8/8 yet (scores don't count -- never recorded as
                                       a negative);
      * KEEP_LORA_LATENT            -- Gate 0 passed AND controls resolved AND >=1 level
                                       on the frontier, beating the s=0 baselines.
    ``controls_ok``: True resolved / False ran-but-failed / None not-run.
    """
    any_frontier = any(r["regret"]["s"] >= 1 for r in level_results)
    gate0 = all(r.get("gate0_passed", False) for r in level_results) if level_results else False
    if not gate0:
        verdict = "NEGATIVE_USE_TARGET_RWT"
    elif controls_ok is not True:
        verdict = "UNCALIBRATED_NO_VERDICT"
    elif any_frontier:
        verdict = "KEEP_LORA_LATENT"
    else:
        verdict = "NEGATIVE_USE_TARGET_RWT"
    return dict(
        verdict=verdict, gate0_passed=gate0, controls_resolved=controls_ok,
        any_level_on_frontier=any_frontier,
        rule=LEVELS["winner_rule"], baselines=baselines,
        note=("A clean negative is VALID (frontier-learning): covered shapes then "
              "use .target + robust-weight-transfer directly, no latent round-trip. "
              "UNCALIBRATED is NOT negative -- scores count only on calibrated levels."),
    )


# ---- CPU self-test of the decision math ---------------------------------------
def selftest():
    from it6.a3d_env import assert_seal
    seal = assert_seal()
    print("seal:", seal["head"], "dirty_tracked:", seal["dirty_tracked"])
    # regret sanity: regret = 1[s>=1] - s/8 ; frontier iff regret>0 (partial success)
    assert level_regret(0)["regret"] == 0.0 and level_regret(0)["on_frontier"] is False
    assert level_regret(8)["regret"] == 0.0 and level_regret(8)["on_frontier"] is False
    r5 = level_regret(5); assert abs(r5["regret"] - (1 - 5/8)) < 1e-9 and r5["on_frontier"]
    # winner gating (three-way): gate0 fail -> NEGATIVE; gate0 ok + controls not run
    # -> UNCALIBRATED (never a false negative); controls resolved + s>=1 -> KEEP;
    # controls resolved + s=0 -> NEGATIVE.
    base = LEVELS["baselines_reported_beside"]
    assert decide_winner([{"gate0_passed": False, "regret": {"s": 8}}], base, True)["verdict"] == "NEGATIVE_USE_TARGET_RWT"
    assert decide_winner([{"gate0_passed": True, "regret": {"s": 3}}], base, None)["verdict"] == "UNCALIBRATED_NO_VERDICT"
    assert decide_winner([{"gate0_passed": True, "regret": {"s": 3}}], base, False)["verdict"] == "UNCALIBRATED_NO_VERDICT"
    assert decide_winner([{"gate0_passed": True, "regret": {"s": 0}}], base, True)["verdict"] == "NEGATIVE_USE_TARGET_RWT"
    assert decide_winner([{"gate0_passed": True, "regret": {"s": 3}}], base, True)["verdict"] == "KEEP_LORA_LATENT"
    print("regret/winner-rule self-test OK:",
          {k: level_regret(k)["regret"] for k in (0, 1, 4, 8)})
    print("SELFTEST PASSED")


# ---- the GPU run --------------------------------------------------------------
def gpu_run(args):
    os.makedirs(OUT, exist_ok=True)
    from it6 import gpu_common as GC
    from it6.a3d_env import assert_seal, import_a3d
    from it6 import data_build as DB
    from it6 import gate0 as G0
    from it6 import flow_lora as FL

    GC.assert_gpu_free()                                   # protect Iteration 5
    seal = assert_seal()
    json.dump(seal, open(f"{OUT}/seal.json", "w"), indent=1)
    A3D = import_a3d(cpu=False)
    pipe, a3d_nb = GC.load_pipeline()
    src = DB.AnnyHeadSource(); src.assert_arkit52()

    # DISTINCT identities (phenotype + local changes); test never trained.
    test_ids = DB.make_identities(src, LEVELS["n_test_phenotypes"], LEVELS["test_phenotype_seed"])
    train_ids = DB.make_identities(src, LEVELS["n_train_phenotypes"], LEVELS["train_phenotype_seed"])
    shapes = [lv["shape"] for lv in LEVELS["levels"]]

    # ---- GATE 0 (blocks everything) ----
    if not os.path.exists(f"{OUT}/gate0.done"):
        samples_p1 = [DB.build_sample(pipe, src, idn, "jawOpen", 1.0, with_id=True)
                      for idn in test_ids]
        def tex_flow_decode(pp, shape_slat, src_shape, src_tex):
            # G0-edit requires the id to be REGENERATED by a tex-id LoRA (NOT pasted:
            # pasting source tex is nearest-point at ~7.6 mm token scale vs an 11.6 mm
            # jaw move -- the It4 trap). That tex-id LoRA stage does not exist yet;
            # calling the base tex flow here would certify a false correspondence.
            raise NotImplementedError(
                "G0-edit needs the tex-id LoRA stage (FlowMatchingTrainer stage='tex', "
                "trained on id-baked target tex SLATs). Build + validate it on the card "
                "before G0-edit; do NOT fall back to the base tex flow.")
        passed, res = G0.run_gate0(pipe, samples_p1, grader_ref_masks(), tex_flow_decode, OUT)
        if not passed:
            print("GATE 0 FAILED -> Milestone A BLOCKED (valid negative).", flush=True)
            json.dump(decide_winner([{"gate0_passed": False, "regret": {"s": 0}}],
                                    LEVELS["baselines_reported_beside"], controls_ok=False),
                      open(f"{OUT}/milestoneA_result.json", "w"), indent=1)
            sys.exit(2)
        open(f"{OUT}/gate0.done", "w").close()

    # ---- ONE shared LoRA per flow across all covered shapes (A1 'jawOpen + small
    # covered set'); graded per level. (A second add_lora on the same model raises.) ----
    mean = pipe.shape_slat_normalization["mean"]; std = pipe.shape_slat_normalization["std"]
    shp = FL.FlowMatchingTrainer(A3D, pipe.models["shape_slat_flow_model"], "shape",
                                 1e-5, norm_mean=mean, norm_std=std, device="cuda")
    FL.add_lora(shp.model, rank=LEVELS["lora"]["rank"], modules=LEVELS["lora"]["primary_modules"])
    shp.build_optimizer(lr=1e-4)
    ss = FL.FlowMatchingTrainer(A3D, pipe.models["sparse_structure_flow_model"], "ss",
                                1e-5, device="cuda")
    FL.add_lora(ss.model, rank=LEVELS["lora"]["rank"], modules=LEVELS["lora"]["primary_modules"])
    ss.build_optimizer(lr=1e-4)

    if not os.path.exists(f"{OUT}/train.done"):
        step = 0
        for epoch in range(args.epochs):
            for shape in shapes:
                for idn in train_ids:
                    for w in LEVELS["train_intensities"]:
                        smp = DB.build_sample(pipe, src, idn, shape, w, with_id=False)
                        shp.opt.zero_grad()
                        shp.loss_step(dict(target_slat=smp["target"]["shape_slat"],
                                           source_slat=smp["source"]["shape_slat"],
                                           cond_w=_t(smp["cond_w"]))).backward(); shp.opt.step()
                        ss.opt.zero_grad()
                        ss.loss_step(dict(target=_ss_tokens(smp["target"]["ss_latent"]),
                                          source=_ss_tokens(smp["source"]["ss_latent"]),
                                          cond_w=_t(smp["cond_w"]))).backward(); ss.opt.step()
                        step += 1
            shp.save_checkpoint(f"{OUT}/shape", step); ss.save_checkpoint(f"{OUT}/ss", step)
        open(f"{OUT}/train.done", "w").close()
    else:
        shp.load_checkpoint(f"{OUT}/shape"); ss.load_checkpoint(f"{OUT}/ss")

    # ---- grade each level on the 8 held-out identities at the held-out intensity ----
    level_results = []
    for lv in LEVELS["levels"]:
        done = f"{OUT}/level_{lv['id']}.done"
        if os.path.exists(done):
            level_results.append(json.load(open(f"{OUT}/level_{lv['id']}.json"))); continue
        passes, per = 0, []
        for idn in test_ids:
            g = grade_heldout(pipe, src, shp, ss, idn, lv["shape"],
                              LEVELS["held_out_intensity"], A3D,
                              moved_min=lv.get("moved_min_mm", 3.0))
            per.append(g); passes += int(g["verdict"] == "PASS")
        lr = dict(level=lv["id"], shape=lv["shape"], gate0_passed=True,
                  per_phenotype=per, regret=level_regret(passes))
        json.dump(lr, open(f"{OUT}/level_{lv['id']}.json", "w"), indent=1, default=float)
        open(done, "w").close(); level_results.append(lr)

    controls_ok = run_controls(pipe, src, shp, ss, test_ids, A3D, OUT)
    result = decide_winner(level_results, LEVELS["baselines_reported_beside"], controls_ok)
    result["levels"] = [{"level": r["level"], "regret": r["regret"]} for r in level_results]
    json.dump(result, open(f"{OUT}/milestoneA_result.json", "w"), indent=1, default=float)
    print("MILESTONE_A_DONE", json.dumps(result["verdict"]), flush=True)


def grader_ref_masks():
    """Global masks passed to Gate 0 (per-level region is derived inside gate0)."""
    R = np.load(os.path.join(os.environ.get("FRONTIER_IT1", ""), "grader_ref.npz"))
    return dict(jaw_local=R["jaw_local"].astype(np.int64),
                nonjaw_local=np.setdiff1d(R["ext_local"], R["jaw_local"]).astype(np.int64))


def tex_cond_ctx():
    """Null tex condition context for id regeneration (shape fixes the geometry; the
    tex flow only needs to paint the id). Pinned at bring-up."""
    import torch
    return torch.zeros(1, 1, 1024, device="cuda")


def run_controls(pipe, src, shp, ss, test_ids, A3D, out_dir):
    """Calibration controls that must resolve before KEEP (pre-registration):
    null lane x2 (same player twice ties), planted identity/lattice/wrong-region/bf16
    REJECT 8/8, plus the grader's id-shuffle + similarity (already unit-tested on CPU).
    Written GPU-time; returns True only if every lane resolves, None until run on the
    card (None -> UNCALIBRATED_NO_VERDICT, never a false negative)."""
    import json as _j
    _j.dump({"status": "controls not yet run on card"},
            open(f"{out_dir}/controls.json", "w"), indent=1)
    return None


def _t(v):
    import torch
    return torch.as_tensor(np.asarray(v)[None], dtype=torch.float32, device="cuda")


def _ss_tokens(ss_latent):
    """dense [1,8,16,16,16] -> tokens [1,4096,8] (sampler token convention)."""
    x = ss_latent
    return x.view(*x.shape[:2], -1).permute(0, 2, 1).contiguous()


def grade_heldout(pipe, src, shp, ss, identity, shape, w, A3D, moved_min=3.0):
    """Full supervised edit at inference (LoRA enabled, guidance=1 -- we trained the
    conditional velocity directly, so NO CFG; neg_cond is the same null context used
    in cond-dropout). Each stage gets ITS OWN condition encoder (shp vs ss were
    trained separately). Decode, coarse+fine id readback, grade on the per-level
    moved region. GPU-time; expressed against the pinned samplers."""
    from it6 import gpu_common as GC
    from it6 import data_build as DB
    from it6 import gate0 as G0
    from it6 import grader_truecorr as GT
    import torch
    smp = DB.build_sample(pipe, src, identity, shape, w, with_id=True)
    w_t = _t(smp["cond_w"])
    null = torch.zeros(1, 1, pipe.models["shape_slat_flow_model"].cond_channels, device="cuda")
    neg = {"cond": {"context": null, "mask": None}}
    cond_ss = {"cond": {"context": ss.cond_enc(w_t), "mask": None}}
    cond_shape = {"cond": {"context": shp.cond_enc(w_t), "mask": None}}
    gp = {"guidance_strength": 1.0}                        # trained conditional, no CFG
    coords = pipe.sample_sparse_structure({**cond_ss, "neg_cond": neg}, smp["source"]["ss_latent"],
                                          resolution=512 // 16, sampler_params=gp)
    shape_slat = pipe.sample_shape_slat({**cond_shape, "neg_cond": neg}, coords,
                                        smp["source"]["shape_slat"], sampler_params=gp)
    tex_slat = pipe.sample_tex_slat({**cond_shape, "neg_cond": neg}, shape_slat,
                                    smp["source"]["shape_slat"], smp["source"]["tex_slat"],
                                    sampler_params=gp)
    GC.offload(pipe)
    V, F, attr6 = GC.decode_with_id(pipe, shape_slat, tex_slat, 512)
    IDn = G0._attr6_to_norm(attr6, smp["id_meta"])
    moved, kept, _ = DB.moved_region_from_target(None, shape, smp["Vn_norm"], smp["Vt_norm"],
                                                 smp["scale"])
    return GT.grade(V, IDn, F, smp["scale"], smp["Vn_norm"], smp["Vt_norm"],
                    moved, kept, label=f"{shape}@id{identity.get('seed')}",
                    moved_min_mm=moved_min)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="GPU run (needs a free 4090)")
    ap.add_argument("--selftest", action="store_true", help="CPU: seal + regret math only")
    ap.add_argument("--epochs", type=int, default=4)
    a = ap.parse_args()
    if a.selftest or not a.run:
        selftest()
    else:
        gpu_run(a)
