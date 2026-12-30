"""PH29 v2.1 Single-Factor Ablation: Relax Global Parameter Cap under kOmegaSST Reference.

Directly addresses v2 Review C001 (§6 & §13 Q3):
  - Reuses the exact accepted kOmegaSST 14k & 3.5k reference fields (SHA-256 verified)
    and exact WP2 3.5k/14k baselines without re-solving Stage 1.
  - Holds the 3-round budget, step radius (Delta=0.35), lambda, FD step (0.002), and
    beta_min_safe (0.1) strictly identical to the cap=0.60 SST test.
  - Only relaxes GLOBAL_CAP from 0.60 to 2.00 (> 3 * 0.35 = 1.05, so the global cap
    is guaranteed inactive across all 3 rounds).
  - Evaluates M, U, P on both 3.5k and 14k (a075, a125), reporting parameter norms,
    cos(c_U, c_P), angle(c_U, c_P), step/global multipliers, G1/G2/G3, RawFF, IncFF,
    FF_H, L_L, L_H, and signed p/tau decomposition side-by-side against cap=0.60.
"""
import json, math, os, shutil, signal, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

PROJECT = Path("/cfd/ph29_project")
for p in (str(PROJECT / "PH29_3C1_14k_P0_terminal_fields"), str(PROJECT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import ph29_exp3a_identifiability as e3
import ph29_audit_utils_v6 as v6
import ph29_exp3c_p2_step2b_phase1_ref14k as ph1
import ph29_exp3c_p2_step2b_phase2_retrain as ph2
import ph29_exp3c_v21_stage2_paired_bias_2x2_resume as drv
import ph29_exp3c_v21_14k_frozen_eval as tb
import ph29_exp3c_v21_sst_crossfamily as sst
import ph29_force_pressure_shear_decomp as fdec
from lm_two_balls import solve_lm_two_balls
from ph29_terminal_fields import accept, accepted, file_sha, require

SST_BASE = PROJECT / "cases/exp3c_v21_sst_crossfamily_20261229"
OUT_DIR = PROJECT / "cases/exp3c_v21_sst_relaxcap_20261230"
S1_V1_OUT = PROJECT / "cases/exp3c_v21_stage1_wp2_14k_pairs_20261226"
TIER_B_OUT = PROJECT / "cases/exp3c_v21_14k_frozen_eval_B_20261227"
BUNDLE_DIR = PROJECT / "kdd2027_paper_artifacts/v3_repro_bundle"

GLOBAL_CAP_RELAX = 2.00  # > 3 * STEP_CAP (1.05): isolates global-cap removal cleanly
COMP_THRESH = 1e-4
GEOMS_3 = (("a100", 1.00), ("a075", 0.75), ("a125", 1.25))
EVAL_GEOMS = ("a075", "a125")
REGIMES = ("M", "U", "P")


def run_3p5k_sa(job_name, w_vec, ginfo, f_init, parent_ref, *, tag="RC35"):
    t0 = time.time()
    job_dir = OUT_DIR / "jobs" / job_name
    w_list = [float(x) for x in w_vec]
    v6.assert_not_official_test(job_name, ginfo["alpha"], ginfo["Lx"], drv.LY0)

    def secant_stage(stage_name, f_start, tol, bal, cur_parent, max_it):
        hist = []
        f_cur = float(f_start)
        f_prev, e_prev = None, None
        ref = None
        for idx in range(1, max_it + 1):
            ref = drv.call_3p5k(
                job_dir, ginfo=ginfo, stage=stage_name, index=idx,
                w=w_list, f=f_cur, tol=tol, parent=cur_parent,
            )
            rec = ref.metadata(); res = rec["result"]
            e_cur = float(res["U_bulk_crest"]) - drv.U_B_TARGET
            rel_cur = e_cur / drv.U_B_TARGET
            hist.append({
                "stage": stage_name, "index": idx, "time": rec["time"],
                "f": float(res["f"]), "CD_bottom": float(res["CD_bottom"]), "CD_top": float(res["CD_top"]),
                "relU": rel_cur, "flux_rel_err": float(res["flux_rel_err"]), "Q_from_U_rel": float(res["Q_from_U_rel"]),
            })
            cur_parent = ref
            if abs(rel_cur) <= bal:
                return ref, hist
            if f_prev is not None and abs(e_cur - e_prev) / drv.U_B_TARGET > max(1e-9, 5.0 * bal) and abs(f_cur - f_prev) > 1e-15 * f_cur:
                f_next = f_cur - e_cur * (f_cur - f_prev) / (e_cur - e_prev)
            else:
                f_next = f_cur * (drv.U_B_TARGET / float(res["U_bulk_crest"])) ** 1.8
            f_prev, e_prev = f_cur, e_cur
            f_cur = float(f_next)
        raise RuntimeError(f"[{job_name}] {stage_name} did not reach bal={bal}")

    ref_c, hc = secant_stage("coarse", f_init, drv.TOL_C, drv.BAL_C, parent_ref, max_it=15)
    ref_s, hs = secant_stage("strict", hc[-1]["f"], drv.TOL_P, drv.BAL_P, ref_c, max_it=18)
    tok = accept(ref_s, target=drv.U_B_TARGET, bal_tol=drv.BAL_P)
    acc = accepted(job_dir)
    fin = hs[-1]
    obs, fu, fv, bf, _ = ginfo["sampler"](acc)
    print(
        f"[{tag}:OK] {job_name:28s} | nc={len(hc)} ns={len(hs)} T={fin['time']:>5s} "
        f"relU={fin['relU']:+.2e} bmin={bf.min():.4f} CD_b={fin['CD_bottom']:.8f} t={time.time()-t0:.1f}s",
        flush=True,
    )
    return job_name, {
        "job_name": job_name, "job_dir": job_dir, "accepted_token": tok, "ref": acc,
        "n_calls": len(hc) + len(hs), "final": fin, "obs80": obs, "fullU": fu, "fullV": fv, "beta_min": float(bf.min()),
    }


def vec_pair_stats(a: np.ndarray, b: np.ndarray):
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    diff = float(np.linalg.norm(a - b))
    if na == 0.0 or nb == 0.0:
        return {"l2_diff": diff, "cos": None, "angle_deg": None}
    cval = max(-1.0, min(1.0, float(np.dot(a, b) / (na * nb))))
    return {"l2_diff": diff, "cos": cval, "angle_deg": math.degrees(math.acos(cval))}


def main():
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    t0 = time.time()
    require(not OUT_DIR.exists(), f"Refusing to overwrite: {OUT_DIR}")

    # Load SA baseline arrays & templates
    arr_s1 = np.load(drv.STEP1_OUT / "exp3c_p2_step1_arrays.npz", allow_pickle=False)
    arr4b = np.load(drv.R4B / "exp3b_step4b_wp2_arrays.npz", allow_pickle=False)
    s1_v2_arr = np.load(drv.V21S1_OUT / "v21_stage1_wp2_14k_pairs_v2_arrays.npz", allow_pickle=False)
    p1_pre = json.loads(tb.PINNED_FILES["ph1_prereg"][0].read_bytes())
    p2_pre = json.loads((drv.PH2_OUT / "step2b_phase2_retrain_prereg.json").read_bytes())
    sst_base_sum = json.loads((SST_BASE / "v21_sst_crossfamily_summary.json").read_bytes())
    sst_base_frz = json.loads((SST_BASE / "v21_sst_crossfamily_frozen.json").read_bytes())

    Z = arr_s1["Z"].astype(np.float64)
    w0 = arr_s1["wp2_w"].astype(np.float64)
    A0 = arr4b["wp2_a100_J_obs_unw"].astype(np.float64)
    b0 = s1_v2_arr["bias_b_a100_obs80"].astype(np.float64)

    wp2_14k_dirs = {
        "a100": S1_V1_OUT / "jobs/wp2_14k_a100",
        "a075": TIER_B_OUT / "jobs/wp2_14k_a075",
        "a125": TIER_B_OUT / "jobs/wp2_14k_a125",
    }
    wp2_35k_dirs = {g: drv.STEP1_OUT / f"jobs/wp2_{g}" for g, _ in GEOMS_3}

    OUT_DIR.mkdir(parents=True, exist_ok=False)
    for d in (OUT_DIR / "_templates_14k", OUT_DIR / "_probes_14k", OUT_DIR / "_templates_3p5k"):
        d.mkdir()
    g14, g35 = {}, {}
    for gname, alpha in GEOMS_3:
        g14[gname] = ph1.build_14k_geom_and_sampler(OUT_DIR / "_templates_14k", OUT_DIR / "_probes_14k", gname, alpha)
        require(g14[gname]["tpl_hashes"] == p1_pre["template_hashes"][gname], f"14k tpl mismatch {gname}")
        g35[gname] = ph2.prepare_3p5k_geom(OUT_DIR / "_templates_3p5k", gname, alpha)
        require(g35[gname]["tpl_hashes"] == p2_pre["template_hashes"][gname], f"3.5k tpl mismatch {gname}")

    # Load verified WP2 baselines & clean samplers, and verify bit-exact reuse of SST references
    wp2_14k_refs, wp2_14k_f, wp2_14k_cdb, wp2_14k_fu, wp2_14k_fv = {}, {}, {}, {}, {}
    wp2_35k_refs, wp2_35k_f, wp2_35k_cdb, wp2_35k_obs, wp2_35k_fu, wp2_35k_fv, wp2_35k_bmin = {}, {}, {}, {}, {}, {}, {}
    sst_ref14, sst_ref35 = {}, {}

    for gname, alpha in GEOMS_3:
        Lx = (108.0 / 28.0) * alpha + 36.0 / 7.0
        a14 = accepted(wp2_14k_dirs[gname])
        c14 = Path(json.loads((wp2_14k_dirs[gname] / "accepted.json").read_bytes())["terminal"]["case"])
        o14_ref, fu14, fv14, _, _ = g14[gname]["sampler"](a14)
        s14_fn, _ = sst.build_clean_sampler(c14, alpha, Lx, e3.LY0)
        o14_chk, fu14_chk, _ = s14_fn(c14, float(a14.metadata()["result"]["U_bulk_crest"]))
        require(float(np.max(np.abs(o14_chk - o14_ref))) < 1e-13 and float(np.max(np.abs(fu14_chk - fu14))) < 1e-13,
                f"14k sampler mismatch on {gname}")
        wp2_14k_refs[gname] = a14; wp2_14k_f[gname] = float(a14.metadata()["result"]["f"])
        wp2_14k_cdb[gname] = float(a14.metadata()["result"]["CD_bottom"])
        wp2_14k_fu[gname] = fu14; wp2_14k_fv[gname] = fv14

        a35 = accepted(wp2_35k_dirs[gname])
        c35 = Path(json.loads((wp2_35k_dirs[gname] / "accepted.json").read_bytes())["terminal"]["case"])
        o35_ref, fu35, fv35, bf35, _ = g35[gname]["sampler"](a35)
        s35_fn, _ = sst.build_clean_sampler(c35, alpha, Lx, e3.LY0)
        o35_chk, fu35_chk, _ = s35_fn(c35, float(a35.metadata()["result"]["U_bulk_crest"]))
        require(float(np.max(np.abs(o35_chk - o35_ref))) < 1e-13 and float(np.max(np.abs(fu35_chk - fu35))) < 1e-13,
                f"3.5k sampler mismatch on {gname}")
        wp2_35k_refs[gname] = a35; wp2_35k_f[gname] = float(a35.metadata()["result"]["f"])
        wp2_35k_cdb[gname] = float(a35.metadata()["result"]["CD_bottom"])
        wp2_35k_obs[gname] = o35_ref; wp2_35k_fu[gname] = fu35; wp2_35k_fv[gname] = fv35; wp2_35k_bmin[gname] = float(bf35.min())

        # Reuse accepted SST 14k & 3.5k references with SHA-256 verification
        rec14 = json.loads((SST_BASE / f"jobs/ref14k_sst_{gname}/sst_accepted.json").read_bytes())
        d14 = Path(rec14["final_call_dir"])
        ub14 = float(json.loads((d14 / "single_eval.json").read_bytes())["U_bulk_crest"])
        o14_s, fu14_s, fv14_s = s14_fn(d14, ub14)
        require(drv.sha256_arr(o14_s) == rec14["obs80_sha256"], f"SST 14k obs80 SHA mismatch on {gname}")
        sst_ref14[gname] = {**rec14, "obs80": o14_s, "fullU": fu14_s, "fullV": fv14_s}

        rec35 = json.loads((SST_BASE / f"jobs/ref35k_sst_{gname}/sst_accepted.json").read_bytes())
        d35 = Path(rec35["final_call_dir"])
        ub35 = float(json.loads((d35 / "single_eval.json").read_bytes())["U_bulk_crest"])
        o35_s, fu35_s, fv35_s = s35_fn(d35, ub35)
        require(drv.sha256_arr(o35_s) == rec35["obs80_sha256"], f"SST 3.5k obs80 SHA mismatch on {gname}")
        sst_ref35[gname] = {**rec35, "obs80": o35_s, "fullU": fu35_s, "fullV": fv35_s}

    print("[REUSE & SAMPLER SELF-CHECK OK] All 6 SST reference fields SHA-256 verified.", flush=True)

    # Freeze preregistration JSON BEFORE launching any CFD run
    prereg = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "purpose": "Single-factor ablation under kOmegaSST reference: relax global norm cap from 0.60 to 2.00 (v2 Review C001)",
        "script_sha256": file_sha(__file__),
        "parent_sst_summary_sha256": file_sha(SST_BASE / "v21_sst_crossfamily_summary.json"),
        "held_fixed": {
            "reference_fields": "Reused exact accepted SST 14k & 3.5k fields from exp3c_v21_sst_crossfamily_20261229",
            "rounds": 3, "step_cap": drv.STEP_CAP, "lambda": drv.LAM_REG,
            "fd_step": drv.H_FD, "beta_min_safe": drv.BETA_MIN_SAFE,
            "comparison_threshold_abs_secant_loss_diff": COMP_THRESH,
        },
        "varied_factor": {"global_cap_old": drv.GLOBAL_CAP, "global_cap_new": GLOBAL_CAP_RELAX},
        "regimes": list(REGIMES),
        "eval_geometries": list(EVAL_GEOMS),
        "reporting_commitment": (
            "Report M, U, P trajectory norms, active constraints (mu_step, mu_global, beta_min), "
            "cos(c_U, c_P), ||c_U - c_P||, 3.5k (RawFF, IncFF, L_L) and 14k (FF_H, frms_H, L_H), "
            "signed p/tau forces, and comparison vs cap=0.60 transparently regardless of outcome."
        ),
    }
    pre_p = OUT_DIR / "v21_sst_relaxcap_prereg.json"
    with pre_p.open("x", encoding="utf-8") as fh:
        json.dump(prereg, fh, allow_nan=False, indent=2)
    print(f"[PREREG FROZEN PRE-CFD] {pre_p.name} (SHA256={file_sha(pre_p)[:16]})", flush=True)

    # ==================== STAGE 2: SA 3-Round Training (M, U, P) with GLOBAL_CAP_RELAX ====================
    z14_sst = sst_ref14["a100"]["obs80"]
    targets = {"M": sst_ref35["a100"]["obs80"], "U": z14_sst, "P": z14_sst - b0}

    arm_state = {}
    for reg in REGIMES:
        zt = targets[reg]
        r0 = wp2_35k_obs["a100"] - zt
        arm_state[reg] = {
            "active": True, "failed": False, "last_accepted_round": 0, "stop_status": "init_wp2",
            "z_target": zt, "c": np.zeros(3), "w": w0.copy(),
            "J": 0.5 * float(r0 @ r0), "last_mu_step": 0.0, "last_mu_global": 0.0,
            "obs": wp2_35k_obs["a100"].copy(), "ref": wp2_35k_refs["a100"], "f": wp2_35k_f["a100"],
            "beta_min": wp2_35k_bmin["a100"], "history": [],
        }

    for rnd in (1, 2, 3):
        active_regs = [r for r in REGIMES if arm_state[r]["active"] and not arm_state[r]["failed"]]
        if not active_regs:
            break
        fd_res = {}
        if rnd >= 2:
            print(f"\n=== Stage 2 Round {rnd}: FD Jacobians ({3*len(active_regs)} x 3.5k) ===", flush=True)
            with ThreadPoolExecutor(max_workers=9) as ex:
                fmap = {
                    ex.submit(
                        run_3p5k_sa, f"tr_r{rnd}_rc_{reg}_fd_d{k}",
                        w0 + Z @ (arm_state[reg]["c"] + drv.H_FD * np.eye(3)[k]),
                        g35["a100"], arm_state[reg]["f"], arm_state[reg]["ref"], tag=f"R{rnd}FD"
                    ): f"tr_r{rnd}_rc_{reg}_fd_d{k}"
                    for reg in active_regs for k in range(3)
                }
                for fut, jn in fmap.items():
                    try:
                        k, v = fut.result(); fd_res[k] = v
                    except Exception as exc:
                        print(f"  [ERROR FD] {jn}: {exc}", flush=True)
                        fd_res[jn] = {"failed": True, "error": repr(exc)}

        pending, rmeta = {}, {}
        for reg in active_regs:
            st = arm_state[reg]
            if rnd == 1:
                J_cur = A0
            else:
                if any(fd_res[f"tr_r{rnd}_rc_{reg}_fd_d{k}"].get("failed") for k in range(3)):
                    st["active"] = False; st["failed"] = True; st["stop_status"] = f"fd_failed_r{rnd}"; continue
                J_cur = np.column_stack([(fd_res[f"tr_r{rnd}_rc_{reg}_fd_d{k}"]["obs80"] - st["obs"]) / drv.H_FD for k in range(3)])
            r_cur = st["obs"] - st["z_target"]
            sol = solve_lm_two_balls(J_cur, r_cur, st["c"], drv.LAM_REG, drv.STEP_CAP, GLOBAL_CAP_RELAX)
            rmeta[reg] = {"J_mat": J_cur, "r_vec": r_cur, "bt_log": []}
            if float(np.linalg.norm(sol.dc)) < drv.CONV_DC_TOL or sol.predicted_decrease <= 0.0:
                st["active"] = False; st["stop_status"] = f"converged_r{rnd}"
            else:
                pending[reg] = {"sol": sol}

        for bt in range(drv.MAX_BACKTRACK + 1):
            if not pending:
                break
            print(f"\n=== Stage 2 Round {rnd}: Trial Steps bt={bt} ({len(pending)} x 3.5k) ===", flush=True)
            tr_res = {}
            with ThreadPoolExecutor(max_workers=len(pending)) as ex:
                fmap = {
                    ex.submit(
                        run_3p5k_sa, f"tr_r{rnd}_rc_{reg}_bt{bt}",
                        w0 + Z @ (arm_state[reg]["c"] + pinfo["sol"].dc),
                        g35["a100"], arm_state[reg]["f"], arm_state[reg]["ref"], tag=f"R{rnd}TR"
                    ): reg
                    for reg, pinfo in pending.items()
                }
                for fut, reg in fmap.items():
                    try:
                        _, v = fut.result(); tr_res[reg] = v
                    except Exception as exc:
                        print(f"  [ERROR TR] {reg}: {exc}", flush=True)
                        tr_res[reg] = {"failed": True, "error": repr(exc)}

            next_pending = {}
            for reg, pinfo in pending.items():
                st = arm_state[reg]; rm = rmeta[reg]; sol = pinfo["sol"]; jr = tr_res[reg]
                dc_norm = float(np.linalg.norm(sol.dc))
                if jr.get("failed"):
                    ok = False; J_try = float("inf"); bmin = 0.0; rms_e = float("inf")
                else:
                    c_try = st["c"] + sol.dc
                    e1 = jr["obs80"] - st["z_target"]
                    J_try = 0.5 * float(e1 @ e1) + 0.5 * drv.LAM_REG * float(c_try @ c_try)
                    bmin = jr["beta_min"]; rms_e = drv.rms(e1)
                    ok = (J_try < st["J"]) and (bmin > drv.BETA_MIN_SAFE)
                rm["bt_log"].append({
                    "bt": bt, "accepted": ok, "dc_norm": dc_norm,
                    "c_norm": float(np.linalg.norm(st["c"] + sol.dc)),
                    "mu_step": float(sol.mu_step), "mu_global": float(sol.mu_global),
                    "rms_train": None if not math.isfinite(rms_e) else rms_e, "beta_min": bmin,
                })
                if ok:
                    c_try = st["c"] + sol.dc
                    st["c"] = c_try; st["w"] = w0 + Z @ c_try; st["J"] = J_try
                    st["last_mu_step"] = float(sol.mu_step); st["last_mu_global"] = float(sol.mu_global)
                    st["obs"] = jr["obs80"]; st["ref"] = jr["ref"]; st["f"] = float(jr["final"]["f"])
                    st["beta_min"] = bmin; st["last_accepted_round"] = rnd
                    st["stop_status"] = "reached_max_rounds_r3" if rnd == 3 else f"accepted_r{rnd}_bt{bt}"
                    st["history"].append({
                        "round": rnd, "bt": bt, "c": c_try.tolist(), "c_norm": float(np.linalg.norm(c_try)),
                        "dc_norm": dc_norm, "mu_step": float(sol.mu_step), "mu_global": float(sol.mu_global),
                        "rms_train": rms_e, "beta_min": bmin, "bt_log": rm["bt_log"],
                    })
                else:
                    new_r = 0.5 * dc_norm
                    if bt < drv.MAX_BACKTRACK and new_r >= drv.CONV_DC_TOL:
                        sol_bt = solve_lm_two_balls(rm["J_mat"], rm["r_vec"], st["c"], drv.LAM_REG, new_r, GLOBAL_CAP_RELAX)
                        if float(np.linalg.norm(sol_bt.dc)) >= drv.CONV_DC_TOL and sol_bt.predicted_decrease > 0.0:
                            next_pending[reg] = {"sol": sol_bt}; continue
                    st["active"] = False; st["stop_status"] = f"backtrack_exhausted_r{rnd}"
                    st["history"].append({"round": rnd, "rejected": True, "bt_log": rm["bt_log"]})
            pending = next_pending

    # Freeze trained models & gates BEFORE held-out evaluations
    gates_map = {}
    frozen_doc = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "prereg_sha256": file_sha(pre_p), "arms": {}}
    for reg in REGIMES:
        st = arm_state[reg]
        rms_tr = drv.rms(st["obs"] - st["z_target"])
        gate = drv.evaluate_deploy_gate(
            c_norm=float(np.linalg.norm(st["c"])), mu_global=float(st["last_mu_global"]),
            rms_train=rms_tr, beta_min_train=float(st["beta_min"]), wp2_beta_min_train=wp2_35k_bmin["a100"],
        )
        gate["relaxed_global_cap_inactive"] = (float(np.linalg.norm(st["c"])) < GLOBAL_CAP_RELAX - 1e-6 and float(st["last_mu_global"]) == 0.0)
        gates_map[reg] = gate
        frozen_doc["arms"][reg] = {
            "last_accepted_round": st["last_accepted_round"], "stop_status": st["stop_status"],
            "c_s3": st["c"].tolist(), "c_norm": float(np.linalg.norm(st["c"])),
            "last_mu_step": st["last_mu_step"], "last_mu_global": st["last_mu_global"],
            "w": st["w"].tolist(), "rms_train": rms_tr, "beta_min": st["beta_min"],
            "history": st["history"], "gate": gate,
        }
    frz_p = OUT_DIR / "v21_sst_relaxcap_frozen.json"
    with frz_p.open("x", encoding="utf-8") as fh:
        json.dump(frozen_doc, fh, allow_nan=False, indent=2)
    print(f"\n[MODELS & GATES FROZEN] {frz_p.name} (SHA256={file_sha(frz_p)[:16]})", flush=True)

    # ==================== STAGE 3: Post-Freeze Held-Out Evaluations (3.5k + 14k for M, U, P) ====================
    print("\n=== Stage 3A: Post-Freeze 3.5k Held-Out Evals (M, U, P; 6 parallel) ===", flush=True)
    ev35_res = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        fmap = {
            ex.submit(run_3p5k_sa, f"ev35_rc_{reg}_{g}", arm_state[reg]["w"], g35[g], wp2_35k_f[g], wp2_35k_refs[g], tag="EV35"): f"{reg}_{g}"
            for reg in REGIMES for g in EVAL_GEOMS if not arm_state[reg]["failed"]
        }
        for fut, key in fmap.items():
            try:
                _, v = fut.result(); ev35_res[key] = v
            except Exception as exc:
                print(f"  [ERROR EV35] {key}: {exc}", flush=True); ev35_res[key] = {"failed": True, "error": repr(exc)}

    print("\n=== Stage 3B: Post-Freeze 14k Held-Out Evals (M, U, P; 6 parallel) ===", flush=True)
    ev14_res = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        fmap = {
            ex.submit(
                tb.run_14k_p0_job, OUT_DIR, f"ev14_rc_{reg}_{g}", arm_state[reg]["w"], g14[g], wp2_14k_f[g], wp2_14k_refs[g],
                tol_c=tb.TOL_C, bal_c=tb.BAL_C, tol_s=tb.TOL_P, bal_s=tb.BAL_P, max_it_c=18, max_it_s=20, tag="EV14"
            ): f"{reg}_{g}"
            for reg in REGIMES for g in EVAL_GEOMS if not arm_state[reg]["failed"]
        }
        for fut, key in fmap.items():
            try:
                _, v = fut.result(); v["job_dir"] = OUT_DIR / "jobs" / f"ev14_rc_{key}"; ev14_res[key] = v
            except Exception as exc:
                print(f"  [ERROR EV14] {key}: {exc}", flush=True); ev14_res[key] = {"failed": True, "error": repr(exc)}

    # ==================== STAGE 4: Pressure/Shear Decomposition & Full Metrics ====================
    ps_sa = {}
    for g in EVAL_GEOMS:
        ps_sa[("W35", g)] = fdec.decompose_job(wp2_35k_dirs[g])
        ps_sa[("W14", g)] = fdec.decompose_job(wp2_14k_dirs[g])
        for reg in REGIMES:
            if f"{reg}_{g}" in ev35_res and not ev35_res[f"{reg}_{g}"].get("failed"):
                ps_sa[(f"{reg}35", g)] = fdec.decompose_job(ev35_res[f"{reg}_{g}"]["job_dir"])
            if f"{reg}_{g}" in ev14_res and not ev14_res[f"{reg}_{g}"].get("failed"):
                ps_sa[(f"{reg}14", g)] = fdec.decompose_job(ev14_res[f"{reg}_{g}"]["job_dir"])

    wf75, wf125 = g14["a075"]["wf"], g14["a125"]["wf"]
    r0_75, r0_125 = sst_ref14["a075"], sst_ref14["a125"]
    c0_75, c0_125 = float(r0_75["final"]["CD_bottom"]), float(r0_125["final"]["CD_bottom"])
    T_R0 = 2.0 * (c0_125 - c0_75)
    Tp_R0 = 2.0 * (r0_125["ps"]["CD_b_p"] - r0_75["ps"]["CD_b_p"])
    Tt_R0 = 2.0 * (r0_125["ps"]["CD_b_tau"] - r0_75["ps"]["CD_b_tau"])

    def raw_ff_ep(u75, v75, u125, v125):
        f75 = float(tb.ff_metrics(u75, v75, wf75, r0_75["fullU"], r0_75["fullV"])["fullUV_comb"])
        f125 = float(tb.ff_metrics(u125, v125, wf125, r0_125["fullU"], r0_125["fullV"])["fullUV_comb"])
        return 0.5 * (f75 + f125), f75, f125

    def inc_ff_ep(u75, v75, u125, v125):
        f75 = float(tb.ff_metrics(u75 - wp2_35k_fu["a075"], v75 - wp2_35k_fv["a075"], wf75,
                                  r0_75["fullU"] - wp2_14k_fu["a075"], r0_75["fullV"] - wp2_14k_fv["a075"])["fullUV_comb"])
        f125 = float(tb.ff_metrics(u125 - wp2_35k_fu["a125"], v125 - wp2_35k_fv["a125"], wf125,
                                   r0_125["fullU"] - wp2_14k_fu["a125"], r0_125["fullV"] - wp2_14k_fv["a125"])["fullUV_comb"])
        return 0.5 * (f75 + f125), f75, f125

    def pack_eval(tag, c75, c125, u75, v75, u125, v125, is_coarse, ff_base, frms_base):
        T = 2.0 * (c125 - c75)
        ff, ff75, ff125 = raw_ff_ep(u75, v75, u125, v125)
        frms = math.hypot(c75 - c0_75, c125 - c0_125) / math.sqrt(2.0)
        p75, p125 = ps_sa[(tag, "a075")], ps_sa[(tag, "a125")]
        Tp = 2.0 * (p125["CD_b_p"] - p75["CD_b_p"])
        Tt = 2.0 * (p125["CD_b_tau"] - p75["CD_b_tau"])
        d = {
            "CD_b_075": c75, "CD_b_125": c125, "CD_b_p_075": p75["CD_b_p"], "CD_b_tau_075": p75["CD_b_tau"],
            "CD_b_p_125": p125["CD_b_p"], "CD_b_tau_125": p125["CD_b_tau"],
            "T": T, "T_p": Tp, "T_tau": Tt,
            "signed_R0": T - T_R0, "L_R0": abs(T - T_R0),
            "4q_p_R0": Tp - Tp_R0, "4q_tau_R0": Tt - Tt_R0,
            "FF": ff, "FF_075": ff75, "FF_125": ff125, "FF_ratio": ff / ff_base,
            "frms": frms, "frms_ratio": frms / frms_base,
        }
        if is_coarse:
            inc, inc75, inc125 = inc_ff_ep(u75, v75, u125, v125)
            d.update({"IncFF": inc, "IncFF_075": inc75, "IncFF_125": inc125})
        return d

    ff_W35, _, _ = raw_ff_ep(wp2_35k_fu["a075"], wp2_35k_fv["a075"], wp2_35k_fu["a125"], wp2_35k_fv["a125"])
    frms_W35 = math.hypot(wp2_35k_cdb["a075"] - c0_75, wp2_35k_cdb["a125"] - c0_125) / math.sqrt(2.0)
    ff_W14, _, _ = raw_ff_ep(wp2_14k_fu["a075"], wp2_14k_fv["a075"], wp2_14k_fu["a125"], wp2_14k_fv["a125"])
    frms_W14 = math.hypot(wp2_14k_cdb["a075"] - c0_75, wp2_14k_cdb["a125"] - c0_125) / math.sqrt(2.0)

    ev_out = {
        "W35": pack_eval("W35", wp2_35k_cdb["a075"], wp2_35k_cdb["a125"], wp2_35k_fu["a075"], wp2_35k_fv["a075"], wp2_35k_fu["a125"], wp2_35k_fv["a125"], True, ff_W35, frms_W35),
        "W14": pack_eval("W14", wp2_14k_cdb["a075"], wp2_14k_cdb["a125"], wp2_14k_fu["a075"], wp2_14k_fv["a075"], wp2_14k_fu["a125"], wp2_14k_fv["a125"], False, ff_W14, frms_W14),
    }
    for reg in REGIMES:
        j75, j125 = ev35_res.get(f"{reg}_a075", {}), ev35_res.get(f"{reg}_a125", {})
        if not j75.get("failed") and not j125.get("failed") and j75 and j125:
            ev_out[f"{reg}35"] = pack_eval(f"{reg}35", j75["final"]["CD_bottom"], j125["final"]["CD_bottom"],
                                           j75["fullU"], j75["fullV"], j125["fullU"], j125["fullV"], True, ff_W35, frms_W35)
        else:
            ev_out[f"{reg}35"] = {"failed": True}

        k75, k125 = ev14_res.get(f"{reg}_a075", {}), ev14_res.get(f"{reg}_a125", {})
        if not k75.get("failed") and not k125.get("failed") and k75 and k125:
            _, u75_14, v75_14, _, _ = g14["a075"]["sampler"](accepted(k75["job_dir"]))
            _, u125_14, v125_14, _, _ = g14["a125"]["sampler"](accepted(k125["job_dir"]))
            ev_out[f"{reg}14"] = pack_eval(f"{reg}14", k75["final"]["CD_bottom"], k125["final"]["CD_bottom"],
                                           u75_14, v75_14, u125_14, v125_14, False, ff_W14, frms_W14)
        else:
            ev_out[f"{reg}14"] = {"failed": True}

    # Parameter geometry comparisons (within relaxed-cap & vs cap=0.60)
    c_rc = {r: arm_state[r]["c"] for r in REGIMES}
    c_60 = {r: np.array(sst_base_frz["arms"][r]["c_s3"], dtype=float) for r in REGIMES}
    param_geom = {
        "rc_U_vs_P": vec_pair_stats(c_rc["U"], c_rc["P"]),
        "rc_U_vs_M": vec_pair_stats(c_rc["U"], c_rc["M"]),
        "rc_P_vs_M": vec_pair_stats(c_rc["P"], c_rc["M"]),
        "cap60_U_vs_P": vec_pair_stats(c_60["U"], c_60["P"]),
        "U_rc_vs_cap60": vec_pair_stats(c_rc["U"], c_60["U"]),
        "P_rc_vs_cap60": vec_pair_stats(c_rc["P"], c_60["P"]),
    }

    summary = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.time() - t0, 2),
        "prereg_sha256": file_sha(pre_p), "frozen_sha256": file_sha(frz_p),
        "global_cap_new": GLOBAL_CAP_RELAX, "step_cap": drv.STEP_CAP,
        "sst_14k_ref": sst_base_sum["sst_14k_ref"],
        "param_geometry": param_geom,
        "gates": gates_map,
        "evals": ev_out,
        "cap60_reference_evals": {k: sst_base_sum["evals"].get(k) for k in ("W14", "U14", "P14", "U35", "P35", "M35")},
    }
    sum_p = OUT_DIR / "v21_sst_relaxcap_summary.json"
    with sum_p.open("x", encoding="utf-8") as fh:
        json.dump(summary, fh, allow_nan=False, indent=2)

    # Auto-copy into v3_repro_bundle
    if BUNDLE_DIR.is_dir():
        for fp in (pre_p, frz_p, sum_p):
            shutil.copy2(fp, BUNDLE_DIR / fp.name)

    print("\n================ PH29 v2.1 SST RELAXED-CAP ABLATION (GLOBAL_CAP=2.00 vs 0.60) ================")
    print(f"0) Elapsed = {summary['elapsed_s']:.1f}s | global_cap = {GLOBAL_CAP_RELAX:.2f}, step_cap = {drv.STEP_CAP:.2f}")
    print("\n1) Training Convergence, Parameter Norms & Gates:")
    for reg in REGIMES:
        st = arm_state[reg]; g = gates_map[reg]; m = g["metrics"]
        code = f"{int(g.get('G1_global_cap_ok', 0))}{int(g.get('G2_rms_train_ok', 0))}{int(g.get('G3_beta_stability_ok', 0))}"
        print(
            f"   {reg}: rnd={st['last_accepted_round']} ({st['stop_status']:22s}) | ||c||={m['c_norm']:.5f} "
            f"| mu_s={st['last_mu_step']:.4e} mu_g={st['last_mu_global']:.4e} | rms/sig={m['rms_train_over_sigma_y']:.2f} "
            f"| b/bW={m.get('beta_min_ratio_vs_WP2', float('nan')):.4f} | G123(0.60)={code} | c={np.round(st['c'], 5)}"
        )
    print("\n2) Parameter Separation (U vs P vs M):")
    for k, v in param_geom.items():
        print(f"   {k:16s} | ||dc||={v['l2_diff']:.5f} | cos={v['cos']:.6f} | angle={v['angle_deg']:.3f} deg")
    print("\n3) Coarse 3.5k Outcomes vs SST 14k Truth:")
    for arm in ("W35", "M35", "U35", "P35"):
        e = ev_out.get(arm, {})
        if e.get("failed") or not e:
            print(f"   {arm:4s} | FAILED")
        else:
            psh = e["4q_p_R0"] / e["signed_R0"] * 100.0 if abs(e["signed_R0"]) > 1e-9 else float("nan")
            print(f"   {arm:4s} | L_L={e['L_R0']:.6f} (signed={e['signed_R0']:+.6f}, p_sh={psh:+6.1f}%) | RawFF={e['FF']:.5f} ({e['FF_ratio']:.3f}x W) | IncFF={e['IncFF']:.5f} ({e['IncFF']/ev_out['W35']['IncFF']:.3f}x W)")
    print("\n4) Frozen Fine 14k Outcomes vs SST 14k Truth (Relaxed Cap=2.00 vs Old Cap=0.60):")
    for arm in ("W14", "M14", "U14", "P14"):
        e = ev_out.get(arm, {})
        if e.get("failed") or not e:
            print(f"   {arm:4s} | FAILED")
        else:
            psh = e["4q_p_R0"] / e["signed_R0"] * 100.0 if abs(e["signed_R0"]) > 1e-9 else float("nan")
            red = (1.0 - e["L_R0"] / ev_out["W14"]["L_R0"]) * 100.0
            print(f"   {arm:4s} | L_H={e['L_R0']:.6f} (red={red:+6.2f}%, p_sh={psh:+6.1f}%) | FF_H={e['FF']:.5f} ({e['FF_ratio']:.3f}x W) | frms_H={e['frms_ratio']:.3f}x W")
    if not ev_out["U14"].get("failed") and not ev_out["P14"].get("failed"):
        du_p = ev_out["U14"]["L_R0"] - ev_out["P14"]["L_R0"]
        print(f"   --> [RelaxCap 2.00] 14k L_H(U)-L_H(P) = {du_p:+.6f} (thresh=1e-4) | FF_H(U)/FF_H(P) = {ev_out['U14']['FF']/ev_out['P14']['FF']:.4f}x | IncFF(U)/IncFF(P) = {ev_out['U35']['IncFF']/ev_out['P35']['IncFF']:.4f}x")
        print(f"   --> [Old Cap 0.60 ] 14k L_H(U)-L_H(P) = {sst_base_sum['evals']['U14']['L_R0'] - sst_base_sum['evals']['P14']['L_R0']:+.6f} | L_H(U)={sst_base_sum['evals']['U14']['L_R0']:.6f}, L_H(P)={sst_base_sum['evals']['P14']['L_R0']:.6f}")
    print(f"=== SST RELAXED-CAP ABLATION COMPLETE | summary SHA256={file_sha(sum_p)[:16]} ===")


if __name__ == "__main__":
    main()
