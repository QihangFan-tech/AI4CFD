"""PH29 v2.1 Timestamped Supplement: Evaluable Primary Endpoints for in_s3 & out_s3.

Follows Round-2 Review Section 7 strictly:
  - Leaves original 6-seed prereg, summary (SHA 9189c3e1724674df), and failed ref35k_*_a075 dirs UNTOUCHED.
  - Freezes a timestamped addendum JSON BEFORE launching any CFD run.
  - Reuses verified accepted ref14k_{in_s3,out_s3}_{a100,a075,a125} and ref35k_{in_s3,out_s3}_a100
    from the original 6-seed run, plus verified cold-start WP2_14k / WP2_3.5k baselines.
  - Runs identical a100_only 3-round training (M, U, P), G1/G2/G3 gates, post-freeze 3.5k evals (M, U, P),
    post-freeze 14k evals (U, P — 8 jobs in 1 parallel wave), and zero-CFD pressure/shear decomposition.
  - Explicitly marks coarse-a075-reference-dependent fields (B_3, E_LL, D_star, D_X - D_star) as None
    ('coarse_a075_unconverged') rather than substituting stalled iterations.
"""
import argparse, json, math, signal, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

PROJECT = Path("/cfd/ph29_project")
SCRIPTS = PROJECT / "scripts"
P0_DIR = PROJECT / "PH29_3C1_14k_P0_terminal_fields"
for p in (str(P0_DIR), str(SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ph29_audit_utils_v6 as v6
import ph29_exp3c_p2_step2b_phase1_ref14k as ph1
import ph29_exp3c_p2_step2b_phase2_retrain as ph2
import ph29_exp3c_v21_stage2_paired_bias_2x2_resume as drv
import ph29_exp3c_v21_14k_frozen_eval as tb
import ph29_force_pressure_shear_decomp as fdec
from lm_two_balls import solve_lm_two_balls
from ph29_terminal_fields import accept, accepted, file_sha, require

ORIG_OUT = PROJECT / "cases/exp3c_v21_6seed_multiref_a100_20261228"
SUPP_OUT = PROJECT / "cases/exp3c_v21_6seed_s3_supplement_20261228"
S1_V1_OUT = PROJECT / "cases/exp3c_v21_stage1_wp2_14k_pairs_20261226"
TIER_B_OUT = PROJECT / "cases/exp3c_v21_14k_frozen_eval_B_20261227"

ORIG_SUM_PFX = "9189c3e1724674df"
GEOMS_3 = (("a100", 1.00), ("a075", 0.75), ("a125", 1.25))
EVAL_GEOMS = ("a075", "a125")
SEEDS_S3 = (("in_s3", "in_S3"), ("out_s3", "out_of_S3"))
REGIMES = ("M", "U", "P")


def run_3p5k_supp(job_name, w_vec, ginfo, f_init, parent_ref, *, tag="S3_35"):
    t0 = time.time()
    job_dir = SUPP_OUT / "jobs" / job_name
    require(not job_dir.exists(), f"Refusing to overwrite existing job dir: {job_dir}")
    w_list = [float(x) for x in w_vec]
    v6.assert_not_official_test(job_name, ginfo["alpha"], ginfo["Lx"], drv.LY0)

    def secant_stage(stage_name, f_start, tol, bal, cur_parent, max_it):
        hist = []
        f_cur = float(f_start)
        f_prev, e_prev = None, None
        ref = None
        for idx in range(1, max_it + 1):
            ref = drv.call_3p5k(job_dir, ginfo=ginfo, stage=stage_name, index=idx,
                                w=w_list, f=f_cur, tol=tol, parent=cur_parent)
            rec = ref.metadata()
            res = rec["result"]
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
        raise RuntimeError(f"[{job_name}] {stage_name} did not reach bal={bal} in {max_it} iters")

    ref_c, hc = secant_stage("coarse", f_init, drv.TOL_C, drv.BAL_C, parent_ref, max_it=12)
    ref_s, hs = secant_stage("strict", hc[-1]["f"], drv.TOL_P, drv.BAL_P, ref_c, max_it=15)
    tok = accept(ref_s, target=drv.U_B_TARGET, bal_tol=drv.BAL_P)
    acc = accepted(job_dir)
    fin = hs[-1]
    obs, fu, fv, bf, _ = ginfo["sampler"](acc)
    print(
        f"[{tag}:P0:OK] {job_name:34s} | nc={len(hc)} ns={len(hs)} T={fin['time']:>5s} "
        f"relU={fin['relU']:+.2e} bmin={bf.min():.4f} CD_b={fin['CD_bottom']:.8f} t={time.time()-t0:.1f}s",
        flush=True,
    )
    return job_name, {
        "job_name": job_name, "job_dir": job_dir, "accepted_token": tok, "ref": acc,
        "n_calls": len(hc) + len(hs), "final": fin, "obs80": obs, "fullU": fu, "fullV": fv,
        "beta_min": float(bf.min()), "obs80_sha256": drv.sha256_arr(obs),
    }


def run_14k_supp(job_name, w_vec, ginfo, f_init, parent_ref, *, tag="S3_14"):
    jn, jr = tb.run_14k_p0_job(
        SUPP_OUT, job_name, w_vec, ginfo, f_init, parent_ref,
        tol_c=tb.TOL_C, bal_c=tb.BAL_C, tol_s=tb.TOL_P, bal_s=tb.BAL_P,
        max_it_c=15, max_it_s=18, tag=tag,
    )
    jr["job_dir"] = SUPP_OUT / "jobs" / job_name
    jr["n_calls"] = jr["n_coarse"] + jr["n_strict"]
    return jn, jr


def main():
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers-14k", type=int, default=8)
    ap.add_argument("--workers-35k", type=int, default=12)
    args = ap.parse_args()
    w14_par, w35_par = max(1, int(args.workers_14k)), max(1, int(args.workers_35k))
    t0 = time.time()

    require(not SUPP_OUT.exists(), f"Refusing to overwrite existing dir: {SUPP_OUT}")
    orig_pre_p = ORIG_OUT / "v21_6seed_multiref_prereg.json"
    orig_sum_p = ORIG_OUT / "v21_6seed_multiref_summary.json"
    require(orig_pre_p.is_file() and orig_sum_p.is_file(), "Missing original 6-seed prereg/summary")
    require(file_sha(orig_sum_p).startswith(ORIG_SUM_PFX), f"Original summary SHA mismatch: {file_sha(orig_sum_p)}")

    orig_pre = json.loads(orig_pre_p.read_bytes())
    orig_sum = json.loads(orig_sum_p.read_bytes())
    arr_s1 = np.load(drv.STEP1_OUT / "exp3c_p2_step1_arrays.npz", allow_pickle=False)
    arr4b = np.load(drv.R4B / "exp3b_step4b_wp2_arrays.npz", allow_pickle=False)
    jac6_sum = json.loads((drv.JAC6_OUT / "exp3c_p2_step2b_a050_relax_jac6_summary.json").read_bytes())
    p1_pre = json.loads(tb.PINNED_FILES["ph1_prereg"][0].read_bytes())
    p2_pre = json.loads((drv.PH2_OUT / "step2b_phase2_retrain_prereg.json").read_bytes())
    s1_v2_arr = np.load(drv.V21S1_OUT / "v21_stage1_wp2_14k_pairs_v2_arrays.npz", allow_pickle=False)

    Z = arr_s1["Z"].astype(np.float64)
    w0 = arr_s1["wp2_w"].astype(np.float64)
    A0 = arr4b["wp2_a100_J_obs_unw"].astype(np.float64)
    g0 = np.asarray(jac6_sum["g_wide_3B"], dtype=np.float64)
    U0, _, _ = np.linalg.svd(A0, full_matrices=False)
    h1 = A0 @ np.linalg.solve(A0.T @ A0 + drv.LAM_REG * np.eye(3), g0)
    b0 = s1_v2_arr["bias_b_a100_obs80"].astype(np.float64)

    # Verify cold-start WP2_14k & WP2_3.5k baselines
    wp2_14k_dirs = {
        "a100": S1_V1_OUT / "jobs/wp2_14k_a100",
        "a075": TIER_B_OUT / "jobs/wp2_14k_a075",
        "a125": TIER_B_OUT / "jobs/wp2_14k_a125",
    }
    wp2_14k_refs, wp2_14k_f, wp2_14k_cdb = {}, {}, {}
    for g, jd in wp2_14k_dirs.items():
        acc = accepted(jd)
        require(acc.token() == orig_pre["reused_cold_wp2_14k_tokens"][g], f"WP2_14k {g} token mismatch")
        wp2_14k_refs[g] = acc
        wp2_14k_f[g] = float(acc.metadata()["result"]["f"])
        wp2_14k_cdb[g] = float(acc.metadata()["result"]["CD_bottom"])

    SUPP_OUT.mkdir(parents=True, exist_ok=False)
    tpl14_root = SUPP_OUT / "_templates_14k"; probe14_root = SUPP_OUT / "_probes_14k"; tpl35_root = SUPP_OUT / "_templates_3p5k"
    for d in (tpl14_root, probe14_root, tpl35_root):
        d.mkdir()
    g14, g35 = {}, {}
    for gname, alpha in GEOMS_3:
        g14[gname] = ph1.build_14k_geom_and_sampler(tpl14_root, probe14_root, gname, alpha)
        require(g14[gname]["tpl_hashes"] == p1_pre["template_hashes"][gname], f"14k tpl mismatch on {gname}")
        g35[gname] = ph2.prepare_3p5k_geom(tpl35_root, gname, alpha)
        require(g35[gname]["tpl_hashes"] == p2_pre["template_hashes"][gname], f"3.5k tpl mismatch on {gname}")

    wp2_35k_refs, wp2_35k_f, wp2_35k_obs, wp2_35k_fu, wp2_35k_fv, wp2_35k_cdb, wp2_35k_bmin = {}, {}, {}, {}, {}, {}, {}
    wp2_14k_fu, wp2_14k_fv = {}, {}
    for gname, _ in GEOMS_3:
        ref35 = accepted(drv.STEP1_OUT / f"jobs/wp2_{gname}")
        require(ref35.token() == p2_pre["reused_wp2_tokens"][gname], f"WP2_3.5k token mismatch on {gname}")
        o35, fu35, fv35, bf35, _ = g35[gname]["sampler"](ref35)
        wp2_35k_refs[gname] = ref35; wp2_35k_f[gname] = float(ref35.metadata()["result"]["f"])
        wp2_35k_obs[gname] = o35; wp2_35k_fu[gname] = fu35; wp2_35k_fv[gname] = fv35
        wp2_35k_cdb[gname] = float(ref35.metadata()["result"]["CD_bottom"]); wp2_35k_bmin[gname] = float(bf35.min())
        _, fu14, fv14, _, _ = g14[gname]["sampler"](wp2_14k_refs[gname])
        wp2_14k_fu[gname] = fu14; wp2_14k_fv[gname] = fv14

    T_W35 = 2.0 * (wp2_35k_cdb["a125"] - wp2_35k_cdb["a075"])
    T_W14 = 2.0 * (wp2_14k_cdb["a125"] - wp2_14k_cdb["a075"])

    # Load & verify already-accepted ref14k_{in_s3,out_s3}_* and ref35k_{in_s3,out_s3}_a100 from ORIG_OUT
    seeds_w, ref14_data, ref35_a100_data = {}, {}, {}
    reused_ref_tokens = {}
    for sn, grp in SEEDS_S3:
        w_star = np.asarray(orig_pre["seeds"][sn]["w_star"], dtype=np.float64)
        require(orig_pre["seeds"][sn]["group"] == grp, f"Group mismatch on {sn}")
        seeds_w[sn] = w_star
        # Verify ref35k_{sn}_a075 genuinely failed (remains untouched)
        require(not (ORIG_OUT / f"jobs/ref35k_{sn}_a075/accepted.json").is_file(), f"Unexpected accepted ref35k_{sn}_a075")
        for gname, _ in GEOMS_3:
            jd14 = ORIG_OUT / f"jobs/ref14k_{sn}_{gname}"
            acc14 = accepted(jd14)
            require(np.allclose(acc14.metadata()["plan"]["w"], w_star, rtol=0.0, atol=1e-13), f"w_star mismatch {jd14.name}")
            o14, fu14, fv14, _, _ = g14[gname]["sampler"](acc14)
            ref14_data[(sn, gname)] = {
                "job_dir": jd14, "token": acc14.token(), "obs80": o14, "fullU": fu14, "fullV": fv14,
                "CD_bottom": float(acc14.metadata()["result"]["CD_bottom"]),
            }
            reused_ref_tokens[f"ref14k_{sn}_{gname}"] = acc14.token()
        jd35 = ORIG_OUT / f"jobs/ref35k_{sn}_a100"
        acc35 = accepted(jd35)
        require(np.allclose(acc35.metadata()["plan"]["w"], w_star, rtol=0.0, atol=1e-13), f"w_star mismatch {jd35.name}")
        o35, _, _, _, _ = g35["a100"]["sampler"](acc35)
        ref35_a100_data[sn] = {"job_dir": jd35, "token": acc35.token(), "obs80": o35}
        reused_ref_tokens[f"ref35k_{sn}_a100"] = acc35.token()

    # Freeze timestamped addendum BEFORE any CFD computation
    addendum = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "purpose": "Timestamped supplemental analysis for evaluable 14k & 3.5k endpoints of in_s3 and out_s3 (Round-2 Review §7)",
        "script_sha256": file_sha(__file__),
        "original_prereg_sha256": file_sha(orig_pre_p),
        "original_summary_sha256": file_sha(orig_sum_p),
        "original_4seed_status_preserved": "Original 4-complete-seed dual-grid analysis remains untouched; this addendum adds evaluable endpoints for both in_s3 and out_s3 under identical center-only protocol.",
        "seeds_included": [sn for sn, _ in SEEDS_S3],
        "missing_coarse_ref_endpoints_preserved": ["ref35k_in_s3_a075", "ref35k_out_s3_a075"],
        "evaluable_endpoints": [
            "14k W, U, P secant error L_H, force RMS, FF, and pressure/shear error vs each seed's own 14k R0",
            "3.5k U, P, M secant & FF vs 14k R0, frozen-weight D_X = T_H - T_L (pressure & shear split), T_H(U)-T_H(P) 3-part identity, and S_{X,3} = T_L(w_X) - T_L(w_M)",
            "a100 pairing diagnostics & G1/G2/G3 training-side gates",
        ],
        "marked_missing_coarse_a075_unconverged": [
            "B_3, E_LL, D_star, D_star_p, D_star_tau, D_X - D_star, and R1-dependent held-out velocity cross-terms",
        ],
        "reused_ref_tokens": reused_ref_tokens,
    }
    add_path = SUPP_OUT / "v21_6seed_s3_supplement_addendum.json"
    with add_path.open("x", encoding="utf-8") as fh:
        json.dump(addendum, fh, allow_nan=False, indent=2)
    print(f"[S3 ADDENDUM FROZEN PRE-CFD] {add_path.name} (SHA256={file_sha(add_path)[:16]})", flush=True)

    all_jobs_35k, all_jobs_14k = {}, {}

    def run_35k_batch(tasks, label, tag):
        if not tasks:
            return {}
        print(f"\n=== {label} ({len(tasks)} x 3.5k jobs, up to {w35_par} parallel) ===", flush=True)
        out = {}
        with ThreadPoolExecutor(max_workers=min(w35_par, len(tasks))) as ex:
            fmap = {ex.submit(run_3p5k_supp, *t, tag=tag): t[0] for t in tasks}
            for fut, jn in fmap.items():
                try:
                    k, v = fut.result(); out[k] = v
                except Exception as exc:
                    print(f"  [ERROR 3.5k] {jn}: {exc}", flush=True)
                    out[jn] = {"failed": True, "error": repr(exc)}
        all_jobs_35k.update(out)
        return out

    def run_14k_batch(tasks, label, tag):
        if not tasks:
            return {}
        print(f"\n=== {label} ({len(tasks)} x 14k jobs, up to {w14_par} parallel) ===", flush=True)
        out = {}
        with ThreadPoolExecutor(max_workers=min(w14_par, len(tasks))) as ex:
            fmap = {ex.submit(run_14k_supp, *t, tag=tag): t[0] for t in tasks}
            for fut, jn in fmap.items():
                try:
                    k, v = fut.result(); out[k] = v
                except Exception as exc:
                    print(f"  [ERROR 14k] {jn}: {exc}", flush=True)
                    out[jn] = {"failed": True, "error": repr(exc)}
        all_jobs_14k.update(out)
        return out

    # ==================== 1) 3-ROUND TRAINING (M, U, P) FOR in_s3 & out_s3 ====================
    arm_state = {}
    for sn, _ in SEEDS_S3:
        z14 = ref14_data[(sn, "a100")]["obs80"]
        z35 = ref35_a100_data[sn]["obs80"]
        for reg, zt in (("M", z35), ("U", z14), ("P", z14 - b0)):
            r0 = wp2_35k_obs["a100"] - zt
            arm_state[(sn, reg)] = {
                "active": True, "failed": False, "last_accepted_round": 0, "stop_status": "init_wp2",
                "z_target": zt, "c": np.zeros(3), "w": w0.copy(),
                "J": 0.5 * float(r0 @ r0), "J_data": 0.5 * float(r0 @ r0), "J_reg": 0.0,
                "last_mu_step": 0.0, "last_mu_global": 0.0,
                "obs": wp2_35k_obs["a100"].copy(), "ref": wp2_35k_refs["a100"], "f": wp2_35k_f["a100"],
                "beta_min": wp2_35k_bmin["a100"], "history": [],
            }

    for rnd in (1, 2, 3):
        active_keys = [k for k in arm_state if arm_state[k]["active"] and not arm_state[k]["failed"]]
        if not active_keys:
            break
        fd_res = {}
        if rnd >= 2:
            fd_tasks = [
                (f"tr_r{rnd}_{sn}_{reg}_fd_d{k}", w0 + Z @ (arm_state[(sn, reg)]["c"] + drv.H_FD * np.eye(3)[k]),
                 g35["a100"], arm_state[(sn, reg)]["f"], arm_state[(sn, reg)]["ref"])
                for (sn, reg) in active_keys for k in range(3)
            ]
            fd_res = run_35k_batch(fd_tasks, f"Stage 1 Round {rnd}: FD Jacobians (a100)", f"S3R{rnd}FD")

        pending, rmeta = {}, {}
        for sn, reg in active_keys:
            st = arm_state[(sn, reg)]
            if rnd == 1:
                J_cur = A0
            else:
                if any(fd_res[f"tr_r{rnd}_{sn}_{reg}_fd_d{k}"].get("failed") for k in range(3)):
                    st["active"] = False; st["failed"] = True; st["stop_status"] = f"fd_failed_r{rnd}"; continue
                J_cur = np.column_stack([(fd_res[f"tr_r{rnd}_{sn}_{reg}_fd_d{k}"]["obs80"] - st["obs"]) / drv.H_FD for k in range(3)])
            r_cur = st["obs"] - st["z_target"]
            sol = solve_lm_two_balls(J_cur, r_cur, st["c"], drv.LAM_REG, drv.STEP_CAP, drv.GLOBAL_CAP)
            rmeta[(sn, reg)] = {"J_mat": J_cur, "r_vec": r_cur, "bt_log": []}
            if float(np.linalg.norm(sol.dc)) < drv.CONV_DC_TOL or sol.predicted_decrease <= 0.0:
                st["active"] = False; st["stop_status"] = f"converged_r{rnd}"
            else:
                pending[(sn, reg)] = {"sol": sol, "radius": drv.STEP_CAP}

        for bt in range(drv.MAX_BACKTRACK + 1):
            if not pending:
                break
            tr_tasks = [
                (f"tr_r{rnd}_{sn}_{reg}_bt{bt}", w0 + Z @ (arm_state[(sn, reg)]["c"] + pinfo["sol"].dc),
                 g35["a100"], arm_state[(sn, reg)]["f"], arm_state[(sn, reg)]["ref"])
                for (sn, reg), pinfo in pending.items()
            ]
            tr_res = run_35k_batch(tr_tasks, f"Stage 1 Round {rnd}: Trial Steps (bt={bt})", f"S3R{rnd}TR")

            next_pending = {}
            for key, pinfo in pending.items():
                sn, reg = key; st = arm_state[key]; rm = rmeta[key]; sol = pinfo["sol"]
                jr = tr_res[f"tr_r{rnd}_{sn}_{reg}_bt{bt}"]
                if jr.get("failed"):
                    ok = False; J_try = float("inf"); rho_r = float("-inf"); bmin = 0.0; rms_e = float("inf")
                else:
                    c_try = st["c"] + sol.dc
                    e1 = jr["obs80"] - st["z_target"]
                    J_data = 0.5 * float(e1 @ e1); J_reg = 0.5 * drv.LAM_REG * float(c_try @ c_try); J_try = J_data + J_reg
                    bmin = jr["beta_min"]; rms_e = drv.rms(e1)
                    ok = (J_try < st["J"]) and (bmin > drv.BETA_MIN_SAFE)
                    rho_r = (st["J"] - J_try) / sol.predicted_decrease
                rm["bt_log"].append({
                    "bt": bt, "accepted": ok, "dc_norm": float(np.linalg.norm(sol.dc)),
                    "c_try_norm": float(np.linalg.norm(st["c"] + sol.dc)),
                    "mu_step": float(sol.mu_step), "mu_global": float(sol.mu_global),
                    "J_cur": st["J"], "J_try": None if not math.isfinite(J_try) else J_try,
                    "rho": None if not math.isfinite(rho_r) else rho_r,
                    "rms_train": None if not math.isfinite(rms_e) else rms_e, "beta_min": bmin,
                })
                if ok:
                    c_try = st["c"] + sol.dc
                    st["c"] = c_try; st["w"] = w0 + Z @ c_try
                    st["J"] = J_try; st["J_data"] = J_data; st["J_reg"] = J_reg
                    st["last_mu_step"] = float(sol.mu_step); st["last_mu_global"] = float(sol.mu_global)
                    st["obs"] = jr["obs80"]; st["ref"] = jr["ref"]; st["f"] = float(jr["final"]["f"])
                    st["beta_min"] = bmin; st["last_accepted_round"] = rnd
                    st["stop_status"] = "reached_max_rounds_r3" if rnd == 3 else f"accepted_r{rnd}_bt{bt}"
                    st["history"].append({"round": rnd, "status": f"accepted_bt{bt}", "c": c_try.tolist(), "c_norm": float(np.linalg.norm(c_try)), "J": J_try, "rms_train": rms_e, "beta_min": bmin, "backtrack_log": rm["bt_log"]})
                else:
                    new_r = 0.5 * float(np.linalg.norm(sol.dc))
                    if bt < drv.MAX_BACKTRACK and new_r >= drv.CONV_DC_TOL:
                        sol_bt = solve_lm_two_balls(rm["J_mat"], rm["r_vec"], st["c"], drv.LAM_REG, new_r, drv.GLOBAL_CAP)
                        if float(np.linalg.norm(sol_bt.dc)) >= drv.CONV_DC_TOL and sol_bt.predicted_decrease > 0.0:
                            next_pending[key] = {"sol": sol_bt, "radius": new_r}; continue
                    st["active"] = False; st["stop_status"] = f"backtrack_exhausted_r{rnd}"
                    st["history"].append({"round": rnd, "status": st["stop_status"], "c": st["c"].tolist(), "backtrack_log": rm["bt_log"]})
            pending = next_pending

    # Freeze trained models & evaluate training-side gates BEFORE held-out evals
    gates_map = {}
    frozen_doc = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "addendum_sha256": file_sha(add_path), "arms": {}}
    for sn, _ in SEEDS_S3:
        for reg in REGIMES:
            st = arm_state[(sn, reg)]
            rms_tr = drv.rms(st["obs"] - st["z_target"])
            gate = drv.evaluate_deploy_gate(
                c_norm=float(np.linalg.norm(st["c"])), mu_global=float(st["last_mu_global"]),
                rms_train=rms_tr, beta_min_train=float(st["beta_min"]), wp2_beta_min_train=wp2_35k_bmin["a100"],
            )
            gates_map[(sn, reg)] = gate
            frozen_doc["arms"][f"{sn}_{reg}"] = {
                "seed": sn, "regime": reg, "failed": st["failed"],
                "last_accepted_round": st["last_accepted_round"], "stop_status": st["stop_status"],
                "c_s3": st["c"].tolist(), "w": st["w"].tolist(),
                "J_final": st["J"], "rms_train": rms_tr, "beta_min_train": st["beta_min"], "gate": gate,
            }
    frozen_path = SUPP_OUT / "v21_6seed_s3_supplement_frozen.json"
    with frozen_path.open("x", encoding="utf-8") as fh:
        json.dump(frozen_doc, fh, allow_nan=False, indent=2)
    print(f"\n[S3 MODELS & GATES FROZEN] {frozen_path.name} (SHA256={file_sha(frozen_path)[:16]})", flush=True)

    # ==================== 2) POST-FREEZE HELD-OUT EVALS (3.5k: M, U, P | 14k: U, P) ====================
    ev35_tasks = [
        (f"ev35_{sn}_{reg}_{g}", arm_state[(sn, reg)]["w"], g35[g], wp2_35k_f[g], wp2_35k_refs[g])
        for sn, _ in SEEDS_S3 for reg in REGIMES for g in EVAL_GEOMS if not arm_state[(sn, reg)]["failed"]
    ]
    ev35_res = run_35k_batch(ev35_tasks, "Stage 2A: Post-Freeze 3.5k Held-Out Evals (M, U, P)", "S3EV35")

    ev14_tasks = [
        (f"ev14_{sn}_{reg}_{g}", arm_state[(sn, reg)]["w"], g14[g], wp2_14k_f[g], wp2_14k_refs[g])
        for sn, _ in SEEDS_S3 for reg in ("U", "P") for g in EVAL_GEOMS if not arm_state[(sn, reg)]["failed"]
    ]
    ev14_res = run_14k_batch(ev14_tasks, "Stage 2B: Post-Freeze 14k Held-Out Evals (U & P, 1 parallel wave)", "S3EV14")

    # ==================== 3) ZERO-CFD PRESSURE VS SHEAR DECOMPOSITION ====================
    print("\n=== Stage 3: Zero-CFD Pressure vs Shear Decomposition ===", flush=True)
    ps_targets = {}
    for sn, _ in SEEDS_S3:
        for g in EVAL_GEOMS:
            ps_targets[(f"{sn}_R0", g)] = ref14_data[(sn, g)]["job_dir"]
            for reg in REGIMES:
                k35 = f"ev35_{sn}_{reg}_{g}"
                if k35 in ev35_res and not ev35_res[k35].get("failed"):
                    ps_targets[(f"{sn}_{reg}35", g)] = ev35_res[k35]["job_dir"]
            for reg in ("U", "P"):
                k14 = f"ev14_{sn}_{reg}_{g}"
                if k14 in ev14_res and not ev14_res[k14].get("failed"):
                    ps_targets[(f"{sn}_{reg}14", g)] = ev14_res[k14]["job_dir"]

    ps_out = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        fmap = {ex.submit(fdec.decompose_job, jd): k for k, jd in ps_targets.items()}
        for fut, k in fmap.items():
            ps_out[k] = fut.result()
    max_ps_err = max(max(v["match_err_bot"], v["match_err_top"]) for v in ps_out.values())
    print(f"  Pressure/Shear verification across {len(ps_out)} endpoints: max |err| = {max_ps_err:.3e}", flush=True)

    # ==================== 4) COMPILE METRICS & COMBINED 6-SEED PRIMARY ENDPOINT SUMMARY ====================
    def ff_avg(fu75, fv75, fu125, fv125, r75u, r75v, r125u, r125v):
        f75 = tb.ff_metrics(fu75, fv75, g14["a075"]["wf"], r75u, r75v)["fullUV_comb"]
        f125 = tb.ff_metrics(fu125, fv125, g14["a125"]["wf"], r125u, r125v)["fullUV_comb"]
        return 0.5 * (f75 + f125)

    def pair_T_ps(tag):
        d75, d125 = ps_out[(tag, "a075")], ps_out[(tag, "a125")]
        return (2.0 * (d125["CD_b_tot"] - d75["CD_b_tot"]),
                2.0 * (d125["CD_b_p"] - d75["CD_b_p"]),
                2.0 * (d125["CD_b_tau"] - d75["CD_b_tau"]))

    supp_reports = {}
    for sn, grp in SEEDS_S3:
        r0_75, r0_125 = ref14_data[(sn, "a075")], ref14_data[(sn, "a125")]
        c0_75, c0_125 = r0_75["CD_bottom"], r0_125["CD_bottom"]
        T_R0 = 2.0 * (c0_125 - c0_75)

        d_y = ref14_data[(sn, "a100")]["obs80"] - ref35_a100_data[sn]["obs80"]
        eps_P = d_y - b0
        proj_P = U0 @ (U0.T @ eps_P)
        pair_diag = {
            "cos_b0_dy": drv.cos(b0, d_y), "rms_dy": drv.rms(d_y), "rms_eps_P": drv.rms(eps_P),
            "frac_reduced": 1.0 - drv.rms(eps_P) / drv.rms(d_y),
            "eps_P_over_sigma": drv.rms(eps_P) / drv.SIGMA_Y,
            "proj_frac_eps_P": float(np.linalg.norm(proj_P) / np.linalg.norm(eps_P)),
            "h1_dot_eps_U": float(h1 @ d_y), "h1_dot_eps_P": float(h1 @ eps_P),
        }

        ff_W35 = ff_avg(wp2_35k_fu["a075"], wp2_35k_fv["a075"], wp2_35k_fu["a125"], wp2_35k_fv["a125"],
                        r0_75["fullU"], r0_75["fullV"], r0_125["fullU"], r0_125["fullV"])
        ff_W14 = ff_avg(wp2_14k_fu["a075"], wp2_14k_fv["a075"], wp2_14k_fu["a125"], wp2_14k_fv["a125"],
                        r0_75["fullU"], r0_75["fullV"], r0_125["fullU"], r0_125["fullV"])
        frms_W35 = math.hypot(wp2_35k_cdb["a075"] - c0_75, wp2_35k_cdb["a125"] - c0_125) / math.sqrt(2.0)
        frms_W14 = math.hypot(wp2_14k_cdb["a075"] - c0_75, wp2_14k_cdb["a125"] - c0_125) / math.sqrt(2.0)

        ev_sum = {
            "W35": {"T": T_W35, "L_R0": abs(T_W35 - T_R0), "FF": ff_W35, "FF_ratio": 1.0, "frms": frms_W35, "frms_ratio": 1.0},
            "W14": {"T": T_W14, "L_R0": abs(T_W14 - T_R0), "FF": ff_W14, "FF_ratio": 1.0, "frms": frms_W14, "frms_ratio": 1.0},
        }
        _, Tp0, Tt0 = pair_T_ps(f"{sn}_R0")
        for reg in REGIMES:
            j75, j125 = ev35_res.get(f"ev35_{sn}_{reg}_a075", {}), ev35_res.get(f"ev35_{sn}_{reg}_a125", {})
            if j75.get("failed") or j125.get("failed") or not j75 or not j125:
                ev_sum[f"{reg}35"] = {"failed": True}
            else:
                c75, c125 = j75["final"]["CD_bottom"], j125["final"]["CD_bottom"]
                T = 2.0 * (c125 - c75)
                ff = ff_avg(j75["fullU"], j75["fullV"], j125["fullU"], j125["fullV"], r0_75["fullU"], r0_75["fullV"], r0_125["fullU"], r0_125["fullV"])
                frms = math.hypot(c75 - c0_75, c125 - c0_125) / math.sqrt(2.0)
                _, Tp, Tt = pair_T_ps(f"{sn}_{reg}35")
                ev_sum[f"{reg}35"] = {
                    "T": T, "signed_R0": T - T_R0, "L_R0": abs(T - T_R0), "signed_R1": None, "L_R1": None,
                    "FF": ff, "FF_ratio": ff / ff_W35, "frms": frms, "frms_ratio": frms / frms_W35,
                    "4q_p_R0": Tp - Tp0, "4q_tau_R0": Tt - Tt0,
                }
        for reg in ("U", "P"):
            j75, j125 = ev14_res.get(f"ev14_{sn}_{reg}_a075", {}), ev14_res.get(f"ev14_{sn}_{reg}_a125", {})
            if j75.get("failed") or j125.get("failed") or not j75 or not j125:
                ev_sum[f"{reg}14"] = {"failed": True}
            else:
                c75, c125 = j75["final"]["CD_bottom"], j125["final"]["CD_bottom"]
                T = 2.0 * (c125 - c75)
                ff = ff_avg(j75["fullU"], j75["fullV"], j125["fullU"], j125["fullV"], r0_75["fullU"], r0_75["fullV"], r0_125["fullU"], r0_125["fullV"])
                frms = math.hypot(c75 - c0_75, c125 - c0_125) / math.sqrt(2.0)
                _, Tp, Tt = pair_T_ps(f"{sn}_{reg}14")
                ev_sum[f"{reg}14"] = {
                    "T": T, "signed_R0": T - T_R0, "L_R0": abs(T - T_R0),
                    "FF": ff, "FF_ratio": ff / ff_W14, "frms": frms, "frms_ratio": frms / frms_W14,
                    "4q_p_R0": Tp - Tp0, "4q_tau_R0": Tt - Tt0,
                }

        # Evaluable shifts & explicitly null missing R1-dependent quantities
        decomp = {}
        T_M = None if ev_sum["M35"].get("failed") else ev_sum["M35"]["T"]
        for reg in ("U", "P"):
            ok35 = not ev_sum[f"{reg}35"].get("failed")
            ok14 = not ev_sum[f"{reg}14"].get("failed")
            S3 = (ev_sum[f"{reg}35"]["T"] - T_M) if (ok35 and T_M is not None) else None
            DX = (ev_sum[f"{reg}14"]["T"] - ev_sum[f"{reg}35"]["T"]) if (ok35 and ok14) else None
            if ok35 and ok14:
                _, Tp35, Tt35 = pair_T_ps(f"{sn}_{reg}35")
                _, Tp14, Tt14 = pair_T_ps(f"{sn}_{reg}14")
                Dp, Dt = Tp14 - Tp35, Tt14 - Tt35
            else:
                Dp, Dt = None, None
            decomp[reg] = {
                "B_3": None, "D_star": None, "D_X_minus_D_star": None, "missing_reason": "coarse_a075_unconverged",
                "S_3": S3, "D_X": DX, "D_p": Dp, "D_tau": Dt,
                "err_35k": None if not ok35 else ev_sum[f"{reg}35"]["signed_R0"],
                "err_14k": None if not ok14 else ev_sum[f"{reg}14"]["signed_R0"],
            }

        supp_reports[sn] = {
            "group": grp, "coarse_ref_status": "a075_unconverged_at_T30000",
            "T_R0": T_R0, "T_R1": None, "D_star": None, "D_star_p": None, "D_star_tau": None,
            "pairing_diag": pair_diag, "gates": {reg: gates_map[(sn, reg)] for reg in REGIMES},
            "evals": ev_sum, "decomp": decomp,
        }

    npz_store = {"Z": Z, "w0": w0, "b0": b0, "h1": h1}
    for sn, _ in SEEDS_S3:
        npz_store[f"{sn}_w_star"] = seeds_w[sn]
        for reg in REGIMES:
            npz_store[f"{sn}_{reg}_c"] = arm_state[(sn, reg)]["c"]
            npz_store[f"{sn}_{reg}_w"] = arm_state[(sn, reg)]["w"]
    npz_path = SUPP_OUT / "v21_6seed_s3_supplement_arrays.npz"
    np.savez_compressed(npz_path, **npz_store)

    ok14 = [v for v in all_jobs_14k.values() if not v.get("failed")]
    ok35 = [v for v in all_jobs_35k.values() if not v.get("failed")]
    ledger = {
        "n_14k_ok": len(ok14), "n_14k_fail": len(all_jobs_14k) - len(ok14), "n_14k_evals": sum(v["n_calls"] for v in ok14),
        "n_35k_ok": len(ok35), "n_35k_fail": len(all_jobs_35k) - len(ok35), "n_35k_evals": sum(v["n_calls"] for v in ok35),
        "max_flux_14k": max((v["final"]["flux_rel_err"] for v in ok14), default=0.0),
        "max_flux_35k": max((v["final"]["flux_rel_err"] for v in ok35), default=0.0),
        "max_ps_match_err": max_ps_err, "elapsed_s": round(time.time() - t0, 2),
    }
    summary = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "addendum_sha256": file_sha(add_path), "frozen_sha256": file_sha(frozen_path), "arrays_sha256": file_sha(npz_path),
        "ledger": ledger, "seeds": supp_reports,
    }
    sum_path = SUPP_OUT / "v21_6seed_s3_supplement_summary.json"
    with sum_path.open("x", encoding="utf-8") as fh:
        json.dump(summary, fh, allow_nan=False, indent=2)

    print("\n================ PH29 v2.1 S3 SUPPLEMENT + COMBINED 6-SEED REPORT (a100_only) ================")
    print(f"1) Supplement Ledger: 14k={ledger['n_14k_ok']} ok/{ledger['n_14k_fail']} fail ({ledger['n_14k_evals']} EVALs) | 3.5k={ledger['n_35k_ok']} ok/{ledger['n_35k_fail']} fail ({ledger['n_35k_evals']} EVALs) | max_ps_err={max_ps_err:.2e} | t={ledger['elapsed_s']:.1f}s")

    combined = {}
    for sn in ("in_s1", "in_s2", "in_s3", "out_s1", "out_s2", "out_s3"):
        combined[sn] = orig_sum["seeds"][sn] if sn in orig_sum["seeds"] else supp_reports[sn]

    print("\n2) Combined 6 Preregistered Seeds — Gates & 3.5k Illusion Check:")
    print(f"   {'Seed':6s} {'Group':9s} {'DualGrid':8s} | {'U:G123':>6s} {'P:G123':>6s} {'P:||c||':>7s} | {'L_W35':>8s} {'L_U35':>8s} {'L_P35':>8s} | {'U/W FF':>7s} {'P/W FF':>7s} | {'U p_sh':>7s}")
    for sn, sr in combined.items():
        dg = "full" if sn in orig_sum["seeds"] else "14k-only"
        gU, gP = sr["gates"]["U"], sr["gates"]["P"]
        fU = f"{int(gU['G1_global_cap_ok'])}{int(gU['G2_rms_train_ok'])}{int(gU['G3_beta_stability_ok'])}"
        fP = f"{int(gP['G1_global_cap_ok'])}{int(gP['G2_rms_train_ok'])}{int(gP['G3_beta_stability_ok'])}"
        ev = sr["evals"]; u35, p35 = ev["U35"], ev["P35"]
        ups = (u35["4q_p_R0"] / u35["signed_R0"] * 100.0) if (not u35.get("failed") and abs(u35["signed_R0"]) > 1e-8) else float("nan")
        print(f"   {sn:6s} {sr['group']:9s} {dg:8s} | {fU:>6s} {fP:>6s} {gP['metrics']['c_norm']:7.4f} | {ev['W35']['L_R0']:8.5f} {u35.get('L_R0', float('nan')):8.5f} {p35.get('L_R0', float('nan')):8.5f} | {u35.get('FF_ratio', float('nan')):7.4f} {p35.get('FF_ratio', float('nan')):7.4f} | {ups:+6.1f}%")

    print("\n3) Combined 6 Preregistered Seeds — 14k Frozen-Weight Primary Endpoint (vs each seed's 14k R0):")
    print(f"   {'Seed':6s} {'Group':9s} | {'L_W14':>8s} {'L_U14':>8s} {'L_P14':>8s} | {'U-P gain':>9s} {'P vs U%':>8s} | {'U14/W FF':>8s} {'P14/W FF':>8s} | {'U14 frms':>8s} {'P14 frms':>8s}")
    for sn, sr in combined.items():
        ev = sr["evals"]; u14, p14 = ev["U14"], ev["P14"]
        if u14.get("failed") or p14.get("failed"):
            print(f"   {sn:6s} {sr['group']:9s} | {ev['W14']['L_R0']:8.5f}   FAILED")
        else:
            gain = u14["L_R0"] - p14["L_R0"]
            red = (1.0 - p14["L_R0"] / u14["L_R0"]) * 100.0
            print(f"   {sn:6s} {sr['group']:9s} | {ev['W14']['L_R0']:8.5f} {u14['L_R0']:8.5f} {p14['L_R0']:8.5f} | {gain:+9.5f} {red:7.2f}% | {u14['FF_ratio']:8.4f} {p14['FF_ratio']:8.4f} | {u14['frms_ratio']:8.4f} {p14['frms_ratio']:8.4f}")

    print("\n4) S3 Directional Shift (h1^T eps vs S_3) & Evaluable Frozen-Weight D_p / D_tau:")
    print(f"   {'Seed':6s} | {'h1^T eU':>9s} {'S_U,3':>9s} | {'h1^T eP':>9s} {'S_P,3':>9s} | {'DP_p':>9s} {'DP_tau':>9s} | {'DU_p':>9s} {'DU_tau':>9s}")
    for sn, _ in SEEDS_S3:
        sr = supp_reports[sn]; pd = sr["pairing_diag"]; dc = sr["decomp"]
        def fmt(v): return "      N/A" if v is None else f"{v:+9.5f}"
        print(f"   {sn:6s} | {pd['h1_dot_eps_U']:+9.5f} {fmt(dc['U']['S_3'])} | {pd['h1_dot_eps_P']:+9.5f} {fmt(dc['P']['S_3'])} | {fmt(dc['P']['D_p'])} {fmt(dc['P']['D_tau'])} | {fmt(dc['U']['D_p'])} {fmt(dc['U']['D_tau'])}")

    print(f"\n=== S3 SUPPLEMENT COMPLETE | summary SHA256={file_sha(sum_path)[:16]} | arrays SHA256={file_sha(npz_path)[:16]} ===")


if __name__ == "__main__":
    main()
