"""PH29 v2.1 Pre-Specified Cross-Closure-Family Stress Test (kOmegaSST 14k Reference).

Directly addresses Review C001 (§10 Recommendation #3):
  - Freezes timestamped preregistration JSON BEFORE launching any CFD run.
  - Generates standard kOmegaSST 14k reference fields on the exact same 14k meshes (a100, a075, a125),
    exact same crest bulk speed U_b = 0.028 (tol=1e-11, bal=1e-8), exact same 80 probes and wall-force integral.
  - Also attempts optional 3.5k kOmegaSST solves (non-blocking diagnostic) to measure cross-family
    grid discrepancy d_y_sst vs SA baseline b0.
  - Trains SA closures U and P (plus M if 3.5k SST a100 converges) in S_3 under identical 3-round
    two-ball LM budget, freezes weights & G1/G2/G3 gates, and evaluates on 3.5k and 14k (a075, a125).
  - Computes RawFF, IncFF (incremental velocity score), L_L, L_H, endpoint signed p/tau forces,
    and reports outcomes transparently whether pairing succeeds or reveals a structural-mismatch boundary.
"""
import argparse, json, math, os, re, shutil, signal, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

PROJECT = Path("/cfd/ph29_project")
for p in (str(PROJECT / "PH29_3C1_14k_P0_terminal_fields"), str(PROJECT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import ph29_exp3a_identifiability as e3
import ph29_audit_utils_v6 as v6
import ph29_exp3c_1_14k_migration as mig
import ph29_exp3c_p2_step2b_phase1_ref14k as ph1
import ph29_exp3c_p2_step2b_phase2_retrain as ph2
import ph29_exp3c_v21_stage2_paired_bias_2x2_resume as drv
import ph29_exp3c_v21_14k_frozen_eval as tb
import ph29_force_pressure_shear_decomp as fdec
from lm_two_balls import solve_lm_two_balls
from ph29_terminal_fields import accept, accepted, file_sha, require

SST_OUT = PROJECT / "cases/exp3c_v21_sst_crossfamily_20261229"
S1_V1_OUT = PROJECT / "cases/exp3c_v21_stage1_wp2_14k_pairs_20261226"
TIER_B_OUT = PROJECT / "cases/exp3c_v21_14k_frozen_eval_B_20261227"
GEOMS_3 = (("a100", 1.00), ("a075", 0.75), ("a125", 1.25))
EVAL_GEOMS = ("a075", "a125")

K_FIELD_TXT = """FoamFile
{
    version     2.0;
    format      ascii;
    class       volScalarField;
    location    "0";
    object      k;
}
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 3e-6;
boundaryField
{
    inlet       { type cyclic; }
    outlet      { type cyclic; }
    front       { type symmetry; }
    back        { type symmetry; }
    bottomWall  { type kLowReWallFunction; value uniform 1e-10; }
    topWall     { type kLowReWallFunction; value uniform 1e-10; }
}
"""

OMEGA_FIELD_TXT = """FoamFile
{
    version     2.0;
    format      ascii;
    class       volScalarField;
    location    "0";
    object      omega;
}
dimensions      [0 0 -1 0 0 0 0];
internalField   uniform 0.05;
boundaryField
{
    inlet       { type cyclic; }
    outlet      { type cyclic; }
    front       { type symmetry; }
    back        { type symmetry; }
    bottomWall  { type omegaWallFunction; value uniform 1.0; }
    topWall     { type omegaWallFunction; value uniform 1.0; }
}
"""

FORCES_DICT_TXT = """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      forces_psDict;
}
forces_bot
{
    type            forces;
    libs            (forces);
    writeControl    writeTime;
    patches         (bottomWall);
    rho             rhoInf;
    rhoInf          1.0;
    CofR            (0 0 0);
}
forces_top
{
    type            forces;
    libs            (forces);
    writeControl    writeTime;
    patches         (topWall);
    rho             rhoInf;
    rhoInf          1.0;
    CofR            (0 0 0);
}
"""


def sst_single_eval(case_dir: Path, alpha: float, Lx: float, Ly: float, f_val: float, tol: float):
    import openmdao.api as om
    from mphys import Multipoint
    from mphys.scenarios import ScenarioAerodynamic
    from dafoam.mphys import DAFoamBuilder

    os.chdir(case_dir)
    opt = {
        "designSurfaces": ["bottomWall"], "solverName": "DASimpleFoam",
        "primalMinResTol": float(tol), "primalMinResTolDiff": 1e5, "printDAOptions": False,
        "primalBC": {"useWallFunction": False, "transport:nu": e3.NU},
        "fvSource": {"pGrad": {"type": "uniformPressureGradient", "value": float(f_val), "direction": [1.0, 0.0, 0.0]}},
        "function": {
            "CD_bottom": {"type": "force", "source": "patchToFace", "patches": ["bottomWall"], "directionMode": "fixedDirection", "direction": [1.0, 0.0, 0.0], "scale": e3.CD_SCALE},
            "CD_top": {"type": "force", "source": "patchToFace", "patches": ["topWall"], "directionMode": "fixedDirection", "direction": [1.0, 0.0, 0.0], "scale": e3.CD_SCALE},
            "Ux_vol": {"type": "variableVolSum", "source": "allCells", "varName": "U", "varType": "vector", "index": 0, "isSquare": 0, "divByTotalVol": 0, "scale": 1.0},
        },
        "normalizeStates": {"U": e3.U_B_TARGET, "p": e3.U_B_TARGET**2 / 2.0, "phi": 1.0, "k": 3.0e-6, "omega": 0.05},
    }
    builder = DAFoamBuilder(options=opt, mesh_options=None, scenario="aerodynamic")

    class Top(Multipoint):
        def setup(self):
            builder.initialize(self.comm)
            self.mphys_add_scenario("scenario1", ScenarioAerodynamic(aero_builder=builder))

    prob = om.Problem()
    prob.model = Top()
    prob.setup(mode="rev")
    prob.run_model()
    names = [k for k, _ in prob.model.list_outputs(out_stream=None)]
    pick = lambda s: float(np.ravel(prob.get_val([k for k in names if k.endswith(s)][0]))[0])
    cdb, cdt, ux = pick(".CD_bottom"), pick(".CD_top"), pick(".Ux_vol")
    q_vol = ux / Lx
    ub = q_vol / ((Ly - e3.H_HILL) * e3.LZ)
    flx = v6.check_flux_closure(case_dir, rel_tol=1e-10, require_pos_time=True)
    td = mig.latest_time_dir(case_dir)
    q_flx = flx.get("Q_inlet", flx.get("Q_in", flx.get("Q_mean", flx.get("flux_in"))))
    q_u_rel = (abs(q_vol - float(q_flx)) / abs(float(q_flx))) if q_flx not in (None, 0, 0.0) else None
    out = {
        "Q_from_U_rel": q_u_rel,
        "alpha": alpha, "Lx": Lx, "Ly": Ly, "f": float(f_val), "tol": float(tol),
        "time": td.name, "CD_bottom": cdb, "CD_top": cdt, "Ux_vol": ux,
        "Q_flow": q_vol, "U_bulk_crest": ub, **flx,
    }
    (case_dir / "single_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def build_clean_sampler(base_call_dir: Path, alpha: float, Lx: float, Ly: float):
    from scipy.spatial import Delaunay

    work = base_call_dir
    if not (work / "0/C").exists():
        r = subprocess.run(
            ["postProcess", "-func", "writeCellCentres", "-time", "0", "-case", str(work)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        require(r.returncode == 0 and (work / "0/C").exists(), f"writeCellCentres failed on {work}")
    C = mig.parse_of_vec(work / "0/C")
    cx, cy = C[:, 0], C[:, 1]
    xp, yp = np.r_[cx - Lx, cx, cx + Lx], np.tile(cy, 3)
    idx_mod = np.tile(np.arange(len(cx)), 3)
    keep = (xp >= -0.5) & (xp <= Lx + 0.5)
    tri = Delaunay(np.c_[xp[keep], yp[keep]])
    src_idx = idx_mod[keep]

    def precomp(qx, qy):
        q = np.c_[qx, qy]
        simp = tri.find_simplex(q)
        require(bool(np.all(simp >= 0)), "Query outside mesh hull")
        T = tri.transform[simp, :2]
        r = q - tri.transform[simp, 2]
        b = np.einsum("ijk,ik->ij", T, r)
        w = np.c_[b, 1.0 - b.sum(axis=1)]
        return src_idx[tri.simplices[simp]], w

    xs_o = np.array([0.10, 0.25, 0.50, 0.75]) * Lx
    et_o = np.linspace(0.05, 0.90, 10)
    ho = e3.hill_alpha(xs_o, alpha, Lx)
    qo_i, qo_w = precomp(np.tile(xs_o, len(et_o)), (ho[None, :] + np.outer(et_o, Ly - ho)).ravel())

    xs_f = np.linspace(0.1, Lx - 0.1, 89)
    et_f = np.linspace(0.03, 0.97, 41)
    hf = e3.hill_alpha(xs_f, alpha, Lx)
    qf_i, qf_w = precomp(np.tile(xs_f, len(et_f)), (hf[None, :] + np.outer(et_f, Ly - hf)).ravel())
    wf = np.tile(Ly - hf, len(et_f))
    wf /= wf.sum()

    def sample_dir(cdir: Path, ub: float):
        U = mig.parse_of_vec(mig.latest_time_dir(cdir) / "U")
        require(len(U) == len(C), f"Cell count mismatch in {cdir}")
        uo = np.sum(qo_w * U[qo_i, 0], axis=1) / ub
        vo = np.sum(qo_w * U[qo_i, 1], axis=1) / ub
        uf = np.sum(qf_w * U[qf_i, 0], axis=1) / ub
        vf = np.sum(qf_w * U[qf_i, 1], axis=1) / ub
        return np.r_[uo, vo], uf, vf

    return sample_dir, wf


def decompose_sst_forces(call_dir: Path, cd_b_ref: float, cd_t_ref: float):
    import tempfile
    tname = mig.latest_time_dir(call_dir).name
    with tempfile.TemporaryDirectory(prefix="ph29_sst_fdec_") as tmp:
        wdir = Path(tmp) / "case"
        shutil.copytree(call_dir / "constant", wdir / "constant")
        shutil.copytree(call_dir / "system", wdir / "system")
        shutil.copytree(call_dir / tname, wdir / tname)
        (wdir / "system/forcesDict").write_text(fdec.FORCES_DICT_TPL, encoding="utf-8")

        r = subprocess.run(
            ["simpleFoam", "-postProcess", "-case", str(wdir), "-time", tname, "-dict", "system/forcesDict"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
        )
        require(r.returncode == 0, f"forces postProcess failed on {call_dir}: {r.stdout[-400:]}")

        def read_patch(fname):
            pbase = wdir / "postProcessing" / fname
            cands = sorted(pbase.rglob("force*.dat")) if pbase.is_dir() else []
            require(len(cands) >= 1, f"No force*.dat under {pbase} | tail={r.stdout[-400:]}")
            tot, px, vx = fdec.parse_force_dat(cands[-1])
            return tot * e3.CD_SCALE, px * e3.CD_SCALE, vx * e3.CD_SCALE

        b_tot, bp, bt = read_patch("botForces")
        t_tot, tp, tt = read_patch("topForces")

    eb = abs(b_tot - cd_b_ref)
    et = abs(t_tot - cd_t_ref)
    return {
        "CD_b_p": bp, "CD_b_tau": bt, "CD_b_tot": b_tot,
        "CD_t_p": tp, "CD_t_tau": tt, "CD_t_tot": t_tot,
        "match_err_bot": eb, "match_err_top": et,
    }


def prep_sst_call_dir(dest: Path, src_call_dir: Path, warm_parent: Path = None):
    dest.mkdir(parents=True, exist_ok=False)
    shutil.copytree(src_call_dir / "constant", dest / "constant")
    shutil.copytree(src_call_dir / "system", dest / "system")
    (dest / "0").mkdir()

    tp = (dest / "constant/turbulenceProperties").read_text()
    require("SpalartAllmaras" in tp, f"Expected SA in {src_call_dir}")
    (dest / "constant/turbulenceProperties").write_text(tp.replace("SpalartAllmaras", "kOmegaSST"))

    cd = (dest / "system/controlDict").read_text()
    cd = re.sub(r"(endTime\s+)\d+\s*;", r"\g<1>50000;", cd)
    cd = re.sub(r"(writeInterval\s+)\d+\s*;", r"\g<1>50000;", cd)
    (dest / "system/controlDict").write_text(cd)

    if warm_parent is None:
        # Strict cold start (zero SA field leakage)
        for fn, init_str in (("U", "uniform (0.028 0 0)"), ("p", "uniform 0"), ("nut", "uniform 0")):
            txt = (src_call_dir / "0" / fn).read_text()
            txt = re.sub(r"internalField\s+.*?;", f"internalField   {init_str};", txt, count=1, flags=re.S)
            (dest / "0" / fn).write_text(txt)
        (dest / "0/k").write_text(K_FIELD_TXT)
        (dest / "0/omega").write_text(OMEGA_FIELD_TXT)
    else:
        td = mig.latest_time_dir(warm_parent)
        for fn in ("U", "p", "phi", "k", "omega", "nut"):
            fp = td / fn
            if fp.is_file():
                shutil.copy2(fp, dest / "0" / fn)


def run_sst_balanced_job(job_name: str, alpha: float, Lx: float, src_call_dir: Path, f_init: float, sampler_fn, *, tag="SST"):
    t0 = time.time()
    job_dir = SST_OUT / "jobs" / job_name
    calls_dir = job_dir / "calls"
    calls_dir.mkdir(parents=True, exist_ok=False)
    call_idx = [0]

    def one_call(stage_name, k_idx, f_val, tol, parent_dir):
        call_idx[0] += 1
        cdir = calls_dir / f"{call_idx[0]:05d}_{stage_name}_{k_idx:03d}"
        prep_sst_call_dir(cdir, src_call_dir, warm_parent=parent_dir)
        env = os.environ.copy()
        env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
        cmd = [
            sys.executable, "-B", __file__, "--sst-single",
            "--case-dir", str(cdir), f"--alpha={alpha:.16e}", f"--Lx={Lx:.16e}",
            f"--Ly={e3.LY0:.16e}", f"--f-val={f_val:.16e}", f"--tol={tol:.16e}",
        ]
        log_p = cdir / "solver.log"
        with log_p.open("w", encoding="utf-8") as lf:
            r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        se_p = cdir / "single_eval.json"
        require(r.returncode == 0 and se_p.is_file(), f"[{job_name}] SST call rc={r.returncode}")
        ltxt = log_p.read_text(errors="ignore")
        require("satisfied the prescribed tolerance" in ltxt, f"[{job_name}] did not reach tol={tol:.0e} in {cdir.name}")
        return cdir, json.loads(se_p.read_text())

    def secant_stage(stage_name, f_start, tol, bal, cur_parent, max_it):
        hist = []
        f_cur = float(f_start)
        f_prev, e_prev = None, None
        cdir = None
        for idx in range(1, max_it + 1):
            cdir, res = one_call(stage_name, idx, f_cur, tol, cur_parent)
            e_cur = float(res["U_bulk_crest"]) - e3.U_B_TARGET
            rel_cur = e_cur / e3.U_B_TARGET
            hist.append({
                "stage": stage_name, "index": idx, "call": cdir.name, "time": res["time"],
                "f": float(res["f"]), "CD_bottom": float(res["CD_bottom"]), "CD_top": float(res["CD_top"]),
                "relU": rel_cur, "flux_rel_err": float(res["flux_rel_err"]), "Q_from_U_rel": (float(res["Q_from_U_rel"]) if res.get("Q_from_U_rel") is not None else None),
            })
            cur_parent = cdir
            if abs(rel_cur) <= bal:
                return cdir, res, hist
            if f_prev is not None and abs(e_cur - e_prev) / e3.U_B_TARGET > max(1e-9, 5.0 * bal) and abs(f_cur - f_prev) > 1e-15 * f_cur:
                f_next = f_cur - e_cur * (f_cur - f_prev) / (e_cur - e_prev)
            else:
                f_next = f_cur * (e3.U_B_TARGET / float(res["U_bulk_crest"])) ** 1.8
            f_prev, e_prev = f_cur, e_cur
            f_cur = float(f_next)
        raise RuntimeError(f"[{job_name}] {stage_name} did not reach bal={bal} in {max_it} iters")

    c_dir, _, hc = secant_stage("coarse", f_init, drv.TOL_C, drv.BAL_C, None, max_it=14)
    s_dir, s_res, hs = secant_stage("strict", hc[-1]["f"], drv.TOL_P, drv.BAL_P, c_dir, max_it=16)
    fin = hs[-1]
    require(abs(fin["relU"]) <= drv.BAL_P and fin["flux_rel_err"] <= 1e-10, f"[{job_name}] P0 balance/flux failed")
    obs, fu, fv = sampler_fn(s_dir, float(s_res["U_bulk_crest"]))
    ps = decompose_sst_forces(s_dir, float(fin["CD_bottom"]), float(fin["CD_top"]))
    require(ps["match_err_bot"] < 1e-10, f"[{job_name}] force p/tau mismatch: {ps['match_err_bot']:.2e}")
    rec = {
        "job_name": job_name, "final_call_dir": str(s_dir), "n_calls": len(hc) + len(hs),
        "final": fin, "ps": ps, "obs80_sha256": drv.sha256_arr(obs),
    }
    (job_dir / "sst_accepted.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(
        f"[{tag}:OK] {job_name:24s} | nc={len(hc)} ns={len(hs)} T={fin['time']:>5s} "
        f"relU={fin['relU']:+.2e} flux={fin['flux_rel_err']:.1e} CD_b={fin['CD_bottom']:.8f} "
        f"(p={ps['CD_b_p']:.6f}, tau={ps['CD_b_tau']:+.6f}, err={ps['match_err_bot']:.1e}) t={time.time()-t0:.1f}s",
        flush=True,
    )
    return job_name, {**rec, "obs80": obs, "fullU": fu, "fullV": fv}


def run_3p5k_sa(job_name, w_vec, ginfo, f_init, parent_ref, *, tag="SST35"):
    t0 = time.time()
    job_dir = SST_OUT / "jobs" / job_name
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

    ref_c, hc = secant_stage("coarse", f_init, drv.TOL_C, drv.BAL_C, parent_ref, max_it=12)
    ref_s, hs = secant_stage("strict", hc[-1]["f"], drv.TOL_P, drv.BAL_P, ref_c, max_it=15)
    tok = accept(ref_s, target=drv.U_B_TARGET, bal_tol=drv.BAL_P)
    acc = accepted(job_dir)
    fin = hs[-1]
    obs, fu, fv, bf, _ = ginfo["sampler"](acc)
    print(f"[{tag}:OK] {job_name:28s} | nc={len(hc)} ns={len(hs)} T={fin['time']:>5s} relU={fin['relU']:+.2e} bmin={bf.min():.4f} CD_b={fin['CD_bottom']:.8f} t={time.time()-t0:.1f}s", flush=True)
    return job_name, {
        "job_name": job_name, "job_dir": job_dir, "accepted_token": tok, "ref": acc,
        "n_calls": len(hc) + len(hs), "final": fin, "obs80": obs, "fullU": fu, "fullV": fv, "beta_min": float(bf.min()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sst-single", action="store_true")
    ap.add_argument("--case-dir", type=str)
    ap.add_argument("--alpha", type=float)
    ap.add_argument("--Lx", type=float)
    ap.add_argument("--Ly", type=float)
    ap.add_argument("--f-val", type=float)
    ap.add_argument("--tol", type=float)
    args = ap.parse_args()

    if args.sst_single:
        sst_single_eval(Path(args.case_dir), args.alpha, args.Lx, args.Ly, args.f_val, args.tol)
        return

    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    t0 = time.time()
    require(not SST_OUT.exists(), f"Refusing to overwrite: {SST_OUT}")

    # Load SA baseline arrays & templates
    arr_s1 = np.load(drv.STEP1_OUT / "exp3c_p2_step1_arrays.npz", allow_pickle=False)
    arr4b = np.load(drv.R4B / "exp3b_step4b_wp2_arrays.npz", allow_pickle=False)
    s1_v2_arr = np.load(drv.V21S1_OUT / "v21_stage1_wp2_14k_pairs_v2_arrays.npz", allow_pickle=False)
    p1_pre = json.loads(tb.PINNED_FILES["ph1_prereg"][0].read_bytes())
    p2_pre = json.loads((drv.PH2_OUT / "step2b_phase2_retrain_prereg.json").read_bytes())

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

    SST_OUT.mkdir(parents=True, exist_ok=False)
    for d in (SST_OUT / "_templates_14k", SST_OUT / "_probes_14k", SST_OUT / "_templates_3p5k"):
        d.mkdir()
    g14, g35 = {}, {}
    for gname, alpha in GEOMS_3:
        g14[gname] = ph1.build_14k_geom_and_sampler(SST_OUT / "_templates_14k", SST_OUT / "_probes_14k", gname, alpha)
        require(g14[gname]["tpl_hashes"] == p1_pre["template_hashes"][gname], f"14k tpl mismatch {gname}")
        g35[gname] = ph2.prepare_3p5k_geom(SST_OUT / "_templates_3p5k", gname, alpha)
        require(g35[gname]["tpl_hashes"] == p2_pre["template_hashes"][gname], f"3.5k tpl mismatch {gname}")

    # Load verified WP2 baselines and build + machine-precision self-check clean samplers
    wp2_14k_refs, wp2_14k_f, wp2_14k_cdb, wp2_14k_fu, wp2_14k_fv, wp2_14k_call = {}, {}, {}, {}, {}, {}
    wp2_35k_refs, wp2_35k_f, wp2_35k_cdb, wp2_35k_obs, wp2_35k_fu, wp2_35k_fv, wp2_35k_bmin, wp2_35k_call = {}, {}, {}, {}, {}, {}, {}, {}
    sst_samp_14, sst_samp_35 = {}, {}
    for gname, alpha in GEOMS_3:
        Lx = (108.0 / 28.0) * alpha + 36.0 / 7.0
        a14 = accepted(wp2_14k_dirs[gname])
        c14 = Path(json.loads((wp2_14k_dirs[gname] / "accepted.json").read_bytes())["terminal"]["case"])
        o14_ref, fu14, fv14, _, _ = g14[gname]["sampler"](a14)
        s14_fn, _ = build_clean_sampler(c14, alpha, Lx, e3.LY0)
        o14_chk, fu14_chk, fv14_chk = s14_fn(c14, float(a14.metadata()["result"]["U_bulk_crest"]))
        require(float(np.max(np.abs(o14_chk - o14_ref))) < 1e-13 and float(np.max(np.abs(fu14_chk - fu14))) < 1e-13,
                f"14k clean sampler mismatch on {gname}: obs={np.max(np.abs(o14_chk-o14_ref)):.2e}, fu={np.max(np.abs(fu14_chk-fu14)):.2e}")
        sst_samp_14[gname] = s14_fn
        wp2_14k_refs[gname] = a14; wp2_14k_call[gname] = c14
        wp2_14k_f[gname] = float(a14.metadata()["result"]["f"])
        wp2_14k_cdb[gname] = float(a14.metadata()["result"]["CD_bottom"])
        wp2_14k_fu[gname] = fu14; wp2_14k_fv[gname] = fv14

        a35 = accepted(wp2_35k_dirs[gname])
        c35 = Path(json.loads((wp2_35k_dirs[gname] / "accepted.json").read_bytes())["terminal"]["case"])
        o35_ref, fu35, fv35, bf35, _ = g35[gname]["sampler"](a35)
        s35_fn, _ = build_clean_sampler(c35, alpha, Lx, e3.LY0)
        o35_chk, fu35_chk, fv35_chk = s35_fn(c35, float(a35.metadata()["result"]["U_bulk_crest"]))
        require(float(np.max(np.abs(o35_chk - o35_ref))) < 1e-13 and float(np.max(np.abs(fu35_chk - fu35))) < 1e-13,
                f"3.5k clean sampler mismatch on {gname}: obs={np.max(np.abs(o35_chk-o35_ref)):.2e}, fu={np.max(np.abs(fu35_chk-fu35)):.2e}")
        sst_samp_35[gname] = s35_fn
        wp2_35k_refs[gname] = a35; wp2_35k_call[gname] = c35
        wp2_35k_f[gname] = float(a35.metadata()["result"]["f"])
        wp2_35k_cdb[gname] = float(a35.metadata()["result"]["CD_bottom"])
        wp2_35k_obs[gname] = o35_ref; wp2_35k_fu[gname] = fu35; wp2_35k_fv[gname] = fv35; wp2_35k_bmin[gname] = float(bf35.min())

    print("[SAMPLER SELF-CHECK OK] 14k & 3.5k clean samplers match DAFoam samplers to < 1e-13.", flush=True)

    # Freeze preregistration JSON BEFORE launching any CFD solve
    prereg = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "purpose": "Pre-specified cross-closure-family stress test: standard kOmegaSST 14k reference vs SA W/U/P (Review C001)",
        "script_sha256": file_sha(__file__),
        "reference_model": "standard OpenFOAM kOmegaSST (cold start, Re_h=5600, U_b=0.028, tol=1e-11, bal=1e-8)",
        "fitted_model": "SA neural closure in fixed 3D subspace S_3 initialized at WP2 (identical 3-round two-ball LM budget)",
        "training_geometry": "a100 (80 velocity probes)",
        "eval_geometries": ["a075", "a125"],
        "reporting_commitment": "Report W, U, P rankings on 3.5k (RawFF, IncFF, L_L) and 14k (FF_H, frms_H, L_H), signed endpoint p/tau forces, G1/G2/G3 gates, and any solver failures transparently whether pairing succeeds or fails.",
    }
    pre_p = SST_OUT / "v21_sst_crossfamily_prereg.json"
    with pre_p.open("x", encoding="utf-8") as fh:
        json.dump(prereg, fh, allow_nan=False, indent=2)
    print(f"[SST PREREG FROZEN PRE-CFD] {pre_p.name} (SHA256={file_sha(pre_p)[:16]})", flush=True)

    # ==================== STAGE 1: kOmegaSST 14k (primary) + 3.5k (optional diagnostic) ====================
    print("\n=== Stage 1: Cold-Start kOmegaSST References (3 x 14k primary + 3 x 3.5k optional, 6 parallel) ===", flush=True)
    sst_res = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        fmap = {}
        for gname, alpha in GEOMS_3:
            Lx = (108.0 / 28.0) * alpha + 36.0 / 7.0
            fmap[ex.submit(run_sst_balanced_job, f"ref14k_sst_{gname}", alpha, Lx, wp2_14k_call[gname], wp2_14k_f[gname], sst_samp_14[gname], tag="SST14")] = f"ref14k_sst_{gname}"
            fmap[ex.submit(run_sst_balanced_job, f"ref35k_sst_{gname}", alpha, Lx, wp2_35k_call[gname], wp2_35k_f[gname], sst_samp_35[gname], tag="SST35")] = f"ref35k_sst_{gname}"
        for fut, jn in fmap.items():
            try:
                k, v = fut.result(); sst_res[k] = v
            except Exception as exc:
                print(f"  [ERROR SST] {jn}: {exc}", flush=True)
                sst_res[jn] = {"failed": True, "error": repr(exc)}

    for gname, _ in GEOMS_3:
        require(not sst_res[f"ref14k_sst_{gname}"].get("failed"), f"Primary 14k SST ref failed on {gname}")

    # ==================== STAGE 2: SA 3-Round Training (U, P, and M if 3.5k SST a100 ok) ====================
    z14_sst = sst_res["ref14k_sst_a100"]["obs80"]
    has_35_a100 = not sst_res["ref35k_sst_a100"].get("failed")
    regimes = ("M", "U", "P") if has_35_a100 else ("U", "P")
    targets = {"U": z14_sst, "P": z14_sst - b0}
    if has_35_a100:
        targets["M"] = sst_res["ref35k_sst_a100"]["obs80"]

    arm_state = {}
    for reg in regimes:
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
        active_regs = [r for r in regimes if arm_state[r]["active"] and not arm_state[r]["failed"]]
        if not active_regs:
            break
        fd_res = {}
        if rnd >= 2:
            print(f"\n=== Stage 2 Round {rnd}: FD Jacobians ({3*len(active_regs)} x 3.5k) ===", flush=True)
            with ThreadPoolExecutor(max_workers=9) as ex:
                fmap = {
                    ex.submit(run_3p5k_sa, f"tr_r{rnd}_sst_{reg}_fd_d{k}", w0 + Z @ (arm_state[reg]["c"] + drv.H_FD * np.eye(3)[k]),
                              g35["a100"], arm_state[reg]["f"], arm_state[reg]["ref"], tag=f"R{rnd}FD"): f"tr_r{rnd}_sst_{reg}_fd_d{k}"
                    for reg in active_regs for k in range(3)
                }
                for fut, jn in fmap.items():
                    try:
                        k, v = fut.result(); fd_res[k] = v
                    except Exception as exc:
                        fd_res[jn] = {"failed": True, "error": repr(exc)}

        pending, rmeta = {}, {}
        for reg in active_regs:
            st = arm_state[reg]
            if rnd == 1:
                J_cur = A0
            else:
                if any(fd_res[f"tr_r{rnd}_sst_{reg}_fd_d{k}"].get("failed") for k in range(3)):
                    st["active"] = False; st["failed"] = True; st["stop_status"] = f"fd_failed_r{rnd}"; continue
                J_cur = np.column_stack([(fd_res[f"tr_r{rnd}_sst_{reg}_fd_d{k}"]["obs80"] - st["obs"]) / drv.H_FD for k in range(3)])
            r_cur = st["obs"] - st["z_target"]
            sol = solve_lm_two_balls(J_cur, r_cur, st["c"], drv.LAM_REG, drv.STEP_CAP, drv.GLOBAL_CAP)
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
                    ex.submit(run_3p5k_sa, f"tr_r{rnd}_sst_{reg}_bt{bt}", w0 + Z @ (arm_state[reg]["c"] + pinfo["sol"].dc),
                              g35["a100"], arm_state[reg]["f"], arm_state[reg]["ref"], tag=f"R{rnd}TR"): reg
                    for reg, pinfo in pending.items()
                }
                for fut, reg in fmap.items():
                    try:
                        _, v = fut.result(); tr_res[reg] = v
                    except Exception as exc:
                        tr_res[reg] = {"failed": True, "error": repr(exc)}

            next_pending = {}
            for reg, pinfo in pending.items():
                st = arm_state[reg]; rm = rmeta[reg]; sol = pinfo["sol"]; jr = tr_res[reg]
                if jr.get("failed"):
                    ok = False; J_try = float("inf"); bmin = 0.0; rms_e = float("inf")
                else:
                    c_try = st["c"] + sol.dc
                    e1 = jr["obs80"] - st["z_target"]
                    J_try = 0.5 * float(e1 @ e1) + 0.5 * drv.LAM_REG * float(c_try @ c_try)
                    bmin = jr["beta_min"]; rms_e = drv.rms(e1)
                    ok = (J_try < st["J"]) and (bmin > drv.BETA_MIN_SAFE)
                rm["bt_log"].append({"bt": bt, "accepted": ok, "c_norm": float(np.linalg.norm(st["c"] + sol.dc)), "rms_train": None if not math.isfinite(rms_e) else rms_e, "beta_min": bmin})
                if ok:
                    c_try = st["c"] + sol.dc
                    st["c"] = c_try; st["w"] = w0 + Z @ c_try; st["J"] = J_try
                    st["last_mu_step"] = float(sol.mu_step); st["last_mu_global"] = float(sol.mu_global)
                    st["obs"] = jr["obs80"]; st["ref"] = jr["ref"]; st["f"] = float(jr["final"]["f"])
                    st["beta_min"] = bmin; st["last_accepted_round"] = rnd
                    st["stop_status"] = "reached_max_rounds_r3" if rnd == 3 else f"accepted_r{rnd}_bt{bt}"
                    st["history"].append({"round": rnd, "c": c_try.tolist(), "rms_train": rms_e, "beta_min": bmin})
                else:
                    new_r = 0.5 * float(np.linalg.norm(sol.dc))
                    if bt < drv.MAX_BACKTRACK and new_r >= drv.CONV_DC_TOL:
                        sol_bt = solve_lm_two_balls(rm["J_mat"], rm["r_vec"], st["c"], drv.LAM_REG, new_r, drv.GLOBAL_CAP)
                        if float(np.linalg.norm(sol_bt.dc)) >= drv.CONV_DC_TOL and sol_bt.predicted_decrease > 0.0:
                            next_pending[reg] = {"sol": sol_bt}; continue
                    st["active"] = False; st["stop_status"] = f"backtrack_exhausted_r{rnd}"
            pending = next_pending

    # Freeze trained models & gates BEFORE held-out evaluations
    gates_map = {}
    frozen_doc = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "prereg_sha256": file_sha(pre_p), "arms": {}}
    for reg in regimes:
        st = arm_state[reg]
        rms_tr = drv.rms(st["obs"] - st["z_target"])
        gate = drv.evaluate_deploy_gate(
            c_norm=float(np.linalg.norm(st["c"])), mu_global=float(st["last_mu_global"]),
            rms_train=rms_tr, beta_min_train=float(st["beta_min"]), wp2_beta_min_train=wp2_35k_bmin["a100"],
        )
        gates_map[reg] = gate
        frozen_doc["arms"][reg] = {
            "last_accepted_round": st["last_accepted_round"], "stop_status": st["stop_status"],
            "c_s3": st["c"].tolist(), "w": st["w"].tolist(), "rms_train": rms_tr, "beta_min": st["beta_min"], "gate": gate,
        }
    frz_p = SST_OUT / "v21_sst_crossfamily_frozen.json"
    with frz_p.open("x", encoding="utf-8") as fh:
        json.dump(frozen_doc, fh, allow_nan=False, indent=2)
    print(f"\n[SST MODELS & GATES FROZEN] {frz_p.name} (SHA256={file_sha(frz_p)[:16]})", flush=True)

    # ==================== STAGE 3: Post-Freeze Held-Out Evaluations (3.5k + 14k) ====================
    print("\n=== Stage 3A: Post-Freeze 3.5k Held-Out Evals ===", flush=True)
    ev35_res = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        fmap = {
            ex.submit(run_3p5k_sa, f"ev35_sst_{reg}_{g}", arm_state[reg]["w"], g35[g], wp2_35k_f[g], wp2_35k_refs[g], tag="EV35"): f"{reg}_{g}"
            for reg in regimes for g in EVAL_GEOMS if not arm_state[reg]["failed"]
        }
        for fut, key in fmap.items():
            try:
                _, v = fut.result(); ev35_res[key] = v
            except Exception as exc:
                print(f"  [ERROR EV35] {key}: {exc}", flush=True); ev35_res[key] = {"failed": True, "error": repr(exc)}

    print("\n=== Stage 3B: Post-Freeze 14k Held-Out Evals (U & P, 4 parallel) ===", flush=True)
    ev14_res = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        fmap = {
            ex.submit(tb.run_14k_p0_job, SST_OUT, f"ev14_sst_{reg}_{g}", arm_state[reg]["w"], g14[g], wp2_14k_f[g], wp2_14k_refs[g],
                      tol_c=tb.TOL_C, bal_c=tb.BAL_C, tol_s=tb.TOL_P, bal_s=tb.BAL_P, max_it_c=15, max_it_s=18, tag="EV14"): f"{reg}_{g}"
            for reg in ("U", "P") for g in EVAL_GEOMS if not arm_state[reg]["failed"]
        }
        for fut, key in fmap.items():
            try:
                _, v = fut.result(); v["job_dir"] = SST_OUT / "jobs" / f"ev14_sst_{key}"; ev14_res[key] = v
            except Exception as exc:
                print(f"  [ERROR EV14] {key}: {exc}", flush=True); ev14_res[key] = {"failed": True, "error": repr(exc)}

    # ==================== STAGE 4: Pressure/Shear Decomposition & Full Metrics ====================
    ps_sa = {}
    for g in EVAL_GEOMS:
        ps_sa[("W35", g)] = fdec.decompose_job(wp2_35k_dirs[g])
        ps_sa[("W14", g)] = fdec.decompose_job(wp2_14k_dirs[g])
        for reg in regimes:
            if f"{reg}_{g}" in ev35_res and not ev35_res[f"{reg}_{g}"].get("failed"):
                ps_sa[(f"{reg}35", g)] = fdec.decompose_job(ev35_res[f"{reg}_{g}"]["job_dir"])
        for reg in ("U", "P"):
            if f"{reg}_{g}" in ev14_res and not ev14_res[f"{reg}_{g}"].get("failed"):
                ps_sa[(f"{reg}14", g)] = fdec.decompose_job(ev14_res[f"{reg}_{g}"]["job_dir"])

    wf75, wf125 = g14["a075"]["wf"], g14["a125"]["wf"]
    r0_75, r0_125 = sst_res["ref14k_sst_a075"], sst_res["ref14k_sst_a125"]
    c0_75, c0_125 = float(r0_75["final"]["CD_bottom"]), float(r0_125["final"]["CD_bottom"])
    T_R0 = 2.0 * (c0_125 - c0_75)
    Tp_R0 = 2.0 * (r0_125["ps"]["CD_b_p"] - r0_75["ps"]["CD_b_p"])
    Tt_R0 = 2.0 * (r0_125["ps"]["CD_b_tau"] - r0_75["ps"]["CD_b_tau"])

    def raw_ff(u75, v75, u125, v125):
        return 0.5 * (
            tb.ff_metrics(u75, v75, wf75, r0_75["fullU"], r0_75["fullV"])["fullUV_comb"]
            + tb.ff_metrics(u125, v125, wf125, r0_125["fullU"], r0_125["fullV"])["fullUV_comb"]
        )

    def inc_ff(u75, v75, u125, v125):
        return 0.5 * (
            tb.ff_metrics(u75 - wp2_35k_fu["a075"], v75 - wp2_35k_fv["a075"], wf75,
                          r0_75["fullU"] - wp2_14k_fu["a075"], r0_75["fullV"] - wp2_14k_fv["a075"])["fullUV_comb"]
            + tb.ff_metrics(u125 - wp2_35k_fu["a125"], v125 - wp2_35k_fv["a125"], wf125,
                            r0_125["fullU"] - wp2_14k_fu["a125"], r0_125["fullV"] - wp2_14k_fv["a125"])["fullUV_comb"]
        )

    def pack_eval(tag, c75, c125, u75, v75, u125, v125, is_coarse, ff_base, frms_base):
        T = 2.0 * (c125 - c75)
        ff = raw_ff(u75, v75, u125, v125)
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
            "FF": ff, "FF_ratio": ff / ff_base, "frms": frms, "frms_ratio": frms / frms_base,
        }
        if is_coarse:
            d["IncFF"] = inc_ff(u75, v75, u125, v125)
        return d

    ff_W35 = raw_ff(wp2_35k_fu["a075"], wp2_35k_fv["a075"], wp2_35k_fu["a125"], wp2_35k_fv["a125"])
    frms_W35 = math.hypot(wp2_35k_cdb["a075"] - c0_75, wp2_35k_cdb["a125"] - c0_125) / math.sqrt(2.0)
    ff_W14 = raw_ff(wp2_14k_fu["a075"], wp2_14k_fv["a075"], wp2_14k_fu["a125"], wp2_14k_fv["a125"])
    frms_W14 = math.hypot(wp2_14k_cdb["a075"] - c0_75, wp2_14k_cdb["a125"] - c0_125) / math.sqrt(2.0)

    ev_out = {
        "W35": pack_eval("W35", wp2_35k_cdb["a075"], wp2_35k_cdb["a125"], wp2_35k_fu["a075"], wp2_35k_fv["a075"], wp2_35k_fu["a125"], wp2_35k_fv["a125"], True, ff_W35, frms_W35),
        "W14": pack_eval("W14", wp2_14k_cdb["a075"], wp2_14k_cdb["a125"], wp2_14k_fu["a075"], wp2_14k_fv["a075"], wp2_14k_fu["a125"], wp2_14k_fv["a125"], False, ff_W14, frms_W14),
    }
    for reg in regimes:
        j75, j125 = ev35_res.get(f"{reg}_a075", {}), ev35_res.get(f"{reg}_a125", {})
        if not j75.get("failed") and not j125.get("failed") and j75 and j125:
            ev_out[f"{reg}35"] = pack_eval(f"{reg}35", j75["final"]["CD_bottom"], j125["final"]["CD_bottom"],
                                           j75["fullU"], j75["fullV"], j125["fullU"], j125["fullV"], True, ff_W35, frms_W35)
        else:
            ev_out[f"{reg}35"] = {"failed": True}
    for reg in ("U", "P"):
        j75, j125 = ev14_res.get(f"{reg}_a075", {}), ev14_res.get(f"{reg}_a125", {})
        if not j75.get("failed") and not j125.get("failed") and j75 and j125:
            _, u75_14, v75_14, _, _ = g14["a075"]["sampler"](accepted(j75["job_dir"]))
            _, u125_14, v125_14, _, _ = g14["a125"]["sampler"](accepted(j125["job_dir"]))
            ev_out[f"{reg}14"] = pack_eval(f"{reg}14", j75["final"]["CD_bottom"], j125["final"]["CD_bottom"],
                                           u75_14, v75_14, u125_14, v125_14, False, ff_W14, frms_W14)
        else:
            ev_out[f"{reg}14"] = {"failed": True}

    # Cross-family training discrepancy diagnostics
    cross_diag = {"rms_y14sst_minus_wp2_35": drv.rms(z14_sst - wp2_35k_obs["a100"]),
                  "rms_paired_target_minus_wp2_35": drv.rms((z14_sst - b0) - wp2_35k_obs["a100"])}
    if has_35_a100:
        d_y_sst = z14_sst - sst_res["ref35k_sst_a100"]["obs80"]
        eps_sst = d_y_sst - b0
        cross_diag.update({
            "cos_b0_dy_sst": drv.cos(b0, d_y_sst),
            "rms_dy_sst": drv.rms(d_y_sst),
            "rms_eps_sst": drv.rms(eps_sst),
            "frac_reduced_pct": (1.0 - drv.rms(eps_sst) / drv.rms(d_y_sst)) * 100.0,
            "eps_sst_over_sigma": drv.rms(eps_sst) / drv.SIGMA_Y,
        })

    # Optional 3.5k SST reference secant
    T_R1_sst = None
    if not sst_res["ref35k_sst_a075"].get("failed") and not sst_res["ref35k_sst_a125"].get("failed"):
        T_R1_sst = 2.0 * (float(sst_res["ref35k_sst_a125"]["final"]["CD_bottom"]) - float(sst_res["ref35k_sst_a075"]["final"]["CD_bottom"]))

    summary = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.time() - t0, 2),
        "prereg_sha256": file_sha(pre_p), "frozen_sha256": file_sha(frz_p),
        "sst_14k_ref": {
            "CD_b_075": c0_75, "CD_b_p_075": r0_75["ps"]["CD_b_p"], "CD_b_tau_075": r0_75["ps"]["CD_b_tau"],
            "CD_b_125": c0_125, "CD_b_p_125": r0_125["ps"]["CD_b_p"], "CD_b_tau_125": r0_125["ps"]["CD_b_tau"],
            "T_R0": T_R0, "Tp_R0": Tp_R0, "Tt_R0": Tt_R0, "T_R1_sst": T_R1_sst,
        },
        "cross_family_discrepancy": cross_diag,
        "gates": gates_map,
        "evals": ev_out,
    }
    sum_p = SST_OUT / "v21_sst_crossfamily_summary.json"
    with sum_p.open("x", encoding="utf-8") as fh:
        json.dump(summary, fh, allow_nan=False, indent=2)

    print("\n================ PH29 v2.1 CROSS-CLOSURE-FAMILY STRESS TEST (kOmegaSST 14k REF) ================")
    print(f"0) Elapsed = {summary['elapsed_s']:.1f}s | T_R0(SST 14k) = {T_R0:+.6f} (p={Tp_R0:+.6f}, tau={Tt_R0:+.6f}) | delta*_vs_W14 = {T_R0 - ev_out['W14']['T']:+.6f}")
    if "cos_b0_dy_sst" in cross_diag:
        print(f"1) Cross-Family Grid Discrepancy (a100): cos(b0_SA, d_y_SST) = {cross_diag['cos_b0_dy_sst']:.5f} | red% = {cross_diag['frac_reduced_pct']:.2f}% | eps_P/sigma = {cross_diag['eps_sst_over_sigma']:.2f}")
    print("\n2) Training-Side Gates (G1/G2/G3):")
    for reg in regimes:
        g = gates_map[reg]; m = g["metrics"]
        code = f"{int(g['G1_global_cap_ok'])}{int(g['G2_rms_train_ok'])}{int(g['G3_beta_stability_ok'])}"
        print(f"   {reg}: G123={code} | ||c||={m['c_norm']:.4f} | rms/sigma={m['rms_train_over_sigma_y']:.2f} | beta_ratio={m['beta_min_ratio_vs_wp2']:.4f}")
    print("\n3) Coarse 3.5k Outcomes vs kOmegaSST 14k Truth (RawFF vs IncFF vs Secant L_L):")
    for arm in ("W35", "U35", "P35", "M35"):
        if arm in ev_out and not ev_out[arm].get("failed"):
            e = ev_out[arm]
            psh = e["4q_p_R0"] / e["signed_R0"] * 100.0 if abs(e["signed_R0"]) > 1e-8 else float("nan")
            print(f"   {arm:4s} | L_L={e['L_R0']:.5f} (signed={e['signed_R0']:+.5f}, p_sh={psh:+6.1f}%) | RawFF={e['FF']:.5f} ({e['FF_ratio']:.3f}x W) | IncFF={e['IncFF']:.5f} | frms={e['frms_ratio']:.3f}x W")
    print("\n4) Frozen Fine 14k Outcomes vs kOmegaSST 14k Truth (W vs U vs P):")
    for arm in ("W14", "U14", "P14"):
        if arm in ev_out and not ev_out[arm].get("failed"):
            e = ev_out[arm]
            psh = e["4q_p_R0"] / e["signed_R0"] * 100.0 if abs(e["signed_R0"]) > 1e-8 else float("nan")
            print(f"   {arm:4s} | L_H={e['L_R0']:.5f} (signed={e['signed_R0']:+.5f}, p_sh={psh:+6.1f}%) | FF_H={e['FF']:.5f} ({e['FF_ratio']:.3f}x W) | frms_H={e['frms_ratio']:.3f}x W")
    if not ev_out["U14"].get("failed") and not ev_out["P14"].get("failed"):
        print(f"   --> 14k FF(U)/FF(P) = {ev_out['U14']['FF']/ev_out['P14']['FF']:.2f}x | L_H(U)-L_H(P) = {ev_out['U14']['L_R0']-ev_out['P14']['L_R0']:+.5f} | P vs U = {(1-ev_out['P14']['L_R0']/ev_out['U14']['L_R0'])*100:+.2f}%")
    print(f"=== SST CROSS-FAMILY STRESS TEST COMPLETE | summary SHA256={file_sha(sum_p)[:16]} ===")


if __name__ == "__main__":
    main()
