"""Reproduce the PH29 KDD AI4S v3 article tables, arithmetic and vector plots.

Usage: python -B -X utf8 rebuild.py [destination]
Input SHA-256 hashes cover the local summaries. Floating point comparisons use
unrounded numbers. Runs without network or private absolute paths.
This script reads no solver fields and runs no CFD jobs. Run from any directory.
"""
from pathlib import Path
import csv, hashlib, json, math, sys
import numpy as np
from numpy.linalg import norm

if not __debug__:
    raise RuntimeError("Run without -O so all evidence checks are active.")
here = Path(__file__).resolve().parent
src = here / "kdd2027_plot_data.json"
assert (
    hashlib.sha256(src.read_bytes()).hexdigest()
    == "f943457356fd2d681c2f7153bfaabfec250760e9e509e08a740fe46c3809c3f6"
)
data = json.loads(src.read_text(encoding="utf8"))
old = json.loads((here / "history.json").read_text(encoding="utf8"))
dest = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else here / "rebuilt"
tab = dest / "tables"
figs = dest / "figures"
for path in [dest, tab, figs]:
    path.mkdir(parents=True, exist_ok=True)
seeds = ["dev_R0", "in_s1", "in_s2", "in_s3", "out_s1", "out_s2", "out_s3"]
R = [data["records"][n] for n in seeds]
labels = ["Dev", "I1", "I2", "I3", "O1", "O2", "O3"]


def lab(i):
    return labels[i] + (r"$^\dagger$" if i in [3, 6] else "")


ix = [i for i, r in enumerate(R) if r["dual_grid"]]
assert ix == [0, 1, 2, 4, 5]


def eq(a, b, tol=2e-13):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)


def st(v):
    return [float(x) for x in [min(v), np.mean(v), np.median(v), max(v)]]


def get(n, k):
    return np.array([r[n].get(k, np.nan) for r in R])


def row(values):
    return " & ".join(str(e) for e in values) + r" \\"


def emit(n, lines):
    (tab / (n + ".tex")).write_text("\n".join(lines) + "\n", encoding="utf8")


def fmt(v, k=5):
    return "---" if not np.isfinite(v) else ("%.*f" % (k, v))


def s(v, k=0):
    return "$" + ("%+.*f" % (k, v)) + "$"


d0 = R[0]
LW, LU, LP = [get(n + "14", "L_R0") for n in "WUP"]
cW, cU, cP = [get(n + "35", "L_R0") for n in "WUP"]
rv1 = get("U35", "FF") / get("P35", "FF")
rv2 = get("U14", "FF") / get("P14", "FF")
assert np.all(rv1[ix] < 1) and np.all(rv2 > 1) and np.all((LP < LW) & (LW < LU))
for i, r in enumerate(R):
    for a in "WUP":
        for b in ["14", "35"]:
            q = r[a + b]
            if q.get("failed"):
                assert a == "P" and b == "35" and i in [3, 6]
                continue
            assert q["T"] < 0
            eq(q["L_R0"], abs(q["T"] - r["T_R0"]))
            for k in ["FF", "frms"]:
                eq(q[k + "_ratio"], q[k] / r["W" + b][k])
            if a != "W":
                eq(q["signed_R0"], q["4q_p_R0"] + q["4q_tau_R0"])
    if i in ix:
        for g in ["a075", "a125"]:
            b = r["crossterm"][g]
            eq(b["model_diff"] + b["cross_diff"], b["lhs_diff"], 1e-14)
            eq(b["Ud2"] - b["Pd2"], b["lhs_diff"])
            assert b["model_diff"] > 0 > b["lhs_diff"]
        for a in "UP":
            eq(r[a + "14"]["T"] - r[a + "35"]["T"], r["D_" + a + "_p"] + r["D_" + a + "_tau"])
            eq(
                r[a + "35"]["FF"],
                np.mean([math.sqrt(r["crossterm"][g][a + "d2"]) for g in ["a075", "a125"]]),
            )
        eq(r["T_R0"] - r["T_R1"], r["D_star_p"] + r["D_star_tau"])
pgL = get("U35", "4q_p_R0") / get("U35", "signed_R0") * 100
pgH = get("U14", "4q_p_R0") / get("U14", "signed_R0") * 100
CT = np.array(
    [
        [
            R[i]["crossterm"]["mean_over_d2"][k]
            for k in ["model_over_d2", "cross_over_d2", "lhs_over_d2", "cos_aU_d", "cos_aP_d"]
        ]
        for i in ix
    ]
)
X = np.array(
    [
        [r["U35"]["T"] - r["P35"]["T"], r["D_U_p"] - r["D_P_p"], r["D_U_tau"] - r["D_P_tau"]]
        for r in [R[i] for i in ix]
    ]
)
eq(X.sum(axis=1), (get("U14", "T") - get("P14", "T"))[ix])
pre = X[:, 0] / X.sum(axis=1)
DP = np.array(
    [
        [r["D_" + k + "_" + j] - r["D_star_" + j] for j in ["p", "tau"]]
        for r, k in [(R[0], "P"), (R[0], "Pa"), (R[0], "Pb")] + [(R[i], "P") for i in ix[1:]]
    ]
)
assert np.abs(DP[:, 1]).max() < 5e-5


def checked_gate(n, i):
    gate = R[i]["gates"][n]
    v = gate["metrics"]
    a = bool(v["mu_global"] == 0 and v["c_norm"] < 0.999 * 0.60)
    assert (
        a == gate["G1_global_cap_ok"]
        and (v["rms_train_over_sigma_y"] <= 3) == gate["G2_rms_train_ok"]
    )
    assert gate["G3_beta_stability_ok"] == (v["beta_min_ratio_vs_WP2"] >= 0.75)
    assert gate["G3_beta_stability_ok"] == gate["G2_rms_train_ok"] == (n == "P")
    return a


G = np.array([checked_gate("P", i) for i in range(1, 7)])
assert not any([checked_gate("U", i) for i in range(1, 7)])
Lg = np.where(G, LP[1:], LW[1:])
stats = {}
for k, a in {"six": np.arange(6), "four": np.array(ix[1:]) - 1}.items():
    w, u, p, q = LW[1:][a], LU[1:][a], LP[1:][a], Lg[a]
    stats[k] = dict(
        zip(
            ["W", "U", "P", "U_minus_P", "gain_U", "gain_W", "revert"],
            map(st, [w, u, p, u - p, 1 - p / u, 1 - p / w, q]),
        )
    )
    stats[k]["lost"] = float((q - p).sum() / (w - p).sum())
for nm, ar in [
    ("coarse_P_over_U", 1 / rv1[ix[1:]]),
    ("fine_U_over_P", rv2[1:]),
    ("pressure_L", pgL[1:]),
    ("pressure_H", pgH[1:]),
    ("pre", pre[1:]),
    ("shear_offset", abs(DP[3:, 1])),
    ("pressure_offset", abs(DP[3:, 0])),
]:
    stats[nm] = st(ar)
stats["dev"] = dict(
    coarse_U_over_P=rv1[0],
    fine_U_over_P=rv2[0],
    center_gain_share=(LW[0] - LP[0]) / (LW[0] - d0["Pa14"]["L_R0"]),
)
# Development treatment and three intervention directions.
Z = np.array(old["Z"])
A = np.array(old["A"])
g = np.array(old["gw"])
V = np.array(old["V"])
lam = old["ridge"]
eq(Z.T @ Z, np.eye(3))
v = np.random.default_rng(2026).normal(size=22)
v[-1] = 0
eq(Z[:, 1], v / norm(v))
M = np.array(old["M"])
sv = np.linalg.svd(A, compute_uv=False)
h = A @ np.linalg.solve(A.T @ A + lam * np.eye(3), g)
dir_ = data["dir3"]
D = list(dir_["results"].values())
assert list(dir_["results"]) == ["pos_v", "neg_v", "perp_v"]
dp = np.array([norm(np.array(a["S1"]["c_s1"]) - M[0]) for a in D])
arm = np.array(
    [
        [a["h1_pred_dT"]]
        + [a["S" + r][k] for r in ["1", "3"] for k in ["dT_vs_R1S" + r, "dTp", "dTtau"]]
        for a in D
    ]
)
eq(arm[:, 0], [0.002 * norm(h), -0.002 * norm(h), 0])
# V stores rows of the right singular basis V0^T. Recover the observation
# perturbations in its left basis from the interior first-step normal equations.
U0 = (A @ V.T) / sv
eq(U0.T @ U0, np.eye(3), 1e-11)
hv = U0.T @ h
assert hv[0] > 0 and hv[1] > 0 and hv[2] < 0
vp = np.array([hv[1], -hv[0], 0.0])
vp /= norm(vp)
unit = np.vstack([hv / norm(h), -hv / norm(h), vp])
fit_step = np.stack([np.array(a["S1"]["c_s1"]) - M[0] for a in D])
eq((fit_step @ V.T) * ((sv**2 + lam) / sv) / 0.002, unit, 2.0e-9)
eq(norm(unit @ U0.T, axis=1), np.ones(3), 1e-11)
stats["observation_unit_modes"] = unit.tolist()
stats["first_step_displacements"] = dp.tolist()
for z in D:
    b = z["history"][0]["backtrack_log"][0]
    assert b["mu_step"] == b["mu_global"] == 0 and b["accepted"]
for c in [1, 4]:
    eq(arm[:, c], arm[:, c + 1] + arm[:, c + 2])
odd = (arm[0] - arm[1]) / 2
even = (arm[0] + arm[1]) / 2
stats.update(
    singular=sv.tolist(),
    condition=sv[0] / sv[-1],
    regularized_gain=(sv / (sv**2 + lam)).tolist(),
    norm_h=norm(h),
    odd=odd.tolist(),
    even=even.tolist(),
    ratios=abs(arm[:2][:, [1, 4]] / arm[2, [1, 4]]).tolist(),
)
emit(
    "table3_3dir_and_gates",
    [
        r"\begin{table}[t]",
        r"\caption{A larger parameter displacement need not yield a larger force response. $\|\Delta c_1\|$ is relative to the clean step. Prediction and signed secant shifts are in $10^{-3}$, each relative to $M$ at the same round.}",
        r"\label{tab:3dir}\centering\small",
        r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}\toprule",
        row(["Direction", r"$\|\Delta c_1\|$", r"$h_1^\top e$", "Round 1", "Round 3"]),
        r"\midrule",
        *[
            row(
                [k, fmt(dp[i], 4)]
                + [s(arm[i, j] * 1000, 4) if abs(arm[i, j]) > 1e-12 else "0" for j in [0, 1, 4]]
            )
            for i, k in enumerate([r"$+v$", r"$-v$", r"$v_\perp$"])
        ],
        r"\midrule",
        row(["Odd", "---"] + [s(odd[j] * 1000, 4) for j in [0, 1, 4]]),
        row(["Even", "---", "0"] + [s(even[j] * 1000, 4) for j in [1, 4]]),
        r"\bottomrule\end{tabular*}\end{table}",
    ],
)

# Scoring-target interpolation uses fixed predictions. These are not mesh-refinement steps.
switch = {}
for i in ix:
    switch[labels[i]] = {}
    for station in ["a075", "a125"]:
        b = R[i]["crossterm"][station]
        t = -b["model_diff"] / b["cross_diff"]
        assert 0 < t < 0.60
        eq(b["model_diff"] + t * b["cross_diff"], 0)
        switch[labels[i]][station] = t
stats["post_hoc_reference_interpolation"] = switch
stats["common_linear_shift"] = []
for i, r in enumerate(R[1:], 1):
    p = r["pairing_diag"]
    u = r["gates"]["U"]["metrics"]
    m = r["gates"]["P"]["metrics"]
    eq(p["frac_reduced"], 1 - p["rms_eps_P"] / p["rms_dy"])
    eq(p["eps_P_over_sigma"], p["rms_eps_P"] / 0.0005)
    stats["common_linear_shift"].append(p["h1_dot_eps_U"] - p["h1_dot_eps_P"])
    assert (m["c_norm"] < 0.5994 and m["mu_global"] == 0) == G[i - 1]
eq(np.array(stats["common_linear_shift"]), [stats["common_linear_shift"][0]] * 6)
stats["aligned_pressure_fraction"] = (arm[:2][:, [2, 5]] / arm[:2][:, [1, 4]]).tolist()
stats["modes_force"] = (V @ g).tolist()
stats["positive_final_linear"] = float(g @ (np.array(D[0]["S3"]["c_s3"]) - M[1]))
stats["dev"].update(
    gain_extra_a=LP[0] - d0["Pa14"]["L_R0"],
    gain_extra_b=LP[0] - d0["Pb14"]["L_R0"],
    difference_U_P=LU[0] - LP[0],
    reference=d0["T_R0"],
)
# Independent consistency checks on the retrospective tests.
q = data["quad_oos"]
tlist = []
rs = []
for ll, rr in enumerate([1, 3]):
    for j0 in [None] + D:
        if j0 is None:
            c = M[ll]
            t = dir_["baselines"]["T_R1_S" + str(rr)]
        else:
            c = np.array(j0["history"][rr - 1]["c"])
            t = j0["S" + str(rr)]["T"]
        c1, c2, c3 = V @ c
        tlist.append([c1**2, c2**2, c1 * c2])
        rs.append(t - d0["W35"]["T"] - g @ c)
tlist = np.array(tlist)
fit = np.linalg.lstsq(tlist, rs, rcond=None)[0]
eq(fit, q["coefs_full"], 2e-9)
eq(
    np.linalg.lstsq(tlist[:, [0, 2]], rs, rcond=None)[0],
    np.array(q["coefs_refit_no_c2"])[[0, 2]],
    2e-9,
)
stats["fit"] = fit.tolist()
stats["max_fit_error"] = max(abs(tlist @ fit - rs))
for regime in "PU":
    a = []
    err = []
    for k in ix:
        z = next(x for x in q["rows"] if x["regime"] == regime and x["seed"] == seeds[k])
        v = np.array([z[j] for j in ["actual", "m1_lin", "m2a_drop", "m2b_refit", "m3_full"]])
        e = np.abs(v[1:] - v[0])
        if k:
            a.append(e)
            err.append(abs(R[k]["pairing_diag"]["h1_dot_eps_" + regime] - v[0]))
    stats["mae_" + regime] = np.mean(a, axis=0).tolist()
    stats["obs_mae_" + regime] = np.mean(err)
stats["h1_b"] = R[1]["pairing_diag"]["h1_dot_eps_U"] - R[1]["pairing_diag"]["h1_dot_eps_P"]
stats["constant_mae"] = np.mean(
    [
        abs(z["actual"] - stats["h1_b"])
        for z in q["rows"]
        if z["regime"] == "U" and z["seed"] != "dev_R0"
    ]
)
for r in R[1:]:
    b = r["pairing_diag"]
    eq(b["h1_dot_eps_U"] - b["h1_dot_eps_P"], stats["h1_b"])
emit(
    "stageb",
    [
        r"\begin{table}[t]",
        r"\caption{Development fits to $M$. Errors use the coarse reference ($10^{-3}$), with $E=4q$.}",
        r"\label{tab:stageb}\centering\small",
        r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llrrr@{}}\toprule",
        row(["Round", "Training", "$m$", "$q$", "$E$"]),
        r"\midrule",
        *[
            row(
                [
                    m["model"][1],
                    {"a100_only": "Center", "a050": r"$+0.50$", "a150": r"$+1.50$"}[
                        m["model"][3:]
                    ],
                ]
                + [s(float(m[z]) * 1000, 4) for z in ["common", "differential", "signed_R1"]]
            )
            for m in old["Mscore"]
            if m["model"] != "WP2"
        ],
        r"\bottomrule\end{tabular*}\end{table}",
    ],
)
emit(
    "transfer",
    [
        r"\begin{table}[t]",
        r"\caption{Signed force transfer on the development reference in $10^{-6}$. The first three columns of numbers sum to the last up to rounding.}",
        r"\label{tab:transfer}\centering\small",
        r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}\toprule",
        row(["Fit", r"$E_{LL}$", r"$\delta D_p$", r"$\delta D_\tau$", r"$E_{HH}$"]),
        r"\midrule",
        *[
            row(
                [l]
                + [
                    s(z * 1e6, 1)
                    for z in [
                        d0[n + "35"]["T"] - d0["T_R1"],
                        d0["D_" + n + "_p"] - d0["D_star_p"],
                        d0["D_" + n + "_tau"] - d0["D_star_tau"],
                        d0[n + "14"]["signed_R0"],
                    ]
                ]
            )
            for n, l in zip(["U", "P", "Pa", "Pb"], ["$U$", "$P$", "$P_a$", "$P_b$"])
        ],
        r"\bottomrule\end{tabular*}\end{table}",
    ],
)

# Join by case ID. Missing L endpoints stay missing regardless of H coverage.
supp = here / "supplement"
bundle = here.parent / "v3_repro_bundle"


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def artifact(name):
    folder = bundle if name.startswith("v21_") else supp
    return json.loads((folder / (name + ".json")).read_text(encoding="utf8"))


finger = {
    f.name: digest(f)
    for folder in (supp, bundle)
    for f in sorted(folder.iterdir())
    if f.is_file() and f.suffix in (".py", ".json", ".csv")
}
assert finger["v21_o2_tight_cert_summary.json"].startswith("db28d7a514f48e9a")
assert finger["v21_sst_crossfamily_summary.json"].startswith("93e90c73b6250fbe")
assert finger["v21_sa_incff_full_precision.json"].startswith("085aed0f383154f2")
inc = artifact("v21_sa_incff_full_precision")["cases"]
s0 = "v21_sst_crossfamily_"
ss = artifact(s0 + "summary")
fr = artifact(s0 + "frozen")
pr = artifact(s0 + "prereg")
assert digest(bundle / (s0 + "prereg.json")) == ss["prereg_sha256"] == fr["prereg_sha256"]
assert digest(bundle / (s0 + "frozen.json")) == ss["frozen_sha256"]
assert pr["created_at"] < fr["created_at"] < ss["created_at"]
ev = ss["evals"]
ref = ss["sst_14k_ref"]
gap = ss["cross_family_discrepancy"]
tight = artifact("v21_o2_tight_cert_summary")
stats["input_sha256"] = {
    **finger,
    src.name: digest(src),
    "history.json": digest(here / "history.json"),
}
# The baseline was fitted before the synthetic reference experiments.
w0 = np.array(old["w0"])
work = artifact("wp2_history_extract")["wp2_tr_history"]
eq(work[0]["w"], np.random.default_rng(42).normal(0, 0.05, 22))
for j in [1, 2, 3]:
    eq(work[j]["w"], np.array(work[j - 1]["w"]) + Z @ work[j]["dc"])
    assert work[j]["obs_rms"] < work[j - 1]["obs_rms"] - 1e-5
eq(w0, work[-1]["w"])
eq(old["wref"], w0 + np.random.default_rng(20261223).normal(0, 0.08, 22))
eq(Z[:, 0], np.eye(22)[:, 21])
z3 = np.eye(22)[:, 18]
z3 = z3 - Z[:, :2] @ (Z[:, :2].T @ z3)
eq(z3 / norm(z3), Z[:, 2])
stats["WP2"] = {
    "obs_rms": [o["obs_rms"] for o in work],
    "caps": [o["cap"] for o in work[1:]],
    "max_abs_w": max(abs(w0)),
}
# Reconstruct the O2 margins from changes in the two forces, including drift of the reference.
assert tight["tol_tight"] == 1e-12 and tight["bal_tight"] == 5e-10
ta = tight["arms"]
for k, r in ta.items():
    eq(r["T_nom"], R[5]["T_R0"] if k == "R0" else R[5][k + "14"]["T"])
    dm, dp_ = r["dC_a075"], r["dC_a125"]
    eq(r["T_tight"] - r["T_nom"], 2 * (dp_ - dm))
    eq(r["u_sec"], 2 * abs(dp_ - dm))
    eq(r["u_sum"], 2 * (abs(dp_) + abs(dm)))
    if k != "R0":
        for tt in ("nom", "tight"):
            eq(tight["L_" + tt][k], abs(r["T_" + tt] - ta["R0"]["T_" + tt]))
for name, t in tight["pairwise_cert"].items():
    x, y = name.split("_minus_")
    for tt in ("nom", "tight"):
        eq(t["diff_" + tt], tight["L_" + tt][x] - tight["L_" + tt][y])
    for mode in ("sec", "sum"):
        threshold = 1e-4 + ta[x]["u_" + mode] + ta[y]["u_" + mode] + 2 * ta["R0"]["u_" + mode]
        eq(threshold, t["thresh_" + mode])
        eq(t["margin_" + mode], t["diff_nom"] - threshold)
        assert t["cert_" + mode] and t["margin_" + mode] > 0
stats["O2"] = {
    k: {**v, "drift": v["diff_tight"] - v["diff_nom"]} for k, v in tight["pairwise_cert"].items()
}
# Original SST cap 0.60. M has a coarse evaluation only in that run.
assert set(ev) == set(["W35", "M35", "P35", "U35", "W14", "U14", "P14"])
eq(gap["frac_reduced_pct"], 100 * (1 - gap["rms_eps_sst"] / gap["rms_dy_sst"]))
mode_gap = {}
for k, t in fr["arms"].items():
    x = np.array(t["c_s3"])
    eq(norm(x), 0.6)
    eq(w0 + Z @ x, t["w"])
    assert t["last_accepted_round"] == 3 and t["gate"] == ss["gates"][k]
    gate = t["gate"]
    mm = gate["metrics"]
    eq(mm["rms_train"] / 0.0005, mm["rms_train_over_sigma_y"])
    eq(mm["beta_min_train"] / mm["wp2_beta_min_train"], mm["beta_min_ratio_vs_WP2"])
    assert (
        mm["mu_global"] > 0
        and mm["rms_train_over_sigma_y"] > 3
        and mm["beta_min_ratio_vs_WP2"] < 0.75
    )
    assert not any(
        gate[n] for n in ["deploy", "G1_global_cap_ok", "G2_rms_train_ok", "G3_beta_stability_ok"]
    )
    mode_gap[k] = norm(x - np.array(fr["arms"]["U"]["c_s3"]))
for k, t in [("*", ref)] + list(ev.items()):
    for a_ in ["075", "125"]:
        eq(t["CD_b_" + a_], t["CD_b_p_" + a_] + t["CD_b_tau_" + a_])
    for tag, f1, f2 in [("", "T", "T_R0"), ("p_", "T_p", "Tp_R0"), ("tau_", "T_tau", "Tt_R0")]:
        eq(t[f2 if k == "*" else f1], 2 * (t["CD_b_" + tag + "125"] - t["CD_b_" + tag + "075"]))
    if k == "*":
        continue
    for tag, f1, f2 in [
        ("signed_R0", "T", "T_R0"),
        ("4q_p_R0", "T_p", "Tp_R0"),
        ("4q_tau_R0", "T_tau", "Tt_R0"),
    ]:
        eq(t[tag], t[f1] - ref[f2])
    eq(t["L_R0"], abs(t["signed_R0"]))
    eq(
        t["frms"],
        np.sqrt(np.mean([(t["CD_b_" + e] - ref["CD_b_" + e]) ** 2 for e in ("075", "125")])),
    )
    for val in ["frms", "FF"]:
        eq(t[val + "_ratio"], t[val] / ev["W" + k[1:]][val])
eq(ev["W35"]["IncFF"], ev["W14"]["FF"])
stats["SST"] = dict(
    pressure_share={k: 100 * v["4q_p_R0"] / v["signed_R0"] for k, v in ev.items()},
    distance_to_U=mode_gap,
    cosine_U_P=1 - mode_gap["P"] ** 2 / 0.72,
    U_minus_P=ev["U14"]["L_R0"] - ev["P14"]["L_R0"],
    force_reduction={k: 1 - ev[k + "14"]["L_R0"] / ev["W14"]["L_R0"] for k in "UP"},
)
assert abs(stats["SST"]["U_minus_P"]) < 1e-4
stats["transfer_ranges"] = {"pressure": st(X[1:, 1]), "shear": st(X[1:, 2])}
# Ratios are ratios of means. Endpoint norms are supplied, not reconstructed from raw CFD velocities.
rows = []
for i, r in enumerate(R + [ev]):
    is_sst = i == 7
    if not is_sst:
        t = inc["Dev" if i == 0 else seeds[i]]
        for k in "WUP":
            part = t[k + "35"]
            if not part:
                assert i in [3, 6] and k == "P"
                continue
            for nm in ("inc", "raw"):
                eq(
                    np.mean([part[nm + "_ff_" + aa] for aa in ("a075", "a125")]),
                    part[nm + "_ff_mean"],
                )
            eq(r[k + "35"]["FF"], part["raw_ff_mean"])
            r[k + "35"]["IncFF"] = part["inc_ff_mean"]
        eq(r["W35"]["IncFF"], r["W14"]["FF"])
        for k in "WP":
            if r[k + "35"].get("failed"):
                continue
            for nm, f in [("raw", "FF"), ("inc", "IncFF")]:
                eq(t["ratios"][nm + "_U_over_" + k], r["U35"][f] / r[k + "35"][f])
        for a_ in ["075", "125"]:
            assert t["U35"]["inc_ff_a" + a_] > t["W35"]["inc_ff_a" + a_]
    name = "SST" if is_sst else labels[i]
    vals = {k: r[k + "35"].get("IncFF") for k in "WUP"}
    raw = r["U35"]["FF_ratio"]
    ic = vals["U"] / vals["W"]
    fine = r["U14"]["FF_ratio"]
    assert (ic > 1) == (fine > 1) == (not is_sst) and raw < 1
    delta = (ref["T_R0"] if is_sst else r["T_R0"]) - r["W14"]["T"]
    eq(abs(delta), r["W14"]["L_R0"])
    assert (delta < 0) == (i in [3, 6])
    z = dict(
        label=name,
        delta=delta,
        inc=vals,
        rawUW=raw,
        incUW=ic,
        fineUW=fine,
        relative_error=abs(ic / fine - 1),
        rawUP=r["U35"]["FF"] / r["P35"]["FF"] if vals["P"] else None,
        incUP=vals["U"] / vals["P"] if vals["P"] else None,
        fineUP=r["U14"]["FF"] / r["P14"]["FF"],
        losses={k: r[k].get("L_R0") for k in ["W35", "U35", "P35", "W14", "U14", "P14"]},
    )
    rows.append(z)
stats["validation"] = rows
stats["SA_relative_error"] = st([o["relative_error"] for o in rows[:7]])
# M can be recovered twice using either paired or direct contrasts with the matched fit.
matches = {}
for i in ix[1:]:
    r = R[i]
    z = {}
    for regime in "UP":
        z[regime] = r[regime + "35"]["T"] - r["T_R1"]
        v = next(v for v in q["rows"] if v["regime"] == regime and v["seed"] == seeds[i])
        z["M_from_" + regime] = z[regime] - v["actual"]
    eq(z["M_from_P"], z["M_from_U"])
    z["abs_M_over_U_pct"] = 100 * abs(z["M_from_U"] / z["U"])
    assert z["abs_M_over_U_pct"] < 0.74
    matches[labels[i]] = z
stats["ELL"] = matches
with (supp / "dev_tolerances.csv").open(encoding="utf-8-sig") as fp:
    table = {r["name"]: r for r in csv.DictReader(fp)}
forces = {}
for k, key in [("W", "WP2"), ("P", "corr_a100_only")]:
    e1, e2 = [float(table[key]["C" + a_]) - float(table["R0"]["C" + a_]) for a_ in ["075", "125"]]
    m0 = (e1 + e2) / 2
    q0 = (e2 - e1) / 2
    eq(4 * q0, d0[k + "35"]["signed_R0"])
    eq(math.hypot(m0, q0), d0[k + "35"]["frms"])
    forces[k] = dict(e_minus=e1, e_plus=e2, m=m0, q=q0, rms=math.hypot(m0, q0), sec=4 * q0)
stats["dev_endpoint_check"] = forces
print(
    "IncFF U/W relative error on seven SA cases (min/mean/median/max):", stats["SA_relative_error"]
)
print("SST U-P loss difference:", stats["SST"]["U_minus_P"])


# V3: trace each result to the archived protocol, fits and evaluations.
def locked(suffix):
    return artifact("v21_" + suffix)


def bh(name):
    return digest(bundle / ("v21_" + name + ".json"))


def protocol(key, program, event="prereg"):
    p, f, z = [locked(key + "_" + stage) for stage in (event, "frozen", "summary")]
    assert p["script_sha256"] == digest(bundle / ("ph29_exp3c_v21_" + program + ".py"))
    assert bh(key + "_" + event) == f[event + "_sha256"] == z[event + "_sha256"]
    assert bh(key + "_frozen") == z["frozen_sha256"]
    assert p["created_at"] < f["created_at"] < z["created_at"]
    return p, f["arms"], z


sap, saf, sat = protocol("6seed_multiref", "6seed_multiref_a100")
add, saf3, sat3 = protocol("6seed_s3_supplement", "6seed_s3_supplement", "addendum")
assert add["original_prereg_sha256"] == bh("6seed_multiref_prereg")
assert add["original_summary_sha256"] == bh("6seed_multiref_summary")
assert locked("14k_uc_control_summary")["prereg_sha256"] == bh("14k_uc_control_prereg")
_, fits60, sst60 = protocol("sst_crossfamily", "sst_crossfamily")
p2, fits2, sst2 = protocol("sst_relaxcap", "sst_relaxcap")
assert p2["parent_sst_summary_sha256"] == bh("sst_crossfamily_summary")
assert sst2["sst_14k_ref"] == sst60["sst_14k_ref"]
assert bh("sst_relaxcap_summary").startswith("854d6d316e5824c8")
assert bh("6seed_reference_vectors").startswith("ca4fcb1a1ef4735a")
assert bh("sa_endpoint_s_star").startswith("a3a4da409ff1d435")
eq(
    [
        p2["held_fixed"][k]
        for k in (
            "rounds",
            "step_cap",
            "lambda",
            "fd_step",
            "beta_min_safe",
            "comparison_threshold_abs_secant_loss_diff",
        )
    ],
    [3, 0.35, (0.0005 / 0.15) ** 2, 0.002, 0.1, 0.0001],
)
assert p2["varied_factor"] == {"global_cap_old": 0.60, "global_cap_new": 2.00}
assert len([p for p in bundle.iterdir() if p.suffix in (".py", ".json")]) == 23
a = locked("6seed_reference_vectors")["arrays"]
eq(a["Z"], Z)
eq(a["w0"], w0)
eq(Z.T @ Z, np.eye(3))
rng = np.random.default_rng(sap["rng_seed"])
proj = np.eye(22) - Z @ Z.T
six = {**sat["seeds"], **sat3["seeds"]}
sa_fits = {**saf, **saf3}
assert set(sap["seeds"]) == set(six) == set(seeds[1:])
assert len(sa_fits) == 18


def check_fit(fitted_arm, gate):
    assert fitted_arm["last_accepted_round"] == 3
    eq(fitted_arm["w"], w0 + Z @ fitted_arm["c_s3"])
    v = gate["metrics"]
    eq(v["c_norm"], norm(fitted_arm["c_s3"]))
    eq(v["rms_train_over_sigma_y"], v["rms_train"] / 0.0005, 1e-10)
    eq(v["beta_min_ratio_vs_WP2"], v["beta_min_train"] / v["wp2_beta_min_train"])
    # The archived G1 uses 99.9% of the original 0.60 limit for BOTH SST runs.
    flags = [
        v["c_norm"] < 0.999 * 0.6 and v["mu_global"] == 0,
        v["rms_train_over_sigma_y"] <= 3,
        v["beta_min_ratio_vs_WP2"] >= 0.75,
    ]
    for k, yes in zip(("G1_global_cap_ok", "G2_rms_train_ok", "G3_beta_stability_ok"), flags):
        assert gate[k] == yes
    return "".join(str(int(t)) for t in flags)


ties = {}
for i, name in enumerate(seeds[1:], 1):
    pre_sa = sap["seeds"][name]
    ci = rng.standard_normal(3)
    ci = 0.22 * ci / norm(ci)
    dp = np.zeros(22)
    if name.startswith("out"):
        dp = proj @ rng.standard_normal(22)
        dp = 0.28 * dp / norm(dp)
    eq(Z.T @ dp, np.zeros(3))
    eq(pre_sa["c_star"], ci)
    eq(pre_sa["w_star"], w0 + Z @ ci + dp)
    if i in ix:
        eq(a[name + "_w_star"], pre_sa["w_star"])
    else:
        assert name + "_w_star" not in a
    rec = six[name]
    eq(rec["T_R0"], R[i]["T_R0"])
    for model in "MUP":
        fitted_arm = sa_fits[name + "_" + model]
        check_fit(fitted_arm, rec["gates"][model])
        if i in ix:
            eq(fitted_arm["w"], a[name + "_" + model + "_w"])
            eq(fitted_arm["c_s3"], a[name + "_" + model + "_c"])
    for model in ["W35", "U35", "P35", "W14", "U14", "P14"]:
        rt = rec["evals"][model]
        if rt.get("failed"):
            assert i in (3, 6) and model == "P35" and R[i][model]["failed"]
            continue
        for quantity in ("T", "L_R0", "FF", "frms"):
            eq(rt[quantity], R[i][model][quantity])
        eq(rt["L_R0"], abs(rt["T"] - rec["T_R0"]))
    key = inc[name]["paper_label"]
    ties[key] = {}
    for hill in ("a075", "a125"):
        d0, d1 = [
            inc[name]["U35"][k + hill] ** 2 - inc[name]["W35"][k + hill] ** 2
            for k in ("raw_ff_", "inc_ff_")
        ]
        assert d0 < 0 < d1
        s_star = -d0 / (d1 - d0)
        eq(s_star, locked("sa_endpoint_s_star")[key][hill])
        ties[key][hill] = dict(D0=d0, D1=d1, s=s_star)
assert max((v["s"], k, h) for k, hills in ties.items() for h, v in hills.items())[1:] == (
    "O2",
    "a075",
)
errors34 = []
for d in locked("pressure_shear_decomp").values():
    for g in ("a075", "a125"):
        v = d[g]
        eq(v["CD_b_p"] + v["CD_b_tau"], v["CD_b_tot"])
        errors34.append(
            max(
                abs(v["CD_b_tot"] - v["CD_bottom_logged"]), abs(v["CD_t_tot"] - v["CD_top_logged"])
            )
        )
    for component in ("tot", "p", "tau"):
        eq(
            d["T_" + component],
            2 * (d["a125"]["CD_b_" + component] - d["a075"]["CD_b_" + component]),
        )
assert len(errors34) == 34 and max(errors34) < 9e-15
eq(tight["tol_tight"], 1e-12, 1e-20)
eq(tight["bal_tight"], 5e-10, 1e-20)
ev2 = sst2["evals"]
for nm, rec in sst2["cap60_reference_evals"].items():
    assert rec == ev[nm]
for nm in ("W35", "W14"):
    for k, value in ev[nm].items():
        eq(ev2[nm][k], value)
for nm, record in ev2.items():
    for at in ("075", "125"):
        eq(record["CD_b_" + at], record["CD_b_p_" + at] + record["CD_b_tau_" + at])
    for j in ("", "_p", "_tau"):
        eq(record["T" + j], 2 * (record["CD_b" + j + "_125"] - record["CD_b" + j + "_075"]))
    err = [record["CD_b_" + at] - ref["CD_b_" + at] for at in ("075", "125")]
    signed = 2 * (err[1] - err[0])
    eq(record["L_R0"], abs(signed))
    eq(record["signed_R0"], signed)
    eq(record["T_p"] - ref["Tp_R0"], record["4q_p_R0"])
    eq(record["T_tau"] - ref["Tt_R0"], record["4q_tau_R0"])
    eq(record["4q_p_R0"] + record["4q_tau_R0"], signed)
    eq(record["frms"], norm(err) / np.sqrt(2))
    for field in ["FF", "IncFF"] if nm.endswith("35") else ["FF"]:
        eq(record[field], 0.5 * (record[field + "_075"] + record[field + "_125"]))
    for field in ("frms", "FF"):
        eq(record[field + "_ratio"], record[field] / ev2["W" + nm[1:]][field])
eq(ev2["W35"]["IncFF"], ev2["W14"]["FF"])
geometry = {}
for key, fits, info in [("cap60", fits60, sst60), ("rc", fits2, sst2)]:
    for model in "MUP":
        fitted_arm = fits[model]
        assert fitted_arm["gate"] == info["gates"][model]
        assert check_fit(fitted_arm, fitted_arm["gate"]) == "000"
        if key == "cap60":
            eq(norm(fitted_arm["c_s3"]), 0.60, 2e-8)
            continue
        assert (
            len(fitted_arm["history"]) == 3 and fitted_arm["gate"]["relaxed_global_cap_inactive"]
        )
        last = np.zeros(3)
        for step in fitted_arm["history"]:
            eq(norm(step["c"] - last), 0.35, 1e-10)
            assert step["mu_global"] == 0 and step["mu_step"] > 0 and step["beta_min"] > 0.10
            last = np.array(step["c"])
        eq(last, fitted_arm["c_s3"])
    for i, j in ["UP"] if key == "cap60" else ["UP", "UM", "PM"]:
        first, second = [np.array(fits[k]["c_s3"]) for k in [i, j]]
        cs = float(first @ second / (norm(first) * norm(second)))
        g = dict(cos=cs, angle_deg=math.degrees(math.acos(cs)), l2_diff=norm(first - second))
        tag_ = key + "_" + i + "_vs_" + j
        for k, x in g.items():
            eq(x, sst2["param_geometry"][tag_][k], 1e-9)
        geometry[tag_] = g


def pair_ratios(e, den):
    return [
        e["U" + grid][key] / e[den + grid][key]
        for grid, key in [("35", "FF"), ("35", "IncFF"), ("14", "FF")]
    ]


def order(e, g, k):
    return "".join(sorted("WMUP", key=lambda a: e[a + g][k]))


rankings = [
    order(ev2, g, q)
    for g, q in [("35", "FF"), ("35", "IncFF"), ("14", "FF"), ("14", "L_R0"), ("14", "frms")]
]
assert rankings == ["UMPW", "PMUW", "PMUW", "PMUW", "MPUW"]
rp, rw = pair_ratios(ev2, "P"), pair_ratios(ev2, "W")
sst_detail = dict(
    U_over_P_raw_increment_fine=rp,
    U_over_W_raw_increment_fine=rw,
    U_over_P_relative_error=abs(rp[1] / rp[2] - 1),
    geometry=geometry,
    norm_ratio=geometry["rc_U_vs_P"]["l2_diff"] / geometry["cap60_U_vs_P"]["l2_diff"],
    loss_U_minus_P=ev2["U14"]["L_R0"] - ev2["P14"]["L_R0"],
    P_vs_U=1 - ev2["P14"]["L_R0"] / ev2["U14"]["L_R0"],
    gain_vs_W={k: 1 - ev2[k + "14"]["L_R0"] / ev2["W14"]["L_R0"] for k in "MUP"},
    pressure_share={k: 100 * v["4q_p_R0"] / v["signed_R0"] for k, v in ev2.items()},
    orders=dict(
        zip(["raw", "increment", "fine_velocity", "fine_secant", "fine_force_rms"], rankings)
    ),
)
sst_detail["secant_accounting"] = {}
for k in "WMUP":
    low_e = ev2[k + "35"]["T"] - ref["T_R1_sst"]
    change = ev2[k + "14"]["T"] - ev2[k + "35"]["T"] - (ref["T_R0"] - ref["T_R1_sst"])
    eq(low_e + change, ev2[k + "14"]["signed_R0"])
    sst_detail["secant_accounting"][k] = {"E_LL": low_e, "delta_D": change, "E_HH": low_e + change}
stats["relaxed_SST"] = sst_detail
stats["endpoint_ties"] = ties
stats["checks"] = dict(
    sa_vectors=6,
    sa_fits=18,
    sst_fits=6,
    dev_endpoints=34,
    largest_wall_integral_discrepancy=max(errors34),
)
print("V3 checks: 6 SA references, 24 fits, 12 ties, 34 development endpoints and both SST caps.")
print("Raw, increment and fine ratios for U/P with cap 2:", rp)


def latex_table(name, lbl, caption, align, lines, wide=True, space="3.5pt"):
    env = "table*" if wide else "table"
    width = r"\textwidth" if wide else r"\columnwidth"
    emit(
        name,
        [
            r"\begin{" + env + "}[t]",
            r"\caption{" + caption + r"}\label{tab:" + lbl + "}",
            r"\centering\small\setlength{\tabcolsep}{" + space + "}",
            r"\begin{tabular*}{" + width + r"}{@{\extracolsep{\fill}}" + align + r"@{}}\toprule",
            *lines,
            r"\bottomrule\end{tabular*}\end{" + env + "}",
        ],
    )


def number(v, n):
    return fmt(v, n) if v is not None else "---"


def tag(i):
    return lab(i) if i < 7 else ("SST 0.6" if i == 7 else "SST 2.0")


# Both SST rows use one reference. Leave the original eight-case summaries intact.
new_rows = rows + [
    dict(
        label="SST 2.00",
        delta=rows[-1]["delta"],
        inc={k: ev2[k + "35"]["IncFF"] for k in "WUP"},
        rawUW=rw[0],
        incUW=rw[1],
        fineUW=rw[2],
        relative_error=abs(rw[1] / rw[2] - 1),
        rawUP=rp[0],
        incUP=rp[1],
        fineUP=rp[2],
        losses={k: v["L_R0"] for k, v in ev2.items()},
    )
]
stats["SST_both_caps"] = [dict(new_rows[7], label="SST 0.60"), new_rows[-1]]
a6 = [
    r"&\multicolumn{3}{c}{Increment error on $L$}&\multicolumn{3}{c}{Velocity ratio $U/W$}&\multicolumn{3}{c}{Velocity ratio $U/P$}&&\multicolumn{2}{c}{Tie $s_\star$}\\",
    r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){12-13}",
    row(
        [
            "Case",
            "$W$",
            "$U$",
            "$P$",
            "Raw",
            "Incr.",
            "Fine",
            "Raw",
            "Incr.",
            "Fine",
            r"Diff. (\%)",
            r"$\alpha_-$",
            r"$\alpha_+$",
        ]
    ),
    r"\midrule",
]
for i, it in enumerate(new_rows):
    if i == 7:
        a6.append(r"\midrule")
    t = ties.get(it["label"], {})
    a6.append(
        row(
            [tag(i)]
            + [number(it["inc"][j], 6) for j in "WUP"]
            + [fmt(it[j], 4) for j in ("rawUW", "incUW", "fineUW")]
            + [
                number(it[j], 4 if i >= 7 or j == "rawUP" else 2)
                for j in ("rawUP", "incUP", "fineUP")
            ]
            + [fmt(it["relative_error"] * 100, 2)]
            + [fmt(t[k]["s"], 4) if t else "---" for k in ("a075", "a125")]
        )
    )
latex_table(
    "increments",
    "inc",
    r"Velocity errors and $U/W$ ties. Diff. is the absolute relative error of the increment ratio $U/W$ against its fine value.",
    "l" + "r" * 12,
    a6,
    space="1.9pt",
)

# Select on the two-hill velocity score BEFORE looking up the force loss.
def replay(key, ids, pool):
    fixed = "W" if pool == "WU" else "P"
    choices = {}
    for method in ("raw", "increment", "fixed"):
        winners = []
        for i in ids:
            result = R[i] if i < 7 else (ev if i == 7 else ev2)
            if method == "fixed":
                x = fixed
            else:
                field = "FF" if method == "raw" else "IncFF"
                x = min(pool, key=lambda a: result[a + "35"][field])
            winners.append((x, result[x + "14"]["L_R0"]))
        assert len(set(x for x, _ in winners)) == 1
        choices[method] = {
            "chosen": winners[0][0],
            "mean_LH": float(np.mean([y for _, y in winners])),
        }
    stats.setdefault("decisions", {})[key] = choices
    return ["$" + v["chosen"] + r"$\, " + fmt(v["mean_LH"], 5) for v in choices.values()]


d1 = replay("WU_SA", range(1, 7), "WU")
d2 = replay("WU_SST60", [7], "WU")
d3 = replay("WUP_SA", ix[1:], "WUP")
d4 = replay("WUP_SST60", [7], "WUP")
d5 = replay("WUP_SST200", [8], "WUP")
d4[1] = d4[1].replace("$U$", r"$U^{\dagger}$")


def stack(a, b):
    return r"\shortstack[r]{" + a + r"\\" + b + "}"


decisionrows = [
    row(["Pool and test", "Raw", "Increment", "Fixed"]),
    r"\midrule",
    row([r"$WU$, SA (6)"] + d1),
    row([r"$WU$, SST 0.6"] + d2),
    r"\midrule",
    row([r"$WUP$, SA (4)"] + d3),
    row([r"\shortstack[r]{$WUP$, SST 0.6\\SST 2.0}"] + [stack(a, b) for a, b in zip(d4, d5)]),
]
latex_table(
    "decisions",
    "decide",
    r"Velocity-based choices and mean fine secant loss $L_H$. Fixed keeps $W$ or always takes $P$ if offered. The last row gives both SST caps. The dagger flags a near tie.",
    "lrrr",
    decisionrows,
    False,
    "1.65pt",
)

# A10. Pressure and shear are signed. List signed error and its absolute value separately.
a10 = [
    r"&\multicolumn{2}{c}{Velocity}&\multicolumn{2}{c}{Steeper hill}&\multicolumn{2}{c}{Gentler hill}&\multicolumn{2}{c}{Secant}&\multicolumn{4}{c}{Error relative to fine SST}\\",
    r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-13}",
    row(
        [
            "Model",
            r"$\FF_g$",
            r"$\Inc_L$",
            r"$C_{b,p}$",
            r"$C_{b,\tau}$",
            r"$C_{b,p}$",
            r"$C_{b,\tau}$",
            r"$T_p$",
            r"$T_\tau$",
            r"$4q$",
            r"$L_g$",
            r"$p$ (\%)",
            r"$\RMS_F$",
        ]
    ),
    r"\midrule",
]
for g, idx in [("L", "35"), ("H", "14")]:
    if g == "H":
        a10.append(r"\midrule")
    for k in "WMUP":
        t = ev2[k + idx]
        a10.append(
            row(
                ["$" + k + "_" + g + "$", fmt(t["FF"], 6), number(t.get("IncFF"), 6)]
                + [
                    fmt(t["CD_b_" + y + "_" + at], 6)
                    for at in ("075", "125")
                    for y in ("p", "tau")
                ]
                + [
                    fmt(t["T_p"], 6),
                    fmt(t["T_tau"], 6),
                    s(t["signed_R0"], 6),
                    fmt(t["L_R0"], 6),
                    fmt(sst_detail["pressure_share"][k + idx], 1),
                    fmt(t["frms"], 6),
                ]
            )
        )
a10.extend(
    [
        r"\midrule",
        row(
            [
                "Fit",
                r"$\|c_1\|$",
                r"$\|c_2\|$",
                r"$\|c_3\|$",
                r"$c_{3,1}$",
                r"$c_{3,2}$",
                r"$c_{3,3}$",
                r"$10^3\mu_s$",
                r"$\mu_g$",
                r"$\RMS/\sigma_y$",
                r"$\beta_{\min}$",
                r"$\beta_{\min}/\beta_W$",
                r"$G_1G_2G_3$",
            ]
        ),
        r"\midrule",
    ]
)
for k, fit in fits2.items():
    mm = fit["gate"]["metrics"]
    a10.append(
        row(
            ["$" + k + "$"]
            + [fmt(a_["c_norm"], 5) for a_ in fit["history"]]
            + [s(x, 5) for x in fit["c_s3"]]
            + [
                fmt(1e3 * fit["last_mu_step"], 3),
                fmt(fit["last_mu_global"], 0),
                fmt(mm["rms_train_over_sigma_y"], 2),
                fmt(mm["beta_min_train"], 4),
                fmt(mm["beta_min_ratio_vs_WP2"], 4),
                check_fit(fit, fit["gate"]),
            ]
        )
    )
latex_table(
    "relaxed",
    "relaxed",
    r"SST at cap 2.00. Pressure share is relative to signed error $4q$. Below the loads are norms by round, final coordinates, multipliers and training checks. $G_1$ uses the original 0.60 limit even though the 2.00 constraint is inactive.",
    "l" + "r" * 12,
    a10,
    space="1.15pt",
)


mainrows = [
    r"& &\multicolumn{3}{c}{Velocity $U/W$}&\multicolumn{2}{c}{Velocity $U/P$}&\multicolumn{3}{c}{Coarse loss $L_L$}&\multicolumn{3}{c}{Fine loss $L_H$}\\",
    r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}",
    row(
        [
            "Case",
            r"$\delta_\star$",
            "Raw",
            "Incr.",
            "Fine",
            "Raw",
            "Fine",
            "$W$",
            "$U$",
            "$P$",
            "$W$",
            "$U$",
            "$P$",
        ]
    ),
    r"\midrule",
]
for i, it in enumerate(new_rows):
    if i in (1, 4, 7):
        mainrows.append(r"\midrule")
    mainrows.append(
        row(
            [tag(i), s(it["delta"], 5)]
            + [fmt(it[j], 3) for j in ["rawUW", "incUW", "fineUW"]]
            + [number(it["rawUP"], 4 if i == 7 else 3), fmt(it["fineUP"], 4 if i >= 7 else 2)]
            + [number(it["losses"][key], 5) for key in ["W35", "U35", "P35", "W14", "U14", "P14"]]
        )
    )
latex_table(
    "table2_main_results",
    "main_results",
    r"Center-only, equal-budget fits ($\alpha=1$, three rounds). SST rows vary the cap on one reference. $\delta_\star$ is the signed fine reference shift from $W$. Raw and Incr. use coarse predictions. Fine uses frozen weights on $H$. Ratios below one favor $U$. Both secant losses use the fine reference. Daggers mark stalled coarse pairs. Table~\ref{tab:match} gives matched-target controls.",
    "l" + "r" * 12,
    mainrows,
    space="1.8pt",
)
quad = [
    r"& & &\multicolumn{2}{c}{Before retraining}&\multicolumn{4}{c}{Using fitted coordinates}&\multicolumn{2}{c}{Absolute error}\\",
    r"\cmidrule(lr){4-5}\cmidrule(lr){6-9}\cmidrule(lr){10-11}",
    row(
        [
            "Fit",
            "Case",
            "Actual",
            "Constant",
            "Obs.",
            "Linear",
            "Drop",
            "Refit",
            "Full",
            "Linear",
            "Full",
        ]
    ),
    r"\midrule",
]
for regime in "PU":
    cbase = 0.0 if regime == "P" else stats["h1_b"]
    errs = []
    for k in ix:
        z = next(t for t in q["rows"] if t["regime"] == regime and t["seed"] == seeds[k])
        val = z["actual"]
        predicted = R[k]["pairing_diag"]["h1_dot_eps_" + regime] if k else None
        alg = [cbase, predicted, z["m1_lin"], z["m2a_drop"], z["m2b_refit"], z["m3_full"]]
        if k:
            errs.append(abs(np.array(alg) - val))
        quad.append(
            row(
                ["$" + regime + "$", labels[k]]
                + [s(t * 1000, 3) if t else ("0" if t == 0 else "---") for t in [val] + alg]
                + [fmt(abs(alg[j] - val) * 1000, 3) for j in (2, 5)]
            )
        )
    means = np.mean(errs, axis=0)
    eq(means[2:], stats["mae_" + regime])
    eq(means[1], stats["obs_mae_" + regime])
    stats["constant_mae_" + regime] = means[0]
    quad.append(row(["MAE", "Four", "---"] + [fmt(m * 1000, 3) for m in means] + ["---", "---"]))
    if regime == "P":
        quad.append(r"\midrule")
latex_table(
    "tableA1_quadratic_oos",
    "quad_oos",
    r"Shifts from $M$ at round three ($10^{-3}$). Mean absolute errors (MAEs) use the four complete SA tests.",
    "ll" + "r" * 9,
    quad,
)
controls = [row(["Case", "$M$", "$U$", "$P$", r"$100|M/U|$"]), r"\midrule"]
for lab_, v in matches.items():
    controls.append(
        row(
            [lab_]
            + [s(v[j] * 1000, 4) for j in ["M_from_U", "U", "P"]]
            + [fmt(v["abs_M_over_U_pct"], 3)]
        )
    )
latex_table(
    "matched",
    "match",
    r"Signed same-grid errors $E_{LL}$ ($10^{-3}$) and their absolute percentage ratio for $M$ versus $U$.",
    "lrrrr",
    controls,
    False,
    "2pt",
)
srows = [
    r"&\multicolumn{3}{c}{Steeper hill, $\alpha=0.75$}&\multicolumn{3}{c}{Gentler hill, $\alpha=1.25$}&\multicolumn{3}{c}{Secant}&\\",
    r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
    row(
        [
            "Model",
            r"$C_{b,p}$",
            r"$C_{b,\tau}$",
            "$C_b$",
            r"$C_{b,p}$",
            r"$C_{b,\tau}$",
            "$C_b$",
            "$T_p$",
            r"$T_\tau$",
            "$T$",
            r"$p$ (\%)",
        ]
    ),
    r"\midrule",
]
for nm, aa in [("SST", ref)] + [
    (nm, ev[nm]) for nm in ("W35", "M35", "U35", "P35", "W14", "U14", "P14")
]:
    nam = (
        "SST $H$" if nm == "SST" else "$" + nm[0] + "_" + ("L" if nm.endswith("35") else "H") + "$"
    )
    if nm in ["W35", "W14"]:
        srows.append(r"\midrule")
    ks = ["Tp_R0", "Tt_R0", "T_R0"] if nm == "SST" else ["T_p", "T_tau", "T"]
    srows.append(
        row(
            [nam]
            + [fmt(aa["CD_b_" + y + at], 6) for at in ("075", "125") for y in ("p_", "tau_", "")]
            + [fmt(aa[j], 6) for j in ks]
            + [fmt(stats["SST"]["pressure_share"][nm], 1) if nm != "SST" else "---"]
        )
    )
latex_table(
    "sst_endpoints",
    "sstp",
    r"SST at cap 0.60. Forces and pressure shares against fine SST. The coarse reference secant is $-0.052168$.",
    "l" + "r" * 10,
    srows,
    True,
    "2.0pt",
)
grows = [
    row(
        [
            "Fit",
            r"$\|c\|$",
            r"$\mu_g$",
            r"$\RMS/\sigma_y$",
            r"$\beta_{\min}/\beta_W$",
            r"$G_1G_2G_3$",
        ]
    ),
    r"\midrule",
]
for k in "MUP":
    mm = fr["arms"][k]["gate"]["metrics"]
    grows.append(
        row(
            [
                "$" + k + "$",
                fmt(mm["c_norm"], 2),
                fmt(mm["mu_global"], 3),
                fmt(mm["rms_train_over_sigma_y"], 2),
                fmt(mm["beta_min_ratio_vs_WP2"], 3),
                check_fit(fr["arms"][k], ss["gates"][k]),
            ]
        )
    )
grows.extend(
    [
        r"\midrule",
        row(["Fit", r"$\FF_L$", r"$\Inc_L$", r"$\FF_H$", r"$\RMS_{F,H}$", r"$L_H$"]),
        r"\midrule",
    ]
)
for k in "WMUP":
    low = ev[k + "35"]
    high = ev.get(k + "14", {})
    grows.append(
        row(
            ["$" + k + "$", fmt(low["FF"], 6), fmt(low["IncFF"], 6)]
            + [number(high.get(j), 6) for j in ("FF", "frms", "L_R0")]
        )
    )
latex_table(
    "sst_gates",
    "sstg",
    r"SST checks and errors at cap 0.60. $\beta_W$ is the baseline minimum. Zero denotes rejection.",
    "lrrrrr",
    grows,
    False,
    "1.2pt",
)

tightrows = [
    row(["Arm", r"$T_{\rm nom}$", r"$T_{\rm tight}$", r"$u_{\rm sec}$", r"$u_{\rm sum}$"]),
    r"\midrule",
]
for name, r in ta.items():
    tightrows.append(
        row(
            [
                "Ref." if name == "R0" else "$" + name + "$",
                fmt(r["T_nom"], 9),
                fmt(r["T_tight"], 9),
                fmt(1e9 * r["u_sec"], 3),
                fmt(1e9 * r["u_sum"], 3),
            ]
        )
    )
tightrows.extend(
    [
        r"\midrule",
        row(["Gap", "Nominal", "Tight", r"$m_{\rm sec}$", r"$m_{\rm sum}$"]),
        r"\midrule",
    ]
)
for name, r in stats["O2"].items():
    tightrows.append(
        row(
            [
                "$" + name.replace("_minus_", "-") + "$",
                fmt(r["diff_nom"], 9),
                fmt(r["diff_tight"], 9),
                fmt(r["margin_sec"] * 1000, 5),
                fmt(r["margin_sum"] * 1000, 5),
            ]
        )
    )
latex_table(
    "o2",
    "tight",
    r"O2 secants and loss gaps. Rightmost columns give sensitivities $u$ ($10^{-9}$) and margins $m$ ($10^{-3}$).",
    "lrrrr",
    tightrows,
    False,
    "1.8pt",
)

# Compact related controls side by side using standard ACM captions and type sizes.
a2 = [
    r"&\multicolumn{2}{c}{Velocity $P/W$}&\multicolumn{2}{c}{Force RMS on $H$}&\multicolumn{2}{c}{$p$ share (\%)}\\",
    r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
    row(["Case", "$L$", "$H$", "$U/W$", "$P/W$", "$L$", "$H$"]),
    r"\midrule",
]
for i in range(7):
    a2.append(
        row(
            [lab(i)]
            + [
                fmt(get(x + b, y)[i], 4)
                for x, b, y in [
                    ("P", "35", "FF_ratio"),
                    ("P", "14", "FF_ratio"),
                    ("U", "14", "frms_ratio"),
                    ("P", "14", "frms_ratio"),
                ]
            ]
            + [fmt(pgL[i], 2), fmt(pgH[i], 2)]
        )
    )
latex_table(
    "auxscores",
    "supp",
    r"Errors relative to $W$ on each grid and pressure shares of the signed error of $U$.",
    "lrrrrrr",
    a2,
    False,
    "1.45pt",
)
a4 = [
    row(
        [
            "Case",
            r"$r_d$(\%)",
            r"$\|c_P\|$",
            r"$r_U$",
            r"$r_P$",
            r"$\beta_U$",
            r"$\beta_P$",
            r"Lost",
        ]
    ),
    r"\midrule",
]
for i, r in enumerate(R[1:], 1):
    p = r["pairing_diag"]
    u = r["gates"]["U"]["metrics"]
    m = r["gates"]["P"]["metrics"]
    a4.append(
        row(
            [
                lab(i),
                fmt(100 * p["frac_reduced"], 2),
                fmt(m["c_norm"], 3),
                fmt(u["rms_train_over_sigma_y"], 2),
                fmt(m["rms_train_over_sigma_y"], 2),
                fmt(u["beta_min_ratio_vs_WP2"], 3),
                fmt(m["beta_min_ratio_vs_WP2"], 3),
                fmt(Lg[i - 1] - LP[i]),
            ]
        )
    )
latex_table(
    "training_checks",
    "gate",
    r"Training checks. $r_X$ is residual RMS in $\sigma_y$ units, $\beta_X$ the relative minimum. Lost gives the gain forfeited under $G_1$.",
    "lrrrrrrr",
    a4,
    False,
    "1.45pt",
)


def as_panel(t, ratio):
    p = tab / (t + ".tex")
    txt = p.read_text(encoding="utf8")
    txt = (
        txt.replace(r"\begin{table}[t]", r"\begin{minipage}[t]{" + ratio + r"\textwidth}")
        .replace(r"\end{table}", r"\end{minipage}")
        .replace(r"\columnwidth", r"\linewidth")
    )
    p.write_text(txt, encoding="utf8")


for name, rr in [
    ("auxscores", ".492"),
    ("stageb", ".476"),
    ("training_checks", ".512"),
    ("matched", ".456"),
    ("sst_gates", ".463"),
    ("o2", ".51"),
]:
    as_panel(name, rr)

# Group related appendix tables in standard ACM two-column floats.
for table_file in ("tableA1_quadratic_oos", "increments", "sst_endpoints", "relaxed"):

    path = tab / (table_file + ".tex")
    content = path.read_text(encoding="utf8")
    content = content.replace(r"\begin{table*}[t]", r"\begin{minipage}{\textwidth}")
    content = content.replace(r"\end{table*}", r"\end{minipage}")
    path.write_text(content, encoding="utf8")


(dest / "arithmetic.json").write_text(
    json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf8"
)
print("All summary checks passed. Output directory:", dest)

# Hill profile from the project's ph29_geom.py. Lengths below are in hill heights.
def hill_profile_base(x0):
    """Exact baseline periodic hill height h(x0)/H from hillShape.py."""
    x_mm = np.asarray(x0, dtype=float) * 28.0
    xm = np.where(x_mm > 126.0, 252.0 - x_mm, x_mm)
    h = np.zeros_like(xm)

    m0 = (xm >= 0.0) & (xm < 9.0)
    m1 = (xm >= 9.0) & (xm < 14.0)
    m2 = (xm >= 14.0) & (xm < 20.0)
    m3 = (xm >= 20.0) & (xm < 30.0)
    m4 = (xm >= 30.0) & (xm < 40.0)
    m5 = (xm >= 40.0) & (xm <= 54.0)

    h[m0] = np.minimum(
        28.0, 28.0 + 6.775070969851e-3 * xm[m0] ** 2 - 2.124527775800e-3 * xm[m0] ** 3
    )
    h[m1] = (
        2.507355893131e1
        + 9.754803562315e-1 * xm[m1]
        - 1.016116352781e-1 * xm[m1] ** 2
        + 1.889794677828e-3 * xm[m1] ** 3
    )
    h[m2] = (
        2.579601052357e1
        + 8.206693007457e-1 * xm[m2]
        - 9.055370274339e-2 * xm[m2] ** 2
        + 1.626510569859e-3 * xm[m2] ** 3
    )
    h[m3] = (
        4.046435022819e1
        - 1.379581654948e0 * xm[m3]
        + 1.945884504128e-2 * xm[m3] ** 2
        - 2.070318932190e-4 * xm[m3] ** 3
    )
    h[m4] = (
        1.792461334664e1
        + 8.743920332081e-1 * xm[m4]
        - 5.567361123058e-2 * xm[m4] ** 2
        + 6.277731764683e-4 * xm[m4] ** 3
    )
    h[m5] = np.maximum(
        0.0,
        5.639011190988e1
        - 2.010520359035e0 * xm[m5]
        + 1.644919857549e-2 * xm[m5] ** 2
        + 2.674976141766e-5 * xm[m5] ** 3,
    )
    return h / 28.0


import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as pl
from matplotlib import ticker
from matplotlib.font_manager import fontManager

mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.family": "Times New Roman"
        if any(x.name == "Times New Roman" for x in fontManager.ttflist)
        else "DejaVu Serif",
        "font.size": 8.2,
        "axes.labelsize": 8.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "font.weight": "bold",
        "mathtext.fontset": "stix",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.64,
        "xtick.major.size": 2.3,
        "ytick.major.size": 2.3,
        "xtick.major.pad": 2.6,
        "ytick.major.pad": 2.4,
        "legend.frameon": False,
        "axes.unicode_minus": True,
        "axes.axisbelow": True,
    }
)
blue = "#006BAB"
orange = "#B44A13"
coal = "#193449"
slate = "#627587"
teal = "#008275"
line = "#C9D4DF"
grid = "#DAE2E8"
pale = "#D0E7F2"
mpl.rcParams.update(
    {
        "text.color": coal,
        "axes.labelcolor": coal,
        "axes.edgecolor": slate,
        "xtick.color": coal,
        "ytick.color": coal,
    }
)


def canvas(h=2.05):
    return pl.figure(figsize=(7, h), facecolor="white")


def title(f, x, s):
    f.text(x, 0.985, s, va="top", ha="left", size=9.45, weight="bold")


def save(f, fn):
    f.canvas.draw()
    ren = f.canvas.get_renderer()
    for t in f.findobj(mpl.text.Text):
        if t.get_text() and t.get_visible() and t in f.texts:
            box = t.get_window_extent(ren)
            assert (
                box.xmin >= -1
                and box.ymin >= -1
                and box.xmax < f.bbox.xmax + 1
                and box.ymax < f.bbox.ymax + 1
            ), t.get_text()
    f.savefig(figs / (fn + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    pl.close(f)


def lg(ax, n, y=1.007, sz=7.8):
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, y),
        borderaxespad=0,
        handlelength=1.18,
        handletextpad=0.36,
        columnspacing=1.05,
        fontsize=sz,
        ncol=n,
        borderpad=0.08,
    )


def ticks(ax):
    ax.set_xlim(-0.5, 6.5)
    ax.set_xticks(range(7), ["Dev", "I1", "I2", r"I3$^\dagger$", "O1", "O2", r"O3$^\dagger$"])
    ax.axvline(0.5, color=slate, ls=(0, (2, 2)), lw=0.6)
    ax.tick_params(axis="x", length=0, pad=4)


def key(z):
    return [labels[k] for k in z]


f = canvas(2.44)
title(f, 0.008, "(a)  Periodic hills")
title(f, 0.277, "(b)  Velocity error, U relative to W")
title(f, 0.672, "(c)  Fine-grid force error")
for i, al in enumerate([1.0, 0.75, 1.25]):
    ax = f.add_axes([0.012, 0.620 - i * 0.270, 0.206, 0.183])
    Lx = 108 / 28 * al + 36 / 7

    def bot(x):
        return hill_profile_base(np.minimum(x, Lx - x) / al)

    x = np.linspace(0, Lx, 501)
    y = bot(x)
    ax.set_xlim(-0.1, 10.2)
    ax.set_ylim(-0.14, 3.20)
    ax.fill_between(x, y, 3.036, color="#EAF4F7" if not i else "#EDF1F4")
    ax.plot(x, y, color=blue if not i else coal, lw=1.1)
    ax.plot([0, Lx], [3.036, 3.036], color=slate, lw=0.72)
    ax.vlines([0, Lx], 1, 3.036, color=slate, ls="--", lw=0.46)
    if i == 0:
        for a in [0.1, 0.25, 0.5, 0.75]:
            xx = a * Lx
            lo = bot(np.array([xx]))[0]
            ax.scatter(
                [xx] * 10,
                lo + np.linspace(0.05, 0.90, 10) * (3.036 - lo),
                s=1.6,
                ec="none",
                c=orange,
                zorder=5,
            )
    ax.text(
        0.015,
        1.028,
        ("Train" if not i else "Held out") + r"    $\alpha=" + format(al, ".2f") + "$",
        transform=ax.transAxes,
        fontsize=7.85,
        color=blue if not i else coal,
        va="bottom",
    )
    ax.axis("off")


def row_axis(left, width):
    ax = f.add_axes([left, 0.14, width, 0.637])
    ax.set_xscale("log")
    ax.set_ylim(8.5, -0.5)
    ax.set_yticks(np.arange(9), [tag(k) for k in range(9)])
    ax.tick_params(axis="y", length=0, pad=2, labelsize=7.2)
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.grid(axis="x", color=grid, lw=0.5)
    ax.spines["left"].set_visible(False)
    for k in [0, 7, 8]:
        ax.axhspan(k - 0.49, k + 0.49, color="#F0F5F7", zorder=0)
    for k in range(1, 7):
        ax.axhline(k, color=grid, lw=0.42, zorder=0)
    return ax


ax = row_axis(0.303, 0.294)
ax.set_xlim(0.18, 6.5)
ax.set_xticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
ax.axvline(1, color=coal, ls="--", lw=0.9)
for j, z in enumerate(new_rows):
    ax.plot([z["rawUW"], z["fineUW"]], [j, j], c="#A1B1B9", lw=0.85, zorder=1)
for key_, name, col, mark, offset in [
    ("rawUW", "Raw", orange, "o", 0),
    ("incUW", "Increment", teal, "^", -0.16),
    ("fineUW", "Fine", blue, "s", 0.16),
]:
    ax.scatter(
        [r[key_] for r in new_rows],
        np.arange(9) + offset * np.array([1] * 7 + [1.66, 1.45]),
        label=name,
        color=col,
        s=19,
        marker=mark,
        ec="white",
        lw=0.26,
        zorder=4,
    )
lg(ax, 3, 1.05, 7.7)
ax = row_axis(0.692, 0.295)
ax.set_xlim(0.000155, 0.246)
ax.set_xticks([0.001, 0.01, 0.1], [r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$"])
for j, z in enumerate(new_rows):
    vals = [z["losses"][k + "14"] for k in "WUP"]
    ax.plot([min(vals), max(vals)], [j, j], c="#A1B1B9", lw=0.86, zorder=1)
for ch, col, mark, offset in [
    ("W", slate, "D", 0.14),
    ("U", orange, "o", -0.19),
    ("P", blue, "s", 0.16),
]:
    ax.scatter(
        [r["losses"][ch + "14"] for r in new_rows],
        np.arange(9) + offset,
        label=ch,
        color=col,
        s=18,
        marker=mark,
        ec="white",
        lw=0.25,
        zorder=4,
    )
lg(ax, 3, 1.05, 7.7)
save(f, "fig1_teaser_misranking")

f = canvas(1.99)
title(f, 0.006, "(a)  Why U appears better on the coarse grid")
title(f, 0.52, "(b)  Where the fine-grid force gap arises")
y = np.arange(5)
ax = f.add_axes([0.057, 0.236, 0.413, 0.538])
ax.grid(axis="x", color=grid, lw=0.45)
ax.set_xlim(-1.98, 1.15)
ax.set_ylim(4.52, -0.52)
ax.set_yticks(y, key(ix))
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.axvline(0, color=coal, lw=0.7)
ax.barh(y - 0.14, CT[:, 0], height=0.36, color="#EEB185", edgecolor=orange, lw=0.75, label="Model")
ax.barh(
    y - 0.14, CT[:, 1], height=0.36, color="#99CDE6", edgecolor=blue, lw=0.75, label="Cross term"
)
ax.scatter(CT[:, 2], y + 0.232, marker="D", color=coal, s=13, label="Net", zorder=4)
ax.set_xticks([-1.5, -1, -0.5, 0, 0.5, 1])
ax.set_xlabel(r"Squared error difference / $\|d\|_\omega^2$", labelpad=1.8)
lg(ax, 3, 1.035)
ax = f.add_axes([0.568, 0.236, 0.419, 0.538])
ax.set_xlim(0, 54.8)
ax.set_ylim(4.52, -0.52)
ax.grid(axis="x", color=grid, lw=0.45)
ax.set_yticks(y, key(ix))
ax.tick_params(axis="y", length=0)
left = np.zeros(5)
for k, l, c, e in [
    (0, "Before transfer", "#ACC3D6", slate),
    (1, "Pressure", "#D8793E", orange),
    (2, "Shear", teal, teal),
]:
    ax.barh(y, X[:, k] * 1e3, 0.56, left=left, color=c, edgecolor=e, lw=0.5, label=l)
    left += X[:, k] * 1e3
for j, m0 in enumerate(pre):
    ax.text(left[j] + 0.68, y[j], format(m0, ".1%"), fontsize=7.48, va="center")
ax.set_xticks(np.arange(0, 51, 10))
ax.set_xlabel(r"Signed gap  $T_H(U)-T_H(P)$  ($10^{-3}$)", labelpad=1.8)
lg(ax, 3, 1.035, 7.5)
save(f, "fig2_mechanism_crossterm_3seg")
f = canvas(1.99)
title(f, 0.008, "(a)  Signed error of U on the fine grid")
title(f, 0.521, "(b)  Transfer of P relative to its reference")
ax = f.add_axes([0.064, 0.185, 0.41, 0.576])
ticks(ax)
ax.grid(axis="y", color=grid, lw=0.45)
ax.axhline(0, color=coal, lw=0.7)
for v, c, e, sn in [
    (get("U14", "4q_p_R0"), "#E9A578", orange, "Pressure"),
    (get("U14", "4q_tau_R0"), "#6FBCB1", teal, "Shear"),
]:
    ax.bar(range(7), v * 1e3, width=0.58, color=c, ec=e, lw=0.72, label=sn)
ax.scatter(range(7), LU * 1e3, s=55, marker="_", lw=1.75, c=coal, label="Total", zorder=5)
ax.set_yticks([0, 20, 40, 60])
ax.set_ylim(-6, 61)
ax.set_ylabel(r"Signed secant error ($10^{-3}$)", labelpad=1.5)
lg(ax, 3, 1.035)
ax = f.add_axes([0.590, 0.185, 0.398, 0.576])
ax.axhline(0, color=slate, lw=0.65)
ax.axhspan(-0.05, 0.05, color="#D8F0E9")
ax.axvline(2.5, color=slate, ls=(0, (2, 2)), lw=0.65)
ax.grid(axis="y", color=grid, lw=0.45)
ax.set_ylim(-2, 0.27)
ax.bar(
    np.arange(7) - 0.14,
    DP[:, 0] * 1e3,
    0.41,
    ec=blue,
    color="#99CDE6",
    lw=0.7,
    label=r"Pressure $\delta D_p$",
)
ax.scatter(
    np.arange(7) + 0.14,
    DP[:, 1] * 1e3,
    s=16,
    c=teal,
    marker="D",
    label=r"Shear $\delta D_\tau$",
    zorder=5,
)
ax.set_xticks(range(7), ["Dev", r"Dev $P_a$", r"Dev $P_b$", "I1", "I2", "O1", "O2"])
ax.set_ylabel(r"Transfer error ($10^{-3}$)", labelpad=1.2)
ax.set_xlim(-0.56, 6.54)
ax.tick_params(axis="x", length=0, pad=4)
lg(ax, 2, 1.035)
save(f, "fig3_pressure_shear_transfer")
f = canvas(2.02)
title(f, 0.008, "(a)  Direction changes the force response")
title(f, 0.516, "(b)  Gain lost by rejecting boundary hits")
ax = f.add_axes([0.059, 0.19, 0.405, 0.56])
ax.axhline(0, color=slate, lw=0.72)
ax.grid(axis="y", color=grid, lw=0.45)
for i, j, name, fc, ec in [
    (0, 0, "Linear", "#ABB9C3", slate),
    (1, 1, "Round 1", "#E9A578", orange),
    (2, 4, "Round 3", "#86BDD7", blue),
]:
    ax.bar(
        np.arange(3) + 0.218 * (i - 1),
        arm[:, j] * 1000,
        width=0.207,
        color=fc,
        ec=ec,
        label=name,
        lw=0.75,
    )
ax.set_xticks([0, 1, 2], [r"Aligned $+v$", r"Reversed $-v$", "Orthogonal"])
ax.tick_params(axis="x", length=0, pad=3)
ax.set_ylabel(r"Shift from $M$ ($10^{-3}$)", labelpad=1.5)
ax.set_ylim(-1.92, 3.12)
ax.set_yticks([-1, 0, 1, 2, 3])
lg(ax, 3, 1.035)
ax = f.add_axes([0.579, 0.19, 0.405, 0.56])
ax.grid(axis="y", color=grid, lw=0.5)
ax.set_xticks(range(6), [r"I1", r"I2", r"I3$^\dagger$", r"O1", r"O2", r"O3$^\dagger$"])
ax.set_ylim(0, 44)
ax.set_yticks([0, 10, 20, 30, 40])
ax.set_ylabel(r"Gain over $W$ ($10^{-3}$)", labelpad=2)
for yes, c, ed, nam, hat in [
    (True, "#99CDE6", blue, "Retained", None),
    (False, "#F3C8A4", orange, "Forfeited by $G_1$", "///"),
]:
    sub = G == yes
    ax.bar(
        np.arange(6)[sub],
        1000 * (LW[1:] - LP[1:])[sub],
        width=0.59,
        color=c,
        ec=ed,
        lw=0.8,
        label=nam,
        hatch=hat,
    )
ax.tick_params(axis="x", length=0, pad=4)
lg(ax, 2, 1.035)
save(f, "fig4_3dir_causal_and_gating")
print("4 PDF plots built")
