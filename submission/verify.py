#!/usr/bin/env python3
"""Independent pure-Python-3-stdlib verifier for PC-1828 (Yb, Z=70 APV audit & upgrade).

Checks:
  1. Exact deterministic reproduction of submission/results.json by yb_apv_solver.compute_all()
     (unless --validate-only is passed by tamper_test.py to test individual physics assertions).
  2. All analytical, numerical, physical, isotopic, and archive-integrity assertions.
  3. Outputs a single canonical JSON verdict line at the end.
"""

import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def check(cond, msg, failures):
    if not cond:
        failures.append(msg)


def validate_results(d, arch_raw):
    failures = []

    check(d.get("problem") == "PC-001828", "problem ID mismatch", failures)
    check(d.get("claim") == "partial result", "claim must be 'partial result'", failures)

    # 1. Hydrogen weak(u) omission audit (same operator ordering gives +1/3, NO sign flip)
    hb = d["hydrogen_weak_bug_audit"]
    check(abs(hb["analytic_ratio_omit_over_exact"] - 1.0 / 3.0) < 1.0e-12,
          f"analytic weak omission ratio != +1/3: {hb['analytic_ratio_omit_over_exact']}", failures)
    check(abs(hb["analytic_ratio_ps_omit_over_exact"] - 1.0 / 3.0) < 1.0e-12,
          f"analytic p->s weak omission ratio != +1/3: {hb['analytic_ratio_ps_omit_over_exact']}", failures)
    check(abs(hb["conjugation_sign_sp_over_ps"] + 1.0) < 1.0e-12,
          f"conjugation sign s->p / p->s != -1: {hb['conjugation_sign_sp_over_ps']}", failures)
    r_small = hb["gaussian_width_convergence"][-1]
    check(abs(r_small["ratio_omit_over_exact"] - 1.0 / 3.0) < 5.0e-3,
          f"R=0.003 weak omission ratio not near +1/3: {r_small['ratio_omit_over_exact']}", failures)
    check(abs(r_small["ratio_ps_omit_over_exact"] - 1.0 / 3.0) < 5.0e-3,
          f"R=0.003 p->s weak omission ratio not near +1/3: {r_small['ratio_ps_omit_over_exact']}", failures)
    check(abs(hb["r0_h_onesided_grad_ratio_for_p_state"] - 1.5) < 1.0e-12,
          "r0=h one-sided gradient ratio != 1.5", failures)
    check(abs(hb["r0_h_dirichlet_grad_ratio_for_p_state"] - 1.0) < 1.0e-12,
          "r0=h Dirichlet gradient ratio != 1.0", failures)
    check(hb["dirac_Z1_2s_2p_rel_diff_from_NR"] < 5.0e-5,
          f"Z=1 Dirac 2s-2p dipole differs from -3 sqrt(3): {hb['dirac_Z1_2s_2p_rel_diff_from_NR']}", failures)

    # 2. Exact point-nucleus Dirac-Coulomb benchmarks (Z=1 and Z=70)
    dc = d["dirac_coulomb_benchmarks"]
    check(len(dc) == 6, f"expected 6 Dirac-Coulomb checks, got {len(dc)}", failures)
    for row in dc:
        tol = 1.0e-11 if row["n"] == 1 else 1.0e-7
        exp_nodes = 0 if (row["n"] == 1 or row["kappa"] == +1) else 1
        check(row["rel_err"] < tol,
              f"Dirac-Coulomb Z={row['Z']} n={row['n']} k={row['kappa']} rel_err={row['rel_err']:.2e} >= {tol:.0e}",
              failures)
        check(row["nodes"] == exp_nodes,
              f"Dirac-Coulomb Z={row['Z']} n={row['n']} k={row['kappa']} node count mismatch", failures)

    # 3. Fermi 2pF nuclear charge distributions (168..176Yb)
    isos = d["fermi_isotopes"]
    check([x["A"] for x in isos] == [168, 170, 172, 174, 176], "isotope list mismatch", failures)
    for x in isos:
        check(x["rms_rel_err"] < 1.0e-9,
              f"{x['A']}Yb rms_rel_err={x['rms_rel_err']:.2e} >= 1e-9", failures)
        check(x["c_fermi_fm"] > x["r_ch_fm"], f"{x['A']}Yb c_fermi <= r_ch", failures)

    # 4. Exact Uehling VP potential
    u = d["uehling_vp"]
    check(u["K3_zero_abs_err"] < 1.0e-14, f"K3(0) err={u['K3_zero_abs_err']:.2e}", failures)
    for p in u["point_K2_comparison"]:
        if p["r_a0"] >= 9.0e-4:
            check(abs(p["ratio_finite_over_point"] - 1.0) < 3.0e-3,
                  f"Uehling fin/pt at r={p['r_a0']:.3e} = {p['ratio_finite_over_point']:.5f}", failures)
    check(0.4 < u["yb2_174_E_PV_shift_pct"] < 0.9,
          f"Uehling E_PV shift out of physical [0.4, 0.9]% range: {u['yb2_174_E_PV_shift_pct']}", failures)

    # 5. GSZ Yb II and Yb I calibration
    g2 = d["gsz_calibration"]["YbII"]
    nist2 = d["gsz_calibration"]["NIST_YbII_Ha"]
    check(abs(g2["E_6s_1/2_Ha"] - nist2["6s_1/2"]) < 1.0e-6,
          "Yb II 6s_1/2 not matched to NIST", failures)
    check(g2["E_6s_1/2_Ha"] < g2["E_5d_3/2_Ha"] < g2["E_6p_1/2_Ha"] < g2["E_6p_3/2_Ha"],
          "Yb II energy level ordering wrong", failures)
    check(abs(g2["err_5d_3/2_pct"]) < 3.0 and abs(g2["err_6p_1/2_pct"]) < 3.0 and abs(g2["err_6p_3/2_pct"]) < 3.0,
          "Yb II GSZ level error exceeds 3%", failures)
    g1 = d["gsz_calibration"]["YbI"]
    check(g1["E_6s_1/2_Ha"] < g1["E_5d_3/2_Ha"] < g1["E_6p_1/2_Ha"] < g1["E_6p_3/2_Ha"],
          "Yb I effective energy level ordering wrong (must fix inverted 5d<6s)", failures)

    # 6. Exact Dirac-Sternheimer vs bound-state sum-over-states & m=1/2 angular factor
    st = d["sternheimer_yb2_174"]
    check(abs(st["angular_factor_d32_p12_mhalf"] - math.sqrt(2.0) / 3.0) < 1.0e-14,
          f"angular factor <d3/2,1/2|cos(theta)|p1/2,1/2> != sqrt(2)/3: {st['angular_factor_d32_p12_mhalf']}", failures)
    check(abs(st["reduced_to_mhalf_3j_abs"] - 1.0 / math.sqrt(6.0)) < 1.0e-14,
          f"|3j(3/2,1,1/2;-1/2,0,1/2)| != 1/sqrt(6): {st['reduced_to_mhalf_3j_abs']}", failures)
    check(abs(st["E_PV_mhalf_1e11_i_ea0_minusQW_over_N"] - st["E_PV_radial_1e11_i_ea0_minusQW_over_N"] * (math.sqrt(2.0) / 3.0)) < 1.0e-12,
          "E_PV m=1/2 inconsistent with radial * sqrt(2)/3", failures)
    check(abs(st["E_PV_mhalf_1e11_i_ea0_minusQW_over_N"] - st["E_PV_reduced_1e11_i_ea0_minusQW_over_N"] / math.sqrt(6.0)) < 1.0e-12,
          "E_PV m=1/2 inconsistent with reduced / sqrt(6)", failures)
    check(8.0 < st["E_PV_mhalf_1e11_i_ea0_minusQW_over_N"] < 10.0,
          f"E_PV m=1/2 out of expected [8.0, 10.0] range: {st['E_PV_mhalf_1e11_i_ea0_minusQW_over_N']}", failures)
    check(st["wronskian_rel_spread"] < 1.0e-13,
          f"Sternheimer Wronskian spread={st['wronskian_rel_spread']:.2e}", failures)
    check(st["outer_ode_max_rel_residual"] < 1.0e-4,
          f"Sternheimer outer ODE residual={st['outer_ode_max_rel_residual']:.2e}", failures)
    check(st["grid_refinement_800_to_1200_rel_diff"] < 1.0e-5,
          f"Sternheimer grid refinement diff={st['grid_refinement_800_to_1200_rel_diff']:.2e}", failures)
    sos = st["sum_over_states_2p_to_10p"]
    check(len(sos) == 9, f"expected 9 SOS terms (2p..10p), got {len(sos)}", failures)
    for row in sos:
        check(row["nodes"] == row["n"] - 2,
              f"SOS {row['n']}p1/2 node count {row['nodes']} != {row['n']-2}", failures)
    check(0.95 < st["bound_sum_2p_to_10p_over_sternheimer"] < 0.995,
          f"2p..10p/Sternheimer={st['bound_sum_2p_to_10p_over_sternheimer']:.5f}", failures)
    check(0.75 < st["frac_6p1_2"] < 0.90, f"6p1/2 fraction={st['frac_6p1_2']:.4f}", failures)
    check(0.10 < st["frac_5p1_2"] < 0.22, f"5p1/2 fraction={st['frac_5p1_2']:.4f}", failures)

    # 7. Relativistic enhancement K_r
    re = d["relativistic_enhancement"]
    check(4.5 < re["Bouchiat_Bouchiat_R_rel"] < 5.5,
          f"BB R_rel={re['Bouchiat_Bouchiat_R_rel']}", failures)
    check(re["numeric_Kr_6s_6p_weak_ME"] > 4.0 and re["numeric_Kr_full_sternheimer_E_PV"] > 4.0,
          "numeric K_r must exceed 4.0 at Z=70", failures)

    # 8. Neutron-skin sensitivity, Antypas 2019 comparison, and atomic cancellation
    ns = d["neutron_skin_and_isotopes"]
    check(0.90 < ns["q_p_174"] < 0.96, f"q_p_174={ns['q_p_174']}", failures)
    check(-4.0 < ns["slope_dlnQW_dDeltaRnp_pct_per_fm"] < -1.0,
          f"neutron skin slope={ns['slope_dlnQW_dDeltaRnp_pct_per_fm']}", failures)
    for row in ns["exp_comparison_Antypas2019"]:
        check(abs(row["pull_sigma"]) < 2.0,
              f"Antypas 2019 {row['pair']} pull={row['pull_sigma']:.2f} sigma", failures)
    cs = ns["cancellation_summary"]
    check(cs["abs_amp_174_ratio_max_over_min"] > 1.10,
          "expected >10% spread in absolute |amp_174| across atomic models", failures)
    check(cs["ratio_176_174_spread_pct"] < 0.01,
          f"ratio 176/174 failed to cancel atomic uncertainty: {cs['ratio_176_174_spread_pct']:.5f}%", failures)

    # 9. Uncertainty budget quadrature self-consistency
    ub = d["uncertainty_budget_yb1"]
    sc = ub["sub1pct_QW_scenario"]
    check(abs(sc["check_quad_pct"] - 1.0) < 1.0e-12, "sub-1% quadrature check != 1.0", failures)
    check(ub["ratio_yb1_left_to_right_denom"] > 40.0, "Yb I left/right denominator ratio too small", failures)

    # 10. Archive audit digest & raw archive shard integrity
    arch = d["archive_audit"]
    check(arch is not None, "archive_audit missing", failures)
    if arch is not None:
        exp_sha = hashlib.sha256(arch_raw).hexdigest()
        check(arch["sha256_archive_summary"] == exp_sha,
              "archive_audit_summary.json SHA-256 mismatch", failures)
        check(arch["n_shards"] == 8, "expected 8 shards", failures)
        check(arch["all_shards_max_abs_second"] == 0.0, "expected max|second| == 0.0 for Yb", failures)
        check(arch["task7_k11_eb_Ha"] < arch["task7_k11_ea_Ha"], "archive eb < ea check failed", failures)
        gs = arch["global_stats"]
        check(gs["n_samples_total"] == 2048, f"expected 2048 archive samples, got {gs['n_samples_total']}", failures)
        check(gs["n_5d_below_6s"] == 2048, f"expected 2048/2048 5d<6s, got {gs['n_5d_below_6s']}", failures)
        check(gs["rmax100_h006_over_h00075"]["n_sign_flips"] == 0,
              "expected 0 sign flips at Rmax=100", failures)

        # Verify raw pinned archive files exist and match every SHA-256 in archive_audit_summary.json
        arch_dir = os.path.join(HERE, "archive")
        ad = json.loads(arch_raw.decode("utf-8"))
        solve_path = os.path.join(arch_dir, ad["solve_py_file"])
        check(os.path.exists(solve_path), "missing submission/archive/solve.py", failures)
        if os.path.exists(solve_path):
            s_raw = open(solve_path, "rb").read()
            check(len(s_raw) == ad["solve_py_bytes"] and hashlib.sha256(s_raw).hexdigest() == ad["solve_py_sha256"],
                  "submission/archive/solve.py digest mismatch", failures)
        for sh in ad["shards"]:
            sp = os.path.join(arch_dir, sh["file"])
            check(os.path.exists(sp), f"missing submission/archive/{sh['file']}", failures)
            if os.path.exists(sp):
                raw_sh = open(sp, "rb").read()
                check(len(raw_sh) == sh["bytes"] and hashlib.sha256(raw_sh).hexdigest() == sh["sha256"],
                      f"submission/archive/{sh['file']} SHA-256 mismatch", failures)

    return failures


def main():
    validate_only = ("--validate-only" in sys.argv)
    res_path = os.path.join(HERE, "results.json")
    arch_path = os.path.join(HERE, "archive_audit_summary.json")

    with open(res_path, "rb") as f:
        res_raw = f.read()
    with open(arch_path, "rb") as f:
        arch_raw = f.read()

    d = json.loads(res_raw.decode("utf-8"))
    failures = validate_results(d, arch_raw)

    repro_ok = None
    arch_repro_ok = None
    if not validate_only:
        import audit_archive
        import yb_apv_solver
        fresh_arch = audit_archive.compute_archive_summary(os.path.join(HERE, "archive"))
        fresh_arch_raw = (json.dumps(fresh_arch, indent=2, sort_keys=True) + "\n").encode("utf-8")
        arch_repro_ok = (fresh_arch_raw == arch_raw)
        check(arch_repro_ok,
              "recomputed archive_audit_summary.json is not byte-identical to committed submission/archive_audit_summary.json",
              failures)

        fresh = yb_apv_solver.compute_all(arch_path)
        fresh_raw = (json.dumps(fresh, indent=2, sort_keys=True) + "\n").encode("utf-8")
        repro_ok = (fresh_raw == res_raw)
        check(repro_ok, "recomputed results.json is not byte-identical to committed submission/results.json", failures)

    res_sha = hashlib.sha256(res_raw).hexdigest()
    arch_sha = hashlib.sha256(arch_raw).hexdigest()
    verdict = {
        "problem": "PC-001828",
        "claim": "partial result",
        "status": "PASS" if not failures else "FAIL",
        "mode": "validate-only" if validate_only else "full-recompute",
        "byte_identical_repro": repro_ok,
        "archive_summary_byte_identical_repro": arch_repro_ok,
        "results_sha256": res_sha,
        "archive_summary_sha256": arch_sha,
        "n_failures": len(failures),
        "failures": failures,
    }
    print(json.dumps(verdict, sort_keys=True))
    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()
