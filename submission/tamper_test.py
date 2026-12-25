#!/usr/bin/env python3
"""Tamper-resistance test suite for PC-1828 verifier (12 independent mutations)."""

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def mutate_and_run(name, mut_fn, target="results", validate_only=True):
    with tempfile.TemporaryDirectory() as td:
        for fn in ["yb_apv_solver.py", "audit_archive.py", "verify.py", "results.json", "archive_audit_summary.json"]:
            shutil.copy2(os.path.join(HERE, fn), os.path.join(td, fn))
        shutil.copytree(os.path.join(HERE, "archive"), os.path.join(td, "archive"))
        if target == "arch_summary":
            p = os.path.join(td, "archive_audit_summary.json")
            d = json.load(open(p))
            mut_fn(d)
            with open(p, "w") as f:
                json.dump(d, f, indent=2, sort_keys=True)
                f.write("\n")
        elif target == "archive_shard":
            mut_fn(os.path.join(td, "archive"))
        else:
            p = os.path.join(td, "results.json")
            d = json.load(open(p))
            mut_fn(d)
            with open(p, "w") as f:
                json.dump(d, f, indent=2, sort_keys=True)
                f.write("\n")
        cmd = [sys.executable, "-B", os.path.join(td, "verify.py")]
        if validate_only:
            cmd.append("--validate-only")
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        if proc.returncode == 0:
            raise AssertionError(f"Tamper test '{name}' unexpectedly PASSED!")
        verdict = json.loads(proc.stdout.strip().splitlines()[-1])
        print(f"TAMPER PASS [{name}]: rc={proc.returncode} failures={verdict['failures']}")


def _corrupt_shard0(arch_dir):
    p = os.path.join(arch_dir, "results_0.json")
    with open(p, "ab") as f:
        f.write(b" ")


def main():
    tests = [
        ("dirac_coulomb_Z70_1s_energy",
         lambda d: d["dirac_coulomb_benchmarks"][3].update({"rel_err": 1.0e-6}), "results", True),
        ("weak_operator_omit_ratio_wrong",
         lambda d: d["hydrogen_weak_bug_audit"].update({"analytic_ratio_omit_over_exact": 1.0}), "results", True),
        ("weak_operator_sign_flip_regression",
         lambda d: d["hydrogen_weak_bug_audit"].update({"analytic_ratio_omit_over_exact": -1.0 / 3.0}), "results", True),
        ("mhalf_old_sqrt2_15_regression",
         lambda d: d["sternheimer_yb2_174"].update({
             "E_PV_mhalf_1e11_i_ea0_minusQW_over_N":
                 d["sternheimer_yb2_174"]["E_PV_radial_1e11_i_ea0_minusQW_over_N"] * math.sqrt(2.0 / 15.0)
         }), "results", True),
        ("mhalf_angular_factor_sqrt2_15",
         lambda d: d["sternheimer_yb2_174"].update({"angular_factor_d32_p12_mhalf": math.sqrt(2.0 / 15.0)}),
         "results", True),
        ("sternheimer_wronskian_spread",
         lambda d: d["sternheimer_yb2_174"].update({"wronskian_rel_spread": 1.0e-9}), "results", True),
        ("uehling_vp_sign_flip",
         lambda d: d["uehling_vp"].update({"yb2_174_E_PV_shift_pct": -0.6259}), "results", True),
        ("fermi_174Yb_rms_error",
         lambda d: d["fermi_isotopes"][3].update({"rms_rel_err": 1.0e-5}), "results", True),
        ("yb2_5d_level_ordering",
         lambda d: d["gsz_calibration"]["YbII"].update({"E_5d_3/2_Ha": -0.50}), "results", True),
        ("isotope_ratio_non_cancellation",
         lambda d: d["neutron_skin_and_isotopes"]["cancellation_summary"].update({"ratio_176_174_spread_pct": 0.5}),
         "results", True),
        ("archive_summary_sha256_mismatch",
         lambda d: d.update({"solve_py_bytes": 9999}), "arch_summary", True),
        ("archive_shard_byte_tamper",
         _corrupt_shard0, "archive_shard", True),
    ]
    for name, fn, tgt, vo in tests:
        mutate_and_run(name, fn, target=tgt, validate_only=vo)
    print(f"ALL {len(tests)} TAMPER TESTS REJECTED AS EXPECTED.")


if __name__ == "__main__":
    main()
