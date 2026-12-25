#!/usr/bin/env python3
"""Tamper-resistance test suite for PC-1828 verifier (8 independent mutations)."""

import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def mutate_and_run(name, mut_fn, mutate_arch=False, validate_only=True):
    with tempfile.TemporaryDirectory() as td:
        for fn in ["yb_apv_solver.py", "verify.py", "results.json", "archive_audit_summary.json"]:
            shutil.copy2(os.path.join(HERE, fn), os.path.join(td, fn))
        if mutate_arch:
            p = os.path.join(td, "archive_audit_summary.json")
            d = json.load(open(p))
            mut_fn(d)
            with open(p, "w") as f:
                json.dump(d, f, indent=2, sort_keys=True)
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


def main():
    tests = [
        ("dirac_coulomb_Z70_1s_energy",
         lambda d: d["dirac_coulomb_benchmarks"][3].update({"rel_err": 1.0e-6}), False, True),
        ("weak_operator_bug_ratio",
         lambda d: d["hydrogen_weak_bug_audit"].update({"analytic_ratio_bug_over_exact": -1.0}), False, True),
        ("sternheimer_wronskian_spread",
         lambda d: d["sternheimer_yb2_174"].update({"wronskian_rel_spread": 1.0e-9}), False, True),
        ("uehling_vp_sign_flip",
         lambda d: d["uehling_vp"].update({"yb2_174_E_PV_shift_pct": -0.6259}), False, True),
        ("fermi_174Yb_rms_error",
         lambda d: d["fermi_isotopes"][3].update({"rms_rel_err": 1.0e-5}), False, True),
        ("yb2_5d_level_ordering",
         lambda d: d["gsz_calibration"]["YbII"].update({"E_5d_3/2_Ha": -0.50}), False, True),
        ("isotope_ratio_non_cancellation",
         lambda d: d["neutron_skin_and_isotopes"]["cancellation_summary"].update({"ratio_176_174_spread_pct": 0.5}), False, True),
        ("archive_summary_sha256_mismatch",
         lambda d: d.update({"solve_py_bytes": 9999}), True, True),
    ]
    for name, fn, ma, vo in tests:
        mutate_and_run(name, fn, mutate_arch=ma, validate_only=vo)
    print(f"ALL {len(tests)} TAMPER TESTS REJECTED AS EXPECTED.")


if __name__ == "__main__":
    main()
