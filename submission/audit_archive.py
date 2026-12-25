#!/usr/bin/env python3
"""Pure Python 3 stdlib script to generate and verify submission/archive_audit_summary.json
directly from the pinned archived files in submission/archive/ (solve.py and results_0..7.json).

Zero third-party dependencies. Deterministic output (no RNG, no wall-clock timestamps).
"""

import hashlib
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ARCHIVE_DIR = os.path.join(HERE, "archive")
OUT_PATH = os.path.join(HERE, "archive_audit_summary.json")
REP_KEYS = ["0", "63", "64", "127", "128", "191", "192", "255"]


def _ratio_stats(shards, t_coarse, t_fine):
    ratios = []
    n_sign_flips = 0
    for j in range(256):
        k = str(j)
        s_c = shards[t_coarse]["samples"][k]["partial_sums"][-1]
        s_f = shards[t_fine]["samples"][k]["partial_sums"][-1]
        ratios.append(s_c / s_f)
        if s_c * s_f < 0.0:
            n_sign_flips += 1
    return {
        "coarse_task": t_coarse,
        "fine_task": t_fine,
        "n_pairs": len(ratios),
        "min": min(ratios),
        "median": statistics.median(ratios),
        "max": max(ratios),
        "n_sign_flips": n_sign_flips,
    }


def compute_archive_summary(archive_dir=ARCHIVE_DIR):
    solve_path = os.path.join(archive_dir, "solve.py")
    with open(solve_path, "rb") as f:
        solve_raw = f.read()

    shard_summaries = []
    loaded_shards = {}
    ea_all = []
    eb_all = []
    eb_minus_ea_all = []
    frac_6p_all = []
    frac_6p_task7 = []
    n_samples_total = 0
    n_5d_below_6s = 0
    max_abs_tail16_over_sum32_rmax100 = 0.0

    for task in range(8):
        fn = f"results_{task}.json"
        path = os.path.join(archive_dir, fn)
        with open(path, "rb") as f:
            raw = f.read()
        sha = hashlib.sha256(raw).hexdigest()
        d = json.loads(raw.decode("utf-8"))
        loaded_shards[task] = d

        samples = d["samples"]
        n_samples = len(samples)
        if n_samples != 256:
            raise ValueError(f"{fn}: expected 256 samples, got {n_samples}")
        h_val = samples["0"]["h"]
        z_val = samples["0"]["Z"]
        n_p = len(samples["0"]["p"])
        rmax = 60 + 40 * (task // 4)

        ea_vals = []
        eb_vals = []
        ep0_vals = []
        eplast_vals = []
        sum_vals = []
        max_sec = 0.0
        n_inv = 0

        for j in range(n_samples):
            s = samples[str(j)]
            ea = s["ea"]
            eb = s["eb"]
            ep = s["p"]
            first = s["first"]
            second = s["second"]
            ps = s["partial_sums"]
            sum32 = ps[-1]
            # Index 4 corresponds to n=6 (6p): l=1 starts at n=2 (p[0]=2p, ..., p[4]=6p).
            term_6p = first[4] + second[4]
            frac_6p = term_6p / sum32

            ea_vals.append(ea)
            eb_vals.append(eb)
            ea_all.append(ea)
            eb_all.append(eb)
            eb_minus_ea_all.append(eb - ea)
            ep0_vals.append(ep[0])
            eplast_vals.append(ep[-1])
            sum_vals.append(sum32)
            frac_6p_all.append(frac_6p)
            if task == 7:
                frac_6p_task7.append(frac_6p)

            ms = max(abs(x) for x in second)
            if ms > max_sec:
                max_sec = ms
            if eb < ea:
                n_inv += 1
            if task >= 4:
                tail16 = ps[-1] - ps[15]
                ft = abs(tail16 / sum32)
                if ft > max_abs_tail16_over_sum32_rmax100:
                    max_abs_tail16_over_sum32_rmax100 = ft

        n_samples_total += n_samples
        n_5d_below_6s += n_inv

        reps = {}
        for rk in REP_KEYS:
            s = samples[rk]
            ps = s["partial_sums"]
            reps[rk] = {
                "R": s["R"],
                "ea": s["ea"],
                "eb": s["eb"],
                "ep0": s["p"][0],
                "ep4_6p": s["p"][4],
                "ep5_7p": s["p"][5],
                "eplast": s["p"][-1],
                "k": s["k"],
                "sum32": ps[-1],
                "tail16": ps[-1] - ps[15],
                "term_6p": s["first"][4] + s["second"][4],
            }

        shard_summaries.append({
            "file": fn,
            "bytes": len(raw),
            "sha256": sha,
            "task": task,
            "Z": z_val,
            "h": h_val,
            "Rmax": rmax,
            "n_p": n_p,
            "n_samples": n_samples,
            "n_5d_below_6s": n_inv,
            "ea_min": min(ea_vals),
            "ea_max": max(ea_vals),
            "eb_min": min(eb_vals),
            "eb_max": max(eb_vals),
            "ep0_min": min(ep0_vals),
            "ep0_max": max(ep0_vals),
            "eplast_min": min(eplast_vals),
            "eplast_max": max(eplast_vals),
            "sum_min": min(sum_vals),
            "sum_max": max(sum_vals),
            "max_abs_second": max_sec,
            "reps": reps,
        })

    global_stats = {
        "n_samples_total": n_samples_total,
        "n_5d_below_6s": n_5d_below_6s,
        "ea_min_Ha": min(ea_all),
        "ea_max_Ha": max(ea_all),
        "eb_min_Ha": min(eb_all),
        "eb_max_Ha": max(eb_all),
        "eb_minus_ea_min_Ha": min(eb_minus_ea_all),
        "eb_minus_ea_max_Ha": max(eb_minus_ea_all),
        "frac_6p_all_min": min(frac_6p_all),
        "frac_6p_all_max": max(frac_6p_all),
        "frac_6p_task7_min": min(frac_6p_task7),
        "frac_6p_task7_max": max(frac_6p_task7),
        "rmax100_max_abs_tail16_over_sum32": max_abs_tail16_over_sum32_rmax100,
        "rmax60_h006_over_h00075": _ratio_stats(loaded_shards, 0, 3),
        "rmax100_h006_over_h00075": _ratio_stats(loaded_shards, 4, 7),
    }

    return {
        "problem": "PC-001828",
        "n_shards": 8,
        "solve_py_file": "solve.py",
        "solve_py_bytes": len(solve_raw),
        "solve_py_sha256": hashlib.sha256(solve_raw).hexdigest(),
        "global_stats": global_stats,
        "shards": shard_summaries,
    }


def main():
    summary = compute_archive_summary(ARCHIVE_DIR)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
