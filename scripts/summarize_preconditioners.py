#!/usr/bin/env python
"""Validate and summarize a Phase 4.3 preconditioner benchmark report."""
import argparse
import json
import math
import statistics
from pathlib import Path

DEFAULT_REPORT = Path(__file__).resolve().parents[1] / (
    "experiments/2026-12-03_jaxpbsa2_preconditioners/report.json"
)
METHODS = ("jacobi", "mg", "chebyshev", "dst")


def geometric_mean(values):
    return math.exp(statistics.mean(math.log(v) for v in values))


def group_name(case_name):
    if case_name.startswith("s4_complex"):
        return "s4_complex"
    if case_name.startswith("s4_ligand"):
        return "s4_ligand"
    return "small"


def summarize(rows):
    out = {
        "n": len(rows),
        "failures": sum(not row["converged"] for row in rows),
        "iters_min": min(row["iters"] for row in rows),
        "iters_median": statistics.median(row["iters"] for row in rows),
        "iters_max": max(row["iters"] for row in rows),
        "steady_median_s": statistics.median(row["steady_median_s"] for row in rows),
        "steady_min_s": min(row["steady_median_s"] for row in rows),
        "steady_max_s": max(row["steady_median_s"] for row in rows),
        "setup_median_s": statistics.median(row["setup_s"] for row in rows),
        "first_median_s": statistics.median(row["first_s"] for row in rows),
        "max_relres": max(row["relres"] for row in rows),
        "max_rel_l2_error_vs_ref": max(row["rel_l2_error_vs_ref"] for row in rows),
        "max_abs_error_vs_ref": max(row["max_abs_error_vs_ref"] for row in rows),
    }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    cases = report["cases"]
    if not cases:
        raise ValueError("report has no cases")

    by_method = {method: [] for method in METHODS}
    by_group = {group: {method: [] for method in METHODS}
                for group in ("small", "s4_ligand", "s4_complex")}
    paired = {method: {"vs_jacobi": [], "vs_mg": []} for method in METHODS}
    for case in cases:
        rows = {row["method"]: row for row in case["rows"]}
        missing = set(METHODS) - set(rows)
        if missing:
            raise ValueError(f"{case['name']}: missing methods {sorted(missing)}")
        group = group_name(case["name"])
        for method, row in rows.items():
            by_method[method].append(row)
            by_group[group][method].append(row)
        for method in METHODS:
            paired[method]["vs_jacobi"].append(
                rows["jacobi"]["steady_median_s"] / rows[method]["steady_median_s"])
            paired[method]["vs_mg"].append(
                rows["mg"]["steady_median_s"] / rows[method]["steady_median_s"])

    summary = {
        "source": str(args.report),
        "device": report["device"],
        "dtype": report["dtype"],
        "tol": report["tol"],
        "reps": report["reps"],
        "cases": len(cases),
        "rows": sum(len(case["rows"]) for case in cases),
        "methods": {method: summarize(rows) for method, rows in by_method.items()},
        "groups": {
            group: {method: summarize(rows) for method, rows in methods.items() if rows}
            for group, methods in by_group.items()
        },
        "speedup_geometric_mean": {
            method: {baseline: geometric_mean(values)
                     for baseline, values in baselines.items()}
            for method, baselines in paired.items()
        },
        "notes": [
            "Speedups are geometric means of per-case steady-time ratios; >1 is faster.",
            "CPU JAX memory_stats does not expose peak_bytes_in_use; peak_bytes remains null.",
            "Timing is CPU-only; no GPU or peak-memory claim is made.",
        ],
    }
    text = json.dumps(summary, indent=1)
    if args.out is not None:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
