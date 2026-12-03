#!/usr/bin/env python
"""Compare the pre/post scatter-free prolongation MG profiling reports."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OLD = os.path.join(ROOT, "experiments", "2026-12-03_jaxpbsa2_profile", "report.json")
NEW = os.path.join(os.path.dirname(__file__), "report.json")


def load(path):
    with open(path) as f:
        return {r["system"]: r for r in json.load(f)["results"] if r["precond_param"] == "mg"}


def main():
    old, new = load(OLD), load(NEW)
    rows = []
    for name in sorted(new):
        a, b = old[name], new[name]
        row = {"system": name, "grid_shape": b["grid_shape"]}
        for key in ("full_frame", "solvent_pde_mg_pcg", "surface_maps", "reference_pde_dst"):
            row[key + "_old_ms"] = a["stages"][key]["steady_s"] * 1e3
            row[key + "_new_ms"] = b["stages"][key]["steady_s"] * 1e3
        row["iters_old"] = a["iters_solvent"]
        row["iters_new"] = b["iters_solvent"]
        row["pde_fusion_old"] = a["top3_hlo"]["solvent_pde_mg_pcg"]["fusion"]
        row["pde_fusion_new"] = b["top3_hlo"]["solvent_pde_mg_pcg"]["fusion"]
        rows.append(row)
    with open(os.path.join(os.path.dirname(__file__), "comparison.json"), "w") as f:
        json.dump(rows, f, indent=1)
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
