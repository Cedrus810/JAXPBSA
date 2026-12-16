"""R-1：回放（183，1.3.0 wheel）对正式结果（fulda 5090 / 2026-12-01 APBS 对拍 / docs/paper_assets）的逐项比较。→ compare_replay.json"""
import filecmp
import json
from pathlib import Path

ROOT = Path("/home/ruigengji/JAXPBSA")
HERE = Path(__file__).resolve().parent
R = ROOT / "experiments/2026-12-16_release_1.4.0/replay_fulda"
F = ROOT / "experiments/2026-12-06_paper_s4/fulda_5090"
FA = ROOT / "experiments/2026-12-06_paper_a6/fulda_5090"


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def load(p):
    return json.loads(Path(p).read_text())


out = {}
# 1) APBS 配体固定离散
a, b = load(R / "apbs/s4lig_fixed/report.json"), load(ROOT / "experiments/2026-12-01_jaxpbsa2_apbs_compare/s4lig_fixed/report.json")
sa, sb = a["scaled_by_source_ratio"], b["scaled_by_source_ratio"]
out["apbs_s4lig_fixed"] = {"replay": {"pot_max_rel_peak": sa["field"]["max_rel_to_peak"], "relres": sa["apbs_pot_relres_under_jax_operator"],
                                      "energy_diff_kT": sa["energy_kT_diff"]},
                           "archived": {"pot_max_rel_peak": sb["field"]["max_rel_to_peak"], "relres": sb["apbs_pot_relres_under_jax_operator"],
                                        "energy_diff_kT": sb["energy_kT_diff"]},
                           "apbs_energy_kT_replay_vs_archived": [a["energy_kT"]["apbs"], b["energy_kT"]["apbs"]]}
# 2) 多步长差分
a, b = load(R / "fd_ligand.json"), load(F / "fd_ligand.json")
out["fd_ligand"] = {"slope_rel": rel(a["slope"], b["slope"]), "curvature_rel": rel(a["curvature"], b["curvature"]),
                    "energy_rel": rel(a["energy"], b["energy"]),
                    "replay_min_slope_err": min(abs(r["slope_err"]) for r in a["rows"]),
                    "archived_min_slope_err": min(abs(r["slope_err"]) for r in b["rows"]),
                    "replay_min_curv_err": min(abs(r["curv_err"]) for r in a["rows"]),
                    "archived_min_curv_err": min(abs(r["curv_err"]) for r in b["rows"]), "device": [a["device"], b["device"]]}
# 3) 网格 × 相位
a, b = load(R / "grid_ligand_h0.5.json"), load(F / "grid_ligand_h0.5.json")
out["grid_ligand_h0.5"] = {k: {"replay_mean": a["summary"][k]["mean"], "archived_mean": b["summary"][k]["mean"],
                               "replay_std": a["summary"][k]["std"], "archived_std": b["summary"][k]["std"],
                               "max_rel_per_phase": max(rel(x[k], y[k]) for x, y in zip(a["rows"], b["rows"]))}
                           for k in ("energy", "slope", "curvature")}
out["grid_ligand_h0.5"]["shifts_identical"] = all(x["shift_A"] == y["shift_A"] for x, y in zip(a["rows"], b["rows"]))
# 4) HVP
a, b = load(R / "cost_ligand_hvp_f64.json"), load(F / "cost_ligand_hvp_f64.json")
out["cost_ligand_hvp_f64"] = {"curvature_rel": rel(a["curvature"], b["curvature"]), "replay_ms": a["seconds"] * 1e3,
                              "archived_ms": b["seconds"] * 1e3, "note": "设备不同（2080 Ti vs 5090），计时不作比较"}
# 5) a6
a = {(r["replica"], r["frame"]): r for r in load(R / "a6_energy_rep01.json")["rows"]}
b = {(r["replica"], r["frame"]): r for r in load(FA / "energy_f64.json")["rows"]}
out["a6_energy_rep01"] = {f"{k[0]}:{k[1]}": {"replay_kcal": v["dU_rf_kcal"], "archived_kcal": b[k]["dU_rf_kcal"],
                                             "rel": rel(v["dU_rf_kcal"], b[k]["dU_rf_kcal"])} for k, v in a.items()}
# 6) 画图 CSV
figs = {}
for f in sorted((R / "figs").glob("v06_*.csv")):
    figs[f.name] = filecmp.cmp(f, ROOT / "docs/paper_assets" / f.name, shallow=False)
out["figure_csv_identical"] = figs
(HERE / "compare_replay.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(out, indent=1, ensure_ascii=False))
