"""研究备忘录（docs/DIFFERENTIABLE_PB_FOLDED_PROTEIN_RESEARCH.md）第 1 步：a6 18 帧 focused 斜率对接触距离，按副本标色。
输入 ../2026-12-08_focus_p1/item3/a6_18_summary.json（coarse 0.5 Å / fine 0.125 Å，每帧 8 相位均值 ± SD，kJ mol⁻¹ Å⁻¹）。
输出单位 kcal mol⁻¹ Å⁻¹（÷4.184）。不做新计算。"""
import csv, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KJ = 4.184
here = Path(__file__).resolve().parent
src = here.parent / "2026-12-08_focus_p1/item3/a6_18_summary.json"
d = json.loads(src.read_text())
rows = []
for f in d["frames"]:
    rows.append({"replica": f["replica"], "frame": f["frame"], "time_ps": f["time_ps"], "state": f["state"],
                 "ligN_asp189_A": round(f["ligN_asp189_A"], 3),
                 "slope_kcal_per_A": round(f["slope"][0] / KJ, 3), "slope_phase_sd": round(f["slope"][1] / KJ, 3),
                 "curv_kcal_per_A2": round(f["curv"][0] / KJ, 2), "curv_phase_sd": round(f["curv"][1] / KJ, 2)})
with open(here / "step1_a6_slope_vs_distance.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

reps = sorted({r["replica"] for r in rows})
cmap = plt.get_cmap("tab10")
fig, ax = plt.subplots(figsize=(5.2, 3.8))
ax.axvspan(3.2, 3.5, color="0.9", zorder=0, label="selection gap (3.2–3.5 Å)")
for i, rep in enumerate(reps):
    rr = [r for r in rows if r["replica"] == rep]
    st = rr[0]["state"]
    ax.errorbar([r["ligN_asp189_A"] for r in rr], [r["slope_kcal_per_A"] for r in rr],
                yerr=[r["slope_phase_sd"] for r in rr], fmt="o" if st == "contact" else "s",
                color=cmap(i), ms=6, capsize=2, label=f"{rep} ({st})")
ax.set_xlabel("min. ligand N – Asp189 O distance (Å)")
ax.set_ylabel("reaction-field slope (kcal mol⁻¹ Å⁻¹)")
ax.set_title("Hou a6, 18 frames, focused 0.5/0.125 Å (± 8-phase SD)", fontsize=9)
ax.legend(fontsize=7, frameon=False, loc="best")
fig.tight_layout()
fig.savefig(here / "step1_a6_slope_vs_distance.png", dpi=180)
fig.savefig(here / "step1_a6_slope_vs_distance.pdf", metadata={"CreationDate": None})
for r in rows: print(r)
