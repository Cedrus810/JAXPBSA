#!/usr/bin/env python3
"""审阅稿图 6：可微 focusing 的相位波动与参考误差 × 成本。

(A) S4 复合物界面方向：斜率与曲率的相位 SD 对峰值显存，均匀单网格（single/，每态一次求解，同一组 8 个平移与能量定义）与 focusing（h_c 0.5 Å）。
(B) 平滑介电球（一维精确参考）：斜率单次求值的总误差 √(偏差² + 相位 SD²) 对峰值显存。
(C) 同 (B)，曲率。偏差与 SD 分项写在 CSV 与 Table 6。
数据（只读）：experiments/2026-12-08_focus_p1/{p1_yayoi30,p1_fulda,sphere}/。风格同 scripts/build_paper_figs_v06.py
（DejaVu Sans 9 pt，去上/右轴线，BLUE/ORANGE/RED，PNG 180 dpi + PDF，旁附图源 CSV）。

    python scripts/build_paper_fig_focus.py --out docs/paper_assets
    python build_paper_fig_focus.py --data-root <archive>/outputs/experiments/2026-12-08_focus_p1 --out figs   # 解压后的归档
    python scripts/build_paper_fig_focus.py --out docs/paper_assets --units kcal   # 审阅稿 v0.8 图 8：kcal/mol 与 Å，写 v08_fig8_focus.*

--units kj（默认）的输出与 v0.7 相同（v07_fig6_focus.*）；--units kcal 把引擎的 kJ 量除以 4.184（2026-12-11 正文单位换算）。
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "experiments/2026-12-08_focus_p1"  # 默认数据目录；--data-root 覆盖（解压后的归档：<archive>/outputs/experiments/2026-12-08_focus_p1）
BLUE, ORANGE, RED, GREY = "#25618d", "#dc8b32", "#b94c53", "#7f7f7f"
GIB = 2 ** 30
KJ_PER_KCAL = 4.184
UNITS = "kj"  # main() 按 --units 设置


def ufac():
    return 1.0 / KJ_PER_KCAL if UNITS == "kcal" else 1.0


def ulab():
    return "kcal" if UNITS == "kcal" else "kJ"


def load(p):
    return json.loads(Path(p).read_text())


def s4_points():
    pts = []
    # 均匀网格 = 单网格基线（single/，每态一次求解；相位值与 p1_fulda/uniform_* 的退化两层实现相同，成本不同）
    for lab, p in (("uniform 0.5", "single/s4_single_h0.5.json"), ("uniform 0.35", "single/s4_single_h0.35.json"),
                   ("uniform 0.3", "single/s4_single_h0.3.json"),
                   ("focus 0.25", "p1_yayoi30/hf0.25.json"), ("focus 0.1875", "p1_yayoi30/hf0.1875.json"),
                   ("focus 0.125", "p1_fulda/hf0.125.json")):
        r = load(F / p)
        pts.append({"panel": "A", "config": lab, "kind": lab.split()[0], "peak_GiB": max(x["peak_bytes"] for x in r["rows"]) / GIB,
                    "slope_sd": r["summary"]["slope"]["std"], "curv_sd": r["summary"]["curvature"]["std"],
                    "slope_mean": r["summary"]["slope"]["mean"], "curv_mean": r["summary"]["curvature"]["mean"]})
    if UNITS == "kcal":
        for q in pts:
            for k in ("slope_sd", "curv_sd", "slope_mean", "curv_mean"):
                q[k] *= ufac()
            q["unit"] = "kcal/mol/A (slope), kcal/mol/A2 (curv)"
    return pts


def sphere_points():
    ref = load(F / "sphere/reference.json")
    pts = []
    for n in ("single_h0.5", "single_h0.35", "single_h0.25", "single_h0.1875", "focus_hf0.25", "focus_hf0.125",
              "focus_hf0.0625"):
        r = load(F / (f"single/sphere_{n}.json" if n.startswith("single") else f"sphere/{n}.json"))
        s = r["summary"]
        pts.append({"panel": "B/C", "config": n, "kind": "uniform" if n.startswith("single") else "focus", "peak_GiB": r["peak_bytes"] / GIB,
                    "s_per_eval": r["steady_s_per_eval"],
                    "slope_bias": s["slope"]["mean"] - ref["slope"], "slope_sd": s["slope"]["std"],
                    "curv_bias": s["curvature"]["mean"] - ref["curvature"], "curv_sd": s["curvature"]["std"],
                    "E_bias": s["E_kJ"]["mean"] - ref["E_kJ"], "E_sd": s["E_kJ"]["std"]})
    oom = load(F / "single/sphere_single_h0.125.json")
    if UNITS == "kcal":
        for q in pts:
            for k in ("slope_bias", "slope_sd", "curv_bias", "curv_sd", "E_bias", "E_sd"):
                q[k] *= ufac()
            q["unit"] = "kcal/mol (E), kcal/mol/A (slope), kcal/mol/A2 (curv)"
        ref = {k: (v * ufac() if isinstance(v, float) and k in ("E_kJ", "slope", "curvature") else v) for k, v in ref.items()}
    return pts, ref, oom


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=None,
                    help="含 p1_yayoi30/、p1_fulda/、sphere/、single/ 的目录；默认项目内 experiments/2026-12-08_focus_p1")
    ap.add_argument("--units", choices=("kj", "kcal"), default="kj",
                    help="kj（默认）：v07_fig6_focus.*；kcal：kcal/mol 与 Å，输出 v08_fig8_focus.*")
    a = ap.parse_args()
    global F, UNITS
    UNITS = a.units
    if a.data_root is not None:
        F = a.data_root.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axs = plt.subplots(1, 3, figsize=(11.0, 3.5))
    s4 = s4_points()
    sp, ref, oom = sphere_points()
    col = {"uniform": BLUE, "focus": ORANGE}
    # (A)
    ax = axs[0]
    for kind in ("uniform", "focus"):
        xs = [p for p in s4 if p["kind"] == kind]
        ax.plot([p["peak_GiB"] for p in xs], [p["slope_sd"] for p in xs], "o-", color=col[kind], ms=5,
                label=f"{kind}: slope SD")
        ax.plot([p["peak_GiB"] for p in xs], [p["curv_sd"] for p in xs], "s--", color=col[kind], ms=5, mfc="white",
                label=f"{kind}: curvature SD")
        for p in xs:
            dx = -24 if p["config"] == "focus 0.25" else 5
            for k2, dy in (("curv_sd", 4), ("slope_sd", -10)):
                ax.annotate(p["config"].split()[1], (p["peak_GiB"], p[k2]), xytext=(dx, dy),
                            textcoords="offset points", fontsize=6.5, color=col[kind])
    ax.set_yscale("log")
    ax.set_xlabel("Peak device memory (GiB)")
    ax.set_ylabel(f"Phase SD ({ulab()} mol⁻¹ Å⁻¹ or Å⁻²)")
    ax.set_title("S4 complex, interface direction (8 paired phases)", fontsize=8.5)
    ax.set_xlim(2, 20)
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    ax.text(-0.16, 1.04, "A", transform=ax.transAxes, fontweight="bold", fontsize=11, va="bottom")
    # (B)(C)：单次求值的总误差 √(偏差² + 相位 SD²)（偏差与 SD 分项见 Table 6 / CSV）
    for p in sp:
        for key in ("slope", "curv"):
            p[f"{key}_rms_err"] = (p[f"{key}_bias"] ** 2 + p[f"{key}_sd"] ** 2) ** 0.5
    offs = {"uniform": (5, 4), "focus": (5, 5)}
    for ax, key, title, lab in ((axs[1], "slope", f"Smoothed sphere: slope (ref. {ref['slope']:.1f})", "B"),
                                (axs[2], "curv", f"Smoothed sphere: curvature (ref. {ref['curvature']:.0f})", "C")):
        for kind in ("uniform", "focus"):
            xs = [p for p in sp if p["kind"] == kind]
            ax.plot([p["peak_GiB"] for p in xs], [p[f"{key}_rms_err"] for p in xs], "o-", color=col[kind], ms=5,
                    label="single uniform grid" if kind == "uniform" else "focusing (0.5 Å coarse)")
            for p in xs:
                h = p["config"].split("h")[-1].replace("f", "")
                ax.annotate(f"{h}", (p["peak_GiB"], p[f"{key}_rms_err"]), xytext=offs[kind],
                            textcoords="offset points", fontsize=6.5, color=col[kind],
                            ha="left")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlim(-0.5, 17)
        ax.set_xlabel("Peak device memory (GiB)")
        ax.set_ylabel("√(bias² + SD²), " + (f"{ulab()} mol⁻¹ Å⁻¹" if key == "slope" else f"{ulab()} mol⁻¹ Å⁻²"))
        ax.set_title(title, fontsize=8.5)
        ax.text(-0.16, 1.04, lab, transform=ax.transAxes, fontweight="bold", fontsize=11, va="bottom")
        ax.text(0.98, 0.97, "labels: grid spacing (Å)\nsingle uniform 0.125 Å: out of memory", transform=ax.transAxes,
                ha="right", va="top", fontsize=6.5, color=GREY)
        if key == "slope":
            ax.legend(frameon=False, fontsize=6.5, loc="lower left")
    fig.tight_layout()
    name = "v08_fig8_focus" if UNITS == "kcal" else "v07_fig6_focus"
    fig.savefig(a.out / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(a.out / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    rows = s4 + sp + [{"panel": "B/C", "config": "single_h0.125", "kind": "uniform", "error": oom.get("error", "")[:120]}]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(a.out / f"{name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
