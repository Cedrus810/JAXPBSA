#!/usr/bin/env python3
"""审阅稿 v0.6 的图 1（框架示意）、图 2（势与能量）、图 3（S4 两帧：导数、网格 × 相位、成本）与图 5（a6：同帧能量、斜率、曲率、可分辨性）。

数据：experiments/2026-12-06_paper_s4/{fulda_5090,apbs_183}/、experiments/2026-12-06_paper_a6/fulda_5090/（原始 JSON，只读）。
风格同 scripts/build_paper_assets.py（DejaVu Sans 9 pt，去上/右轴线，BLUE/ORANGE/RED，PNG 180 dpi + PDF，旁附图源 CSV）。

    python scripts/build_paper_figs_v06.py --out docs/paper_assets
    python scripts/build_paper_figs_v06.py --out docs/paper_assets --units kcal   # 审阅稿 v0.8：只画图 3、图 5，kcal/mol 与 Å，写 v08_fig3_s4.*、v08_fig5_a6.*

--units kj（默认）的输出与 v0.6 相同；--units kcal 把引擎的 kJ 量除以 4.184（2026-12-11 正文单位换算）。
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S4 = ROOT / "experiments/2026-12-06_paper_s4/fulda_5090"
A6 = ROOT / "experiments/2026-12-06_paper_a6/fulda_5090"
BLUE, ORANGE, RED, GREY = "#25618d", "#dc8b32", "#b94c53", "#7f7f7f"
KJ_PER_KCAL = 4.184
UNITS = "kj"  # main() 按 --units 设置；"kcal" 时图 3、图 5 的引擎量换算成 kcal/mol


def ufac():
    """引擎 kJ 量的换算因子（kj → 1，kcal → 1/4.184）。"""
    return 1.0 / KJ_PER_KCAL if UNITS == "kcal" else 1.0


def ulab():
    return "kcal" if UNITS == "kcal" else "kJ"


def fname(v06_name):
    """kcal 时输出 v08_*，不覆盖 v06 资产。"""
    return v06_name.replace("v06_", "v08_") if UNITS == "kcal" else v06_name


def load(p):
    return json.loads(Path(p).read_text())


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        keys = list(dict.fromkeys(k for r in rows for k in r))  # 各面板列不同：取并集，缺的留空
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def label(ax, s):
    ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=11, va="bottom")


# ------------------------------------------------------------------------------------------------------------
def fig3(out):
    fig, axs = plt.subplots(2, 3, figsize=(11.0, 6.4))
    rows_csv = []
    # (A) 多步长中心差分误差
    ax = axs[0, 0]
    for frame, col in (("ligand", ORANGE), ("complex", BLUE)):
        d = load(S4 / f"fd_{frame}.json")
        dl = np.array([r["delta_A"] for r in d["rows"]])
        es = np.array([abs(r["slope_err"]) for r in d["rows"]]) / abs(d["slope"])
        ec = np.array([abs(r["curv_err"]) for r in d["rows"]]) / abs(d["curvature"])
        ax.loglog(dl, es, "-o", color=col, ms=3.5, lw=1.2, label=f"{frame}: slope")
        ax.loglog(dl, ec, "--s", color=col, ms=3.5, lw=1.2, mfc="white", label=f"{frame}: curvature")
        for r, a, b in zip(d["rows"], es, ec):
            rows_csv.append({"panel": "A", "frame": frame, "delta_A": r["delta_A"], "rel_err_slope": a, "rel_err_curvature": b})
    x = np.array([1e-1, 1e-3])
    ax.loglog(x, 3e-1 * (x / 1e-1) ** 2, color=GREY, lw=0.8)
    ax.text(2.5e-3, 6e-2, "∝ δ²", color=GREY, fontsize=8)
    ax.set_xlabel("finite-difference step δ (Å)")
    ax.set_ylabel("relative error vs. envelope / HVP")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    label(ax, "A")

    # (B–E) 网格间距 × 相位
    specs = (("ligand", ("0.5", "0.4", "0.3", "0.25", "0.2"), ORANGE), ("complex", ("0.5", "0.4", "0.35", "0.3"), BLUE))
    for col_i, (frame, hs, col) in enumerate(specs):
        for row_i, (key, ylab) in enumerate((("slope", f"directional force −dE/ds ({ulab()} mol⁻¹ Å⁻¹)"),
                                              ("curvature", f"directional curvature d²E/ds² ({ulab()} mol⁻¹ Å⁻²)"))):
            ax = axs[row_i, 1 + col_i]
            for h in hs:
                p = S4 / f"grid_{frame}_h{h}.json"
                if not p.exists():
                    ax.text(float(h), 0.5, f"h = {h} Å:\nout of\nmemory\n(> 32 GB)", transform=ax.get_xaxis_transform(),
                            ha="center", va="center", fontsize=7, color=RED)
                    rows_csv.append({"panel": "B-E", "frame": frame, "h_A": float(h), "quantity": key, "status": "OOM"})
                    continue
                d = load(p)
                v = np.array([-r[key] if key == "slope" else r[key] for r in d["rows"]])
                if UNITS == "kcal":
                    v = v * ufac()
                ax.plot(np.full(v.size, float(h)), v, "o", color=col, alpha=0.45, ms=3.5, mec="none")
                ax.errorbar(float(h) + 0.008, v.mean(), yerr=v.std(ddof=1), fmt="_", color="black", ms=9, capsize=2, lw=1)
                for r, vi in zip(d["rows"], v):
                    row = {"panel": "B-E", "frame": frame, "h_A": float(h), "quantity": key,
                           "value": vi, "shift_A": " ".join(f"{s:.4f}" for s in r["shift_A"])}
                    if UNITS == "kcal":
                        row["unit"] = "kcal/mol/A" if key == "slope" else "kcal/mol/A2"
                    rows_csv.append(row)
            if key == "curvature":
                ax.axhline(0, color=GREY, lw=0.6)
            ax.set_xlim(max(float(x) for x in hs) + 0.03, min(float(x) for x in hs) - 0.03)
            ax.set_xlabel("grid spacing h (Å)")
            ax.set_ylabel(ylab, fontsize=8)
            ax.set_title(f"S4 {frame}" + (" (interface direction)" if frame == "complex" else " (internal direction)"), fontsize=9)
            if row_i == 0 and col_i == 0:
                label(ax, "B")

    # (F) 成本 – 精度
    ax = axs[1, 0]
    mk = {"hvp": "o", "fd": "^"}
    for frame, col in (("ligand", ORANGE), ("complex", BLUE)):
        ref = load(S4 / f"fd_{frame}.json")["curvature"]
        for prec in ("f64", "f32"):
            for w in ("hvp", "fd"):
                d = load(S4 / f"cost_{frame}_{w}_{prec}.json")
                err = abs(d["curvature"] - ref) / abs(ref)
                ms = d["seconds"] * 1e3
                ax.loglog(ms, err, mk[w], color=col, ms=7, mfc=col if prec == "f64" else "white", mew=1.4)
                ax.annotate(f"{d['peak_bytes'] / 2 ** 30:.1f} GiB", (ms, err), xytext=(5, -3), textcoords="offset points", fontsize=6.5)
                rows_csv.append({"panel": "F", "frame": frame, "precision": prec, "method": w, "steady_ms": ms,
                                 "rel_err": err, "peak_GiB": d["peak_bytes"] / 2 ** 30})
    from matplotlib.lines import Line2D
    hs_ = [Line2D([], [], marker="o", ls="", color="black", label="HVP"),
           Line2D([], [], marker="^", ls="", color="black", label="central difference of force (δ = 10⁻³ Å)"),
           Line2D([], [], marker="s", ls="", color="black", label="fp64 (filled) / fp32 (open)"),
           Line2D([], [], marker="s", ls="", color=ORANGE, label="ligand"), Line2D([], [], marker="s", ls="", color=BLUE, label="complex")]
    ax.legend(handles=hs_, frameon=False, fontsize=6.5, loc="upper left", ncol=1)
    ax.set_xlabel("steady-state time per curvature (ms, RTX 5090)")
    ax.set_ylabel("relative error of curvature")
    ax.set_ylim(1e-10, 1e5)
    ax.set_yticks([1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e0])
    label(ax, "C")
    fig.tight_layout()
    save(fig, out, fname("v06_fig3_s4"))
    write_csv(out / f"{fname('v06_fig3_s4')}.csv", rows_csv)


# ------------------------------------------------------------------------------------------------------------
def fig5(out):
    fig, axs = plt.subplots(1, 4, figsize=(13.0, 3.4), gridspec_kw={"width_ratios": [1.1, 1, 1, 1]})
    rows_csv = []
    sc = {"contact": BLUE, "no_contact": ORANGE}
    # (A) 同帧能量
    ax = axs[0]
    e = load(A6 / "energy_f64.json")["rows"]
    xs = np.array([float(r["delta_g_pb"]) for r in e])
    ys = np.array([r["dU_rf_kcal"] for r in e])
    for r, x, y in zip(e, xs, ys):
        ax.plot(x, y, "o", color=sc[r["contact_state"]], ms=5, alpha=0.85, mec="none")
        rows_csv.append({"panel": "A", "replica": r["replica"], "frame": r["frame"], "state": r["contact_state"],
                         "old_dG_PB_kcal": x, "engine_dU_rf_kcal": y})
    lo, hi = min(xs.min(), ys.min()) - 5, max(xs.max(), ys.max()) + 5
    ax.plot([lo, hi], [lo, hi], color=GREY, lw=0.6, ls=":")
    ax.text(0.03, 0.97, f"Spearman {spearmanr(xs, ys)[0]:.2f}\ndotted: y = x", transform=ax.transAxes, va="top", fontsize=7.5)
    ax.set_xlabel("old MM/PBSA ΔG_PB (kcal/mol)")
    ax.set_ylabel("engine ΔU_rf (kcal/mol)")
    ax.set_title("18 frames", fontsize=9)
    label(ax, "A")

    reps = [load(A6 / f"phases_{r}_f64.json")["rows"][0] for r in ("rep01", "rep02", "rep03", "rep04", "rep05", "rep06")]
    resp = {r["replica"]: r for r in load(A6 / "response_f64.json")["rows"]}
    order = [r for r in reps if r["contact_state"] == "contact"] + [r for r in reps if r["contact_state"] == "no_contact"]
    xpos = np.arange(len(order))
    for k, (key, ax, ylab) in enumerate((("slope_rf_kJ_per_A", axs[1], f"slope of reaction-field term ({ulab()} mol⁻¹ Å⁻¹)"),
                                         ("curv_rf_kJ_per_A2", axs[2], f"curvature of reaction-field term ({ulab()} mol⁻¹ Å⁻²)"))):
        for i, r in enumerate(order):
            v = np.array([p[key] for p in r["phases"]])
            c = resp[r["replica"]]["coulomb_direct"]["slope_kJ_per_A" if k == 0 else "curv_kJ_per_A2"]
            if UNITS == "kcal":
                v, c = v * ufac(), c * ufac()
            ax.plot(np.full(v.size, i) + np.linspace(-0.15, 0.15, v.size), v, "o", color=sc[r["contact_state"]], ms=3, alpha=0.5, mec="none")
            ax.errorbar(i + 0.3, v.mean(), yerr=v.std(ddof=1), fmt="_", color="black", ms=9, capsize=2, lw=1)
            ax.plot(i + 0.3, c, "x", color=RED, ms=6, mew=1.4)
            qname = key.replace("kJ", "kcal") if UNITS == "kcal" else key
            for p, vi in zip(r["phases"], v):
                rows_csv.append({"panel": "BC"[k], "replica": r["replica"], "state": r["contact_state"], "quantity": qname,
                                 "value": vi, "shift_A": " ".join(f"{s:.4f}" for s in p["shift_A"]), "coulomb_direct": c})
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_xticks(xpos, [r["replica"].replace("rep0", "r") for r in order], fontsize=8)
        ax.set_ylabel(ylab, fontsize=8)
        ax.set_title("6 representative frames × 8 grid phases", fontsize=9)
        if k == 0:
            label(ax, "B")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, label="contact"),
                           Line2D([], [], marker="o", ls="", color=ORANGE, label="no contact"),
                           Line2D([], [], marker="_", ls="", color="black", ms=9, label="phase mean ± SD"),
                           Line2D([], [], marker="x", ls="", color=RED, label="direct Coulomb (no grid)")],
               frameon=False, fontsize=8, loc="lower center", ncol=4, bbox_to_anchor=(0.45, -0.06))

    # (D) 可分辨性：|几何间差| / 相位 SD（单次）与 / 8 相位 SE
    ax = axs[3]
    names = (("dU_rf_kJ", "energy"), ("slope_rf_kJ_per_A", "slope"), ("curv_rf_kJ_per_A2", "curvature"))
    for i, (key, nm) in enumerate(names):
        c = [r[key + "_phase_mean"] for r in reps if r["contact_state"] == "contact"]
        n = [r[key + "_phase_mean"] for r in reps if r["contact_state"] == "no_contact"]
        sd = float(np.sqrt(np.mean([r[key + "_phase_std"] ** 2 for r in reps])))
        diff = abs(np.mean(c) - np.mean(n))
        ax.bar(i - 0.18, diff / sd, 0.34, color=GREY, edgecolor="black", lw=0.6)
        ax.bar(i + 0.18, diff / (sd / np.sqrt(8)), 0.34, color=BLUE, edgecolor="black", lw=0.6)
        row = {"panel": "D", "quantity": nm, "between_state_diff": diff, "phase_sd": sd,
               "ratio_single": diff / sd, "ratio_mean8": diff / (sd / np.sqrt(8))}
        if UNITS == "kcal":  # 比值无量纲，不变；差与 SD 换成 kcal
            row["between_state_diff"], row["phase_sd"] = diff * ufac(), sd * ufac()
            row["unit"] = ("kcal/mol", "kcal/mol/A", "kcal/mol/A2")[i]
        rows_csv.append(row)
    ax.axhline(1, color=RED, lw=0.8, ls="--")
    ax.set_yscale("log")
    ax.set_xticks(range(3), [nm for _, nm in names])
    ax.set_ylabel("|between-state difference| / grid noise")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=GREY, ec="black", label="vs. phase SD (one evaluation)"),
                       plt.Rectangle((0, 0), 1, 1, fc=BLUE, ec="black", label="vs. SE of 8-phase mean")],
              frameon=False, fontsize=6.5, loc="upper right")
    ax.set_title("h = 0.5 Å", fontsize=9)
    label(ax, "C")
    fig.tight_layout()
    save(fig, out, fname("v06_fig5_a6"))
    write_csv(out / f"{fname('v06_fig5_a6')}.csv", rows_csv)


# ------------------------------------------------------------------------------------------------------------
# 图 2：势与能量
TABLE1_POT = (  # 审阅稿 v0.6 Table 1 "Largest discrepancy" 中电势（相对峰值）一列；力一行是相对峰值力。出处见 CSV 的 source 列。
    ("fixed discretization", 6.3e-7, "potential"), ("srfm mol", 6.1e-7, "potential"), ("srfm smol", 5.9e-7, "potential"),
    ("linear salt 0.15 M", 7.4e-7, "potential"), ("srfm spl2/spl4", 7.50e-7, "potential"),
    ("chgm spl2/spl4", 7.4e-7, "potential"), ("bcfl sdh/mdh", 7.6e-7, "potential"),
    ("mg-auto focusing", 8.6e-7, "potential"), ("npbe 1:1, 2:1", 4.2e-7, "potential"),
    ("derived fields", 9.1e-7, "potential"), ("calcforce / elecForce", 2.4e-6, "force"))


def fig2(out):
    fig = plt.figure(figsize=(11.0, 6.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.45, wspace=0.32)
    rows_csv = []
    # (A) 与 APBS 3.4.1
    ax = fig.add_subplot(gs[0, :2])
    items = [(n, v, q, "Table 1 (ligand/small systems)") for n, v, q in TABLE1_POT]
    apbs = ROOT / "experiments/2026-12-06_paper_s4/apbs_183"
    r1 = load(apbs / "s4complex_fixed/report.json")
    r2 = load(apbs / "s4complex_apbsspl4_salt0.15_sdh_spl4/report.json")
    items += [("S4 complex: fixed", r1["scaled_by_source_ratio"]["field"]["max_rel_to_peak"], "potential",
               "apbs_183/s4complex_fixed/report.json"),
              ("S4 complex: spl4, sdh, 0.15 M", r2["apbs_constants_resolve"]["field"]["max_rel_to_peak"], "potential",
               "apbs_183/s4complex_apbsspl4_salt0.15_sdh_spl4/report.json")]
    for i, (n, v, q, src) in enumerate(items):
        col = BLUE if n.startswith("S4 complex") else (RED if q == "force" else ORANGE)
        ax.plot(v, i, "o" if q == "potential" else "D", color=col, ms=6)
        rows_csv.append({"panel": "A", "feature": n, "max_rel_to_peak": v, "quantity": q, "source": src})
    ax.axvline(1e-6, color=GREY, lw=0.8, ls="--")
    ax.text(1.05e-6, len(items) - 0.6, "APBS etol 10⁻⁶", color=GREY, fontsize=7.5)
    ax.set_yticks(range(len(items)), [n for n, *_ in items], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(2e-7, 5e-6)
    ax.set_xticks([3e-7, 1e-6, 3e-6], ["3×10⁻⁷", "10⁻⁶", "3×10⁻⁶"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("largest discrepancy relative to peak (potential ●, force ◆)")
    ax.set_title("agreement with APBS 3.4.1 on identical inputs", fontsize=9)
    label(ax, "A")
    # (B) 收敛
    ax = fig.add_subplot(gs[0, 2])
    phy = load(ROOT / "experiments/2026-12-06_jaxpbsa3_physics/probe_physics.json")
    for key, nm, col, mk in (("manufactured_variable", "manufactured, variable ε, κ̄² (MG-PCG)", BLUE, "o"),
                             ("manufactured_dst", "manufactured, uniform ε (DST)", ORANGE, "s")):
        h = np.array([r["h"] for r in phy[key]["rows"]]); e = np.array([r["max_err"] for r in phy[key]["rows"]])
        ax.loglog(h, e, mk + "-", color=col, ms=4, lw=1.1, label=nm)
        rows_csv += [{"panel": "B", "case": key, "h_A": a, "error": b, "error_kind": "max abs potential error"} for a, b in zip(h, e)]
    sl = phy["dielectric_slab"]["rows"]
    h = np.array([r["h"] for r in sl]); e = np.array([abs(r["rel_err"]) for r in sl])
    ax.loglog(h, e, "D-", color=RED, ms=4, lw=1.1, label="dielectric slab, |rel. energy error|")
    rows_csv += [{"panel": "B", "case": "dielectric_slab", "h_A": a, "error": b, "error_kind": "relative reaction-field energy error"} for a, b in zip(h, e)]
    x = np.array([0.5, 0.0625])
    ax.loglog(x, 3e-2 * (x / 0.5) ** 2, color=GREY, lw=0.8)
    ax.text(0.09, 1.3e-3, "∝ h²", color=GREY, fontsize=8)
    ax.set_xticks([0.0625, 0.125, 0.25, 0.5], ["0.0625", "0.125", "0.25", "0.5"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("grid spacing h (Å)")
    ax.set_ylabel("error")
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    ax.set_title("second-order convergence", fontsize=9)
    label(ax, "B")
    # (C) 解析对照 vs w、h
    m05 = load(ROOT / "experiments/2026-12-05_jaxpbsa3_m05/probe_m05.json") + load(ROOT / "experiments/2026-12-05_jaxpbsa3_m05/probe_m05_fine.json")
    rad = load(ROOT / "experiments/2026-12-05_jaxpbsa3_kirkwood/radial_reference.json")
    for j, (case, title) in enumerate((("born", "Born ion"), ("kirkwood_s1", "Kirkwood, eccentric charge"), ("debye_huckel", "Debye–Hückel, 0.15 M"))):
        ax = fig.add_subplot(gs[1, j])
        rs = [r for r in m05 if r["case"] == case]
        ax.axhline(rs[0]["analytic"], color="black", lw=0.9, ls="--", label="sharp-interface analytic")
        if case in rad:
            ws = np.array(sorted(float(k) for k in rad[case]["smoothed"]))
            ax.plot(ws, [rad[case]["smoothed"][str(w) if str(w) in rad[case]["smoothed"] else repr(w)] for w in ws], "-", color=GREY, lw=1.2,
                    label="exact 1D smoothed sphere")
            rows_csv += [{"panel": "C", "case": case, "w_A": w, "energy_kcal": rad[case]["smoothed"][str(w) if str(w) in rad[case]["smoothed"] else repr(w)], "source": "1D reference"} for w in ws]
        for hh, mk, col in ((0.25, "o", ORANGE), (0.125, "s", BLUE), (0.0625, "D", RED)):
            sel = [r for r in rs if abs(r["h"] - hh) < 1e-9]
            ax.plot([r["w"] for r in sel], [r["U"] for r in sel], mk, color=col, ms=5, mfc="white", mew=1.3, label=f"3D grid, h = {hh} Å")
            rows_csv += [{"panel": "C", "case": case, "w_A": r["w"], "h_A": r["h"], "energy_kcal": r["U"], "source": "3D engine U"} for r in sel]
        ax.set_xlim(-0.01, 0.32)
        ax.set_xlabel("smoothing width w (Å)")
        if j == 0:
            ax.set_ylabel("reaction-field energy (kcal/mol)")
            label(ax, "C")
        ax.set_title(title, fontsize=9)
        if j == 2:
            from matplotlib.lines import Line2D
            hd, lb = ax.get_legend_handles_labels()
            hd.insert(1, Line2D([], [], color=GREY, lw=1.2)); lb.insert(1, "exact 1D smoothed sphere (Born, Kirkwood)")
            ax.legend(hd, lb, frameon=False, fontsize=6.5, loc="lower left")
    save(fig, out, "v06_fig2_pb")
    write_csv(out / "v06_fig2_pb.csv", rows_csv)


# ------------------------------------------------------------------------------------------------------------
# 图 1：框架（示意，无数据）
def fig1(out):
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(11.0, 4.4))
    ax.set_xlim(0, 11.2); ax.set_ylim(0, 4.4); ax.axis("off")

    def box(x, y, w, h, text, fc="#edf3f7", ec=BLUE, fs=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08", fc=fc, ec=ec, lw=1.1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x0, y0, x1, y1, col="black"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, lw=1.0, color=col,
                                     shrinkA=0, shrinkB=0))

    W, H, Y1 = 2.0, 1.0, 3.25
    xs = (0.1, 2.35, 4.6, 6.85, 9.1)
    texts = ("inputs\nPQR · APBS input\nOpenMM frames · arrays",
             "model\nsource · dielectric\nlinear / nonlinear ions\nboundary · w, ε, salt",
             "lowering\nfields(x): sources, face ε,\nκ̄², boundary values",
             "single-state core\nPCG + multigrid · DST\nNewton (NPB)\nstatus, residual",
             "energy\nU = ΔJ* − ΔW_out\n(solvent − reference)")
    styles = (("white", GREY), ("#edf3f7", BLUE), ("#edf3f7", BLUE), ("#edf3f7", BLUE), ("#fbefe2", ORANGE))
    for x, t, (fc, ec) in zip(xs, texts, styles):
        box(x, Y1, W, H, t, fc=fc, ec=ec)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(a + W, Y1 + H / 2, b, Y1 + H / 2)
    # 导数：由能量框引出一条横线，向下分到四个框
    Y2, H2 = 1.55, 1.05
    rail = 2.95
    ax.plot([xs[4] + W / 2, xs[4] + W / 2], [Y1, rail], color=ORANGE, lw=1.0)
    ax.plot([xs[1] + W / 2, xs[4] + W / 2], [rail, rail], color=ORANGE, lw=1.0)
    dtexts = ("envelope theorem\nforces, ∂U/∂q, ∂U/∂radii,\nparameter gradients\n(no extra solve)",
              "implicit differentiation\ncustom_jvp + linear solve\nJVP / VJP of the solution",
              "reduced HVP\none tangent solve\nper direction",
              "reliability\nstatus · grad_valid\nhvp / error / egg-box\nreports")
    for x, t in zip(xs[1:], dtexts):
        arrow(x + W / 2, rail, x + W / 2, Y2 + H2, col=ORANGE)
        box(x, Y2, W, H2, t, fc="#fbefe2" if "reliability" not in t else "white", ec=ORANGE if "reliability" not in t else GREY)
    ax.text(xs[1] - 0.1, rail + 0.07, "derivatives of the same discrete functional", fontsize=7.5, color=ORANGE, ha="left", va="bottom")
    # 两条应用路径（共用单态核心）
    box(0.1, 0.15, 5.2, 0.95, "APBS-compatible path: same discretization as APBS 3.4.1;\nmaps, boundary values, energies and forces checked feature by feature", fc="white", ec=GREY, fs=7.5)
    box(5.55, 0.15, 5.55, 0.95, "online MM/PBSA path: OpenMM reporter → bounded queue →\nworker on the same GPU (binary-SES scoring path of the cohorts)", fc="white", ec=GREY, fs=7.5)
    ax.text(5.6, 1.22, "both paths call the same single-state core", fontsize=7.5, color=GREY, ha="center")
    save(fig, out, "v06_fig1_framework")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--units", choices=("kj", "kcal"), default="kj",
                    help="kj（默认）：v0.6 的四张图；kcal：只画图 3、图 5，kcal/mol 与 Å，输出 v08_*")
    a = ap.parse_args()
    global UNITS
    UNITS = a.units
    a.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
    if UNITS == "kj":
        fig1(a.out)
        fig2(a.out)
    fig3(a.out)
    fig5(a.out)


if __name__ == "__main__":
    main()
