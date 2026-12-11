"""论文第 1、2 组结果汇总：从 fulda_5090/、apbs_183/、../2026-12-06_paper_a6/fulda_5090/ 的 JSON 生成 summary.md 与 summary.json。只读。"""
import json
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
A = S.parent / "2026-12-06_paper_a6"
F, FA = S / "fulda_5090", A / "fulda_5090"
out, md = {}, []


def load(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


# S4-1
md.append("## S4-1 复合物对 APBS 3.4.1（183 CPU）\n")
for tag, d in (("固定离散（spl0、mol、zero、无盐）", "s4complex_fixed"),
               ("spl4 + spl4、sdh、0.15 M（JAX 自建面介电）", "s4complex_apbsspl4_salt0.15_sdh_spl4")):
    r = load(S / "apbs_183" / d / "report.json")
    if r is None:
        continue
    if "apbs_constants_resolve" in r:
        c = r["apbs_constants_resolve"]
        row = {"pot_max_rel_peak": c["field"]["max_rel_to_peak"], "relres": c["apbs_pot_relres_under_jax_operator"],
               "energy_diff_kT": c["energy_kT_diff"], "energy_apbs_kT": r["energy_kT"]["apbs"],
               "face_max_rel_diff": r.get("face_mismatch", {}).get("face_max_rel_diff"),
               "shell_rel_peak": r.get("boundary", {}).get("shell_max_rel_to_peak_apbs_constants"),
               "access_max_abs_diff": r.get("salt", {}).get("access_max_abs_diff")}
    else:
        c = r["scaled_by_source_ratio"]
        row = {"pot_max_rel_peak": c["field"]["max_rel_to_peak"], "relres": c["apbs_pot_relres_under_jax_operator"],
               "energy_diff_kT": c["energy_kT_diff"], "energy_apbs_kT": r["energy_kT"]["apbs"],
               "face_fraction_differ": r["face_fraction_differ"], "charge_map_max_abs_diff": r["charge_map_max_abs_diff"]}
    out[f"S4-1 {d}"] = row
    md.append(f"- {tag}：" + "，".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
md.append("")

# S4-2
md.append("## S4-2 多步长中心差分（5090 fp64，tol 1e-10）\n")
md.append("| 帧 | 网格 | dE/ds | d²E/ds² | 斜率误差最小（δ） | 曲率误差最小（δ） |\n|---|---|---:|---:|---|---|")
for f in ("ligand", "complex"):
    d = load(F / f"fd_{f}.json")
    se = min(d["rows"], key=lambda r: abs(r["slope_err"]))
    ce = min(d["rows"], key=lambda r: abs(r["curv_err"]))
    out[f"S4-2 {f}"] = {"slope": d["slope"], "curvature": d["curvature"], "rows": d["rows"]}
    md.append(f"| {f} | {d['grid_shape']} | {d['slope']:.4f} | {d['curvature']:.4f} | {se['slope_err']:.2e}（{se['delta_A']:.1e} Å） | {ce['curv_err']:.2e}（{ce['delta_A']:.1e} Å） |")
md.append("\n单位：kJ/mol/Å、kJ/mol/Å²（s 为位移参数，Å）。\n")

# S4-3
md.append("## S4-3 HVP 对力的中心差分（δ = 1e-3 Å，5090，3 次稳态中位数）\n")
md.append("| 帧 | 精度 | 方法 | 稳态 ms | 峰值 GiB | 相对误差（对 fp64 HVP，tol 1e-10） |\n|---|---|---|---:|---:|---:|")
for f in ("ligand", "complex"):
    ref = load(F / f"fd_{f}.json")["curvature"]
    for p in ("f64", "f32"):
        for w in ("hvp", "fd"):
            d = load(F / f"cost_{f}_{w}_{p}.json")
            err = abs(d["curvature"] - ref) / abs(ref)
            out[f"S4-3 {f} {p} {w}"] = {"ms": d["seconds"] * 1e3, "peak_GiB": d["peak_bytes"] / 2 ** 30, "rel_err": err}
            md.append(f"| {f} | {p} | {w} | {d['seconds'] * 1e3:.1f} | {d['peak_bytes'] / 2 ** 30:.2f} | {err:.1e} |")
md.append("")

# S4-4
md.append("## S4-4 网格间距 × 亚格点相位（固定 w = 0.03 nm，8 个相位，fp64）\n")
md.append("| 帧 | h Å | 网格 | 能量 均值 ± SD | 斜率 均值 ± SD [min, max] | 曲率 均值 ± SD [min, max] | 峰值 GiB |\n|---|---:|---|---|---|---|---:|")
for f, hs in (("ligand", ("0.5", "0.4", "0.3", "0.25", "0.2")), ("complex", ("0.5", "0.4", "0.35", "0.3"))):
    for h in hs:
        d = load(F / f"grid_{f}_h{h}.json")
        if d is None:
            md.append(f"| {f} | {h} | — | 失败（见 grid_{f}_h{h}.log） | | | |")
            out[f"S4-4 {f} h{h}"] = None
            continue
        s = d["summary"]
        out[f"S4-4 {f} h{h}"] = {"grid": d["grid_shape"], **s, "peak_GiB": d["peak_bytes"] / 2 ** 30}
        md.append(f"| {f} | {h} | {d['grid_shape']} | {s['energy']['mean']:.2f} ± {s['energy']['std']:.2f} | "
                  f"{s['slope']['mean']:.2f} ± {s['slope']['std']:.2f} [{s['slope']['min']:.1f}, {s['slope']['max']:.1f}] | "
                  f"{s['curvature']['mean']:.1f} ± {s['curvature']['std']:.1f} [{s['curvature']['min']:.1f}, {s['curvature']['max']:.1f}] | "
                  f"{d['peak_bytes'] / 2 ** 30:.1f} |")
md.append("")

# a6-2
d = load(FA / "energy_f64.json")
if d:
    md.append("## a6-2 18 帧：旧 MM/PBSA ΔG_PB 与 3.0 ΔU_rf（kcal/mol，fp64，h 0.5 Å）\n")
    md.append("| 副本 | 帧 | 时间 ps | 状态 | N–Asp189 Å | 旧 ΔG_PB | 3.0 ΔU_rf |\n|---|---:|---:|---|---:|---:|---:|")
    xs, ys, st = [], [], []
    for r in d["rows"]:
        xs.append(float(r["delta_g_pb"])); ys.append(r["dU_rf_kcal"]); st.append(r["contact_state"])
        md.append(f"| {r['replica']} | {r['frame']} | {r['time_ps']:.0f} | {r['contact_state']} | {r['ligN_asp189_A']:.2f} | {xs[-1]:.2f} | {ys[-1]:.2f} |")
    xs, ys, st = np.array(xs), np.array(ys), np.array(st)
    from scipy.stats import pearsonr, spearmanr
    g = {s_: {"old_mean": float(xs[st == s_].mean()), "old_sd": float(xs[st == s_].std(ddof=1)),
              "new_mean": float(ys[st == s_].mean()), "new_sd": float(ys[st == s_].std(ddof=1)), "n": int((st == s_).sum())}
         for s_ in ("contact", "no_contact")}
    out["a6-2"] = {"pearson": float(pearsonr(xs, ys)[0]), "spearman": float(spearmanr(xs, ys)[0]),
                   "mean_offset_new_minus_old": float((ys - xs).mean()), "groups": g}
    md.append(f"\nPearson {out['a6-2']['pearson']:.3f}，Spearman {out['a6-2']['spearman']:.3f}；平均偏移（3.0 − 旧）{out['a6-2']['mean_offset_new_minus_old']:.1f}。"
              + "；".join(f"{k}：旧 {v['old_mean']:.1f} ± {v['old_sd']:.1f}，3.0 {v['new_mean']:.1f} ± {v['new_sd']:.1f}（n {v['n']}）" for k, v in g.items()) + "\n")

# a6-3 / a6-4
for p in ("f64", "f32"):
    d = load(FA / f"response_{p}.json")
    if d is None:
        continue
    md.append(f"## a6-3 代表帧沿接近方向（{p}，h 0.5 Å；kJ/mol、Å）\n")
    md.append("| 副本 | 状态 | ΔU_rf | 斜率 rf（C / L） | 曲率 rf（C / L） | 直接库仑 斜率 / 曲率 |\n|---|---|---:|---|---|---|")
    for r in d["rows"]:
        c = r["coulomb_direct"]
        md.append(f"| {r['replica']} | {r['contact_state']} | {r['dU_rf_kJ']:.1f} | {r['slope_rf_kJ_per_A']:.1f}（{r['slope_parts']['C']:.1f} / {r['slope_parts']['L']:.1f}） | "
                  f"{r['curv_rf_kJ_per_A2']:.0f}（{r['curv_parts']['C']:.0f} / {r['curv_parts']['L']:.0f}） | {c['slope_kJ_per_A']:.1f} / {c['curv_kJ_per_A2']:.1f} |")
    md.append("")
    rows = [load(FA / f"phases_{r}_{p}.json") for r in ("rep01", "rep02", "rep03", "rep04", "rep05", "rep06")]
    if any(x is None for x in rows):
        continue
    rows = [x["rows"][0] for x in rows]
    md.append(f"## a6-4 相位波动与几何间差异（{p}，h 0.5 Å，8 个相位）\n")
    md.append("| 量 | contact 均值（副本 SD） | no_contact 均值（副本 SD） | 差 | 单次求值相位 SD（合并） | 8 相位均值 SE |\n|---|---:|---:|---:|---:|---:|")
    res = {}
    for key in ("dU_rf_kJ", "slope_rf_kJ_per_A", "curv_rf_kJ_per_A2"):
        c = [x[key + "_phase_mean"] for x in rows if x["contact_state"] == "contact"]
        n = [x[key + "_phase_mean"] for x in rows if x["contact_state"] == "no_contact"]
        sd = float(np.sqrt(np.mean([x[key + "_phase_std"] ** 2 for x in rows])))
        res[key] = {"contact_mean": float(np.mean(c)), "contact_rep_sd": float(np.std(c, ddof=1)),
                    "no_contact_mean": float(np.mean(n)), "no_contact_rep_sd": float(np.std(n, ddof=1)),
                    "diff": float(np.mean(c) - np.mean(n)), "phase_sd": sd, "phase_se8": sd / np.sqrt(8)}
        v = res[key]
        md.append(f"| {key} | {v['contact_mean']:.1f}（{v['contact_rep_sd']:.1f}） | {v['no_contact_mean']:.1f}（{v['no_contact_rep_sd']:.1f}） | {v['diff']:.1f} | {v['phase_sd']:.1f} | {v['phase_se8']:.1f} |")
    out[f"a6-4 {p}"] = {"per_replica": [{k: x[k] for k in x if k.endswith(("_phase_mean", "_phase_std")) or k in ("replica", "contact_state")} for x in rows], "groups": res}
    md.append("")

(S / "summary.md").write_text("# 论文第 1、2 组结果汇总（summarize.py 生成）\n\n" + "\n".join(md) + "\n")
(S / "summary.json").write_text(json.dumps(out, indent=1, default=float))
print("\n".join(md))
