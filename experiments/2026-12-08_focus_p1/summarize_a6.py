"""a6_focus.json 汇总：每帧 8 相位的均值 ± SD、两种几何之差、副本间 SD。→ <输入>_summary.json 与打印。"""
import json
import sys
import numpy as np
p = sys.argv[1] if len(sys.argv) > 1 else "a6_fulda/a6_focus.json"
r = json.load(open(p)); rows = r["rows"]
out = {"fine_shape": r["fine_shape"], "n_rows": len(rows),
       "all_status_0": all(v == 0 for x in rows for s in ("C", "L") for v in x[s]["status"].values()),
       "peak_GiB": max(x["peak_bytes"] or 0 for x in rows) / 2 ** 30,
       "median_s_per_phase": {s: float(np.median([x[s]["seconds"] for x in rows])) for s in ("C", "L")}, "frames": {}}
print({k: v for k, v in out.items() if k != "frames"})
for rp in sorted({x["replica"] for x in rows}):
    xs = [x for x in rows if x["replica"] == rp]
    f = {"contact_state": xs[0]["contact_state"], "coulomb_direct": xs[0]["coulomb_direct"]}
    for k, g in (("slope_rf", lambda x: x["slope_rf"]), ("curv_rf", lambda x: x["curv_rf"]),
                 ("L_slope", lambda x: x["L"]["slope"]), ("L_curv", lambda x: x["L"]["curvature"])):
        v = np.array([g(x) for x in xs]); f[k] = [float(v.mean()), float(v.std(ddof=1))]
    out["frames"][rp] = f
    print(rp, f["contact_state"], {k: [round(a, 1) for a in f[k]] for k in ("slope_rf", "curv_rf", "L_slope", "L_curv")},
          "coul slope %.1f curv %.1f" % (f["coulomb_direct"]["slope_kJ_per_A"], f["coulomb_direct"]["curv_kJ_per_A2"]))
for k in ("slope_rf", "curv_rf"):
    c = [v[k][0] for v in out["frames"].values() if v["contact_state"] == "contact"]
    n = [v[k][0] for v in out["frames"].values() if v["contact_state"] != "contact"]
    sd = float(np.mean([v[k][1] for v in out["frames"].values()]))
    out[k] = {"contact": c, "no_contact": n, "diff": float(np.mean(c) - np.mean(n)), "between_replica_sd": [float(np.std(c, ddof=1)), float(np.std(n, ddof=1))],
              "mean_phase_sd": sd, "se_8phase": sd / np.sqrt(8)}
    print(k, {kk: (np.round(vv, 1).tolist() if isinstance(vv, list) else round(vv, 1)) for kk, vv in out[k].items()})
dst = p[:-5] + "_summary.json"  # 2026-12-09 修：原写法对 a6_focus.json 以外的文件名会覆盖输入本身
assert dst != p
json.dump(out, open(dst, "w"), indent=1)
