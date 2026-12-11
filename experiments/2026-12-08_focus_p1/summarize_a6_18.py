"""a6 全部 18 帧（代表帧 a6_fulda/a6_focus.json + 其余 12 帧 item3/a6_others.json）逐帧 8 相位均值 ± SD；
按副本（统计单位，3 帧均值）比较两种几何；单相位分离检查。→ item3/a6_18_summary.json"""
import json
import numpy as np
rows = json.load(open("a6_fulda/a6_focus.json"))["rows"] + json.load(open("item3/a6_others.json"))["rows"]
fr = {}
for x in rows:
    fr.setdefault((x["replica"], x["frame"]), []).append(x)
out = {"frames": [], "replicas": {}}
for (rep, f), xs in sorted(fr.items()):
    sl = np.array([x["slope_rf"] for x in xs]); cu = np.array([x["curv_rf"] for x in xs])
    out["frames"].append({"replica": rep, "frame": f, "time_ps": xs[0]["time_ps"], "ligN_asp189_A": xs[0]["ligN_asp189_A"],
                          "state": xs[0]["contact_state"], "n_phases": len(xs), "slope": [float(sl.mean()), float(sl.std(ddof=1))],
                          "curv": [float(cu.mean()), float(cu.std(ddof=1))], "slope_min": float(sl.min()), "slope_max": float(sl.max())})
for r in sorted({f["replica"] for f in out["frames"]}):
    fs = [f for f in out["frames"] if f["replica"] == r]
    out["replicas"][r] = {"state": fs[0]["state"], "slope_frames": [round(f["slope"][0], 1) for f in fs],
                          "curv_frames": [round(f["curv"][0], 1) for f in fs],
                          "slope_mean": float(np.mean([f["slope"][0] for f in fs])), "curv_mean": float(np.mean([f["curv"][0] for f in fs]))}
for k in ("slope", "curv"):
    c = [v[f"{k}_mean"] for v in out["replicas"].values() if v["state"] == "contact"]
    n = [v[f"{k}_mean"] for v in out["replicas"].values() if v["state"] != "contact"]
    out[k] = {"contact_reps": c, "no_contact_reps": n, "diff": float(np.mean(c) - np.mean(n)),
              "between_replica_sd": [float(np.std(c, ddof=1)), float(np.std(n, ddof=1))],
              "mean_within_frame_phase_sd": float(np.mean([f[k][1] for f in out["frames"]]))}
cs = [f for f in out["frames"] if f["state"] == "contact"]; ns = [f for f in out["frames"] if f["state"] != "contact"]
out["single_phase_separation"] = {"contact_min_slope": min(f["slope_min"] for f in cs), "no_contact_max_slope": max(f["slope_max"] for f in ns),
                                  "frame_mean_contact_min": min(f["slope"][0] for f in cs), "frame_mean_no_contact_max": max(f["slope"][0] for f in ns)}
json.dump(out, open("item3/a6_18_summary.json", "w"), indent=1)
for f in out["frames"]:
    print(f["replica"], f["frame"], f["state"], "%.2f Å" % f["ligN_asp189_A"], "slope %.1f±%.1f [%.1f,%.1f]  curv %.1f±%.1f" % (*f["slope"], f["slope_min"], f["slope_max"], *f["curv"]))
for r, v in out["replicas"].items():
    print(r, v)
print({k: out[k] for k in ("slope", "curv", "single_phase_separation")})
