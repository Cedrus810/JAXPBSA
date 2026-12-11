"""Read the raw engine outputs behind the kJ/nm numbers of the paper main text
and print each value in kJ (as recorded) and in kcal/mol (÷ 4.184).

Used for the v0.8 unit conversion (see unit_conversion.md). Read-only.
Run: python3 extract_raw.py   (stdlib only)
"""
import json
import statistics as st
from pathlib import Path

K = 4.184
E = Path(__file__).resolve().parents[1]
S4 = E / "2026-12-06_paper_s4"
A6 = E / "2026-12-06_paper_a6"
FP = E / "2026-12-08_focus_p1"


def j(p):
    return json.loads(Path(p).read_text())


def pr(tag, v):
    if isinstance(v, (list, tuple)):
        print(f"{tag}: kJ {[round(x, 6) for x in v]}  kcal {[round(x / K, 6) for x in v]}")
    else:
        print(f"{tag}: kJ {v:.6g}  kcal {v / K:.6g}")


def ms(rows, key):
    xs = [r[key] for r in rows]
    return st.mean(xs), st.stdev(xs), min(xs), max(xs), xs


print("=== S4-2 multi-step FD (summary.json)")
d = j(S4 / "summary.json")
for f in ("ligand", "complex"):
    x = d[f"S4-2 {f}"]
    pr(f"{f} slope", x["slope"]); pr(f"{f} curvature", x["curvature"])
    se = min(abs(r["slope_err"]) for r in x["rows"]); ce = min(abs(r["curv_err"]) for r in x["rows"])
    pr(f"{f} min |slope_err|", se); pr(f"{f} min |curv_err|", ce)
    for r in x["rows"]:
        if abs(r["delta_A"] - 0.1) < 1e-12:
            pr(f"{f} curv_err at 0.1 A", r["curv_err"])

print("=== S4-4 grid x phase")
for k, v in d.items():
    if k.startswith("S4-4") and v:
        for q in ("energy", "slope", "curvature"):
            pr(f"{k} {q} mean/std/min/max", [v[q]["mean"], v[q]["std"], v[q]["min"], v[q]["max"]])

print("=== a6 uniform (S4 summary a6-4 f64)")
a = d["a6-4 f64"]
print(json.dumps({k: v for k, v in a.items() if k != "per_replica"})[:3000])
pr("mean of 6 within-frame slope phase SD", st.mean(r["slope_rf_kJ_per_A_phase_std"] for r in a["per_replica"]))
pr("mean of 6 within-frame curv phase SD", st.mean(r["curv_rf_kJ_per_A2_phase_std"] for r in a["per_replica"]))

print("=== a6 uniform representative frames (response_f64.json)")
r6 = j(A6 / "fulda_5090" / "response_f64.json")
print(json.dumps(r6)[:200])

print("=== S4 focusing")
for name, p in [("hc0.5 hf0.25", FP / "p1_yayoi30/hf0.25.json"), ("hc0.5 hf0.1875", FP / "p1_yayoi30/hf0.1875.json"),
                ("hc0.5 hf0.125", FP / "p1_fulda/hf0.125.json"), ("hc0.35 hf0.1875", FP / "p1_fulda_hc0.35/hf0.1875.json"),
                ("hc0.35 hf0.125", FP / "p1_fulda_hc0.35/hf0.125.json"),
                ("single 0.5", FP / "single/s4_single_h0.5.json"), ("single 0.35", FP / "single/s4_single_h0.35.json"),
                ("single 0.3", FP / "single/s4_single_h0.3.json"),
                ("margin3", FP / "item3/s4_margin3.json"), ("margin7", FP / "item3/s4_margin7.json")]:
    rows = j(p)["rows"]
    for q in ("slope", "curvature"):
        m, s, lo, hi, xs = ms(rows, q)
        pr(f"{name} {q} mean/sd/min/max", [m, s, lo, hi])
    if name in ("margin3", "margin7", "hc0.5 hf0.125", "hc0.35 hf0.125"):
        pr(f"{name} per-phase curv", [r["curvature"] for r in rows])
# matched-phase curvature differences
c05 = [r["curvature"] for r in j(FP / "p1_fulda/hf0.125.json")["rows"]]
c035 = [r["curvature"] for r in j(FP / "p1_fulda_hc0.35/hf0.125.json")["rows"]]
pr("max |curv hc0.5 - hc0.35| at hf0.125", max(abs(x - y) for x, y in zip(c05, c035)))
m3 = [r["curvature"] for r in j(FP / "item3/s4_margin3.json")["rows"]]
m7 = [r["curvature"] for r in j(FP / "item3/s4_margin7.json")["rows"]]
pr("max |curv margin3 - margin7|", max(abs(x - y) for x, y in zip(m3, m7)))
pr("mean diff default - margin3", st.mean(c05) - st.mean(m3))
pr("SE default / margin3 / margin7", [st.stdev(c05) / 8 ** 0.5, st.stdev(m3) / 8 ** 0.5, st.stdev(m7) / 8 ** 0.5])

print("=== sphere reference and table 7")
ref = j(FP / "sphere/reference.json")
pr("ref E", ref["E_kJ"]); pr("ref slope", ref["slope"]); pr("ref curv", ref["curvature"])
for name, p in [("single 0.5", "single/sphere_single_h0.5.json"), ("single 0.35", "single/sphere_single_h0.35.json"),
                ("single 0.25", "single/sphere_single_h0.25.json"), ("single 0.1875", "single/sphere_single_h0.1875.json"),
                ("focus 0.25", "sphere/focus_hf0.25.json"), ("focus 0.125", "sphere/focus_hf0.125.json"),
                ("focus 0.0625", "sphere/focus_hf0.0625.json"), ("uniform 0.25", "sphere/uniform_h0.25.json")]:
    rows = j(FP / p)["rows"]
    out = []
    for q, rk in (("E_kJ", "E_kJ"), ("slope", "slope"), ("curvature", "curvature")):
        m, s, *_ = ms(rows, q)
        out += [m - ref[rk], s]
    pr(f"{name} Ebias/sd slopebias/sd curvbias/sd", out)
    if name == "focus 0.0625":
        m, s, *_ = ms(rows, "curvature")
        pr("focus0.0625 curv SE", s / 8 ** 0.5)
u = j(FP / "sphere/uniform_h0.25.json")["rows"]; f = j(FP / "sphere/focus_hf0.25.json")["rows"]
for q in ("E_kJ", "slope", "curvature"):
    pr(f"max per-phase |uniform0.25 - focus0.25| {q}", max(abs(x[q] - y[q]) for x, y in zip(u, f)))
    pr(f"|mean diff| {q}", abs(st.mean(x[q] for x in u) - st.mean(y[q] for y in f)))

print("=== a6 focusing (6 representative frames)")
s6 = j(FP / "a6_fulda/summary.json")
for q in ("slope_rf", "curv_rf"):
    pr(f"{q} diff", s6[q]["diff"]); pr(f"{q} between_replica_sd", s6[q]["between_replica_sd"])
    pr(f"{q} mean_phase_sd", s6[q]["mean_phase_sd"])
rows = j(FP / "a6_fulda/a6_focus.json")["rows"]
for state in ("contact", "no_contact"):
    sl = [r["C"]["slope"] - r["L"]["slope"] for r in rows if r["contact_state"] == state]
    pr(f"per-phase slope_rf range {state}", [min(sl), max(sl)])
print("=== a6 18 frames")
s18 = j(FP / "item3/a6_18_summary.json")
for q in ("slope", "curv"):
    pr(f"{q} contact reps", s18[q]["contact_reps"]); pr(f"{q} no_contact reps", s18[q]["no_contact_reps"])
    pr(f"{q} diff", s18[q]["diff"]); pr(f"{q} between sd", s18[q]["between_replica_sd"])
    pr(f"{q} mean within-frame phase sd", s18[q]["mean_within_frame_phase_sd"])
for fr in s18["frames"]:
    if (fr["replica"], fr["frame"]) in (("rep01", 624), ("rep02", 629)):
        pr(f"{fr['replica']} {fr['frame']} slope", fr["slope"][0])
for m in (3, 7):
    sm = j(FP / f"item3/a6_margin{m}_summary.json")
    pr(f"margin{m} slope diff / curv diff", [sm["slope_rf"]["diff"], sm["curv_rf"]["diff"]])
