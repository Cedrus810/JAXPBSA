#!/usr/bin/env python3
"""BioEmu2 起点（v21mb1/v21mb2）的实验对照，口径照 2026-11-08_ppi_r4/r4_protocol.md §8（冻结）。

直接复用 R4 的 endpoints() 和 boot()（Spearman ρ(−score, pKd)、Kendall τ-b、成对一致率；
分层 bootstrap 20000 次、种子 20261108：每样本抽 2 个起点、每个起点抽 3 个副本），只把模型换成本包的两个。
集合：all8、l10a_double5、no_p12q7。
可算的项：JAXPBSA 1–20 ns 主评分；MD ΔSASA（frames.csv 的 sasa_complex − sasa_receptor − sasa_ligand，副本均值）。
本包没有的项（1–10/10–20 ns 窗口、Amber PB/GB、起点单帧、起点 ΔSASA/接触、N1 细网格）不计算，在报告中写“缺失”。
同表附上 R4 旧起点（v21m1/v21m2）对应行，直接读 2026-11-08_ppi_r4/stats/experiment_endpoints.csv，不重算。
输出：stats/experiment_endpoints.csv、stats/experiment_samples.csv。183 上只读运行（numpy/scipy）。
"""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
SRC = EXP / "2026-11-08_ppi_r4/scripts/r4_experiment_compare.py"
spec = importlib.util.spec_from_file_location("r4", SRC)
r4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r4)
r4.MODELS = ("v21mb1", "v21mb2")
SAMPLES, SETS, REPS = r4.SAMPLES, r4.SETS, r4.REPS


def main():
    lab = {r["peptide_name"]: r for r in csv.DictReader((r4.P / "pilot_measurements.csv").open())}
    pkd = {s: 9.0 - np.log10(float(lab[s]["value_nM"])) for s in SAMPLES}
    score = {s: {m: [json.loads((HERE / "scores_1_20" / s / m / r / "summary.json").read_text())["delta_g_mmpbsa_mean"]
                     for r in REPS] for m in r4.MODELS} for s in SAMPLES}
    dsasa = {}
    for s in SAMPLES:
        dsasa[s] = {}
        for m in r4.MODELS:
            vals = []
            for r in REPS:
                fr = list(csv.DictReader((HERE / "scores_1_20" / s / m / r / "frames.csv").open()))
                v = [float(x["sasa_complex"]) - float(x["sasa_receptor"]) - float(x["sasa_ligand"]) for x in fr if not x["flag"]]
                vals.append(float(np.mean(v)))
            dsasa[s][m] = vals
    meth = {"jaxpbsa_1-20": (score, -1), "md_dsasa": (dsasa, -1)}
    rows = []
    for name, (values, sign) in meth.items():
        for sn, samples in SETS.items():
            pe = r4.endpoints(sign * np.asarray(r4.point(values, samples)), [pkd[s] for s in samples])
            bt = r4.boot(values, pkd, samples, sign, False)
            q = np.percentile(bt, [2.5, 50, 97.5], axis=0)
            for i, e in enumerate(("spearman_rho", "kendall_tau_b", "pair_concordance")):
                rows.append(dict(starts="BioEmu2 v21mb1/v21mb2", method=name, set=sn, n=len(samples), endpoint=e,
                                 point=round(pe[i], 3), boot_median=round(q[1, i], 3), ci2_5=round(q[0, i], 3),
                                 ci97_5=round(q[2, i], 3), resample="starts then replicas"))
    old = EXP / "2026-11-08_ppi_r4/stats/experiment_endpoints.csv"
    for r in csv.DictReader(old.open()):
        if r["method"] in ("jaxpbsa_1-20", "md_dsasa"):
            rows.append(dict(starts="R4 v21m1/v21m2 (2026-11-08)", **r))
    (HERE / "stats").mkdir(exist_ok=True)
    with (HERE / "stats/experiment_endpoints.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    srows = [dict(sample=s, Kd_nM=float(lab[s]["value_nM"]), pKd=round(pkd[s], 3),
                  score_new=round(float(np.mean([x for m in r4.MODELS for x in score[s][m]])), 3),
                  md_dsasa_new=round(float(np.mean([x for m in r4.MODELS for x in dsasa[s][m]])), 1)) for s in SAMPLES]
    with (HERE / "stats/experiment_samples.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(srows[0])); w.writeheader(); w.writerows(srows)
    for r in rows:
        if r["endpoint"] == "spearman_rho":
            print(r["starts"], r["method"], r["set"], r["point"], f"({r['ci2_5']}, {r['ci97_5']})")
    for r in rows:
        if r["method"] == "jaxpbsa_1-20" and r["set"] == "all8" and r["endpoint"] != "spearman_rho":
            print(r["starts"], r["endpoint"], r["point"])
    for r in srows:
        print(r)


if __name__ == "__main__":
    main()
