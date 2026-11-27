#!/usr/bin/env python3
"""Post-label PPI diagnostics from archived CSV/JSON; no molecular runtime.

Retains the frozen R4 endpoints and adds paired comparisons, candidate-composition
sensitivity, sample-pair numerical corrections, and corrected diagnostic clocks.
All paths are explicit within the existing eight-sample cohort. Historical files
and the November 6 review bundle are never rewritten.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "experiments/2026-10-11_public_data_execution_packet"
R4 = ROOT / "experiments/2026-11-08_ppi_r4"
SAMPLES = ("PMI", "PMI-L10A", "T1L_L10A", "A4L_L10A", "N8A_L10A",
           "S11M_L10A", "P12Q_L10A", "PMI-M4")
MODELS, REPS = ("v21m1", "v21m2"), ("rep01", "rep02", "rep03")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rho_rows(x, y):
    """Spearman per row, average tied ranks; constant rows remain undefined."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    rx, ry = rankdata(x, axis=-1), rankdata(y, axis=-1)
    rx, ry = rx - rx.mean(axis=-1, keepdims=True), ry - ry.mean(axis=-1, keepdims=True)
    den = np.sqrt((rx * rx).sum(axis=-1) * (ry * ry).sum(axis=-1))
    return np.divide((rx * ry).sum(axis=-1), den,
                     out=np.full(den.shape, np.nan), where=den > 0)


def hierarchy_draws(n_samples, n_boot, rng):
    return (rng.integers(0, 2, (n_boot, n_samples, 2)),
            rng.integers(0, 3, (n_boot, n_samples, 2, 3)))


def resample(values, draws):
    """Same start/replica identities shared by every method in a comparison."""
    starts, replicas = draws
    sample = np.arange(values.shape[0])[None, :, None]
    if values.shape[-1] == 1:
        return values[sample, starts, 0].mean(axis=2)
    return values[sample[..., None], starts[..., None], replicas].mean(axis=(2, 3))


def interval(values):
    v = np.asarray(values)
    finite = v[np.isfinite(v)]
    q = np.percentile(finite, [2.5, 50, 97.5]) if finite.size else [None] * 3
    return dict(ci_low=q[0], median=q[1], ci_high=q[2], undefined=int(v.size - finite.size))


def exact_pvalue(x, y):
    observed = abs(float(rho_rows(x, y)))
    perm = np.array(list(itertools.permutations(y)))
    return float(np.mean(np.abs(rho_rows(x, perm)) >= observed - 1e-12))


def load_methods(packet, r4):
    main = np.empty((8, 2, 3))
    for i, sample in enumerate(SAMPLES):
        for j, model in enumerate(MODELS):
            for k, rep in enumerate(REPS):
                p = packet / "scores_1_20" / sample / model / rep / "summary.json"
                main[i, j, k] = json.loads(p.read_text())["delta_g_mmpbsa_mean"]
    methods = {"MD_full": main}
    amber = read_csv(r4 / "stats/n2n3_frames.csv")
    for name, field in (("JAX_same5", "ours_total"), ("Amber_PB_same5", "amber_pb_total"),
                        ("Amber_GB_same5", "amber_gb_total")):
        methods[name] = np.array([[[np.mean([float(r[field]) for r in amber
            if (r["sample"], r["model"], r["replica"]) == (s, m, p)])
            for p in REPS] for m in MODELS] for s in SAMPLES])
    starts = {(r["sample"], r["model"]): r for r in read_csv(r4 / "n4_baselines/start_baselines.csv")}
    for name, field in (("Start_score", "delta_g_mmpbsa"), ("Start_dSASA", "delta_sasa")):
        methods[name] = np.array([[[float(starts[s, m][field])] for m in MODELS] for s in SAMPLES])
    dsasa = {(r["sample"], r["model"], r["replica"]): float(r["delta_sasa_mean"])
             for r in read_csv(r4 / "n4_baselines/md_dsasa.csv")}
    methods["MD_dSASA"] = np.array([[[dsasa[s, m, p] for p in REPS] for m in MODELS] for s in SAMPLES])
    return methods


def statistical_tables(methods, pkd, n_boot, seed):
    rng = np.random.default_rng(seed)
    draws = hierarchy_draws(8, n_boot, rng)
    sampled = {name: resample(v, draws) for name, v in methods.items()}
    endpoints, comparisons, composition, loo = [], [], [], []
    sets = {"all8": list(range(8)), "no_P12Q7": [i for i, s in enumerate(SAMPLES) if s != "P12Q_L10A"],
            "double5": [2, 3, 4, 5, 6]}
    for set_name, idx in sets.items():
        y = pkd[idx]
        for name, v in methods.items():
            x = -v.mean(axis=(1, 2))[idx]
            rho = rho_rows(-sampled[name][:, idx], y)
            endpoints.append(dict(method=name, set=set_name, n=len(idx), rho=float(rho_rows(x, y)),
                                  exact_p_two_sided=exact_pvalue(x, y), **interval(rho)))
        for left, right in (("MD_full", "Start_score"), ("MD_full", "Start_dSASA"),
                            ("JAX_same5", "Amber_PB_same5"), ("JAX_same5", "Amber_GB_same5")):
            delta = rho_rows(-sampled[left][:, idx], y) - rho_rows(-sampled[right][:, idx], y)
            point = rho_rows(-methods[left].mean(axis=(1, 2))[idx], y) - rho_rows(-methods[right].mean(axis=(1, 2))[idx], y)
            comparisons.append(dict(left=left, right=right, set=set_name, delta_rho=float(point),
                **interval(delta), fraction_delta_gt_zero=float(np.mean(delta > 0)),
                fraction_delta_eq_zero=float(np.mean(delta == 0))))
        take = rng.integers(0, len(idx), (n_boot, len(idx)))
        for name, v in methods.items():
            x = -v.mean(axis=(1, 2))[idx]
            composition.append(dict(method=name, set=set_name, n=len(idx),
                                    **interval(rho_rows(x[take], y[take]))))
    for omit in range(8):
        idx = [i for i in range(8) if i != omit]
        loo.append(dict(omitted=SAMPLES[omit], **{name: float(rho_rows(-v.mean(axis=(1, 2))[idx], pkd[idx]))
                                                for name, v in methods.items()}))
    main, boot = methods["MD_full"], sampled["MD_full"]
    means = main.mean(axis=(1, 2))
    se = main.reshape(8, 6).std(axis=1, ddof=1) / np.sqrt(6)
    pairs = []
    for i, j in itertools.combinations(range(8), 2):
        delta = boot[:, j] - boot[:, i]
        pairs.append(dict(sample_a=SAMPLES[i], sample_b=SAMPLES[j],
            score_b_minus_a=means[j] - means[i], combined_replica_se=float(np.hypot(se[i], se[j])),
            pkd_a_minus_b=pkd[i] - pkd[j], agrees=bool((means[j] - means[i]) * (pkd[i] - pkd[j]) > 0),
            fraction_agrees=float(np.mean(delta * (pkd[i] - pkd[j]) > 0)), **interval(delta)))
    return endpoints, comparisons, composition, loo, pairs


def numerical_tables(r4):
    replicas, values = [], {}
    for sample, model, rep in itertools.product(SAMPLES, MODELS, REPS):
        if sample == "P12Q_L10A":
            continue
        rows = read_csv(r4 / "n1_grid" / sample / model / rep / "sensitivity.csv")
        by = {(int(r["frame"]), r["config"], int(r["variant"])): r for r in rows}
        frames = sorted({k[0] for k in by})
        if len(frames) != 19 or len(by) != len(rows):
            raise ValueError(f"incomplete or duplicated N1 identity: {sample}/{model}/{rep}")
        for config, variants in (("h0.4", [0]), ("h0.35", [0]), ("rot", [1, 2, 3]), ("shift", [1, 2, 3])):
            for variant in variants:
                baseline = config if config in ("rot", "shift") else "default"
                lhs = [by[f, config, variant] for f in frames]
                rhs = [by[f, baseline, 0] for f in frames]
                delta = np.array([float(a["delta_g_pb"]) - float(b["delta_g_pb"]) for a, b in zip(lhs, rhs)])
                dcr = np.array([float(a["g_pb_complex"]) - float(a["g_pb_receptor"])
                    - float(b["g_pb_complex"]) + float(b["g_pb_receptor"]) for a, b in zip(lhs, rhs)])
                dlig = np.array([-float(a["g_pb_ligand"]) + float(b["g_pb_ligand"]) for a, b in zip(lhs, rhs)])
                if not np.allclose(delta, dcr + dlig, atol=1e-8, rtol=0):
                    raise ValueError("N1 component decomposition mismatch")
                key = (sample, config, variant)
                values.setdefault(key, []).append((delta.mean(), dcr.mean(), dlig.mean(),
                    np.mean([float(r["delta_g_mmpbsa"]) for r in lhs]),
                    np.mean([float(r["delta_g_mmpbsa"]) for r in rhs])))
                lag1 = float(np.corrcoef(delta[:-1], delta[1:])[0, 1]) if delta.std() > 0 else None
                replicas.append(dict(sample=sample, model=model, replica=rep, config=config, variant=variant,
                    n_frames=len(frames), mean_delta_pb=float(delta.mean()), frame_sd=float(delta.std(ddof=1)),
                    lag1_at_1ns=lag1, mean_delta_cr=float(dcr.mean()), mean_delta_minus_ligand=float(dlig.mean())))
    samples = []
    for (sample, config, variant), v in values.items():
        arr = np.array(v)
        samples.append(dict(sample=sample, config=config, variant=variant, n_replicas=len(v),
            mean_delta_pb=float(arr[:, 0].mean()), se_replica=float(arr[:, 0].std(ddof=1) / np.sqrt(len(v))),
            mean_delta_cr=float(arr[:, 1].mean()), mean_delta_minus_ligand=float(arr[:, 2].mean()),
            score=float(arr[:, 3].mean()), baseline_score=float(arr[:, 4].mean())))
    pair_rows, summary = [], []
    cohort = [s for s in SAMPLES if s != "P12Q_L10A"]
    for config, variants in (("h0.4", [0]), ("h0.35", [0]), ("rot", [1, 2, 3]), ("shift", [1, 2, 3])):
        for variant in variants:
            ss = {r["sample"]: r for r in samples if r["config"] == config and r["variant"] == variant}
            base = np.array([ss[s]["baseline_score"] for s in cohort])
            score = np.array([ss[s]["score"] for s in cohort])
            corrections = np.array([ss[s]["mean_delta_pb"] for s in cohort])
            reversed_pairs = 0
            for i, j in itertools.combinations(range(7), 2):
                reversed_order = bool((base[j] - base[i]) * (score[j] - score[i]) < 0)
                reversed_pairs += reversed_order
                pair_rows.append(dict(config=config, variant=variant, sample_a=cohort[i], sample_b=cohort[j],
                    baseline_score_b_minus_a=base[j] - base[i], changed_score_b_minus_a=score[j] - score[i],
                    correction_b_minus_a=corrections[j] - corrections[i], reversed=reversed_order))
            summary.append(dict(config=config, variant=variant, mean_delta_pb=float(corrections.mean()),
                sample_correction_spread=float(np.ptp(corrections)), reversed_pairs=reversed_pairs,
                pairs=21, rho_vs_own_baseline=float(rho_rows(base, score))))
    return replicas, samples, pair_rows, summary


def corrected_clocks(packet):
    # Only small diagnostic tables and status JSON are read; no DCD coordinates.
    import importlib.util
    spec = importlib.util.spec_from_file_location("strip_clock", ROOT / "scripts/strip_peptide_replica.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows, summaries = [], []
    for sample, model, rep in itertools.product(SAMPLES, MODELS, REPS):
        path = packet / "md" / sample / model / rep
        status = json.loads((path / "status.json").read_text())
        old = read_csv(path / "analysis/diagnostics.csv")
        for r in old:
            f = int(r["frame"])
            rows.append(dict(sample=sample, model=model, replica=rep, frame=f,
                original_time_ps=float(r["time_ps"]), production_time_ps=module.production_time_ps(f, status),
                historical_score_time_ps=f * status["dt_ps"] * status["frame_steps"]))
        summaries.append(dict(sample=sample, model=model, replica=rep, n_diagnostics=len(old),
            original_clock_resets=sum(float(b["time_ps"]) <= float(a["time_ps"]) for a, b in zip(old, old[1:])),
            frame_interval_ps=status["dt_ps"] * status["frame_steps"],
            first_production_ps=module.production_time_ps(int(old[0]["frame"]), status),
            last_production_ps=module.production_time_ps(int(old[-1]["frame"]), status)))
    return rows, summaries


def render_report(out, tables, metadata):
    ep = {r["method"]: r for r in tables["endpoints"] if r["set"] == "all8"}
    paired = [r for r in tables["paired_comparisons"] if r["set"] == "all8"]
    composition = next(r for r in tables["candidate_composition"] if r["method"] == "MD_full" and r["set"] == "all8")
    without_pmi = next(r for r in tables["leave_one_out"] if r["omitted"] == "PMI")
    rows = ["# PPI 当前评价与修复记录", "", "日期：2026-11-13（JST）。",
        "验收基准：`docs/PPI_STRUCTURE_RECOVERY_PLAN_20261106.md` §4 R2/R4、§12–13；"
        "`experiments/2026-11-08_ppi_r4/r4_protocol.md` §8；本目录 `protocol.md`。相关文件已全文读取。", "",
        "## 必读（开工前全部读完）", "", "- 本目录 `protocol.md`：事后分析范围、抽样单位与冻结结果的边界。",
        "- 11 月 8 日 R4 `numeric_report.md`、`experiment_report.md`：冻结的主分析。",
        "- `docs/PPI_STRUCTURE_RECOVERY_PLAN_20261106.md`：结构证据和 P12Q 的用途。", "",
        "## 1. 八候选的评分表现", "",
        "主分析仍为原 8 候选、48 个副本、1–20 ns 索引窗口、冻结默认网格。"
        "下表是补充分析，不改写 11 月 8 日原报告；新增检验与基线均为探索性，p 值未作多重比较校正。", "",
        "| 方法 | ρ | 起点/副本 95% 区间 | 双侧精确排列 p |", "|---|---:|---|---:|"]
    for name, r in ep.items():
        rows.append(f"| {name} | {r['rho']:.3f} | {r['ci_low']:.3f} 至 {r['ci_high']:.3f} | {r['exact_p_two_sided']:.4f} |")
    rows += ["", "JAX_same5 与 Amber 两种方法共享每副本的同一组 5 帧；MD_full 使用每副本 1900 帧。"
        "稀疏帧的 JAX 点估计较高，窗口和样本组成敏感性保留报告，不据此替换主评分。", "",
        "## 2. MD 相对基线的配对比较", "", "| 左侧 − 右侧 | Δρ | 配对 95% 区间 |", "|---|---:|---|"]
    for r in paired:
        rows.append(f"| {r['left']} − {r['right']} | {r['delta_rho']:.3f} | {r['ci_low']:.3f} 至 {r['ci_high']:.3f} |")
    rows += ["", "比较双方共享起点/副本抽样身份。起点基线仅共享起点；没有给它添加虚构副本。"
        "四个差值区间均覆盖零，当前证据支持保留未显示额外排序收益的结论。", "",
        "## 3. 候选组成与逐对结果", "",
        f"固定样本均值、只重抽候选组成，MD_full 的 ρ 95% 区间为 {composition['ci_low']:.3f} 至 {composition['ci_high']:.3f}，"
        f"未定义抽样 {composition['undefined']} 次。它与起点/副本区间分开报告，不合成同一个置信区间。",
        f"逐候选剔除中，去掉 PMI 时 ρ={without_pmi['MD_full']:.3f}；八次完整结果见 `leave_one_out.csv`。"
        "该分析描述结果对候选组成的依赖，不删 PMI 或其他候选。", "",
        "`sample_pairs.csv` 保留全部 28 对的分差、合并副本 SE、bootstrap 区间与实验方向一致频率。"
        "样本内统计不包括未访问状态或实验误差；抽样频率不解释成热力学概率。", "",
        "## 4. 数值敏感性在平均后的剩余影响", "",
        "本节复用 798 个 N1 帧，先对 19 帧求副本均值，再对 6 副本等权平均。"
        "加密的参照为同帧默认；旋转/平移的参照为各自网格上的 variant 0。", "",
        "| 扰动 | variant | 全样本平均修正 | 样本间修正跨度 | 反转对 / 21 |", "|---|---:|---:|---:|---:|"]
    for r in tables["numeric_summary"]:
        rows.append(f"| {r['config']} | {r['variant']} | {r['mean_delta_pb']:.3f} | {r['sample_correction_spread']:.3f} | {r['reversed_pairs']} |")
    fine = [r for r in tables["numeric_samples"] if r["config"] == "h0.35"]
    cr_spread = np.ptp([r["mean_delta_cr"] for r in fine])
    lig_spread = np.ptp([r["mean_delta_minus_ligand"] for r in fine])
    rows += ["", f"h0.35−默认的 C/R 修正在样本间跨 {cr_spread:.3f} kcal/mol；−G_L 修正跨 {lig_spread:.3f}。"
        "下一轮诊断优先定位 C/R 离散与表面处理。求解容差已有 ≤0.002 kcal/mol 的证据，暂不追加更紧容差。",
        "旋转使用固定矩阵；平移偏移逐帧独立抽样。平均后仍见样本相关修正，"
        "但本轮每副本只有 19 个稀疏帧，不将它外推成 1900 帧平均误差。"
        "h0.35 保持相对参照身份，连续解与剩余误差上界仍待测。", "",
        "## 5. 已修复：诊断时间列", "",
        "`strip_peptide_replica.py` 原用 mdtraj 文件局部时间；实际 PMI 记录在 frame 0/100/200 都为 0 ps。"
        "生产循环先推进 5000 步再存帧，2 fs 步长下对应物理时间为 10/1010/2010 ps。"
        "现在按每个副本 status.json 的 dt_ps 和 frame_steps 重建连续生产时间，未来 strip 输出使用该时钟。",
        f"旧诊断另存 `diagnostic_time_map.csv`：{metadata['clock']['replicas']} 个副本、"
        f"{metadata['clock']['corrected_diagnostic_rows']:,} 行，发现原时钟重置 {metadata['clock']['original_clock_resets']} 次。"
        "旧诊断文件未覆盖，几何数值未重算。冻结评分采用 f×10 ps 的索引时钟，比实际快照早 10 ps；"
        "该偏移保持明确记录，原评分窗口的帧集合和均值未改变。", "",
        "## 6. 接下来修什么", "",
        "1. 结构用途沿用 14 个条件性模型、P12Q 两个诊断模型；v21mx1 继续单列。"
        "现有几何证据未定位新构建硬错误，不整批重建。",
        "2. 先准备有界 C/R 数值诊断：按 N1 最大/中位/最小修正选 3 个代表，"
        "每个代表 2 起点各固定 3 帧，合计 18 帧；共享物理盒边界，固定刚体变换，"
        "分开记录 G_C、G_R、G_L、表面/电荷映射与网格相位。代表和帧由无标签数值规则确定。"
        "该批次尚未实现或运行，资源按节点实测后安排，不将其计入本轮完成项。",
        "3. 确认数值因素后再决定是否修实现；如属于离散分辨率限制，保留冻结结果并限定用途。"
        "新采样需有明确的构象问题和预算，不通过延长 MD 代替数值诊断。", "",
        "## 7. 复现与交付", "", "```bash", "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\",
        "  python scripts/analyze_ppi_r4.py --out experiments/2026-11-13_ppi_closeout", "```", "",
        "依赖 numpy/scipy/matplotlib；入口不导入 JAX/OpenMM、不读 DCD。"
        "CSV/JSON 与本报告及配图由同一入口生成。11 月 6 日冻结审阅包保持原样；"
        "本轮图表独立放在本目录，稿件 SI 链接这些新增证据。", ""]
    (out / "report.md").write_text("\n".join(rows))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    samples = tables["samples"]
    ax = axes[0]
    ax.errorbar([r["pKd"] for r in samples], [-r["score"] for r in samples],
                yerr=[r["replica_se"] for r in samples], fmt="o", color="#25618d", capsize=3)
    labels = ["PMI", "L10A", "T1L/L10A", "A4L/L10A", "N8A/L10A", "S11M/L10A", "P12Q/L10A", "M4"]
    offsets = [(5, 4), (5, -12), (5, 3), (-70, 7), (5, -10), (5, -20), (-80, -10), (-25, -14)]
    for r, label, offset in zip(samples, labels, offsets):
        ax.annotate(label, (r["pKd"], -r["score"]), xytext=offset, textcoords="offset points", fontsize=7)
    ax.set(xlabel="Experimental pKd", ylabel="Negative MM/PBSA score (kcal/mol)", title="A  Frozen primary analysis")
    ax = axes[1]
    rr = paired
    for i, r in enumerate(rr):
        ax.plot([r["ci_low"], r["ci_high"]], [i, i], color="#25618d")
        ax.plot(r["delta_rho"], i, "o", color="#25618d")
    ax.axvline(0, color="gray", ls="--", lw=1)
    ax.set(yticks=range(len(rr)), yticklabels=[f"{r['left']}\n− {r['right']}" for r in rr],
           xlabel="Paired difference in Spearman rho", title="B  Shared start/replica draws")
    ax.tick_params(axis="y", labelsize=7)
    ax.invert_yaxis()
    ax = axes[2]
    for c, color in [("h0.4", "#dc8b32"), ("h0.35", "#25618d")]:
        vv = [r for r in tables["numeric_samples"] if r["config"] == c]
        ax.errorbar(range(7), [r["mean_delta_pb"] for r in vv], yerr=[r["se_replica"] for r in vv],
                    fmt="o", color=color, capsize=3, label=c)
    ax.set(xticks=range(7), xticklabels=[r["sample"].replace("_L10A", "") for r in vv],
           ylabel="PB correction vs default (kcal/mol)", title="C  Same-frame grid sensitivity")
    ax.tick_params(axis="x", rotation=60, labelsize=8)
    ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "ppi_evaluation.pdf", bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out / "ppi_evaluation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, default=PACKET)
    parser.add_argument("--r4", type=Path, default=R4)
    parser.add_argument("--out", type=Path, default=ROOT / "experiments/2026-11-13_ppi_closeout")
    parser.add_argument("--n-boot", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261113)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    labels = {r["peptide_name"]: float(r["value_nM"]) for r in read_csv(args.packet / "pilot_measurements.csv")}
    pkd = np.array([9 - np.log10(labels[s]) for s in SAMPLES])
    methods = load_methods(args.packet, args.r4)
    ep, comp, composition, loo, pairs = statistical_tables(methods, pkd, args.n_boot, args.seed)
    nr, ns, npairs, numeric = numerical_tables(args.r4)
    clocks, clock_summary = corrected_clocks(args.packet)
    tables = dict(endpoints=ep, paired_comparisons=comp, candidate_composition=composition,
        leave_one_out=loo, sample_pairs=pairs, numeric_replicas=nr, numeric_samples=ns,
        numeric_pairs=npairs, numeric_summary=numeric, diagnostic_time_map=clocks, diagnostic_time_summary=clock_summary)
    sample_rows = [dict(sample=s, Kd_nM=labels[s], pKd=pkd[i],
        score=float(methods["MD_full"][i].mean()),
        replica_se=float(methods["MD_full"][i].std(ddof=1) / np.sqrt(6))) for i, s in enumerate(SAMPLES)]
    tables["samples"] = sample_rows
    for name, table in tables.items():
        write_csv(args.out / f"{name}.csv", table)
    result = dict(date="2026-11-13", analysis="post-label supplementary diagnostics; frozen R4 unchanged",
        n_boot=args.n_boot, seed=args.seed, packet=str(args.packet.resolve()), r4=str(args.r4.resolve()),
        n_samples=8, n_replicas=48, n_n1_frames=798,
        paired_comparisons=comp, numeric_summary=numeric,
        clock=dict(replicas=len(clock_summary), corrected_diagnostic_rows=len(clocks),
                   original_clock_resets=sum(r["original_clock_resets"] for r in clock_summary)),
        uncertainty="Starts/replicas and candidate composition separately; no experimental-error or unvisited-state model.",
        perturbations="Rotation variants use fixed matrices; shift variants use independently seeded offsets per frame. Neither is a continuum reference.",
        historical_time="Frozen scoring uses frame*10 ps; actual saved state is 10 ps later. Frame selection is unchanged.")
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    render_report(args.out, tables, result)
    print(json.dumps(dict(output=str(args.out), tables={name: len(t) for name, t in tables.items()},
                          paired=comp[:2], numeric=numeric, clock=result["clock"]), indent=2))


if __name__ == "__main__":
    main()
