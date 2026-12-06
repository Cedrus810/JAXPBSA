"""论文第 2 组 a6-1：Hou a6 六个副本各取 3 帧（共 18 帧），在任何静电分析之前固定并写出清单。

计划 docs/superpowers/plans/2026-12-06-jaxpbsa-3-0-paper-experiments-and-release.md §2。
- 接触几何：配体 N 到 Asp189 OD1/OD2 的最短距离；Asp189 按 DACEGDSGG 模体定位，配体 N 取 setup 记录的配体
  原子中元素为 N 者（定义同 experiments/2026-10-17_small_molecule_benchmark/scripts/diag_hou_replicas.py，
  RESULTS §20.6）。距离与对齐无关，不做对齐。
- 时间窗：生产 (5, 10] ns（正文 "second half of the window"）。
- 副本分组：窗口内距离中位数 ≤ 3.2 Å 为 contact，≥ 3.5 Å 为 no_contact（两者之间报错，不选）。
- 选帧（按接触几何，正文 §2.6 "selected per replica ... by contact geometry within a fixed time window"）：
  只在距离符合本副本分组阈值的帧（contact: ≤ 3.2 Å；no_contact: ≥ 3.5 Å）里，取离 6.25、7.5、8.75 ns 最近的三帧；
  中间那帧是代表帧。不看任何能量。
- 2026-12-06 第一版规则是"等时间取三帧、不看距离"，结果有 4 帧与本副本分组不符（rep02 两帧、rep04/rep05 各一帧），
  改为上面的规则；第一版清单另存为 frames_timegrid.csv。第一版的输出里打印过旧 MM/PBSA 的 ΔG_PB，新规则不用它。
- 同时写出这些帧的旧 MM/PBSA 在线分项（smallmol_records.online_rows_by_frame，只读），供 a6-2。
- 另写每个副本窗口内距离的分布（中位数、> 3.5 Å 的比例），用来核对接触状态分组。
只读；输出 frames.csv、window_summary.csv、frames.json。
"""
import csv
import json
import sys
from pathlib import Path

import mdtraj as md
import numpy as np

ROOT = Path("/home/ruigengji/JAXPBSA")
B = ROOT / "experiments/2026-10-17_small_molecule_benchmark"
sys.path.insert(0, str(ROOT / "scripts"))
from smallmol_records import online_rows_by_frame  # noqa: E402

OUT = Path(__file__).resolve().parent
A6 = B / "md/hou/a6/ph74_gaff2"
REPS = [f"rep0{i}" for i in range(1, 7)]
TARGETS_PS = (6250.0, 7500.0, 8750.0)
WINDOW = (5000.0, 10000.0)
ONE = dict(ALA="A", ARG="R", ASN="N", ASP="D", ASH="D", CYS="C", CYX="C", CYM="C", GLN="Q", GLU="E", GLH="E",
           GLY="G", HIS="H", HID="H", HIE="H", HIP="H", ILE="I", LEU="L", LYS="K", LYN="K", MET="M", PHE="F",
           PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V")


def main():
    rec = json.loads((A6 / "setup/setup_record.json").read_text())
    l0, l1 = rec["ligand_local_idx"]
    elem = np.load(A6 / "setup/solute_reference.npz")["element"]
    top = md.load_topology(str(A6 / "rep01/analysis/solute_dry.pdb"))
    residues = [r for r in top.residues if r.atom(0).index < l0]
    seq = "".join(ONE.get(r.name, "X") for r in residues)
    k = seq.find("DACEGDSGG")
    if k < 0 or seq.find("DACEGDSGG", k + 1) >= 0:
        raise RuntimeError("Asp189 motif not found exactly once")
    asp = residues[k]
    asp_od = np.array([a.index for a in asp.atoms if a.name in ("OD1", "OD2")])
    asp_cg = [a.index for a in asp.atoms if a.name == "CG"][0]
    lig_n = np.array([i for i in range(l0, l1) if elem[i] == "N"])
    frames, summary = [], []
    for rep in REPS:
        rd = A6 / rep
        times = {int(r["frame"]): (float(r["time_ps"]), int(r["step"])) for r in csv.DictReader((rd / "analysis/frame_times.csv").open())}
        online, _ = online_rows_by_frame(rd)
        tr = md.load(str(rd / "analysis/solute_dry.dcd"), top=top)
        if tr.n_frames != len(times):
            raise RuntimeError(f"{rep}: frame count {tr.n_frames} vs frame_times {len(times)}")
        d = np.linalg.norm(tr.xyz[:, lig_n, None, :] - tr.xyz[:, None, asp_od, :], axis=-1).min(axis=(1, 2)) * 10.0
        win = [f for f in range(tr.n_frames) if WINDOW[0] < times[f][0] <= WINDOW[1] + 1e-6]
        dw = d[win]
        summary.append({"replica": rep, "n_window_frames": len(win), "ligN_asp189_median_A": float(np.median(dw)),
                        "ligN_asp189_min_A": float(dw.min()), "ligN_asp189_max_A": float(dw.max()),
                        "frac_gt_3p5A": float(np.mean(dw > 3.5))})
        med = float(np.median(dw))
        if med <= 3.2:
            state, ok = "contact", (lambda x: d[x] <= 3.2)
        elif med >= 3.5:
            state, ok = "no_contact", (lambda x: d[x] >= 3.5)
        else:
            raise RuntimeError(f"{rep}: window median {med:.2f} A between thresholds")
        summary[-1]["replica_state"] = state
        cand = [f for f in win if ok(f)]
        for j, tgt in enumerate(TARGETS_PS):
            f = min(cand, key=lambda x: abs(times[x][0] - tgt))
            o = online.get(f, {})
            frames.append({"replica": rep, "replica_state": state, "frame": f, "time_ps": times[f][0], "step": times[f][1],
                           "representative": j == 1, "ligN_asp189_A": float(d[f]),
                           "contact_state": "contact" if d[f] <= 3.2 else ("no_contact" if d[f] >= 3.5 else "intermediate"),
                           **{k_: o.get(k_, "") for k_ in ("e_coul_rl", "e_lj_rl", "g_pb_complex", "g_pb_receptor",
                                                            "g_pb_ligand", "delta_g_pb", "delta_g_sa", "flag")}})
    with open(OUT / "frames.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(frames[0]))
        w.writeheader()
        w.writerows(frames)
    with open(OUT / "window_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    json.dump({"ligand_local_idx": [l0, l1], "asp189": f"{asp.name}{asp.resSeq}", "asp_od_idx": asp_od.tolist(),
               "asp_cg_idx": int(asp_cg), "ligand_N_idx": lig_n.tolist(), "window_ps": WINDOW,
               "targets_ps": TARGETS_PS, "contact_rule_A": {"contact": "<= 3.2", "no_contact": ">= 3.5"},
               "frames": frames, "summary": summary}, open(OUT / "frames.json", "w"), indent=1)
    for s in summary:
        print(s)
    for fr in frames:
        print({k_: fr[k_] for k_ in ("replica", "frame", "time_ps", "ligN_asp189_A", "contact_state", "delta_g_pb", "flag")})


if __name__ == "__main__":
    main()
