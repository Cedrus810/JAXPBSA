#!/usr/bin/env python3
"""R1 B1 冒烟（2026-12-15）：BRD4-6 → BRD4-8（RVX-208 → RVX-OH）的电荷梯度投影。

用户 2026-12-15 原话："其他的 R1 开始慢慢干"、"可以  继续还有啥没干完"。设计见 README "R1 计算设计"。
  g   = ∂E/∂q_L，E = ΔE_Coul(R–L) + ΔU_RF（正文 Table 8 同一量）；g_C = v_R（只含库仑）。
        ΔU_RF 三态都在同一网格上（MM/PBSA 约定）；∂ΔU_RF/∂q_L = dU_C/dq_L − dU_L/dq_L（受体态与 q_L 无关）。
        模型同 ../2026-12-13_inverse_design/run_bd.py：ε_in 1、ε_out 78.54、0.15 M、w 0.3 Å、sdh、库仑参考态、fp64、tol 1e-8。
  Δq  = q_B − q_A，只在共有原子上（重原子按名字；H 按所连重原子名 + 该重原子上第 k 个 H）。
  δ   = g·Δq（PB 总量）与 g_C·Δq（库仑）。在 A 的帧上和 B 的帧上各算，副本内帧平均，副本间均值 ± SE；
        两侧平均 = 线性电荷路径上的两点梯形。
网格：h 0.5 Å 立方，边长按两边全部所取帧的最大跨度 + 2 × 20 Å，取 MG 友好点数；每帧坐标平移到网格中心（只编译一次）。

    python r1_b1.py --side A --frames 10 --out out_b1   (再 --side B，最后 --side combine)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from jaxpbsa.autodiff.envelope import make_energy_force  # noqa: E402
from jaxpbsa.functional.model import LinearSalt, PBModel  # noqa: E402
from jaxpbsa.openmm_io import assign_radii, extract_nonbonded  # noqa: E402
from jaxpbsa.pb.grid import GridSpec  # noqa: E402
from jaxpbsa.pb.single_state import SolveConfig  # noqa: E402

MODEL = PBModel(eps_in=1.0, eps_out=78.54, swin=0.3, electrolyte=LinearSalt(0.15), ion_radius=2.0, boundary="sdh")
KE_KCAL_A = 138.935456 / 4.184 * 10.0
MD = ROOT / "experiments/2026-10-17_small_molecule_benchmark/md/brd4"
SIDES = {"A": "BRD4-6", "B": "BRD4-8"}
EXP = {"BRD4-6": -7.84, "BRD4-8": -8.99}   # manifests/brd4_measurements.csv


def load_side(sample):
    import openmm
    import openmm.app as app
    d = MD / sample / "mobley_amber"
    rec = json.loads((d / "setup/setup_record.json").read_text())
    n = rec["n_solute_atoms"]
    l0, l1 = rec["ligand_local_idx"]
    system = openmm.XmlSerializer.deserialize((d / "setup/system.xml").read_text())
    prm = app.AmberPrmtopFile(rec["prmtop"])
    q = np.asarray(extract_nonbonded(system).charge, np.float64)[:n]
    rad = np.asarray(assign_radii(prm.topology, "mbondi2", atom_indices=np.arange(n)), np.float64)[:n]
    atoms = list(prm.topology.atoms())
    lig = atoms[l0:l1]
    nbr = {a.index: [] for a in lig}
    for b in prm.topology.bonds():
        i, j = b[0].index, b[1].index
        if i in nbr:
            nbr[i].append(b[1])
        if j in nbr:
            nbr[j].append(b[0])
    keys, count = [], {}
    for a in lig:
        if a.element is not None and a.element.symbol == "H":
            heavy = [x for x in nbr[a.index] if x.element is None or x.element.symbol != "H"]
            if len(heavy) != 1:
                raise SystemExit(f"{sample}: H {a.name} bonded to {len(heavy)} heavy atoms")
            k = count.get(heavy[0].name, 0)
            count[heavy[0].name] = k + 1
            keys.append(f"H@{heavy[0].name}#{k}")
        else:
            keys.append(a.name)
    if len(set(keys)) != len(keys):
        raise SystemExit(f"{sample}: duplicate atom keys")
    return dict(dir=d, n=n, l0=l0, l1=l1, q=q, rad=rad, keys=keys)


def frames(side, rep, nf):
    import mdtraj as md
    d = side["dir"] / rep / "analysis"
    t = md.load(str(d / "solute_dry.dcd"), top=str(d / "solute_dry.pdb"))
    idx = np.linspace(0, t.n_frames - 1, nf).round().astype(int)
    return idx, t.xyz[idx].astype(np.float64) * 10.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--out", default="out_b1")
    ap.add_argument("--h", type=float, default=0.5)
    ap.add_argument("--padding", type=float, default=20.0)
    ap.add_argument("--side", choices=("A", "B", "combine"), required=True,
                    help="每侧单独一个进程（两侧原子数不同会重新编译，同进程 2080 Ti 显存不够）；combine 合并")
    a = ap.parse_args()
    out = HERE / a.out
    out.mkdir(exist_ok=True)
    S = {k: load_side(v) for k, v in SIDES.items()}
    common = [k for k in S["A"]["keys"] if k in set(S["B"]["keys"])]
    pos = {s: {k: i for i, k in enumerate(S[s]["keys"])} for s in S}
    dq = np.array([S["B"]["q"][S["B"]["l0"] + pos["B"][k]] - S["A"]["q"][S["A"]["l0"] + pos["A"][k]] for k in common])
    only = {s: [k for k in S[s]["keys"] if k not in set(common)] for s in S}
    reps = ("rep01", "rep02", "rep03")
    F = {s: {r: frames(S[s], r, a.frames) for r in reps} for s in S}
    span = max(float((x.max(1) - x.min(1)).max()) for s in S for r in reps for x in [F[s][r][1]])
    nn = int(np.ceil((span + 2 * a.padding) / a.h)) + 1
    nn = next(m for m in range(nn, nn + 64) if (m - 1) % 16 == 0)   # MG 友好
    grid = GridSpec(tuple([-0.5 * (nn - 1) * a.h] * 3), (nn, nn, nn), a.h)
    rmax = max(float(S[s]["rad"].max()) for s in S)
    ef = make_energy_force(MODEL, grid, rmax, SolveConfig(tol=1e-8, max_iter=20000, use_mg=True), reference_boundary="coulomb")
    res = dict(host=platform.node(), device=str(jax.devices()[0]), grid=dict(n=nn, h=a.h, span_A=span),
               n_common=len(common), only_in_A=only["A"], only_in_B=only["B"], sum_dq_common=float(dq.sum()),
               dq_l2=float(np.linalg.norm(dq)), dq_top=sorted(zip(common, dq.tolist()), key=lambda t: -abs(t[1]))[:8],
               exp=EXP, ddG_exp=EXP["BRD4-8"] - EXP["BRD4-6"], sides={})
    t0 = time.time()
    if a.side == "combine":
        for s in ("A", "B"):
            res["sides"][s] = json.loads((out / f"side_{s}.json").read_text())
    for s in ((a.side,) if a.side != "combine" else ()):
        sd = S[s]
        l0, l1, q, rad = sd["l0"], sd["l1"], sd["q"], sd["rad"]
        ci = np.array([pos[s][k] for k in common])
        rows = {}
        for r in reps:
            idx, X = F[s][r]
            pp, pc, st, op, oc_ = [], [], [], [], []
            for x in X:
                x = x - x.mean(0)
                xc = jnp.asarray(x)
                oc = ef(xc, jnp.asarray(q), jnp.asarray(rad))
                ol = ef(xc[l0:l1], jnp.asarray(q[l0:l1]), jnp.asarray(rad[l0:l1]))
                d = x[l0:l1, None, :] - x[None, :l0, :]
                vR = KE_KCAL_A / MODEL.eps_in * (q[None, :l0] / np.linalg.norm(d, axis=-1)).sum(1)
                g_rf = np.asarray(oc["dE_dq"])[l0:l1] - np.asarray(ol["dE_dq"])
                g = vR + g_rf
                pp.append(float(g[ci] @ dq))
                pc.append(float(vR[ci] @ dq))
                # 本侧独有原子的电荷开关：A 侧 Δq = −q_A（关掉），B 侧 Δq = +q_B（打开）；
                # 单侧完整估计 = 共有项 + 本侧独有项（另一侧独有原子在本侧帧上没有坐标）
                oi = np.array([pos[s][k] for k in only[s]], int)
                qo = q[l0:l1][oi] * (-1.0 if s == "A" else 1.0)
                op.append(float(g[oi] @ qo))
                oc_.append(float(vR[oi] @ qo))
                st.append(bool(oc["grad_valid"]) and bool(ol["grad_valid"]))
            rows[r] = dict(frames=idx.tolist(), proj_pb=pp, proj_coul=pc, only_pb=op, only_coul=oc_, grad_valid_all=all(st),
                           mean_pb=float(np.mean(pp)), mean_coul=float(np.mean(pc)),
                           mean_only_pb=float(np.mean(op)), mean_only_coul=float(np.mean(oc_)))
            print(s, r, json.dumps({k: v for k, v in rows[r].items() if k.startswith("mean") or k == "grad_valid_all"}),
                  f"{time.time() - t0:.0f}s", flush=True)
        mp = np.array([rows[r]["mean_pb"] for r in reps])
        mc = np.array([rows[r]["mean_coul"] for r in reps])
        res["sides"][s] = dict(sample=SIDES[s], replicas=rows,
                               pb_mean=float(mp.mean()), pb_se=float(mp.std(ddof=1) / np.sqrt(len(mp))),
                               coul_mean=float(mc.mean()), coul_se=float(mc.std(ddof=1) / np.sqrt(len(mc))),
                               **{f"{k}_{st_}": f(np.array([rows[r][f"mean_{k}"] for r in reps]))
                                  for k in ("only_pb", "only_coul") for st_, f in
                                  (("mean", lambda v: float(v.mean())), ("se", lambda v: float(v.std(ddof=1) / np.sqrt(len(v)))))},
                               wall_s=time.time() - t0, grid=res["grid"])
        (out / f"side_{s}.json").write_text(json.dumps(res["sides"][s], indent=1) + "\n")
        return
    A, B = res["sides"]["A"], res["sides"]["B"]
    res["trapezoid"] = dict(pb=0.5 * (A["pb_mean"] + B["pb_mean"]), coul=0.5 * (A["coul_mean"] + B["coul_mean"]),
                            pb_se=0.5 * float(np.hypot(A["pb_se"], B["pb_se"])),
                            coul_se=0.5 * float(np.hypot(A["coul_se"], B["coul_se"])))
    res["wall_s"] = time.time() - t0
    print(json.dumps({k: res[k] for k in ("trapezoid", "ddG_exp", "n_common", "only_in_A", "only_in_B", "dq_top")}), flush=True)
    (out / "b1.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
