"""BioEmu2 输出 → 每样本 2 个重原子起点 PDB（下游接 reduce → finalize → prep）。

在 180 的 bioemu2 环境运行（mdtraj + numpy）。
- 只用 physicality 通过的帧。
- 代表选择（无标签、确定性，沿用 v2.1 “起点 2 = 与起点 1 差别最大”的思路）：
  所有帧按受体 CA 叠合到第 0 帧；起点 1 = 肽重原子两两 RMSD 的 medoid；
  起点 2 = 与起点 1 肽重原子 RMSD 最大的帧。不看 PBSA 分数、不看实验值。
- 重编号：受体 A 25–109，肽 B 1–12。
- BioEmu2 不输出 OXT：按 C 端 C/O/CA 在羧基平面内补 OXT（OXT 方向 = C→O 关于 C→CA 轴的镜像，C–OXT 1.25 Å）。
  该位置由后续 setup 最小化放松。
输出（仿原包布局，供 --packet 指向本目录）：
  inputs/modeller_v21/<sample>/heavy_v2mb{1,2}.pdb、build_record.json
  representatives.csv
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import mdtraj
import numpy as np

HERE = Path(__file__).resolve().parent
SAMPLES = ["PMI", "PMI-L10A", "T1L_L10A", "A4L_L10A", "N8A_L10A", "S11M_L10A", "P12Q_L10A", "PMI-M4"]
RUN = "structure_s0"
FIRST = {0: 25, 1: 1}
CHAIN = {0: "A", 1: "B"}


def oxt(ca, c, o):
    u = (o - c) / np.linalg.norm(o - c)
    v = (ca - c) / np.linalg.norm(ca - c)
    w = 2 * np.dot(u, v) * v - u
    return c + 1.25 * w / np.linalg.norm(w)


def write_pdb(traj: mdtraj.Trajectory, f: int, path: Path) -> int:
    xyz = traj.xyz[f] * 10.0
    top = traj.topology
    lines, n = [], 0
    for ch in top.chains:
        res = list(ch.residues)
        for k, r in enumerate(res):
            resid = FIRST[ch.index] + k
            atoms = [(a.name, a.element.symbol, xyz[a.index]) for a in r.atoms]
            if k == len(res) - 1 and not any(nm == "OXT" for nm, _, _ in atoms):
                p = {nm: x for nm, _, x in atoms}
                atoms.append(("OXT", "O", oxt(p["CA"], p["C"], p["O"])))
            for nm, el, x in atoms:
                n += 1
                name = f" {nm:<3s}" if len(nm) < 4 else nm
                lines.append(f"ATOM  {n:5d} {name} {r.name:>3s} {CHAIN[ch.index]}{resid:4d}    "
                             f"{x[0]:8.3f}{x[1]:8.3f}{x[2]:8.3f}  1.00  0.00          {el:>2s}")
        lines.append("TER")
    path.write_text("\n".join(lines) + "\nEND\n")
    return n


def main() -> None:
    import sys
    rows = []
    done = HERE / "representatives.csv"
    if done.exists():
        rows = [r for r in csv.DictReader(done.open()) if r["sample"] not in sys.argv[1:]]
    for s in sys.argv[1:] or SAMPLES:
        d = HERE / "out" / s / RUN
        traj = mdtraj.load_xtc(str(d / "samples.xtc"), top=str(d / "topology.cif"))
        phys = json.loads((d / "run_record.json").read_text())["physicality_passed"]
        ok = [i for i, p in enumerate(phys) if p]
        t = traj[ok]
        top = t.topology
        rec_ca = top.select("chainid 0 and name CA")
        pep_heavy = top.select("chainid 1 and not element H")
        t.superpose(t, 0, atom_indices=rec_ca)
        P = t.xyz[:, pep_heavy] * 10.0
        D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1).mean(-1))
        m1 = int(np.argmin(D.sum(1)))
        m2 = int(np.argmax(D[m1]))
        outdir = HERE / "inputs/modeller_v21" / s
        outdir.mkdir(parents=True, exist_ok=True)
        build = {"models": {}}
        for sid, local in (("v2mb1", m1), ("v2mb2", m2)):
            path = outdir / f"heavy_{sid}.pdb"
            n = write_pdb(t, local, path)
            build["models"][path.name] = {"start": str(path), "mutated_peptide_positions": [],
                                          "source": str(d / "samples.xtc"), "frame": ok[local]}
            rows.append({"sample": s, "model": sid, "bioemu_frame": ok[local], "n_atoms": n,
                         "n_physicality_pass": len(ok), "n_frames": traj.n_frames,
                         "pep_rmsd_to_rep1_A": round(float(D[m1, local]), 3),
                         "max_pairwise_pep_rmsd_A": round(float(D.max()), 3)})
        (outdir / "build_record.json").write_text(json.dumps(build, indent=1) + "\n")
    with (HERE / "representatives.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
