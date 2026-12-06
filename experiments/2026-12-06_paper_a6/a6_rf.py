"""论文第 2 组 a6-2/3/4：18 帧上的 3.0 反应场能、代表帧沿接近方向的斜率与曲率、网格相位波动。

计划 docs/superpowers/plans/2026-12-06-jaxpbsa-3-0-paper-experiments-and-release.md §2；帧清单来自 a6_frames.py（frames.json）。
- 电荷：setup/system.xml 的 NonbondedForce（extract_nonbonded），半径：assign_radii(prmtop 拓扑, "mbondi2")——同旧评分路径
  （jaxpbsa/online.py S1）。受体 = receptor_local_idx，配体 = ligand_local_idx。
- 模型：3.0 spl4 + spl4（w = 0.03 nm），ε_in 1 / ε_out 78.54，0.15 M 线性盐，溶剂 sdh、参考库仑边界（同 S4）。
- 网格：复合物与受体共用 make_grid(复合物, h, padding 20 Å)；配体 make_grid(配体, h, padding 20 Å)；默认 h = 0.5 Å。
- ΔU_rf = U_C − U_R − U_L（kJ/mol；另给 kcal/mol 便于与旧分项比）。
- 接近方向：该帧中离 Asp189 OD 最近的配体 N → Asp189 CG 的单位向量；配体整体平移（受体不动）。
  斜率 dΔU/ds = d·∇U_C − d·∇U_L（s 单位 Å）；曲率 = dᵀH_C d − dᵀH_L d。直接库仑项（真空 ε = 1，配体–受体全部原子对）单列。
- 相位：整个分子（复合物与配体一起）刚体平移 u·h，u 为固定种子的 [0,1)³；网格不动。

    python a6_rf.py energy   --out energy.json              # 18 帧 ΔU_rf
    python a6_rf.py response --out response.json            # 6 个代表帧的斜率、曲率、直接库仑项
    python a6_rf.py phases   --replica rep01 --out ph.json  # 一个代表帧的 8 个相位
"""
import argparse
import json
import os
import platform
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path("/home/ruigengji/JAXPBSA")
sys.path.insert(0, str(ROOT))
from jaxpbsa.engine import Engine, Grid, System, pb_model  # noqa: E402
from jaxpbsa.pb.grid import make_grid  # noqa: E402
from jaxpbsa.pb.single_state import SolveConfig  # noqa: E402

A6 = ROOT / "experiments/2026-10-17_small_molecule_benchmark/md/hou/a6/ph74_gaff2"
HERE = Path(__file__).resolve().parent
MODEL = dict(eps_in=1.0, eps_out=78.54, salt_molar=0.15, boundary="sdh")
KJ_PER_KCAL = 4.184
KE_KJ_NM = 138.935456  # kJ/mol·nm/e²（OpenMM ONE_4PI_EPS0）


def params():
    import openmm
    import openmm.app as app
    from jaxpbsa.openmm_io import assign_radii, extract_nonbonded
    rec = json.loads((A6 / "setup/setup_record.json").read_text())
    n = rec["n_solute_atoms"]
    system = openmm.XmlSerializer.deserialize((A6 / "setup/system.xml").read_text())
    prm = app.AmberPrmtopFile(rec["prmtop"])
    idx = np.arange(n)
    q = np.asarray(extract_nonbonded(system).charge)[idx]
    rad = np.asarray(assign_radii(prm.topology, "mbondi2", atom_indices=idx))[idx]
    l0, l1 = rec["ligand_local_idx"]
    return q, rad, np.arange(0, l0), np.arange(l0, l1)


def coords(rep, frame):
    import mdtraj as md
    top = md.load_topology(str(A6 / rep / "analysis/solute_dry.pdb"))
    return md.load_frame(str(A6 / rep / "analysis/solute_dry.dcd"), frame, top=top).xyz[0].astype(np.float64) * 10.0


def engine_for(pos, rad, h, dt, tol):
    g = make_grid(pos[None], h, padding=20.0)
    return Engine(pb_model(**MODEL), Grid(tuple(x / 10 for x in g.origin), g.shape, g.h / 10), float(rad.max()) / 10,
                  SolveConfig(tol=tol, max_iter=20000, use_mg=True), dtype=dt)


class Triple:
    """C、R、L 三个引擎，网格按给定（未平移的）坐标定一次。"""

    def __init__(self, pos, q, rad, rec, lig, h, dt, tol):
        self.q, self.rad, self.rec, self.lig, self.dt = q, rad, rec, lig, dt
        self.eC = engine_for(pos, rad, h, dt, tol)
        self.eR = self.eC  # 受体与复合物共用网格（同一 Engine，网格只依赖构造参数）
        self.eL = engine_for(pos[lig], rad[lig], h, dt, tol)
        self.ef = {k: jax.jit(e.energy_and_forces) for k, e in (("C", self.eC), ("L", self.eL))}
        self.hv = {k: jax.jit(e.hvp) for k, e in (("C", self.eC), ("L", self.eL))}

    def sysm(self, pos, sel):
        return System.from_angstrom(jnp.asarray(pos[sel], self.dt), jnp.asarray(self.q[sel], self.dt),
                                    jnp.asarray(self.rad[sel], self.dt))

    def energies(self, pos):
        allc = np.arange(len(self.q))
        oc = self.ef["C"](self.sysm(pos, allc))
        orr = self.ef["C"](self.sysm(pos, self.rec))  # 受体用复合物的网格（同一 Engine；原子数不同，jit 另编译一次）
        ol = self.ef["L"](self.sysm(pos, self.lig))
        return oc, orr, ol

    def summary(self, pos):
        oc, orr, ol = self.energies(pos)
        u = {k: float(o["energy"]) for k, o in (("C", oc), ("R", orr), ("L", ol))}
        d_rf = u["C"] - u["R"] - u["L"]
        st = {k: [int(x) for x in o["status"]] for k, o in (("C", oc), ("R", orr), ("L", ol))}
        return {"U_kJ": u, "dU_rf_kJ": d_rf, "dU_rf_kcal": d_rf / KJ_PER_KCAL, "status": st,
                "iterations": {k: [int(x) for x in o["iterations"]] for k, o in (("C", oc), ("R", orr), ("L", ol))}}, oc, ol

    def response(self, pos, d_lig):
        """d_lig：配体每个原子的位移方向（Å/单位 s，[n_lig,3]）。"""
        s, oc, ol = self.summary(pos)
        dC = np.zeros_like(pos)
        dC[self.lig] = d_lig
        slope_C = -float(jnp.sum(oc["forces"] * jnp.asarray(dC, self.dt))) / 10.0
        slope_L = -float(jnp.sum(ol["forces"] * jnp.asarray(d_lig, self.dt))) / 10.0
        allc = np.arange(len(self.q))
        tC, tL = jnp.asarray(dC / 10.0, self.dt), jnp.asarray(d_lig / 10.0, self.dt)
        curv_C = float(jnp.sum(self.hv["C"](self.sysm(pos, allc), tC) * tC))
        curv_L = float(jnp.sum(self.hv["L"](self.sysm(pos, self.lig), tL) * tL))
        s.update(slope_rf_kJ_per_A=slope_C - slope_L, curv_rf_kJ_per_A2=curv_C - curv_L,
                 slope_parts={"C": slope_C, "L": slope_L}, curv_parts={"C": curv_C, "L": curv_L})
        return s


def coulomb_direct(pos, q, rec, lig, d_lig):
    """配体–受体直接库仑（真空 ε = 1）及沿 d 的斜率、曲率（kJ/mol，Å）。"""
    pr, pl = jnp.asarray(pos[rec] / 10.0), jnp.asarray(pos[lig] / 10.0)
    qr, ql = jnp.asarray(q[rec]), jnp.asarray(q[lig])
    dl = jnp.asarray(d_lig / 10.0)

    def e(s):
        r = jnp.linalg.norm(pl[:, None, :] + s * dl[:, None, :] - pr[None, :, :], axis=-1)
        return KE_KJ_NM * jnp.sum(ql[:, None] * qr[None, :] / r)

    return {"E_coul_kJ": float(e(0.0)), "slope_kJ_per_A": float(jax.grad(e)(0.0)),
            "curv_kJ_per_A2": float(jax.grad(jax.grad(e))(0.0))}


def approach_direction(pos, lig, info):
    od = pos[info["asp_od_idx"]]
    ln = np.asarray(info["ligand_N_idx"])
    k = ln[np.argmin(np.linalg.norm(pos[ln][:, None] - od[None], axis=-1).min(1))]
    v = pos[info["asp_cg_idx"]] - pos[k]
    v = v / np.linalg.norm(v)
    return np.broadcast_to(v, (len(lig), 3)).copy(), int(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=("energy", "response", "phases"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--h", type=float, default=0.5)
    ap.add_argument("--tol", type=float, default=1e-8)
    ap.add_argument("--dtype", default="float64", choices=("float64", "float32"))
    ap.add_argument("--replica", default=None)
    ap.add_argument("--phases", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="冒烟：只算前几帧")
    a = ap.parse_args()
    if os.path.exists(a.out) and os.path.getsize(a.out) > 0:
        print("已有结果，跳过", a.out)
        return
    dt = jnp.float64 if a.dtype == "float64" else jnp.float32
    info = json.load(open(HERE / "frames.json"))
    q, rad, rec, lig = params()
    res = {"argv": sys.argv, "host": platform.node(), "device": str(jax.devices()[0]), "h_A": a.h, "tol": a.tol,
           "dtype": a.dtype, "model": MODEL, "n_atoms": len(q), "charge_total": float(q.sum()),
           "charge_ligand": float(q[lig].sum()), "rows": []}
    frames = info["frames"]
    if a.task in ("response", "phases"):
        frames = [f for f in frames if f["representative"]]
    if a.replica:
        frames = [f for f in frames if f["replica"] == a.replica]
    if a.limit:
        frames = frames[:a.limit]
    for fr in frames:
        pos = coords(fr["replica"], fr["frame"])
        tri = Triple(pos, q, rad, rec, lig, a.h, dt, a.tol)
        row = {k: fr[k] for k in ("replica", "frame", "time_ps", "ligN_asp189_A", "contact_state", "delta_g_pb")}
        row["grid_C"], row["grid_L"] = list(tri.eC.grid.shape), list(tri.eL.grid.shape)
        if a.task == "energy":
            row.update(tri.summary(pos)[0])
        else:
            d_lig, kN = approach_direction(pos, lig, info)
            row["approach_from_atom"] = kN
            if a.task == "response":
                row.update(tri.response(pos, d_lig))
                row["coulomb_direct"] = coulomb_direct(pos, q, rec, lig, d_lig)
            else:
                rng = np.random.default_rng(2)
                row["phases"] = []
                for u in rng.uniform(0.0, 1.0, size=(a.phases, 3)):
                    p = tri.response(pos + u * a.h, d_lig)
                    p["shift_A"] = (u * a.h).tolist()
                    row["phases"].append(p)
                    print({k: p[k] for k in ("dU_rf_kJ", "slope_rf_kJ_per_A", "curv_rf_kJ_per_A2")}, flush=True)
                for key in ("dU_rf_kJ", "slope_rf_kJ_per_A", "curv_rf_kJ_per_A2"):
                    v = np.array([p[key] for p in row["phases"]])
                    row[key + "_phase_mean"], row[key + "_phase_std"] = float(v.mean()), float(v.std(ddof=1))
        res["rows"].append(row)
        print({k: row[k] for k in row if k not in ("phases",)}, flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
