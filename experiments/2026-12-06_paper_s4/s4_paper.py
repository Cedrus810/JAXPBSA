"""论文第 1 组（S4-0/2/3/4）：S4 两帧上的导数检查、网格 × 相位、HVP 对力差分的成本。

计划 docs/superpowers/plans/2026-12-06-jaxpbsa-3-0-paper-experiments-and-release.md §1。
口径（S4-0）：load_canonical("S4")；复合物 = 全部 1835 原子，配体 = ligand_idx（同一坐标）；
spl4 + spl4，w = 0.03 nm，ε_in 1 / ε_out 78.54，0.15 M 线性盐，溶剂 sdh、参考库仑边界（= benchmark_v3.py）。
网格：配体以包围盒中心为中心、边长 48 Å（h = 0.5 Å 时 97³）；复合物 make_grid(padding = 20 Å)。
方向：复合物 = 配体整体沿（受体几何中心 → 配体几何中心）平移，受体不动；配体 = 固定种子随机位移场，
去掉整体平移与转动后归一化（‖d‖ = 1 Å）。

    python s4_paper.py fd   --frame ligand|complex --out X.json [--dtype float64]
    python s4_paper.py grid --frame ligand|complex --h 0.5 --phases 8 --out X.json
    python s4_paper.py cost --frame ligand|complex --what hvp|fd --out X.json

单位：坐标 Å 输入；能量 kJ/mol；方向导数按位移参数 s（Å）给出：dE/ds（kJ/mol/Å）、d²E/ds²（kJ/mol/Å²）。
"""
import argparse
import json
import os
import platform
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

ROOT = "/home/ruigengji/JAXPBSA"
sys.path.insert(0, ROOT)
from jaxpbsa.engine import Engine, Grid, System, pb_model  # noqa: E402
from jaxpbsa.pb.grid import make_grid  # noqa: E402
from jaxpbsa.pb.single_state import SolveConfig  # noqa: E402

MODEL = dict(eps_in=1.0, eps_out=78.54, salt_molar=0.15, boundary="sdh")


def frame(name):
    from jaxpbsa.openmm_io import load_canonical
    d = load_canonical(root=ROOT)
    pos, q, rad = (np.asarray(d[k], float) for k in ("positions_A", "charge", "radii"))
    lig, rec = np.asarray(d["ligand_idx"]), np.asarray(d["receptor_idx"])
    if name == "ligand":
        pos, q, rad = pos[lig], q[lig], rad[lig]
        rng = np.random.default_rng(0)
        v = rng.standard_normal(pos.shape)
        x = pos - pos.mean(0)
        v -= v.mean(0)
        # 去掉刚体转动：v ← v − ω × x，ω 为最小二乘解
        A = np.zeros((3 * len(x), 3))
        for i, xi in enumerate(x):
            A[3 * i:3 * i + 3] = -np.array([[0, -xi[2], xi[1]], [xi[2], 0, -xi[0]], [-xi[1], xi[0], 0]])
        w = np.linalg.lstsq(A, v.ravel(), rcond=None)[0]
        v = v - (A @ w).reshape(v.shape)
        direction = v / np.linalg.norm(v)
    else:
        n = pos[lig].mean(0) - pos[rec].mean(0)
        direction = np.zeros_like(pos)
        direction[lig] = n / np.linalg.norm(n)
    return pos, q, rad, direction


def grid_for(name, pos, h):
    if name == "ligand":
        center = 0.5 * (pos.min(0) + pos.max(0))
        n = int(round(48.0 / h)) + 1
        return Grid(tuple(float(x - 0.5 * (n - 1) * h) / 10 for x in center), (n, n, n), h / 10)
    g = make_grid(pos[None], h, padding=20.0)
    return Grid(tuple(x / 10 for x in g.origin), g.shape, g.h / 10)


def engine(name, pos, rad, h, dt, tol):
    return Engine(pb_model(**MODEL), grid_for(name, pos, h), float(rad.max()) / 10,
                  SolveConfig(tol=tol, max_iter=20000, use_mg=True), dtype=dt)


def peak():
    try:
        return jax.devices()[0].memory_stats().get("peak_bytes_in_use")
    except Exception:
        return None


def timed(fn, *a, n=3):
    out = jax.block_until_ready(fn(*a))
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*a))
        ts.append(time.perf_counter() - t0)
    return out, float(np.median(ts))


def meta(a, eng, n_atoms):
    return {"argv": sys.argv, "host": platform.node(), "device": str(jax.devices()[0]), "jax": jax.__version__,
            "dtype": a.dtype, "grid_shape": list(eng.grid.shape), "spacing_nm": eng.grid.spacing_nm, "n_atoms": n_atoms,
            "model": MODEL, "precision": eng.precision()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=("fd", "grid", "cost"))
    ap.add_argument("--frame", choices=("ligand", "complex"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="float64", choices=("float64", "float32"))
    ap.add_argument("--h", type=float, default=0.5, help="网格间距 Å")
    ap.add_argument("--phases", type=int, default=8)
    ap.add_argument("--tol", type=float, default=1e-10)
    ap.add_argument("--what", choices=("hvp", "fd"), default="hvp")
    ap.add_argument("--delta", type=float, default=1e-3, help="cost/fd 的差分步长 Å")
    a = ap.parse_args()
    if os.path.exists(a.out) and os.path.getsize(a.out) > 0:
        print("已有结果，跳过", a.out)
        return
    dt = jnp.float64 if a.dtype == "float64" else jnp.float32
    pos, q, rad, d = frame(a.frame)
    eng = engine(a.frame, pos, rad, a.h, dt, a.tol)
    ef = jax.jit(eng.energy_and_forces)
    hv = jax.jit(eng.hvp)
    mk = lambda p: System.from_angstrom(jnp.asarray(p, dt), jnp.asarray(q, dt), jnp.asarray(rad, dt))  # noqa: E731
    dn = jnp.asarray(d / 10.0, dt)  # 每 Å 位移参数对应的 nm 位移（HVP 的切向量）
    res = meta(a, eng, len(q))

    def slope_curv(p):
        o = ef(mk(p))
        s = -float(jnp.sum(o["forces"] * jnp.asarray(d, dt))) / 10.0  # kJ/mol/nm × (nm/Å) → kJ/mol/Å
        hvp = hv(mk(p), dn)
        c = float(jnp.sum(hvp * dn))  # kJ/mol/nm² × nm² per Å² → kJ/mol/Å²
        return o, s, c

    if a.task == "fd":
        o, s0, c0 = slope_curv(pos)
        res.update(energy=float(o["energy"]), slope=s0, curvature=c0, status=[int(x) for x in o["status"]], rows=[])
        for k in range(9):
            delta = 10 ** (-1 - k / 2)
            op, om = ef(mk(pos + delta * d)), ef(mk(pos - delta * d))
            e_fd = (float(op["energy"]) - float(om["energy"])) / (2 * delta)
            f_p = -float(jnp.sum(op["forces"] * jnp.asarray(d, dt))) / 10.0
            f_m = -float(jnp.sum(om["forces"] * jnp.asarray(d, dt))) / 10.0
            c_fd = (f_p - f_m) / (2 * delta)
            res["rows"].append({"delta_A": delta, "slope_fd": e_fd, "slope_err": e_fd - s0,
                                "curv_fd": c_fd, "curv_err": c_fd - c0,
                                "status": [int(x) for x in op["status"]] + [int(x) for x in om["status"]]})
            print(res["rows"][-1], flush=True)
    elif a.task == "grid":
        rng = np.random.default_rng(1)
        shifts = rng.uniform(0.0, a.h, size=(a.phases, 3))
        res["rows"] = []
        for sft in shifts:
            o, s, c = slope_curv(pos + sft)
            res["rows"].append({"shift_A": sft.tolist(), "energy": float(o["energy"]), "slope": s, "curvature": c,
                                "status": [int(x) for x in o["status"]]})
            print(res["rows"][-1], flush=True)
        sl = np.array([r["slope"] for r in res["rows"]])
        cu = np.array([r["curvature"] for r in res["rows"]])
        en = np.array([r["energy"] for r in res["rows"]])
        res["summary"] = {k: {"mean": float(v.mean()), "std": float(v.std(ddof=1)), "min": float(v.min()),
                              "max": float(v.max())} for k, v in (("energy", en), ("slope", sl), ("curvature", cu))}
        res["peak_bytes"] = peak()
    else:  # cost：一次 HVP vs 力的中心差分（2 次 energy+forces），各自单独进程以得到干净峰值
        sysm = mk(pos)
        if a.what == "hvp":
            hvp, t = timed(hv, sysm, dn)
            res.update(what="hvp", seconds=t, curvature=float(jnp.sum(hvp * dn)))
        else:
            def fd(p):
                op, om = ef(mk(p + a.delta * d)), ef(mk(p - a.delta * d))
                return (op["forces"] - om["forces"]) / (2 * a.delta)
            g, t = timed(fd, pos)
            res.update(what="fd", delta_A=a.delta, seconds=t,
                       curvature=-float(jnp.sum(g * jnp.asarray(d, dt))) / 10.0)
        res["peak_bytes"] = peak()
        print(res, flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
