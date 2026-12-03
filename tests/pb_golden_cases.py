"""2.0 重构前后 make_frame_solver 输出对照的算例 (docs/superpowers/plans/2026-12-01-jaxpbsa-2-0.md Task 1)。

录制和比较都在 CPU + fp64 下进行: 同一份运算图在 CPU 上逐次确定, 才能把"重构改了数值"
和"GPU scatter 原子加的非确定性"分开。
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from jaxpbsa.pb import PBParams, make_frame_solver, make_grid


def _born():
    return np.zeros((1, 3)), np.array([1.0]), np.array([2.0])


def _dipole():
    c = np.array([[-2.0, 0.13, 0.07], [2.0, -0.11, 0.05]])
    return c, np.array([1.0, -1.0]), np.array([1.8, 1.8])


def _tri():
    c = np.array([[-3.0, 0.0, 0.0], [0.0, 1.5, 0.0], [3.2, 0.0, 0.5]])
    return c, np.array([0.6, -0.9, 0.5]), np.array([1.7, 1.9, 1.6])


#: name -> (几何, PBParams 覆盖项, h, padding)
FRAME_CASES = {
    "born_binary_nosalt": (_born, dict(eps_in=1.0, eps_out=80.0, ionic_strength_M=0.0, swin=0.0), 0.5, 8.0),
    "dipole_binary_salt": (_dipole, dict(), 0.5, 8.0),
    "dipole_fraction": (_dipole, dict(surface="fraction"), 0.5, 8.0),
    "dipole_gaussian": (_dipole, dict(surface="gaussian"), 0.5, 8.0),
    "dipole_gaussian_gap": (_dipole, dict(surface="gaussian_gap"), 0.5, 8.0),
    "dipole_npb": (_dipole, dict(nonlinear=True), 0.5, 8.0),
    "dipole_mg_refpcg": (_dipole, dict(precond="mg", ref_solver="pcg"), 0.5, 8.0),
}

_SCALARS = ("g_pb", "g_pb_ion", "g_pb_raw", "g_pb_selfcorr", "relres_solvent", "relres_ref")
_INTS = ("iters_solvent", "iters_ref", "converged")


def _frame_record(out):
    rec = {k: float(out[k]) for k in _SCALARS if k in out}
    rec.update({k: int(out[k]) for k in _INTS})
    u = np.asarray(out["u_solvent"], dtype=np.float64)
    rec["u_sum"] = float(u.sum())
    rec["u_l2"] = float(np.sqrt((u * u).sum()))
    return rec


def run_all() -> dict:
    res = {}
    for name, (geom, kw, h, pad) in FRAME_CASES.items():
        c, q, r = geom()
        grid = make_grid(c[None], h, padding=pad)
        solve = make_frame_solver(grid, r, PBParams(**kw), return_potential=True)
        res[name] = _frame_record(solve(c, q))

    # 轨迹 warm start: 同一编译, 3 帧
    c, q, r = _dipole()
    grid = make_grid(c[None], 0.5, padding=8.0)
    solve = make_frame_solver(grid, r, PBParams())
    traj = np.stack([c + np.array([0.05 * i, 0.0, 0.0]) for i in range(3)])
    outs, _ = solve.trajectory(traj, q, warm=True)
    res["dipole_traj_warm"] = {
        "g_pb": [float(v) for v in np.asarray(outs["g_pb"])],
        "iters_solvent": [int(v) for v in np.asarray(outs["iters_solvent"])],
    }

    # C/R/L 三态 (参考势叠加路径)
    c, q, r = _tri()
    grid = make_grid(c[None], 0.5, padding=8.0)
    solve = make_frame_solver(grid, r, PBParams())
    out = solve.triplet(c, q, [0, 1], [2])
    res["tri_triplet"] = {
        "delta_g_pb": float(out["delta_g_pb"]),
        "g_pb_complex": float(out["g_pb_complex"]),
        "g_pb_receptor": float(out["g_pb_receptor"]),
        "g_pb_ligand": float(out["g_pb_ligand"]),
        "iters": [int(v) for v in np.asarray(out["iters"])],
        "converged": int(out["converged"]),
    }
    return res
