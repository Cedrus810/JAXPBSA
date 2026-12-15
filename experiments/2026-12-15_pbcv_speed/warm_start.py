#!/usr/bin/env python3
"""PB-CV 热启动实测（2026-12-15）。

用户 2026-12-15 原话："前面加速 然后 molink 一点？"——加速第 1 项：溶剂态 PCG 用上一步的电势作初值。
库里 `solve_state(..., u_init)` 已支持初值，`envelope.make_energy_force` 没接出来；本脚本在实验目录里复刻
make_energy_force 的包络定理路径，只多一个 u0 输入、多返回溶剂态 u，不改库代码。参考态是 DST 直接解，不受初值影响。

设置与 CLN025 PBSA 配对 v2 的 PB 部分相同：fp32，97³ h 0.5 Å，tol 1e-5，MG-PCG，sdh 边界，库仑参考态。
轨迹：从 ../2026-12-12_cln025_pbsa/starts/start_1.xml 起，无偏置 LangevinMiddle 2 fs 跑 N 步、每步记肽坐标。
对比：步距 stride ∈ {1, 5, 10}（每步算 PB / MTS 每 5、10 步算一次）下，冷启动（u0 = 0）与热启动（u0 = 上一次 u）
的溶剂态迭代数、每次耗时，以及两者能量与力的差。

    python warm_start.py --steps 300 --out out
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
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=0")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "2026-12-12_cln025_pbsa"))
import pbsa_cv  # noqa: E402,F401  (sets sys.path for jaxpbsa / pbcv / cln025)
import cln025 as C  # noqa: E402
import pbcv  # noqa: E402
from jaxpbsa.constants import KT_TO_KCAL  # noqa: E402
from jaxpbsa.functional.lower import lower  # noqa: E402
from jaxpbsa.pb.grid import GridSpec  # noqa: E402
from jaxpbsa.pb.single_state import SolveConfig  # noqa: E402

KJ = 4.184


def trajectory(n_steps):
    import openmm as mm
    import openmm.unit as u
    import paired
    prm, sysm, npep = paired.base_system()
    integ = mm.LangevinMiddleIntegrator(C.TEMP_K * u.kelvin, 1 / u.picosecond, C.DT_FS * u.femtosecond)
    integ.setRandomNumberSeed(20261215)
    ctx = mm.Context(sysm, integ, mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"})
    paired.set_state(ctx, EXP / "2026-12-12_cln025_pbsa/starts/start_1.xml")
    X = []
    for _ in range(n_steps + 1):
        X.append(ctx.getState(getPositions=True, enforcePeriodicBox=False)
                 .getPositions(asNumpy=True).value_in_unit(u.angstrom)[:npep])
        integ.step(1)
    return prm, sysm, npep, np.asarray(X, np.float64)


def make_fn(q, rad, dtype):
    h, nn = 0.5, 97
    grid = GridSpec(tuple([-0.5 * (nn - 1) * h] * 3), (nn, nn, nn), h)
    cen = jnp.asarray(np.asarray(grid.origin) + 0.5 * (np.asarray(grid.shape) - 1) * h, dtype)
    cfg = SolveConfig(tol=1e-5, max_iter=20000, use_mg=True)
    model = pbcv.MODEL
    Ls = lower(model, grid, float(rad.max()))
    Lr = lower(model.reference("coulomb"), grid, float(rad.max()))
    qj, rj = jnp.asarray(q, dtype), jnp.asarray(rad, dtype)

    def delta_j(coords, u0):
        fs, fr = Ls.fields(coords, qj, rj), Lr.fields(coords, qj, rj)
        rs = Ls.solve(jax.lax.stop_gradient(fs), cfg, u_init=u0)
        rr = Lr.solve(jax.lax.stop_gradient(fr), cfg)
        us, ur = jax.lax.stop_gradient(rs.u), jax.lax.stop_gradient(rr.u)
        dj = Ls.energy(us, fs) - Lr.energy(ur, fr)
        dw = Ls.exterior_energy(coords, qj, rj) - Lr.exterior_energy(coords, qj, rj)
        return dj - dw, (rs, rr)

    @jax.jit
    def fn(x, u0):
        placed = x - jnp.mean(x, axis=0) + cen
        (e, (rs, rr)), gc = jax.value_and_grad(delta_j, has_aux=True)(placed, u0)
        g = gc * KT_TO_KCAL * KJ
        g = g - jnp.mean(g, axis=0)
        return dict(e=e * KT_TO_KCAL * KJ, g=g, u=rs.u, it=rs.iterations, st=rs.status, relres=rs.relative_residual,
                    st_ref=rr.status)

    return fn, grid


def run(fn, X, stride, warm, dtype, shape):
    zeros = jnp.zeros(shape, dtype)
    u0 = zeros
    rows, E, G = [], [], []
    for x in X[::stride]:
        t = time.perf_counter()
        out = fn(jnp.asarray(x, dtype), u0)
        jax.block_until_ready(out)
        dt = time.perf_counter() - t
        u0 = out["u"] if warm else zeros
        rows.append((int(out["it"]), dt, int(out["st"]), int(out["st_ref"]), float(out["relres"])))
        E.append(float(out["e"]))
        G.append(np.asarray(out["g"], np.float64))
    return rows, np.asarray(E), np.asarray(G)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    out = HERE / a.out
    out.mkdir(exist_ok=True)
    dtype = jnp.float32
    prm, sysm, npep, X = trajectory(a.steps)
    np.save(out / "traj_A.npy", X)
    q, rad, dq, ca = C.peptide_params(prm, sysm, npep)
    fn, grid = make_fn(q, rad, dtype)
    shape = tuple(grid.shape)
    fn(jnp.asarray(X[0], dtype), jnp.zeros(shape, dtype))["e"].block_until_ready()   # 编译
    res = dict(host=platform.node(), device=str(jax.devices()[0]), jax=jax.__version__, dtype="fp32", grid="97^3 h0.5",
               tol=1e-5, n_steps=a.steps, dt_fs=C.DT_FS, strides={})
    for stride in (1, 5, 10):
        cold, Ec, Gc = run(fn, X, stride, False, dtype, shape)
        warm, Ew, Gw = run(fn, X, stride, True, dtype, shape)
        k = slice(1, None)    # 第 1 次两者都是冷启动
        ic, iw = np.array([r[0] for r in cold])[k], np.array([r[0] for r in warm])[k]
        tc, tw = np.array([r[1] for r in cold])[k], np.array([r[1] for r in warm])[k]
        gn = np.linalg.norm(Gc[k].reshape(len(ic), -1), axis=1)
        dg = np.linalg.norm((Gw[k] - Gc[k]).reshape(len(ic), -1), axis=1)
        r = dict(n_calls=len(ic),
                 iters_cold_mean=float(ic.mean()), iters_warm_mean=float(iw.mean()),
                 iters_cold_minmax=[int(ic.min()), int(ic.max())], iters_warm_minmax=[int(iw.min()), int(iw.max())],
                 ms_cold_median=1e3 * float(np.median(tc)), ms_warm_median=1e3 * float(np.median(tw)),
                 speedup_median=float(np.median(tc) / np.median(tw)),
                 abs_dE_kJ_max=float(np.abs(Ew[k] - Ec[k]).max()),
                 rel_dF_max=float((dg / gn).max()), rel_dF_median=float(np.median(dg / gn)),
                 status_nonzero=int(sum(r[2] != 0 or r[3] != 0 for r in cold + warm)),
                 relres_warm_max=float(max(r[4] for r in warm)), relres_cold_max=float(max(r[4] for r in cold)))
        res["strides"][str(stride)] = r
        print(stride, json.dumps(r), flush=True)
    (out / "warm_start.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
