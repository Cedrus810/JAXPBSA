#!/usr/bin/env python3
"""库改动核对（2026-12-15）：`Lowered` 的 sdh 分支改调 `_sdh_fast`（逐元素缩并）后，PB-CV 全程（场构建边界值 + 求解 +
盒外场能 + 包络梯度）对旧写法（2.0 `sdh_boundary_values`）的能量与力差，以及全程耗时。旧写法用替换模块属性的方式复原。

    python check_sdh_fast.py --out out
"""
from __future__ import annotations

import argparse
import json
import platform

import numpy as np

import warm_start as W  # noqa: E402
import breakdown as B  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import importlib  # noqa: E402
LW = importlib.import_module("jaxpbsa.functional.lower")  # 包里同名函数会遮住子模块属性
from jaxpbsa.pb.boundary import sdh_boundary_values  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    out = W.HERE / a.out
    X = np.load(out / "traj_A.npy")
    prm, crd, sysm, npep = W.C.load_system("native")
    q, rad, dq, ca = W.C.peptide_params(prm, sysm, npep)
    res = dict(host=platform.node(), device=str(jax.devices()[0]), ms={}, diff={})
    new_impl = LW._sdh_fast
    for dt, tag in ((jnp.float32, "fp32"), (jnp.float64, "fp64")):
        LW._sdh_fast = new_impl
        fn_new, grid = W.make_fn(q, rad, dt)
        z = jnp.zeros(tuple(grid.shape), dt)
        jax.block_until_ready(fn_new(jnp.asarray(X[0], dt), z))       # jit 在首次调用时 trace：替换期间先调用一次
        LW._sdh_fast = sdh_boundary_values
        fn_old, _ = W.make_fn(q, rad, dt)
        jax.block_until_ready(fn_old(jnp.asarray(X[0], dt), z))
        LW._sdh_fast = new_impl
        res["ms"][f"{tag}_old"] = B.timeit(fn_old, jnp.asarray(X[0], dt), z)
        res["ms"][f"{tag}_new"] = B.timeit(fn_new, jnp.asarray(X[0], dt), z)
        dE, dF = [], []
        for xx in X[::30]:
            o, n = fn_old(jnp.asarray(xx, dt), z), fn_new(jnp.asarray(xx, dt), z)
            dE.append(abs(float(n["e"]) - float(o["e"])))
            go = np.asarray(o["g"], np.float64)
            dF.append(float(np.linalg.norm(np.asarray(n["g"], np.float64) - go) / np.linalg.norm(go)))
        res["diff"][tag] = dict(n=len(dE), abs_dE_kJ_max=max(dE), rel_dF_max=max(dF))
    print(json.dumps(res, indent=1), flush=True)
    (out / "check_sdh_fast.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
