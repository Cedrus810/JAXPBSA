"""egg-box 实测（计划 docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-eggbox.md）。181 CPU fp64，MG，tol 1e-10。

    python probe_eggbox.py SYSTEM MODEL   # SYSTEM ∈ ion,dipole,cluster；MODEL ∈ default,diel,ion_access
结果追加进 eggbox_<SYSTEM>_<MODEL>.json（每个 (h, w) 一条，已有的跳过，可续跑）。
"""
import json
import os
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.single_state import SolveConfig

L = 1.6  # nm，盒长
HS = (0.05, 0.04, 0.025, 0.02, 0.0125)
WS = (0.03, 0.05, 0.08)
OFFS = np.random.default_rng(2026).uniform(0, 1, (16, 3))  # 分数偏移，各 h 共用


def system(name):
    if name == "ion":
        return np.zeros((1, 3)), np.array([1.0]), np.array([0.2])
    if name == "dipole":
        return np.array([[-0.2, 0.013, 0.007], [0.2, -0.011, 0.005]]), np.array([1.0, -0.6]), np.array([0.18, 0.16])
    rng = np.random.default_rng(0)  # 12 原子团簇（同 M12 测试，Å → nm）
    pts = []
    while len(pts) < 12:
        p = rng.uniform(-3.5, 3.5, 3)
        if np.linalg.norm(p) < 3.8 and all(np.linalg.norm(p - x) > 1.6 for x in pts):
            pts.append(p)
    return np.array(pts) / 10, rng.normal(0, 0.5, 12), rng.uniform(1.2, 1.8, 12) / 10


def model(kind, w):
    if kind == "default":
        return pb_model(1.0, 78.54, salt_molar=0.15, boundary="sdh", swin_nm=w)
    if kind == "diel":
        return pb_model(1.0, 78.54, boundary="sdh", swin_nm=w)
    if kind == "ion_access":
        return pb_model(78.54, 78.54, salt_molar=0.15, boundary="sdh", swin_nm=w)
    raise ValueError(kind)


def main():
    sname, mkind = sys.argv[1], sys.argv[2]
    out = f"eggbox_{sname}_{mkind}.json"
    res = json.load(open(out)) if os.path.exists(out) else {}
    c0, q, r = system(sname)
    c0 = c0 - c0.mean(0)
    for w in WS:
        for h in HS:
            key = f"h{h}_w{w}"
            if key in res:
                continue
            n = int(round(L / h)) + 1
            g = Grid((-L / 2,) * 3, (n, n, n), h)
            eng = Engine(model(mkind, w), g, float(r.max()), SolveConfig(tol=1e-10, max_iter=20000, use_mg=True))
            fn = jax.jit(eng.energy_and_forces)
            t0 = time.perf_counter()
            es, fs, ok = [], [], []
            for o in OFFS:
                s = System.create(c0 + o * h, q, r)
                o_ = fn(s)
                es.append(float(o_["energy"]))
                fs.append(np.asarray(o_["forces"]))
                ok.append(bool(o_["grad_valid"]))
            es, fs = np.array(es), np.array(fs)
            fstd = fs.std(0)  # [N,3]
            res[key] = {"h": h, "w": w, "n": n, "all_valid": all(ok), "E_mean": float(es.mean()), "E_std": float(es.std()),
                        "E_rel_std": float(es.std() / abs(es.mean())) if es.mean() != 0 else None,
                        "F_noise_rms": float(np.sqrt((fstd ** 2).mean())), "F_noise_max": float(fstd.max()),
                        "F_mean_abs_max": float(np.abs(fs.mean(0)).max()), "wall_s": time.perf_counter() - t0}
            print(sname, mkind, key, json.dumps(res[key]), flush=True)
            json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
