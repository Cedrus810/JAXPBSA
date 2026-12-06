"""error_report 实测：偶极与 12 原子团簇，h = 0.05 / 0.025 nm（盒长 1.6 nm），默认模型，MG tol 1e-8。181 CPU fp64。"""
import json
import time

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.single_state import SolveConfig


def cluster():
    rng = np.random.default_rng(0)
    pts = []
    while len(pts) < 12:
        p = rng.uniform(-3.5, 3.5, 3)
        if np.linalg.norm(p) < 3.8 and all(np.linalg.norm(p - x) > 1.6 for x in pts):
            pts.append(p)
    return np.array(pts) / 10, rng.normal(0, 0.5, 12), rng.uniform(1.2, 1.8, 12) / 10


SYS = {"dipole": (np.array([[-0.2, 0.013, 0.007], [0.2, -0.011, 0.005]]), np.array([1.0, -0.6]), np.array([0.18, 0.16])),
       "cluster": cluster()}
out = {}
for name, (c, q, r) in SYS.items():
    for h, n in ((0.05, 33), (0.025, 65)):
        t0 = time.perf_counter()
        eng = Engine(pb_model(1.0, 78.54, salt_molar=0.15, boundary="sdh"), Grid((-0.8,) * 3, (n,) * 3, h), float(r.max()))
        rep = eng.error_report(System.create(c, q, r), n_offsets=8)
        rep = {k: v for k, v in rep.items()}
        rep["wall_s"] = time.perf_counter() - t0
        out[f"{name}_h{h}"] = rep
        print(name, h, json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "method"}) for k, v in rep.items()}), flush=True)
        json.dump(out, open("error_report.json", "w"), indent=1, ensure_ascii=False)
