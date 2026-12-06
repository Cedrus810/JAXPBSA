"""单元格邻居表 vs 稠密建表：对集合一致；溢出报告；计时（181 CPU fp64）。"""
import json
import time

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from jaxpbsa.particle import PME, cell_neighbor_pairs, neighbor_pairs

out = {}
TRI = np.array([[40.0, 0, 0], [8.0, 38.0, 0], [-5.0, 9.0, 36.0]])


def pairset(p, n):
    p = np.asarray(p)[: int(n)]
    return set(map(tuple, np.sort(p, axis=1)))


for n in (500, 3000):
    rng = np.random.default_rng(n)
    c = rng.uniform(0, 1, (n, 3)) @ TRI
    cap = 400_000
    pd, nd, od = neighbor_pairs(jnp.asarray(c), jnp.asarray(TRI), 9.0, cap)
    pc, ncn, oc = cell_neighbor_pairs(jnp.asarray(c), TRI, 9.0, cap)  # 每格容量自动
    out[f"N{n}"] = {"n_pairs_dense": int(nd), "n_pairs_cell": int(ncn), "same_set": pairset(pd, nd) == pairset(pc, ncn),
                    "overflow_dense": bool(od), "overflow_cell": bool(oc)}
    q = rng.normal(0, 0.5, n)
    q -= q.mean()
    pm = PME((48,) * 3, alpha=0.35, cutoff=9.0, order=6, capacity=cap)
    e_d = float(pm.energy(c, q, TRI, None, (pd, nd, od))["energy"])
    e_c = float(pm.energy(c, q, TRI, None, (pc, ncn, oc))["energy"])
    out[f"N{n}"]["rel_E"] = abs(e_d - e_c) / abs(e_d)
small = cell_neighbor_pairs(jnp.asarray(np.random.default_rng(1).uniform(0, 1, (500, 3)) @ TRI), TRI, 9.0, 400_000, 2)
out["cell_capacity_2_overflow"] = bool(small[2])
out["too_few_cells_overflow"] = bool(cell_neighbor_pairs(jnp.asarray(np.random.default_rng(1).uniform(0, 1, (50, 3)) * 20), np.eye(3) * 20, 9.0, 10_000, 64)[2])
# 计时：N = 3000 / 30000（立方盒，水的数密度 ~0.1/Å³）
for n, L in ((3000, 31.0), (30000, 67.0)):
    rng = np.random.default_rng(7)
    c = jnp.asarray(rng.uniform(0, L, (n, 3)))
    box = np.eye(3) * L
    cap = int(n * 0.1 * 4 / 3 * np.pi * 9.0 ** 3 / 2 * 1.3)
    cc = cell_neighbor_pairs(c, box, 9.0, cap)  # 自动容量 → 记下来给 jit 用
    m_cap = int(np.max(np.bincount(np.asarray((np.floor(np.asarray(c) / L * np.floor(L / 9.0)) % np.floor(L / 9.0)) @ np.array([np.floor(L / 9.0) ** 2, np.floor(L / 9.0), 1])).astype(int))) * 1.25) + 8
    f_cell = jax.jit(lambda x: cell_neighbor_pairs(x, box, 9.0, cap, m_cap))
    jax.block_until_ready(f_cell(c))
    t0 = time.perf_counter()
    r = jax.block_until_ready(f_cell(c))
    row = {"cell_capacity": m_cap, "auto_same_count": int(cc[1]) == int(r[1]), "capacity": cap, "n_pairs": int(r[1]), "overflow": bool(r[2]), "cell_s": time.perf_counter() - t0}
    if n <= 3000:
        f_d = jax.jit(lambda x: neighbor_pairs(x, jnp.asarray(box), 9.0, cap))
        jax.block_until_ready(f_d(c))
        t0 = time.perf_counter()
        jax.block_until_ready(f_d(c))
        row["dense_s"] = time.perf_counter() - t0
    out[f"timing_N{n}"] = row
print(json.dumps(out, indent=1))
json.dump(out, open("probe_cell_list.json", "w"), indent=1)
