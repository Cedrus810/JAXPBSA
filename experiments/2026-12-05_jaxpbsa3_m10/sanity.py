"""M10 首次端到端检查：NaCl 常规胞/原胞、Wigner 常数，Ewald 参考与 PME。"""
import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from jaxpbsa.constants import COULOMB_K
from jaxpbsa.particle import PME, ewald_reference

a = 5.64
r0 = a / 2
M_NACL = 1.747564594633182
na = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]]) * a
cl = na + np.array([.5, 0, 0]) * a
c = np.vstack([na, cl])
q = np.r_[np.ones(4), -np.ones(4)]
box = np.eye(3) * a
ref = -M_NACL * COULOMB_K / r0
for al in (0.5, 0.8):
    e = ewald_reference(c, q, box, al, 3, 8)
    print("conv", al, float(e["energy"]) / 4, ref, float(e["energy"]) / 4 / ref - 1)
prim = np.array([[0, .5, .5], [.5, 0, .5], [.5, .5, 0]]) * a
cp = np.array([[0, 0, 0], [a / 2, 0, 0]])
e = ewald_reference(cp, np.array([1., -1.]), prim, 0.8, 4, 8)
print("prim", float(e["energy"]) / ref - 1)
sh = np.array([[i, j, k] for i in range(2) for j in range(2) for k in range(2)]) * a
c2 = (c[None] + sh[:, None]).reshape(-1, 3)
q2 = np.tile(q, 8)
for mesh, p in (((16,) * 3, 4), ((24,) * 3, 6), ((32,) * 3, 6), ((48,) * 3, 6)):
    pm = PME(mesh, alpha=0.7, cutoff=5.6, order=p)
    e = pm.energy(c2, q2, box * 2)
    print("pme 2x2x2", mesh, p, float(e["energy"]) / 32 / ref - 1, bool(e["cutoff_ok"]), int(e["n_pairs"]),
          float(e["cutoff_jump_bound"]))
L = 10.0
e = ewald_reference(np.zeros((1, 3)), np.ones(1), np.eye(3) * L, 0.4, 3, 10)
w = -2.837297479480620 * COULOMB_K / (2 * L)
print("wigner", float(e["energy"]), w, float(e["energy"]) / w - 1)
