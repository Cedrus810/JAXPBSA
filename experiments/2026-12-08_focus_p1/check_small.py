"""P1 小体系核对（181 CPU fp64）：(1) 细层 = 粗层时与单层 ½ρᵀΔu 一致；(2) 方向一阶/二阶导对有限差分。"""
import sys, time
import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, "/home/ruigengji/JAXPBSA")
from jaxpbsa.functional.focus import make_focus_energy, directional_derivatives, atoms_near_box
from jaxpbsa.functional.lower import lower
from jaxpbsa.functional.model import PBModel, LinearSalt
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig
from jaxpbsa.pb.charges import assign_density_bspline_vectorized
from jaxpbsa.constants import KT_TO_KCAL

rng = np.random.default_rng(0)
c = jnp.asarray(rng.uniform(-2.5, 2.5, (8, 3)))
q = jnp.asarray([0.6, -0.4, 0.3, -0.7, 0.5, -0.2, 0.4, -0.5])
r = jnp.asarray(rng.uniform(1.3, 1.8, 8))
m = PBModel(eps_in=1.0, eps_out=78.54, swin=0.3, electrolyte=LinearSalt(0.15), ion_radius=2.0, boundary="sdh")
cfg = SolveConfig(tol=1e-11, max_iter=20000, use_mg=True)
rmax = 1.8
G = GridSpec((-12.0, -12.0, -12.0), (49, 49, 49), 0.5)

# (1) 细层 = 粗层
t0 = time.time()
E = make_focus_energy(m, G, G, rmax, cfg, np.arange(8), with_info=True)
e1, info = jax.jit(E)(c, q, r)
tot = 0.0
for mm in (m, m.reference("coulomb")):
    L = lower(mm, G, rmax); f = L.fields(c, q, r); u = L.solve(f, cfg).u
    rho = assign_density_bspline_vectorized(c, q, G, 4)
    tot = tot + (1 if mm is m else -1) * 0.5 * G.h ** 3 * jnp.sum(rho * u)
print("(1) focus(fine=coarse) %.12f  single ½ρᵀΔu %.12f  diff %.2e  n_inside %d  %.1fs" %
      (e1, tot * KT_TO_KCAL, e1 - tot * KT_TO_KCAL, int(info["n_inside"]), time.time() - t0))

# (2) 真两层：细层 0.25 Å 盒 12 Å
F = GridSpec((-6.0, -6.0, -6.0), (49, 49, 49), 0.25)
idx = atoms_near_box(np.asarray(c), F, rmax + 2.0 + 0.3 + 1.0)
E2 = make_focus_energy(m, G, F, rmax, cfg, idx)
d = jnp.asarray(rng.standard_normal((8, 3))); d = d / jnp.linalg.norm(d)
t0 = time.time()
e, d1, d2 = jax.jit(lambda cc: directional_derivatives(E2, cc, q, r, d))(c)
print("(2) E %.10f  dE/ds %.10f  d2E/ds2 %.10f   %.1fs" % (e, d1, d2, time.time() - t0))
Ej = jax.jit(E2)
gj = jax.jit(lambda cc: jax.jvp(lambda s: E2(cc + s * d, q, r), (0.0,), (1.0,))[1])
for dl in (1e-2, 1e-3, 1e-4):
    ep, em = float(Ej(c + dl * d, q, r)), float(Ej(c - dl * d, q, r))
    gp, gm = float(gj(c + dl * d)), float(gj(c - dl * d))
    print(f"   δ {dl:g}: FD slope err {(ep - em) / (2 * dl) - float(d1):.2e}   FD(slope) curv err {(gp - gm) / (2 * dl) - float(d2):.2e}"
          f"   FD2(E) curv err {(ep - 2 * float(e) + em) / dl ** 2 - float(d2):.2e}")
