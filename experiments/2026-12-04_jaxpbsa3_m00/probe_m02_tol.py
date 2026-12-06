"""M02 测试容差依据：fp64 33³ 随机场上的转置误差、grad 一致性、J*=½c bᵀu 的舍入水平。"""
import jax, jax.numpy as jnp, numpy as np
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import PBProblem, SolveConfig, solve_state
from jaxpbsa.pb.operator import interior_mask
from jaxpbsa.pb.observables import state_energy_volume_kT
from jaxpbsa.functional import DirichletOperator, linear_functional, metric_constant

g = GridSpec((0.0, 0.0, 0.0), (33, 33, 33), 0.5)
m = interior_mask(g)
def prob(seed, shell):
    r = np.random.default_rng(seed); n = g.shape
    ex = r.uniform(1, 80, (n[0]-1, n[1], n[2])); ey = r.uniform(1, 80, (n[0], n[1]-1, n[2])); ez = r.uniform(1, 80, (n[0], n[1], n[2]-1))
    k2 = r.uniform(0, 1, n); b = r.normal(size=n) * np.asarray(m)
    ubc = r.normal(size=n) * (~np.asarray(m)) if shell else np.zeros(n)
    return PBProblem(*(jnp.asarray(a) for a in (b, ex, ey, ez, k2, ubc)))
tr, gr, ej = [], [], []
for s in range(5):
    p = prob(s, True); op = DirichletOperator.from_problem(p, g); r = np.random.default_rng(100+s)
    u, v = (jnp.asarray(r.normal(size=g.shape)) for _ in range(2))
    av = op.matvec(v); au = op.matvec(u)
    tr.append(float(abs(jnp.vdot(u, av) - jnp.vdot(v, au)) / (jnp.linalg.norm(u) * jnp.linalg.norm(av))))
    w = jnp.asarray(r.normal(size=g.shape))
    grad = jax.grad(linear_functional)(w, p, g)
    uu = jnp.where(m, w, p.u_bc)
    ref = -metric_constant(g.h) * (op.apply_full(uu) - p.b) * m
    gr.append(float(jnp.max(jnp.abs(grad - ref)) / jnp.max(jnp.abs(ref))))
    p0 = prob(s, False)
    sol = solve_state(p0, g, SolveConfig(tol=1e-13, max_iter=20000))
    J = linear_functional(sol.u, p0, g); half = state_energy_volume_kT(sol.u, p0.b, g) / (4*np.pi*560.75)  # placeholder
    half = 0.5 * metric_constant(g.h) * jnp.sum(p0.b * sol.u)
    ej.append((float(abs(J - half) / abs(half)), float(sol.relres)))
print("transpose rel", max(tr), tr); print("grad rel", max(gr), gr); print("J*-half rel, relres", ej)
