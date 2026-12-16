"""第一阶段任务 10：周期 LPB / NPB。
- 有盐算符非奇异：带净电荷、background="none" 也收敛，不投影成零均值。
- NPB 弱场趋于 LPB。
- 充电积分：J*(1) = ∫₀¹ ∂J/∂λ dλ，∂J/∂λ = c t² Σ b₁ u(λ)（包络；b = λ b₁，J*(0) = 0），16 点 Gauss–Legendre。
2026-12-16 181 CPU fp64 实测（experiments/2026-12-16_phase1/t10.log）：弱场 q = 0.01 相对差 3.8e-8；充电积分（q = 3）1.7e-14。
门槛取实测 × 10。"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from jaxpbsa.engine import result as R
from jaxpbsa.functional.discrete import metric_constant
from jaxpbsa.functional.lower import lower
from jaxpbsa.functional.model import Ions, LinearSalt, PBModel
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import PBProblem, SolveConfig

G = GridSpec((0.0, 0.0, 0.0), (32, 32, 32), 0.5)
X = jnp.asarray([[8.0, 8.0, 8.0]])
R1 = jnp.asarray([2.0])
CFG = SolveConfig(tol=1e-12, max_iter=5000, newton_max_iter=60, newton_inner_tol=1e-3)
TOL_WEAK = 4e-7
TOL_CHARGING = 2e-13


def _solve(model, q):
    Lw = lower(model, G, 2.0)
    f = Lw.fields(X, jnp.asarray([q]), R1)
    return Lw, f, Lw.solve(f, CFG)


def test_lpb_charged_is_nonsingular_no_projection():
    Lw, f, res = _solve(PBModel(eps_in=1.0, eps_out=78.54, electrolyte=LinearSalt(0.15), boundary="periodic",
                                background="none"), 1.0)
    assert int(res.status) == R.CONVERGED
    assert abs(float(jnp.mean(res.u))) > 1e-6


def test_npb_weak_field_tends_to_lpb():
    lpb = PBModel(eps_in=1.0, eps_out=78.54, electrolyte=LinearSalt(0.15), boundary="periodic")
    npb = PBModel(eps_in=1.0, eps_out=78.54, electrolyte=Ions((1, -1), (0.15, 0.15)), boundary="periodic")
    Ll, fl, rl = _solve(lpb, 0.01)
    Ln, fn, rn = _solve(npb, 0.01)
    assert int(rl.status) == R.CONVERGED and int(rn.status) == R.CONVERGED
    el, en = float(Ll.energy(rl.u, fl)), float(Ln.energy(rn.u, fn))
    print(f"weak field rel diff {abs(en - el) / abs(el):.3e}")
    assert abs(en - el) <= TOL_WEAK * abs(el)


def test_npb_charging_integral():
    npb = PBModel(eps_in=1.0, eps_out=78.54, electrolyte=Ions((1, -1), (0.15, 0.15)), boundary="periodic")
    Ln, f1, r1 = _solve(npb, 3.0)
    assert int(r1.status) == R.CONVERGED
    j1 = float(Ln.energy(r1.u, f1))
    c = metric_constant(G.h)
    nodes, weights = np.polynomial.legendre.leggauss(16)
    acc = 0.0
    for t, w in zip(0.5 * (nodes + 1), 0.5 * weights):
        f = PBProblem(t * f1.b, f1.eps_x, f1.eps_y, f1.eps_z, f1.kbar2, f1.u_bc)
        r = Ln.solve(f, CFG)
        acc += w * c * float(jnp.sum(f1.b * r.u))
    print(f"charging J*(1) {j1:.12e} integral {acc:.12e} rel {abs(acc - j1) / abs(j1):.3e}")
    assert abs(acc - j1) <= TOL_CHARGING * abs(j1)
