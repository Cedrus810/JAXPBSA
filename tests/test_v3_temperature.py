"""第一阶段任务 7：温度参数化（PBModel.temperature_K）。
物理依据：u = eφ/kT 的无量纲化下，线性 PB 中 Bjerrum 长度与 kT 的温度依赖相消，T 只经 κ²(T) 进入；
无盐（Poisson）时 Born 能与 T 无关；NPB 的 Boltzmann 项 exp(−q u) 中 u ∝ 1/T，T 真实进入。
容差：默认温度逐位不变（== 比较）。2026-12-16 181 CPU fp64 实测（experiments/2026-12-16_phase1/t7.log）：Born 298.15 → 330 K
相对差 7.7e-16；LPB dE/dT 差分（ΔT = 0.05 K）对 make_param_grad 1.0e-8；NPB 斜率 2.789e-3 对 LPB 1.816e-3 kcal/mol/K，
两档 ΔT 的差 ≤ 1.5e-10。Born、LPB 门槛取实测 × 10。"""
import dataclasses

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from jaxpbsa.autodiff import make_energy_force, make_param_grad
from jaxpbsa.functional.model import Ions, LinearSalt, PBModel
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig

G = GridSpec((-8.0, -8.0, -8.0), (33, 33, 33), 0.5)
X = jnp.asarray([[0.13, 0.07, -0.05]])
Q1 = jnp.asarray([1.0])
R1 = jnp.asarray([2.0])
CFG = SolveConfig(tol=1e-12, max_iter=20000, use_mg=True)
TOL_BORN = 8e-15
TOL_LPB_FD = 1e-7


def E(model, q=Q1):
    return float(make_energy_force(model, G, 2.0, CFG, "coulomb")(X, q, R1)["energy_kcal_mol"])


def test_default_temperature_bitwise_unchanged():
    m = PBModel(eps_in=1.0, eps_out=78.54, electrolyte=LinearSalt(0.15), boundary="sdh")
    assert m.temperature_K == 298.15
    assert E(m) == E(dataclasses.replace(m, temperature_K=298.15))


def test_born_energy_temperature_independent():
    m = PBModel(eps_in=1.0, eps_out=78.54, boundary="sdh")
    e0, e1 = E(m), E(dataclasses.replace(m, temperature_K=330.0))
    print(f"Born rel diff {abs(e1 - e0) / abs(e0):.3e}")
    assert abs(e1 - e0) <= TOL_BORN * abs(e0)


def test_lpb_temperature_derivative_matches_param_grad():
    m = PBModel(eps_in=1.0, eps_out=78.54, electrolyte=LinearSalt(0.15), boundary="sdh")
    dT = 0.05
    fd = (E(dataclasses.replace(m, temperature_K=298.15 + dT))
          - E(dataclasses.replace(m, temperature_K=298.15 - dT))) / (2 * dT)
    an = float(make_param_grad(m, G, 2.0, CFG, "coulomb")(X, Q1, R1)["dE_dtemperature"])
    print(f"LPB dE/dT fd {fd:.10e} an {an:.10e} rel {abs(fd - an) / abs(an):.3e}")
    assert abs(fd - an) <= TOL_LPB_FD * abs(an)


def test_npb_temperature_slope_differs_from_lpb():
    q = jnp.asarray([3.0])   # 强场：非线性项起作用
    npb = PBModel(eps_in=1.0, eps_out=78.54, electrolyte=Ions((1, -1), (0.15, 0.15)), boundary="sdh")
    lpb = PBModel(eps_in=1.0, eps_out=78.54, electrolyte=LinearSalt(0.15), boundary="sdh")
    slopes = {}
    for name, m in (("npb", npb), ("lpb", lpb)):
        for dT in (0.05, 0.1):
            slopes[(name, dT)] = (E(dataclasses.replace(m, temperature_K=298.15 + dT), q)
                                  - E(dataclasses.replace(m, temperature_K=298.15 - dT), q)) / (2 * dT)
    print({k: f"{v:.8e}" for k, v in slopes.items()})
    noise = max(abs(slopes[("npb", 0.05)] - slopes[("npb", 0.1)]), abs(slopes[("lpb", 0.05)] - slopes[("lpb", 0.1)]))
    assert abs(slopes[("npb", 0.05)] - slopes[("lpb", 0.05)]) > 10 * noise


def test_param_grad_at_nondefault_temperature():
    # 审查 C1（2026-12-16）：make_param_grad 曾把 T 写死为 298.15，T ≠ 298.15 时在 κ²(298.15) 与解 κ²(T) 的错配点求值
    m = PBModel(eps_in=1.0, eps_out=78.54, electrolyte=LinearSalt(0.15), boundary="sdh", temperature_K=310.0)
    o = make_param_grad(m, G, 2.0, CFG, "coulomb")(X, Q1, R1)
    e = E(m)
    assert abs(float(o["energy_kcal_mol"]) - e) <= 1e-12 * abs(e)
    step = 1e-3
    fd = (E(dataclasses.replace(m, eps_out=m.eps_out + step)) - E(dataclasses.replace(m, eps_out=m.eps_out - step))) / (2 * step)
    an = float(o["dE_deps_out"])
    assert abs(fd - an) <= TOL_LPB_FD * abs(an)
