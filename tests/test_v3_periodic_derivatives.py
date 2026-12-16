"""第一阶段任务 12：周期 / Neumann 的力、HVP、参数导数（总稿 §16.2）。
参考态：同边界、均匀 ε_in、无盐（周期无盐参考态带均匀中和背景）。
门槛：力 vs 中心差分（两档步长取较好者）、参数导数 vs 中心差分用总稿 §16.2 Reference64 的 1e-5；HVP 双线性对称 1e-6。
2026-12-16 181 CPU fp64 实测（experiments/2026-12-16_phase1/t12.log）：力 vs 差分最好 1.8e-8；HVP 对称 ≤ 8.5e-13；
HVP vs 力差分（δ = 1e-4 Å）8.2e-6；参数导数 ≤ 1.5e-6（离子半径）。力、对称、HVP 门槛取实测 × 10，参数导数取规格 1e-5（× 10 会更松）。"""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from jaxpbsa.autodiff import make_energy_force, make_hvp, make_param_grad
from jaxpbsa.functional.model import LinearSalt, PBModel
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig

G = GridSpec((0.0, 0.0, 0.0), (32, 32, 32), 0.5)
GN = GridSpec((0.0, 0.0, 0.0), (33, 33, 33), 0.5)
X = jnp.asarray([[6.1, 8.03, 7.9], [9.9, 7.95, 8.1]])
Q = jnp.asarray([1.0, -1.0])
RAD = jnp.asarray([1.8, 1.6])
CFG = SolveConfig(tol=1e-12, max_iter=5000)
MODELS = {"periodic_poisson": (PBModel(eps_in=1.0, eps_out=78.54, boundary="periodic"), G),
          "periodic_lpb": (PBModel(eps_in=1.0, eps_out=78.54, electrolyte=LinearSalt(0.15), boundary="periodic"), G),
          "neumann_lpb": (PBModel(eps_in=1.0, eps_out=78.54, electrolyte=LinearSalt(0.15), boundary="neumann"), GN)}
TOL_FD = 2e-7
TOL_PARAM = 1e-5
TOL_SYM = 9e-12
TOL_HVP_FD = 9e-5


@pytest.mark.parametrize("name", list(MODELS))
def test_forces_match_central_difference(name):
    model, grid = MODELS[name]
    ef = make_energy_force(model, grid, 1.8, CFG, model.boundary)
    o = ef(X, Q, RAD)
    assert bool(o["grad_valid"])
    d = np.random.default_rng(1).normal(size=X.shape)
    d /= np.linalg.norm(d)
    an = float(-jnp.sum(o["force_kcal_mol_A"] * d))
    errs = []
    for s in (1e-3, 1e-4):
        ep = float(ef(X + s * d, Q, RAD)["energy_kcal_mol"])
        em = float(ef(X - s * d, Q, RAD)["energy_kcal_mol"])
        errs.append(abs((ep - em) / (2 * s) - an) / abs(an))
    print(f"{name} force fd rel {errs}")
    assert min(errs) <= TOL_FD


@pytest.mark.parametrize("name", list(MODELS))
def test_hvp_symmetric(name):
    model, grid = MODELS[name]
    hvp = make_hvp(model, grid, 1.8, CFG, model.boundary)
    rng = np.random.default_rng(2)
    a, b = (jnp.asarray(rng.normal(size=X.shape)) for _ in range(2))
    z = jnp.zeros(2)
    ha = hvp(X, Q, RAD, a, z, z)[0]
    hb = hvp(X, Q, RAD, b, z, z)[0]
    s1, s2 = float(jnp.sum(b * ha)), float(jnp.sum(a * hb))
    print(f"{name} hvp sym {abs(s1 - s2) / max(abs(s1), abs(s2)):.3e}")
    assert abs(s1 - s2) <= TOL_SYM * max(abs(s1), abs(s2))


@pytest.mark.parametrize("name", list(MODELS))
def test_hvp_matches_force_difference(name):
    model, grid = MODELS[name]
    hvp = make_hvp(model, grid, 1.8, CFG, model.boundary)
    ef = make_energy_force(model, grid, 1.8, CFG, model.boundary)
    d = jnp.asarray(np.random.default_rng(3).normal(size=X.shape))
    z = jnp.zeros(2)
    hd = hvp(X, Q, RAD, d, z, z)[0]
    s = 1e-4
    fd = -(ef(X + s * d, Q, RAD)["force_kcal_mol_A"] - ef(X - s * d, Q, RAD)["force_kcal_mol_A"]) / (2 * s)
    err = float(jnp.abs(hd - fd).max() / jnp.abs(fd).max())
    print(f"{name} hvp vs force fd {err:.3e}")
    assert err <= TOL_HVP_FD


PARAMS = [("dE_deps_in", "eps_in", 1e-4), ("dE_deps_out", "eps_out", 1e-3), ("dE_dswin", "swin", 1e-5),
          ("dE_dion_radius", "ion_radius", 1e-5), ("dE_dtemperature", "temperature_K", 0.05)]


@pytest.mark.parametrize("key,field,step", PARAMS)
def test_param_grad_periodic_lpb(key, field, step):
    model, grid = MODELS["periodic_lpb"]
    an = float(make_param_grad(model, grid, 1.8, CFG, model.boundary)(X, Q, RAD)[key])

    def E(m):
        return float(make_energy_force(m, grid, 1.8, CFG, m.boundary)(X, Q, RAD)["energy_kcal_mol"])
    v = getattr(model, field)
    fd = (E(dataclasses.replace(model, **{field: v + step})) - E(dataclasses.replace(model, **{field: v - step}))) / (2 * step)
    print(f"{key} an {an:.10e} fd {fd:.10e} rel {abs(fd - an) / abs(an):.3e}")
    assert abs(fd - an) <= TOL_PARAM * abs(an)
