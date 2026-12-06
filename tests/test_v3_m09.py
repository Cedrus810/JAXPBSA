"""JAXPBSA 3.0 M09 Engine 公开 API（计划 docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m09.md）。

容差依据：experiments/2026-12-05_jaxpbsa3_m09/probe_m09.json（181 CPU fp64，33³ h=0.05 nm，dipole；lin sdh 与 npb zero）：
- 单位换算：能量、力与 make_energy_force × 4.184 / 41.84 逐位相等；HVP 与 make_hvp × 41.84 差 ≤ 9.1e-13（max 5.2e4）。
- 包络力 vs −jax.grad(engine.energy)（伴随）：≤ 7.7e-12 kJ/mol/nm（max|F| 259）；能量相对差 ≤ 6.2e-16。
- padding：能量差 0，真实原子力差 ≤ 5.7e-14，HVP 差 ≤ 7.3e-12，padding 原子力为 0。
均取 × 10（实测为 0 处要求 0）。
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpbsa.autodiff import make_energy_force, make_hvp
from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.single_state import SolveConfig

TOL_HVP_UNIT = 1e-11
TOL_ENV_VS_ADJ_F = 8e-11
TOL_ENV_VS_ADJ_E = 7e-15
TOL_PAD_F = 6e-13
TOL_PAD_HVP = 8e-11

CFG = SolveConfig(tol=1e-12, max_iter=20000, newton_max_iter=60, newton_inner_tol=1e-3)
GRID = Grid((-0.8, -0.8, -0.8), (33, 33, 33), 0.05)
POS = np.array([[-0.2, 0.013, 0.007], [0.2, -0.011, 0.005]])
Q = np.array([1.0, -0.6])
RAD = np.array([0.18, 0.16])
SYS = System.create(POS, Q, RAD)
PAD = System.create(np.vstack([POS, [[0.5, 0.5, 0.5]]]), np.append(Q, 0.9), np.append(RAD, 0.15),
                    [True, True, False])
MODELS = {"lin_sdh": pb_model(2.0, salt_molar=0.15, boundary="sdh"),
          "npb_zero": pb_model(2.0, ions=((1, 0.15), (-1, 0.15)), boundary="zero")}
T = np.random.default_rng(3).normal(size=POS.shape)


@pytest.fixture(scope="module", params=list(MODELS))
def engine(request):
    return Engine(MODELS[request.param], GRID, 0.18, CFG)


def test_units_match_internal_functions(engine):
    ef = engine.energy_and_forces(SYS)
    ref = make_energy_force(engine.model, GRID.spec(), 1.8, CFG, engine.reference_boundary)(
        jnp.asarray(POS * 10), jnp.asarray(Q), jnp.asarray(RAD * 10))
    assert float(ef["energy"]) == 4.184 * float(ref["energy_kcal_mol"])
    assert np.array_equal(np.asarray(ef["forces"]), 41.84 * np.asarray(ref["force_kcal_mol_A"]))
    hv = engine.hvp(SYS, T)
    hv_ref = make_hvp(engine.model, GRID.spec(), 1.8, CFG, engine.reference_boundary)(
        jnp.asarray(POS * 10), jnp.asarray(Q), jnp.asarray(RAD * 10), jnp.asarray(T * 10),
        jnp.zeros(2), jnp.zeros(2))[0]
    assert float(jnp.abs(hv - 41.84 * hv_ref).max()) <= TOL_HVP_UNIT


def test_envelope_forces_equal_minus_grad_of_energy(engine):
    ef = engine.energy_and_forces(SYS)
    e, g = jax.jit(jax.value_and_grad(lambda r: engine.energy(SYS.replace(positions=r))))(SYS.positions)
    assert abs(float(e) - float(ef["energy"])) / abs(float(ef["energy"])) <= TOL_ENV_VS_ADJ_E
    assert float(jnp.abs(ef["forces"] + g).max()) <= TOL_ENV_VS_ADJ_F
    assert bool(ef["grad_valid"])


def test_padding_is_inert(engine):
    ef, efp = engine.energy_and_forces(SYS), engine.energy_and_forces(PAD)
    assert float(efp["energy"]) == float(ef["energy"])
    assert float(jnp.abs(efp["forces"][:2] - ef["forces"]).max()) <= TOL_PAD_F
    assert float(jnp.abs(efp["forces"][2]).max()) == 0.0
    hv, hvp = engine.hvp(SYS, T), engine.hvp(PAD, np.vstack([T, [[1.0, 2.0, 3.0]]]))
    assert float(jnp.abs(hvp[:2] - hv).max()) <= TOL_PAD_HVP
    assert float(jnp.abs(hvp[2]).max()) == 0.0


def test_capabilities_and_rejection():
    eng = Engine(pb_model(2.0, chgm="spl2", boundary="zero"), GRID, 0.18, CFG)
    caps = eng.capabilities()
    assert caps["forces"] and not caps["hvp"]
    # 2026-12-05 整体收口 C3：批量能量/力已实现（energy_and_forces_batch），batched 随 forces 为真
    assert caps["batched"] and not (caps["periodic"] or caps["distributed"])
    assert caps["precision"]["actual"] == "float64" and not caps["precision"]["truncated"]
    with pytest.raises(ValueError):
        eng.hvp(SYS, T)
    assert eng.reference_boundary == "zero"
    assert Engine(MODELS["lin_sdh"], GRID, 0.18, CFG).reference_boundary == "coulomb"
