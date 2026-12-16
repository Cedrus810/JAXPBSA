"""第一阶段任务 3：批量中坏样本不污染其余样本（总稿 §6.4：训练批次使用显式失败掩码）。
容差：vmap 与单样本的差来自归约顺序。2026-12-16 181 CPU fp64 实测：样本 0 能量 1.0e-15、力 5.5e-15；样本 2 能量 0、力 3.5e-15
（experiments/2026-12-16_phase1/t3.log）。取实测峰值 × 10。"""
import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.engine import result as R
from jaxpbsa.pb.single_state import SolveConfig

GRID = Grid((-0.8, -0.8, -0.8), (33, 33, 33), 0.05)
Q = np.array([1.0, -0.6])
RAD = np.array([0.18, 0.16])
POS = [np.array([[-0.2, 0.013, 0.007], [0.2, -0.011, 0.005]]),
       np.array([[np.nan, 0.0, 0.0], [0.2, 0.0, 0.0]]),
       np.array([[-0.15, 0.02, 0.0], [0.22, -0.01, 0.01]])]
TOL_REL = 6e-14


def test_batch_isolates_bad_sample():
    eng = Engine(pb_model(2.0, salt_molar=0.15, boundary="sdh"), GRID, 0.18,
                 SolveConfig(tol=1e-10, max_iter=2000, use_mg=True))
    batch = System.create(np.stack(POS), np.stack([Q] * 3), np.stack([RAD] * 3))
    ob = eng.energy_and_forces_batch(batch)
    assert [bool(x) for x in ob["grad_valid"]] == [True, False, True]
    assert int(ob["failure_stage"][1]) == R.STAGE_INPUT
    for i in (0, 2):
        oi = eng.energy_and_forces(System.create(POS[i], Q, RAD))
        de = abs(float(ob["energy"][i]) - float(oi["energy"])) / abs(float(oi["energy"]))
        df = np.abs(np.asarray(ob["forces"][i]) - np.asarray(oi["forces"])).max() / np.abs(np.asarray(oi["forces"])).max()
        print(f"sample {i}: rel dE {de:.3e}, rel dF {df:.3e}")
        assert de <= TOL_REL and df <= TOL_REL
