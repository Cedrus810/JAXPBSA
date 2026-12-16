"""公开接口的响应算符与电荷设计薄封装（第二阶段 2.6，2026-12-16）。实现在 ``response/``（M12）与 ``inverse/``（M13）；
完整的设计 / 反演（约束、鲁棒、半径联合、参数拟合）在第三阶段（docs/superpowers/plans/2026-12-16-jaxpbsa-roadmap-after-preprint.md）。

电荷设计目标（与 experiments/2026-12-13_inverse_design/run_bd.py 的 PB 耦合目标同形）：
    F(θ) = mean_k ΔG_elec(q_L(θ); 放置 k) + (μ/2)‖q_L(θ) − q_L0‖²，q_L = q_L0 + Bθ（按组保持净电荷，``ChargeParam``）。
放置 k = 复合物整体刚体平移 offsets_nm[k]（Table 8 网格复核的结论：单放置优化的收益在别的放置上会缩小甚至变号，
experiments/2026-12-16_table8_grid/README.md）；``eval_offsets_nm`` 给出未参与优化的放置上的评价。
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from .system import System
from .units import KCAL_TO_KJ


class EngineResponse:
    """线性 PB、几何固定时 U(q) = ½ qᵀ K q；K 的单位 kJ/mol/e²（``response.ResponseOperator`` 的公开单位版）。"""

    def __init__(self, op):
        self._op = op
        self.n = op.n

    def apply(self, v):
        kv, ok = self._op.apply(v)
        return kv * KCAL_TO_KJ, ok

    def energy(self, q):
        e, ok = self._op.energy(q)
        return e * KCAL_TO_KJ, ok

    def dense(self, block: int = 16):
        K, ok = self._op.dense(block)
        return K * KCAL_TO_KJ, ok

    @property
    def n_applies(self) -> int:
        return self._op.n_applies


def charge_objective(eng, system: System, receptor, ligand, *, mu_kj_mol_e2: float, offsets_nm=None, groups=None,
                     **bind_kw):
    from ..inverse.params import ChargeParam
    lig = np.asarray(ligand, np.int64)
    q0 = np.asarray(system.charges, float)
    param = ChargeParam(q0[lig], groups)
    B = np.asarray(param.B)
    offs = np.zeros((1, 3)) if offsets_nm is None else np.asarray(offsets_nm, float).reshape(-1, 3)
    mu = float(mu_kj_mol_e2)

    def f(theta):
        ql = np.asarray(param(jnp.asarray(theta)))
        q = q0.copy()
        q[lig] = ql
        s = system.replace(charges=jnp.asarray(q, system.charges.dtype))
        vals, grads, oks = [], [], []
        for o in offs:
            r = eng.binding_energy(s.replace(positions=s.positions + jnp.asarray(o, s.positions.dtype)), receptor,
                                   ligand, **bind_kw)
            vals.append(float(r["delta_elec"]))
            grads.append(np.asarray(r["dE_dcharges"], float)[lig])
            oks.append(bool(r["valid"]))
        dq = ql - q0[lig]
        val = float(np.mean(vals)) + 0.5 * mu * float(dq @ dq)
        g = B.T @ (np.mean(grads, axis=0) + mu * dq)
        f.last = {"delta_elec_mean": float(np.mean(vals)), "valid": all(oks), "q_ligand": ql}
        return val, g

    return f, np.zeros(param.n_params), param


def optimize_charges(eng, system: System, receptor, ligand, *, mu_kj_mol_e2: float, offsets_nm=None,
                     eval_offsets_nm=None, groups=None, max_iter: int = 50, tol: float = 1e-8, **bind_kw) -> dict:
    from scipy.optimize import minimize
    f, th0, param = charge_objective(eng, system, receptor, ligand, mu_kj_mol_e2=mu_kj_mol_e2, offsets_nm=offsets_nm,
                                     groups=groups, **bind_kw)
    v0, _ = f(th0)
    hist = [v0]
    res = minimize(f, th0, jac=True, method="L-BFGS-B", options={"maxiter": int(max_iter), "gtol": float(tol)},
                   callback=lambda x: hist.append(f(x)[0]))
    vf, _ = f(res.x)
    lig = np.asarray(ligand, np.int64)
    q = np.asarray(system.charges, float).copy()
    q[lig] = np.asarray(param(jnp.asarray(res.x)))
    out = {"charges": jnp.asarray(q), "charges_ligand": jnp.asarray(q[lig]), "theta": res.x,
           "objective_initial": v0, "objective_final": vf, "objective_history": np.asarray(hist),
           "n_iter": int(res.nit), "success": bool(res.success), "message": str(res.message),
           "valid": bool(f.last["valid"]), "mu_kj_mol_e2": float(mu_kj_mol_e2)}
    if eval_offsets_nm is not None:
        s1 = system.replace(charges=jnp.asarray(q, system.charges.dtype))
        out["eval_initial"] = eng.binding_placement_report(system, receptor, ligand, eval_offsets_nm, **bind_kw)
        out["eval_final"] = eng.binding_placement_report(s1, receptor, ligand, eval_offsets_nm, **bind_kw)
    return out
