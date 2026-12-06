"""3.0 M06：包络定理下的两态反应场能量与力（细化稿 §5.2–§5.3；计划
docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m06.md）。

ΔU(x) = J_s(v_s*(x); x) − J_r(v_r*(x); x)，两态 J 都只对内点 v 驻值，壳层 g(x) 是显式参数，
所以 dΔU/dx = ∂ΔU/∂x |_{v 固定}：先求两态解（stop_gradient），再对固定解处的 ΔJ 求 x 的梯度。
每次调用两次求解；2.0 ``pb/forces.py`` 的伴随路径为正向 2 + 转置 2。
误差与残差成一阶关系（细化稿 §5.2），见 tests/test_v3_m06.py 的残差律测试。

能量 U = ΔJ* − ΔW_out（2026-12-05 M05 修订细化稿 §2.3）：J* 只含盒内场能，非零 Dirichlet 边界时
比物理能量多出盒外场能 W_out（Born 离子 ε_in=1、盒半长 6 Å 时两态差 22.8 kcal/mol）。W_out 只依赖 x
（``Lowered.exterior_energy``），减去后包络定理仍成立，且 U 与物理能量 ½ρᵀΔu 只差离散误差
（实测 ≤ 0.15%，experiments/2026-12-05_jaxpbsa3_m05/README.md）。零边界时 W_out = 0，U = ΔJ* = ½ρᵀΔu·h³。
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from ..constants import KT_TO_KCAL
from ..engine.result import finite_inputs, with_input_check
from ..functional.lower import lower
from ..functional.model import LinearSalt, PBModel
from ..pb.grid import GridSpec
from ..pb.single_state import SolveConfig


def make_energy_force(model: PBModel, grid: GridSpec, r_max: float, cfg: SolveConfig,
                      reference_boundary: str = "zero"):
    """返回 jit 后的 ``fn(coords Å, q e, radii Å) -> dict``。

    dict：``energy_kcal_mol``（ΔJ* − ΔW_out）、``delta_J_kcal_mol``、``delta_W_out_kcal_mol``、``force_kcal_mol_A``（−∂U/∂R）、``dE_dq``（kcal/mol/e）、
    ``dE_dradii``（kcal/mol/Å）、``status_solvent``/``status_ref``、``relres_*``、``grad_valid``。
    求解失败时 ``grad_valid=False``，数值照常返回（不抛异常）。
    """
    if reference_boundary not in ("zero", "coulomb"):
        raise ValueError(f'reference_boundary 必须是 "zero" 或 "coulomb"，得到 {reference_boundary!r}')
    Ls = lower(model, grid, r_max)
    Lr = lower(model.reference(reference_boundary), grid, r_max)

    def delta_j(coords, q, radii):
        # 离散场只算一次：求解与能量必须用同一份场。若在求导图外另算一次，spl4 表面七次多项式在
        # 两个编译图里的舍入不同（单个面值差到 ~2e-7），能量会在"略有不同的问题"上求值
        # （2026-12-05 单离子实测 ΔE 偏 4.3e-8 kcal/mol），见 experiments/2026-12-05_jaxpbsa3_m06/README.md。
        fs, fr = Ls.fields(coords, q, radii), Lr.fields(coords, q, radii)
        rs = Ls.solve(jax.lax.stop_gradient(fs), cfg)
        rr = Lr.solve(jax.lax.stop_gradient(fr), cfg)
        us, ur = jax.lax.stop_gradient(rs.u), jax.lax.stop_gradient(rr.u)
        dj = Ls.energy(us, fs) - Lr.energy(ur, fr)
        dw = Ls.exterior_energy(coords, q, radii) - Lr.exterior_energy(coords, q, radii)
        return dj - dw, (rs, rr, dj, dw)

    @jax.jit
    def fn(coords, q, radii):
        (e, (rs, rr, dj, dw)), (gc, gq, gr) = jax.value_and_grad(
            delta_j, argnums=(0, 1, 2), has_aux=True)(coords, q, radii)
        ok = finite_inputs(coords, q, radii)
        return {"energy_kcal_mol": e * KT_TO_KCAL,
                "delta_J_kcal_mol": dj * KT_TO_KCAL, "delta_W_out_kcal_mol": dw * KT_TO_KCAL,
                "force_kcal_mol_A": -gc * KT_TO_KCAL,
                "dE_dq": gq * KT_TO_KCAL,
                "dE_dradii": gr * KT_TO_KCAL,
                "status_solvent": with_input_check(rs.status, ok), "status_ref": with_input_check(rr.status, ok),
                "relres_solvent": rs.relative_residual, "relres_ref": rr.relative_residual,
                "iters_solvent": rs.iterations, "iters_ref": rr.iterations,
                "grad_valid": rs.grad_valid & rr.grad_valid & ok}

    return fn


def make_energy(model: PBModel, grid: GridSpec, r_max: float, cfg: SolveConfig,
                reference_boundary: str = "zero"):
    """只求 U = ΔJ* − ΔW_out（kcal/mol），供有限差分对照。"""
    Ls = lower(model, grid, r_max)
    Lr = lower(model.reference(reference_boundary), grid, r_max)

    @jax.jit
    def fn(coords, q, radii):
        fs, fr = Ls.fields(coords, q, radii), Lr.fields(coords, q, radii)
        dj = Ls.energy(Ls.solve(fs, cfg).u, fs) - Lr.energy(Lr.solve(fr, cfg).u, fr)
        dw = Ls.exterior_energy(coords, q, radii) - Lr.exterior_energy(coords, q, radii)
        return (dj - dw) * KT_TO_KCAL

    return fn


def make_param_grad(model: PBModel, grid: GridSpec, r_max: float, cfg: SolveConfig,
                    reference_boundary: str = "zero"):
    """模型参数的包络梯度（总稿 §11、§16.2）。返回 jit 后的 ``fn(coords Å, q, radii Å) -> dict``（kcal/mol 单位）：

    - ``dE_deps_in``、``dE_deps_out``（全部模型）；
    - ``dE_dswin``、``dE_dion_radius``（kcal/mol/Å；表面窗口与离子排除半径）；
    - ``dE_dionic_strength_M``、``dE_dtemperature``（kcal/mol/K）：线性盐时给出，否则 NaN；
    - ``dE_dion_conc_M``：非线性 PB 各离子浓度，否则 None。
    U = ΔJ* − ΔW_out 在固定两态解处对参数求偏导（包络定理；与力同一份解，每次 2 次求解）。
    参考态的 ε、w、离子半径随溶剂态一起变（参考态 ε = ε_in）。
    """
    if reference_boundary not in ("zero", "coulomb"):
        raise ValueError(f'reference_boundary 必须是 "zero" 或 "coulomb"，得到 {reference_boundary!r}')
    Ls = lower(model, grid, r_max)
    Lr = lower(model.reference(reference_boundary), grid, r_max)
    salt = isinstance(model.electrolyte, LinearSalt)
    npb = model.nonlinear

    def delta_j(th, coords, q, radii, us, ur):
        ls = Ls.with_params(th["eps_in"], th["eps_out"], th.get("I"), th.get("T"), th["swin"], th["irad"],
                            th.get("conc"))
        lr = Lr.with_params(th["eps_in"], th["eps_in"], swin=th["swin"], ion_radius=th["irad"])
        dj = ls.energy(us, ls.fields(coords, q, radii)) - lr.energy(ur, lr.fields(coords, q, radii))
        dw = ls.exterior_energy(coords, q, radii) - lr.exterior_energy(coords, q, radii)
        return (dj - dw) * KT_TO_KCAL

    @jax.jit
    def fn(coords, q, radii):
        rs = Ls.solve(Ls.fields(coords, q, radii), cfg)
        rr = Lr.solve(Lr.fields(coords, q, radii), cfg)
        dt = coords.dtype
        th = {"eps_in": jnp.asarray(model.eps_in, dt), "eps_out": jnp.asarray(model.eps_out, dt),
              "swin": jnp.asarray(model.swin, dt), "irad": jnp.asarray(model.ion_radius, dt)}
        if salt:
            th["I"] = jnp.asarray(model.ionic_strength_M(), dt)
            th["T"] = jnp.asarray(298.15, dt)
        if npb:
            th["conc"] = jnp.asarray(model.electrolyte.conc_M, dt)
        e, g = jax.value_and_grad(delta_j)(th, coords, q, radii,
                                           jax.lax.stop_gradient(rs.u), jax.lax.stop_gradient(rr.u))
        ok = finite_inputs(coords, q, radii)
        nan = jnp.full((), jnp.nan, dt)
        return {"energy_kcal_mol": e, "dE_deps_in": g["eps_in"], "dE_deps_out": g["eps_out"],
                "dE_dswin": g["swin"], "dE_dion_radius": g["irad"],
                "dE_dionic_strength_M": g["I"] if salt else nan, "dE_dtemperature": g["T"] if salt else nan,
                "dE_dion_conc_M": g["conc"] if npb else None,
                "status_solvent": with_input_check(rs.status, ok), "status_ref": with_input_check(rr.status, ok),
                "grad_valid": rs.grad_valid & rr.grad_valid & ok}

    return fn

