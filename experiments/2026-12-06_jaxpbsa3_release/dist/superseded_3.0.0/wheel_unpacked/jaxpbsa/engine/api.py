"""3.0 M09：公开 API（总稿 §13；细化稿 D1/D2；计划 docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-m09.md）。

公开单位：长度 nm、电荷 e、能量 kJ/mol（D1）。kT 沿用 2.0 的 ``KT_TO_KCAL``（D2）。电势场 kT/e。
能量 U = ΔJ* − ΔW_out（两态反应场能，细化稿 §2.3 2026-12-05 修订）。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

from ..autodiff.envelope import make_energy_force, make_param_grad
from ..autodiff.hvp import make_hvp
from ..autodiff.implicit import implicit_solve
from ..constants import KT_TO_KCAL, NM_TO_ANGSTROM
from ..functional.lower import lower
from ..functional.model import Ions, LinearSalt, PBModel
from ..pb.grid import GridSpec
from ..pb.single_state import SolveConfig
from .system import System
from .units import KCAL_TO_KJ

_F = KCAL_TO_KJ * NM_TO_ANGSTROM          # kcal/mol/Å → kJ/mol/nm
_H = KCAL_TO_KJ * NM_TO_ANGSTROM ** 2     # kcal/mol/Å² → kJ/mol/nm²


@dataclass(frozen=True)
class Grid:
    origin_nm: tuple
    shape: tuple
    spacing_nm: float

    def spec(self) -> GridSpec:
        return GridSpec(tuple(float(x) * NM_TO_ANGSTROM for x in self.origin_nm),
                        tuple(int(n) for n in self.shape), float(self.spacing_nm) * NM_TO_ANGSTROM)


def pb_model(eps_in: float = 1.0, eps_out: float = 78.54, *, chgm: str = "spl4", srfm: str = "spl4",
             swin_nm: float = 0.03, salt_molar: float | None = None, ions: tuple | None = None,
             ion_radius_nm: float = 0.2, boundary: str = "sdh") -> PBModel:
    """公开单位的模型工厂。``salt_molar`` → 线性 PB；``ions=((z, c_M), ...)`` → 非线性 PB。"""
    if salt_molar is not None and ions is not None:
        raise ValueError("salt_molar 与 ions 只能给一个")
    el = None
    if salt_molar:
        el = LinearSalt(float(salt_molar))
    elif ions is not None:
        el = Ions(tuple(float(z) for z, _ in ions), tuple(float(c) for _, c in ions))
    return PBModel(eps_in=eps_in, eps_out=eps_out, chgm=chgm, srfm=srfm,
                   swin=swin_nm * NM_TO_ANGSTROM, electrolyte=el,
                   ion_radius=ion_radius_nm * NM_TO_ANGSTROM, boundary=boundary)


class Engine:
    """两态（溶剂 / 均匀 ε_in 参考）PB 反应场能量、力与 HVP。"""

    def __init__(self, model: PBModel, grid: Grid, max_radius_nm: float,
                 solver: SolveConfig | None = None, reference_boundary: str | None = None,
                 dtype=jnp.float64):
        self.model = model
        self.grid = grid
        self._g = grid.spec()
        self._rmax = float(max_radius_nm) * NM_TO_ANGSTROM
        # 默认开 MG 预条件（同 2.0 帧求解器）。2.0 的 SolveConfig 默认 use_mg=False（Jacobi），3.0 起初沿用，
        # 2026-12-05 剖析发现 S4 复合物两次求解占 92%：2080 Ti 上 energy+forces 603 → 103 ms
        # （experiments/2026-12-05_jaxpbsa3_gpu/README.md）。
        self.solver = solver or SolveConfig(tol=1e-8, max_iter=20000, use_mg=True)
        self.reference_boundary = (reference_boundary if reference_boundary is not None
                                   else ("zero" if model.boundary == "zero" else "coulomb"))
        self.dtype = dtype
        self._ls = lower(model, self._g, self._rmax)
        self._lr = lower(model.reference(self.reference_boundary), self._g, self._rmax)
        self._ef = make_energy_force(model, self._g, self._rmax, self.solver, self.reference_boundary)
        self._hvp = None
        self._hvp_diag = None
        self._batch = None
        self._pg = None

    # ---- 精度（总稿 §15.3：不能把实际被截断为 FP32 的计算标成 FP64）----------------------------
    def precision(self) -> dict:
        """请求的 dtype、实际 dtype（x64 关闭时 float64 会被 JAX 截成 float32）与 x64 开关。不拦运行。"""
        actual = jnp.zeros((), self.dtype).dtype
        return {"requested": np.dtype(self.dtype).name, "actual": np.dtype(actual).name,
                "x64_enabled": bool(jax.config.jax_enable_x64),
                "truncated": np.dtype(actual) != np.dtype(self.dtype)}

    # ---- 能力 -------------------------------------------------------------------------------
    def capabilities(self) -> dict:
        adm = self.model.capabilities()
        return {"energy": True, "forces": adm["forces"], "parameter_grad": adm["parameter_grad"],
                "jvp": adm["forces"], "vjp": adm["forces"], "hvp": adm["hvp"],
                "batched": adm["forces"], "periodic": False, "distributed": False,
                "precision": self.precision(),
                "energy_definition": "U = ΔJ* − ΔW_out (two-state reaction field, kJ/mol)",
                "model_id": adm["model_id"], "reference_boundary": self.reference_boundary}

    def _require(self, what):
        if not self.capabilities()[what]:
            raise ValueError(f"{what} 不受支持：{self.model.model_id()}（光滑阶 {self.model.smoothness_order()}）")

    # ---- 内部 -------------------------------------------------------------------------------
    @staticmethod
    def _P(system: System, x):
        """padding 槽位取第一个真实原子的值（线性映射 P：坐标/切向量 → 内部坐标）。"""
        first = jnp.argmax(system.atom_mask)
        sel = jnp.take(x, first[None], axis=-2)          # [..., 1, 3]，first 可为 traced
        return jnp.where(system.atom_mask[..., :, None], x, sel)

    @staticmethod
    def _PT(system: System, y):
        """Pᵀ：padding 槽位上的梯度加回第一个真实原子，padding 槽位为 0。"""
        first = jnp.argmax(system.atom_mask)
        m = system.atom_mask[..., :, None]
        back = jnp.sum(jnp.where(m, 0.0, y), axis=-2)
        return jnp.where(m, y, 0.0).at[..., first, :].add(back)

    def _internal(self, system: System):
        """padding 原子：电荷、半径为 0（System.internal），坐标取第一个真实原子的坐标（映射 P）。
        sdh 边界的多极中心是坐标范围中点（APBS Valist），否则 padding 坐标会移动中心
        （2026-12-05 实测：一个 padding 原子使能量差 0.16 kJ/mol、力差 0.67 kJ/mol/nm）。
        坐标重复会让 min/max 的梯度在重复值间平分，所以力与 HVP 必须按 P 的链式法则还原（``_PT``）。"""
        c, q, r = system.internal()
        c = self._P(system, c)
        return c.astype(self.dtype), q.astype(self.dtype), r.astype(self.dtype)

    # ---- 公开 -------------------------------------------------------------------------------
    def solve(self, system: System):
        """两态解（``SolveResult``，电势 kT/e）：{"solvent": …, "reference": …}。"""
        c, q, r = self._internal(system)
        return {"solvent": self._ls.solve(self._ls.fields(c, q, r), self.solver),
                "reference": self._lr.solve(self._lr.fields(c, q, r), self.solver)}

    def energy(self, system: System):
        """U（kJ/mol），可直接 ``jax.grad``（经隐式解，伴随路径）。"""
        c, q, r = self._internal(system)
        ls, lr = self._ls, self._lr
        fs, fr = ls.fields(c, q, r), lr.fields(c, q, r)
        us = implicit_solve(ls, fs, self.solver).u
        ur = implicit_solve(lr, fr, self.solver).u
        dj = ls.energy(us, fs) - lr.energy(ur, fr)
        dw = ls.exterior_energy(c, q, r) - lr.exterior_energy(c, q, r)
        return (dj - dw) * KT_TO_KCAL * KCAL_TO_KJ

    def energy_and_forces(self, system: System) -> dict:
        """包络路径（每次 2 次求解）：能量 kJ/mol、力 kJ/mol/nm（padding 原子为 0）、dE/dq kJ/mol/e。"""
        self._require("forces")
        c, q, r = self._internal(system)
        o = self._ef(c, q, r)
        return {"energy": o["energy_kcal_mol"] * KCAL_TO_KJ,
                "forces": self._PT(system, o["force_kcal_mol_A"] * _F),
                "dE_dcharges": jnp.where(system.atom_mask, o["dE_dq"] * KCAL_TO_KJ, 0.0),
                "dE_dradii": jnp.where(system.atom_mask, o["dE_dradii"] * _F, 0.0),
                "grad_valid": o["grad_valid"],
                "status": (o["status_solvent"], o["status_ref"]),
                "relative_residual": (o["relres_solvent"], o["relres_ref"]),
                "iterations": (o["iters_solvent"], o["iters_ref"])}

    def energy_and_forces_batch(self, system: System) -> dict:
        """批量包络能量与力（总稿 §15.1）。``system`` 的各字段带前导批维 [B, …]（同一网格、同一 N）。

        vmap 后的 PCG 按样本掩码推进：已收敛样本不再改变，所以逐样本结果与单独计算一致；
        每个样本的状态码与 ``grad_valid`` 都返回。批内最慢样本决定迭代轮数。
        """
        self._require("forces")
        if self._batch is None:
            self._batch = jax.jit(jax.vmap(self.energy_and_forces))
        return self._batch(system)

    def parameter_gradients(self, system: System) -> dict:
        """模型参数的包络梯度：dE/dε_in、dE/dε_out（kJ/mol）；dE/d盐浓度（kJ/mol/M）与 dE/dT（kJ/mol/K，
        T 只经 κ² 进入线性 PB）——线性盐时给出，否则 NaN；dE/dw、dE/d离子排除半径（kJ/mol/nm）；
        非线性 PB 各离子浓度 dE/dc（kJ/mol/M，只在电中性方向上有物理意义）。每次 2 次求解。"""
        self._require("parameter_grad")
        if self._pg is None:
            self._pg = make_param_grad(self.model, self._g, self._rmax, self.solver, self.reference_boundary)
        c, q, r = self._internal(system)
        o = self._pg(c, q, r)
        return {"energy": o["energy_kcal_mol"] * KCAL_TO_KJ, "dE_deps_in": o["dE_deps_in"] * KCAL_TO_KJ,
                "dE_deps_out": o["dE_deps_out"] * KCAL_TO_KJ,
                "dE_dsalt_molar": o["dE_dionic_strength_M"] * KCAL_TO_KJ,
                "dE_dtemperature": o["dE_dtemperature"] * KCAL_TO_KJ,
                "dE_dswin_nm": o["dE_dswin"] * _F, "dE_dion_radius_nm": o["dE_dion_radius"] * _F,
                "dE_dion_conc_molar": None if o["dE_dion_conc_M"] is None else o["dE_dion_conc_M"] * KCAL_TO_KJ,
                "grad_valid": o["grad_valid"], "status": (o["status_solvent"], o["status_ref"])}

    def eggbox_report(self, system: System, n_offsets: int = 8, seed: int = 0) -> dict:
        """网格伪能量与伪力（总稿 §16.1 egg-box；计划 docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-eggbox.md）。

        把体系整体平移 n_offsets 个随机亚格点偏移（[0, h)³ 内均匀），用批量接口求能量与力。刚体平移不改变
        物理能量和力，所以偏移间的离散全部是网格造成的：
        - ``E_std``：能量标准差（kJ/mol）；
        - ``F_noise_rms`` / ``F_noise_max``：各原子力分量在偏移间标准差的 RMS / 最大值（kJ/mol/nm，只计真实原子）；
        - ``E_mean``、``forces_mean``：偏移平均（网格噪声部分抵消，但平滑偏差不变）。
        只报告，不拦运行；``all_valid`` 为各偏移 ``grad_valid`` 的与。
        """
        h = float(self.grid.spacing_nm)
        offs = np.random.default_rng(seed).uniform(0.0, 1.0, (n_offsets, 3)) * h
        pos = jnp.asarray(system.positions)[None] + jnp.asarray(offs, self.dtype)[:, None, :]
        rep = lambda x: jnp.broadcast_to(x, (n_offsets,) + x.shape)  # noqa: E731
        batch = System(pos, rep(system.charges), rep(system.radii), rep(system.atom_mask))
        o = self.energy_and_forces_batch(batch)
        e, f = np.asarray(o["energy"]), np.asarray(o["forces"])
        m = np.asarray(system.atom_mask)
        fstd = f.std(0)[m]
        return {"E_mean": float(e.mean()), "E_std": float(e.std()), "F_noise_rms": float(np.sqrt((fstd ** 2).mean())),
                "F_noise_max": float(fstd.max()), "forces_mean": f.mean(0), "offsets_nm": offs,
                "all_valid": bool(np.all(np.asarray(o["grad_valid"]))), "n_offsets": n_offsets, "h_nm": h}

    def error_report(self, system: System, components=("residual", "grid_noise", "grid_2h", "boundary", "precision"),
                     n_offsets: int = 4) -> dict:
        """误差分项报告（总稿 §16.4；计划 docs/superpowers/plans/2026-12-05-jaxpbsa-3-0-error-report.md）。

        每项返回 {"kind", "method", "dE"（kJ/mol）, "dF_rms", "dF_max"（kJ/mol/nm，真实原子）}。全部是估计
        （estimate），没有可证明的上界；各项**不合成**总误差（来源不独立，没有合成依据）。
        需要另建 Engine（2h 网格、另一种边界、另一种精度、更紧容差），每项都要额外编译和求解。
        """
        base = self.energy_and_forces(system)
        e0, f0 = float(base["energy"]), np.asarray(base["forces"], float)
        m = np.asarray(system.atom_mask)
        rmax_nm = self._rmax / NM_TO_ANGSTROM

        def diff(o, method):
            df = (np.asarray(o["forces"], float) - f0)[m]
            return {"kind": "estimate", "method": method, "dE": float(o["energy"]) - e0,
                    "dF_rms": float(np.sqrt((df ** 2).mean())), "dF_max": float(np.abs(df).max()),
                    "grad_valid": bool(o["grad_valid"])}

        out = {"energy": e0, "grad_valid": bool(base["grad_valid"]), "combined": None,
               "note": "各分项是独立的估计，不合成（总稿 §16.4）"}
        if "residual" in components:
            s = SolveConfig(**{**self.solver.__dict__, "tol": self.solver.tol / 100})
            e = Engine(self.model, self.grid, rmax_nm, s, self.reference_boundary, self.dtype)
            out["residual"] = diff(e.energy_and_forces(system), f"同一网格以 tol/100 = {s.tol:g} 重解")
        if "grid_noise" in components:
            r = self.eggbox_report(system, n_offsets=n_offsets)
            out["grid_noise"] = {"kind": "estimate", "method": f"{n_offsets} 个亚格点刚体平移（eggbox_report）",
                                 "dE": r["E_std"], "dF_rms": r["F_noise_rms"], "dF_max": r["F_noise_max"],
                                 "grad_valid": r["all_valid"]}
        if "grid_2h" in components:
            n = tuple((k - 1) // 2 + 1 for k in self.grid.shape)
            g2 = Grid(self.grid.origin_nm, n, 2 * self.grid.spacing_nm)
            e = Engine(self.model, g2, rmax_nm, self.solver, self.reference_boundary, self.dtype)
            out["grid_2h"] = diff(e.energy_and_forces(system),
                                  f"同一盒子 2h = {2 * self.grid.spacing_nm:g} nm 网格 {n} 重算（2h 的误差，通常大于 h 的）")
        if "boundary" in components:
            alt = "mdh" if self.model.boundary == "sdh" else "sdh"
            mm = replace(self.model, boundary=alt)
            e = Engine(mm, self.grid, rmax_nm, self.solver, self.reference_boundary, self.dtype)
            out["boundary"] = diff(e.energy_and_forces(system),
                                   f"边界 {self.model.boundary} → {alt}（边界模型敏感度，不是相对无穷远盒的误差）")
        if "precision" in components:
            alt = jnp.float32 if np.dtype(self.dtype) == np.float64 else jnp.float64
            # fp32 达不到 1e-10 量级的容差（会停滞）：换到 fp32 时容差取 max(tol, 1e-5)，同 Fast32 实测口径
            tol = max(self.solver.tol, 1e-5) if alt == jnp.float32 else self.solver.tol
            s = SolveConfig(**{**self.solver.__dict__, "tol": tol})
            e = Engine(self.model, self.grid, rmax_nm, s, self.reference_boundary, alt)
            s2 = System(jnp.asarray(system.positions, alt), jnp.asarray(system.charges, alt),
                        jnp.asarray(system.radii, alt), system.atom_mask)
            out["precision"] = diff(e.energy_and_forces(s2),
                                    f"{np.dtype(self.dtype).name} → {np.dtype(alt).name}（tol {tol:g}；含该 tol 的求解误差）")
        out["smoothing_bias"] = {"kind": "not_computed",
                                 "method": "需要多档 w 与很细的网格；实测：Born ε_in=1 时偏差约与 w 成正比"
                                           "（experiments/2026-12-05_jaxpbsa3_m05/README.md），"
                                           "w 改变时能量变化见 experiments/2026-12-05_jaxpbsa3_eggbox/README.md"}
        out["adjoint_residual"] = {"kind": "not_computed",
                                   "method": "包络力不需要伴随求解；HVP 的切线残差用 hvp_report"}
        out["low_rank"] = {"kind": "not_computed", "method": "Engine 不使用低秩近似"}
        return out

    def energy_grad_report(self, system: System) -> dict:
        """``jax.grad(engine.energy)``（伴随路径）的伴随求解诊断（总稿 §7.3 adjoint residual）。

        两态各显式解一次 K λ = F(u*)（同算符、同预条件、同 tol），报告状态码、相对残差、迭代数；
        ``adjoint_correction``（kJ/mol/nm）= 伴随项对坐标梯度的贡献，应等于（隐式梯度 − 包络梯度）。
        包络力（``energy_and_forces``）不经过伴随求解，不受它影响。
        """
        from ..autodiff.implicit import energy_adjoint_report
        c, q, r = self._internal(system)
        out, corr = {}, 0.0
        for name, L, sign in (("solvent", self._ls, 1.0), ("ref", self._lr, -1.0)):
            rep = energy_adjoint_report(L, lambda x: L.fields(x, q, r), c, self.solver)
            out[f"adjoint_status_{name}"] = rep["status"]
            out[f"adjoint_relres_{name}"] = rep["relative_residual"]
            out[f"adjoint_iterations_{name}"] = rep["iterations"]
            out[f"adjoint_rhs_norm_{name}"] = rep["rhs_norm"]
            corr = corr + sign * rep["grad_correction"]
        out["adjoint_correction"] = self._PT(system, corr * KT_TO_KCAL * _F)
        out["adjoint_valid"] = bool((out["adjoint_status_solvent"] == 0) & (out["adjoint_status_ref"] == 0))
        return out

    def forces(self, system: System):
        return self.energy_and_forces(system)["forces"]

    def hvp(self, system: System, tangent_positions_nm):
        """坐标 Hessian–向量积（kJ/mol/nm²）。``tangent_positions_nm`` 可带前导批维（多方向）。"""
        self._require("hvp")
        if self._hvp is None:
            self._hvp = make_hvp(self.model, self._g, self._rmax, self.solver, self.reference_boundary)
        c, q, r = self._internal(system)
        t = self._P(system, jnp.asarray(tangent_positions_nm, self.dtype))
        tq = jnp.zeros(t.shape[:-1], self.dtype)
        hc = self._hvp(c, q, r, t * NM_TO_ANGSTROM, tq, tq)[0]
        return self._PT(system, hc * NM_TO_ANGSTROM * KCAL_TO_KJ)

    def hvp_report(self, system: System, tangent_positions_nm) -> dict:
        """HVP 加切线方程残差诊断（总稿 §7.3）：hvp（kJ/mol/nm²）、两态切线相对残差、前向有效标志。"""
        self._require("hvp")
        if self._hvp_diag is None:
            self._hvp_diag = make_hvp(self.model, self._g, self._rmax, self.solver, self.reference_boundary,
                                      diagnostics=True)
        c, q, r = self._internal(system)
        t = self._P(system, jnp.asarray(tangent_positions_nm, self.dtype))
        tq = jnp.zeros(t.shape[:-1], self.dtype)
        hc, _, _, d = self._hvp_diag(c, q, r, t * NM_TO_ANGSTROM, tq, tq)
        return {"hvp": self._PT(system, hc * NM_TO_ANGSTROM * KCAL_TO_KJ), **d}
