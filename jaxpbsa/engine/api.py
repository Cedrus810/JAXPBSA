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
from ..autodiff.implicit import implicit_solve, observable_adjoint_report
from ..constants import KT_TO_KCAL, NM_TO_ANGSTROM
from ..functional.lower import lower
from ..functional.model import Ions, LinearSalt, PBModel
from ..pb.grid import GridSpec
from ..pb.single_state import SolveConfig
from .result import (BREAKDOWN, CONSTRAINT_FAILURE, INVALID_MODEL, NONFINITE, STAGE_ADJOINT, STAGE_COARSE, STAGE_FINE,
                     STAGE_FORWARD_REFERENCE, STAGE_FORWARD_SOLVENT, STAGE_INPUT, STAGE_OUTPUT, finite_inputs, first_failure, outputs_finite)
from .system import System
from .units import KCAL_TO_KJ, OUTPUT_UNITS

_F = KCAL_TO_KJ * NM_TO_ANGSTROM          # kcal/mol/Å → kJ/mol/nm
_H = KCAL_TO_KJ * NM_TO_ANGSTROM ** 2     # kcal/mol/Å² → kJ/mol/nm²


@dataclass(frozen=True)
class Grid:
    origin_nm: tuple
    shape: tuple
    spacing_nm: float

    @classmethod
    def around(cls, positions_nm, spacing_nm: float, padding_nm: float, cubic: bool = False) -> "Grid":
        """包住坐标（可带批维）的网格：每轴包围盒半长 + padding（同 ``pb.grid.make_grid``；第二阶段 2.3）。"""
        from ..pb.grid import make_grid
        c = np.asarray(positions_nm, float).reshape(-1, 3) * NM_TO_ANGSTROM
        g = make_grid(c[None], float(spacing_nm) * NM_TO_ANGSTROM, padding=float(padding_nm) * NM_TO_ANGSTROM,
                      cubic=cubic)
        return cls(tuple(float(x) / NM_TO_ANGSTROM for x in g.origin), tuple(int(n) for n in g.shape),
                   float(g.h) / NM_TO_ANGSTROM)

    def spec(self) -> GridSpec:
        return GridSpec(tuple(float(x) * NM_TO_ANGSTROM for x in self.origin_nm),
                        tuple(int(n) for n in self.shape), float(self.spacing_nm) * NM_TO_ANGSTROM)


def pb_model(eps_in: float = 1.0, eps_out: float = 78.54, *, chgm: str = "spl4", srfm: str = "spl4",
             swin_nm: float = 0.03, salt_molar: float | None = None, ions: tuple | None = None,
             ion_radius_nm: float = 0.2, boundary: str = "sdh", background: str = "auto",
             temperature_K: float = 298.15) -> PBModel:
    """公开单位的模型工厂。``salt_molar`` → 线性 PB；``ions=((z, c_M), ...)`` → 非线性 PB。
    ``boundary``：sdh / mdh / dh_netcharge / coulomb / zero（有限盒 Dirichlet）或 periodic / neumann（无壳层）；
    ``background``：无盐带电体系的中和约定（auto：周期 → uniform、Neumann → none | uniform 均匀中和背景 | none）；``temperature_K``（2026-12-16 第一阶段）。"""
    if salt_molar is not None and ions is not None:
        raise ValueError("salt_molar 与 ions 只能给一个")
    el = None
    if salt_molar:
        el = LinearSalt(float(salt_molar))
    elif ions is not None:
        el = Ions(tuple(float(z) for z, _ in ions), tuple(float(c) for _, c in ions))
    return PBModel(eps_in=eps_in, eps_out=eps_out, chgm=chgm, srfm=srfm,
                   swin=swin_nm * NM_TO_ANGSTROM, electrolyte=el,
                   ion_radius=ion_radius_nm * NM_TO_ANGSTROM, boundary=boundary, background=background,
                   temperature_K=float(temperature_K))


def _failure(in_ok, status_solvent, status_ref, out_ok):
    """第一个失败的 (状态码, 阶段)：输入 → 溶剂态求解 → 参考态求解 → 输出（2026-12-16 第一阶段任务 2）。
    INPUT 排在前面：非有限输入时 envelope 已把两态状态改成 NONFINITE（with_input_check），按输入阶段报告。"""
    return first_failure([(STAGE_INPUT, jnp.where(in_ok, 0, NONFINITE)),
                          (STAGE_FORWARD_SOLVENT, status_solvent),
                          (STAGE_FORWARD_REFERENCE, status_ref),
                          (STAGE_OUTPUT, jnp.where(out_ok, 0, NONFINITE))])


_HARD_FAILURES = (NONFINITE, BREAKDOWN, INVALID_MODEL, CONSTRAINT_FAILURE)


def _hard_failure(status):
    """解在数学上无定义的状态（MAX_ITER / STAGNATED 等仍给近似解，不算；2026-12-16 第二阶段 T0.1）。"""
    return jnp.isin(status, jnp.asarray(_HARD_FAILURES, jnp.int32))


def _param_outputs_ok(o, model: PBModel):
    """参数梯度输出的有限性：按模型选择有定义的键（无盐时 dE/d盐、dE/dT 按设计为 NaN；第二阶段 T0.3）。"""
    keys = ["energy_kcal_mol", "dE_deps_in", "dE_deps_out", "dE_dswin", "dE_dion_radius"]
    if isinstance(model.electrolyte, LinearSalt):
        keys += ["dE_dionic_strength_M", "dE_dtemperature"]
    arrs = [o[k] for k in keys]
    if isinstance(model.electrolyte, Ions) and o.get("dE_dion_conc_M") is not None:
        arrs.append(o["dE_dion_conc_M"])
    return outputs_finite(*arrs)


class Engine:
    """两态（溶剂 / 均匀 ε_in 参考）PB 反应场能量、力与 HVP。"""

    def __init__(self, model: PBModel, grid: Grid, max_radius_nm: float,
                 solver: SolveConfig | None = None, reference_boundary: str | None = None,
                 dtype=jnp.float64):
        # 配置只读（第二阶段 T1.1）：lowered 对象与 jit 缓存都由它们构建，改配置用 ``replace`` 得到新 Engine
        self._model = model
        self._grid = grid
        self._rb_arg = reference_boundary
        self._g = grid.spec()
        self._rmax = float(max_radius_nm) * NM_TO_ANGSTROM
        # 默认开 MG 预条件（同 2.0 帧求解器）。2.0 的 SolveConfig 默认 use_mg=False（Jacobi），3.0 起初沿用，
        # 2026-12-05 剖析发现 S4 复合物两次求解占 92%：2080 Ti 上 energy+forces 603 → 103 ms
        # （experiments/2026-12-05_jaxpbsa3_gpu/README.md）。
        self._solver = solver or SolveConfig(tol=1e-8, max_iter=20000, use_mg=True)
        self._reference_boundary = (reference_boundary if reference_boundary is not None
                                    else model.default_reference_boundary())
        self._dtype = dtype
        self._ls = lower(model, self._g, self._rmax)
        self._lr = lower(model.reference(self.reference_boundary), self._g, self._rmax)
        self._ef = make_energy_force(model, self._g, self._rmax, self.solver, self.reference_boundary)
        self._hvp = None
        self._hvp_diag = None
        self._batch = None
        self._pg = None
        self._focus_cache = {}
        self._subs = {}
        self._sa_cache = {}

    # ---- 配置（只读）与替换 -------------------------------------------------------------------
    model = property(lambda self: self._model)
    grid = property(lambda self: self._grid)
    solver = property(lambda self: self._solver)
    reference_boundary = property(lambda self: self._reference_boundary)
    dtype = property(lambda self: self._dtype)
    max_radius_nm = property(lambda self: self._rmax / NM_TO_ANGSTROM)

    def replace(self, **changes) -> "Engine":
        """返回改了配置的新 Engine（model、grid、max_radius_nm、solver、reference_boundary、dtype）；
        所有 lowered 对象与 jit 缓存重新构建，原 Engine 不变（第二阶段 T1.1，2026-12-16）。"""
        kw = {"model": self._model, "grid": self._grid, "max_radius_nm": self.max_radius_nm, "solver": self._solver,
              "reference_boundary": self._rb_arg, "dtype": self._dtype}
        unknown = set(changes) - set(kw)
        if unknown:
            raise TypeError(f"Engine.replace 不认识的参数：{sorted(unknown)}")
        kw.update(changes)
        return Engine(**kw)

    def units(self, method: str) -> dict:
        """公开方法输出键 → 单位（``jaxpbsa.engine.units.OUTPUT_UNITS``；第二阶段 T1.2）。"""
        if not callable(getattr(self, method, None)):
            raise AttributeError(f"Engine 没有公开方法 {method!r}")
        return dict(OUTPUT_UNITS)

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
                "batched": adm["forces"], "periodic": self.model.boundary == "periodic", "distributed": False,
                "precision": self.precision(),
                "energy_definition": "U = ΔJ* − ΔW_out (two-state reaction field, kJ/mol)",
                "model_id": adm["model_id"], "reference_boundary": self.reference_boundary,
                # 第二阶段 T1.5：边界约定与后续公开接口的实现标志（实现后改 True）
                "boundary": self.model.boundary, "background": self.model.effective_background,
                "temperature_K": self.model.temperature_K,
                "focus": self._focus_supported(), "binding": adm["forces"], "pbsa": adm["forces"], "finite_size": self._fs_supported(),
                "response": not self.model.nonlinear, "charge_optimization": adm["forces"], "parameter_fit": False,
                "openmm": True}

    def _fs_supported(self) -> bool:
        from ..functional.finite_size import fs1_applicable
        return fs1_applicable(self.model, self.grid.shape)[0]

    def _focus_supported(self) -> bool:
        m = self.model
        return (m.electrolyte is None or isinstance(m.electrolyte, LinearSalt)) and m.chgm == "spl4" \
            and m.srfm == "spl4" and m.temperature_K == 298.15 and self.reference_boundary in ("zero", "coulomb") \
            and m.boundary not in ("periodic", "neumann")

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

    def _energy_parts(self, system: System):
        c, q, r = self._internal(system)
        ls, lr = self._ls, self._lr
        fs, fr = ls.fields(c, q, r), lr.fields(c, q, r)
        rs = implicit_solve(ls, fs, self.solver)
        rr = implicit_solve(lr, fr, self.solver)
        dj = ls.energy(rs.u, fs) - lr.energy(rr.u, fr)
        dw = ls.exterior_energy(c, q, r) - lr.exterior_energy(c, q, r)
        e = (dj - dw) * KT_TO_KCAL * KCAL_TO_KJ
        bad = _hard_failure(rs.status) | _hard_failure(rr.status)
        # 乘法式置 NaN：值与梯度都成 NaN（where 式会让梯度变成 0，优化器看不到失败）
        return e * jnp.where(bad, jnp.nan, 1.0), rs.status, rr.status, finite_inputs(c, q, r)

    def energy(self, system: System):
        """U（kJ/mol），可直接 ``jax.grad``（经隐式解，伴随路径）。任一态硬失败（NONFINITE、BREAKDOWN、
        INVALID_MODEL、CONSTRAINT_FAILURE）时值与梯度为 NaN；MAX_ITER 等仍返回近似值，状态见 ``energy_report``
        （2026-12-16 第二阶段 T0.1：此前参考态 CONSTRAINT_FAILURE 时仍返回有限能量）。"""
        return self._energy_parts(system)[0]

    def energy_report(self, system: System) -> dict:
        """``energy`` 的值与两态状态、``valid``（输入有限 ∧ 两态收敛 ∧ 输出有限）、第一个失败的状态码与阶段。"""
        e, ss, sr, in_ok = self._energy_parts(system)
        out_ok = outputs_finite(e)
        st, stage = _failure(in_ok, ss, sr, out_ok)
        return {"energy": e, "status": (ss, sr), "valid": in_ok & (ss == 0) & (sr == 0) & out_ok,
                "failure_status": st, "failure_stage": stage}

    def energy_and_forces(self, system: System) -> dict:
        """包络路径（每次 2 次求解）：能量 kJ/mol、力 kJ/mol/nm（padding 原子为 0）、dE/dq kJ/mol/e。
        ``grad_valid`` = 输入有限 ∧ 两态求解收敛 ∧ 输出有限；``failure_status``/``failure_stage`` 给出第一个失败。"""
        self._require("forces")
        c, q, r = self._internal(system)
        o = self._ef(c, q, r)
        energy = o["energy_kcal_mol"] * KCAL_TO_KJ
        forces = self._PT(system, o["force_kcal_mol_A"] * _F)
        dq = jnp.where(system.atom_mask, o["dE_dq"] * KCAL_TO_KJ, 0.0)
        dr = jnp.where(system.atom_mask, o["dE_dradii"] * _F, 0.0)
        out_ok = outputs_finite(energy, forces, dq, dr)
        st, stage = _failure(finite_inputs(c, q, r), o["status_solvent"], o["status_ref"], out_ok)
        return {"energy": energy, "forces": forces, "dE_dcharges": dq, "dE_dradii": dr,
                "grad_valid": o["grad_valid"] & out_ok, "valid": o["grad_valid"] & out_ok, "output_finite": out_ok,
                "failure_status": st, "failure_stage": stage,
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
        out_ok = _param_outputs_ok(o, self.model)
        st, stage = _failure(finite_inputs(c, q, r), o["status_solvent"], o["status_ref"], out_ok)
        return {"output_finite": out_ok, "failure_status": st, "failure_stage": stage,
                "energy": o["energy_kcal_mol"] * KCAL_TO_KJ, "dE_deps_in": o["dE_deps_in"] * KCAL_TO_KJ,
                "dE_deps_out": o["dE_deps_out"] * KCAL_TO_KJ,
                "dE_dsalt_molar": o["dE_dionic_strength_M"] * KCAL_TO_KJ,
                "dE_dtemperature": o["dE_dtemperature"] * KCAL_TO_KJ,
                "dE_dswin_nm": o["dE_dswin"] * _F, "dE_dion_radius_nm": o["dE_dion_radius"] * _F,
                "dE_dion_conc_molar": None if o["dE_dion_conc_M"] is None else o["dE_dion_conc_M"] * KCAL_TO_KJ,
                "grad_valid": o["grad_valid"] & out_ok, "valid": o["grad_valid"] & out_ok,
                "status": (o["status_solvent"], o["status_ref"])}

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
        out, corr, fwd = {}, 0.0, []
        for name, L, sign in (("solvent", self._ls, 1.0), ("ref", self._lr, -1.0)):
            rep = energy_adjoint_report(L, lambda x: L.fields(x, q, r), c, self.solver)
            out[f"adjoint_status_{name}"] = rep["status"]
            out[f"adjoint_relres_{name}"] = rep["relative_residual"]
            out[f"adjoint_iterations_{name}"] = rep["iterations"]
            out[f"adjoint_rhs_norm_{name}"] = rep["rhs_norm"]
            out[f"forward_status_{name}"] = rep["forward_status"]
            fwd.append(int(rep["forward_status"]))
            corr = corr + sign * rep["grad_correction"]
        out["adjoint_correction"] = self._PT(system, corr * KT_TO_KCAL * _F)
        out_ok = outputs_finite(out["adjoint_correction"])
        out["adjoint_valid"] = bool((out["adjoint_status_solvent"] == 0) & (out["adjoint_status_ref"] == 0)
                                    & all(fs_ == 0 for fs_ in fwd) & out_ok)
        st, stage = first_failure([(STAGE_INPUT, jnp.where(finite_inputs(c, q, r), 0, NONFINITE)),
                                   (STAGE_FORWARD_SOLVENT, out["forward_status_solvent"]),
                                   (STAGE_FORWARD_REFERENCE, out["forward_status_ref"]),
                                   (STAGE_ADJOINT, out["adjoint_status_solvent"]),
                                   (STAGE_ADJOINT, out["adjoint_status_ref"]),
                                   (STAGE_OUTPUT, jnp.where(out_ok, 0, NONFINITE))])
        out.update(valid=out["adjoint_valid"], failure_status=st, failure_stage=stage)
        return out

    def observable_grad(self, system: System, obs_fn) -> dict:
        """任意观测量 obs(u_solvent [nx,ny,nz] kT/e, positions Å) 的值、对坐标梯度（obs 单位 / nm）与伴随状态
        （总稿 §7.3；2026-12-16 第一阶段任务 4）。``grad_valid`` = 前向与伴随都收敛 ∧ 输出有限。"""
        c, q, r = self._internal(system)
        rep = observable_adjoint_report(self._ls, lambda xx: self._ls.fields(xx, q, r), obs_fn, c, self.solver)
        g = self._PT(system, rep["grad"] * NM_TO_ANGSTROM)
        out_ok = outputs_finite(rep["value"], g)
        in_ok = finite_inputs(c, q, r)
        ok = (rep["status"] == 0) & (rep["forward_status"] == 0) & out_ok & in_ok
        st, stage = first_failure([(STAGE_INPUT, jnp.where(in_ok, 0, NONFINITE)),
                                   (STAGE_FORWARD_SOLVENT, rep["forward_status"]), (STAGE_ADJOINT, rep["status"]),
                                   (STAGE_OUTPUT, jnp.where(out_ok, 0, NONFINITE))])
        return {"value": rep["value"], "grad_positions": g, "adjoint_status": rep["status"],
                "adjoint_relative_residual": rep["relative_residual"], "adjoint_iterations": rep["iterations"],
                "forward_status": rep["forward_status"], "grad_valid": ok, "valid": ok,
                "failure_status": st, "failure_stage": stage}

    def observable_value_implicit(self, system: System, obs_fn):
        """同一观测量，经 ``implicit_solve``（可 ``jax.grad``；作 ``observable_grad`` 的对照）。"""
        c, q, r = self._internal(system)
        u = implicit_solve(self._ls, self._ls.fields(c, q, r), self.solver).u
        return obs_fn(u, c)

    FOCUS_ENERGY_DEFINITION = ("focus: per state ½h_f³Σρ_f,in·u_f + ½h_c³Σρ_c,out·u_c (B-spline adjoint, atoms "
                               "partitioned by fine-box interior), ΔE = E_solvent − E_reference, kJ/mol; "
                               "differs from U = ΔJ* − ΔW_out by O(h) on one grid")

    def focus(self, system: System, fine_grid: Grid, *, cutoff_nm: float | None = None, block: int = 32) -> dict:
        """两层网格 focusing 的能量与力（第二阶段 2.2；实现 ``functional/focus.make_focus_energy``）。

        粗层 = 本 Engine 的网格，细层 = ``fine_grid``（nm）。能量定义与主 Engine 不同（``energy_definition``）：
        分区 ½ρᵀφ，单网格时与 U = ΔJ* − ΔW_out 差 O(h)，二者不可混用。细层构图原子 = 与细盒距离 ≤ cutoff 的真实原子，
        cutoff 缺省 r_max + 离子半径 + w + 2h_f（同 experiments/2026-12-08_focus_p1/s4_focus.py）。
        原子跨越细盒内点边界时能量不连续（只报告 ``n_inside``，不拦）。力经 jax.grad（隐式微分）。"""
        if not self._focus_supported():
            raise ValueError("focus 只支持线性 PB / 无盐、spl4 电荷与表面、298.15 K、参考态 zero/coulomb、"
                             f"Dirichlet 族边界：{self.model.model_id()}，reference={self.reference_boundary}")
        from ..functional.focus import atoms_near_box, make_focus_energy
        c, q, r = self._internal(system)
        fine = fine_grid.spec()
        cut = (self._rmax + self.model.ion_radius + self.model.swin + 2 * fine.h if cutoff_nm is None
               else float(cutoff_nm) * NM_TO_ANGSTROM)
        real = np.nonzero(np.asarray(system.atom_mask))[0]
        near = atoms_near_box(np.asarray(c)[real], fine, cut)
        idx = tuple(int(i) for i in real[near])
        key = (fine.origin, fine.shape, fine.h, idx, int(block))
        if key not in self._focus_cache:
            fn = make_focus_energy(self.model, self._g, fine, self._rmax, self.solver, np.asarray(idx, np.int64),
                                   self.reference_boundary, block=block, with_info=True)
            self._focus_cache[key] = jax.jit(jax.value_and_grad(fn, has_aux=True))
        (de, info), g = self._focus_cache[key](c, q, r)
        energy = de * KCAL_TO_KJ
        forces = self._PT(system, -g * _F)
        st = {k: info[k]["status"] for k in ("coarse_solvent", "fine_solvent", "coarse_ref", "fine_ref")}
        out_ok = outputs_finite(energy, forces)
        in_ok = finite_inputs(c, q, r)
        fst, stage = first_failure([(STAGE_INPUT, jnp.where(in_ok, 0, NONFINITE)),
                                    (STAGE_COARSE, st["coarse_solvent"]), (STAGE_FINE, st["fine_solvent"]),
                                    (STAGE_COARSE, st["coarse_ref"]), (STAGE_FINE, st["fine_ref"]),
                                    (STAGE_OUTPUT, jnp.where(out_ok, 0, NONFINITE))])
        valid = in_ok & out_ok & (fst == 0)
        return {"energy": energy, "forces": forces, "energy_definition": self.FOCUS_ENERGY_DEFINITION,
                "n_inside": info["n_inside"], "n_fine_atoms": len(idx),
                **{f"status_{k}": v for k, v in st.items()},
                **{f"relres_{k}": info[k]["relres"] for k in st}, **{f"iterations_{k}": info[k]["iters"] for k in st},
                "valid": valid, "grad_valid": valid, "failure_status": fst, "failure_stage": stage}

    def _sub_engine(self, grid: Grid) -> "Engine":
        """同模型、同求解设置、另一网格的 Engine（缓存；三态结合能用）。"""
        if grid == self.grid:
            return self
        if grid not in self._subs:
            self._subs[grid] = self.replace(grid=grid)
        return self._subs[grid]

    def binding_energy(self, system: System, receptor, ligand, *, grid_policy: str = "shared_cr",
                       ligand_grid: Grid | None = None, receptor_grid: Grid | None = None) -> dict:
        """结合静电能 ΔG_elec = ΔE_Coul(ε_in, R–L) + ΔU_RF（U_C − U_R − U_L），kJ/mol；力 kJ/mol/nm、dE/dq、dE/dr
        对复合物全部原子（第二阶段 2.3，``engine/binding.py``）。``system`` 为复合物，receptor / ligand 为原子下标。
        ``grid_policy``：shared_cr（C、R 用本网格，L 用 ligand_grid；论文 / run_bd.py 写法）| shared_all | independent。"""
        self._require("binding")
        from .binding import binding_energy
        return binding_energy(self, system, receptor, ligand, grid_policy, ligand_grid, receptor_grid)

    def binding_placement_report(self, system: System, receptor, ligand, offsets_nm, **kw) -> dict:
        """整体刚体平移各偏移（nm，[K, 3]）后的结合静电能、均值与标准差（网格放置敏感度；Table 8 复核的结论）。"""
        self._require("binding")
        from .binding import placement_report
        return placement_report(self, system, receptor, ligand, offsets_nm, **kw)

    def pbsa(self, system: System, *, gamma_kj_mol_nm2: float | None = None, beta_kj_mol: float | None = None,
             sa_w_nm: float = 0.01, n_points: int = 960, probe_nm: float | None = None) -> dict:
        """PBSA 能量 E = U_PB + γ·A_smooth + β（kJ/mol）与力（kJ/mol/nm），第二阶段 2.4。

        U_PB = ``energy_and_forces``；A_smooth = ``sa.smooth.smooth_sasa``（半径 = system.radii + 探针）。
        缺省 γ = 0.005 kcal/mol/Å²（= 2.092 kJ/mol/nm²）、β = 0（``jaxpbsa.sa`` 的 Amber INP=1 默认，
        论文须写明所用档位），探针 0.14 nm，平滑宽度 w = 0.01 nm（CLN025 实测对硬 SASA −4%，
        experiments/2026-12-12_cln025_pbsa/README.md）。"""
        self._require("pbsa")
        from ..constants import PROBE_RADIUS
        from ..sa import BETA_INP1, GAMMA_INP1
        from ..sa.smooth import smooth_sasa
        g = GAMMA_INP1 * KCAL_TO_KJ * NM_TO_ANGSTROM ** 2 if gamma_kj_mol_nm2 is None else float(gamma_kj_mol_nm2)
        b = BETA_INP1 * KCAL_TO_KJ if beta_kj_mol is None else float(beta_kj_mol)
        probe = PROBE_RADIUS if probe_nm is None else float(probe_nm) * NM_TO_ANGSTROM
        key = (n_points, float(sa_w_nm), probe)
        if key not in self._sa_cache:
            w = float(sa_w_nm) * NM_TO_ANGSTROM
            self._sa_cache[key] = jax.jit(jax.value_and_grad(
                lambda x, r, m: smooth_sasa(x, r, probe, n_points, w, atom_mask=m)))
        pb = self.energy_and_forces(system)
        x = jnp.asarray(system.positions, self.dtype) * NM_TO_ANGSTROM
        r = jnp.asarray(system.radii, self.dtype) * NM_TO_ANGSTROM
        a, ga = self._sa_cache[key](x, r, system.atom_mask)
        area_nm2 = a / NM_TO_ANGSTROM ** 2
        e_sa = g * area_nm2 + b
        f_sa = jnp.where(system.atom_mask[:, None], -g * ga / NM_TO_ANGSTROM, 0.0)   # dA/dx Å²/Å → nm²/nm 为 ÷10
        out_ok = outputs_finite(e_sa, f_sa)
        valid = pb["valid"] & out_ok
        st = jnp.where((pb["failure_status"] == 0) & ~out_ok, NONFINITE, pb["failure_status"])
        stage = jnp.where((pb["failure_status"] == 0) & ~out_ok, STAGE_OUTPUT, pb["failure_stage"])
        return {"energy": pb["energy"] + e_sa, "forces": pb["forces"] + f_sa, "energy_pb": pb["energy"],
                "forces_pb": pb["forces"], "energy_sa": e_sa, "forces_sa": f_sa, "area_nm2": area_nm2,
                "gamma_kj_mol_nm2": g, "beta_kj_mol": b, "valid": valid, "grad_valid": valid,
                "failure_status": st, "failure_stage": stage, "status": pb["status"]}

    def finite_size_report(self, system: System, method: str = "cubic_madelung") -> dict:
        """周期带电体系的有限尺寸修正报告（第二阶段 2.5，``functional/finite_size.py``）。原始周期能量不变，
        另给修正与修正后能量（kJ/mol）、对电荷与盒长的导数。只实现 FS1（立方盒、无盐、均匀中和背景）；
        其他组合抛 ValueError。修正只去掉 O(1/L) 领先项，溶质空腔的 O(1/L³) 项保留。"""
        from ..constants import COULOMB_K
        from ..functional.finite_size import cubic_madelung_correction, fs1_applicable
        if method != "cubic_madelung":
            raise ValueError(f"只实现 method='cubic_madelung'（FS1），得到 {method!r}")
        ok, why = fs1_applicable(self.model, self.grid.shape)
        if not ok:
            raise ValueError(why + f"：{self.model.model_id()}，网格 {self.grid.shape}")
        rep = self.energy_report(system)
        L = jnp.asarray(float(self.grid.spacing_nm) * int(self.grid.shape[0]), self.dtype)
        Q = jnp.sum(jnp.where(system.atom_mask, jnp.asarray(system.charges, self.dtype), 0.0))
        ke = COULOMB_K * KCAL_TO_KJ / NM_TO_ANGSTROM
        f = lambda QQ, LL: cubic_madelung_correction(QQ, LL, self.model.eps_in, self.model.eps_out, ke)  # noqa: E731
        corr, (dQ, dL) = jax.value_and_grad(f, argnums=(0, 1))(Q, L)
        return {"raw_energy": rep["energy"], "correction": corr, "corrected_energy": rep["energy"] + corr,
                "dcorrection_dcharges": jnp.where(system.atom_mask, dQ, 0.0), "dcorrection_dbox": dL,
                "box_nm": L, "net_charge": Q, "applicable": True, "method": method,
                "valid": rep["valid"], "failure_status": rep["failure_status"], "failure_stage": rep["failure_stage"]}

    def response(self, system: System):
        """原子空间反应场响应 K（线性 PB，几何固定；``EngineResponse``：apply / energy / dense，kJ/mol/e²）。
        非线性 PB 不是二次型，抛 ValueError（工作点处的响应用 ``hvp``）。第二阶段 2.6。"""
        if self.model.nonlinear:
            raise ValueError("response 只用于线性模型；非线性 PB 用 hvp")
        from ..response.operator import ResponseOperator
        from .design import EngineResponse
        c, q, r = self._internal(system)
        return EngineResponse(ResponseOperator(self.model, self._g, self._rmax, c, r, self.solver,
                                               self.reference_boundary))

    def charge_objective(self, system: System, receptor, ligand, *, mu_kj_mol_e2: float, offsets_nm=None,
                         groups=None, **bind_kw):
        """配体电荷设计目标 F(θ) 与 θ₀（``engine/design.py``）；返回 (f, θ₀)，f(θ) -> (值 kJ/mol, ∂F/∂θ)。"""
        from .design import charge_objective
        f, th0, _ = charge_objective(self, system, receptor, ligand, mu_kj_mol_e2=mu_kj_mol_e2, offsets_nm=offsets_nm,
                                     groups=groups, **bind_kw)
        return f, th0

    def optimize_charges(self, system: System, receptor, ligand, *, mu_kj_mol_e2: float, offsets_nm=None,
                         eval_offsets_nm=None, groups=None, max_iter: int = 50, tol: float = 1e-8, **bind_kw) -> dict:
        """配体电荷优化（L-BFGS-B，按组保持净电荷）：多放置平均目标（offsets_nm），可在留出放置（eval_offsets_nm）
        上评价优化前后的结合静电能。``bind_kw`` 传给 ``binding_energy``（grid_policy、ligand_grid…）。第二阶段 2.6。"""
        self._require("charge_optimization")
        from .design import optimize_charges
        return optimize_charges(self, system, receptor, ligand, mu_kj_mol_e2=mu_kj_mol_e2, offsets_nm=offsets_nm,
                                eval_offsets_nm=eval_offsets_nm, groups=groups, max_iter=max_iter, tol=tol, **bind_kw)

    def cv_function(self, system: System, atom_indices, *, quantity: str = "energy", recenter: bool = True, **cv_kw):
        """MD 集体变量 s(pos_nm [N_total,3])：返回 vg(pos) -> (s kJ/mol, ∂s/∂pos kJ/mol/nm, ok)（``md/openmm.py``）。
        ``system`` 只含 CV 原子（电荷、半径），``atom_indices`` 为它们在全体系中的下标。第二阶段 2.7。"""
        from ..md.openmm import make_cv
        return make_cv(self, system, atom_indices, quantity, recenter, **cv_kw)[1]

    def as_openmm_force(self, system: System, atom_indices, *, quantity: str = "energy", expression: str | None = None,
                        global_parameters: dict | None = None, guard_policy: str = "hold", max_force=None, **cv_kw):
        """OpenMM Force（PythonForce 后端；给 expression 时为 CustomCVForce，CV 名 s）。失败步按 guard_policy
        （hold / zero / raise）处理，计数见 ``jaxpbsa.md.openmm.guard_of(force)``。molink 后端用 ``export_for_molink``。"""
        self._require("openmm")
        from ..md.openmm import as_openmm_force
        return as_openmm_force(self, system, atom_indices, quantity=quantity, expression=expression,
                               global_parameters=global_parameters, guard_policy=guard_policy, max_force=max_force,
                               **cv_kw)

    def export_for_molink(self, system: System, atom_indices, out_dir, *, n_total: int, lam: float = 0.0,
                          s_offset: float = 0.0, quantity: str = "energy", **cv_kw):
        """写 molink 适配器配置（config.json + system.npz），返回 config 路径；导出与编译命令见
        ``jaxpbsa/md/molink_adapter.py``。molink 为可选依赖。"""
        from ..md.molink_adapter import export_config
        return export_config(self, system, atom_indices, out_dir, n_total=n_total, lam=lam, s_offset=s_offset,
                             quantity=quantity, **cv_kw)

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
        hv = self._PT(system, hc * NM_TO_ANGSTROM * KCAL_TO_KJ)
        out_ok = outputs_finite(hv)
        st, stage = _failure(finite_inputs(c, q, r), d["status_solvent"], d["status_ref"], out_ok)
        return {"hvp": hv, **d, "output_finite": out_ok, "grad_valid": d["forward_valid"] & out_ok,
                "valid": d["forward_valid"] & out_ok, "failure_status": st, "failure_stage": stage}
