"""3.0 整体收口 C4：粒子静电（M10）与极化（M11）的公开封装（总稿 §13.2；D1：nm、e、kJ/mol）。

只做单位换算与封装，内部实现（Å、e、kcal/mol）不变。padding 槽位（``atom_mask=False``）电荷为 0；
重合位点的对相互作用在内部不计，所以 padding 坐标可以任意。
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ..constants import COULOMB_K, NM_TO_ANGSTROM
from ..particle import PME, Exclusions, cell_gradient, coulomb_open, ewald_reference
from ..polarization import PolModel, PolParams, make_energy_force, solve
from .system import System
from .units import KCAL_TO_KJ

_A = NM_TO_ANGSTROM
_F = KCAL_TO_KJ * NM_TO_ANGSTROM  # kcal/mol/Å → kJ/mol/nm


class ParticleEngine:
    """点电荷静电：``method="pme"``（周期）、``"ewald_reference"``（周期，稠密，小体系）、``"open"``（开放边界）。

    PME 参数：``mesh``（FFT 形状，静态）、``alpha_per_nm``、``cutoff_nm``、``order``、``capacity``；
    ``eps``（均匀介电）、``surface_eps``（None = tin-foil）。晶胞 ``cell_nm`` 是 3×3 行向量矩阵。
    """

    def __init__(self, method="pme", *, mesh=None, alpha_per_nm=None, cutoff_nm=None, order=6, capacity=0,
                 eps=1.0, surface_eps=None, n_images=3, k_max=10):
        if method not in ("pme", "ewald_reference", "open"):
            raise ValueError(f"method 只能是 pme/ewald_reference/open，得到 {method!r}")
        if method != "open" and alpha_per_nm is None:
            raise ValueError("周期方法要给 alpha_per_nm")
        if method == "pme" and (mesh is None or cutoff_nm is None):
            raise ValueError("pme 要给 mesh 与 cutoff_nm")
        self.method, self.eps, self.surface_eps = method, eps, surface_eps
        self.alpha = None if alpha_per_nm is None else float(alpha_per_nm) / _A
        self.n_images, self.k_max = n_images, k_max
        self._pme = (PME(tuple(mesh), self.alpha, float(cutoff_nm) * _A, order, capacity, eps, surface_eps)
                     if method == "pme" else None)

    def capabilities(self) -> dict:
        periodic = self.method != "open"
        return {"energy": True, "forces": True, "parameter_grad": True, "jvp": True, "vjp": True,
                "hvp": False, "batched": False, "periodic": periodic, "cell_gradient": periodic,
                "distributed": False,
                "notes": "PME 实空间截断处能量有跳变（界见 cutoff_jump_bound）；邻居表容量溢出只报告"}

    def _terms(self, c, q, box, ex):
        if self.method == "open":
            e = coulomb_open(c, q, ex, self.eps)
            return {"energy": e}
        if self.method == "ewald_reference":
            return ewald_reference(c, q, box, self.alpha, self.n_images, self.k_max, ex, self.eps, self.surface_eps)
        return self._pme.energy(c, q, box, ex)

    def _internal(self, system: System, cell_nm):
        c, q, _ = system.internal()
        box = None if cell_nm is None else jnp.asarray(cell_nm, c.dtype) * _A
        return c, q, box

    def energy(self, system: System, cell_nm=None, exclusions: Exclusions | None = None):
        """kJ/mol，可 jax.grad（对坐标、电荷、晶胞）。"""
        c, q, box = self._internal(system, cell_nm)
        return self._terms(c, q, box, exclusions)["energy"] * KCAL_TO_KJ

    def energy_and_forces(self, system: System, cell_nm=None, exclusions: Exclusions | None = None) -> dict:
        c, q, box = self._internal(system, cell_nm)
        (e, terms), g = jax.value_and_grad(lambda x: (lambda t: (t["energy"], t))(self._terms(x, q, box, exclusions)),
                                           has_aux=True)(c)
        out = {"energy": e * KCAL_TO_KJ, "forces": jnp.where(system.atom_mask[:, None], -g * _F, 0.0),
               "terms_kJ_mol": {k: v * KCAL_TO_KJ for k, v in terms.items()
                                if k in ("real", "recip", "self", "background", "surface", "exclusion")}}
        for k in ("overflow", "n_pairs", "cutoff_ok"):
            if k in terms:
                out[k] = terms[k]
        if "cutoff_jump_bound" in terms:
            out["cutoff_jump_bound_kJ_mol"] = terms["cutoff_jump_bound"] * KCAL_TO_KJ
        return out

    def cell_gradient(self, system: System, cell_nm, exclusions: Exclusions | None = None) -> dict:
        """∂E/∂cell（kJ/mol/nm，分数坐标固定 / 笛卡尔坐标固定）与应变导数 ∂E/∂ε（kJ/mol）。"""
        if self.method == "open":
            raise ValueError("开放边界没有晶胞")
        c, q, box = self._internal(system, cell_nm)
        g = cell_gradient(lambda x, b: self._terms(x, q, b, exclusions)["energy"], c, box)
        return {"dE_dcell_frac": g["dE_dbox_frac"] * _F, "dE_dcell_cart": g["dE_dbox_cart"] * _F,
                "strain_derivative": g["strain_derivative"] * KCAL_TO_KJ}


class PolarizationEngine:
    """QEq + 诱导偶极（M11）的公开封装。

    参数单位：chi、v_ext kJ/mol/e；eta kJ/mol/e²；sigma nm；alpha nm³；e_ext kJ/mol/(e·nm)
    （能量项 −μ·E，μ 单位 e·nm）。输出：q（e）、mu（e·nm）、energy（kJ/mol）、forces（kJ/mol/nm）、
    lambda（组化学势 = dE/dQ，kJ/mol/e）。
    """

    def __init__(self, model: PolModel, tol=1e-10, max_iter=1000):
        self.model = model
        self._ef = make_energy_force(model, tol, max_iter)
        self.tol, self.max_iter = tol, max_iter

    def capabilities(self) -> dict:
        return {"energy": True, "forces": True, "parameter_grad": True, "jvp": True, "vjp": True, "hvp": True,
                "batched": False, "periodic": False, "distributed": False,
                "notes": "hvp 经 polarization.make_energy（隐式解）的 jax.jvp(jax.grad)；不稳定时 status=UNSTABLE"}

    @staticmethod
    def params(n, *, chi=None, eta=None, sigma_nm=None, alpha_nm3=None, v_ext=None, e_ext=None, pair_scale=None,
               dtype=jnp.float64) -> PolParams:
        """公开单位 → 内部 PolParams（Å、kcal/mol）。"""
        def cv(x, f):
            return None if x is None else jnp.asarray(x, dtype) * f
        return PolParams.create(n, chi=cv(chi, 1 / KCAL_TO_KJ), eta=cv(eta, 1 / KCAL_TO_KJ),
                                sigma=cv(sigma_nm, _A), alpha=cv(alpha_nm3, _A ** 3),
                                v_ext=cv(v_ext, 1 / KCAL_TO_KJ), e_ext=cv(e_ext, 1 / (KCAL_TO_KJ * _A * COULOMB_K)),
                                pair_scale=pair_scale, dtype=dtype)

    def energy_and_forces(self, positions_nm, params: PolParams, group_charges=None) -> dict:
        c = jnp.asarray(positions_nm) * _A
        n = c.shape[0]
        Q = (jnp.zeros(self.model.n_groups(n), c.dtype) if group_charges is None
             else jnp.asarray(group_charges, c.dtype))
        o = self._ef(c, params, Q)
        return {"energy": o["energy"] * KCAL_TO_KJ, "forces": o["forces"] * _F, "q": o["q"],
                "mu": None if o["mu"] is None else o["mu"] / _A,
                "lambda": o["lambda"] * KCAL_TO_KJ, "status": o["status"], "iterations": o["iterations"],
                "relative_residual": o["relative_residual"], "grad_valid": o["grad_valid"]}
