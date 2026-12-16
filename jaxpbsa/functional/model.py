"""3.0 M03：静态模型描述（细化稿 §3、§4；D3）。

``PBModel`` 只含编译期静态配置（可哈希），坐标、电荷、半径是动态输入。
P0 只收 APBS 样条表面 ``srfm spl2/spl4``（D3：默认 spl4）与样条电荷 ``chgm spl2/spl4``；
binary/fraction/gaussian 仍在 2.0 路径里，不进 3.0 模型（gaussian 在 3σR 截断处数值跳变）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..constants import debye_kappa2
from ..pb.nonlinear import NPB_U_CLIP
from ..pb.nonlinear_ions import ion_terms

#: 各组件对坐标的光滑阶（细化稿 §3 表）；None = C^∞
_SMOOTH = {"spl2": 1, "spl4": 3}


@dataclass(frozen=True)
class LinearSalt:
    ionic_strength_M: float


@dataclass(frozen=True)
class Ions:
    """一般离子组成（非线性 PB，APBS npbe）。charges 单位 e，conc 单位 M。"""
    charges: tuple
    conc_M: tuple

    def ionic_strength_M(self) -> float:
        q, c = np.asarray(self.charges, float), np.asarray(self.conc_M, float)
        return 0.5 * float(np.sum(c * q * q))

    def terms(self):
        return ion_terms(self.charges, self.conc_M)


@dataclass(frozen=True)
class PBModel:
    eps_in: float = 1.0
    eps_out: float = 78.54
    chgm: str = "spl4"
    srfm: str = "spl4"
    swin: float = 0.3
    electrolyte: object = None          # None | LinearSalt | Ions
    ion_radius: float = 2.0
    boundary: str = "zero"              # zero | dh_netcharge | mdh | sdh | coulomb (ε_in 中库仑和, 参考态用) | periodic | neumann
    exp_continuation: float = NPB_U_CLIP  # 非线性离子项的一阶延拓阈值 U（模型标识的一部分）
    background: str = "auto"            # 无盐带电体系的中和约定：auto（周期 → uniform，Neumann → none；用户 2026-12-16 采纳）| uniform | none
    temperature_K: float = 298.15       # 2026-12-16 第一阶段任务 7：κ²(T)、源项与度量中的 l_B(T)、NPB 的 Boltzmann 项

    def __post_init__(self):
        if self.chgm not in _SMOOTH or self.srfm not in _SMOOTH:
            raise ValueError(f"P0 只支持 chgm/srfm ∈ spl2/spl4，得到 {self.chgm!r}/{self.srfm!r}")
        if not self.swin > 0:
            raise ValueError(f"srfm {self.srfm} 需要 swin > 0，得到 {self.swin!r}")
        if not self.temperature_K > 0:
            raise ValueError(f"temperature_K 必须 > 0，得到 {self.temperature_K!r}")
        if self.background not in ("auto", "uniform", "none"):
            raise ValueError(f"background 必须是 auto、uniform 或 none，得到 {self.background!r}")
        if self.boundary not in ("zero", "dh_netcharge", "mdh", "sdh", "coulomb", "periodic", "neumann"):
            raise ValueError(f"不支持的 boundary: {self.boundary!r}")
        if not (self.electrolyte is None or isinstance(self.electrolyte, (LinearSalt, Ions))):
            raise ValueError("electrolyte 必须是 None、LinearSalt 或 Ions")
        if isinstance(self.electrolyte, Ions) and self.exp_continuation != NPB_U_CLIP:
            # 2.0 的 _bexp 把 U 固定为 NPB_U_CLIP；别的 U 需要新实现，不假装支持
            raise ValueError(f"exp_continuation 目前只实现 U = {NPB_U_CLIP}")

    @property
    def nonlinear(self) -> bool:
        return isinstance(self.electrolyte, Ions)

    def ionic_strength_M(self) -> float:
        if self.electrolyte is None:
            return 0.0
        if isinstance(self.electrolyte, LinearSalt):
            return float(self.electrolyte.ionic_strength_M)
        return self.electrolyte.ionic_strength_M()

    def kappa2_phys(self) -> float:
        i = self.ionic_strength_M()
        return float(debye_kappa2(i, self.eps_out, self.temperature_K)) if i > 0 else 0.0

    def reference(self, boundary: str = "zero") -> "PBModel":
        """参考态：同一电荷映射与表面窗口，ε_out = ε_in、无电解质（均匀介电, 面介电恒为 ε_in）。"""
        from dataclasses import replace
        return replace(self, eps_out=self.eps_in, electrolyte=None, boundary=boundary)

    def default_reference_boundary(self) -> str:
        """参考态边界的默认值：zero → zero；周期 / Neumann → 同一边界；其余（盒外场模型）→ coulomb。"""
        if self.boundary in ("periodic", "neumann"):
            return self.boundary
        return "zero" if self.boundary == "zero" else "coulomb"

    def check_reference_boundary(self, reference_boundary: str) -> None:
        """周期 / Neumann 的参考态必须同边界（无壳层算符族）；有限盒 Dirichlet 族的参考态为 zero 或 coulomb。"""
        if self.boundary in ("periodic", "neumann"):
            if reference_boundary != self.boundary:
                raise ValueError(f"{self.boundary} 模型的参考态边界必须也是 {self.boundary!r}，得到 {reference_boundary!r}")
        elif reference_boundary not in ("zero", "coulomb"):
            raise ValueError(f'reference_boundary 必须是 "zero" 或 "coulomb"，得到 {reference_boundary!r}')

    def smoothness_order(self) -> int:
        """能量对坐标的光滑阶 = 各组件最小值（细化稿 §3）。非线性离子项 G 为 C²。"""
        orders = [_SMOOTH[self.chgm], _SMOOTH[self.srfm]]
        if self.nonlinear:
            orders.append(2)
        return min(orders)

    def capabilities(self) -> dict:
        """模型光滑性允许的导数（与是否已实现无关；engine 层再与已实现功能取交集）。"""
        k = self.smoothness_order()
        return {"energy": True, "forces": k >= 1, "parameter_grad": k >= 1, "hvp": k >= 2,
                "model_id": self.model_id()}

    @property
    def effective_background(self) -> str:
        """解析后的中和约定（只对周期 / Neumann 的无盐奇异态起作用）：auto 时周期取 uniform（Ewald 约定），
        Neumann 取 none（严格相容检查；带电体系须显式 background="uniform"）。第二阶段 T0.5，2026-12-16。"""
        if self.background != "auto":
            return self.background
        return "uniform" if self.boundary == "periodic" else "none"

    def model_id(self) -> str:
        e = self.electrolyte
        el = ("none" if e is None else f"lpb(I={e.ionic_strength_M}M)" if isinstance(e, LinearSalt)
              else f"npb(q={tuple(e.charges)},c={tuple(e.conc_M)},expcont={self.exp_continuation})")
        return (f"pb[eps={self.eps_in}/{self.eps_out},chgm={self.chgm},srfm={self.srfm},"
                f"swin={self.swin},ions={el},irad={self.ion_radius},bc={self.boundary}"
                + (f",bg={self.effective_background}" if self.boundary in ("periodic", "neumann") else "")
                + ("" if self.temperature_K == 298.15 else f",T={self.temperature_K}") + "]")
