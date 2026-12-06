"""3.0 的 System PyTree（总稿 §5.3、§13；细化稿 §1 M01）。

动态数据（坐标、电荷、半径、掩码）是 PyTree leaves，可 jit/vmap/grad；网格等静态配置
不放在这里。公开单位 nm、e（D1）。``atom_mask=False`` 是 padding 槽位：``internal()``
把它的电荷和半径置零（半径 0 在 2.0 的 gaussian / srfm spline 表面里都表示不参与），
与物理上的零电荷原子（半径非零、参与表面）区分开。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp

from .units import angstrom_to_nm, nm_to_angstrom


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class System:
    positions: jnp.ndarray  # [N,3] nm
    charges: jnp.ndarray    # [N] e
    radii: jnp.ndarray      # [N] nm
    atom_mask: jnp.ndarray  # [N] bool, False = padding

    @classmethod
    def create(cls, positions, charges, radii, atom_mask=None) -> "System":
        positions = jnp.asarray(positions)
        charges = jnp.asarray(charges)
        radii = jnp.asarray(radii)
        n = positions.shape[-2]
        if positions.shape[-1] != 3 or charges.shape[-1] != n or radii.shape[-1] != n:
            raise ValueError(f"形状不一致: positions {positions.shape}, charges {charges.shape}, "
                             f"radii {radii.shape}")
        if atom_mask is None:
            atom_mask = jnp.ones(charges.shape, bool)
        atom_mask = jnp.asarray(atom_mask, bool)
        if atom_mask.shape != charges.shape:
            raise ValueError(f"atom_mask 形状 {atom_mask.shape} 与 charges {charges.shape} 不同")
        return cls(positions, charges, radii, atom_mask)

    @classmethod
    def from_angstrom(cls, positions_A, charges, radii_A, atom_mask=None) -> "System":
        return cls.create(angstrom_to_nm(jnp.asarray(positions_A)), charges,
                          angstrom_to_nm(jnp.asarray(radii_A)), atom_mask)

    def replace(self, **kw) -> "System":
        return replace(self, **kw)

    @property
    def n_atoms(self) -> int:
        return self.charges.shape[-1]

    def internal(self):
        """→ (coords Å, q e, radii Å)；padding 槽位电荷与半径为 0。"""
        m = self.atom_mask
        return (nm_to_angstrom(self.positions),
                jnp.where(m, self.charges, 0.0),
                jnp.where(m, nm_to_angstrom(self.radii), 0.0))
