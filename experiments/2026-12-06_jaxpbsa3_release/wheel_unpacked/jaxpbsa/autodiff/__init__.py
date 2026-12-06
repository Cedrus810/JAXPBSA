"""JAXPBSA 3.0 隐式微分与 HVP（细化稿 §5–§6）。"""
from .envelope import make_energy, make_energy_force, make_param_grad
from .hvp import make_hvp
from .implicit import implicit_solve, make_implicit_energy

__all__ = ["implicit_solve", "make_energy", "make_energy_force", "make_hvp", "make_implicit_energy", "make_param_grad"]
