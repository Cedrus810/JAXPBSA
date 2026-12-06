"""JAXPBSA 3.0 极化（总稿 §8.2–8.3；M11）：电荷平衡（QEq）、诱导偶极、二者及与线性 PB 的联合。单位 Å、e、kcal/mol。"""
from .functional import PolModel, PolParams, external_field, functional, kernel, pack, unpack
from .implicit import implicit_solve, make_energy, make_energy_force
from .pb_coupling import make_qeq_pb
from .periodic import PeriodicQEq
from .solvers import PolResult, solve, solve_dense

__all__ = ["PeriodicQEq", "PolModel", "PolParams", "PolResult", "external_field", "functional", "implicit_solve", "kernel",
           "make_energy", "make_energy_force", "make_qeq_pb", "pack", "solve", "solve_dense", "unpack"]
