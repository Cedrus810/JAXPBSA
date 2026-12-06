"""JAXPBSA 3.0 engine 层（细化稿 D4；公开 API 见 api.py 与 docs/JAXPBSA_3_0_USAGE.md）。

``Engine``/``Grid``/``pb_model`` 延迟导入：``functional.lower`` 依赖 ``engine.result``，
而 ``api`` 依赖 ``functional``/``autodiff``，直接导入会循环。
"""
from . import result, units
from .result import SolveResult
from .system import System

__all__ = ["Engine", "Grid", "ParticleEngine", "PolarizationEngine", "pb_model", "System", "SolveResult",
           "result", "units"]


def __getattr__(name):
    if name in ("Engine", "Grid", "pb_model"):
        from . import api
        return getattr(api, name)
    if name in ("ParticleEngine", "PolarizationEngine"):
        from . import particle
        return getattr(particle, name)
    raise AttributeError(name)
