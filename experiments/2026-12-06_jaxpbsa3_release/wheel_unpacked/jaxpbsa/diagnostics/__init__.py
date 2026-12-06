"""3.0 诊断与独立参考（总稿 §14 的 diagnostics/）。"""
from .radial import energy as smoothed_sphere_energy, kirkwood

__all__ = ["kirkwood", "smoothed_sphere_energy"]
