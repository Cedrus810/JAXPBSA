"""制造解: 检查内点与 Dirichlet 壳层的耦合 (设计稿 §实施顺序 阶段 1)。

(a) 离散制造解: b := A u*, 壳层 := u*。PCG 必须解回 u*, 误差只来自停止容差。
    覆盖变系数、1:80 介电跳变和 κ̄² > 0, Jacobi 与 MG 两种预条件。
(b) 连续制造解: 常系数下离散误差 O(h²), 加密一倍误差约降为 1/4。
"""
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.operator import apply_operator
from jaxpbsa.pb.single_state import PBProblem, SolveConfig, solve_state

F64 = jnp.float64


def _grid(n, h):
    return GridSpec(origin=(0.0, 0.0, 0.0), shape=(n, n, n), h=h)


@pytest.mark.parametrize("use_mg", [False, True])
def test_discrete_manufactured_solution_high_contrast(use_mg):
    n, h = 33, 0.5
    g = _grid(n, h)
    x = np.arange(n) * h
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    u_star = jnp.asarray(np.sin(0.4 * X) * np.cos(0.3 * Y) + 0.05 * Z, F64)
    inside = (X - 8) ** 2 + (Y - 8) ** 2 + (Z - 8) ** 2 < 25.0  # 半径 5 Å 的 ε=1 球, 外面 80
    eps = np.where(inside, 1.0, 80.0)
    hm = lambda a, b: 2 * a * b / (a + b)
    ex = jnp.asarray(hm(eps[:-1], eps[1:]), F64)
    ey = jnp.asarray(hm(eps[:, :-1], eps[:, 1:]), F64)
    ez = jnp.asarray(hm(eps[:, :, :-1], eps[:, :, 1:]), F64)
    k2 = jnp.asarray(np.where(inside, 0.0, 80.0 * 0.0162), F64)  # 0.15 M 的 ε·κ²
    b = apply_operator(u_star, ex, ey, ez, k2, h)
    sol = solve_state(PBProblem(b, ex, ey, ez, k2, u_star), g,
                      SolveConfig(tol=1e-11, max_iter=20000, use_mg=use_mg))
    assert bool(sol.converged)
    err = float(jnp.max(jnp.abs(sol.u - u_star)) / jnp.max(jnp.abs(u_star)))
    # 依据: tol=1e-11, 介电跳变 1:80 时 cond 约 80×(4n²/π²) ≈ 3.5e4 → 解误差 ≲ 4e-7; 取 1e-5
    assert err < 1e-5, err


def test_continuous_manufactured_solution_is_second_order():
    L, eps, k2 = 8.0, 2.0, 0.3
    a, bb, c = np.pi / L, 2 * np.pi / L, np.pi / L

    def exact(X, Y, Z):
        return np.sin(a * X) * np.sin(bb * Y) * np.sin(c * Z) + 0.1 * X + 0.05 * Y * Z

    def rhs(X, Y, Z):  # −εΔu + k2·u, 线性项的拉普拉斯为 0
        s = np.sin(a * X) * np.sin(bb * Y) * np.sin(c * Z)
        return eps * (a * a + bb * bb + c * c) * s + k2 * exact(X, Y, Z)

    errs = []
    for n in (17, 33, 65):
        h = L / (n - 1)
        x = np.arange(n) * h
        X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
        full = lambda s: jnp.full(s, eps, F64)
        prob = PBProblem(jnp.asarray(rhs(X, Y, Z), F64), full((n - 1, n, n)),
                         full((n, n - 1, n)), full((n, n, n - 1)),
                         jnp.full((n, n, n), k2, F64), jnp.asarray(exact(X, Y, Z), F64))
        sol = solve_state(prob, _grid(n, h), SolveConfig(tol=1e-12, max_iter=20000))
        assert bool(sol.converged)
        errs.append(float(jnp.max(jnp.abs(sol.u - exact(X, Y, Z)))))
    r1, r2 = errs[0] / errs[1], errs[1] / errs[2]
    print(f"\nmanufactured max-err {errs}, ratios {r1:.2f} {r2:.2f}")
    # 依据: 七点格式二阶, 渐近比值 4; 粗网格未进入渐近区, 允许 [3.3, 4.7]
    assert 3.3 < r1 < 4.7 and 3.3 < r2 < 4.7, (errs, r1, r2)
