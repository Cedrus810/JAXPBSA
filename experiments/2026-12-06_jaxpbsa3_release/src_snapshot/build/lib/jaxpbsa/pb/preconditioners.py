"""Replaceable preconditioners for the matrix-free PB operator (Phase 4.3).

The existing Jacobi and geometric-MG paths are unchanged.  This module adds a
symmetric Chebyshev V-cycle and a constant-coefficient DST preconditioner.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .dst import constant_coefficient_solve
from .multigrid import _interior, prolong, restrict
from .operator import apply_operator


def estimate_lmax(apply_a, diag, mask, iterations: int = 10, safety: float = 1.1):
    """Power-iteration estimate of lambda_max(D^-1 A) in the D inner product."""
    if iterations < 1:
        raise ValueError("iterations must be positive")
    n = int(np.prod(diag.shape))
    v = mask.astype(diag.dtype) * (1.0 + 0.1 * jnp.sin(jnp.arange(n, dtype=diag.dtype) + 1.0).reshape(diag.shape))
    inv_diag = jnp.where(mask, 1.0 / jnp.where(diag > 0, diag, 1.0), 0.0)
    v = v / jnp.sqrt(jnp.sum(v * diag * v))

    def body(_, v):
        av = apply_a(v)
        w = inv_diag * av
        return w / jnp.sqrt(jnp.sum(w * diag * w))

    v = jax.lax.fori_loop(0, iterations, body, v)
    av = apply_a(v)
    lam = jnp.sum(v * av) / jnp.sum(v * diag * v)
    return safety * lam


def chebyshev_correction(apply_a, inv_diag, rhs, degree: int, lmax, lmin):
    """Symmetric Chebyshev semi-iteration for ``A e = rhs`` starting from zero."""
    if degree < 1:
        raise ValueError("degree must be positive")
    theta = 0.5 * (lmax + lmin)
    delta = 0.5 * (lmax - lmin)
    sigma = theta / delta
    rho_old = 1.0 / sigma
    d = inv_diag * rhs / theta
    e = d

    def body(k, state):
        e, d, rho_old = state
        rho = 1.0 / (2.0 * sigma - rho_old)
        r = rhs - apply_a(e)
        d = rho * rho_old * d + (2.0 * rho / delta) * inv_diag * r
        return e + d, d, rho

    e, _, _ = jax.lax.fori_loop(0, degree - 1, body, (e, d, rho_old))
    return e


def make_chebyshev_preconditioner(levels, degree: int = 4, alpha: float = 2.5,
                                  coarse_degree: int = 20, cycles: int = 1,
                                  dense_max_n: int = 1024):
    """Chebyshev-smoothed V-cycle as a symmetric CG preconditioner."""
    if degree < 1 or coarse_degree < 1 or cycles < 1:
        raise ValueError("degree/coarse_degree/cycles must be positive")
    if alpha <= 1.0:
        raise ValueError("alpha must be greater than one")
    bounds = []
    for lv in levels:
        apply_a = lambda u, lv=lv: apply_operator(
            u, lv["eps_x"], lv["eps_y"], lv["eps_z"], lv["kbar2"], lv["h"])
        lmax = estimate_lmax(apply_a, lv["diag"], lv["mask"])
        bounds.append((lmax, lmax / alpha))

    def smooth(level, u, b, steps):
        lv = levels[level]
        apply_a = lambda x: apply_operator(
            x, lv["eps_x"], lv["eps_y"], lv["eps_z"], lv["kbar2"], lv["h"])
        r = (b - apply_a(u)) * lv["mask"]
        e = chebyshev_correction(apply_a, lv["inv_diag"], r, steps, *bounds[level])
        return u + e

    dense = None

    def cycle(u, b, level=0):
        if dense is not None and level == dense[0]:
            e = jnp.matmul(_interior(b).reshape(-1), dense[1],
                           precision=jax.lax.Precision.HIGHEST)
            return jnp.pad(e.reshape(tuple(s - 2 for s in dense[2])), 1)
        lv = levels[level]
        if level == len(levels) - 1:
            return smooth(level, u, b, coarse_degree)
        u = smooth(level, u, b, degree)
        r = (b - apply_operator(u, lv["eps_x"], lv["eps_y"], lv["eps_z"],
                                lv["kbar2"], lv["h"])) * lv["mask"]
        rc = restrict(r)
        ec = cycle(jnp.zeros_like(rc), rc, level + 1)
        u = u + prolong(ec) * lv["mask"]
        return smooth(level, u, b, degree)

    for k in range(1, len(levels)):
        shp = tuple(levels[k]["kbar2"].shape[-3:])
        n = int(np.prod([s - 2 for s in shp]))
        if n <= dense_max_n:
            break
    else:
        k = None
    if k is not None:
        dt = levels[k]["kbar2"].dtype
        eye = jnp.eye(n, dtype=dt).reshape((n,) + tuple(s - 2 for s in shp))
        units = jnp.pad(eye, [(0, 0), (1, 1), (1, 1), (1, 1)])
        cols = jax.vmap(lambda e: cycle(jnp.zeros_like(e), e, k))(units)
        dense = (k, _interior(cols).reshape(n, n), shp)

    def precond(r):
        z = jnp.zeros_like(r)
        for _ in range(cycles):
            z = cycle(z, r)
            z = z * levels[0]["mask"]
        return z

    return precond


def make_dst_preconditioner(eps_x, eps_y, eps_z, kbar2, h: float):
    """Constant-coefficient Dirichlet preconditioner using DST-I.

    ``eps_bar`` is the harmonic mean over all face coefficients and ``kbar2_bar``
    is the interior mean of the mass coefficient.
    """
    faces = jnp.concatenate([eps_x.reshape(-1), eps_y.reshape(-1), eps_z.reshape(-1)])
    eps_bar = 1.0 / jnp.mean(1.0 / faces)
    kbar2_bar = jnp.mean(kbar2[1:-1, 1:-1, 1:-1])

    def precond(r):
        e = constant_coefficient_solve(r[1:-1, 1:-1, 1:-1], eps_bar, h, kbar2_bar)
        return jnp.pad(e, 1)

    return precond
