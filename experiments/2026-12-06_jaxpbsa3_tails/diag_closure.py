"""盒外场能梯度计时：q 作参数 vs 闭包常量（profile_v3 写法），S4 复合物 fp32。"""
import json
import os
import sys
import time

import jax
import numpy as np

sys.path.insert(0, "/home/ruigengji/JAXPBSA/scripts")
from benchmark_v3 import _systems  # noqa: E402

from jaxpbsa.engine import Engine, System, pb_model  # noqa: E402
from jaxpbsa.pb.single_state import SolveConfig  # noqa: E402
import jax.numpy as jnp  # noqa: E402


def timed(fn, *a, n=5):
    jax.block_until_ready(fn(*a))
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*a))
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)) * 1e3


(sysm, grid), = _systems({"large"}).values()
dt = jnp.float32
eng = Engine(pb_model(1.0, 78.54, salt_molar=0.15, boundary="sdh"), grid, float(np.max(np.asarray(sysm.radii))),
             SolveConfig(tol=1e-5, use_mg=True), dtype=dt)
sysm = System.create(jnp.asarray(sysm.positions, dt), jnp.asarray(sysm.charges, dt), jnp.asarray(sysm.radii, dt))
c, q, r = eng._internal(sysm)
Lr = eng._lr
out = {
    "grad_c_closure_q": timed(jax.jit(jax.grad(lambda x: Lr.exterior_energy(x, q, r))), c),
    "grad_c_arg_q": timed(jax.jit(jax.grad(lambda x, qq: Lr.exterior_energy(x, qq, r))), c, q),
    "grad_cq_arg_q": timed(jax.jit(jax.grad(lambda x, qq: Lr.exterior_energy(x, qq, r), argnums=(0, 1))), c, q),
    "value_arg_q": timed(jax.jit(lambda x, qq: Lr.exterior_energy(x, qq, r)), c, q),
    "shell_grad_closure_q": timed(jax.jit(jax.grad(lambda x: jnp.sum(Lr.boundary(x, q, r)))), c),
    "shell_grad_arg_q": timed(jax.jit(jax.grad(lambda x, qq: jnp.sum(Lr.boundary(x, qq, r)))), c, q),
}
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "diag_closure_183.json"), "w"), indent=1)
