"""coulomb_sum 对点坐标的切线（custom_jvp 里的 ṗ 项）对原写法 jvp：偶极体系壳层点，fp64。→ probe_points_tangent.json"""
import json
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from test_v3_coulomb_fast import L, _rel, _setup  # noqa: E402

from jaxpbsa.functional.coulomb_fast import coulomb_sum  # noqa: E402

lr, c, q, r = _setup()
pts = lr.shell_xyz
v = jnp.asarray(np.random.default_rng(4).standard_normal(pts.shape))
tn = jax.jvp(lambda p: coulomb_sum(p, c, q), (pts,), (v,))[1]
to = jax.jvp(lambda p: L._blocked_atom_sum(p, c, q, r, 0.0), (pts,), (v,))[1]
cv = jnp.asarray(np.random.default_rng(5).standard_normal(c.shape))
tn2 = jax.jvp(lambda p, x: coulomb_sum(p, x, q), (pts, c), (v, cv))[1]
to2 = jax.jvp(lambda p, x: L._blocked_atom_sum(p, x, q, r, 0.0), (pts, c), (v, cv))[1]
out = {"points_tangent_rel": _rel(tn, to), "points_and_coords_tangent_rel": _rel(tn2, to2)}
print(out)
(Path(__file__).parent / "probe_points_tangent.json").write_text(json.dumps(out, indent=1))
