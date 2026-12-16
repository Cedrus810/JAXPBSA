"""molink ``jax_mlp`` 基本形式适配器：E = lam · (s(x) − s_offset)（第二阶段 2.7，2026-12-16）。

配置由 ``Engine.export_for_molink`` 写出（config.json + system.npz）；导出：
    PYTHONPATH=<molink 仓库>:<JAXPBSA> python -m molink.jaxmlp.export --model jaxpbsa.md.molink_adapter:load \\
        --model-config <out>/config.json --symbols <N_total 个元素> [--periodic] --out <out>/pbsa
之后在目标 GPU 机器上 jaxc 编译 .pjrt（与卡型、PJRT 插件版本绑定；见 experiments/2026-12-15_pbcv_speed/README.md）。
只用一个全局参数 lam：molink 基本形式 G ≥ 2 时 donate 下标错（molink/jaxmlp/export.py:284，未修）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def engine_from_config(cfg: dict):
    import jax.numpy as jnp
    from ..engine import Engine, Grid, System
    from ..functional.model import Ions, LinearSalt, PBModel
    from ..pb.single_state import SolveConfig
    m = dict(cfg["model"])
    el = m.pop("electrolyte")
    m["electrolyte"] = (None if el is None else LinearSalt(el["ionic_strength_M"]) if el["kind"] == "linear"
                        else Ions(tuple(el["charges"]), tuple(el["conc_M"])))
    model = PBModel(**m)
    g = cfg["grid"]
    eng = Engine(model, Grid(tuple(g["origin_nm"]), tuple(g["shape"]), g["spacing_nm"]), cfg["max_radius_nm"],
                 SolveConfig(**cfg["solver"]), cfg["reference_boundary"], getattr(jnp, cfg["dtype"]))
    d = np.load(Path(cfg["arrays"]))
    system = System.create(np.zeros((d["charges"].size, 3)), d["charges"], d["radii_nm"])
    return eng, system, d["atom_indices"]


class PBCVModel:
    name = "jaxpbsa_pb_cv"
    globals = ["lam"]

    def __init__(self, config, symbols):
        from .openmm import make_cv
        eng, system, idx = engine_from_config(config)
        if len(symbols) != int(config["n_total"]):
            raise ValueError(f"symbols {len(symbols)} != n_total {config['n_total']}")
        self.globals_default = [float(config.get("lam", 0.0))]
        self.s_offset = float(config.get("s_offset", 0.0))
        self._s, _ = make_cv(eng, system, idx, config.get("quantity", "energy"), **config.get("cv_kw", {}))

    def type_index(self, symbols):
        return list(range(len(symbols)))       # 导出工具要求的接口；参数不按元素取

    def energy(self, pos_nm, box, g):
        lam = g[0] if g is not None else 0.0
        return lam * (self._s(pos_nm)[0] - self.s_offset)


def load(config, symbols):
    return PBCVModel(config, symbols)


def export_config(eng, system, atom_indices, out_dir, *, n_total: int, lam: float = 0.0, s_offset: float = 0.0,
                  quantity: str = "energy", **cv_kw) -> Path:
    import dataclasses
    import json
    from ..functional.model import LinearSalt
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m = eng.model
    el = m.electrolyte
    eld = (None if el is None else {"kind": "linear", "ionic_strength_M": el.ionic_strength_M}
           if isinstance(el, LinearSalt) else {"kind": "ions", "charges": list(el.charges), "conc_M": list(el.conc_M)})
    md = {f.name: getattr(m, f.name) for f in dataclasses.fields(m)}
    md["electrolyte"] = eld
    arrays = out / "system.npz"
    np.savez(arrays, charges=np.asarray(system.charges, float), radii_nm=np.asarray(system.radii, float),
             atom_indices=np.asarray(atom_indices, np.int64))
    cfg = {"model": md, "grid": {"origin_nm": list(eng.grid.origin_nm), "shape": list(eng.grid.shape),
                                 "spacing_nm": eng.grid.spacing_nm},
           "max_radius_nm": eng.max_radius_nm, "solver": dataclasses.asdict(eng.solver),
           "reference_boundary": eng.reference_boundary, "dtype": np.dtype(eng.dtype).name,
           "arrays": str(arrays.resolve()), "n_total": int(n_total), "lam": float(lam), "s_offset": float(s_offset),
           "quantity": quantity, "cv_kw": cv_kw}
    p = out / "config.json"
    p.write_text(json.dumps(cfg, indent=1))
    return p
