"""ASCII OpenDX 标量场 (APBS `write ... dx`): 节点顺序 x 最慢、z 最快, 即 C 序 [nx,ny,nz]。

只支持轴对齐的 delta; gzip / dxbin 在后续批次加 (附录 §1 网格输入)。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DXGrid:
    data: np.ndarray
    origin: tuple
    delta: tuple


def read_dx(path) -> DXGrid:
    counts = origin = n_items = None
    deltas, vals = [], []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            t = s.split()
            if t[0] == "object" and "gridpositions" in t:
                counts = tuple(int(v) for v in t[-3:])
            elif t[0] == "origin":
                origin = tuple(float(v) for v in t[1:4])
            elif t[0] == "delta":
                deltas.append([float(v) for v in t[1:4]])
            elif t[0] == "object" and "array" in t:
                n_items = int(t[t.index("items") + 1])
                break
        else:
            raise ValueError(f"{path}: 没有找到 'object ... class array ... data follows'")
        for line in f:
            if line.lstrip().startswith(("attribute", "object", "component")):
                break
            vals.extend(line.split())
    if counts is None or origin is None or len(deltas) != 3:
        raise ValueError(f"{path}: 缺 gridpositions/origin/三行 delta")
    d = np.asarray(deltas)
    if np.any(d - np.diag(np.diag(d))):
        raise ValueError(f"{path}: 只支持轴对齐 delta, 得到 {deltas}")
    n = int(np.prod(counts))
    if n_items != n or len(vals) != n:
        raise ValueError(f"{path}: counts {counts} 需要 {n} 个值, items={n_items}, 实际 {len(vals)}")
    data = np.asarray(vals, dtype=np.float64).reshape(counts)
    return DXGrid(data, origin, tuple(float(v) for v in np.diag(d)))


def write_dx(path, data, origin, delta, comment: str = "") -> None:
    a = np.asarray(data, dtype=np.float64)
    nx, ny, nz = a.shape
    with open(path, "w") as f:
        if comment:
            f.write(f"# {comment}\n")
        f.write(f"object 1 class gridpositions counts {nx} {ny} {nz}\n")
        f.write("origin {:.10e} {:.10e} {:.10e}\n".format(*origin))
        f.write(f"delta {delta[0]:.10e} 0.000000e+00 0.000000e+00\n")
        f.write(f"delta 0.000000e+00 {delta[1]:.10e} 0.000000e+00\n")
        f.write(f"delta 0.000000e+00 0.000000e+00 {delta[2]:.10e}\n")
        f.write(f"object 2 class gridconnections counts {nx} {ny} {nz}\n")
        f.write(f"object 3 class array type double rank 0 items {a.size} data follows\n")
        flat = a.reshape(-1)
        for i in range(0, flat.size, 3):
            f.write(" ".join(f"{v:.10e}" for v in flat[i:i + 3]) + "\n")
        f.write('attribute "dep" string "positions"\n')
        f.write('object "regular positions regular connections" class field\n')
        f.write('component "positions" value 1\ncomponent "connections" value 2\n'
                'component "data" value 3\n')
