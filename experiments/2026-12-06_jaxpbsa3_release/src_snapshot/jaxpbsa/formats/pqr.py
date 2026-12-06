"""空白分隔 PQR (APBS `READ mol pqr`): ATOM/HETATM serial name resName [chain] resSeq x y z q r。

坐标 Å、电荷 e、半径 Å; 原子顺序即文件顺序。末 5 列固定为 x y z q r, 链 ID 可省。
序号超过 5 位时 "HETATM99999" 会粘连, 这里按记录名拆开。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PQRAtoms:
    coords: np.ndarray
    charges: np.ndarray
    radii: np.ndarray
    atom_names: tuple
    res_names: tuple
    chain_ids: tuple
    res_seq: tuple


def read_pqr(path) -> PQRAtoms:
    xyz, qs, rs, names, resn, chains, resi = [], [], [], [], [], [], []
    with open(path) as f:
        for ln, line in enumerate(f, 1):
            t = line.split()
            head = t[0].upper() if t else ""
            # 记录名按首个 token 判, 不按固定列: 空白分隔 PQR 的 "ATOM 1 ..." 前 6 列是 "ATOM 1"
            rec = "HETATM" if head.startswith("HETATM") else "ATOM" if head.startswith("ATOM") else None
            if rec is None:
                continue
            if head != rec:  # 粘连: "HETATM99999"
                t = [rec, t[0][len(rec):]] + t[1:]
            if len(t) not in (10, 11):
                raise ValueError(f"{path}:{ln}: PQR 记录应有 10 或 11 个字段, 得到 {len(t)}: "
                                 f"{line.rstrip()}")
            try:
                x, y, z, q, r = (float(v) for v in t[-5:])
            except ValueError:
                raise ValueError(f"{path}:{ln}: 末 5 列不是数字: {line.rstrip()}") from None
            if r < 0:
                raise ValueError(f"{path}:{ln}: 半径为负 {r}")
            xyz.append((x, y, z)); qs.append(q); rs.append(r)
            names.append(t[2]); resn.append(t[3])
            chains.append(t[4] if len(t) == 11 else "")
            resi.append(t[-6])
    if not xyz:
        raise ValueError(f"{path}: 没有 ATOM/HETATM 记录")
    return PQRAtoms(np.asarray(xyz, np.float64), np.asarray(qs, np.float64),
                    np.asarray(rs, np.float64), tuple(names), tuple(resn), tuple(chains),
                    tuple(resi))


def write_pqr(path, coords, charges, radii, atom_names=None, res_names=None) -> None:
    """字段间一律留空格 (负数不会与前一列粘连); 不写链 ID; 精度 1e-6。"""
    c = np.asarray(coords, np.float64)
    n = c.shape[0]
    names = atom_names or ["X"] * n
    res = res_names or ["MOL"] * n
    with open(path, "w") as f:
        for i in range(n):
            f.write(f"ATOM {i + 1} {names[i]} {res[i]} 1 {c[i, 0]:.6f} {c[i, 1]:.6f} "
                    f"{c[i, 2]:.6f} {float(charges[i]):.6f} {float(radii[i]):.6f}\n")
        f.write("END\n")
