"""APBS flat 参数文件 (`read parm flat`)，2.0 Phase 4.4 APOLAR E2。

照快照 src/generic/vparam.c: Vparam_readFlatFile (445-) / readFlatFileLine (691-)：空白分隔
`RES ATOM charge radius epsilon`（ε 单位 kJ/mol），`#` 起注释；按连续相同残基名分组；
Vparam_getResData / getAtomData 不分大小写，取第一个名字匹配的残基组里第一个匹配的原子。
"""
from __future__ import annotations

from typing import NamedTuple


class AtomParm(NamedTuple):
    charge: float
    radius: float
    epsilon: float


class VParam:
    def __init__(self, groups):
        self.groups = groups  # [(resName, [(atomName, AtomParm), ...]), ...]

    def get(self, res: str, atom: str) -> AtomParm | None:
        for rname, atoms in self.groups:
            if rname.lower() == res.lower():
                for aname, prm in atoms:
                    if aname.lower() == atom.lower():
                        return prm
                return None   # getResData 返回第一个同名残基组, 不再找后面的组
        return None


def read_vparam_flat(path) -> VParam:
    toks = []
    with open(path) as f:
        for line in f:
            toks.extend(line.split("#", 1)[0].split())
    if len(toks) % 5:
        raise ValueError(f"{path}: 记录应为 5 个字段一组 (RES ATOM charge radius epsilon)")
    groups = []
    for i in range(0, len(toks), 5):
        res, atom, q, r, e = toks[i:i + 5]
        prm = AtomParm(float(q), float(r), float(e))
        if groups and groups[-1][0].lower() == res.lower():
            groups[-1][1].append((atom, prm))
        else:
            groups.append((res, [(atom, prm)]))
    if not groups:
        raise ValueError(f"{path}: 没有参数记录")
    return VParam(groups)


def apply_vparam(mol, prm: VParam):
    """Valist_readPQR(params != NULL): 每个原子的 q、R、ε 由参数文件覆盖, 找不到即失败。
    返回 (新的 PQRAtoms, ε 数组)。"""
    import numpy as np
    qs, rs, es = [], [], []
    for i, (res, name) in enumerate(zip(mol.res_names, mol.atom_names)):
        a = prm.get(res, name)
        if a is None:
            raise ValueError(f"参数文件中找不到原子 {name} (残基 {res}, 第 {i + 1} 个原子) "
                             "(APBS: Couldn't find parameters)")
        qs.append(a.charge); rs.append(a.radius); es.append(a.epsilon)
    from dataclasses import replace
    new = replace(mol, charges=np.asarray(qs, np.float64), radii=np.asarray(rs, np.float64))
    return new, np.asarray(es, np.float64)
