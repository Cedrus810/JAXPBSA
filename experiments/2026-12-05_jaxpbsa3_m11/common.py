"""M11 探针与测试共用的小体系生成（三位点水样分子团簇）。"""
import numpy as np

# 位点参数（演示用的量级，不是拟合的力场）：χ kcal/mol/e，η kcal/mol/e²，σ Å，α Å³
O_PAR = dict(chi=200.0, eta=600.0, sigma=0.8, alpha=0.84)
H_PAR = dict(chi=110.0, eta=550.0, sigma=0.6, alpha=0.50)


def water(rng):
    th = np.deg2rad(104.52)
    m = np.array([[0, 0, 0], [0.9572, 0, 0], [0.9572 * np.cos(th), 0.9572 * np.sin(th), 0]])
    a = rng.normal(size=(3, 3))
    qm, _ = np.linalg.qr(a)
    return m @ qm.T


def cluster(n_mol, seed=0, radius=None, min_oo=2.8):
    rng = np.random.default_rng(seed)
    radius = radius if radius is not None else 1.6 * n_mol ** (1 / 3) + 1.0
    centers = []
    while len(centers) < n_mol:
        c = rng.uniform(-radius, radius, 3)
        if np.linalg.norm(c) < radius and all(np.linalg.norm(c - x) > min_oo for x in centers):
            centers.append(c)
    coords = np.concatenate([water(rng) + c for c in centers])
    kind = np.tile([0, 1, 1], n_mol)
    groups = tuple(np.repeat(np.arange(n_mol), 3).tolist())
    par = {k: np.where(kind == 0, O_PAR[k], H_PAR[k]) for k in O_PAR}
    return coords, groups, par
