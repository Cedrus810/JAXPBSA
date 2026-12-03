# JAXPBSA 2.0 Phase 3 Task 3.2：APBS 兼容 `srfm mol` 面介电与离子可及图 细化计划

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans。Steps 用 `- [ ]` 跟踪。

2026-12-02 · 上级计划 `docs/superpowers/plans/2026-12-01-jaxpbsa-2-0.md` Phase 3 表 3.2 · Spec：`docs/JAXPBSA_2_0_DESIGN.md` §APBS 兼容范围“介电与离子图”、`docs/JAXPBSA_2_0_APBS_FEATURES.md` §3 `srfm mol`

**Goal:** 在 APBS 输入路径上，`srfm mol` 生成与 APBS 3.4.1 相同的三套面介电图和离子可及图；固定离散场下，这套图解出的电势满足已定容差（剥离源项常数比后，场最大差/峰值 ≤ 1e-5，APBS 势相对残差 ≤ 1e-5）。

**Architecture:** 新模块 `jaxpbsa/apbs/surface_mol.py`，主机端 numpy fp64，逐步复现 APBS 算法。它只给 APBS 输入路径和对拍脚本使用。`pb/surface.py` 的 binary SES、MM/PBSA 默认路径都不动。

## 必读

上级计划的“必读”，加上本文件。APBS 源码（已摘出，在 `experiments/2026-12-01_jaxpbsa2_apbs_src/apbs-1fcfba717d00ec2af6691d27b1ba4168ae60c9b0/src/`）：
- `mg/vpmg.c:4448-4627` `fillcoCoefMolDielNoSmooth`、`:4328-4436` `fillcoCoefMolIon`、`:6628-` `markSphere`
- `generic/vacc.c:969-1024` `VaccSurf_refSphere`、`:891-968` `Vacc_atomSurf`、`:78-148` `ivdwAccExclusCache`、`:192-207` 参考球点数
- `generic/vpbe.c:450-457`：clist 半径 = max(srad, 最大离子半径) + `MAX_SPLINE_WINDOW`(0.5)

## APBS 算法（从源码整理）

**面介电**（三套面网格，原点分别为 x/y/z 方向偏 h/2，数组都是 nx×ny×nz）：
1. 全部设为 `sdie`。
2. 对每个满足 `r > VSMALL` 且严格在网格盒内（`xmin < x < xmax`，各轴）的原子：面点到原子心距离² ≤ (r + srad)² 的，设为 `pdie`。
3. 若 `srad > VSMALL`：对每个原子的可及 SAS 点，面点到该点距离² ≤ srad² 的，设回 `sdie`。这一步遍历全部原子，没有盒内条件。

**SAS 点**：
- 参考球 `VaccSurf_refSphere(n)`：`ntheta = VRINT(sqrt(π·n/4))`，`nphimax = 2·ntheta`。对 `itheta ∈ [0, ntheta)`，`θ = π·itheta/ntheta`，`nphi = VRINT(sin θ · nphimax)`；对 `iphi ∈ [0, nphi)`，`φ = 2π·iphi/nphi`，点为 (cosφ·sinθ, sinφ·sinθ, cosθ)。
- 点数 `n = ceil(4π·(r_max + max(srad, 最大离子半径) + 0.5)² · sdens)`。已对 3.4.1 日志核实：r_max 2.0 → 1936 点、1.8 → 1740 点、S4 配体 → 1558 点。
- 原子 i 的点为 x_i + (r_i + srad)·ref。某个点对任一其他原子 j 满足 dist² < (r_j + srad)² 就不可及。r_i ≤ VSMALL 的原子没有点。

**离子可及图 `kappa`**（节点网格，不偏移）：离子强度 > 0 时全部设为 1。对每个 `r > VSMALL` 且在扩展盒内（`xmin − irad − r ≤ x ≤ xmax + irad + r`）的原子，节点到原子心距离² ≤ (r + irad)² 的设为 0。`irad` = 最大离子半径。无盐时全为 0。

## 文件

| 文件 | 新建 / 修改 | 职责 |
|---|---|---|
| `jaxpbsa/apbs/surface_mol.py` | 新建 | `ref_sphere`、`ref_sphere_npts`、`sas_points`、`mol_faces_apbs`、`ion_access_apbs` |
| `jaxpbsa/apbs/run.py` | 修改 | `srfm mol` 改用 `mol_faces_apbs`（见“待用户决定”） |
| `scripts/apbs_compare.py` | 修改 | 新增 `--mode apbsmol`：JAX 用 `surface_mol` 构图后求解 |
| `tests/test_apbs_surface_mol.py` | 新建 | 单测 |

## Task A：参考球与 SAS 点

**Interfaces（Produces）：**
- `ref_sphere(n: int) -> np.ndarray[M,3]`
- `ref_sphere_npts(radii, srad, irad, sdens) -> int`（传给 `ref_sphere` 的 n）
- `sas_points(coords, radii, srad, ref) -> np.ndarray[K,3]`（全部可及 SAS 点）

- [x] **Step 1：写失败测试**

```python
# tests/test_apbs_surface_mol.py
import numpy as np
import pytest

from jaxpbsa.apbs.surface_mol import ref_sphere, ref_sphere_npts, sas_points


@pytest.mark.parametrize("rmax,expect", [(2.0, 1936), (1.8, 1740)])
def test_ref_sphere_point_counts_match_apbs_341_logs(rmax, expect):
    # 依据: experiments/2026-12-01_jaxpbsa2_apbs_compare/{ion,dipole}_fixed/io.mc
    # "Using N-point reference sphere"; srad 1.4, 无盐, sdens 10
    n = ref_sphere_npts(np.array([rmax]), 1.4, 0.0, 10.0)
    assert ref_sphere(n).shape == (expect, 3)


def test_ref_sphere_is_on_unit_sphere():
    p = ref_sphere(500)
    np.testing.assert_allclose(np.linalg.norm(p, axis=1), 1.0, atol=1e-12)


def test_isolated_atom_keeps_all_points_and_buried_point_is_dropped():
    ref = ref_sphere(200)
    one = sas_points(np.zeros((1, 3)), np.array([1.5]), 1.4, ref)
    assert one.shape[0] == ref.shape[0]
    two = sas_points(np.array([[0.0, 0, 0], [1.0, 0, 0]]), np.array([1.5, 1.5]), 1.4, ref)
    assert two.shape[0] < 2 * ref.shape[0]
    d = np.linalg.norm(two[:, None, :] - np.array([[0.0, 0, 0], [1.0, 0, 0]])[None], axis=-1)
    assert np.all(d >= 2.9 - 1e-12)  # 每个可及点到两个原子都不小于 r + srad
```

- [x] **Step 2：运行，确认因模块不存在而失败**

Run: `JAX_PLATFORMS=cpu $PY -m pytest tests/test_apbs_surface_mol.py -q -p no:cacheprovider`

- [x] **Step 3：实现**

```python
# jaxpbsa/apbs/surface_mol.py
"""APBS `srfm mol` 的面介电与离子可及图 (2.0 Phase 3 Task 3.2)。

逐步复现快照 src/mg/vpmg.c fillcoCoefMolDielNoSmooth / fillcoCoefMolIon / markSphere 与
src/generic/vacc.c VaccSurf_refSphere / Vacc_atomSurf。主机端 numpy fp64: 只用于 APBS 输入路径,
不在 MM/PBSA 热路径上; JAXPBSA 自己的 binary SES (pb/surface.py) 不动。

VSMALL、VRINT 定义在 MALOC (不在 APBS 快照里), 这里按 MALOC 取 1e-9 与 floor(x+0.5)【未核实】;
VRINT 由参考球点数对 3.4.1 日志的测试间接核对。
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from ..pb.grid import GridSpec

VSMALL = 1e-9
MAX_SPLINE_WINDOW = 0.5  # vpbe.c:62


def _vrint(x: float) -> int:
    return int(math.floor(x + 0.5))


def ref_sphere(n: int) -> np.ndarray:
    ntheta = _vrint(math.sqrt(math.pi * n / 4.0))
    dtheta = math.pi / ntheta
    nphimax = 2 * ntheta
    pts = []
    for it in range(ntheta):
        th = dtheta * it
        st, ct = math.sin(th), math.cos(th)
        nphi = _vrint(st * nphimax)
        if nphi == 0:
            continue
        dphi = 2 * math.pi / nphi
        for ip in range(nphi):
            ph = dphi * ip
            pts.append((math.cos(ph) * st, math.sin(ph) * st, ct))
    return np.asarray(pts, dtype=np.float64)


def ref_sphere_npts(radii, srad: float, irad: float, sdens: float) -> int:
    clist_r = max(srad, irad) + MAX_SPLINE_WINDOW
    maxrad = float(np.max(radii)) + clist_r
    return int(math.ceil(4.0 * math.pi * maxrad * maxrad * sdens))


def sas_points(coords, radii, srad: float, ref: np.ndarray) -> np.ndarray:
    c = np.asarray(coords, np.float64)
    r = np.asarray(radii, np.float64)
    tree = cKDTree(c)
    reach = float(r.max()) + srad
    out = []
    for i in range(c.shape[0]):
        if r[i] < VSMALL:
            continue
        pts = c[i] + (r[i] + srad) * ref
        ok = np.ones(pts.shape[0], bool)
        for j in tree.query_ball_point(c[i], r[i] + srad + reach):
            if j == i:
                continue
            ok &= ((pts - c[j]) ** 2).sum(1) >= (r[j] + srad) ** 2
        out.append(pts[ok])
    return np.concatenate(out) if out else np.zeros((0, 3))
```

- [x] **Step 4：运行，确认通过**（4 passed）

## Task B：面介电与离子可及图

**Interfaces（Produces）：**
- `mol_faces_apbs(coords, radii, grid, pdie, sdie, srad, sdens, irad=0.0) -> (dielx, diely, dielz)`，APBS 布局，每个 `[nx,ny,nz]`
- `ion_access_apbs(coords, radii, grid, irad, ionic_strength) -> kappa[nx,ny,nz]`（0/1）

- [x] **Step 1：追加失败测试**

```python
from jaxpbsa.apbs.surface_mol import ion_access_apbs, mol_faces_apbs
from jaxpbsa.pb.grid import GridSpec


def _grid(n=33, h=0.5):
    return GridSpec(origin=(-0.5 * (n - 1) * h,) * 3, shape=(n, n, n), h=h)


def test_zero_probe_gives_vdw_faces_exactly():
    g = _grid()
    c, r = np.array([[0.13, 0.07, 0.21]]), np.array([2.0])
    ex, ey, ez = mol_faces_apbs(c, r, g, 1.0, 78.54, 0.0, 10.0)
    ax = g.origin[0] + np.arange(33) * g.h
    X, Y, Z = np.meshgrid(ax + g.h / 2, ax, ax, indexing="ij")
    inside = (X - 0.13) ** 2 + (Y - 0.07) ** 2 + (Z - 0.21) ** 2 <= 4.0
    assert np.array_equal(ex == 1.0, inside)
    assert ex.shape == ey.shape == ez.shape == (33, 33, 33)


def test_isolated_atom_with_probe_is_close_to_vdw():
    """孤立原子: 探针回滚后应近似回到 vdW 球; 差异只来自 SAS 点采样间距 (sdens 10 → ~0.3 Å)。"""
    g = _grid()
    c, r = np.array([[0.13, 0.07, 0.21]]), np.array([2.0])
    ex, _, _ = mol_faces_apbs(c, r, g, 1.0, 78.54, 1.4, 10.0)
    ax = g.origin[0] + np.arange(33) * g.h
    X, Y, Z = np.meshgrid(ax + g.h / 2, ax, ax, indexing="ij")
    d = np.sqrt((X - 0.13) ** 2 + (Y - 0.07) ** 2 + (Z - 0.21) ** 2)
    assert np.all(ex[d <= 1.7] == 1.0) and np.all(ex[d >= 2.3] == 78.54)


def test_ion_access_is_inflated_vdw_and_zero_without_salt():
    g = _grid()
    c, r = np.array([[0.13, 0.07, 0.21]]), np.array([2.0])
    assert np.all(ion_access_apbs(c, r, g, 2.0, 0.0) == 0.0)
    k = ion_access_apbs(c, r, g, 2.0, 0.15)
    ax = g.origin[0] + np.arange(33) * g.h
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing="ij")
    excl = (X - 0.13) ** 2 + (Y - 0.07) ** 2 + (Z - 0.21) ** 2 <= 16.0
    assert np.array_equal(k == 0.0, excl)
```

- [x] **Step 2：运行，确认失败（ImportError）**

- [x] **Step 3：实现（追加到 `surface_mol.py`）**

```python
def _face_coords(grid: GridSpec, shift_axis: int | None) -> list:
    ax = [grid.origin[i] + np.arange(grid.shape[i]) * grid.h for i in range(3)]
    if shift_axis is not None:
        ax[shift_axis] = ax[shift_axis] + 0.5 * grid.h
    return ax


def _mark_spheres(arr, ax, centers, radii, value):
    """markSphere: 节点到中心距离² ≤ r² 的设为 value (逐中心, 包围盒内向量化)。"""
    h = ax[0][1] - ax[0][0]
    for p, rt in zip(centers, radii):
        lo = [max(0, int(math.ceil((p[d] - rt - ax[d][0]) / h)) - 1) for d in range(3)]
        hi = [min(len(ax[d]) - 1, int(math.floor((p[d] + rt - ax[d][0]) / h)) + 1) for d in range(3)]
        if any(lo[d] > hi[d] for d in range(3)):
            continue
        xs, ys, zs = (ax[d][lo[d]:hi[d] + 1] for d in range(3))
        d2 = ((xs - p[0]) ** 2)[:, None, None] + ((ys - p[1]) ** 2)[None, :, None] \
            + ((zs - p[2]) ** 2)[None, None, :]
        sub = arr[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1]
        sub[d2 <= rt * rt] = value


def mol_faces_apbs(coords, radii, grid: GridSpec, pdie, sdie, srad, sdens, irad=0.0):
    c = np.asarray(coords, np.float64)
    r = np.asarray(radii, np.float64)
    lo = np.asarray(grid.origin)
    hi = lo + (np.asarray(grid.shape) - 1) * grid.h
    on_mesh = np.all((c > lo) & (c < hi), axis=1) & (r > VSMALL)
    sas = None
    if srad > VSMALL:
        sas = sas_points(c, r, srad, ref_sphere(ref_sphere_npts(r, srad, irad, sdens)))
        tree = cKDTree(sas) if sas.shape[0] else None
    out = []
    for axis in range(3):
        ax = _face_coords(grid, axis)
        eps = np.full(grid.shape, float(sdie))
        _mark_spheres(eps, ax, c[on_mesh], r[on_mesh] + srad, float(pdie))
        if sas is not None and tree is not None:
            idx = np.argwhere(eps == pdie)
            pts = np.stack([ax[d][idx[:, d]] for d in range(3)], axis=1)
            dist, _ = tree.query(pts, k=1, distance_upper_bound=srad * (1 + 1e-9))
            hit = dist <= srad  # 与 markSphere 的 d² ≤ srad² 同义; 恰在边界上的点见对拍报告
            eps[tuple(idx[hit].T)] = float(sdie)
        out.append(eps)
    return tuple(out)


def ion_access_apbs(coords, radii, grid: GridSpec, irad, ionic_strength):
    k = np.full(grid.shape, 1.0 if ionic_strength > 1e-12 else 0.0)  # VPMGSMALL
    if ionic_strength <= 1e-12:
        return k
    c = np.asarray(coords, np.float64)
    r = np.asarray(radii, np.float64)
    lo = np.asarray(grid.origin)
    hi = lo + (np.asarray(grid.shape) - 1) * grid.h
    keep = (r > VSMALL) & np.all((c >= lo - irad - r[:, None]) & (c <= hi + irad + r[:, None]), axis=1)
    _mark_spheres(k, _face_coords(grid, None), c[keep], r[keep] + irad, 0.0)
    return k
```

- [x] **Step 4：运行，确认通过**（7 passed）

## Task C：对 APBS 3.4.1 逐面对拍

- [x] **Step 1：`scripts/apbs_compare.py` 增加 `--mode apbsmol`**。与 `self` 模式相同，只是构图换成：
  ```python
  dx_, dy_, dz_ = mol_faces_apbs(coords, radii, grid, 1.0, 78.54, 1.4, 10.0)
  ex, ey, ez = dx_[:-1], dy_[:, :-1], dz_[:, :, :-1]
  ```
  报告里加一个 `face_mismatch`：与 APBS `dielx/y/z` 逐面比较不同的个数（全 nx×ny×nz 布局，含最外层），并对不同的面记录“到最近 SAS 点或原子的距离与阈值之差”，用来区分边界取等和真实差异。
- [x] **Step 2：跑 ion、dipole、s4lig 三个算例**（每个约 1 分钟，181 CPU，一次一个）。
- [x] **Step 3：完成条件**：
  - `face_mismatch` 为 0；或者每一个不同的面都落在取等边界上（距离与阈值之差 < 1e-9 Å），并在 README 里逐条列出。
  - 剥离常数比后，场最大差/峰值和 APBS 势相对残差都 ≤ 1e-5（用户 2026-12-02 定的容差）。
  - 不满足就回到源码找第一处不同（附录 §8 末段的顺序），不调参数去凑。
- [x] **Step 4：README 追加一节**，写 CHANGELOG / RESULTS，在上级计划的 Phase 3 表里标 3.2 完成，写 commit 草稿。

## Task D（取决于“待用户决定”）：APBS 输入路径改用这套图

- [x] `run.py`：`srfm mol` 不再映射到 binary SES，改用 `mol_faces_apbs`（按 `srad`、`sdens` 构图），删掉“不声称等价”的说明。`tests/test_apbs_input.py::test_run_input_writes_pot_dx` 里对 `model_notes` 的断言相应改掉。
- [x] `mg-dummy` 写出的 dielx/y/z 改成 nx 层（APBS 布局），这样同时解决上次自审留下的“少一层”。

## 待用户决定

Task C 通过之后，APBS 输入里的 `srfm mol` 是否就用这套与 APBS 一致的图（Task D）？推荐：是。理由：用户写 `srfm mol` 期待的是 APBS 的定义；JAXPBSA 自己的 binary SES 仍是 MM/PBSA 的默认，不受影响。

## 未确认（Claude 推断）

- `VSMALL = 1e-9`、`VRINT(x) = floor(x + 0.5)` 取自 MALOC，快照里没有【未核实】。
- 3.4.1 可执行文件与 3.5 快照在 `markSphere` 上的实现不同（快照按 z 分块，有边界补判）。按定义两者对同一个面点的判定相同（d² ≤ r²），由 Task C 的逐面对拍检验。
- `sas_points` 对“其他原子”包含半径为 0 的原子（APBS 的 cell list 收录全部原子）。本次三个算例没有零半径原子，这一点未被检验。
