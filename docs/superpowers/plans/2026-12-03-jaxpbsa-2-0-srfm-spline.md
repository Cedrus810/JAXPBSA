# JAXPBSA 2.0 Phase 4.4：`srfm spl2` / `srfm spl4` 细化计划

> **状态（2026-12-03）：Task A、B 完成。** APBS 对拍 8 例在容差内，力测试通过；见 RESULTS §28、对拍 README §12。实施偏差：spl4 表面的有限差分步长按 δ 扫描取 1e-4（计划未写步长）；可微版本 spl4 与 APBS 同样按幂和求值。

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans。

2026-12-03 · 接 `docs/JAXPBSA_2_0_DESIGN_3_9_TO_4.md` §6（4.4 表 `srfm spl2/spl4` 行）。用户 2026-12-03 原话："好了我给提交了"（回应"提交后开始做 Phase 4.4 的 `srfm spl2/spl4`"）。

**为什么先做它**：给 APBS 输入路径补上光滑表面；同时为 4.2 的坐标力提供 APBS 一致的光滑模型，之后才能做 `calcforce comps` 对拍（设计稿 §4.3 末条）。

## 1. APBS 定义（快照源码，2026-12-03 已读）

- 解析：`pbeparm.c:755-765`，`spl2`→`VSM_SPLINE`，`spl3`→`VSM_SPLINE3`，`spl4`→`VSM_SPLINE4`；`pbeparm.c:237-248` 三者都**必须**显式给 `swin`（未给则 `PBEparm_check` 失败）。
- spl2：`vpmg.c:4758-4986` `fillcoCoefSpline`；单原子特征函数同 `vacc.c:460-504` `Vacc_splineAccAtom`：
  - `stot = R+w`，`sctot = max(0, R−w)`；`d² ≤ sctot²` → 0；`d² ≥ stot²` → 不变；之间 `sm = d − R + w`，`value = 0.75·sm²/w² − 0.25·sm·sm²/w³`（`w2i = 1/(w·w)`、`w3i = 1/(w·w·w)` 预算）。
  - 离子可及度用 `R + irad`（`irad = Vpbe_getMaxIonRadius`）代替 R，`itot`/`ictot` 同理。
- spl4：`vpmg.c:7259-7750` `fillcoCoefSpline4`：`b = R−w`、`e = R+w`，七次多项式 `c0..c7`（`denom = (e−b)^7` 展开式），`value = c0 + c1·d + … + c7·d⁷`，截断到 [0,1]。离子用 `b = irad+R−w`、`e = irad+R+w`。**幂次的取法逐数组不同**：kappa 与 epsz 用 `sm2 = dist2`，epsx/epsy 用 `sm2 = VSQR(dist)`（舍入级差别，照搬）。
- 公共规则（两者相同）：
  - 数组初值全 1；逐原子按输入顺序连乘；**某点的值已 ≤ `VPMGSMALL`（1e-12，`vhal.h:459`）时跳过后续原子**。
  - 原子在盒外（任一轴 `≤ xmin` 或 `≥ xmax`，`xmin = 中心 − 长度/2`）忽略；`R ≤ VPMGSMALL` 忽略。
  - 搜索盒：`rtot = max(itot, stot)`，`imin = max(0, floor((pos − rtot − h/2)/h))`，`imax = min(n−1, ceil((pos + rtot + h/2)/h))`。
  - 节点 `(i·h, j·h, k·h)`（相对 xmin），x 面 `((i+0.5)h, j·h, k·h)`，其余类推；距离² 求和顺序：kappa `(dz²+dy²)+dx²`，epsx `(dz²+dy²)+dxf²`，epsy `(dz²+dx²)+dyf²`，epsz `(dy²+dx²)+dzf²`。
  - 收尾：`kappa = ionmask·s`（离子强度 > 1e-12 时 ionmask = 1，否则 0），`eps = (ε_w − ε_p)·s + ε_p`；面数组是 APBS 全 `[nx,ny,nz]` 布局（最外一层面在盒外，JAX 取 `[:-1]`）。
- spl3（`fillcoCoefSpline3`）：解析接受，本任务不实现，输入检查继续列为未支持。

## 2. Task A：APBS 一致的主机端构图与对拍

**文件**
- 新建 `jaxpbsa/apbs/surface_spline.py`（主机端 numpy fp64，与 `surface_mol.py` 同风格）：
  - `spline4_coeffs(b, e) -> tuple[8]`
  - `spline_faces_access_apbs(coords, radii, grid, pdie, sdie, swin, irad, ionic_strength, order) -> (dielx, diely, dielz, access)`，order ∈ {2, 4}，APBS 全布局。逐原子循环（保持连乘顺序与 VPMGSMALL 跳过），原子内对搜索盒向量化。
- `apbs/input.py`：`srfm spl2/spl4` 放开；未给 `swin` 时报错（照 `PBEparm_check`）；`spl3` 仍未支持。
- `apbs/run.py`：mg-manual 与 mg-auto 两处构图按 `e.srfm` 分派；离子可及度在 spline 时用本模块的 access。
- `scripts/apbs_compare.py`：`--mode apbsspl2|apbsspl4`，模板 `srfm spl2/spl4`；逐面比较 dielx/y/z（以及有盐时 kappa）与 APBS DX，再用 JAX 面图求解比较势与能量。

**测试（先写，`tests/test_apbs_surface_spline.py`）**
1. 单原子特征函数：spl2/spl4 在 `R−w`、`R+w` 处分别为 0、1；spl2 中点值 0.5；spl4 系数多项式在 b、e 处的值与 1–3 阶导（应为 0/1 与 0）。
2. 与逐行照抄 C 循环的纯 Python 参考（小网格、2–3 个交叠原子、含盒外原子、零半径原子）逐元素相等（`==`）。
3. VPMGSMALL 跳过：构造一个点先被乘到 < 1e-12、后续原子不再改变它。
4. 输入：`srfm spl2` 缺 `swin` 报错；`spl3` 仍列为未支持。

**对拍（181 CPU，APBS 3.4.1）**：ion、dipole、s4lig × spl2、spl4，零盐；外加 dipole × spl2/spl4 × 0.15 M（kappa）。判据沿用：面图逐面相对差 ≤ DX 输出精度（APBS DX 写 6 位有效数字）；场最大差/峰值 ≤ 1e-5（剥离源项常数比）；APBS 势在 JAX 算子下相对残差 ≤ 1e-5。超出就回源码找第一处不同，不调参。

## 3. Task B：可微的 spline 表面与坐标力

**文件**
- 新建 `jaxpbsa/pb/surface_spline.py`：`spline_maps(coords, radii, grid, eps_in, eps_out, swin, irad, kappa2_phys, order, offsets)` → JAX 布局 `eps_x/eps_y/eps_z/kbar2`（`kbar2 = ε_out·κ²·access`，与现有 gaussian 口径一致）。逐原子静态偏移 stencil，连乘；`sqrt` 用安全写法（d=0 处在常数区）。**不做 VPMGSMALL 跳过**（纯连乘；与 Task A 的差 ≤ 1e-12·(ε_w−ε_p)，测试里量化）。
- `pb/forces.py`：`make_force_solver(..., srfm=None|"spl2"|"spl4", swin=0.3)`；给了 `srfm` 时用 `spline_maps` 代替 `build_maps`，不要求 `params.surface="gaussian"`。现有 gaussian 路径不变。

**光滑性**：spl2 过渡三次、两端一阶导为 0 → 表面 C¹，力连续；spl4 七次 → C³。

**测试（`tests/test_pb_surface_spline.py`、`tests/test_pb_forces.py` 增补）**
1. `spline_maps` 与 Task A 主机实现（无原子落在跳过区的算例）在 fp64 下逐元素差 ≤ 1e-14·ε_w。
2. ion、dipole × spl2/spl4 × chgm spl2/spl4 的力与 fp64 中心差分一致（判据沿用 4.2：rtol 2e-5、atol 2e-6，依据同 4.2 的 δ 扫描；不满足先做 δ 扫描再定，不放宽凑数）。
3. 有盐（κ̄² 依赖坐标）的 dipole 一例。

## 4. 完成条件与文档

- Task A：上述对拍全部在容差内；APBS 输入路径 `srfm spl2/spl4` 可运行。
- Task B：力测试通过；现有 forces/golden/APBS 测试不回归。
- 文档：对拍 README 新节（§12）、STATE、CHANGELOG、RESULTS 新节、设计稿 §6 表、ledger；commit 草稿。
- 之后：`calcforce comps` 对拍（`Vpmg_qfForce`/`Vpmg_dbForce`/`Vpmg_ibForce`）另写细化计划。
