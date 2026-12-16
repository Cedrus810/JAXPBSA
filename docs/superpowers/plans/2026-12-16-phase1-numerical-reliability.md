# 第一阶段：数值可靠性 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 补齐求解与微分的状态契约、失败隔离、伴随报告、温度参数化，并实现周期与规范化 Neumann 边界（Poisson / LPB / NPB）及其能量、力、参数导数、HVP。

**Architecture:** 状态与失败阶段在 `engine/result.py` 定义，所有入口（Engine、focus、polarization、md 回调）用同一套码。周期与 Neumann 是"无壳层"的算符族：新文件 `functional/periodic.py` 提供 `PeriodicLowered`，实现与 `Lowered` 相同的方法（`fields`、`solve`、`energy`、`residual`、`linearize`、`exterior_energy`、`make_preconditioner`、`mask`），所以 `autodiff/envelope.py`、`autodiff/implicit.py`、`autodiff/hvp.py` 只需把预条件改为调 `L.make_preconditioner(op, cfg)`（任务 8）。电荷分配与介电图的网格下标对 n 取模；节点坐标按未取模下标计算，距离自动是最近镜像。预条件用常系数 FFT 逆（周期）或镜像扩展 FFT 逆（Neumann）。

**Tech Stack:** JAX 0.10.2（x64），`jnp.fft.rfftn/irfftn`，`jax.lax.while_loop`，pytest。

**Spec:** `docs/superpowers/plans/2026-12-16-jaxpbsa-roadmap-after-preprint.md`（第一阶段表）、`JAXPBSA_3.0_DESIGN.md` §6、§6.4、§7.3、§16.1–16.2、`docs/JAXPBSA_CLOSEOUT_20261216.md` §B 第 1、3 行。

## Global Constraints

- 运行测试：`cd /home/ruigengji/JAXPBSA && JAX_PLATFORMS=cpu /home/ruigengji/miniforge3/envs/openmm_dev/bin/python -m pytest -q -p no:cacheprovider <文件>`（下文记作 `$PYTEST <文件>`）。181 CPU，fp64（各测试文件顶部 `jax.config.update("jax_enable_x64", True)`，与现有 `tests/test_v3_*.py` 一致）；同一时间只跑一个测试进程。
- 失败不抛异常：返回状态码与 `grad_valid=False`；只有调用者显式 `raise_if_failed` / `policy="raise"` 才抛。
- 现有码值 0–5 不变；Dirichlet 路径在 fp64 下逐位不变（任务 7、8 以现有 3.0 全套测试为回归）。
- 每个容差在测试文件头写依据（实测值 × 10，或解析界）；新测试第一次运行先记实测值，再定容差（同 `tests/test_v3_m09.py` 文件头的写法）。
- 不改 2.0 `pb/` 下任何函数；新写法放 3.0 目录。
- 每个任务结束：commit 草稿条目追加到 `.commit_drafts/2026-12-16_phase1_numerical_reliability.md`（文件名、改动一句、`git add` 路径），git 由用户执行。

## Review Focus

1. 输出非有限但输入有限、求解状态 0（CLN025 v1 实际发生）→ 任务 2 的 `test_output_nonfinite_flagged`。
2. 带净电荷的周期 Poisson、无背景 → 任务 9 的 `test_periodic_charged_without_background_is_constraint_failure`。
3. 批量中一个 NaN 样本 → 任务 3 的 `test_batch_isolates_bad_sample`。
4. 无盐 Born 能随 T 不变 → 任务 7 的 `test_born_energy_temperature_independent`。
5. Neumann 下带电无盐 → 任务 11 的 `test_neumann_charged_poisson_constraint_failure`。

---

### Task 1: 状态契约补全

**Files:**
- Modify: `jaxpbsa/engine/result.py`
- Test: `tests/test_v3_status_contract.py`（新）

**Interfaces:**
- Produces: 码 `BREAKDOWN = 6`、`INVALID_MODEL = 7`、`CONSTRAINT_FAILURE = 8`；阶段码 `STAGE_NONE = 0`、`STAGE_INPUT = 1`、`STAGE_FORWARD_SOLVENT = 2`、`STAGE_FORWARD_REFERENCE = 3`、`STAGE_OUTPUT = 4`、`STAGE_ADJOINT = 5`、`STAGE_TANGENT = 6`、`STAGE_COARSE = 7`、`STAGE_FINE = 8`、`STAGE_POLARIZATION = 9`、`STAGE_NAMES`；函数 `outputs_finite(*arrays) -> bool[]`、`first_failure(pairs: list[tuple[stage:int, status:jnp.int32]]) -> (status, stage)`（按列表顺序取第一个非 0）。`SolveResult` 不改字段（避免破坏 tuple 解包）；`constraint_violation`、`gauge_error` 由周期 / Neumann 的 `solve` 通过新 NamedTuple `SolveDiagnostics(constraint_violation, gauge_error)` 另行返回（任务 9）。

- [ ] **Step 1: 写失败测试**

```python
"""第一阶段任务 1：状态契约（总稿 §6.4）。"""
import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

from jaxpbsa.engine import result as R


def test_old_codes_unchanged():
    assert (R.CONVERGED, R.MAX_ITER, R.STAGNATED, R.NONFINITE, R.LINESEARCH_FAIL, R.UNSTABLE) == (0, 1, 2, 3, 4, 5)


def test_new_codes_unique_and_named():
    codes = [R.BREAKDOWN, R.INVALID_MODEL, R.CONSTRAINT_FAILURE]
    assert codes == [6, 7, 8]
    assert len(set(R.STATUS_NAMES)) == len(R.STATUS_NAMES) == 9
    assert R.STATUS_NAMES[8] == "CONSTRAINT_FAILURE"


def test_stage_names_cover_all_stages():
    stages = [R.STAGE_NONE, R.STAGE_INPUT, R.STAGE_FORWARD_SOLVENT, R.STAGE_FORWARD_REFERENCE, R.STAGE_OUTPUT,
              R.STAGE_ADJOINT, R.STAGE_TANGENT, R.STAGE_COARSE, R.STAGE_FINE, R.STAGE_POLARIZATION]
    assert stages == list(range(10))
    assert set(R.STAGE_NAMES) == set(stages)


def test_first_failure_picks_first_nonzero_in_order():
    pairs = [(R.STAGE_INPUT, jnp.int32(0)), (R.STAGE_FORWARD_SOLVENT, jnp.int32(R.MAX_ITER)),
             (R.STAGE_OUTPUT, jnp.int32(R.NONFINITE))]
    st, stage = jax.jit(lambda: R.first_failure(pairs))()
    assert int(st) == R.MAX_ITER and int(stage) == R.STAGE_FORWARD_SOLVENT


def test_first_failure_all_ok():
    st, stage = R.first_failure([(R.STAGE_INPUT, jnp.int32(0)), (R.STAGE_OUTPUT, jnp.int32(0))])
    assert int(st) == 0 and int(stage) == R.STAGE_NONE


@pytest.mark.parametrize("bad", [jnp.inf, -jnp.inf, jnp.nan])
def test_outputs_finite(bad):
    assert bool(R.outputs_finite(jnp.ones(3), jnp.zeros((2, 2))))
    assert not bool(R.outputs_finite(jnp.ones(3), jnp.array([0.0, bad])))
```

- [ ] **Step 2: 运行，确认失败** — `$PYTEST tests/test_v3_status_contract.py`，期望 `AttributeError: module 'jaxpbsa.engine.result' has no attribute 'BREAKDOWN'`。

- [ ] **Step 3: 实现**（`engine/result.py`，接在 `UNSTABLE = 5` 之后，`STATUS_NAMES` 替换为下面的版本，文件末尾加两个函数）

```python
BREAKDOWN = 6           # Krylov 崩溃：pᵀAp ≤ 0 或 ρ = 0（SPD 假设被破坏，非 UNSTABLE 的物理失稳）
INVALID_MODEL = 7       # 模型 / 边界组合无定义（例如 Neumann 无盐带电且未选背景）
CONSTRAINT_FAILURE = 8  # 约束或相容条件不满足（例如周期 / Neumann 无盐净电荷 ≠ 0 而 background="none"）

STATUS_NAMES = {CONVERGED: "CONVERGED", MAX_ITER: "MAX_ITER", STAGNATED: "STAGNATED",
                NONFINITE: "NONFINITE", LINESEARCH_FAIL: "LINESEARCH_FAIL", UNSTABLE: "UNSTABLE",
                BREAKDOWN: "BREAKDOWN", INVALID_MODEL: "INVALID_MODEL", CONSTRAINT_FAILURE: "CONSTRAINT_FAILURE"}

# 失败阶段（第一个失败发生在哪一步；不是错误类型）
(STAGE_NONE, STAGE_INPUT, STAGE_FORWARD_SOLVENT, STAGE_FORWARD_REFERENCE, STAGE_OUTPUT,
 STAGE_ADJOINT, STAGE_TANGENT, STAGE_COARSE, STAGE_FINE, STAGE_POLARIZATION) = range(10)
STAGE_NAMES = {STAGE_NONE: "NONE", STAGE_INPUT: "INPUT", STAGE_FORWARD_SOLVENT: "FORWARD_SOLVENT",
               STAGE_FORWARD_REFERENCE: "FORWARD_REFERENCE", STAGE_OUTPUT: "OUTPUT", STAGE_ADJOINT: "ADJOINT",
               STAGE_TANGENT: "TANGENT", STAGE_COARSE: "COARSE", STAGE_FINE: "FINE",
               STAGE_POLARIZATION: "POLARIZATION"}


def outputs_finite(*arrays):
    """输出全部有限才为真（与 ``finite_inputs`` 分开：CLN025 v1 出现过输入有限、求解状态 0、梯度 inf）。"""
    ok = jnp.asarray(True)
    for a in arrays:
        ok = ok & jnp.all(jnp.isfinite(a))
    return ok


def first_failure(pairs):
    """pairs = [(stage, status), ...]，按顺序返回第一个非 CONVERGED 的 (status, stage)；全成功为 (0, STAGE_NONE)。"""
    st = jnp.asarray(CONVERGED, jnp.int32)
    stage = jnp.asarray(STAGE_NONE, jnp.int32)
    for s, code in reversed(pairs):
        bad = jnp.asarray(code) != CONVERGED
        st = jnp.where(bad, jnp.asarray(code, jnp.int32), st)
        stage = jnp.where(bad, jnp.int32(s), stage)
    return st, stage
```

- [ ] **Step 4: 运行，确认通过** — `$PYTEST tests/test_v3_status_contract.py`，期望 6 passed（参数化后 8）。
- [ ] **Step 5: 回归** — `$PYTEST tests/test_v3_m03_m04.py tests/test_v3_m09.py`，全过（码值 0–5 未变）。
- [ ] **Step 6: commit 草稿条目**：`jaxpbsa/engine/result.py`、`tests/test_v3_status_contract.py`——"状态契约补全（BREAKDOWN/INVALID_MODEL/CONSTRAINT_FAILURE、失败阶段码）"。

---

### Task 2: Engine 输出有限性与失败阶段

**Files:**
- Modify: `jaxpbsa/engine/api.py`（`energy_and_forces`、`parameter_gradients`、`hvp_report`）
- Test: `tests/test_v3_failure_stage.py`（新）

**Interfaces:**
- Consumes: 任务 1 的 `outputs_finite`、`first_failure`、`STAGE_*`。
- Produces: `energy_and_forces` 返回字典新增 `"output_finite": bool`、`"failure_status": int32`、`"failure_stage": int32`；`grad_valid` 改为 `o["grad_valid"] & output_finite`（输入、两态求解、输出全部成功）。原有键与值不变（成功时 `grad_valid` 与改前相同）。

- [ ] **Step 1: 写失败测试**

```python
"""第一阶段任务 2：输出有限性与失败阶段（总稿 §16.2 失败注入）。"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.engine import result as R
from jaxpbsa.functional.lower import Lowered
from jaxpbsa.pb.single_state import SolveConfig

GRID = Grid((-0.8, -0.8, -0.8), (33, 33, 33), 0.05)
SYS = System.create(np.array([[-0.2, 0.013, 0.007], [0.2, -0.011, 0.005]]), np.array([1.0, -0.6]),
                    np.array([0.18, 0.16]))
MODEL = pb_model(2.0, salt_molar=0.15, boundary="sdh")


def test_success_has_no_failure_stage():
    o = Engine(MODEL, GRID, 0.18, SolveConfig(tol=1e-10, max_iter=20000, use_mg=True)).energy_and_forces(SYS)
    assert bool(o["grad_valid"]) and bool(o["output_finite"])
    assert int(o["failure_status"]) == R.CONVERGED and int(o["failure_stage"]) == R.STAGE_NONE


def test_max_iter_reports_forward_solvent_stage():
    o = Engine(MODEL, GRID, 0.18, SolveConfig(tol=1e-14, max_iter=1, use_mg=True)).energy_and_forces(SYS)
    assert not bool(o["grad_valid"])
    assert int(o["failure_status"]) == R.MAX_ITER and int(o["failure_stage"]) == R.STAGE_FORWARD_SOLVENT


def test_output_nonfinite_flagged(monkeypatch):
    # 输入有限、两态求解成功、输出 inf（CLN025 v1 的情形）：必须 grad_valid=False、stage=OUTPUT
    monkeypatch.setattr(Lowered, "exterior_energy", lambda self, c, q, r: jnp.asarray(jnp.inf, c.dtype))
    o = Engine(MODEL, GRID, 0.18, SolveConfig(tol=1e-10, max_iter=20000, use_mg=True)).energy_and_forces(SYS)
    assert int(o["status"][0]) == 0 and int(o["status"][1]) == 0
    assert not bool(o["output_finite"]) and not bool(o["grad_valid"])
    assert int(o["failure_status"]) == R.NONFINITE and int(o["failure_stage"]) == R.STAGE_OUTPUT


def test_nonfinite_input_reports_input_stage():
    bad = System.create(np.array([[np.nan, 0.0, 0.0], [0.2, -0.011, 0.005]]), np.array([1.0, -0.6]),
                        np.array([0.18, 0.16]))
    o = Engine(MODEL, GRID, 0.18, SolveConfig(tol=1e-10, max_iter=200, use_mg=True)).energy_and_forces(bad)
    assert not bool(o["grad_valid"])
    assert int(o["failure_stage"]) == R.STAGE_INPUT and int(o["failure_status"]) == R.NONFINITE
```

- [ ] **Step 2: 运行确认失败** — `$PYTEST tests/test_v3_failure_stage.py`，期望 `KeyError: 'output_finite'`。

- [ ] **Step 3: 实现**（`engine/api.py` 的 `energy_and_forces`，替换 return 字典的构造；文件顶部 `from .result import ...` 增加 `outputs_finite, first_failure, finite_inputs, STAGE_INPUT, STAGE_FORWARD_SOLVENT, STAGE_FORWARD_REFERENCE, STAGE_OUTPUT, NONFINITE`）

```python
    def energy_and_forces(self, system: System) -> dict:
        """包络路径（每次 2 次求解）：能量 kJ/mol、力 kJ/mol/nm（padding 原子为 0）、dE/dq kJ/mol/e。
        ``grad_valid`` = 输入有限 ∧ 两态求解收敛 ∧ 输出有限；``failure_stage`` 给出第一个失败的阶段。"""
        self._require("forces")
        c, q, r = self._internal(system)
        o = self._ef(c, q, r)
        energy = o["energy_kcal_mol"] * KCAL_TO_KJ
        forces = self._PT(system, o["force_kcal_mol_A"] * _F)
        dq = jnp.where(system.atom_mask, o["dE_dq"] * KCAL_TO_KJ, 0.0)
        dr = jnp.where(system.atom_mask, o["dE_dradii"] * _F, 0.0)
        out_ok = outputs_finite(energy, forces, dq, dr)
        in_ok = finite_inputs(c, q, r)
        st, stage = first_failure([
            (STAGE_INPUT, jnp.where(in_ok, 0, NONFINITE)),
            (STAGE_FORWARD_SOLVENT, o["status_solvent"]),
            (STAGE_FORWARD_REFERENCE, o["status_ref"]),
            (STAGE_OUTPUT, jnp.where(out_ok, 0, NONFINITE)),
        ])
        return {"energy": energy, "forces": forces, "dE_dcharges": dq, "dE_dradii": dr,
                "grad_valid": o["grad_valid"] & out_ok, "output_finite": out_ok,
                "failure_status": st, "failure_stage": stage,
                "status": (o["status_solvent"], o["status_ref"]),
                "relative_residual": (o["relres_solvent"], o["relres_ref"]),
                "iterations": (o["iters_solvent"], o["iters_ref"])}
```

  注意：`with_input_check` 已在 envelope 里把非有限输入的两态状态改成 NONFINITE，所以 INPUT 阶段要排在 FORWARD 之前，`test_nonfinite_input_reports_input_stage` 才得到 STAGE_INPUT。`parameter_gradients` 与 `hvp_report` 同样加 `output_finite`（对各自输出）与 `failure_stage`，写法同上。

- [ ] **Step 4: 运行通过** — `$PYTEST tests/test_v3_failure_stage.py`，4 passed。
- [ ] **Step 5: 回归** — `$PYTEST tests/test_v3_m09.py tests/test_v3_consolidation.py`，全过（成功路径 `grad_valid` 不变）。
- [ ] **Step 6: commit 草稿条目**。

---

### Task 3: 批量失败隔离

**Files:**
- Test: `tests/test_v3_batch_isolation.py`（新）；如失败再改 `jaxpbsa/engine/api.py::energy_and_forces_batch`

**Interfaces:**
- Consumes: 任务 2 的 `energy_and_forces` 返回字典（批量版每个键带前导批维）。

- [ ] **Step 1: 写测试**

```python
"""第一阶段任务 3：批量中坏样本不污染其余样本（总稿 §6.4：训练批次使用显式失败掩码）。
容差：同一 jit 内 vmap 与单样本的差来自归约顺序；先运行记录实测值，再按 × 10 定（首次运行把实测写进此处）。"""
import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.engine import result as R
from jaxpbsa.pb.single_state import SolveConfig

GRID = Grid((-0.8, -0.8, -0.8), (33, 33, 33), 0.05)
Q = np.array([1.0, -0.6])
RAD = np.array([0.18, 0.16])
POS = [np.array([[-0.2, 0.013, 0.007], [0.2, -0.011, 0.005]]),
       np.array([[np.nan, 0.0, 0.0], [0.2, 0.0, 0.0]]),
       np.array([[-0.15, 0.02, 0.0], [0.22, -0.01, 0.01]])]
TOL_REL = 1e-12   # 归约顺序差的上限（首次运行后改为实测 × 10）


def test_batch_isolates_bad_sample():
    eng = Engine(pb_model(2.0, salt_molar=0.15, boundary="sdh"), GRID, 0.18,
                 SolveConfig(tol=1e-10, max_iter=2000, use_mg=True))
    batch = System.create(np.stack(POS), np.stack([Q] * 3), np.stack([RAD] * 3))
    ob = eng.energy_and_forces_batch(batch)
    assert [bool(x) for x in ob["grad_valid"]] == [True, False, True]
    assert int(ob["failure_stage"][1]) == R.STAGE_INPUT
    for i in (0, 2):
        oi = eng.energy_and_forces(System.create(POS[i], Q, RAD))
        assert abs(float(ob["energy"][i]) - float(oi["energy"])) <= TOL_REL * abs(float(oi["energy"]))
        df = np.abs(np.asarray(ob["forces"][i]) - np.asarray(oi["forces"])).max()
        assert df <= TOL_REL * np.abs(np.asarray(oi["forces"])).max()
```

- [ ] **Step 2: 运行** — `$PYTEST tests/test_v3_batch_isolation.py`。若因"坏样本让 while_loop 跑满 max_iter"而好样本结果仍正确，则通过，只在测试头记录批耗时；若好样本被污染（NaN 经批内归约传播），在 `energy_and_forces_batch` 里先用 `finite_inputs` 按样本把坏样本坐标替换为批内第一个好样本的坐标再求解，求解后把坏样本输出置 NaN、`grad_valid=False`（失败掩码），重跑至通过。
- [ ] **Step 3: commit 草稿条目**。

---

### Task 4: 任意观测量的伴随报告

**Files:**
- Modify: `jaxpbsa/autodiff/implicit.py`（新增 `observable_adjoint_report`）、`jaxpbsa/engine/api.py`（新增 `Engine.observable_grad`）
- Test: `tests/test_v3_observable_adjoint.py`（新）

**Interfaces:**
- Consumes: `Lowered.solve/residual/linearize`、任务 8 之前用现有 MG 预条件（任务 8 完成后改为 `L.make_preconditioner`）。
- Produces: `observable_adjoint_report(L, fields_fn, obs_fn, x, cfg) -> dict(value, grad, status, iterations, relative_residual, forward_status)`，其中 `obs_fn(u, x) -> scalar`；`Engine.observable_grad(system, obs_fn) -> dict`，`obs_fn(u_solvent [nx,ny,nz] kT/e, positions_A) -> scalar`，返回 `value`、`grad_positions`（obs 单位/nm）、`adjoint_status`、`adjoint_relative_residual`、`forward_status`、`grad_valid`。

数学：u*(x) 满足 F(v; f(x)) = 0（内点），L(x) = obs(u*(x), x)。dL/dx = ∂obs/∂x − λᵀ ∂F/∂f · ∂f/∂x，K λ = (∂obs/∂u)ᵀ（内点），K = ∂F/∂v（对称）。

- [ ] **Step 1: 写测试**

```python
"""第一阶段任务 4：任意观测量伴随（总稿 §7.3）。对照 jax.grad 穿 implicit_solve 与中心差分。"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from jaxpbsa.engine import Engine, Grid, System, pb_model
from jaxpbsa.pb.single_state import SolveConfig

GRID = Grid((-0.8, -0.8, -0.8), (33, 33, 33), 0.05)
POS = np.array([[-0.2, 0.013, 0.007], [0.2, -0.011, 0.005]])
SYS = System.create(POS, np.array([1.0, -0.6]), np.array([0.18, 0.16]))
CFG = SolveConfig(tol=1e-12, max_iter=20000, use_mg=True)


def probe_obs(u, x_A):
    # 一个非线性观测量：溶剂态电势平方和（只依赖 u）+ 原子 0 的 x 坐标项（显式依赖 x）
    return jnp.sum(u * u) * 1e-4 + 0.3 * x_A[0, 0]


def test_observable_adjoint_matches_implicit_grad():
    eng = Engine(pb_model(2.0, salt_molar=0.15, boundary="sdh"), GRID, 0.18, CFG)
    rep = eng.observable_grad(SYS, probe_obs)
    assert int(rep["adjoint_status"]) == 0 and bool(rep["grad_valid"])
    ref = jax.grad(lambda r: eng.observable_value_implicit(SYS.replace(positions=r), probe_obs))(SYS.positions)
    np.testing.assert_allclose(np.asarray(rep["grad_positions"]), np.asarray(ref), rtol=1e-7, atol=1e-9)


def test_observable_adjoint_matches_central_difference():
    eng = Engine(pb_model(2.0, salt_molar=0.15, boundary="sdh"), GRID, 0.18, CFG)
    rep = eng.observable_grad(SYS, probe_obs)
    d = np.random.default_rng(5).normal(size=POS.shape)
    d /= np.linalg.norm(d)
    h = 1e-5  # nm
    fp = float(eng.observable_grad(SYS.replace(positions=SYS.positions + h * d), probe_obs)["value"])
    fm = float(eng.observable_grad(SYS.replace(positions=SYS.positions - h * d), probe_obs)["value"])
    fd = (fp - fm) / (2 * h)
    an = float(np.sum(np.asarray(rep["grad_positions"]) * d))
    assert abs(fd - an) <= 1e-5 * abs(an)   # 总稿 §16.2 Reference64 门槛
```

- [ ] **Step 2: 运行确认失败**（`AttributeError: 'Engine' object has no attribute 'observable_grad'`）。

- [ ] **Step 3: 实现** — `autodiff/implicit.py` 末尾：

```python
def observable_adjoint_report(L: Lowered, fields_fn, obs_fn, x, cfg: SolveConfig):
    """L(x) = obs(u*(x), x) 的伴随梯度与伴随求解状态（总稿 §7.3）。
    K λ = (∂obs/∂u)ᵀ（内点），dL/dx = ∂obs/∂x − λᵀ (∂F/∂f)(∂f/∂x)。fields_fn(x) -> PBProblem；obs_fn(u, x) -> 标量。"""
    from ..engine.result import linear_status
    f = fields_fn(x)
    res = L.solve(f, cfg)
    mask = L.mask
    u = jax.lax.stop_gradient(res.u)
    v = jnp.where(mask, u, 0.0)
    val, (g_u, g_x_explicit) = jax.value_and_grad(obs_fn, argnums=(0, 1))(u, x)
    rhs = g_u * mask
    op = L.linearize(v, f)
    pre = None
    if cfg.use_mg:
        pre = make_preconditioner(build_levels(op.eps_x, op.eps_y, op.eps_z, op.kbar2, op.h, min_n=cfg.mg_min_n),
                                  nu1=cfg.mg_nu, nu2=cfg.mg_nu, coarse_sweeps=cfg.mg_coarse_sweeps,
                                  coarse=cfg.mg_coarse, dense_max_n=cfg.mg_dense_max_n)
    lam, it, rr, conv = pcg_solve(op.apply_full, rhs, jnp.zeros_like(rhs), op.diagonal(), mask, precond=pre,
                                  tol=cfg.tol, max_iter=cfg.max_iter)
    lam = jax.lax.stop_gradient(lam)
    # 壳层 g 依赖 x：u = g + v，∂obs/∂u 在壳层的部分经 compose 直接进入；residual 已含 compose(g)
    g_shell = jax.grad(lambda xx: jnp.sum(jnp.where(mask, 0.0, g_u * fields_fn(xx).u_bc)))(x)
    corr = jax.grad(lambda xx: jnp.sum(lam * L.residual(v, fields_fn(xx))))(x)
    return {"value": val, "grad": g_x_explicit + g_shell - corr,
            "status": linear_status(conv, it, rr, cfg.max_iter), "iterations": it, "relative_residual": rr,
            "forward_status": res.status}
```

  `L.residual(v, f)` 的符号与 `energy_adjoint_report` 相同（残差 = A u − b 的内点部分时，∂u/∂x = −K⁻¹ ∂F/∂x，故减去 λᵀ∂F/∂x）。若 Step 4 中与 `jax.grad` 的对照差一个符号，按 `energy_adjoint_report` 注释里的同一推导核对 `L.residual` 的符号约定后改正（该函数文档记录过一次符号更正，2026-12-05）。

  `engine/api.py` 新增：

```python
    def observable_grad(self, system: System, obs_fn) -> dict:
        """任意观测量 obs(u_solvent kT/e, positions Å) 的值、对坐标梯度（obs 单位 / nm）与伴随状态（总稿 §7.3）。"""
        c, q, r = self._internal(system)
        rep = observable_adjoint_report(self._ls, lambda xx: self._ls.fields(xx, q, r), obs_fn, c, self.solver)
        g = self._PT(system, rep["grad"] * NM_TO_ANGSTROM)
        ok = (rep["status"] == 0) & (rep["forward_status"] == 0) & outputs_finite(rep["value"], g)
        return {"value": rep["value"], "grad_positions": g, "adjoint_status": rep["status"],
                "adjoint_relative_residual": rep["relative_residual"], "forward_status": rep["forward_status"],
                "grad_valid": ok}

    def observable_value_implicit(self, system: System, obs_fn):
        """同一观测量，经 implicit_solve（可 jax.grad；用作 observable_grad 的对照）。"""
        c, q, r = self._internal(system)
        u = implicit_solve(self._ls, self._ls.fields(c, q, r), self.solver).u
        return obs_fn(u, c)
```

- [ ] **Step 4: 运行通过**；记录两项实测差写入测试文件头。
- [ ] **Step 5: commit 草稿条目**。

---

### Task 5: 极化伴随报告

**Files:**
- Create: `jaxpbsa/polarization/report.py`
- Test: `tests/test_v3_polarization_report.py`

**Interfaces:**
- Consumes: `polarization.solvers.solve/projected_cg/_Constraint`、`polarization.functional.gradient_fn/diagonal`。
- Produces: `adjoint_report(model, coords, p, Q, obs_fn, tol=1e-10, max_iter=1000) -> dict(value, grad_coords, status, iterations, relative_residual, forward_status, grad_valid)`；`obs_fn(z, coords) -> scalar`。

- [ ] **Step 1: 写测试**（小 QEq 体系，对照 `jax.grad` 穿 `polarization.implicit.implicit_solve`）

```python
"""第一阶段任务 5：极化 / QEq 伴随状态（收尾计划 §B 第 1 行"极化联合求解的伴随收敛报告"）。"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from jaxpbsa.polarization import PolModel, PolParams
from jaxpbsa.polarization.implicit import implicit_solve
from jaxpbsa.polarization.report import adjoint_report


def _water():
    # 与 tests/test_v3_m11.py 的水分子 QEq 体系相同（坐标 Å）
    from tests.test_v3_m11 import WATER_COORDS, WATER_PARAMS, WATER_MODEL
    return WATER_MODEL, jnp.asarray(WATER_COORDS), WATER_PARAMS


def obs(z, coords):
    return jnp.sum(z * z) + 0.1 * coords[0, 2]


def test_polarization_adjoint_matches_implicit_grad():
    model, coords, p = _water()
    rep = adjoint_report(model, coords, p, None, obs)
    assert int(rep["status"]) == 0 and bool(rep["grad_valid"])
    ref = jax.grad(lambda c: obs(implicit_solve(model, c, p, None).z, c))(coords)
    np.testing.assert_allclose(np.asarray(rep["grad_coords"]), np.asarray(ref), rtol=1e-8, atol=1e-10)
```

  执行时先打开 `tests/test_v3_m11.py`，把其中构造水分子 QEq 的常量名替换进 `_water()`（若该文件用的是函数而不是模块常量，就在本测试里调用同一函数）；不要新造参数。

- [ ] **Step 2: 运行确认失败**（`ModuleNotFoundError: jaxpbsa.polarization.report`）。
- [ ] **Step 3: 实现** `polarization/report.py`

```python
"""第一阶段任务 5：极化 / QEq 观测量的伴随梯度与伴随求解状态（同一投影 CG，显式再解一次）。"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from ..engine.result import outputs_finite
from .functional import diagonal, gradient_fn
from .solvers import _Constraint, projected_cg, solve


def adjoint_report(model, coords, p, Q, obs_fn, tol=1e-10, max_iter=1000):
    coords = jnp.asarray(coords)
    n = coords.shape[0]
    if Q is None:
        Q = jnp.zeros(model.n_groups(n) if model.charges else 1, coords.dtype)
    r = solve(model, coords, p, Q, tol, max_iter)
    z = jax.lax.stop_gradient(r.z)
    con = _Constraint(model, n)
    g = gradient_fn(model)
    val, (g_z, g_x) = jax.value_and_grad(obs_fn, argnums=(0, 1))(z, coords)

    def K(v):
        return jax.jvp(lambda zz: g(zz, coords, p), (z,), (v,))[1]
    dinv = 1.0 / diagonal(model, p)
    lam, it, rr, st = projected_cg(K, con.proj_I(g_z), jnp.zeros_like(z), dinv, con, tol, max_iter)
    lam = jax.lax.stop_gradient(lam)
    corr = jax.grad(lambda c: jnp.sum(lam * g(z, c, p)))(coords)
    grad = g_x - corr
    ok = (st == 0) & (r.status == 0) & outputs_finite(val, grad)
    return {"value": val, "grad_coords": grad, "status": st, "iterations": it, "relative_residual": rr,
            "forward_status": r.status, "grad_valid": ok}
```

  `projected_cg` 的返回顺序以 `polarization/solvers.py:75` 的实际定义为准（执行时先读该函数 return 行，若为 `(z, it, relres, status)` 则如上；否则按实际顺序解包）。
- [ ] **Step 4: 运行通过**；另加一条失稳体系测试：取 `tests/test_v3_m11.py` 中触发 UNSTABLE 的参数，断言 `int(rep["forward_status"]) == 5` 且 `grad_valid` 为假。
- [ ] **Step 5: commit 草稿条目**。

---

### Task 6: MD 回调失败策略

**Files:**
- Create: `jaxpbsa/md/__init__.py`、`jaxpbsa/md/guard.py`
- Test: `tests/test_v3_md_guard.py`

**Interfaces:**
- Produces: `GuardedEvaluator(fn, policy="hold", max_force=None)`；`fn(positions) -> (value: float, grad: np.ndarray, info: dict)`，`info` 至少含 `"grad_valid"`；`__call__(positions) -> (value, grad, ok: bool)`；属性 `n_calls`、`n_invalid`、`n_held`、`last_invalid_info`；`policy ∈ {"hold", "zero", "raise"}`。`max_force`（同 grad 单位）为可选的"人为阈值"，默认 None（不设：没有依据就不设阈值，全局规则）。第五阶段 molink 路径复用同一语义。

- [ ] **Step 1: 写测试**

```python
"""第一阶段任务 6：MD 回调的失败策略（CLN025 v1：回调报警后仍返回 inf 力）。"""
import numpy as np
import pytest

from jaxpbsa.md.guard import GuardedEvaluator


def make_fn(bad_calls):
    state = {"k": 0}

    def fn(x):
        state["k"] += 1
        if state["k"] in bad_calls:
            return 1.0, np.full_like(x, np.inf), {"grad_valid": True}   # 求解报成功但输出 inf
        return float(x.sum()), np.ones_like(x) * state["k"], {"grad_valid": True}
    return fn


def test_hold_returns_last_valid():
    g = GuardedEvaluator(make_fn({2}), policy="hold")
    x = np.zeros((2, 3))
    v1, f1, ok1 = g(x)
    v2, f2, ok2 = g(x)
    assert ok1 and not ok2
    assert np.array_equal(f2, f1) and v2 == v1
    assert (g.n_calls, g.n_invalid, g.n_held) == (2, 1, 1)


def test_zero_policy():
    g = GuardedEvaluator(make_fn({1}), policy="zero")
    v, f, ok = g(np.zeros((2, 3)))
    assert not ok and v == 0.0 and not f.any()


def test_raise_policy():
    g = GuardedEvaluator(make_fn({1}), policy="raise")
    with pytest.raises(FloatingPointError):
        g(np.zeros((2, 3)))


def test_hold_before_any_valid_falls_back_to_zero():
    g = GuardedEvaluator(make_fn({1}), policy="hold")
    v, f, ok = g(np.zeros((2, 3)))
    assert not ok and v == 0.0 and not f.any() and g.n_held == 0


def test_solver_invalid_flag_counts():
    g = GuardedEvaluator(lambda x: (1.0, np.ones_like(x), {"grad_valid": False}), policy="hold")
    g(np.zeros((1, 3)))
    assert g.n_invalid == 1
```

- [ ] **Step 2: 运行确认失败**（模块不存在）。
- [ ] **Step 3: 实现** `jaxpbsa/md/guard.py`（`md/__init__.py` 写 `from .guard import GuardedEvaluator`）

```python
"""MD 回调的失败策略（第一阶段任务 6）。失败 = 求解报告无效，或值 / 梯度非有限，或超过调用者给的 max_force。
policy：hold = 返回上一次有效的值与梯度（还没有有效值时返回 0）；zero = 返回 0；raise = 抛 FloatingPointError。
不改变成功调用的结果；所有失败都计数并保留最后一次的 info，供日志与后验检查。"""
from __future__ import annotations

import numpy as np


class GuardedEvaluator:
    def __init__(self, fn, policy: str = "hold", max_force: float | None = None):
        if policy not in ("hold", "zero", "raise"):
            raise ValueError(f"policy 必须是 hold / zero / raise，得到 {policy!r}")
        self.fn, self.policy, self.max_force = fn, policy, max_force
        self.n_calls = self.n_invalid = self.n_held = 0
        self.last_invalid_info = None
        self._last = None

    def __call__(self, positions):
        self.n_calls += 1
        value, grad, info = self.fn(positions)
        grad = np.asarray(grad, np.float64)
        ok = bool(info.get("grad_valid", True)) and np.isfinite(value) and bool(np.isfinite(grad).all())
        if ok and self.max_force is not None:
            ok = float(np.abs(grad).max()) <= self.max_force
        if ok:
            self._last = (float(value), grad.copy())
            return float(value), grad, True
        self.n_invalid += 1
        self.last_invalid_info = {"call": self.n_calls, **{k: v for k, v in info.items()}}
        if self.policy == "raise":
            raise FloatingPointError(f"invalid evaluation at call {self.n_calls}: {self.last_invalid_info}")
        if self.policy == "hold" and self._last is not None:
            self.n_held += 1
            return self._last[0], self._last[1].copy(), False
        return 0.0, np.zeros_like(grad), False
```

- [ ] **Step 4: 运行通过**。
- [ ] **Step 5: 接入实验**：在 `experiments/2026-12-11_folded_pb_research/pbcv.py` 新增 `pb_compute_guarded`（不改原 `pb_compute`，原实验可复现），用 `GuardedEvaluator(..., policy="hold")` 包住 `cvf`，并把 `n_invalid`、`n_held` 写进 `log`。
- [ ] **Step 6: commit 草稿条目**。

---

### Task 7: 温度参数化

**Files:**
- Modify: `jaxpbsa/functional/model.py`（`temperature_K` 字段、`kappa2_phys`、`model_id`）、`jaxpbsa/functional/lower.py`（`t_scale` 字段贯通 `fields`、`energy`、`boundary_values`、`exterior_energy`、`with_params(temperature=)`）、`jaxpbsa/functional/discrete.py`（`metric_constant` 不改，新增 `metric_constant_T(h, t_scale)`）
- Test: `tests/test_v3_temperature.py`

**Interfaces:**
- Produces: `PBModel(temperature_K: float = 298.15)`；`Lowered.t_scale`（float 或可导标量，= T/298.15）；能量单位约定不变（`Lowered.energy` 返回 kT₂₉₈ 单位，所以调用方继续乘 `KT_TO_KCAL`）。

推导（写进 `lower.py` 注释）：u = eφ/kT_T；源项 b_T = 4π l_B(T) ρ = b₂₉₈ / t；度量 c_T = h³/(4π l_B(T)) = c₂₉₈ · t；J 以 kT_T 计，换成 kT₂₉₈ 乘 t。所以 `energy` = c₂₉₈ · t² · S(u, b_T)；边界值与盒外场能中的 l_B 换成 l_B(T) = BJERRUM_VAC / t，盒外场能结果乘 t。线性 PB 下 l_B 与 kT 的依赖互相抵消，T 只经 κ²(T) 进入——与现有 `make_param_grad` 的 `dE_dtemperature`（只经 κ）一致；NPB 的 Boltzmann 项 exp(−q u) 中 u ∝ 1/T，T 真实进入。

- [ ] **Step 1: 写测试**

```python
"""第一阶段任务 7：温度参数化。"""
import dataclasses
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from jaxpbsa.autodiff import make_energy_force, make_param_grad
from jaxpbsa.functional.model import Ions, LinearSalt, PBModel
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig

G = GridSpec((-8.0, -8.0, -8.0), (33, 33, 33), 0.5)
X = jnp.asarray([[0.13, 0.07, -0.05]])
Q1 = jnp.asarray([1.0])
R1 = jnp.asarray([2.0])
CFG = SolveConfig(tol=1e-12, max_iter=20000, use_mg=True)


def E(model, x=X, q=Q1, r=R1):
    return float(make_energy_force(model, G, 2.0, CFG, "coulomb")(x, q, r)["energy_kcal_mol"])


def test_default_temperature_bitwise_unchanged():
    m = PBModel(eps_in=1.0, eps_out=78.54, electrolyte=LinearSalt(0.15), boundary="sdh")
    assert m.temperature_K == 298.15
    assert E(m) == E(dataclasses.replace(m, temperature_K=298.15))


def test_born_energy_temperature_independent():
    m = PBModel(eps_in=1.0, eps_out=78.54, boundary="sdh")
    e0, e1 = E(m), E(dataclasses.replace(m, temperature_K=330.0))
    assert abs(e1 - e0) <= 1e-12 * abs(e0)


def test_lpb_temperature_derivative_matches_param_grad():
    m = PBModel(eps_in=1.0, eps_out=78.54, electrolyte=LinearSalt(0.15), boundary="sdh")
    dT = 0.05
    fd = (E(dataclasses.replace(m, temperature_K=298.15 + dT)) - E(dataclasses.replace(m, temperature_K=298.15 - dT))) / (2 * dT)
    an = float(make_param_grad(m, G, 2.0, CFG, "coulomb")(X, Q1, R1)["dE_dtemperature"])
    assert abs(fd - an) <= 1e-5 * abs(an)


def test_npb_temperature_response_finite_difference():
    m = PBModel(eps_in=1.0, eps_out=78.54, electrolyte=Ions((1, -1), (0.15, 0.15)), boundary="sdh")
    q = jnp.asarray([3.0])   # 强场，使非线性项起作用
    dT = 0.05
    ep = E(dataclasses.replace(m, temperature_K=298.15 + dT), q=q)
    em = E(dataclasses.replace(m, temperature_K=298.15 - dT), q=q)
    lin = PBModel(eps_in=1.0, eps_out=78.54, electrolyte=LinearSalt(0.15), boundary="sdh")
    lp = E(dataclasses.replace(lin, temperature_K=298.15 + dT), q=q)
    lm = E(dataclasses.replace(lin, temperature_K=298.15 - dT), q=q)
    # NPB 的温度斜率与 LPB 不同（Boltzmann 非线性项真实依赖 T）；差值须超过两者的差分噪声（首次运行记录实测）
    assert abs((ep - em) - (lp - lm)) / (2 * dT) > 1e-6
```

- [ ] **Step 2: 运行确认失败**（`PBModel` 无 `temperature_K`）。
- [ ] **Step 3: 实现**
  - `model.py`：字段 `temperature_K: float = 298.15`；`__post_init__` 加 `if not self.temperature_K > 0: raise ValueError(...)`；`kappa2_phys` 改为 `debye_kappa2(i, self.eps_out, self.temperature_K)`；`model_id` 追加 `,T={self.temperature_K}`；`reference()` 保持同一温度（`replace` 自动保留）。
  - `lower.py`：`Lowered` 新字段 `t_scale: object = 1.0`（放在 `_faces` 之前，带默认值）；`lower()` 传 `model.temperature_K / 298.15`；`fields` 中 `b = source_term(rho, grid) / self.t_scale`；`energy` 返回 `metric_constant(h) * self.t_scale ** 2 * S`；`boundary_values` 里所有 `BJERRUM_VAC` 换成 `BJERRUM_VAC / self.t_scale`（库仑闭式导数 `coulomb_sum` 的结果乘 `1 / self.t_scale`）；`exterior_energy` 的 `/(8π BJERRUM_VAC)` 换成 `/(8π BJERRUM_VAC / self.t_scale)` 后整体乘 `self.t_scale`；`with_params(temperature=T)` 同时设置 `t_scale = T / 298.15`（traced 时为 jnp 标量）与 κ²。
  - `t_scale == 1.0` 时所有乘除都是乘 1.0 / 除 1.0（fp64 下逐位不变），由 `test_default_temperature_bitwise_unchanged` 与全套 3.0 回归保证。
- [ ] **Step 4: 运行通过**；`test_lpb_temperature_derivative_matches_param_grad` 若不过，说明 `make_param_grad` 的 T 路径与新路径不一致——先报告用户（这会改变已发布的 `dE_dtemperature`），不直接改旧函数。
- [ ] **Step 5: 全套 3.0 回归** — `$PYTEST tests/test_v3_*.py`（约 37 min，后台跑，日志写 `experiments/<日期>_phase1/pytest_v3_after_task7.log`）。
- [ ] **Step 6: commit 草稿条目**。

---

### Task 8: 预条件接口下沉到 Lowered

**Files:**
- Modify: `jaxpbsa/functional/lower.py`（新增 `Lowered.make_preconditioner(op, cfg)`）、`jaxpbsa/autodiff/implicit.py`（`_solve_jvp`、`energy_adjoint_report`、`observable_adjoint_report` 改调它）、`jaxpbsa/autodiff/hvp.py`（如有同样代码，同改）
- Test: 现有 `tests/test_v3_m07.py`、`tests/test_v3_m08.py`、`tests/test_v3_consolidation.py`（逐位回归）

**Interfaces:**
- Produces: `Lowered.make_preconditioner(op, cfg) -> callable | None`；Dirichlet 实现即现有 `make_preconditioner(build_levels(...))` 代码原样搬入；`PeriodicLowered`（任务 9）返回 FFT 预条件。

- [ ] **Step 1**：`grep -n "build_levels" jaxpbsa/autodiff/*.py`，列出所有构造点。
- [ ] **Step 2**：在 `Lowered` 加方法（代码与 `implicit.py` 现有片段逐字相同）：

```python
    def make_preconditioner(self, op, cfg):
        if not cfg.use_mg:
            return None
        return make_preconditioner(build_levels(op.eps_x, op.eps_y, op.eps_z, op.kbar2, op.h, min_n=cfg.mg_min_n),
                                   nu1=cfg.mg_nu, nu2=cfg.mg_nu, coarse_sweeps=cfg.mg_coarse_sweeps,
                                   coarse=cfg.mg_coarse, dense_max_n=cfg.mg_dense_max_n)
```

- [ ] **Step 3**：Step 1 列出的每处改为 `pre = L.make_preconditioner(op, cfg)`。
- [ ] **Step 4**：`$PYTEST tests/test_v3_m07.py tests/test_v3_m08.py tests/test_v3_observable_adjoint.py`，全过且数值逐位不变（同一代码搬家）。
- [ ] **Step 5**：commit 草稿条目。

---

### Task 9: 周期 Poisson

**Files:**
- Create: `jaxpbsa/functional/periodic.py`
- Modify: `jaxpbsa/functional/model.py`（`boundary` 允许 `"periodic"`、`"neumann"`；新字段 `background: str = "uniform"`，取值 `"uniform"` / `"none"`）、`jaxpbsa/functional/lower.py`（`lower()` 在 `boundary in ("periodic", "neumann")` 时返回 `PeriodicLowered`）
- Test: `tests/test_v3_periodic_poisson.py`

**需要用户先定：** 带净电荷周期体系的默认约定。计划默认 `background="uniform"`（与 `particle/` 的 Ewald 约定相同）；用户若选 `"none"` 为默认，只改字段默认值，测试不变。

**Interfaces:**
- Produces（`functional/periodic.py`）：
  - `periodic_density(coords, q, grid, order) -> rho [nx,ny,nz]`（B 样条，下标 mod n）
  - `periodic_maps(coords, radii, grid, eps_in, eps_out, swin, irad, kappa2_phys, order, offsets) -> dict(eps_x, eps_y, eps_z [各为 nx,ny,nz：面 i 在节点 i 与 i+1 mod n 之间], kbar2, access)`
  - `apply_periodic(u, eps_x, eps_y, eps_z, kbar2, h) -> A u`
  - `fft_preconditioner(eps_mean, kbar2_mean, shape, h) -> callable(r) -> z`（kbar2_mean = 0 时零模置 0）
  - `projected_pcg(matvec, b, x0, precond, tol, max_iter, project) -> (x, iters, relres, status)`（status 用 `engine.result` 码；pᵀAp ≤ 0 时 BREAKDOWN）
  - `class PeriodicLowered`：字段 `model, grid, offsets, kappa2_phys, ion_q, ion_s, t_scale, kind ("periodic"|"neumann")`；属性 `mask`（全 True）、`center`；方法 `fields`、`solve`、`energy`、`residual`、`linearize`、`exterior_energy`（恒 0）、`make_preconditioner`、`boundary_values`（抛 `NotImplementedError("periodic/neumann 无壳层")`）。
  - `solve` 返回 `SolveResult`；规范与约束诊断经 `PeriodicLowered.diagnostics(f, u) -> SolveDiagnostics(constraint_violation, gauge_error)`（`engine/result.py` 新增 `SolveDiagnostics` NamedTuple）。

- [ ] **Step 1: 写测试**

```python
"""第一阶段任务 9：周期 Poisson（总稿 §6.1、§16.1 Periodic neutral / charged system）。
制造解：周期盒 L = 8 Å，u*(x,y,z) = sin(2πx/L) cos(2πy/L) sin(4πz/L)，ε(x) = 2 + cos(2πx/L)（面上取值），
b = −∇·(ε∇u*) 解析给出；网格 n = 16, 32, 64；观测阶 = log2(e_n / e_2n)。"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from jaxpbsa.engine import result as R
from jaxpbsa.functional.lower import lower
from jaxpbsa.functional.model import PBModel
from jaxpbsa.functional.periodic import apply_periodic, fft_preconditioner, projected_pcg
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig

L = 8.0
CFG = SolveConfig(tol=1e-12, max_iter=5000)


def _mms(n):
    h = L / n
    x = np.arange(n) * h
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    k = 2 * np.pi / L
    u = np.sin(k * X) * np.cos(k * Y) * np.sin(2 * k * Z)
    eps_node = lambda xx: 2.0 + np.cos(k * xx)
    ex = eps_node(X + 0.5 * h) * np.ones_like(X)          # 面 i+½（x 方向）
    ey = eps_node(X) * np.ones_like(X)
    ez = eps_node(X) * np.ones_like(X)
    # b = −∂x(ε ∂x u) − ε ∂y²u − ε ∂z²u
    ux = k * np.cos(k * X) * np.cos(k * Y) * np.sin(2 * k * Z)
    uxx = -k * k * u
    epsx = -k * np.sin(k * X)
    b = -(epsx * ux + eps_node(X) * uxx) + eps_node(X) * (k * k) * u + eps_node(X) * (4 * k * k) * u
    return h, u, ex, ey, ez, b


def test_manufactured_solution_second_order():
    errs = []
    for n in (16, 32, 64):
        h, u, ex, ey, ez, b = _mms(n)
        ex, ey, ez, b, u = (jnp.asarray(a) for a in (ex, ey, ez, b, u))
        kb = jnp.zeros_like(b)
        pre = fft_preconditioner(float(jnp.mean(ex)), 0.0, b.shape, h)
        mv = lambda v: apply_periodic(v, ex, ey, ez, kb, h)
        proj = lambda v: v - jnp.mean(v)
        x, it, rr, st = projected_pcg(mv, proj(b), jnp.zeros_like(b), pre, 1e-13, 5000, proj)
        assert int(st) == R.CONVERGED
        errs.append(float(jnp.sqrt(jnp.mean((x - (u - jnp.mean(u))) ** 2))))
    orders = [np.log2(errs[i] / errs[i + 1]) for i in range(2)]
    assert min(orders) >= 1.8      # 总稿 §16.1 目标观测阶 ≥ 1.8


def _ion_pair(model, shift=(0.0, 0.0, 0.0)):
    g = GridSpec((0.0, 0.0, 0.0), (32, 32, 32), 0.5)       # 周期 L = 16 Å
    Lw = lower(model, g, 2.0)
    x = jnp.asarray([[6.1, 8.03, 7.9], [9.9, 7.95, 8.1]]) + jnp.asarray(shift)
    q, r = jnp.asarray([1.0, -1.0]), jnp.asarray([1.8, 1.6])
    f = Lw.fields(x, q, r)
    res = Lw.solve(f, CFG)
    return Lw, f, res


def test_lattice_translation_invariance():
    m = PBModel(eps_in=1.0, eps_out=78.54, boundary="periodic")
    Lw, f0, r0 = _ion_pair(m)
    _, f1, r1 = _ion_pair(m, shift=(16.0, 0.0, -16.0))
    e0 = float(Lw.energy(r0.u, f0))
    e1 = float(Lw.energy(r1.u, f1))
    assert abs(e1 - e0) <= 1e-12 * abs(e0)


def test_neutral_gauge_independent_and_reported():
    m = PBModel(eps_in=1.0, eps_out=78.54, boundary="periodic")
    Lw, f, res = _ion_pair(m)
    assert int(res.status) == R.CONVERGED
    d = Lw.diagnostics(f, res.u)
    assert float(d.gauge_error) <= 1e-12
    e0 = float(Lw.energy(res.u, f))
    e1 = float(Lw.energy(res.u + 3.7, f))                 # 常数平移不改能量（中性）
    assert abs(e1 - e0) <= 1e-10 * abs(e0)


def test_periodic_charged_without_background_is_constraint_failure():
    m = PBModel(eps_in=1.0, eps_out=78.54, boundary="periodic", background="none")
    g = GridSpec((0.0, 0.0, 0.0), (32, 32, 32), 0.5)
    Lw = lower(m, g, 2.0)
    f = Lw.fields(jnp.asarray([[8.0, 8.0, 8.0]]), jnp.asarray([1.0]), jnp.asarray([2.0]))
    res = Lw.solve(f, CFG)
    assert int(res.status) == R.CONSTRAINT_FAILURE and not bool(res.grad_valid)


def test_periodic_charged_with_uniform_background_converges():
    m = PBModel(eps_in=1.0, eps_out=78.54, boundary="periodic", background="uniform")
    g = GridSpec((0.0, 0.0, 0.0), (32, 32, 32), 0.5)
    Lw = lower(m, g, 2.0)
    f = Lw.fields(jnp.asarray([[8.0, 8.0, 8.0]]), jnp.asarray([1.0]), jnp.asarray([2.0]))
    res = Lw.solve(f, CFG)
    assert int(res.status) == R.CONVERGED
    assert float(Lw.diagnostics(f, res.u).constraint_violation) <= 1e-12
```

- [ ] **Step 2: 运行确认失败**（`ModuleNotFoundError: jaxpbsa.functional.periodic`）。

- [ ] **Step 3: 实现 `functional/periodic.py`**

```python
"""第一阶段任务 9–11：无壳层边界族（周期、规范化 Neumann）。
节点 i = 0..n−1，坐标 origin + i·h；周期时周期 L = n·h，面 i 位于节点 i 与 (i+1) mod n 之间（面数 = n）；
Neumann 时面 i 位于 i 与 i+1 之间（面数 = n−1），盒外无通量。全部节点都是未知量（mask 全 True）。
电荷分配与介电图沿用 3.0 的 B 样条与 spl 表面公式；周期时邻域下标 mod n，节点坐标用未取模下标，所以距离是最近镜像。
Poisson（无盐）算符奇异，零空间为常数：解规范 mean(u) = 0；相容条件 Σb = 0（周期可用均匀中和背景满足）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from ..engine.result import (BREAKDOWN, CONSTRAINT_FAILURE, CONVERGED, MAX_ITER, NONFINITE, SolveDiagnostics,
                             SolveResult)
from ..pb.charges import _bspline_nodes
from ..pb.grid import GridSpec
from ..pb.surface_spline import _product_map
from .discrete import metric_constant
from .model import PBModel
from .surface import _char_stable


def _wrap(idx, shape):
    return jnp.mod(idx, jnp.asarray(shape))


def periodic_density(coords, q, grid: GridSpec, order: int):
    idx, w, valid = _bspline_nodes(coords, grid, order)
    idx = _wrap(idx, grid.shape)
    values = q[:, None] * w / grid.h ** 3            # 周期下所有邻域节点都有效
    rho = jnp.zeros(grid.shape, coords.dtype)
    return rho.at[tuple(idx.reshape(-1, 3).T)].add(values.reshape(-1))


def periodic_maps(coords, radii, grid: GridSpec, eps_in, eps_out, swin, irad, kappa2_phys, order, offsets,
                  periodic=True):
    dt = coords.dtype
    h = grid.h
    origin = jnp.asarray(grid.origin, dt)
    shape = tuple(grid.shape)
    cell = jnp.rint((coords - origin) / h).astype(jnp.int32)
    cand = cell[:, None, :] + offsets[None, :, :]
    nodes = origin + cand.astype(dt) * h                   # 未取模：最近镜像距离
    n = jnp.asarray(shape)

    def build(d2, rad, fshape):
        s, zero = _char_stable(d2, rad, swin, order)
        if periodic:
            c = jnp.mod(cand, jnp.asarray(fshape))
            live = jnp.ones(cand.shape[:2], bool)
        else:
            c = cand
            live = jnp.all((cand >= 0) & (cand < jnp.asarray(fshape)), axis=-1)
        return _product_map(fshape, c, s, zero, live, dt)

    access = build(((coords[:, None, :] - nodes) ** 2).sum(-1), radii + irad, shape)
    out = {}
    for axis, key in enumerate(("s_x", "s_y", "s_z")):
        shift = jnp.zeros(3, dt).at[axis].set(0.5 * h)
        fshape = shape if periodic else tuple(m - 1 if a == axis else m for a, m in enumerate(shape))
        out[key] = build(((coords[:, None, :] - (nodes + shift)) ** 2).sum(-1), radii, fshape)
    de = eps_out - eps_in
    return {"eps_x": de * out["s_x"] + eps_in, "eps_y": de * out["s_y"] + eps_in, "eps_z": de * out["s_z"] + eps_in,
            "kbar2": (eps_out * kappa2_phys) * access, "access": access}


def _div_flux(u, e, axis, h, periodic):
    if periodic:
        du = jnp.roll(u, -1, axis=axis) - u                # 面 i：u_{i+1} − u_i
        flux = e * du
        return (flux - jnp.roll(flux, 1, axis=axis)) / (h * h)
    n = u.shape[axis]
    du = jax.lax.slice_in_dim(u, 1, n, axis=axis) - jax.lax.slice_in_dim(u, 0, n - 1, axis=axis)
    flux = e * du
    pad_lo = [(0, 0)] * u.ndim
    pad_lo[axis] = (1, 0)
    pad_hi = [(0, 0)] * u.ndim
    pad_hi[axis] = (0, 1)
    return (jnp.pad(flux, pad_hi) - jnp.pad(flux, pad_lo)) / (h * h)


def apply_periodic(u, eps_x, eps_y, eps_z, kbar2, h, periodic=True):
    """A u = −∇·(ε∇u) + κ̄² u（7 点，对称）。"""
    out = kbar2 * u
    for ax, e in enumerate((eps_x, eps_y, eps_z)):
        out = out - _div_flux(u, e, ax, h, periodic)
    return out


def fft_preconditioner(eps_mean, kbar2_mean, shape, h, periodic=True):
    """常系数 ε̄、κ̄²̄ 的 A 的 FFT 逆（周期）；Neumann 用镜像偶延拓到 2(n−1) 的周期 FFT（只作预条件）。"""
    ext = tuple(shape) if periodic else tuple(2 * (m - 1) for m in shape)
    lam = jnp.full((ext[0], ext[1], ext[2] // 2 + 1), kbar2_mean)
    for ax in range(3):
        m = ext[ax]
        k = np.arange(m // 2 + 1 if ax == 2 else m)
        e = eps_mean * (2.0 - 2.0 * np.cos(2.0 * np.pi * k / m)) / (h * h)
        sh = [1, 1, 1]
        sh[ax] = e.size
        lam = lam + jnp.asarray(e).reshape(sh)
    inv = jnp.where(lam > 0, 1.0 / jnp.where(lam > 0, lam, 1.0), 0.0)   # 零模（无盐）置 0

    def pre(r):
        if periodic:
            return jnp.fft.irfftn(jnp.fft.rfftn(r) * inv, s=r.shape)
        rr = r
        for ax in range(3):
            n = r.shape[ax]
            mirror = jax.lax.rev(jax.lax.slice_in_dim(rr, 1, n - 1, axis=ax), (ax,))
            rr = jnp.concatenate([rr, mirror], axis=ax)
        z = jnp.fft.irfftn(jnp.fft.rfftn(rr) * inv, s=rr.shape)
        return z[: r.shape[0], : r.shape[1], : r.shape[2]]
    return pre


def projected_pcg(matvec, b, x0, precond, tol, max_iter, project):
    """PCG（对称正定或投影后正定）。project 把向量投到求解子空间（奇异时为去均值，否则恒等）。"""
    b = project(b)
    bn = jnp.maximum(jnp.linalg.norm(b), jnp.finfo(b.dtype).tiny)
    x = project(x0)
    r = b - project(matvec(x))
    z = project(precond(r))
    p = z
    rz = jnp.vdot(r, z)

    def cond(s):
        x, r, p, rz, it, st = s
        return (it < max_iter) & (st == -1)

    def body(s):
        x, r, p, rz, it, st = s
        ap = project(matvec(p))
        pap = jnp.vdot(p, ap)
        broke = ~(pap > 0)
        alpha = rz / jnp.where(broke, 1.0, pap)
        x = x + alpha * p
        r = r - alpha * ap
        rel = jnp.linalg.norm(r) / bn
        z = project(precond(r))
        rz_new = jnp.vdot(r, z)
        p = z + (rz_new / jnp.where(rz == 0, 1.0, rz)) * p
        st = jnp.where(broke, BREAKDOWN, jnp.where(~jnp.isfinite(rel), NONFINITE, jnp.where(rel <= tol, CONVERGED, -1)))
        return x, r, p, rz_new, it + 1, st

    rel0 = jnp.linalg.norm(r) / bn
    st0 = jnp.where(rel0 <= tol, CONVERGED, -1)
    x, r, p, rz, it, st = jax.lax.while_loop(cond, body, (x, r, p, rz, jnp.int32(0), st0))
    st = jnp.where(st == -1, MAX_ITER, st).astype(jnp.int32)
    return x, it, jnp.linalg.norm(r) / bn, st
```

  `PeriodicLowered`（同文件）：

```python
@dataclass(frozen=True, eq=False)
class PeriodicLowered:
    model: PBModel
    grid: GridSpec
    offsets: jnp.ndarray
    kappa2_phys: float
    ion_q: tuple
    ion_s: tuple
    t_scale: object = 1.0
    kind: str = "periodic"           # "periodic" | "neumann"

    @property
    def periodic(self):
        return self.kind == "periodic"

    @property
    def mask(self):
        return jnp.ones(self.grid.shape, bool)

    @property
    def singular(self):
        return self.model.electrolyte is None          # 无盐：常数零空间

    def fields(self, coords, q, radii):
        from ..pb.charges import source_term
        from ..pb.single_state import PBProblem
        m = self.model
        rho = (periodic_density(coords, q, self.grid, int(m.chgm[-1])) if self.periodic else
               _neumann_density(coords, q, self.grid, int(m.chgm[-1])))
        if self.periodic and self.singular and m.background == "uniform":
            rho = rho - jnp.mean(rho)                    # 均匀中和背景（Ewald 约定）
        b = source_term(rho, self.grid) / self.t_scale
        maps = periodic_maps(coords, radii, self.grid, m.eps_in, m.eps_out, m.swin, m.ion_radius,
                             self.kappa2_phys, int(m.srfm[-1]), self.offsets, periodic=self.periodic)
        return PBProblem(b, maps["eps_x"], maps["eps_y"], maps["eps_z"], maps["kbar2"], jnp.zeros_like(b))

    def _project(self, v):
        return v - jnp.mean(v) if self.singular else v

    def linearize(self, v, f):
        return _PeriodicOp(f.eps_x, f.eps_y, f.eps_z, f.kbar2, self.grid.h, self.periodic, self.singular)

    def make_preconditioner(self, op, cfg):
        eps_mean = jnp.mean(jnp.concatenate([op.eps_x.ravel(), op.eps_y.ravel(), op.eps_z.ravel()]))
        return fft_preconditioner(jax.lax.stop_gradient(eps_mean), jax.lax.stop_gradient(jnp.mean(op.kbar2)),
                                  self.grid.shape, self.grid.h, periodic=self.periodic)

    def residual(self, v, f):
        return apply_periodic(v, f.eps_x, f.eps_y, f.eps_z, f.kbar2, self.grid.h, self.periodic) - self._project(f.b)

    def solve(self, f, cfg):
        op = self.linearize(None, f)
        incompatible = self.singular & (jnp.abs(jnp.sum(f.b)) > 1e-10 * jnp.maximum(jnp.sum(jnp.abs(f.b)), 1e-300))
        pre = self.make_preconditioner(op, cfg)
        u, it, rr, st = projected_pcg(op.apply_full, f.b, jnp.zeros_like(f.b), pre, cfg.tol, cfg.max_iter, self._project)
        st = jnp.where(incompatible, CONSTRAINT_FAILURE, st).astype(jnp.int32)
        zero = jnp.zeros((), rr.dtype)
        return SolveResult(u, st, it, jnp.int32(0), rr, zero, st == CONVERGED)

    def diagnostics(self, f, u):
        cv = jnp.abs(jnp.sum(f.b)) / jnp.maximum(jnp.sum(jnp.abs(f.b)), 1e-300) if self.singular else jnp.zeros(())
        ge = jnp.abs(jnp.mean(u)) / jnp.maximum(jnp.max(jnp.abs(u)), 1e-300) if self.singular else jnp.zeros(())
        return SolveDiagnostics(cv, ge)

    def energy(self, v, f):
        """J* = c·[Σ b u − ½ Σ_faces ε Δu²/h² − ½ Σ κ̄² u²]（全部节点；kT₂₉₈ 单位，同 Lowered.energy 约定）。"""
        u = v
        h = self.grid.h
        src = jnp.sum(f.b * u)
        fe = 0.0
        for ax, e in enumerate((f.eps_x, f.eps_y, f.eps_z)):
            if self.periodic:
                du = jnp.roll(u, -1, axis=ax) - u
            else:
                n = u.shape[ax]
                du = jax.lax.slice_in_dim(u, 1, n, axis=ax) - jax.lax.slice_in_dim(u, 0, n - 1, axis=ax)
            fe = fe + jnp.sum(e * du * du)
        ion = jnp.sum(f.kbar2 * u * u)
        return metric_constant(h) * self.t_scale ** 2 * (src - 0.5 * fe / (h * h) - 0.5 * ion)

    def exterior_energy(self, coords, q, radii):
        return jnp.zeros((), coords.dtype)

    def boundary_values(self, *a, **k):
        raise NotImplementedError("periodic / neumann 边界没有壳层，无边界值")


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _PeriodicOp:
    eps_x: jnp.ndarray
    eps_y: jnp.ndarray
    eps_z: jnp.ndarray
    kbar2: jnp.ndarray
    h: float = field(metadata=dict(static=True))
    periodic: bool = field(default=True, metadata=dict(static=True))
    singular: bool = field(default=True, metadata=dict(static=True))

    def apply_full(self, u):
        return apply_periodic(u, self.eps_x, self.eps_y, self.eps_z, self.kbar2, self.h, self.periodic)

    def matvec(self, v):
        return self.apply_full(v)

    def diagonal(self):
        return jnp.ones_like(self.kbar2)


def _neumann_density(coords, q, grid, order):
    from ..pb.charges import assign_density_bspline_vectorized
    return assign_density_bspline_vectorized(coords, q, grid, order)
```

  `_PeriodicOp` 的静态字段写法与 `functional/discrete.py::DirichletOperator` 相同（`field(metadata=dict(static=True))`）。

  `engine/result.py` 加：

```python
class SolveDiagnostics(NamedTuple):
    constraint_violation: jnp.ndarray   # 相容条件 |Σb| / Σ|b|（无盐周期 / Neumann）；其余为 0
    gauge_error: jnp.ndarray            # |mean(u)| / max|u|（规范 mean(u) = 0 的偏离）；其余为 0
```

  `model.py`：`boundary` 合法值加 `"periodic"`、`"neumann"`；新字段 `background: str = "uniform"`（`__post_init__` 校验 ∈ {"uniform", "none"}）；`reference()` 保持 `boundary`（周期参考态也是周期）。
  `lower.py::lower()` 开头：

```python
    if model.boundary in ("periodic", "neumann"):
        from .periodic import PeriodicLowered
        ion_q = ion_s = ()
        if model.nonlinear:
            q, s = model.electrolyte.terms()
            ion_q, ion_s = tuple(float(x) for x in q), tuple(float(x) for x in s)
        return PeriodicLowered(model, grid, spline_offsets(float(r_max), model.swin, model.ion_radius, grid.h),
                               model.kappa2_phys(), ion_q, ion_s, model.temperature_K / 298.15, model.boundary)
```

- [ ] **Step 4: 运行** — `$PYTEST tests/test_v3_periodic_poisson.py`，5 passed。第一次运行记录：观测阶、平移差、规范误差实测值，写进测试头注释。
- [ ] **Step 5: Dirichlet 回归** — `$PYTEST tests/test_v3_m03_m04.py tests/test_v3_m05.py tests/test_v3_m09.py`。
- [ ] **Step 6: commit 草稿条目**。

---

### Task 10: 周期 LPB / NPB

**Files:**
- Modify: `jaxpbsa/functional/periodic.py`（`solve` 增加 NPB 分支）
- Test: `tests/test_v3_periodic_salt.py`

**Interfaces:**
- Consumes: 任务 9 的 `PeriodicLowered`、`projected_pcg`。
- Produces: 有盐时 `singular=False`（不投影、不需背景）；NPB 用阻尼 Newton：每步线性化 K = A + κ̄² f′(u)，内层 `projected_pcg`（project = 恒等），线搜索按 `Lowered` 的 NPB 能量下降；状态 LINESEARCH_FAIL / MAX_ITER 同 `newton_status`。

- [ ] **Step 1: 写测试**

```python
"""第一阶段任务 10：周期 LPB / NPB。"""
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from jaxpbsa.engine import result as R
from jaxpbsa.functional.lower import lower
from jaxpbsa.functional.model import Ions, LinearSalt, PBModel
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig

G = GridSpec((0.0, 0.0, 0.0), (32, 32, 32), 0.5)
X = jnp.asarray([[8.0, 8.0, 8.0]])
R1 = jnp.asarray([2.0])
CFG = SolveConfig(tol=1e-12, max_iter=5000, newton_max_iter=60, newton_inner_tol=1e-3)


def _solve(model, q):
    Lw = lower(model, G, 2.0)
    f = Lw.fields(X, jnp.asarray([q]), R1)
    return Lw, f, Lw.solve(f, CFG)


def test_lpb_charged_is_nonsingular_no_projection():
    Lw, f, res = _solve(PBModel(eps_in=1.0, eps_out=78.54, electrolyte=LinearSalt(0.15), boundary="periodic",
                                background="none"), 1.0)
    assert int(res.status) == R.CONVERGED              # 有盐：带电也无需背景
    assert abs(float(jnp.mean(res.u))) > 0              # 没有被投影成零均值


def test_npb_weak_field_tends_to_lpb():
    lpb = PBModel(eps_in=1.0, eps_out=78.54, electrolyte=LinearSalt(0.15), boundary="periodic")
    npb = PBModel(eps_in=1.0, eps_out=78.54, electrolyte=Ions((1, -1), (0.15, 0.15)), boundary="periodic")
    for q, tol in ((0.01, 1e-4), ):
        Ll, fl, rl = _solve(lpb, q)
        Ln, fn, rn = _solve(npb, q)
        el, en = float(Ll.energy(rl.u, fl)), float(Ln.energy(rn.u, fn))
        assert abs(en - el) <= tol * abs(el)            # 弱场：差为 O(q⁴)/O(q²)，q = 0.01 时相对差远小于 1e-4
```

- [ ] **Step 2: 运行确认失败**（NPB 分支未实现时 `test_npb_weak_field_tends_to_lpb` 失败）。
- [ ] **Step 3: 实现**：`PeriodicLowered.solve` 中 `if self.model.nonlinear:` 分支——把 2.0 `pb/nonlinear_ions.py::npbe_newton_ions` 的 Newton 外循环照抄到 `functional/periodic.py::_periodic_newton`（不改 2.0 文件），把其中的 `pcg_solve(... mask ...)` 换成 `projected_pcg(..., project=lambda v: v)`、算符换成 `apply_periodic(..., kbar2 * fprime(u))`。`energy` 的离子项按 `functional/terms.py::IonicNonlinear` 的同一公式（全节点求和）。
- [ ] **Step 4: 运行通过**；另加充电积分测试：∫₀¹ ∂J*/∂λ dλ（λ 缩放电荷，16 点高斯求积）与 J*(1) − J*(0) 一致（M07 的同一检查，`tests/test_v3_m07.py` 有写法可抄）。
- [ ] **Step 5: commit 草稿条目**。

---

### Task 11: 规范化 Neumann

**Files:**
- Modify: `jaxpbsa/functional/periodic.py`（`kind="neumann"` 分支已在任务 9 写入；本任务补测试与相容性）
- Test: `tests/test_v3_neumann.py`

- [ ] **Step 1: 写测试**

```python
"""第一阶段任务 11：规范化 Neumann（零通量）。"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from jaxpbsa.engine import result as R
from jaxpbsa.functional.lower import lower
from jaxpbsa.functional.model import LinearSalt, PBModel
from jaxpbsa.functional.periodic import apply_periodic, fft_preconditioner, projected_pcg
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig

G = GridSpec((0.0, 0.0, 0.0), (33, 33, 33), 0.5)
CFG = SolveConfig(tol=1e-12, max_iter=5000)


def test_neumann_charged_poisson_constraint_failure():
    Lw = lower(PBModel(eps_in=1.0, eps_out=78.54, boundary="neumann"), G, 2.0)
    f = Lw.fields(jnp.asarray([[8.0, 8.0, 8.0]]), jnp.asarray([1.0]), jnp.asarray([2.0]))
    res = Lw.solve(f, CFG)
    assert int(res.status) == R.CONSTRAINT_FAILURE and not bool(res.grad_valid)


def test_neumann_neutral_poisson_converges_with_gauge():
    Lw = lower(PBModel(eps_in=1.0, eps_out=78.54, boundary="neumann"), G, 2.0)
    f = Lw.fields(jnp.asarray([[6.0, 8.0, 8.0], [10.0, 8.0, 8.0]]), jnp.asarray([1.0, -1.0]), jnp.asarray([2.0, 2.0]))
    res = Lw.solve(f, CFG)
    assert int(res.status) == R.CONVERGED
    assert float(Lw.diagnostics(f, res.u).gauge_error) <= 1e-12


def test_neumann_salt_nonsingular():
    Lw = lower(PBModel(eps_in=1.0, eps_out=78.54, electrolyte=LinearSalt(0.15), boundary="neumann"), G, 2.0)
    f = Lw.fields(jnp.asarray([[8.0, 8.0, 8.0]]), jnp.asarray([1.0]), jnp.asarray([2.0]))
    assert int(Lw.solve(f, CFG).status) == R.CONVERGED


def test_neumann_manufactured_second_order():
    # u* = cos(πx/Lx) cos(πy/Ly) cos(πz/Lz)（端点导数为 0），ε ≡ 2，κ̄² ≡ 0.5（非奇异，避开规范）
    errs = []
    for n in (17, 33, 65):
        Lx = 8.0
        h = Lx / (n - 1)
        x = np.arange(n) * h
        X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
        k = np.pi / Lx
        u = np.cos(k * X) * np.cos(k * Y) * np.cos(k * Z)
        b = 2.0 * 3 * k * k * u + 0.5 * u
        # 节点式 Neumann 的边界节点控制体积为半格：边界行的源项按 ½ 缩放（与 _div_flux 的零通量写法一致）
        w = np.ones_like(u)
        for ax in range(3):
            sl0 = [slice(None)] * 3
            sl0[ax] = 0
            sl1 = [slice(None)] * 3
            sl1[ax] = -1
            w[tuple(sl0)] *= 0.5
            w[tuple(sl1)] *= 0.5
        ex = 2.0 * np.ones((n - 1, n, n)); ey = 2.0 * np.ones((n, n - 1, n)); ez = 2.0 * np.ones((n, n, n - 1))
        kb = 0.5 * w
        mv = lambda v: apply_periodic(v, jnp.asarray(ex), jnp.asarray(ey), jnp.asarray(ez), jnp.asarray(kb), h, periodic=False)
        pre = fft_preconditioner(2.0, 0.5, (n, n, n), h, periodic=False)
        sol, it, rr, st = projected_pcg(mv, jnp.asarray(b * w), jnp.zeros((n, n, n)), pre, 1e-13, 5000, lambda v: v)
        assert int(st) == R.CONVERGED
        errs.append(float(jnp.sqrt(jnp.mean((sol - u) ** 2))))
    orders = [np.log2(errs[i] / errs[i + 1]) for i in range(2)]
    assert min(orders) >= 1.8
```

  若 `test_neumann_manufactured_second_order` 的观测阶低于 1.8，先检查边界节点控制体积的处理是否与 `_div_flux(periodic=False)` 一致（边界节点只有一个面；源项与 κ̄² 项按半控制体积加权），这是节点式 Neumann 常见的一阶误差来源；改的是测试的离散一致性或 `_div_flux`，不是放宽门槛。
- [ ] **Step 2–4**：运行、实现补漏（`PeriodicLowered` 在 `kind="neumann"` 时 `fields` 的边界控制体积权重与上面测试一致）、通过。
- [ ] **Step 5: commit 草稿条目**。

---

### Task 12: 贯通能量、力、参数导数、HVP + 阶段收尾

**Files:**
- Modify: `jaxpbsa/autodiff/envelope.py`、`jaxpbsa/autodiff/hvp.py`（若有 `Lowered` 专有属性访问，如 `L.mask` 之外的 `shell_*`，改为方法或在 `PeriodicLowered` 提供同名属性）、`jaxpbsa/engine/api.py`（`capabilities()["periodic"]` 按模型如实返回）
- Test: `tests/test_v3_periodic_derivatives.py`
- Docs: `docs/JAXPBSA_3_0_USAGE.md`（边界表、温度、状态码表、`observable_grad`、`GuardedEvaluator`）、`docs/JAXPBSA_3_0_STATE.md`、`CHANGELOG.md`

- [ ] **Step 1: 写测试**

```python
"""第一阶段任务 12：周期 / Neumann 的力、参数导数、HVP（总稿 §16.2 门槛）。"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from jaxpbsa.autodiff import make_energy_force, make_hvp, make_param_grad
from jaxpbsa.functional.model import LinearSalt, PBModel
from jaxpbsa.pb.grid import GridSpec
from jaxpbsa.pb.single_state import SolveConfig

G = GridSpec((0.0, 0.0, 0.0), (32, 32, 32), 0.5)
X = jnp.asarray([[6.1, 8.03, 7.9], [9.9, 7.95, 8.1]])
Q = jnp.asarray([1.0, -1.0])
RAD = jnp.asarray([1.8, 1.6])
CFG = SolveConfig(tol=1e-12, max_iter=5000)
MODELS = {"periodic_poisson": PBModel(eps_in=1.0, eps_out=78.54, boundary="periodic"),
          "periodic_lpb": PBModel(eps_in=1.0, eps_out=78.54, electrolyte=LinearSalt(0.15), boundary="periodic"),
          "neumann_lpb": PBModel(eps_in=1.0, eps_out=78.54, electrolyte=LinearSalt(0.15), boundary="neumann")}


@pytest.mark.parametrize("name", list(MODELS))
def test_forces_match_central_difference(name):
    ef = make_energy_force(MODELS[name], G, 1.8, CFG, MODELS[name].boundary)
    o = ef(X, Q, RAD)
    assert bool(o["grad_valid"])
    d = np.random.default_rng(1).normal(size=X.shape)
    d /= np.linalg.norm(d)
    fd = []
    for s in (1e-3, 1e-4):
        ep = float(ef(X + s * d, Q, RAD)["energy_kcal_mol"])
        em = float(ef(X - s * d, Q, RAD)["energy_kcal_mol"])
        fd.append((ep - em) / (2 * s))
    an = float(-jnp.sum(o["force_kcal_mol_A"] * d))
    assert min(abs(v - an) for v in fd) <= 1e-5 * abs(an)


@pytest.mark.parametrize("name", list(MODELS))
def test_hvp_symmetric_and_matches_fd(name):
    hvp = make_hvp(MODELS[name], G, 1.8, CFG, MODELS[name].boundary)
    rng = np.random.default_rng(2)
    a, b = (jnp.asarray(rng.normal(size=X.shape)) for _ in range(2))
    z = jnp.zeros(2)
    ha = hvp(X, Q, RAD, a, z, z)[0]
    hb = hvp(X, Q, RAD, b, z, z)[0]
    s1, s2 = float(jnp.sum(b * ha)), float(jnp.sum(a * hb))
    assert abs(s1 - s2) <= 1e-6 * max(abs(s1), abs(s2))       # 总稿 §16.2 双线性对称
```

  `make_energy_force` 等函数的 `reference_boundary` 参数目前只收 `"zero"` / `"coulomb"`：本任务把它扩为在 `model.boundary in ("periodic", "neumann")` 时参考态沿用同一边界（参考态 = 均匀 ε_in、无盐、同边界；周期无盐参考态用 FFT 直接解——`PeriodicLowered.solve` 在 `eps` 全常数且无盐时直接走 `fft_preconditioner` 一次求逆即精确解，状态按真残差判定，同 `Lowered.solve` 的 DST 分支写法）。
- [ ] **Step 2–4**：运行、实现、通过。参数梯度（ε_in、ε_out、盐、w、离子半径、T）每项一条中心差分测试，写法同 `tests/test_v3_consolidation.py` 中参数梯度测试。
- [ ] **Step 5: 阶段回归**（后台，日志进 `experiments/<日期>_phase1/`）：3.0 全套 `tests/test_v3_*.py`；2.0 回归（M00 同一命令，基线 258 passed）。
- [ ] **Step 6: 文档**：USAGE 加"边界与温度""状态码与失败阶段""观测量伴随""MD 回调失败策略"四节；STATE §1 加一行、§5 删掉已完成项；CHANGELOG 一段。
- [ ] **Step 7: commit 草稿** `.commit_drafts/2026-12-16_phase1_numerical_reliability.md` 汇总全部条目与一条 `git add … && git commit` 命令。

---

## 自查

- 总稿 §6.1 周期 / 规范化 Neumann → 任务 9–12；§6.4 状态码（BREAKDOWN、INVALID_MODEL、CONSTRAINT_FAILURE、constraint_violation、gauge_error）→ 任务 1、9；§7.3 伴随残差 → 任务 4、5；§16.1 Periodic neutral / charged → 任务 9；§16.2 失败注入 → 任务 2、3、6。收尾计划 §B 第 1 行（回调报警后仍返回力、失败步不送入积分器、有效回调计数）→ 任务 6；第 3 行（温度、NPB 温度响应、零模、规范、兼容条件、非奇异带盐问题不误投影）→ 任务 7、9、10。
- 名称一致：`PeriodicLowered`、`projected_pcg`、`fft_preconditioner`、`apply_periodic`、`SolveDiagnostics`、`first_failure`、`outputs_finite`、`GuardedEvaluator`、`observable_adjoint_report`、`Engine.observable_grad`、`Lowered.make_preconditioner`、`Lowered.t_scale` 在各任务中同名。
- `INVALID_MODEL` 在本阶段没有触发点（Neumann 带电无盐用 CONSTRAINT_FAILURE）；保留给第二阶段构建期检查（总稿 §13.1：未支持组合在构建时失败）。
