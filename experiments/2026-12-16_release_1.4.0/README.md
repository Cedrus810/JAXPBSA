# 2026-12-16 JAXPBSA 1.4.0 发行（第二阶段 2.8）

依据：用户 2026-12-16 采纳的审查拍板（"版本号建议 1.4.0，保留预印本使用的 1.3.0 发行快照"）。计划 `docs/superpowers/plans/2026-12-16-phase2-public-interface.md` §2.8。1.3.0 的产物、tag 未动。

## 回归（181 CPU，最终代码）

- 3.0 全套 `-k test_v3`：**213 passed, 1 skipped**（4453 s，`../2026-12-16_phase2/pytest_v3_final.log`）。
- 2.0 回归（M00 同一命令）：**258 passed**（834 s，`../2026-12-16_phase2/pytest_2_0_final.log`），与基线相同。

## 构建（`build.sh`，同 1.3.0 做法：源码快照里 `pip wheel --no-deps --no-build-isolation --no-index`，环境里不装任何东西）

| 产物 | 字节 | sha256 |
|---|---:|---|
| `dist/jaxpbsa-1.4.0-py3-none-any.whl` | 284,835 | `4a2d78c21ca7664a60402d9e4f6c30010626026d74391bbc3af3dee5a46b6ffb` |
| `dist/jaxpbsa-1.4.0.tar.gz` | 240,479 | `94034a42bb691fdba7a668e94183af9a20151b37e60ec768bf7cf828e50831f3` |

wheel 含 103 个 `.py`，与源码快照相同。

## 隔离导入冒烟（`smoke/wheel_smoke.py` → `smoke/wheel_smoke.log`，`python -I`，CPU）

jaxpbsa 1.4.0 从 `wheel_unpacked/` 导入，加载的 45 个模块全部来自 wheel。energy_and_forces、energy_report、binding_energy、pbsa、finite_size_report、capabilities 均正常返回，valid = True。

## GPU 重放（未跑，等用户"跑"）

计划表见计划文件 §2.8（R1–R5，181）。R1 脚本已备：`run_replay_r1.sh`、`compare_replay_r1.py`。
