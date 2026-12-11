# 2026-12-09 focusing 补充归档与重放（审阅意见第 4 项）

来源：用户转来的审阅意见（2026-12-09，"对面的 comment"），第 4 项要求补上 focusing 源码、逐相位输出、作图入口，以及直接读归档输入的重放脚本。用户原话（2026-12-09）："做起来做起来 别停"。

## 归档（`make_archive_focus.py` → `archive/`、`jaxpbsa_focus_2026-12-09_archive.tar.gz`）

- 共 236 个文件，解压后 2.8 MB，tar.gz 1.6 MB，sha256 `3ed7fb89a809686a7abf6e7a1b0de72f2fb80811fc83f227d59dd85932f0cc96`。`archive/MANIFEST.sha256` 已逐个校验，全部 OK。
- 内容：
  - `src/jaxpbsa/`：当时的源码快照，含 `functional/focus.py`。1.3.0 wheel 不含 focusing，所以归档里带源码。
  - `tests/test_v3_focus.py`。
  - `inputs/`：S4 复合物的 PQR 与位移方向、a6 18 帧 NPZ、选帧 JSON。这几个文件与 R-1 归档里的是同一份。
  - `outputs/`：P0、P0b、P1、P1b、均匀网格配对基线、平滑球、a6（代表帧、其余 12 帧、细盒大小）、S4 细盒大小的全部 JSON 和日志，以及 `v07_fig6_focus.*`。
    - 包括第一轮被汇总 bug 覆盖的三个文件（`*_OVERWRITTEN_by_summary_bug.json`）与对应日志（`*_run1.log`），原样保留。
  - `entries/`：运行、汇总、作图、作业和重放脚本。
- 不在归档里的：MD 轨迹与 a6 的 setup（归档已存导出的坐标、电荷、半径），以及本目录 `replay/` 的重放输出。

## 重放（`replay_focus.py`、`run_replay.sh` → `replay/`；fulda RTX 5090，2026-12-09 22:51–22:54，PID 570042）

- 用 `python -I` 运行，jaxpbsa 从 `archive/src` 导入；脚本里断言了导入路径确实在归档内。
- 输入只读归档里的 PQR、NPZ、JSON，不读项目轨迹，也不调用 `load_canonical`。

| 重放 | 对照的正式结果 | 最大绝对差 |
|---|---|---|
| S4，h_f 0.125 Å，相位 0–1 | `p1_fulda/hf0.125.json`（5090） | 能量 7.3e-11 kJ/mol；斜率 1.8e-11；曲率 1.0e-9 |
| S4，h_f 0.25 Å，相位 0–1 | `p1_yayoi30/hf0.25.json`（3090） | 能量 3.5e-11；斜率 5.4e-12；曲率 2.3e-8 |
| a6 rep01，代表帧，相位 0 | `a6_fulda/a6_focus.json`（5090） | 斜率_rf 9.0e-12；曲率_rf 2.2e-10 |

## v2（2026-12-09 晚，审阅意见第二轮第 3 项）

- `make_archive_focus.py --tag v2` → `archive_v2/`、`jaxpbsa_focus_2026-12-09_archive_v2.tar.gz`：267 个文件，解压后 2.9 MB，tar.gz 1.7 MB，sha256 `903625d55958dd887d0ab474278b372cd5457a1f36c9d6fb01d50559d86bc08d`。
- 相比 v1 新增：
  - 单网格基线 `single/` 的数据；
  - 本目录的重放输出 `replay/`；
  - 带 `--data-root` 的作图脚本；
  - 归档内的 `README.md`，写了解压后可以直接执行的命令（校验、重画 Figure 8、重放、单元测试）。
- v1（`archive/`、`jaxpbsa_focus_2026-12-09_archive.tar.gz`）没有删，已被 v2 取代。
- **解压验证**（181，`unpack_test/`）：
  - 解压 tar.gz 后 `sha256sum -c` 全部 OK；
  - 按归档 README 第 1 步用 `python -I` 重画 Figure 8，CSV 与归档里的版本、仓库 `docs/paper_assets/v07_fig6_focus.csv` 都逐字节相同；
  - 第 3 步 `PYTHONPATH=src pytest tests/test_v3_focus.py`：3 passed（CPU，164 s），jaxpbsa 确实从解压目录的 `src/` 导入。
