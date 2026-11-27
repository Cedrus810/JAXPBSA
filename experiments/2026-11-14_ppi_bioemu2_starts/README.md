# BioEmu2 生成 MDM2–肽起点结构

日期：2026-11-14（JST）。依据：`docs/PPI_BIOEMU2_INITIAL_STRUCTURES_HANDOFF_20261114.md`。

**2026-11-16 当前状态：** 48/48 副本和 91,200 帧评分已完成，结果纳入正文/SI v0.4，本轮稿件收口。下文按日期保留生成、失败恢复和补跑历史；最终结果及实验对照见末节。
用户本轮要求（原话）：“我就要 解构 + 计算 pbsa”。

## 必读（开工前全部读完）

| 文件 | 为什么要读 |
|---|---|
| `docs/PPI_BIOEMU2_INITIAL_STRUCTURES_HANDOFF_20261114.md` | 本批的目的、边界、新旧队列分列规则 |
| 项目 `CLAUDE.md` 环境表 | BioEmu2 只用 180 的 `/home/canna/envs/bioemu2`；181 版本禁用 |
| `docs/PUBLIC_DATA_PREP_V2_MODELLER_DESIGN.md` §2 | 下游 reduce → finalize → C1–C4 的现行协议 |

## 入口

`gen_bioemu2.py`（180，bioemu2 环境）。受体 MDM2 25–109 序列取自 `prepared/PMI/v21m1/complex_dry.pdb`；8 条肽序列取自 `pilot_measurements.csv`。两条链（A 受体、B 肽）一起生成，不加接触条件。已有 `samples.xtc` 的 (样本, 模式, 种子) 重跑时跳过。MSA/embedding 缓存写在本目录 `cache/`，checkpoint 读 180 的已有缓存。

```bash
ssh canna@192.168.0.180 'bash -c "cd /home/ruigengji/JAXPBSA/experiments/2026-11-14_ppi_bioemu2_starts && OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=0 setsid nohup /home/canna/envs/bioemu2/bin/python gen_bioemu2.py -n 8 --batch 8 > logs/gen_all.log 2>&1 < /dev/null & echo \$!"' >> pids.txt
```

## 冒烟（2026-11-14，180 2080 Ti，PID 7814，已退出）

PMI，`structure` 模式，种子 0，8 个结构：

- 耗时：载入模型 4.5 s；MSA + trunk + 采样共 50.7 s（采样 41 s）。显存峰值 2.5 GiB。
- 输出 806 个原子，**不含氢**（只有重原子），两条链 85 + 12 残基。
- physicality：8/8 通过。
- 与 3EQS 比较（受体 CA 27–108 叠合）：受体 CA RMSD 0.42–0.47 Å；肽 1–11 位 CA RMSD 0.42–0.63 Å，逐残基最大 1.07 Å（第 11 位）。8 个结构彼此很接近。
- 3EQS 很可能在 BioEmu2 训练集里，PMI 复原晶体姿态不算独立检验。

逐帧数值：`out/PMI/structure_s0/pose_vs_3eqs.csv`、`run_record.json`。

## 全量生成（2026-11-14，180，PID 7923/8552/8695）

8 样本 × 8 结构，`structure` 模式，种子 0，64/64 通过 physicality。受体 CA 相对 3EQS 0.42–0.51 Å。肽 1–11 位 CA RMSD 相对 3EQS：

| 样本 | 范围（Å） | 每样本耗时（s，MSA+trunk+采样） |
|---|---|---|
| PMI | 0.42–0.63 | 50.7 |
| PMI-L10A | 0.85–1.02 | 100.4 |
| T1L_L10A | 0.81–1.04 | 118.1 |
| A4L_L10A | 0.80–0.94 | 163.7 |
| N8A_L10A | 0.72–0.99 | 89.1 |
| S11M_L10A | 1.01–1.17 | 41.3 |
| P12Q_L10A | 0.95–1.09 | 71.3 |
| PMI-M4 | 0.80–1.26 | 74.6 |

**配对 MSA 卡住的处理**：S11M 的 ColabFold 配对请求两次各挂起 >7 min（GPU 空闲，进程在轮询服务器）。服务器为另外 6 个样本（含 S11M 最终在 16:12:35 返回的那一次）返回的配对 MSA 都只有两条查询序列本身。因此给 P12Q_L10A、PMI-M4 的配对缓存写入同样的 query-only 内容（`cache/msa/0d4248da….json`、`d971505f….json`，16:12:55）；非配对 MSA 仍由服务器返回。

## 下游准备（全部 16 个模型通过）

| 步骤 | 机器 | 入口 | 结果 |
|---|---|---|---|
| 导出 | 180 | `export_starts.py` → `inputs/modeller_v21/<样本>/heavy_v2mb{1,2}.pdb`、`representatives.csv` | 起点 1 = 肽重原子 medoid，起点 2 = 离起点 1 最远；两两最大肽 RMSD 0.73–1.00 Å。补 C 端 OXT（BioEmu2 不输出） |
| reduce | 183 | `add_h_reduce.sh`（参数同 v2.1） | reduce 在 16/16 上都选了 His73 = HD1、His96 = HE2 |
| HIE 统一 | 183 | `fix_his_hie.py` | His73 删 HD1、补 HE2，与原协议 HIE73/HIE96 一致；reduce 原输出存为 `reduced_*.reduce_raw.pdb` |
| finalize | 183 | `finalize_b.py`（原 finalize() 原样） | 16/16 通过：原子名、CA 手性/ω、HA 方向、无冲突，重原子与导出文件一致 |
| prep（C2） | 183 | `scripts/prep_peptide_sample.py --packet <本目录> --protocol v2.1 --model-id v21mb{1,2}` | 16/16 通过；复合物 +4、肽 −1，His73/96 都是 HIE；原子数与旧 v21 模型相同 |
| setup（C3） | 183 2080 Ti | `scripts/run_peptide_md.py setup`（日志 `logs/smoke_183_setup.log`） | 16/16 通过；类别变化 0；撤约束时溶质最大受力 1004–1520 kJ/mol/nm；每个 11–15 s |

种子：`proposed_runs.csv`，48 行，公式同 v2.1 §2.5，模型号 7（v21mb1）、8（v21mb2），与旧包不冲突。

## 正式运行入口（历史；本批已完成）

```bash
cd /home/ruigengji/JAXPBSA/experiments/2026-11-14_ppi_bioemu2_starts
qsub ppi_bioemu.pbs     # 先把 host=yayoiXX 改成空节点；4 卡
```

内容：`run_bioemu.sh`（由 v21mx1 的 `run_control.sh` 改目录/模型而来），8 样本 × 2 模型 × 3 副本 × 20 ns → strip → 1–20 ns 每帧评分 → `scores_1_20/`。重新 qsub 即续跑。

预计：MD 每卡 12 副本 × 20 ns × 117 s/ns（yayoi43 4080 SUPER 实测）≈ 7.8 h；评分每卡 12 × 1900 帧 × 0.115 s ≈ 0.7 h；合计约 8.5 h（4080 级卡；3090 上 MD 实测 166–169 s/ns，约 11.5 h）。

新模型单独成组（model id v21mb1/v21mb2），不与 v21m1/m2、v21mx1 合并。

### 运行记录

- 作业 28185（yayoi10 GPU0，`ppi_bioemu.pbs`，2026-11-14 16:36 起）：开头 161–187 s/ns；从 11-15 00:03（T1L_L10A/v21mb1/rep02 开始）跳到 392–420 s/ns。怀疑 GPU0 上来了别的作业（未核实，181 解析不到 yayoi10）。到 11-15 16:41，已完成 v21mb1 的 13 个副本（PMI、PMI-L10A、T1L、A4L 各 3 个，N8A rep01），N8A rep02 跑到 18/20 ns；照此速度剩余约 77 h，超过 walltime。
- 2026-11-15 改为三个作业分跑，副本互不重叠（16 个“模型×样本”组各只属于一个作业），先 qdel 28185：

| 脚本 | 节点 | 内容 | 预计 |
|---|---|---|---|
| `ppi_bioemu_y10.pbs` | yayoi10 GPU0 | v21mb1：PMI…S11M（剩约 4 个副本的 MD）+ 这 18 个副本的评分 | 420 s/ns 下约 9.5 h MD + 评分 |
| `ppi_bioemu_y29.pbs` | yayoi29 3090 | v21mb1：P12Q、PMI-M4；v21mb2：PMI、PMI-L10A（12 个副本） | 166 s/ns 下约 11 h + 评分 0.8 h |
| `ppi_bioemu_y42.pbs` | yayoi42 4080 SUPER | v21mb2：T1L…PMI-M4（18 个副本） | 117 s/ns 下约 11.7 h + 评分 1.1 h |

### 结果（2026-11-16 核对）

- 29332（y10）11-16 04:37、29336（y42）11-16 06:14 正常结束；29335（y29）前半段（v21mb1 P12Q、PMI-M4）11-15 23:33 结束。
- **y29 后半段失败**：`PMI_v21mb2_rep02` 建 OpenMM Context 时 CUDA 内核编译报错（`identifier "buckets" is undefined`，`logs/run_bioemu_PMI_PMI-L10A.log` 第 76–111 行），作业退出。同一节点同一代码的 rep01 正常完成；原因不清楚。缺 PMI/v21mb2 rep02–03、PMI-L10A/v21mb2 rep01–03 的 MD，以及 PMI/v21mb2 rep01 的评分。重新 qsub `ppi_bioemu_y29.pbs` 即续跑（v21mb1 部分已完成，会跳过）。
- 已评分 42/48 副本，0 帧被标记。副本均值的样本平均（kcal/mol；旧 v21m1+v21m2 为 6 副本）：

| 样本 | v21mb1 | v21mb2 | 新（已有副本） | 旧 v21 |
|---|---|---|---|---|
| PMI | −63.07 (3) | 缺 | −63.07 | −61.41 |
| PMI-L10A | −59.19 (3) | 缺 | −59.19 | −59.82 |
| T1L_L10A | −59.17 | −59.17 | −59.17 | −58.95 |
| A4L_L10A | −61.54 | −61.79 | −61.66 | −60.59 |
| N8A_L10A | −58.26 | −58.82 | −58.54 | −56.85 |
| S11M_L10A | −62.07 | −61.22 | −61.65 | −60.28 |
| P12Q_L10A | −58.47 | −57.47 | −57.97 | −57.57 |
| PMI-M4 | −61.34 | −61.53 | −61.44 | −59.75 |

### 补跑与最终结果（2026-11-16）

- 30571（yayoi42，`ppi_bioemu_rest42.pbs`）08:03–11:54 跑完 v21mb2 的 PMI、PMI-L10A。48/48 副本评分完成，91,200 帧，0 帧被标记；48 个副本立体化学类别变化 0 帧；受体–肽最近重原子距离各副本 p95 ≤ 3.08 Å，没有解离。
- 样本分数（kcal/mol，6 副本均值 ± 副本 SE；旧 = v21m1+v21m2）：

| 样本 | v21mb1 | v21mb2 | 新 | 旧 v21 |
|---|---|---|---|---|
| PMI | −63.07 | −63.37 | −63.22 ± 0.89 | −61.41 ± 0.30 |
| A4L_L10A | −61.54 | −61.79 | −61.66 ± 0.19 | −60.59 ± 0.79 |
| S11M_L10A | −62.07 | −61.22 | −61.65 ± 0.28 | −60.28 ± 0.30 |
| PMI-M4 | −61.34 | −61.53 | −61.44 ± 0.46 | −59.75 ± 0.55 |
| PMI-L10A | −59.19 | −60.98 | −60.08 ± 0.43 | −59.82 ± 0.34 |
| T1L_L10A | −59.17 | −59.17 | −59.17 ± 0.36 | −58.95 ± 0.41 |
| N8A_L10A | −58.26 | −58.82 | −58.54 ± 0.34 | −56.85 ± 0.42 |
| P12Q_L10A | −58.47 | −57.47 | −57.97 ± 0.59 | −57.57 ± 0.31 |

- 新旧样本分数的 Spearman = 0.952（只比两组分数，未读实验标签）。新旧不合并。

### 实验对照（2026-11-16，用户同意“可以”后执行）

口径照 `2026-11-08_ppi_r4/r4_protocol.md` §8（冻结）：`compare_experiment.py` 直接复用 R4 的 `endpoints()`、`boot()`（20000 次，种子 20261108），只把模型换成 v21mb1/v21mb2；183 只读运行。输出 `stats/experiment_endpoints.csv`、`stats/experiment_samples.csv`。旧起点行直接读 R4 的 `stats/experiment_endpoints.csv`，未重算。

| 评分 | 集合 | 新起点 ρ（95% 区间） | 旧起点 ρ（R4） |
|---|---|---|---|
| JAXPBSA 1–20 ns（主） | 全部 8 条 | 0.57（0.36 至 0.76） | 0.48（0.24 至 0.74） |
| | L10A 双突变 5 条 | 0.50（−0.10 至 0.70） | 0.70（0.20 至 0.70） |
| | 去 P12Q 7 条 | 0.68（0.43 至 0.89） | 0.50（0.21 至 0.82） |
| MD ΔSASA | 全部 8 条 | 0.62（0.43 至 0.81） | 0.41（0.24 至 0.76） |

- 8 条集合的 Kendall τ-b 新旧都是 0.43，成对一致率都是 0.71（20/28）。
- 新起点缺失的项：1–10/10–20 ns 窗口、Amber PB/GB、起点单帧评分/ΔSASA/接触数、N1 细网格（本包没有这些计算）。
- 区间只含起点和副本重抽，不含候选数（8 条）和实验误差。新旧区间大幅重叠，这里没有做新旧配对比较。


### 稿件纳入与本轮收口（2026-11-16）

按用户“塞进正文收口”要求，本批已完成结果纳入 [正文 v0.4](../../docs/ONLINE_MMPBSA_PAPER_DRAFT.md) 的方法、结果、讨论和结论，以及 [SI S8 Tables S11–S12](../../docs/ONLINE_MMPBSA_PAPER_SI_DRAFT.md)。本轮整理未重算本目录统计或分子产物。

新旧点估计排序仅反转两对：PMI-M4/PMI-L10A 由错到对，N8A/P12Q 由对到错；两组均为 20/28 对一致。未计算新旧 Δρ 区间，边际区间重叠不作为差异或等效性检验。起点敏感性对照以当前范围收口，缺失窗口、基线、细网格与姿态证据继续在稿件列明，后续计算暂缓。
