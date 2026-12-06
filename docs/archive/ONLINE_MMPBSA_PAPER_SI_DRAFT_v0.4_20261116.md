# Supporting Information：JAXPBSA 在线 MM/PBSA 审阅稿 v0.4

更新：2026-11-16。与 [正文](ONLINE_MMPBSA_PAPER_DRAFT.md) v0.4 配套。S8 保留 v0.3 的 MDM2–PMI 困难体系证据，新增 BioEmu2 起点对照（Tables S11–S12）；S1–S7 的 BRD4/Hou 表和五张主图沿用 v0.2。11 月 6 日压缩包保留原快照，本次增补独立交付。所有分数单位 kcal/mol，不含熵。扩展 gaussian_gap/NLPB 与 S4 优化史保留在 RESULTS §0–18，未并入本稿的应用证据。

## S1. 输入、测量与化学身份

### Table S1. Hou 最终样本分数与实验标签

| 样本 | Table S1 实验 ΔG | MD score | 副本 SE | 分数次序 | 实验次序 |
|---|---|---|---|---|---|
| a1 | -12.39 | -30.148 | 1.615 | 2 | 1 |
| a2 | -10.08 | -22.579 | 0.594 | 3 | 4 |
| a3 | -8.92 | -21.002 | 2.384 | 4 | 5 |
| a4 | -7.68 | -19.332 | 0.875 | 5 | 6 |
| a5 | -3.98 | -15.876 | 1.049 | 7 | 7 |
| a6 | -10.6 | -18.399 | 1.997 | 6 | 3 |
| a7 | -11.57 | -33.387 | 0.805 | 1 | 2 |

原始输入：a1–a4 为 PDB 1D3D/1D3P/1D3Q/1D3T，a5–a7 为 1DWB/1DWC/1DWD。ff14SB、GAFF2、AM1-BCC、TIP3P、JC ions，固定 pH 7.4 模型，形式电荷分别 +2/+2/+2/+2/+1/0/+1。a1 体系 40,794 原子。制备脚本记录缺失环补建、端基/His、晶体水去冲突等选择。Table S1 实验标签沿用 Hou 2011（10.1021/ci100275a）的转录；逐条原始测定条件未全部复核，不把同化学系列自动升级成同测定组。

### Table S2. BRD4 原文核查与最终使用范围

| 样本 | 测量来源 DOI | 已核查的标签解释 | 当前用途 |
|---|---|---|---|
| BRD4-1 | 10.1021/jm4011302 | 250 μM inactive，原表化合物 8a | 删失，排除精确标签相关性 |
| BRD4-2 | 10.1021/jm4011302 | 250 μM 抑制 31%，维护者写 32%，原表化合物 4 | 删失定性对 |
| BRD4-3 | 10.1002/anie.201307652 | XD1，ITC KD 46 μM，25 °C，另一实验室 | 探索性 ITC6 |
| BRD4-4 | 10.1021/jm3010515 | 维护者 −6.36 在所引论文/SI 未找到；正文只给 30–90 μM 范围 | 仅探索性跨测定组，并带未核实标记 |
| BRD4-5 | 10.1016/j.bmc.2011.10.080 | 阿普唑仑，ITC 15 °C，ΔG −7.40；已修正配体并重跑 | ITC 主组 |
| BRD4-6 | 10.1073/pnas.1310658110 | ITC 15 °C，ΔG −7.84，核到 SI S2/S3 | ITC 主组 |
| BRD4-7 | 10.1016/j.bmc.2011.10.080 | ITC 15 °C，ΔG −8.16，核到 Table 1 | ITC 主组 |
| BRD4-8 | 10.1073/pnas.1310658110 | ITC 15 °C，ΔG −8.99，核到 SI S2/S3 | ITC 主组 |
| BRD4-9 | 10.1038/nature09504 | ITC 15 °C，ΔG −9.64，核到 SI Table 3 | ITC 主组 |
| BRD4-10 | 10.1021/ml4001485 | AlphaLISA IC50 0.026 μM；维护者按 300 K 转换 −10.41 | 跨测定探索；不当成 Kd |

主组 5–9 的原文条件为 15 °C、50 mM HEPES（pH 7.4 或 7.5）、150 mM NaCl、反向滴定。维护者误列的“ΔG SEM”在这五条实际对应 ΔH 误差，本项目没有把它用作 ΔG 误差。主组温度与模拟的 298.15 K 不同，写明而不补造温度校正。

BRD4-5 上游是 C17H15ClN4（二氢形式），实验为 C17H13ClN4 阿普唑仑。最终用独立包 `brd4_5_alprazolam_20261101/` 重新准备配体、3 × 5 ns MD、两套网格各 1,500 帧，全部有效；配体以外 35,102 原子参数/坐标与上游逐项一致。旧体系的同帧参考和网格诊断仍属旧输入。上游错误的生成原因未核实，不归因到某个软件。

逐条核查表：[table_labels_verified.csv](paper_assets/table_labels_verified.csv)；完整来源 `reports/brd4_statistics_20261101_v2/label_verification_20261102.csv`。核查日期 2026-11-02，见 RESULTS §21.6。

### Table S3. 协议与生产计时的边界

两体系均采用 2 fs、PME 1 nm、HBonds、LangevinMiddle 1 ps⁻¹、298.15 K、MC 1 atm；NVT 0.1 ns + NPT 1 ns；实际设备记录为 mixed 精度（RESULTS §21.7）。逐副本种子保存在未改写的 `manifests/runs.csv`。BRD4 3 × 5 ns；Hou 6 × 10 ns，其中 rep01–03 由原 5 ns 延长，rep04–06 新启。副本共享每候选的初始结构，不假定其已覆盖所有慢状态。

默认 binary SES/LPB，ε_in/out=1/78.5，0.15 M，298.15 K，mbondi2，probe 1.4 Å，ion exclusion 2 Å；C/R 0.5 Å、L 0.25 Å，h0.4 敏感性为 0.4/0.2 Å。PCG 真残差 tol=1e-5；MG 作预条件，DST 解均匀参考。SA 参数 γ=0.00542 kcal mol⁻¹ Å⁻²、β=0.92 kcal/mol；Shrake–Rupley 与 Amber LCPO 分开标记。质心归位保持每帧一致网格对齐约定，不声称内部形变或转动的亚格点相位被冻结。

## S2. 数值比较与反例

历史同帧对照：BRD4 90 q3 帧、Hou 63 q3 帧，索引 124/249/374，对应 1250/2500/3750 ps。MM 和 SA 的平均残差均小于 0.01，所有已测分项绝对最大残差小于 0.09；“逐帧全部 ≤0.03”的旧草稿表述已修正。PB 与 pbsa 的差异为 BRD4 +2.21 ± 1.68、Hou +5.7 ± 4.0，属于给定实现/模型下的比较，Amber 未被当作连续真解。

Figure 2A 的逐帧数据见 [fig2_residuals.csv](paper_assets/fig2_residuals.csv)。默认→h0.4 的 BRD4 旧输入 15,000 帧修正 −0.35…+2.30，旧十条次序相同；**不能把它套用于修正 BRD4-5 后的最终十条次序**。最终 v2 两网格在 5/6 对上有反转，Table S7 给出实际统计。

Hou h0.35−h0.4（s25，每条 75 帧）均值修正 −0.48…+0.61；进一步 h0.3 仅做 a1/a2，h0.3−h0.35 为 −1.43 ±0.15 / −1.30 ±0.30。非单调变化未给出剩余误差上界。首轮完整 3 × 5 ns h0.4 重评与最终 6 × 10 ns 预算分开；后者没有完整 h0.4 重评。求解/有限值/边界 flags 通过与网格、系综收敛分开。

源码里的 margin 定尺与每帧 guard 分别核查；pilot 是数据驱动优化，不保证后续构象都落在盒内。完整反例与 LL_C 分解保留 RESULTS §19.4–19.8、§20.4–20.7，本文不将加密后更好的实验相关性作为网格选择依据。

## S3. 在线成本、延迟与中断测试

### Table S4. 同卡成本完整行

[fig3_online_cost.csv](paper_assets/fig3_online_cost.csv) 给出原始 15 行：3 baseline、6 模式/网格 ×2 初始化顺序。每配置 200,000 步、40 个报告，1×3090，Hou a1 40,794 原子，10 ps 对应约 2.61 s 墙钟间隔。默认 overhead 3.2–5.4%，h0.4 7.5–11.6%；顺序点不是独立性能置信区间。MPS 30% 的小幅优势与顺序效应同量级。

无限额 sync/async 运行也在同一 daemon 下，但未确认其 MPS membership；带限额的四次运行检查了 MD/worker PID membership。该检查不测时间或带宽配额。冷启动 default/h0.4 为 96.7/130.9 s、常见缓存命中 9.5–13.1 s；第一次 MPS worker 另为 143.2/163.3 s，第二次 9.7/12.2 s。worker 在单副本内持久，跨副本是新进程加磁盘缓存复用。

最大结果延迟 1.142 s、排空 0.829–1.885 s；本批各配置 40/40，无跳帧。生产入口 baseline/online 为 283.5/298.1 s/ns，+5.2%。微基准与实际入口的计时范围单列。

### Table S5. 中断和回放

[fig3_production.csv](paper_assets/fig3_production.csv)：SIGTERM 在 2/10 chunk 后发生，原命令恢复到 10；100 个已提交 step 全部有评分，无重复/缺口，0 flags，再跑一次跳过完成项。被杀 segment 在历史 status 中仍为 running/0rep，该历史状态保留。

[fig3_replay.csv](paper_assets/fig3_replay.csv)：同 pilot 下 7×25=175 帧，7/7 网格尺寸相同；174 帧总分差 ≤0.0038，a4 一帧约 −0.10，定位 G_R，原因未定，保留不删。MM/SA 分项残差分别 ≤5.3e-4/2.5e-4/6.3e-4。本轮没有重跑 GPU、中断或 MPS 测量。

### 完整成本

[table_cost_md.csv](paper_assets/table_cost_md.csv)、[table_cost_online.csv](paper_assets/table_cost_online.csv)、[table_cost_scoring.csv](paper_assets/table_cost_scoring.csv)、[table_cost_prep.csv](paper_assets/table_cost_prep.csv)、[table_cost_setup.csv](paper_assets/table_cost_setup.csv) 来自 2026-11-02 已有成本整理。按设备/阶段分开，不以不同设备拼 speedup。5090 生产 chunk 范围 140–1020 s/ns（中位 155），包含积压中断；NPT 同时是在线定尺 pilot，不重复计入。排队、I/O、strip、Amber 全部参考计算成本未完整记录。

## S4. 最终覆盖、失败和恢复

### Table S6. Hou 全部 42 副本

| 样本 | 副本 | 最终来源 | 有效帧 | 原在线标记 | 离线恢复 |
|---|---|---|---|---|---|
| a1 | 1 | online_default | 1000 | 0 | False |
| a1 | 2 | online_default | 1000 | 0 | False |
| a1 | 3 | online_default | 1000 | 0 | False |
| a2 | 1 | online_default | 1000 | 0 | False |
| a2 | 2 | online_default | 1000 | 0 | False |
| a2 | 3 | online_default | 1000 | 0 | False |
| a3 | 1 | offline_recovered_whole_replica_default | 1000 | 38 | True |
| a3 | 2 | offline_recovered_whole_replica_default | 1000 | 53 | True |
| a3 | 3 | online_default | 1000 | 0 | False |
| a4 | 1 | online_default | 1000 | 0 | False |
| a4 | 2 | online_default | 1000 | 0 | False |
| a4 | 3 | online_default | 1000 | 0 | False |
| a5 | 1 | online_default | 1000 | 0 | False |
| a5 | 2 | online_default | 1000 | 0 | False |
| a5 | 3 | online_default | 1000 | 0 | False |
| a6 | 1 | online_default | 1000 | 0 | False |
| a6 | 2 | online_default | 1000 | 0 | False |
| a6 | 3 | online_default | 1000 | 0 | False |
| a7 | 1 | online_default | 1000 | 0 | False |
| a7 | 2 | online_default | 1000 | 0 | False |
| a7 | 3 | online_default | 1000 | 0 | False |
| a1 | 4 | online_default | 1000 | 0 | False |
| a1 | 5 | offline_recovered_whole_replica_default | 1000 | 6 | True |
| a1 | 6 | online_default | 1000 | 0 | False |
| a2 | 4 | online_default | 1000 | 0 | False |
| a2 | 5 | online_default | 1000 | 0 | False |
| a2 | 6 | online_default | 1000 | 0 | False |
| a3 | 4 | online_default | 1000 | 0 | False |
| a3 | 5 | online_default | 1000 | 0 | False |
| a3 | 6 | online_default | 1000 | 0 | False |
| a4 | 4 | online_default | 1000 | 0 | False |
| a4 | 5 | online_default | 1000 | 0 | False |
| a4 | 6 | online_default | 1000 | 0 | False |
| a5 | 4 | online_default | 1000 | 0 | False |
| a5 | 5 | online_default | 1000 | 0 | False |
| a5 | 6 | online_default | 1000 | 0 | False |
| a6 | 4 | online_default | 1000 | 0 | False |
| a6 | 5 | online_default | 1000 | 0 | False |
| a6 | 6 | online_default | 1000 | 0 | False |
| a7 | 4 | online_default | 1000 | 0 | False |
| a7 | 5 | online_default | 1000 | 0 | False |
| a7 | 6 | online_default | 1000 | 0 | False |

机器可读长表：[table_S_replicas.csv](paper_assets/table_S_replicas.csv)。39 个副本的原在线帧有效；a1 rep05、a3 rep01、a3 rep02 三个副本按整 10 ns 离线恢复，原 6/38/53=97 个越界标记保留。最终 42,000 帧全部可用不写成 42,000 个在线帧零失败。恢复后相同有效在线帧上的分差最大 ≤0.18，均值 ≤0.001、SD ≤0.007（RESULTS §20.9）。

a5 rep05 的队列积压事件保留在成本/失败记录中。运行脚本的 complete 要求 MD 与提交 step 覆盖同时完整；reporter 的 close 会排空接受的帧，默认队列满报错，显式 skip 不属于本文生产协议。

## S5. 统计、基线和应用限制

### Table S7. BRD4 v2 分组统计

| 网格 | 组 | n | ρ | τ-b | Spearman 精确 p | 一致/不一致 |
|---|---|---|---|---|---|---|
| default | itc_15C_same_protocol | 5 | 0.400 | 0.400 | 0.5167 | 7/3 |
| default | itc_all | 6 | 0.257 | 0.200 | 0.6583 | 9/6 |
| default | quantitative_cross_assay | 8 | 0.571 | 0.429 | 0.1511 | 20/8 |
| default | itc_15C_same_protocol_excl_BRD4-5 | 4 | 0.400 | 0.333 | 0.7500 | 4/2 |
| h0.4 | itc_15C_same_protocol | 5 | 0.300 | 0.200 | 0.6833 | 6/4 |
| h0.4 | itc_all | 6 | 0.200 | 0.067 | 0.7139 | 8/7 |
| h0.4 | quantitative_cross_assay | 8 | 0.548 | 0.357 | 0.1710 | 19/9 |
| h0.4 | itc_15C_same_protocol_excl_BRD4-5 | 4 | 0.400 | 0.333 | 0.7500 | 4/2 |

`itc_15C_same_protocol` 为 5–9 主组；`itc_all` 增加 25 °C 的 BRD4-3；跨测定组增加 BRD4-4 和 IC50-derived BRD4-10；排除 5 的四条组仅作敏感性。v2 两套网格差别来自 5/6（gap/combined-SE ≤1.4），两者均保留。BRD4-8 偏弱的分项主要在 Coulomb+PB；来源、采样、端点模型等原因尚未单独归因。

### Table S8. 预先定义的基线组，修正输入后 v2

| 组 | 方法 | n | ρ | 精确 p | 一致/不一致 |
|---|---|---|---|---|---|
| hou_a1_a4_same_series | B0_size | 4 | -0.447 | 0.6667 | 1/3 |
| hou_a1_a4_same_series | B1_start_default | 4 | 0.000 | 1.0000 | 3/3 |
| hou_a1_a4_same_series | B2_md_default | 4 | 1.000 | 0.0833 | 6/0 |
| hou_all_seven_exploratory | B0_size | 7 | 0.036 | 0.9556 | 10/9 |
| hou_all_seven_exploratory | B1_start_default | 7 | 0.357 | 0.4444 | 13/8 |
| hou_all_seven_exploratory | B2_md_default | 7 | 0.750 | 0.0663 | 17/4 |
| hou_a5_a7_secondary | B0_size | 3 | 1.000 | 0.3333 | 3/0 |
| hou_a5_a7_secondary | B1_start_default | 3 | 0.500 | 1.0000 | 2/1 |
| hou_a5_a7_secondary | B2_md_default | 3 | 1.000 | 0.3333 | 3/0 |
| brd4_itc6_cross_source_exploratory | B0_size | 6 | 0.257 | 0.6583 | 9/6 |
| brd4_itc6_cross_source_exploratory | B1_start_default | 6 | 0.429 | 0.4194 | 10/5 |
| brd4_itc6_cross_source_exploratory | B2_md_default | 6 | 0.257 | 0.6583 | 9/6 |
| brd4_itc6_cross_source_exploratory | B2_md_h04_sensitivity | 6 | 0.200 | 0.7139 | 8/7 |
| brd4_quant8_cross_assay_exploratory | B0_size | 8 | 0.335 | 0.4138 | 18/9 |
| brd4_quant8_cross_assay_exploratory | B1_start_default | 8 | 0.619 | 0.1150 | 20/8 |
| brd4_quant8_cross_assay_exploratory | B2_md_default | 8 | 0.571 | 0.1511 | 20/8 |
| brd4_quant8_cross_assay_exploratory | B2_md_h04_sensitivity | 8 | 0.548 | 0.1710 | 19/9 |

B0=−重原子数；B1=最小化起点单结构；B2=副本等权 MD 平均；不拟合新权重。B1 自身无副本 SE，盒尺寸与 B2 不同且只有单结构。17 个起点最小化重做的 |分差| 中位 0.81、最大 5.00；BRD4 次序不变，Hou 两种起点的 B1 ρ 为 0.00/0.40（a1–a4）和 0.36/0.32（七条）。B2 观察到的改善在两次 B1 下均存在；具体被反转的对不同，机制不作单因果结论。数据：[table_b1_repeat.csv](paper_assets/table_b1_repeat.csv)。

Hou 排序用 Table S1 原始 ΔG，越低越强；a1–a4 主系列 ρ=1，精确 p=2/24；七条探索性 ρ=.75，p=.0663，17/21 一致。错序为 a1/a7、a2/a6、a3/a6、a4/a6。按副本及连续循环块 1/2/5 ns 重采样，10,000 次，种子 20261030；三种块长的 ρ 2.5–97.5 百分位分别为 .80–1.00（四条）、.571–.929（七条）、.50–1.00（a5–a7）。这类区间条件于已访问状态，未包括未采到状态和模型/实验误差。

另按候选组成重采样，七条 ρ 区间 −.059–1.00；四条完美次序组有 155/10,000 个退化抽样、三条组有 1108/10,000 个退化抽样，相关性无定义并单独计数。实验误差分布没有补造。所有成对重采样频率见 `reports/hou_ranking_20261030/pairs.csv`，不是热力学概率。

a6 的接触状态分裂在 Figure 5A 逐副本展示，不把 3:3 当平衡布居。a2/a3 点估计正确，但 1.58 分差小于 2.46 combined-SE；报告连续证据，不新增自动“可分辨”阈值。

## S6. 软件对照与参考文献

软件能力与引用核查见 [PAPER_SOFTWARE_COMPARISON.md](PAPER_SOFTWARE_COMPARISON.md)，引文编号沿用正文。CPU/GPU PB 与多种端点分析工具均有先例；本文没有同输入同数值条件的跨 GPU PB 工具全成本实测，也不作最快/首次/通用筛选优越性结论。

## S7. 可复现性与可取得范围

执行入口、环境、快照和许可边界见 [PAPER_REPRODUCIBILITY.md](PAPER_REPRODUCIBILITY.md)。本地压缩包冻结当前源码及已有未提交修改，并附文件摘要；历史代码/环境如缺证据不追补成已知。精简包独立支持报告一致性、既有排序核对和图表复现；完整 MD/PBSA 再生成需要保留在项目中的大文件，尚未作公共外部归档。

既有完整报告复现（2026-11-02）为 24/24 命令成功、81 文件数值一致；11 月 6 日精简包验证结果以 [收尾记录](PAPER_CLOSEOUT_20261106.md) 为准。v0.3/v0.4 的 PPI 分析入口和独立产物见 S8，不包含在原精简包中。

## S8. MDM2–PMI：结构假设、评分基线与数值分辨率

来源：Li 2021 [12] 的 8 条同一竞争 SPR Kd（298.15 K、pH 7.4、150 mM NaCl）。使用 3EQS 模板，MODELLER 重原子建模、reduce 加氢、ff14SB/TIP3P；自由末端，PMI-M4 的末端保留推断身份。8 样本 ×2 起点 ×3 副本 ×20 ns；主评分沿用冻结的 1–20 ns 索引窗口，每副本 1900 帧。3EQS 缺 A25/B12；16 模型的既有几何审计未定位 v2.1 构建硬错误，14 模型条件性使用，P12Q 两模型保留姿态不确定性。另做的 3LNZ 全肽骨架起点 v21mx1 单列，不加入主评分的 6 副本。

### Table S9. 八候选主评分与配对基线

| 方法 | Spearman ρ | 起点/副本 bootstrap 95% 区间 | 双侧精确排列 p |
|---|---:|---|---:|
| JAXPBSA MD，1900 帧/副本 | 0.476 | 0.238 至 0.738 | 0.2431 |
| 最小化起点单帧 JAXPBSA | 0.571 | 0.214 至 0.810 | 0.1511 |
| JAXPBSA，同 Amber 的 5 帧/副本 | 0.762 | −0.024 至 0.810 | 0.0368 |
| Amber PB，同 5 帧/副本 | 0.357 | −0.214 至 0.762 | 0.3894 |
| Amber GB，同 5 帧/副本 | 0.429 | 0.071 至 0.762 | 0.2992 |

原主终点、方向及候选集合在 11 月 8 日读取标签前冻结。11 月 13 日新增分析是事后补充：20,000 次重采样，种子 20261113，配对双方共享起点和副本身份；Spearman 用平均秩，精确检验枚举标签排列。新增检验均为探索性，未校正多重比较，稀疏帧的较高点估计不替代主终点。MD−起点单帧的 Δρ=−0.095，配对区间 −0.429 至 +0.357；同帧 JAX−Amber PB 为 +0.405（−0.286 至 +0.619），JAX−Amber GB 为 +0.333（−0.381 至 +0.381）。起点基线只重抽起点，不添加虚构的副本噪声。

固定均值只重抽候选组成时，主评分 ρ 区间为 −0.425 至 1.000；去掉 PMI 后点估计为 0.214。完整八次逐候选剔除、退化抽样计数和全部 28 对的分差/SE/重采样频率均保留。此区间与起点/副本区间分别描述不同的不确定性，未包含未访问状态或实验误差；实验 ± 的 SD/SEM 含义未定义，不补造分布。

### Table S10. 七候选同帧数值敏感性

N1 为 7×2×3×19=798 帧，不含 P12Q。先取副本平均，再对六副本等权平均。

| 扰动相对各自参照 | 样本间修正跨度（kcal/mol） | 21 对中的次序反转 |
|---|---:|---:|
| h0.4 − 默认 | 1.410 | 3 |
| h0.35 − 默认 | 1.131 | 5 |
| 三个固定旋转，各对自身网格 variant 0 | 0.334–0.528 | 1–2 |
| 三组逐帧独立平移偏移，各对 variant 0 | 0.511–0.689 | 0–1 |

h0.35 加密修正主要在 C/R 部分，详见分项源表；h0.4 与 h0.35 非单调变化，h0.35 保持相对参照身份。旋转和平移的生成方式不同；19 个稀疏帧平均后的修正不外推为 1900 帧平均误差。五条双突变的实验跨度约 0.5 kcal/mol，精细排序受当前数值与采样分辨率限制。

![Figure S1. MDM2–PMI supplementary evaluation](../experiments/2026-11-13_ppi_closeout/ppi_evaluation.png)

Figure S1：A，冻结主评分的负值对实验 pKd，误差线为六副本 SE；B，共享起点/副本抽样的配对 Δρ 区间；C，同帧网格修正及副本 SE。主分析保持不变，补充分析均标明事后性质。

另修复诊断导出入口的文件局部时钟：未来输出采用 `(f+1)*dt_ps*frame_steps`，旧 48 副本的 96,000 行时间映射另存。旧诊断和几何数值未覆盖。冻结评分使用 `f*10 ps` 的索引时钟，比实际快照早 10 ps；原帧集合、定尺和评分均值保持原样。

完整报告：[PPI 当前评价与修复记录](../experiments/2026-11-13_ppi_closeout/report.md)。源表为同目录 `samples.csv`、`endpoints.csv`、`paired_comparisons.csv`、`candidate_composition.csv`、`leave_one_out.csv`、`sample_pairs.csv`、`numeric_*.csv`、`diagnostic_time_*.csv`；入口 `scripts/analyze_ppi_r4.py` 只读现有 CSV/JSON，不导入分子运行时。


### S8.1 BioEmu2 起点对照（2026-11-16 纳入稿件）

本对照沿用八条肽和现行准备、MD、主评分协议，只替换起点来源。BioEmu2 [13，见正文参考文献] 以 MDM2 25–109 和肽作为两条链输入，`structure` 模式、种子 0、不加接触条件，每样本生成 8 个结构，64/64 通过 physicality。按受体 CA 叠合后，以肽重原子两两 RMSD 的 medoid 为第一个起点，距它最远的结构为第二个起点；选择不使用实验标签或 PBSA 分数。每样本八结构的最大两两肽重原子 RMSD 为 0.733–0.996 Å（`representatives.csv`），因此这批生成结构的几何多样性有限。

生成结构补 C 端 OXT 后进入 reduce、finalize、既有 C2/C3 和 ff14SB/TIP3P 准备流程；His73/His96 统一为 HIE。16 个模型单列为 v21mb1/v21mb2，每模型三副本、每副本 20 ns。48/48 副本完成，按冻结 1–20 ns 索引窗口离线评分，每副本 1900 帧，共 91,200 帧，0 帧数值标记。它们不与 v21m1/v21m2 或 v21mx1 合并，也不增加在线开销或恢复性能的证据。

配对 MSA 服务的两条未完成请求（P12Q_L10A、PMI-M4）使用 query-only 配对缓存，其余样本的服务器配对结果同样只有查询序列；非配对 MSA 仍来自服务器。原缓存及这一处理记录保留在本批目录。生成记录的 `bioemu2_version` 为 null，未固定源码 revision 或 checkpoint 摘要。PMI 与晶体结构的可能训练重叠未审计，本对照按起点敏感性分析解释，不作结构预测的独立盲测或 P12Q 姿态的实验证实。

实验对照直接复用 R4 `endpoints()` 和 `boot()`，只将模型 ID 改为 v21mb1/v21mb2。pKd、评分方向、集合和终点沿用 2026-11-08 冻结口径：每次在每个候选内有放回抽 2 个起点，再在各起点内抽 3 个副本，20,000 次，种子 20261108。下表区间只包括起点和副本的抽样不确定性，未计候选组成、实验误差或未访问状态。旧起点行直接读取冻结 R4 终点文件，没有重算。复用冻结终点不改变本次比较的事后性质。

### Table S11. 新旧起点的 Spearman ρ（起点/副本 bootstrap 95% 区间）

| 评分 | 集合 | BioEmu2 v21mb1/v21mb2 | 原 R4 v21m1/v21m2 |
|---|---|---|---|
| JAXPBSA 1–20 ns | 全部 8 条 | 0.571（0.357 至 0.762） | 0.476（0.238 至 0.738） |
| JAXPBSA 1–20 ns | L10A 双突变 5 条 | 0.500（−0.100 至 0.700） | 0.700（0.200 至 0.700） |
| JAXPBSA 1–20 ns | 去掉 P12Q 的 7 条 | 0.679（0.429 至 0.893） | 0.500（0.214 至 0.821） |
| MD ΔSASA | 全部 8 条 | 0.619（0.429 至 0.810） | 0.405（0.238 至 0.762） |
| MD ΔSASA | L10A 双突变 5 条 | 0.200（−0.200 至 0.500） | 0.000（−0.200 至 0.600） |
| MD ΔSASA | 去掉 P12Q 的 7 条 | 0.750（0.464 至 0.893） | 0.393（0.286 至 0.821） |

全部八条上，两组 Kendall τ-b 都为 0.429，成对一致率都为 0.714（20/28）。新旧评分的 Spearman 为 0.952。两组点估计排序仅反转两对：PMI-M4 / PMI-L10A 由错到对，N8A_L10A / P12Q_L10A 由对到错。点估计 ρ 升高同时保留相同的成对正确数。

本轮没有计算新旧 Δρ 的区间或检验；两个边际区间的重叠不作为差异或等效性检验。BioEmu2 队列的 MD ΔSASA 点估计（0.619）高于主评分（0.571），但两种方法的差值也未直接检验。当前结果未建立换起点或 PBSA 相对该简单基线的排序增益。

### Table S12. 八候选的标签与新旧主评分均值

分数为六个副本均值的等权平均，单位 kcal/mol；ΔSASA 单位 Å²，定义为 SASA(C)−SASA(R)−SASA(L)。本表沿用源 CSV 精度。

| 候选 | Kd（nM） | 原 R4 主评分 | BioEmu2 主评分 | BioEmu2 MD ΔSASA |
|---|---:|---:|---:|---:|
| PMI | 2.7 | −61.409 | −63.218 | −1273.2 |
| PMI-L10A | 897.0 | −59.817 | −60.085 | −1205.4 |
| T1L_L10A | 123.0 | −58.950 | −59.173 | −1201.6 |
| A4L_L10A | 98.0 | −60.595 | −61.662 | −1267.1 |
| N8A_L10A | 229.0 | −56.852 | −58.538 | −1219.8 |
| S11M_L10A | 198.0 | −60.285 | −61.646 | −1249.5 |
| P12Q_L10A | 132.0 | −57.575 | −57.969 | −1196.0 |
| PMI-M4 | 31.6 | −59.751 | −61.437 | −1282.6 |

**未计算的控制：** 新结构未完成 1–10/10–20 ns 分窗汇总、Amber PB/GB、最小化起点单帧 PBSA、起点 ΔSASA/接触数或 N1 细网格敏感性。原队列的相应结果保留原适用范围，不替代这些缺失项；本次不声称新队列的 MD 相对单帧基线有增益、PB 数值已收敛或新旧起点等效。

来源：[本批运行与结果记录](../experiments/2026-11-14_ppi_bioemu2_starts/README.md)、[终点表](../experiments/2026-11-14_ppi_bioemu2_starts/stats/experiment_endpoints.csv)、[样本表](../experiments/2026-11-14_ppi_bioemu2_starts/stats/experiment_samples.csv)、[几何代表选择表](../experiments/2026-11-14_ppi_bioemu2_starts/representatives.csv)。原 R4 结果见 [冻结终点表](../experiments/2026-11-08_ppi_r4/stats/experiment_endpoints.csv)。已有统计入口 `experiments/2026-11-14_ppi_bioemu2_starts/compare_experiment.py` 读取 score summary/逐帧 CSV 和原 R4 结果；本轮稿件整理没有重跑它或修改冻结产物。
