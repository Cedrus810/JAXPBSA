# R1 静态清单：真实取代对（BRD4 / Hou α-thrombin）

日期：2026-12-15（JST）。只读盘点，没有做任何分子计算（无 MD/PB/对接/RDKit MCS）。

目的（R1）：把正文 Table 8 的配体电荷梯度（固定构象下，Coulomb + PB 反应场对配体部分电荷的梯度；正文 `docs/ONLINE_MMPBSA_PAPER_DRAFT.md` §3.4 与第 314 行的局限 "Predicting affinity changes would also require chemically realizable substitutions and conformational sampling"）投影到同系列配体之间的真实化学差异上，在已有 MD 帧上平均，再与实验 ΔΔG 比较。本目录只回答：哪些配体对能用，输入都在哪里。

## 产物

- `inventory.csv`：每行一个配体对（12 行），ΔΔG 记为 B − A。列包括化学差异、是否为共享母核上的取代、实验值及来源、现有 MM/PBSA 分差、净电荷、原子数、原子名映射情况、prmtop/配体文件/轨迹/逐帧分数路径、副本 × 帧数、注意事项、优先级。
- `build_inventory.py`：从下列 csv 读实验值和现有分数，拼出 `inventory.csv`（数字不手抄）；化学差异和注意事项是本次读文件后写进去的文字。

## 读过的来源

- `docs/BRD4_HOU_EXECUTION_HANDOFF.md`（§2、§3、§7.4–§7.12）、`docs/BRD4_5_REPREP_PLAN_20261101.md`、`TODO.md`、`RESULTS.md` §20.6、§20.9–§20.10
- 包 `experiments/2026-10-17_small_molecule_benchmark/`（下称"包"）：
  - `manifests/{brd4_measurements,brd4_inputs,hou2011_table_s1,hou_inputs,hou_thrombin_selection}.csv`
  - `sources/brd4/README.md`、`sources/brd4/{mol2,sdf}/ligand-*.{mol2,sdf}`、`sources/brd4/amber/BRD4-*.prmtop`
  - `sources/hou2011/ccd/*.cif`（SMILES）、`sources/hou2011/supporting_information.txt`（Table S1）
  - `reports/brd4_statistics_20261101_v2/{samples_default,label_verification_20261102,brd4_8_components}.csv`
  - `reports/hou_sampling_20261030_verified/samples.csv`、`reports/hou_sampling_replaced_20261030.csv`
  - `brd4_5_alprazolam_20261101/`（manifests、prepared、md、scores）
  - 各副本 `md/.../repNN/{status.json,analysis/frame_times.csv}`、`setup/setup_record.json`
- `experiments/2026-12-13_inverse_design/run_bd.py`（`load_a6`）、`experiments/2026-12-06_paper_a6/{frames.json,README.md}`

## 可用对数

| 系列 | 候选对 | 共享母核上的取代 | 有定量 ΔΔG | 建议首轮 |
|---|---:|---:|---:|---|
| BRD4 Picaud 2013（RVX-208/RVX-OH） | 1（B1） | 1 | 1 | B1 |
| BRD4 BMC 2012（阿普唑仑/BzT-7） | 1（B2） | 0（环原子 C→N，按名字可映射） | 1 | B2 |
| BRD4 Vidler 2013（8a / 2-氨基类似物） | 1（B3） | 1 | 0（截尾） | 只做符号检查 |
| BRD4 跨论文苯二氮䓬（5/9、7/9） | 2（B4、B5） | 0 | 2 | 否 |
| Hou a1–a4 苯并[b]噻吩 | 6（H1–H6） | 6（2–5 处改动） | 6 | H1、H2 |
| Hou a5/a7 | 1（H7） | 0（子结构） | 1 | 否 |

BRD4 其余配体（3、4、10）各来自不同论文和骨架，没有同系列伙伴；a6（阿加曲班）没有同骨架伙伴。Hou 其他组（avidin b1–b7、neuraminidase、CCP、P450cam、penicillopepsin）在包里只有 Table S1 记录，没有 prmtop 和轨迹，本次不列入。avidin b1–b3（生物素 / 2′-亚氨基生物素 / 脱硫生物素）化学上是典型的单点取代，但要从准备做起。

## 首轮建议（按优先级）

1. **B1 BRD4-6 → BRD4-8**（RVX-208 → RVX-OH，对位 –OCH2CH2OH → –OH）：唯一一个同篇论文、同 ITC 方案、单位点、共享母核、重原子名直接对应的对。ΔΔG_exp = −1.15 kcal/mol；现有 MM/PBSA 分差为 +3.49，次序与实验相反，P2 已把这个差主要归到 Coulomb+PB。所以这是电荷梯度投影最直接的检验对象。
2. **H1 a3 → a2**（6-H → OH；2-位苯基 → 吡啶基）：Hou 系列里改动最小的一对，两处都近似等排（+O、CH→N），净电荷同为 +2。ΔΔG_exp = −1.16，现有分差 −1.58（同号）。
3. **B2 BRD4-5 → BRD4-7**（七元环 CH2 → N–CH3）：同篇、同 ITC 方案，ΔΔG_exp = −0.76，现有分差 −2.93（同号）。改动在环骨架上，不是严格的取代，但 prmtop 原子名只有 CAK/NAK、ClAB/ClA 不同。必须用阿普唑仑重准备包。
4. **H2 a3 → a4**（CH2 → C=O 连接；3-位苯基 → 吡啶基）：两处，ΔΔG_exp = +1.24，现有分差 +1.67（同号）；a3/a4 受体拓扑逐原子相同。
5. （仅符号）B3 BRD4-1 → BRD4-2：H → NH2 单点，但实验是截尾值，BRD4-1 起点来自对接。

Hou a1–a4 的 6 对 ΔΔG 绝对值更大（1.2–4.7），但除 H1、H2 外都在 3 处以上，而且 a1、a3、a4 有姿态切换和大副本极差（见注意事项）。

## 载入约定（沿用 `run_bd.py` 的 `load_a6`）

对每个配体、每个副本：
- `setup/setup_record.json` → `n_solute_atoms`、`ligand_local_idx = [l0, l1)`、`prmtop`；
- 电荷：`setup/system.xml` 反序列化后 `extract_nonbonded(system).charge[:n_solute]`；
- 半径：`assign_radii(AmberPrmtopFile(prmtop).topology, "mbondi2", atom_indices=range(n))`；
- 坐标：`md.load_frame(repNN/analysis/solute_dry.dcd, frame, top=repNN/analysis/solute_dry.pdb).xyz[0] * 10`（Å）；
- `rec_idx = [0, l0)`，`lig_idx = [l0, l1)`。

BRD4 和 Hou 的 setup 目录都有 `system.xml` 与 `setup_record.json`，结构与 a6 相同，可以直接套用。BRD4-5 要指向 `brd4_5_alprazolam_20261101/md/brd4/BRD4-5/alprazolam_gaff_fix/`。帧号与时间的对应在 `analysis/frame_times.csv`；逐帧旧分数（e_coul_rl、ΔG_PB 等）在 `inventory.csv` 的 frame_scores 列。

现有帧：BRD4 每条 3 副本 × 500 帧（(0,5] ns，每 10 ps）；Hou 每条 6 副本 × 1000 帧（(0,10] ns，每 10 ps）。42 + 33 个副本都已核对：`status.json` 中 chunk 跑满，`frame_times.csv` 帧数齐全，`solute_dry.dcd` 存在。

## 本次核对到的事实（只读 prmtop 文本）

- BRD4 十条（含阿普唑仑包）的受体 2035 个原子：电荷与原子名逐个相同。
- Hou a1/a3/a4 的受体 4615 个原子逐个相同；**a2 的 prmtop 第 96 号残基是 HID，a1/a3/a4 是 HIE**（reduce 判定不同），在 rep01 第 0 帧离配体重原子约 19 Å。a2 与其他三条比时，受体电荷有这一处不同。
- B1：两者共有的重原子在两份 prmtop 中的 AM1-BCC 电荷差，最大是 O3 −0.151 e，芳环 C 在 ±0.03–0.04 e，其余 ≤0.006 e。H 名字相同但所连原子不同（例如 H8 在 6 里连 O4，在 8 里连 O3）。

## 未解决问题

1. **原子映射**：只有 B1（重原子）和 B2（重原子，除 CAK/NAK、Cl 名）能按名字对应；H 一律要按所连重原子重新映射。Hou a1–a4 的原子按 CCD 顺序命名，同名不代表同一位置（例如 a2 的 N1 在 a3 对应位置叫 C14），必须按图或坐标映射。本次按要求没有跑 MCS。
2. **投影怎么定义**：A、B 原子数不同（B1 差 7 个，H1 相同，H2 差 2 个，B2 差 2 个）。"化学差异向量"如何定义要先定：只取共享原子上的 Δq，还是把消失/新增原子按 q→0 处理。现有梯度只对 A 的已有原子有定义。
3. **两端都取帧，还是只用 A 的轨迹**：每条配体都有自己的轨迹，可以在 A、B 两边的帧上各算一次梯度。BRD4-8 有单向漂移，a3/a4 有姿态切换，用哪一侧的帧，结论可能不同。
4. **实验值**：Hou 的值只有 Table S1 的 ΔG，原始 Ki 与测定条件未找到（查过 `supporting_information.txt`、`manifests/hou2011_table_s1.csv`、`hou2011_table_s1` 的来源字段）。BRD4 的 SEM 字段实为 ΔH 误差（label_verification）。BRD4-1/2 只有截尾值。
5. **样本量**：有定量值、改动又小的对只有 4 个（B1、B2、H1、H2），只能逐对描述，不够做相关统计。
6. **网格**：现有 Hou 分数用默认网格，未证明收敛（正文 §3.5）；电荷梯度的网格与相位敏感性（正文 §3.4 已指出）同样适用于这里。

## R1 计算设计（2026-12-15，Claude 定，用户可推翻）

用户原话（2026-12-15）："其他的 R1 开始慢慢干"。针对上面未解决问题 2、3：
- **量**：与正文 Table 8 相同的总静电结合能 E = ΔE_Coul(R–L) + ΔU_RF，对配体电荷的梯度 g = ∂E/∂q_L（`make_energy_force` 的 `dE_dq`，复合物 − 受体 − 配体三态）。另算只含库仑的 g_C。
- **投影**：只在 A、B 共有的原子上取 Δq = q_B − q_A，δ = g·Δq（一阶，线性电荷路径）。只在一侧存在的原子不进投影，对应部分记为残差（= 现有 MM/PBSA 分差 − 投影），单列报告。
- **两端取帧**：A 的帧上算 g_A·Δq，B 的帧上算 g_B·Δq，再取平均（两点梯形，即线性电荷路径上的两点 TI）。两侧分别报告，不合并副本：每侧给副本均值 ± SE。
- **比较对象**：PB 投影与库仑投影各自对 ΔΔG_exp 的符号，以及它们与现有 MM/PBSA 分差 Coulomb+PB 部分的比例。只有 4 对，只做逐对描述，不做相关统计。
- **顺序**：先做 B1（重原子按名字对应，H 按所连重原子映射），183 上每副本取 10 帧冒烟一次；再按 H1、B2、H2 的顺序做，Hou 的原子映射按坐标与键图。
- **网格**：沿用各体系现有评分网格（默认 0.5/0.25 Å），在报告里注明正文 §3.4 已指出的网格相位敏感性；不在 R1 里另扫网格。

## B1 冒烟结果（2026-12-15，183 2080 Ti）

`r1_b1.py`（`--side A`、`--side B` 各一个进程，`--side combine` 合并；同进程两侧原子数不同会重新编译，2080 Ti 显存不够，第一次运行 OOM）。每侧 3 副本 × 10 帧（均匀取），立方网格 193³ h 0.5 Å，两侧共用，每帧坐标平移到网格中心；全部帧 `grad_valid` 为真；每侧约 83 s。输出 `out_b1/b1.json`、`side_{A,B}.json`。

共有原子 41 个；Δq 最大的是 O3 −0.151 e（醚 O → 羟基 O），芳环 C ±0.03–0.04 e。A 独有 8 个（O4、C14、C15 与其 H，即 –CH2CH2OH 尾），B 独有 1 个（O3 上的 H）。设计补充（Claude 定）：只在一侧存在的原子在本侧帧上做电荷开关（A 侧 Δq = −q_A，B 侧 Δq = +q_B），单侧完整估计 = 共有项 + 本侧独有项。

| 侧 | 共有 PB | 独有 PB | PB 合计 | 共有库仑 | 独有库仑 | 库仑合计 |
|---|---:|---:|---:|---:|---:|---:|
| A（BRD4-6 帧） | +0.146 ± 0.008 | +0.190 ± 0.014 | +0.34 | +3.70 ± 0.40 | +4.89 ± 0.65 | +8.58 |
| B（BRD4-8 帧） | −0.077 ± 0.018 | +0.259 ± 0.131 | +0.18 | −2.72 ± 0.57 | +6.23 ± 1.98 | +3.50 |

（kcal/mol，副本均值 ± SE。只含共有原子的两点梯形：PB +0.035 ± 0.010，库仑 +0.49 ± 0.35。）

读法（限本冒烟规模、一阶线性电荷路径、固定构象、h 0.5 Å 单网格）：
- 6 → 8 的电荷变化在 PB 下只给 +0.2 – +0.3 kcal/mol 的一阶静电变化；库仑单独给 +3.5 – +8.6，去溶剂化抵消了 90% 以上。
- 实验 ΔΔG = −1.15（8 更强）；现有 MM/PBSA 分差 +3.49，P2 分项把它主要归到 Coulomb+PB。固定构象的电荷路径只解释其中约 0.2–0.3，所以现有分差里的 Coulomb+PB 差主要来自两条轨迹的构象 / 姿态不同（BRD4-8 有 +2.5 kcal/mol 单向漂移），不是电荷本身。这一点还要用同帧分项（现有 `frames.csv` 的 e_coul_rl、ΔG_PB）核对。
- 共有项在两侧符号相反（+0.146 对 −0.077），说明梯度随构象变化明显，一阶两点估计的误差不小。

### 同帧分项核对（2026-12-15，只读现有 `scores/default/brd4/BRD4-{6,8}/mobley_amber/rep0{1,2,3}/frames.csv`）

用户 2026-12-15 原话："可以 做一下"。每条 3 副本 × 500 帧，副本均值 ± SE（kcal/mol）：

| 项 | BRD4-6 | BRD4-8 | 8 − 6 | 固定构象电荷路径（B1 冒烟，A 侧 / B 侧） | 剩余（构象 + 腔体） |
|---|---:|---:|---:|---:|---:|
| ΔE_Coul (R–L) | −19.11 ± 1.37 | −4.26 ± 1.04 | **+14.85 ± 1.72** | +8.58 / +3.50 | +6.3 / +11.4 |
| ΔG_PB | +31.95 ± 0.86 | +21.65 ± 1.11 | −10.30 ± 1.40 | — | — |
| Coul + PB | +12.83 ± 0.54 | +17.39 ± 0.19 | **+4.55 ± 0.57** | +0.34 / +0.18 | ≈ +4.2 / +4.4 |
| ΔE_LJ | −31.09 ± 0.09 | −32.16 ± 0.35 | −1.07 ± 0.36 | | |
| ΔG_SA | −3.46 ± 0.04 | −3.45 ± 0.03 | +0.01 ± 0.05 | | |
| ΔG_MM/PBSA | −21.72 ± 0.55 | −18.23 ± 0.23 | +3.49 ± 0.59 | | |

- 库仑项同一物理量（ε_in 均为 1，`jaxpbsa/pb/energy.py:35`）：两条轨迹的库仑差 +14.85，其中固定构象电荷变化只占 +3.5 – +8.6，其余 +6 – +11 来自两条轨迹的构象 / 姿态不同。
- PB 项模型不同（现有评分 binary 表面、C/R 0.5 + L 0.25 Å 网格；冒烟 spl4、h 0.5 单网格），"剩余"一列只是量级：Coul + PB 的差 +4.55 里，电荷路径约 +0.2 – +0.3，其余约 +4.2 – +4.4 来自构象与 –CH2CH2OH 尾去掉后介电腔变化（后者不在电荷路径里，没有单独算）。
- 10 帧子集（冒烟所用帧号）的 8 − 6：Coul + PB +5.97、总分 +3.31，与 500 帧（+4.55、+3.49）同号同量级。
- 前后半段：BRD4-8 的 Coul + PB 16.49 → 18.29、总分 −19.12 → −17.33，即执行交接 §7.7 所说的单向漂移；BRD4-6 前后半段差 < 0.7。
- 结论（限 B1）：现有 MM/PBSA 把 6/8 排反（+3.49 对实验 −1.15），主要来自 Coul + PB 的 +4.55；这 +4.55 中电荷本身只贡献约 5%，主体是构象差（含 BRD4-8 的漂移）和腔体变化。要区分后两者，可在 BRD4-6 的帧上把尾部原子删掉（同时去电荷与半径）直接重算 ΔG_PB，再与 BRD4-8 自己帧上的值比较。
