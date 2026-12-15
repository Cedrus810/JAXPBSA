"""R1 静态清单：从已有 csv 读实验值/现有分数，拼出 inventory.csv。只读，不做分子计算。"""
import csv
from pathlib import Path

P = Path("/home/ruigengji/JAXPBSA/experiments/2026-10-17_small_molecule_benchmark")
ALP = P / "brd4_5_alprazolam_20261101"

brd4_meas = {r["sample"]: r for r in csv.DictReader(open(P / "manifests/brd4_measurements.csv"))}
brd4_inp = {r["sample"]: r for r in csv.DictReader(open(P / "manifests/brd4_inputs.csv"))}
brd4_score = {r["sample"]: r for r in csv.DictReader(open(P / "reports/brd4_statistics_20261101_v2/samples_default.csv"))}
hou_s1 = {r["sample_id"]: r for r in csv.DictReader(open(P / "manifests/hou2011_table_s1.csv"))}
hou_inp = {r["sample"]: r for r in csv.DictReader(open(P / "manifests/hou_inputs.csv"))}
hou_score = {r["sample"]: r for r in csv.DictReader(open(P / "reports/hou_sampling_20261030_verified/samples.csv"))
             if r["cohort"] == "all6_0_10"}
alp_inp = next(csv.DictReader(open(ALP / "manifests/brd4_inputs.csv")))

def brd4(s):
    if s == "BRD4-5":
        md = ALP / "md/brd4/BRD4-5/alprazolam_gaff_fix"
        return dict(
            prmtop=alp_inp["prmtop"],
            lig_files=f"{ALP}/prepared/brd4/BRD4-5/alprazolam_gaff_fix/ligand.prmtop; ligand_gaff.mol2（原子名已被 antechamber 改成 C1…N4，以 complex_solv.prmtop 的原子名为准）; ligand_in.sdf",
            md=f"{md}/rep0{{1,2,3}}/analysis/solute_dry.{{dcd,pdb}}; setup: {md}/setup/{{setup_record.json,system.xml}}",
            scores=f"{ALP}/scores/default/brd4/BRD4-5/alprazolam_gaff_fix/rep0{{1,2,3}}/frames.csv（h0.4 同构于 scores/h0.4/…）",
            n_atoms=alp_inp["n_ligand_atoms"], q=alp_inp["ligand_charge"])
    md = P / f"md/brd4/{s}/mobley_amber"
    i = s.split("-")[1]
    return dict(
        prmtop=brd4_inp[s]["prmtop"],
        lig_files=f"{P}/sources/brd4/mol2/ligand-{i}.mol2; {P}/sources/brd4/sdf/ligand-{i}.sdf",
        md=f"{md}/rep0{{1,2,3}}/analysis/solute_dry.{{dcd,pdb}}; setup: {md}/setup/{{setup_record.json,system.xml}}",
        scores=f"{P}/scores/default/brd4/{s}/mobley_amber/rep0{{1,2,3}}/frames.csv（h0.4: {P}/scores/h0.4/brd4/{s}/mobley_amber/…）",
        n_atoms=brd4_inp[s]["n_ligand_atoms"], q=brd4_inp[s]["ligand_charge"])

def hou(s):
    md = P / f"md/hou/{s}/ph74_gaff2"
    rec = {"a1": "；a1 rep05 用离线恢复 " + f"{P}/scores/window10_default/hou/a1/ph74_gaff2/rep05/frames.csv",
           "a3": "；a3 rep01/rep02 用离线恢复 " + f"{P}/scores/window10_default/hou/a3/ph74_gaff2/rep0{{1,2}}/frames.csv"}.get(s, "")
    return dict(
        prmtop=hou_inp[s]["prmtop"],
        lig_files=f"{P}/prepared/hou/{s}/ph74_gaff2/{{ligand_gaff2.mol2,ligand.frcmod,ligand_in.sdf}}; CCD {P}/sources/hou2011/ccd/{hou_inp[s]['ligand_residue']}.cif",
        md=f"{md}/rep0{{1..6}}/analysis/solute_dry.{{dcd,pdb}}; setup: {md}/setup/{{setup_record.json,system.xml}}",
        scores=f"在线 {md}/rep0{{1..6}}/online/pbsa_from_chunk_{{0000,0050}}.csv{rec}",
        n_atoms=hou_inp[s]["n_ligand_atoms"], q=hou_inp[s]["ligand_charge"])

BRD4_SRC = f"{P}/manifests/brd4_measurements.csv；原文核对 {P}/reports/brd4_statistics_20261101_v2/label_verification_20261102.csv"
HOU_SRC = f"{P}/manifests/hou2011_table_s1.csv（= Hou 2011 SI Table S1，{P}/sources/hou2011/supporting_information.txt；S1 引文 1 = Chirgadze et al. 2000）"
BRD4_SCORE_SRC = f"{P}/reports/brd4_statistics_20261101_v2/samples_default.csv（3 副本 × (0,5] ns，默认网格）"
HOU_SCORE_SRC = f"{P}/reports/hou_sampling_20261030_verified/samples.csv cohort=all6_0_10（6 副本 × (0,10] ns，默认网格）"

rows = []
def add(pid, target, series, A, B, diff, pure, nsites, expA, expB, assay, src, ddg, scA, scB, ssrc, info, mapping, caveat, prio):
    rows.append(dict(
        pair_id=pid, target=target, series=series, ligand_A=A, ligand_B=B,
        chem_difference_B_vs_A=diff, pure_substitution_shared_core=pure, n_changed_sites=nsites,
        exp_A=expA, exp_B=expB, exp_unit_assay=assay, exp_source=src,
        ddG_exp_B_minus_A_kcal_mol=ddg,
        existing_score_A=scA, existing_score_B=scB,
        existing_score_B_minus_A=(f"{float(scB) - float(scA):+.2f}" if scA and scB else ""),
        existing_score_source=ssrc,
        ligand_net_charge_A=f"{float(info[A]['q']):+.3f}", ligand_net_charge_B=f"{float(info[B]['q']):+.3f}",
        n_ligand_atoms_A=info[A]["n_atoms"], n_ligand_atoms_B=info[B]["n_atoms"],
        atom_name_mapping=mapping,
        prmtop_A=info[A]["prmtop"], prmtop_B=info[B]["prmtop"],
        ligand_files_A=info[A]["lig_files"], ligand_files_B=info[B]["lig_files"],
        md_frames_A=info[A]["md"], md_frames_B=info[B]["md"],
        frame_scores_A=info[A]["scores"], frame_scores_B=info[B]["scores"],
        replicas_x_frames_A=info[A]["rf"], replicas_x_frames_B=info[B]["rf"],
        caveats=caveat, priority=prio))

info = {}
for s in ["BRD4-1", "BRD4-2", "BRD4-5", "BRD4-6", "BRD4-7", "BRD4-8", "BRD4-9"]:
    info[s] = brd4(s); info[s]["rf"] = "3 × 500 帧（(0,5] ns，每 10 ps）"
for s in ["a1", "a2", "a3", "a4", "a5", "a7"]:
    info[s] = hou(s); info[s]["rf"] = "6 × 1000 帧（(0,10] ns，每 10 ps）"

def e(s): return brd4_meas[s]["experimental_dg_kcal_mol"]
def h(s): return hou_s1[s]["experimental_dg_kcal_mol"]
def bsc(s): return f"{float(brd4_score[s]['score']):.3f}" if brd4_score[s]["score"] else ""
def hsc(s): return f"{float(hou_score[s]['mean']):.3f}"
def dd(a, b): return f"{float(b) - float(a):+.2f}"

ITC_PNAS = "ΔG kcal/mol；ITC（ITC200, 15 °C, 50 mM HEPES pH 7.5, 150 mM NaCl；PNAS 2013 SI Tables S2/S3）；SEM 字段实为 ΔH 误差"
ITC_BMC = "ΔG kcal/mol；ITC（VP-ITC, 15 °C, 50 mM HEPES pH 7.4, 150 mM NaCl；BMC 2012 Table 1）；SEM 字段实为 ΔH 误差"
ITC_X = "ΔG kcal/mol；均为 ITC 15 °C、HEPES pH 7.4、150 mM NaCl、295 rpm，但来自两篇论文（BMC 2012 / Nature 2010）"
HOU_ASSAY = "ΔG kcal/mol；Hou 2011 Table S1 转录值；底层测定类型/条件未核实（包内未找到原始 Ki）"

add("B1", "BRD4(1)", "Picaud 2013 PNAS（RVX-208 系列）", "BRD4-6", "BRD4-8",
    "苯环对位 –O–CH2CH2–OH → –OH（RVX-208 → RVX-OH）；喹唑啉酮母核与 3,5-二甲基苯基不变",
    "yes", "1", e("BRD4-6"), e("BRD4-8"), ITC_PNAS, BRD4_SRC, dd(e("BRD4-6"), e("BRD4-8")),
    bsc("BRD4-6"), bsc("BRD4-8"), BRD4_SCORE_SRC, info,
    "重原子名直接对应：8 的 24 个重原子名在 6 中全有，6 多出 C14/C15/O4（prmtop 核对）。H 名字相同但所连原子不同（如 H8 在 6 是 O4–H、在 8 是 O3–H；H10 之后编号错位），H 须按所连重原子映射。prmtop 共有重原子电荷差：O3 −0.151 e，芳环 C ±0.03–0.04 e，其余 ≤0.006 e",
    "BRD4-8 三副本都有约 +2.5 kcal/mol 的单向漂移（执行交接 §7.7）；现有分数次序与实验相反，P2 分项把 6/8 差主要归到 Coulomb+PB（brd4_8_components.csv）；BRD4-6 副本极差 1.75；两者残基名都是 1K0，只能按样本 ID 区分；受体 2035 原子电荷与名称逐个相同（本次 prmtop 核对）",
    "1")
add("B2", "BRD4(1)", "Filippakopoulos 2012 BMC（苯二氮䓬/苯并三氮䓬）", "BRD4-5", "BRD4-7",
    "七元环 CH2（CAK）→ N–CH3（NAK + C23）：阿普唑仑 → BzT-7（苯二氮䓬 → 苯并三氮䓬）；8-Cl、6-苯基、三唑并环不变",
    "no（环骨架原子 C→N 并加甲基；其余母核共享）", "1（环原子替换 + 甲基）", e("BRD4-5"), e("BRD4-7"), ITC_BMC, BRD4_SRC,
    dd(e("BRD4-5"), e("BRD4-7")), bsc("BRD4-5"), bsc("BRD4-7"), BRD4_SCORE_SRC, info,
    "prmtop 重原子名基本共享（上游 CCD 式命名）：只有 CAK↔NAK、ClAB↔ClA 不同，C23 为 7 独有；H 名重新编号，须按所连重原子映射。注意阿普唑仑包里的 ligand_gaff.mol2 原子名已被改成 C1…N4，以 complex_solv.prmtop 为准",
    "BRD4-5 必须用阿普唑仑重准备包（brd4_5_alprazolam_20261101）；主包 md/brd4/BRD4-5 是 5,6-二氢阿普唑仑，身份错误，不能用。阿普唑仑由二氢形式的上游姿态删 H 得到（setup 配体重原子最大位移 1.27 Å），AmberTools 24.8，与上游版本不同（BRD4_5_REPREP_PLAN §8）；BRD4-5 副本极差 1.78、BRD4-7 1.06",
    "2")
add("B3", "BRD4(1)", "Vidler 2013 J Med Chem（虚拟筛选）", "BRD4-1", "BRD4-2",
    "三唑并[1,5-a]嘧啶 C2 位 H → NH2（8a → 2-氨基类似物 4；C12H10N4 → C12H11N5）",
    "yes", "1", brd4_meas["BRD4-1"]["label"], brd4_meas["BRD4-2"]["label"],
    "AlphaScreen 截尾：1 在 250 µM 无活性，2 在 250 µM 抑制 31%（原文；维护者写 32%）", BRD4_SRC,
    "不可算（截尾，只能定性说 2 ≥ 1）", bsc("BRD4-1"), bsc("BRD4-2"), BRD4_SCORE_SRC, info,
    "原子名不共享（openbabel 命名，顺序不同），需按图映射",
    "BRD4-1 起点为 docking（无共晶）；无定量实验值，不能进 ΔΔG 回归，只能做符号检查",
    "4（仅定性）")
add("B4", "BRD4(1)", "苯二氮䓬类，跨论文（BMC 2012 vs Nature 2010）", "BRD4-5", "BRD4-9",
    "多处不同：稠合苯环 → 二甲基噻吩、Cl 从母核移到 6-位苯环对位、7 元环上加 CH2COOtBu（JQ1）；按 mol2 元素组成与 JQ1 已知结构判断，未逐原子比对",
    "no", "≥3（含骨架环替换）", e("BRD4-5"), e("BRD4-9"), ITC_X, BRD4_SRC, dd(e("BRD4-5"), e("BRD4-9")),
    bsc("BRD4-5"), bsc("BRD4-9"), BRD4_SCORE_SRC, info,
    "原子名部分为 CCD 式命名，未核对重合程度", "不是单点取代，不适合首轮；BRD4-5 用阿普唑仑包", "5（不建议）")
add("B5", "BRD4(1)", "苯二氮䓬类，跨论文（BMC 2012 vs Nature 2010）", "BRD4-7", "BRD4-9",
    "多处不同：同 B4，另有三氮䓬 N–CH3 → CH（未逐原子比对）",
    "no", "≥3", e("BRD4-7"), e("BRD4-9"), ITC_X, BRD4_SRC, dd(e("BRD4-7"), e("BRD4-9")),
    bsc("BRD4-7"), bsc("BRD4-9"), BRD4_SCORE_SRC, info,
    "未核对", "不是单点取代，不适合首轮", "5（不建议）")

AL = "a1–a4 受体都是同一 MODELLER 补建序列，受体原子 4615 个"
HIS = "a2 受体 prmtop 第 96 号残基为 HID，a1/a3/a4 为 HIE（reduce 判定不同；该残基在 rep01 第 0 帧距配体重原子约 19 Å），所以 a2 与其他三条的受体电荷不完全相同"
A3 = "a3：6 副本中 4 个后半段配体 RMSD ≥ 4.8 Å（离开起点姿态），副本极差 15.0；rep01/rep02 分数为离线恢复；补建 loop 距配体 5.9 Å；无晶体水"
A4 = "a4：rep02–04 后半段 4.4–6.5 Å、rep05 3.7 Å，LJ 与 elec 抵消（RESULTS §20.6/§20.9）；无晶体水"
A1 = "a1：rep01 偏离其余副本（−37.7 vs −27.4…−31.0），rep05 分数为离线恢复；保留 113–119 个晶体水"
A2 = "a2：去掉一个与补建 loop 冲突的晶体水 B593；保留晶体水"
HMAP = "原子名不共享（CCD 顺序命名，如 a2 的 N1 在 a3 对应位置叫 C14），需按图/坐标映射（本次未做）"
COMMON = "配体按 pH 7.4 建模为 +2（两个吡咯烷 N 质子化；Hou 原文为中性）；实验值为 Hou Table S1 转录，底层测定未核实"

add("H1", "α-thrombin", "Hou a1–a4 苯并[b]噻吩（Chirgadze 2000）", "a3", "a2",
    "苯并噻吩 6-H → 6-OH；2-位芳环 苯基 → 吡啶-3-基（环 CH → N，位于醚氧邻位）",
    "yes", "2", h("a3"), h("a2"), HOU_ASSAY, HOU_SRC, dd(h("a3"), h("a2")), hsc("a3"), hsc("a2"), HOU_SCORE_SRC, info,
    HMAP, "; ".join([COMMON, AL, HIS, A3, A2]), "1")
add("H2", "α-thrombin", "Hou a1–a4 苯并[b]噻吩（Chirgadze 2000）", "a3", "a4",
    "3-位连接 CH2 → C=O；3-位芳环 苯基 → 吡啶-3-基（环 CH → N）",
    "yes", "2", h("a3"), h("a4"), HOU_ASSAY, HOU_SRC, dd(h("a3"), h("a4")), hsc("a3"), hsc("a4"), HOU_SCORE_SRC, info,
    HMAP, "; ".join([COMMON, AL + "，a3/a4 受体电荷与名称逐个相同（本次 prmtop 核对）", A3, A4]), "2")
add("H3", "α-thrombin", "Hou a1–a4 苯并[b]噻吩（Chirgadze 2000）", "a2", "a4",
    "6-OH → H；2-位芳环 吡啶基 → 苯基；3-位连接 CH2 → C=O；3-位芳环 苯基 → 吡啶基（吡啶位置对调）",
    "yes（4 处）", "4", h("a2"), h("a4"), HOU_ASSAY, HOU_SRC, dd(h("a2"), h("a4")), hsc("a2"), hsc("a4"), HOU_SCORE_SRC, info,
    HMAP, "; ".join([COMMON, HIS, A2, A4]), "3")
add("H4", "α-thrombin", "Hou a1–a4 苯并[b]噻吩（Chirgadze 2000）", "a3", "a1",
    "6-H → 6-OH；3-位苄基对位 –O–CH2CH2–吡咯烷 → –CH2–吡咯烷，并在间位加 Br",
    "yes（3 处，含连接链缩短）", "3", h("a3"), h("a1"), HOU_ASSAY, HOU_SRC, dd(h("a3"), h("a1")), hsc("a3"), hsc("a1"), HOU_SCORE_SRC, info,
    HMAP, "; ".join([COMMON, A3, A1, "a1 起点有 113–119 个晶体水而 a3 没有"]), "3")
add("H5", "α-thrombin", "Hou a1–a4 苯并[b]噻吩（Chirgadze 2000）", "a2", "a1",
    "2-位芳环 吡啶基 → 苯基；3-位苄基对位 –O–CH2CH2–吡咯烷 → –CH2–吡咯烷，并在间位加 Br",
    "yes（3 处）", "3", h("a2"), h("a1"), HOU_ASSAY, HOU_SRC, dd(h("a2"), h("a1")), hsc("a2"), hsc("a1"), HOU_SCORE_SRC, info,
    HMAP, "; ".join([COMMON, HIS, A2, A1]), "3")
add("H6", "α-thrombin", "Hou a1–a4 苯并[b]噻吩（Chirgadze 2000）", "a4", "a1",
    "6-H → OH；3-位连接 C=O → CH2；3-位芳环 吡啶基 → 苯基；对位 –O–CH2CH2–吡咯烷 → –CH2–吡咯烷；间位加 Br",
    "yes（≥5 处）", "≥5", h("a4"), h("a1"), HOU_ASSAY, HOU_SRC, dd(h("a4"), h("a1")), hsc("a4"), hsc("a1"), HOU_SCORE_SRC, info,
    HMAP, "; ".join([COMMON, A4, A1]), "5（不建议）")
add("H7", "α-thrombin", "Hou a5–a7（不同骨架）", "a5", "a7",
    "苄脒（a5）是 NAPAP（a7）的 4-脒基苯基子结构；a7 另有 D-Phe–Gly–萘磺酰–哌啶酰胺，属片段增长而非取代",
    "no（子结构/片段增长）", "—", h("a5"), h("a7"), HOU_ASSAY, HOU_SRC, dd(h("a5"), h("a7")), hsc("a5"), hsc("a7"), HOU_SCORE_SRC, info,
    "a5 的 18 个原子大致可映射到 a7 的脒基苯基部分（未核对）",
    "两者净电荷均 +1（脒基）；a5 rep04 偏离（elec 8.5 vs 2–4.5）；1DW* 受体与 1D3* 不同；与电荷梯度投影的前提（同一骨架上的小改动）不符", "5（不建议）")

out = Path(__file__).with_name("inventory.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print(out, len(rows))
