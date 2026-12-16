# Table 8 网格敏感性与直接等幅验证（2026-12-16）

依据 `docs/JAXPBSA_CLOSEOUT_20261216.md` A.3（另一窗口 2026-12-16 写的收尾计划，用户贴入本窗口）。脚本 `table8_grid.py`（说明见文件头）。
183（kasuga02，RTX 2080 Ti），fp64，tol 1e-8，MG；模型与网格约定同 `../2026-12-13_inverse_design/run_bd.py`。
代码版本：含 2026-12-15 sdh 逐元素缩并（`lower.py`），fp64 对论文数据所用版本的相对差 ≤ 3e-15（`../2026-12-15_pbcv_speed/README.md`）。

## 冒烟（S4，orig + shift_a；`smoke.log`、`table8_grid_smoke.json`，约 2 min）

| S4 | orig（原网格） | shift_a（坐标平移 (½,½,½)h，网格不动） |
|---|---:|---:|
| cos(g_C, g_RF)（投影） | −0.99973 | −0.99978 |
| ‖g_tot‖ / ‖g_C‖ | 2.82% | 2.76% |
| g_tot 与 g_C 方向夹角 | 54.8° | 48.6° |
| ΔE，PB 优化 δq（μ = 25，在 orig 上优化） | **−9.05** | **+0.17** |
| ΔE，等长库仑步（直接计算） | +0.76 | −0.34 |

- orig 复现 Table 8：ΔE −9.0507（原 −9.0507）、2.82%、54.8°；等长库仑步直接计算 +0.764，与原表二次插值 +0.76 一致。L-BFGS-B 重跑得到同一 δq（`dq_S4.npy`：第 0 行 δq_PB，第 1 行 δq_C）。
- 同一 δq 在半格平移的网格上，PB 优化步的能量变化由 −9.05 变为 +0.17，PB 与库仑两步的优劣反转。梯度方向统计（cos、范数比、夹角）在两种放置下接近。
- 读法：μ = 25 的 PB 耦合优化有相当部分是在利用单一网格放置的离散误差（δq 下 ΔE_Coul −143.6 与 ΔU_RF +134.6 大幅抵消，ΔU_RF 约 7% 的相位误差就足以抵掉 −9 的净收益）。Table 8 的 ΔE 两列不能按单网格数值作为物理结论。

## 全量（181 RTX 2080 Ti，用户 2026-12-16 原话："181 跑 别他妈183"）

`full.log` / `table8_grid_full.json`（S4 四种 + a6 接触三种；a6 接触 fine 在同进程 OOM，要一次分配 6.49 GiB），其余按 `run_rest.sh` 分进程：`table8_grid_a6c.json`（`--reuse-dq` 读 `dq_a6_contact.npy`）、`table8_grid_a6n.json`、`table8_grid_a6c_fine.json`、`table8_grid_a6n_fine.json`。12 格的溶剂态、参考态求解状态全为 0。

δq 固定为原网格（orig）上 μ = 25 优化的结果；"库仑步" = 等长、沿 −ĝ_C；ΔE 为总静电（库仑 + ΔU_RF），kcal/mol。

| 体系 | 网格 | cos(g_C, g_RF) | ‖g_tot‖/‖g_C‖ | 夹角 | ΔE，PB 优化步 | ΔE，库仑步 |
|---|---|---:|---:|---:|---:|---:|
| S4 | orig h 0.5（优化所用） | −0.99973 | 2.82% | 54.8° | −9.05 | +0.76 |
| | shift_a（½,½,½）h | −0.99978 | 2.76% | 48.6° | +0.17 | −0.34 |
| | shift_b（0.31,0.17,0.43）h | −0.99975 | 2.69% | 55.8° | −3.03 | +1.19 |
| | fine h 0.35（225×225×257） | −0.99982 | 2.76% | 42.6° | −4.41 | −0.97 |
| a6 rep02 接触 | orig | −0.99922 | 4.93% | 50.8° | −5.25 | −0.67 |
| | shift_a | −0.99944 | 4.18% | 51.2° | +0.86 | −0.25 |
| | shift_b | −0.99942 | 4.37% | 49.5° | −1.03 | −0.88 |
| | fine（321×321×257） | −0.99946 | 4.36% | 46.7° | −2.35 | −0.64 |
| a6 rep01 无接触 | orig | −0.99934 | 4.10% | 60.5° | −2.22 | −0.11 |
| | shift_a | −0.99961 | 3.57% | 49.5° | +0.69 | −0.48 |
| | shift_b | −0.99939 | 4.19% | 54.7° | −0.99 | −0.58 |
| | fine（321×321×321） | −0.99968 | 3.49% | 45.0° | −0.96 | −0.49 |

结论：
- **方向统计稳定**：12 格中 cos −0.9992 至 −0.9998，净梯度只剩库仑梯度的 2.7–4.9%，净梯度与库仑方向夹角 43–61°。"PB 改变电荷重排方向"在相位和网格加密下成立。
- **能量收益依赖网格放置**：同一 δq 在优化所用网格上 −9.05 / −5.25 / −2.22，换到未参与优化的放置上为 −4.41 至 +0.17（S4）、−2.35 至 +0.86（a6 接触）、−0.99 至 +0.69（a6 无接触）。半格平移时三个体系都变为正值，PB 步不再优于库仑步；任意平移与细网格下 PB 步仍低于库仑步。细网格保留原收益的约 49% / 45% / 43%。
- 所以 Table 8 的 ΔE 两列是在优化所用的单一网格放置上测的，含有对该放置离散误差的拟合，不能作为物理收益的大小。等长库仑步原表用二次插值，直接计算 +0.764 / −0.67 / −0.11 与原表一致。

## 正文改法（用户 2026-12-16 原话："好的开改"，已改稿）

按"保留单网格结果 + 加说明"（本窗口 2026-12-16 建议的第 1 种）：
- Table 8 题注加一句：ΔE columns are evaluated on the grid placement used for the optimization; Table SX re-evaluates the same δq on two shifted placements and a 0.35 Å grid.
- §3.4 第 282 行一段后加：On grid placements not used in the optimization, the same charge change gave −4.41 to +0.17 kcal/mol in S4 and −2.35 to +0.86 kcal/mol in the a6 frames; the direction statistics (cosine −0.9992 to −0.9998, angle 43–61°) were stable. The optimized gain therefore partly fits the discretization error of one grid placement.
- §4 第 314 行"These calculations … quantify the response of the discrete electrostatic energy"已有限定，可补"and their magnitude depends on grid placement"。
- SI 新增上表（Table SX）与脚本、JSON 链接。

已改：正文文首补订说明、§2.6 方法段末、§3.4 第 282 行段末、§4 第 314 行段、数据段、Table 8 题注（另注明直接计算的库仑步 +0.76/−0.67/−0.11 与插值相同）；SI 文首说明、F.4 与 Table F9。备份 `docs/archive/ONLINE_MMPBSA_PAPER_DRAFT_v0.8_20261216.md`、`docs/archive/ONLINE_MMPBSA_PAPER_SI_DRAFT_v0.6_20261216.md`。`experiments/2026-12-16_preprint/check.py` 复核：正文本地链接 51 个、SI 27 个均可读，Table 8 三行一致。
