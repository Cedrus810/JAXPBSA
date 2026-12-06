# JAXPBSA 3.0：误差分项报告（ErrorReport）

2026-12-05 · 用户原话："可以顺着这个慢慢做"（未完成清单第 6 项，Claude 建议排在 egg-box 之后）。依据总稿 §16.4："ErrorReport 分离网格离散误差、有限计算域误差、电荷映射/平滑边界偏差、primal residual、adjoint residual、浮点误差、低秩近似误差。能证明上界的项目返回 bound；只能估计的项目返回 estimate 与方法。避免将不同来源的误差在缺乏依据时按独立随机误差合成。"

`Engine.error_report(system, components=...)`：每一项都返回 `{"kind": "estimate" | "not_computed", "method": …, "dE": kJ/mol, "dF_rms": kJ/mol/nm, "dF_max": kJ/mol/nm}`，**不合成总误差**。

| 分项（§16.4） | 方法 | 代价 | kind |
|---|---|---|---|
| primal residual | 同一网格用 tol/100 重解，取能量与力的差 | 2 次求解 | estimate |
| 网格离散：噪声 | `eggbox_report`（n 个亚格点平移）的 E_std、F_noise | 2n 次求解 | estimate |
| 网格离散：分辨率 | 同一盒子用 2h 网格重算，取差 | 2 次小网格求解 | estimate（2h 的误差，通常大于 h 的误差） |
| 有限计算域 / 边界 | 边界模型 sdh ↔ mdh 互换（zero 边界时换成 sdh），取差 | 2 次求解 | estimate（边界模型敏感度，不是对无穷远的误差） |
| 浮点 | fp64 ↔ fp32 互换，取差 | 2 次求解 | estimate |
| 平滑界面偏差 | 不在每次调用里算（需要多档 w 和很细的网格），给出 M05 的实测关系与出处 | — | not_computed |
| adjoint residual | 包络力不需要伴随求解；HVP 切线残差见 `hvp_report` | — | not_computed |
| 低秩近似 | Engine 不用低秩 | — | not_computed |

验证：各分项与手动构造相同配置的 Engine 结果一致；primal residual 一项随 tol 变紧而变小。
