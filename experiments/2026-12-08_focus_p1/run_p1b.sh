#!/bin/bash
# P1b：补 h_f 0.125（h_c 0.5）；粗层加密到 h_c 0.35 跑 h_f 0.1875、0.125，检验曲率波动是否来自粗层。按相位续跑。
cd /home/ruigengji/JAXPBSA/experiments/2026-12-08_focus_p1
HF_LIST=0.125 bash run_p1.sh p1_fulda
HC=0.35 HF_LIST="0.1875 0.125" bash run_p1.sh p1_fulda_hc0.35
