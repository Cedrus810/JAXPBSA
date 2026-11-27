#!/usr/bin/env bash
# BioEmu2 起点（README.md）：8 样本 × v21mb1/v21mb2 × 3 副本 × 20 ns，strip，再按 2026-10-11 包的规则对 1–20 ns 每帧评分
# （protocol §2.1：每 10 ps 一帧，冻结的 OnlineMMPBSA 默认设置）。入口脚本不改，全部用 --packet 指向本目录。
# 由 2026-11-07_ppi_cterm_control/run_control.sh 改来：只改了目录、模型（两个）和默认样本。
# prep（C2）与 setup（C3）已在 183 冒烟时完成，这里有记录就跳过。
# GPU 选择与 run_control.sh 相同（PBS 未设 CUDA_VISIBLE_DEVICES 时挑空卡；设了列表时取第 GPU_SLOT 个）。
# 可续跑：重新运行即跳过已完成的阶段/chunk/帧。
#
#   PY=/home/ruigengji/miniforge3/envs/openmm_dev/bin/python SAMPLES="PMI PMI-L10A" GPU_SLOT=1 bash run_bioemu.sh
set -euo pipefail
: "${PY:?set PY to the openmm_dev python}"
J=/home/ruigengji/JAXPBSA
N=$J/experiments/2026-11-14_ppi_bioemu2_starts
SAMPLES="${SAMPLES:-PMI PMI-L10A T1L_L10A A4L_L10A N8A_L10A S11M_L10A P12Q_L10A PMI-M4}"
MODELS="${MODELS:-v21mb1 v21mb2}"
REPS="${REPS:-01 02 03}"
GPU_SLOT="${GPU_SLOT:-1}"
TAG=$(echo "$SAMPLES" | tr ' ' '_')
mkdir -p "$N/logs"
exec >> "$N/logs/run_bioemu_${TAG}.log" 2>&1
cd "$J"

echo "== start host $(hostname) $(date -Is) pid $$ samples $SAMPLES slot $GPU_SLOT OMP ${OMP_NUM_THREADS:-unset} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  BUSY=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | tr -d ' ' | sort -u)
  GPU=""; k=0
  while IFS=, read -r idx uuid; do
    uuid=$(echo "$uuid" | tr -d ' ')
    if [ -z "$BUSY" ] || ! grep -qx "$uuid" <<< "$BUSY"; then
      k=$((k + 1)); if [ "$k" -eq "$GPU_SLOT" ]; then GPU=$(echo "$idx" | tr -d ' '); break; fi
    fi
  done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)
  if [ -z "$GPU" ]; then echo "no GPU without compute processes"; exit 1; fi
  export CUDA_VISIBLE_DEVICES=$GPU
elif [[ "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
  # PBS already lists the allocated GPUs (yayoi08 2026-11-07: "0,1"); take the GPU_SLOT-th of
  # them so that two drivers do not share one card (job 24803 ran both on GPU 0)
  IFS=, read -r -a LIST <<< "$CUDA_VISIBLE_DEVICES"
  if [ "$GPU_SLOT" -gt "${#LIST[@]}" ]; then echo "GPU_SLOT $GPU_SLOT > ${#LIST[@]} GPUs in $CUDA_VISIBLE_DEVICES"; exit 1; fi
  export CUDA_VISIBLE_DEVICES="${LIST[$((GPU_SLOT - 1))]}"
fi
echo "== using CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

for M in $MODELS; do for S in $SAMPLES; do
  echo "== [$S/$M] prep + setup (skip when done) $(date -Is)"
  "$PY" scripts/prep_peptide_sample.py --packet "$N" --sample "$S" --model-id "$M" --protocol v2.1
  "$PY" scripts/run_peptide_md.py setup --packet "$N" --sample "$S" --model-id "$M" --platform CUDA --device-index 0
done; done

for M in $MODELS; do for S in $SAMPLES; do
  for R in $REPS; do
    RID="${S}_${M}_rep${R}"
    REP="$N/md/$S/$M/rep$R"
    echo "== [$RID] run $(date -Is)"
    "$PY" scripts/run_peptide_md.py run --packet "$N" --run-id "$RID" --platform CUDA --device-index 0 \
        --prod-ns 20 --dcd-ps 10
    if grep -qs '"frames_total": 2000' "$REP/analysis/diagnostics_summary.json"; then
      echo "== [$RID] strip already covers 2000 frames"
    else
      echo "== [$RID] strip $(date -Is)"
      "$PY" scripts/strip_peptide_replica.py --packet "$N" --run-id "$RID" --diag-stride 1 --dry-stride 1
    fi
  done
done; done

for M in $MODELS; do for S in $SAMPLES; do
  for R in $REPS; do
    RID="${S}_${M}_rep${R}"
    echo "== [$RID] score 1-20 ns $(date -Is)"
    "$PY" scripts/score_peptide_replica.py --packet "$N" --run-id "$RID" --start-ns 1 --end-ns 20 \
        --stride 1 --out "$N/scores_1_20/$S/$M/rep$R"
  done
done; done
echo "== all done $(date -Is)"
