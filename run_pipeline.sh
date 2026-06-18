#!/usr/bin/env bash
set -euo pipefail

# DPPO training pipeline: behavior cloning pre-training → DPPO fine-tuning.
#
# Usage:
#   ./run_pipeline.sh
#   ./run_pipeline.sh --env HalfCheetah-v4 --bc-epochs 200 --dppo-steps 1000000
#   ./run_pipeline.sh --demo-path expert_demos.pt
#   ./run_pipeline.sh --skip-bc --pretrained checkpoints/bc/bc_pretrained.pt

ENV="HalfCheetah-v4"
BC_EPOCHS=200
BC_ROLLOUTS=100
BC_LR=3e-4
DPPO_STEPS=1000000
DEMO_PATH=""
PRETRAINED=""
SKIP_BC=false
BC_DIR="./checkpoints/bc"
DPPO_DIR="./checkpoints/dppo"
EXTRA_BC_ARGS=""
EXTRA_DPPO_ARGS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --env)          ENV="$2"; shift 2 ;;
        --bc-epochs)    BC_EPOCHS="$2"; shift 2 ;;
        --bc-rollouts)  BC_ROLLOUTS="$2"; shift 2 ;;
        --bc-lr)        BC_LR="$2"; shift 2 ;;
        --dppo-steps)   DPPO_STEPS="$2"; shift 2 ;;
        --demo-path)    DEMO_PATH="$2"; shift 2 ;;
        --pretrained)   PRETRAINED="$2"; shift 2 ;;
        --skip-bc)      SKIP_BC=true; shift ;;
        --bc-dir)       BC_DIR="$2"; shift 2 ;;
        --dppo-dir)     DPPO_DIR="$2"; shift 2 ;;
        --bc-args)      EXTRA_BC_ARGS="$2"; shift 2 ;;
        --dppo-args)    EXTRA_DPPO_ARGS="$2"; shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

BC_CKPT="${PRETRAINED:-${BC_DIR}/bc_pretrained.pt}"

# ---- Stage 1: Behavior Cloning ----
if [ "$SKIP_BC" = false ]; then
    echo "=========================================="
    echo "Stage 1: Behavior Cloning Pre-training"
    echo "=========================================="

    BC_CMD="python train_bc.py env.name=${ENV} training.epochs=${BC_EPOCHS} training.lr=${BC_LR} data.num_rollouts=${BC_ROLLOUTS} logging.checkpoint_dir=${BC_DIR}"

    if [ -n "$DEMO_PATH" ]; then
        BC_CMD="${BC_CMD} data.demo_path=${DEMO_PATH}"
    fi

    if [ -n "$EXTRA_BC_ARGS" ]; then
        BC_CMD="${BC_CMD} ${EXTRA_BC_ARGS}"
    fi

    echo "Running: ${BC_CMD}"
    eval "${BC_CMD}"
    echo ""
    BC_CKPT="${BC_DIR}/bc_pretrained.pt"
fi

# ---- Stage 2: DPPO Fine-tuning ----
echo "=========================================="
echo "Stage 2: DPPO Fine-tuning"
echo "=========================================="

DPPO_CMD="python train_dppo.py env.name=${ENV} training.total_timesteps=${DPPO_STEPS} training.pretrained_path=${BC_CKPT} logging.checkpoint_dir=${DPPO_DIR}"

if [ -n "$EXTRA_DPPO_ARGS" ]; then
    DPPO_CMD="${DPPO_CMD} ${EXTRA_DPPO_ARGS}"
fi

echo "Running: ${DPPO_CMD}"
eval "${DPPO_CMD}"

echo ""
echo "=========================================="
echo "Pipeline complete."
echo "=========================================="
