#!/bin/bash
#SBATCH --job-name=stage1_bidirectional_dmd
#SBATCH --nodes=4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=128
#SBATCH --mem=1440G
#SBATCH --output=stage1_bidirectional_dmd_output/stage1_bidirectional_dmd.out
#SBATCH --error=stage1_bidirectional_dmd_output/stage1_bidirectional_dmd.err
#SBATCH --exclusive

set -euo pipefail

SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
DISTILLATION_ROOT="${DISTILLATION_ROOT:-${SUBMIT_DIR}}"
LTX2_ROOT="$(cd "${DISTILLATION_ROOT}/../.." && pwd)"

cd "${DISTILLATION_ROOT}"
echo "Working dir: $(pwd)"
mkdir -p stage1_bidirectional_dmd_output

# Common distributed env
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export TORCH_NCCL_ENABLE_MONITORING="${TORCH_NCCL_ENABLE_MONITORING:-0}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton_cache_${SLURM_PROCID:-0}}"

# Config
if [[ $# -gt 0 && "${1:0:1}" != "-" ]]; then
    CONFIG_PATH="$1"
    shift
else
    CONFIG_PATH="/mnt/home/zhouw.jerry2017/OmniForcing/LTX-2/packages/ltx-distillation/configs/stage1_bidirectional_dmd.yaml"
fi

export HF_HOME=/mnt/data/huggingface
export HF_DATASETS_CACHE="/tmp/hf_datasets_${SLURM_JOB_ID:-local}_${SLURM_PROCID:-0}"
mkdir -p "${HF_DATASETS_CACHE}"
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/home/shared-bin/local/usr/lib/aarch64-linux-gnu:$CUDA_HOME/lib64"
export CUDACXX="$CUDA_HOME/bin/nvcc"

source ~/miniconda3/bin/activate
conda activate omniforcing

export PYTHONPATH="${DISTILLATION_ROOT}/src:${LTX2_ROOT}/packages/ltx-causal/src:${LTX2_ROOT}/packages/ltx-core/src:${LTX2_ROOT}/packages/ltx-pipelines/src${PYTHONPATH:+:${PYTHONPATH}}"

# Distributed settings from Slurm
NPROC_PER_NODE="${NPROC_PER_NODE:-${NUM_GPUS:-${SLURM_GPUS_ON_NODE:-8}}}"
NNODES="${NNODES:-${SLURM_JOB_NUM_NODES:-1}}"
NODE_RANK="${NODE_RANK:-${SLURM_PROCID:-0}}"

if [ -n "${SLURM_JOB_NODELIST:-}" ]; then
    nodes=( $(scontrol show hostnames "${SLURM_JOB_NODELIST}") )
    MASTER_ADDR="${MASTER_ADDR:-${nodes[0]}}"
else
    MASTER_ADDR="${MASTER_ADDR:-localhost}"
fi
MASTER_PORT="${MASTER_PORT:-29500}"

NUM_CPUS="${NUM_CPUS:-${SLURM_CPUS_PER_TASK:-128}}"
export OMP_NUM_THREADS=$((NUM_CPUS / NPROC_PER_NODE))

TOTAL_GPUS=$((NPROC_PER_NODE * NNODES))

echo "========================================================"
echo "Stage 1: Bidirectional DMD Distillation (Slurm)"
echo "========================================================"
echo "Config:        $CONFIG_PATH"
echo "Nodes:         $NNODES  |  GPUs/Node: $NPROC_PER_NODE  |  Total: $TOTAL_GPUS"
echo "Node Rank:     $NODE_RANK"
echo "Master:        $MASTER_ADDR:$MASTER_PORT"
echo "========================================================"

srun torchrun \
    --nnodes="$NNODES" \
    --nproc_per_node="$NPROC_PER_NODE" \
    --node_rank="$NODE_RANK" \
    --rdzv_backend=c10d \
    --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
    -m ltx_distillation.train_distillation \
    --config_path "$CONFIG_PATH" \
    "$@"
