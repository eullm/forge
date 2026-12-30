#!/bin/bash
# One GPU step of the retriever bench (scripts/retrieval_bench.py): an
# embedding model's vectors and timings, or one shard of a reranker's scores.
#
#   RB_ARGS="embed --out $WORK/eval/retrievers --embedder Qwen/Qwen3-Embedding-4B ..." \
#       sbatch forge/scripts/leonardo/sbatch_retrieval_bench.slurm
#
# One GPU, 8 cores, 120 GB, two hours: the largest model (an 8B in bf16,
# 16 GB) and its batches fit one A100 of 64 GB many times over. The steps
# are resumable: a rerank shard that reaches the time limit carries on in
# the same job run again (the plan queues a second run behind each).
# RB_ARGS is read by the shell, so a glob in it (the legislation files)
# expands here. The CPU steps (heads, report) run on the serial partition
# with --wrap (plans/2026-12-30-retrievers.sh), not with this file.
#
# Settable: RB_ARGS (required), RB_REPO (default: the checkout this file was
# submitted from).
#
#SBATCH --job-name=eullm-rb
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
SELF="$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null |
        sed -n 's/.*Command=\([^ ]*\).*/\1/p' | head -1)"
if [ -n "${RB_REPO:-}" ]; then
    REPO="$RB_REPO"
elif [ -n "$SELF" ] && [ -f "$SELF" ]; then
    REPO="$(cd "$(dirname "$SELF")/../../.." && pwd)"
else
    REPO="${EULLM_REPO:-$WORK/forge}"
fi
export EULLM_REPO="$REPO"
# shellcheck disable=SC1091
source "$REPO/forge/scripts/leonardo/env.sh"
[ -n "${RB_ARGS:-}" ] || { echo "[bench] RB_ARGS is required" >&2; exit 1; }
echo "[bench] repo   $REPO"
echo "[bench] commit $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?')"
echo "[bench] args   $RB_ARGS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1
# shellcheck disable=SC1091
source "$REPO/forge/scripts/leonardo/heartbeat.sh"
heartbeat_start
# shellcheck disable=SC2086
python "$REPO/forge/scripts/retrieval_bench.py" $RB_ARGS
