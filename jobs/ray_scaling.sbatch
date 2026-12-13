#!/bin/bash
# Ray strong scaling: fixed N, workers 1..32, 5 repetitions.
#SBATCH --job-name=var-ray
#SBATCH --cpus-per-task=62
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=results/logs/%x_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="${RAY_PYTHON:-$HOME/ospc-ray-venv/bin/python}"
if [[ ! -x "$PY" ]]; then
  printf 'Ray Python not found: %s. See the Ray setup in README.md.\n' "$PY" >&2
  exit 1
fi

N=${N:-100000000}
ASSETS=${ASSETS:-50}
CSV="results/strong_ray_${SLURM_JOB_ID}.csv"

printf 'node=%s job=%s cpus=%s version=ray N=%s assets=%s\n' \
  "$SLURMD_NODENAME" "$SLURM_JOB_ID" "$SLURM_CPUS_PER_TASK" "$N" "$ASSETS"
for rep in 1 2 3 4 5; do
  for w in 1 2 4 8 16 32; do
    "$PY" run.py --version ray --workers "$w" --n "$N" --assets "$ASSETS" --rep "$rep" --csv "$CSV"
  done
done
sacct -j "$SLURM_JOB_ID" --format=JobID,Elapsed,TotalCPU,MaxRSS,NodeList