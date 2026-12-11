#!/bin/bash
# Strong scaling: fixed N, workers 1..64, one repetition per job (REP comes
# from the environment). One row per run in the CSV. Submit once per rep:
#   for r in 1 2 3 4 5; do REP=$r sbatch jobs/strong_scaling.sbatch pool; done
#   for r in 1 2 3 4 5; do REP=$r sbatch jobs/strong_scaling.sbatch threads; done
#
# 64 CPUs in Slurm = 32 physical cores x 2 hardware threads (our max), so the
# jump from 32 to 64 workers shows the hardware-thread effect.
#SBATCH --job-name=var-strong
#SBATCH --cpus-per-task=64
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=results/logs/%x_%j.out

# Activate the course Python environment here if needed (see Blackboard instructions)
cd "$SLURM_SUBMIT_DIR"
set -e
export PATH=/data/software/envs/ospc/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

VERSION=${1:-pool}
N=${N:-100000000}
ASSETS=${ASSETS:-40}
REP=${REP:-1}
CSV=results/strong_${VERSION}_${SLURM_JOB_ID}.csv

echo "node=$SLURMD_NODENAME job=$SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK version=$VERSION N=$N rep=$REP"
# Node load at the start of the job, so outliers can be explained
cat /proc/loadavg
squeue -w $SLURMD_NODENAME
# Core placement: two workers sharing one physical core below 32 workers
# would distort the results
taskset -cp $$
lscpu -e

# Serial baseline inside the same job, so speedup is against the same node
python run.py --version serial --workers 1 --n $N --assets $ASSETS --rep $REP \
      --csv results/strong_serial_${SLURM_JOB_ID}.csv
for w in 1 2 4 8 16 32 64; do
  python run.py --version $VERSION --workers $w --n $N --assets $ASSETS \
        --rep $REP --csv $CSV
done

# CPU time, elapsed time and peak memory of this job, for the characterization
sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,TotalCPU,MaxRSS,NodeList
