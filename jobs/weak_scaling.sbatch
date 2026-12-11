#!/bin/bash
# Weak scaling: work per worker stays fixed (N = N0 x workers), so the ideal
# runtime is a flat line. Efficiency = T(1) / T(w). One repetition per job
# (REP comes from the environment). Submit once per rep and version:
#   for r in 1 2 3 4 5; do REP=$r sbatch jobs/weak_scaling.sbatch pool; done
#   for r in 1 2 3 4 5; do REP=$r sbatch jobs/weak_scaling.sbatch threads; done
# (Person 3 runs blas and Person 4 the technique from their own accounts.)
#
# Memory limits N0, not time: peak memory is about 16 bytes x N (losses plus
# the partition copy). With N0 = 3e7, 64 workers means N = 1.9e9, about 31 GB.
#SBATCH --job-name=var-weak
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
N0=${N0:-20000000}
ASSETS=${ASSETS:-40}
REP=${REP:-1}
CSV=results/weak_${VERSION}_${SLURM_JOB_ID}.csv

echo "node=$SLURMD_NODENAME job=$SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK version=$VERSION N0=$N0 rep=$REP"
# Node load at the start of the job, so outliers can be explained
cat /proc/loadavg
squeue -w $SLURMD_NODENAME
taskset -cp $$

for w in 1 2 4 8 16 32 64; do
  python run.py --version $VERSION --workers $w --n $(( N0 * w )) --assets $ASSETS \
        --rep $REP --csv $CSV
done

# CPU time, elapsed time and peak memory of this job, for the characterization
sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,TotalCPU,MaxRSS,NodeList
