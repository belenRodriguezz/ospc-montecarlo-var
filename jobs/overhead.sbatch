#!/bin/bash
# Overhead experiments:
#   1. Pool start-up cost: create a ProcessPoolExecutor, run one empty task
#      per worker and shut it down (overhead.py, 5 repetitions).
#   2. Unit (batch) size: pool with 32 workers at fixed N and batch sizes
#      1e4..1e7. Too small means scheduling overhead; too big means idle
#      workers at the end. This justifies our chunk size.
#   3. Data movement: same N for serial and pool, so the t_quantile columns
#      can be compared directly (the workers send back 8 x N bytes; the
#      difference is the transfer cost).
# Submit: sbatch jobs/overhead.sbatch
#SBATCH --job-name=var-overhead
#SBATCH --cpus-per-task=64
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=results/logs/%x_%j.out

# Activate the course Python environment here if needed (see Blackboard instructions)
cd "$SLURM_SUBMIT_DIR"
set -e
export PATH=/data/software/envs/ospc/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

N=${N:-10000000}
ASSETS=40

echo "node=$SLURMD_NODENAME job=$SLURM_JOB_ID cpus=$SLURM_CPUS_PER_TASK"
cat /proc/loadavg

# 1. Pool start-up overhead
python overhead.py results/overhead_startup.csv

# 2. Unit size sweep: pool with 32 workers, fixed N, growing batch sizes
for bs in 10000 100000 1000000 10000000; do
  python run.py --version pool --workers 32 --n $N --assets $ASSETS \
        --batch-size $bs --rep 1 --csv results/overhead_batchsize.csv
done

# 3. Data movement: serial against pool at the same N
python run.py --version serial --workers 1 --n $N --assets $ASSETS --rep 1 \
      --csv results/overhead_serial.csv
python run.py --version pool --workers 32 --n $N --assets $ASSETS --rep 1 \
      --csv results/overhead_pool.csv

sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,TotalCPU,MaxRSS,NodeList
