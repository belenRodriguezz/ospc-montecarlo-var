# Monte Carlo VaR / ES of a Euro Stoxx 50 portfolio — OSPC Group Project (New Group 2)

What is the 99% one-day Value-at-Risk and Expected Shortfall of an equally
weighted portfolio of Euro Stoxx 50 stocks (EUR 1M)?

## Layout
```
mcvar/common.py          shared code: parameters, batches + seeds, simulation, VaR/ES
run.py                   command line entry point; versions: serial, threads, pool
tests.py                 correctness: closed form (normal case), all versions equal, sort vs partition
get_data.py              calibrate on Euro Stoxx 50 prices -> data/params.npz (run on laptop/Colab)
jobs/quick_test.sbatch   small test job (~1 min)
jobs/strong_scaling.sbatch   strong scaling, workers 1..32, 5 repetitions
analysis/make_figures.py every figure + table of the report -> results/figures/
analysis/amdahl.py       Amdahl fit and Karp-Flatt metric (used by make_figures.py)
analysis/plot_scaling.py first strong-scaling plot (superseded by make_figures.py)
results/                 raw CSVs (one row per run), logs, plots
```

## Quick start on the cluster (< 5 minutes)

On a fresh clone, use the course Python environment. Run these commands from a Linux shell on the course cluster:

```bash
git clone https://github.com/belenRodriguezz/ospc-montecarlo-var.git
cd ospc-montecarlo-var
export PATH="/data/software/envs/ospc/bin:$PATH"
mkdir -p results/logs
python -c 'import numpy, threadpoolctl'
python tests.py
python run.py --version pool --workers 2 --n 2000000
```

If the dependency check fails, create a virtual environment using the course interpreter, install the dependencies, and repeat the last two commands:

```bash
python -m venv --system-site-packages "$HOME/ospc-var-venv"
source "$HOME/ospc-var-venv/bin/activate"
python -m pip install numpy threadpoolctl
```

To run the small check as a Slurm job, submit it from the repo root with the same environment active:

```bash
sbatch jobs/quick_test.sbatch
```

The five-minute target is runtime for the small check, not setup or time in the Slurm queue. Check the job log under `results/logs/` for `ALL TESTS PASSED`, followed by output from the small serial, threads and pool runs. Ray has its own environment and small test in the Ray section below.

## Experiments on Slurm

Use a separate, disposable clone to rerun experiments. Several scripts write to fixed CSV paths, so rerunning in a working submission clone can mix new measurements with the published ones. Keep the published CSVs unchanged and use them to rebuild the submitted figures. Run the commands below from the experiment clone's root:

```bash
mkdir -p results/logs
```

These are benchmark jobs, not part of the five-minute check. The non-Ray benchmark scripts use the course Python at `/data/software/envs/ospc/bin`; the BLAS experiment also needs `threadpoolctl` importable from that interpreter. Several scripts request 64 CPUs. Make sure your account has all 64 available before submitting those jobs, including any CPUs reserved by Jupyter. Jobs that use 64 workers should not be submitted with a smaller CPU request. Wait for jobs to finish before submitting more if you are near the course limit; `squeue -u "$USER"` shows your jobs.

### Strong and weak scaling

The full strong-scaling workload is 1.1 billion scenarios and 50 assets, using synthetic parameters. The weak-scaling workload starts at 20 million scenarios per worker and grows with the worker count, keeping 50 assets. Each script runs one repetition per job. Submit each example for both `pool` and `threads` and for `REP` values 1 through 5, in groups that fit your Slurm limits. Strong scaling includes a serial baseline in each job.

```bash
REP=1 N=1100000000 ASSETS=50 sbatch jobs/strong_scaling.sbatch pool
REP=1 N0=20000000 ASSETS=50 sbatch jobs/weak_scaling.sbatch pool
```

The Ray benchmark uses the command in the Ray section below. The BLAS-only comparison, oversubscription check and thread batch-size sweep use the smaller 100-million-scenario, 50-asset workload:

```bash
N=100000000 ASSETS=50 sbatch jobs/blas_scaling.sbatch
N=100000000 ASSETS=50 sbatch jobs/oversub.sbatch
N=100000000 ASSETS=50 sbatch jobs/threads_batch.sbatch
```

### Overhead, calibration and profiling

The overhead job measures process startup, batch-size effects and overhead from moving results. The other jobs cover serial workload sizing, runtime stages, system calls and process/memory behavior. Submit only the jobs you need:

```bash
N=10000000 sbatch jobs/overhead.sbatch
sbatch calibrate.sbatch
sbatch jobs/profile.sbatch
sbatch jobs/stage_study.sbatch
sbatch jobs/strace_serial.sbatch
sbatch jobs/pool8-50assets.sbatch
sbatch jobs/pool8-htop.sbatch
```

Logs are under `results/logs/`, raw CSVs are under `results/`, and some profiling jobs write to job-specific subfolders under `results/`. Tools such as `strace` and node names such as `julia` are specific to the course cluster.

## Figures and tables

From the repository root, use the committed CSVs to rebuild the submitted figures. The plotting tools need NumPy, pandas, SciPy, Matplotlib and tabulate. In your Python environment, install the missing packages and run:

```bash
python -m pip install numpy pandas scipy matplotlib tabulate
python analysis/amdahl.py
python analysis/make_figures.py
```
| figure | tables | from |
|---|---|---|
| `strong_scaling.png` | `strong_scaling`, `serial_baselines` | `strong_*.csv`, `blas_*.csv` |
| `weak_scaling.png` | `weak_scaling` | `weak_*.csv` |
| `time_breakdown.png` | `time_breakdown` | `strong_*.csv` (t_setup / t_simulate / t_quantile) |
| `overhead.png` | `overhead_startup`, `overhead_batchsize`, `data_movement` | `overhead_*.csv` |
| `oversubscription.png` | `oversubscription` | `oversub_bt*.csv` |
| `amdahl.png` | `amdahl_fit`, `karp_flatt` | strong-scaling medians |
| `business_value.png` | `business_value` | strong-scaling medians |
| — | `runs_by_job` (one line per Slurm job: node, reps, load) | all CSVs |

Every table is saved as `.csv` and `.md` with median, min, max, IQR and the
number of runs. Speedup is always against the serial median of the **same
Slurm job** (same node, same load); Ray (job 38398) has no serial run in its
job, so it uses the serial runs of the same node and size (column `baseline`).
No run is ever removed: outliers are kept and explained in the report.
`python analysis/amdahl.py` runs a self-check of the Amdahl/Karp-Flatt code.

## Design notes
- **Random streams**: the scenarios are split into batches of `--batch-size`;
  each batch gets its own stream from `SeedSequence(seed).spawn(...)`. The
  streams depend on the batch index, not on the worker, so all versions and
  all worker counts simulate exactly the same scenarios. Results are gathered
  in batch order, so the order in which workers finish does not matter.
- **BLAS threads** are set to 1 in every version (`run.py`, top of file, and
  in the job scripts), so worker threads/processes and OpenBLAS threads do not
  oversubscribe the cores.
- **Memory**: workers return only the loss vector (8 bytes per scenario).
  Peak per worker ≈ 2 × batch_size × assets × 8 bytes (64 MB with defaults).
- **Timing**: setup (parameters, Cholesky, seeds), simulation (parallel part)
  and quantile (gather + VaR/ES, serial part) are timed separately.
- **Quantile**: `--method partition` (np.partition, O(n), default) or
  `--method sort` (O(n log n)). VaR is identical; ES can differ in the last
  digits because the tail is summed in a different order.

## Generative AI
We used Claude (Anthropic) and Instinct to help draft and troubleshoot parts of the code and prepare project documentation. Our prompts focused on implementation, testing, and how to run the experiments. We reviewed and tested the code and checked the reported results against the measurements from the course cluster.

## Ray version (additional technique)

Ray runs simulation batches as tasks instead of using a process pool. Workers read shared model inputs from Ray's object store.

From the repository root on the course cluster, create the environment once. If you already have this environment with Ray installed, reuse it.

    /data/software/envs/ospc/bin/python -m venv --system-site-packages "$HOME/ospc-ray-venv"
    "$HOME/ospc-ray-venv/bin/python" -m pip install "ray==2.60.1"

Run the correctness test and a small example:

    "$HOME/ospc-ray-venv/bin/python" test_ray.py
    "$HOME/ospc-ray-venv/bin/python" run.py --version ray --workers 2 --n 2000000 --assets 50

To reproduce the full strong-scaling experiment from job 38398 (1.1 billion scenarios, 50 assets, 1 to 32 workers, five repeats):

    mkdir -p results/logs
    N=1100000000 ASSETS=50 sbatch --cpus-per-task=62 --nodelist=julia --mem=48G --time=03:30:00 jobs/ray_scaling.sbatch

The original run used synthetic model parameters and took about 2 h 10 min, excluding queue time. The 3 h 30 min above is the requested time limit. This benchmark is separate from the quick test.

The original results are in `results/strong_ray.csv`. Each new job writes a separate `results/strong_ray_<job_id>.csv`. Ray startup is recorded as `ray_init` in the Slurm log. If your Ray environment is elsewhere, set `RAY_PYTHON` to its Python executable when submitting the job.