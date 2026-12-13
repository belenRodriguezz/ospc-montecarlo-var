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
```bash
git clone <repo-url> && cd <repo>
mkdir -p results/logs
python tests.py                                      # correctness checks
python run.py --version pool --workers 2 --n 2000000 # tiny run
sbatch jobs/quick_test.sbatch                        # same, as a batch job
```

## Experiments
```bash
sbatch jobs/strong_scaling.sbatch pool
sbatch jobs/strong_scaling.sbatch threads
squeue -u $USER                       # watch the queue
python analysis/make_figures.py       # after the jobs finish -> results/figures/
```
Change the problem size with `N=200000000 sbatch jobs/strong_scaling.sbatch pool`.

## Figures and tables
`python analysis/make_figures.py` (about 10 s, no cluster needed) reads every
`results/**/*.csv` and rebuilds everything in `results/figures/`:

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
Parts of the initial code were drafted with Claude (Anthropic) and reviewed /
tested by the team. (Complete in the format required by the syllabus.)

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