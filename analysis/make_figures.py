"""Rebuild every figure and table of the report from the raw CSVs.

    python analysis/make_figures.py

Reads results/**/*.csv (one row per run, written by run.py and overhead.py)
and writes everything to results/figures/:

  figures                              tables (CSV + Markdown)
  strong_scaling.png                   strong_scaling
  weak_scaling.png                     weak_scaling
  time_breakdown.png                   time_breakdown
  overhead.png                         overhead_startup, overhead_batchsize,
                                       data_movement
  oversubscription.png                 oversubscription
  amdahl.png                           amdahl_fit, karp_flatt
  business_value.png                   business_value
                                       runs_by_job (one line per Slurm job)

Rules (from the team plan):
  * Speedup is always computed against the serial median from the SAME job,
    so both numbers come from the same node under the same load. When a job
    has no serial run (Ray, job 38398), the serial runs from the same node
    and problem size are used, and the table says so (baseline column).
  * Every configuration is summarised by median, min, max, IQR and the number
    of runs. Nothing is dropped: outliers stay in the data and are explained
    in the report.
"""
import glob
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import ScalarFormatter

from amdahl import amdahl_speedup, fit_amdahl, karp_flatt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "figures"

# Full-size workload of the final experiments (Person 2): 1.1e9 scenarios,
# 50 assets. The BLAS version was only run at 1e8 (it does not scale, a full
# run per worker count would have taken hours).
FULL_N, FULL_ASSETS = 1_100_000_000, 50
WORKERS = [1, 2, 4, 8, 16, 32, 64]
AMDAHL_MAX_P = 32          # fit on physical cores only (64 = hardware threads)

COLORS = {"pool": "#2a78d6", "threads": "#eb6834", "ray": "#eda100",
          "blas": "#7b5ea7", "serial": "#555555"}
LABELS = {"pool": "process pool", "threads": "threads", "ray": "Ray",
          "blas": "multithreaded BLAS (N=1e8)"}
STAGES = [("t_setup", "setup (serial)", "#9aa5b1"),
          ("t_simulate", "simulate (parallel)", "#2a78d6"),
          ("t_quantile", "gather + quantile (serial)", "#eb6834")]


# ------------------------------------------------------------------ loading
def experiment_of(path):
    """Name of the experiment a CSV belongs to, from its file name."""
    name = Path(path).stem
    for prefix in ("strong", "weak", "oversub", "overhead", "threads_batch",
                   "blas", "calib", "prof", "strace", "pool8"):
        if name.startswith(prefix):
            return prefix
    return "other"


def load_runs():
    frames = []
    for f in sorted(glob.glob(str(RES / "**" / "*.csv"), recursive=True)):
        if Path(f).parent == OUT:
            continue
        d = pd.read_csv(f)
        if "version" not in d.columns:       # overhead_startup.csv has its own format
            continue
        d["file"] = str(Path(f).relative_to(ROOT))
        d["experiment"] = experiment_of(f)
        m = re.search(r"oversub_bt(\d+)", f)
        d["blas_threads"] = int(m.group(1)) if m else 1
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["job_id"] = df["job_id"].astype(str)
    # blas_strong.csv and blas_serial.csv are one strong-scaling experiment
    df.loc[df.experiment == "blas", "experiment"] = "strong"
    return df


# ------------------------------------------------------------- statistics
def iqr(x):
    return x.quantile(0.75) - x.quantile(0.25)


def summarise(df, keys, col="t_total"):
    """median, min, max, IQR and number of runs of `col` per configuration."""
    g = df.groupby(keys)[col]
    return g.agg(median="median", min="min", max="max", iqr=iqr,
                 runs="count").reset_index()


def attach_serial_baseline(runs, serial):
    """Add t_serial (median serial time of the same job) to every run.

    Fallback, only when the job has no serial run: median of the serial runs
    on the same node with the same problem size."""
    key = ["n_scenarios", "n_assets", "batch_size"]
    by_job = serial.groupby(key + ["job_id"]).t_total.median().rename("t_serial_job")
    by_node = serial.groupby(key + ["node"]).t_total.median().rename("t_serial_node")
    out = (runs.join(by_job, on=key + ["job_id"])
               .join(by_node, on=key + ["node"]))
    out["baseline"] = np.where(out.t_serial_job.notna(), "same job", "same node")
    out["t_serial"] = out.t_serial_job.fillna(out.t_serial_node)
    out["speedup"] = out.t_serial / out.t_total
    out["efficiency"] = out.speedup / out.workers
    return out.drop(columns=["t_serial_job", "t_serial_node"])


# ---------------------------------------------------------------- output
def save_table(df, name, floatfmt=".3f"):
    df.to_csv(OUT / f"{name}.csv", index=False)
    # astype(object) keeps integer columns as integers in the Markdown table
    (OUT / f"{name}.md").write_text(
        df.astype(object).to_markdown(index=False, floatfmt=floatfmt) + "\n")


def style(ax, log2x=True):
    if log2x:
        ax.set_xscale("log", base=2)
        ax.set_xticks(WORKERS, [str(w) for w in WORKERS])
        ax.set_xlabel("workers")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def errbar(ax, x, med, lo, hi, color, label, **kw):
    ax.errorbar(x, med, yerr=[med - lo, hi - med], marker="o", ms=5, lw=2,
                capsize=3, color=color, label=label, **kw)


def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------- strong scaling
def strong_scaling(df):
    strong = df[df.experiment == "strong"]
    full = (strong.n_scenarios == FULL_N) & (strong.n_assets == FULL_ASSETS)
    is_blas = strong.job_id == "38672"
    keep = strong[(full | is_blas) & (strong.batch_size == 100_000)]
    serial = keep[keep.version == "serial"]
    runs = attach_serial_baseline(keep[keep.version != "serial"], serial)

    g = runs.groupby(["version", "workers"])
    stats = g.t_total.agg(median="median", tmin="min", tmax="max", iqr=iqr,
                          runs="count")
    stats["speedup"] = g.speedup.median()
    stats["s_min"] = g.speedup.min()
    stats["s_max"] = g.speedup.max()
    stats["efficiency"] = stats.speedup / stats.index.get_level_values("workers")
    stats["n_scenarios"] = g.n_scenarios.first()
    stats["baseline"] = g.baseline.first()
    stats = stats.reset_index()

    serial_stats = summarise(serial, ["n_scenarios", "node", "job_id"])
    save_table(stats, "strong_scaling")
    save_table(serial_stats, "serial_baselines")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for v, s in stats.groupby("version"):
        c, lab = COLORS[v], LABELS[v]
        errbar(axes[0], s.workers, s["median"], s.tmin, s.tmax, c, lab)
        errbar(axes[1], s.workers, s.speedup, s.s_min, s.s_max, c, lab)
        axes[2].plot(s.workers, s.efficiency, marker="o", lw=2, color=c, label=lab)
    axes[1].plot(WORKERS, WORKERS, ls="--", lw=1, color="#999999", label="ideal")
    axes[2].axhline(1, ls="--", lw=1, color="#999999")
    for ax in axes:
        style(ax)
        ax.axvspan(32, 64, color="#f2f2f2", zorder=0)   # hardware threads
    axes[0].set_yscale("log")
    axes[0].set_ylabel("run time (s): median, bars = min-max")
    axes[0].set_title("Run time")
    axes[1].set_yscale("log", base=2)
    axes[1].set_ylabel("speedup vs serial (same job)")
    axes[1].set_title("Speedup")
    axes[2].set_ylim(0, 1.1)
    axes[2].set_ylabel("efficiency = speedup / workers")
    axes[2].set_title("Efficiency")
    for ax in axes[:2]:
        ax.yaxis.set_major_formatter(ScalarFormatter())
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Strong scaling, N = {FULL_N:,} scenarios, {FULL_ASSETS} assets, "
                 "5 repetitions (shaded: 64 workers use hardware threads)")
    save_fig(fig, "strong_scaling")
    return runs, stats, serial


# ------------------------------------------------------------- weak scaling
def weak_scaling(df):
    weak = df[df.experiment == "weak"].copy()
    # efficiency of every run against T(1) of the same job (same node, load)
    t1 = weak[weak.workers == 1].set_index("job_id").t_total.rename("t1")
    weak = weak.join(t1, on="job_id")
    weak["efficiency"] = weak.t1 / weak.t_total
    g = weak.groupby(["version", "workers"])
    stats = g.t_total.agg(median="median", tmin="min", tmax="max", iqr=iqr,
                          runs="count")
    stats["n_scenarios"] = g.n_scenarios.first()
    stats["efficiency"] = g.efficiency.median()
    stats["e_min"] = g.efficiency.min()
    stats["e_max"] = g.efficiency.max()
    stats = stats.reset_index()
    save_table(stats, "weak_scaling")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for v, s in stats.groupby("version"):
        errbar(ax1, s.workers, s["median"], s.tmin, s.tmax, COLORS[v], LABELS[v])
        errbar(ax2, s.workers, s.efficiency, s.e_min, s.e_max, COLORS[v], LABELS[v])
    ax2.axhline(1, ls="--", lw=1, color="#999999", label="ideal")
    for ax in (ax1, ax2):
        style(ax)
    ax1.set_ylim(bottom=0)
    ax1.set_ylabel("run time (s): median, bars = min-max")
    ax1.set_title("Run time (ideal: flat)")
    ax2.set_ylim(0, 1.1)
    ax2.set_ylabel("weak efficiency T(1) / T(w)")
    ax2.set_title("Weak-scaling efficiency")
    ax2.legend(frameon=False)
    n0 = int(stats.n_scenarios.min())
    fig.suptitle(f"Weak scaling: {n0:,} scenarios per worker "
                 f"(up to {int(stats.n_scenarios.max()):,} at 64 workers), 5 repetitions")
    save_fig(fig, "weak_scaling")
    return stats


# ----------------------------------------------------------- time breakdown
def time_breakdown(runs, serial):
    """Median of each stage per worker count (full size): the serial stages
    stay constant while the parallel stage shrinks, so their share grows."""
    cols = [c for c, _, _ in STAGES]
    full = runs[(runs.n_scenarios == FULL_N) & runs.version.isin(["pool", "threads", "ray"])]
    med = full.groupby(["version", "workers"])[cols].median().reset_index()
    ser = serial[serial.n_scenarios == FULL_N][cols].median()
    rows = [dict(version="serial", workers=1, **ser.to_dict())] + med.to_dict("records")
    tb = pd.DataFrame(rows)
    tb["t_total"] = tb[cols].sum(axis=1)
    tb["serial_share"] = (tb.t_setup + tb.t_quantile) / tb.t_total
    save_table(tb, "time_breakdown", floatfmt=".4f")

    versions = ["pool", "threads"]
    fig, axes = plt.subplots(1, len(versions), figsize=(12, 4.2), sharey=False)
    for ax, v in zip(axes, versions):
        d = tb[tb.version == v].sort_values("workers")
        x = np.arange(len(d))
        bottom = np.zeros(len(d))
        for col, lab, c in STAGES:
            ax.bar(x, d[col], bottom=bottom, color=c, label=lab, width=0.7)
            bottom += d[col].to_numpy()
        for xi, tot, sh in zip(x, bottom, d.serial_share):
            ax.text(xi, tot, f"{sh:.1%}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x, d.workers.astype(str))
        ax.set_xlabel("workers")
        ax.set_ylabel("median time (s)")
        ax.set_title(f"{LABELS[v]}: label = serial share of the run")
        style(ax, log2x=False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Where the time goes (N = 1.1e9): the serial part is constant, "
                 "so its share grows with the workers")
    save_fig(fig, "time_breakdown")
    return tb


# ----------------------------------------------------------------- overhead
def overhead(df):
    st = pd.read_csv(RES / "overhead_startup.csv")
    st_stats = summarise(st, ["workers"], "startup_s")
    save_table(st_stats, "overhead_startup", floatfmt=".4f")

    bs = df[df.experiment == "overhead"]
    bs_sweep = bs[bs.file.str.contains("batchsize")]
    bs_stats = summarise(bs_sweep, ["workers", "n_scenarios", "batch_size"])
    bs_stats["batches"] = bs_stats.n_scenarios // bs_stats.batch_size
    save_table(bs_stats, "overhead_batchsize", floatfmt=".4f")

    # data movement: gather + quantile of the pool against serial, same N
    dm = bs[~bs.file.str.contains("batchsize")][["version", "workers", "n_scenarios",
                                                 "t_simulate", "t_quantile", "t_total"]]
    save_table(dm, "data_movement", floatfmt=".4f")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    errbar(ax1, st_stats.workers, st_stats["median"] * 1e3, st_stats["min"] * 1e3,
           st_stats["max"] * 1e3, COLORS["pool"], "pool start-up")
    style(ax1)
    ax1.set_ylabel("start-up + shutdown (ms)")
    ax1.set_title("Process-pool start-up (5 repetitions)")
    for w, m in zip(st_stats.workers, st_stats["median"]):
        if w in (1, 64):
            ax1.annotate(f"{m * 1e3:.1f} ms", (w, m * 1e3), textcoords="offset points",
                         xytext=(0, 8), ha="center", fontsize=8)

    ax2.plot(bs_stats.batch_size, bs_stats["median"], marker="o", lw=2,
             color=COLORS["pool"])
    for b, t, nb in zip(bs_stats.batch_size, bs_stats["median"], bs_stats.batches):
        ax2.annotate(f"{t:.2f} s\n{nb} batches", (b, t), textcoords="offset points",
                     xytext=(0, 8), ha="center", fontsize=8)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("batch size (scenarios per task)")
    ax2.set_ylabel("run time (s)")
    ax2.set_title("Unit of work: pool, 32 workers, N = 1e7 (1 run each)")
    ax2.grid(alpha=0.25)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.margins(y=0.3)
    save_fig(fig, "overhead")
    return st_stats, bs_stats


# --------------------------------------------------------- oversubscription
def oversubscription(df):
    ov = df[df.experiment == "oversub"]
    stats = summarise(ov, ["workers", "blas_threads"])
    stats["threads_total"] = stats.workers * stats.blas_threads
    save_table(stats, "oversubscription")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    width = 0.25
    shades = {1: "#2a78d6", 2: "#7fa9e0", 4: "#c9daf2"}
    for i, w in enumerate(sorted(stats.workers.unique())):
        for j, bt in enumerate(sorted(stats.blas_threads.unique())):
            r = stats[(stats.workers == w) & (stats.blas_threads == bt)].iloc[0]
            x = i + (j - 1) * width
            ax.bar(x, r["median"], width, color=shades[bt],
                   yerr=[[r["median"] - r["min"]], [r["max"] - r["median"]]], capsize=3,
                   label=f"{bt} BLAS thread(s) per worker" if i == 0 else None)
            ax.text(x, r["max"], f"{int(r.threads_total)}", ha="center",
                    va="bottom", fontsize=8)
    ax.set_xticks(range(stats.workers.nunique()),
                  [f"{w} workers" for w in sorted(stats.workers.unique())])
    ax.set_ylabel("run time (s): median, bars = min-max")
    ax.set_title("Nested parallelism (pool x BLAS threads), N = 1e8\n"
                 "number above bar = total threads on 32 physical cores")
    ax.legend(frameon=False, fontsize=8)
    style(ax, log2x=False)
    save_fig(fig, "oversubscription")
    return stats


# ------------------------------------------------------------------ Amdahl
def amdahl_analysis(stats, serial):
    # serial fraction measured by the timers of the full-size serial runs
    full_serial = serial[serial.n_scenarios == FULL_N]
    prof_s = float(((full_serial.t_setup + full_serial.t_quantile) / full_serial.t_total).median())

    fit_rows, kf_rows = [], []
    for v, s in stats.groupby("version"):
        sub = s[s.workers <= AMDAHL_MAX_P]
        s_fit, s_err = fit_amdahl(sub.workers, sub.speedup)
        fit_rows.append(dict(version=v, n_scenarios=int(s.n_scenarios.iloc[0]),
                             s_fit=s_fit, s_fit_stderr=s_err,
                             s_profile=prof_s, ratio_fit_to_profile=s_fit / prof_s,
                             max_speedup_fit=1 / s_fit if s_fit > 0 else np.inf,
                             max_speedup_profile=1 / prof_s))
        e = karp_flatt(s.workers, s.speedup)
        for w, sp, ee in zip(s.workers, s.speedup, e):
            kf_rows.append(dict(version=v, workers=w, speedup=sp, karp_flatt=ee))
    fit = pd.DataFrame(fit_rows)
    kf = pd.DataFrame(kf_rows)
    save_table(fit, "amdahl_fit", floatfmt=".4f")
    save_table(kf, "karp_flatt", floatfmt=".4f")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
    p = np.logspace(0, np.log2(64), 100, base=2)
    for _, r in fit.iterrows():
        v = r.version
        s = stats[stats.version == v]
        c = COLORS[v]
        ax1.plot(s.workers, s.speedup, "o", color=c, ms=6)
        ax1.plot(p, amdahl_speedup(p, r.s_fit), "-", color=c, lw=1.5,
                 label=f"{LABELS[v]}: fitted s = {r.s_fit:.2%}")
        k = kf[kf.version == v]
        if v == "blas":        # e(p) ~ 85-100 %: off the scale, reported in the table
            continue
        ax2.plot(k.workers, k.karp_flatt * 100, marker="o", lw=2, color=c, label=LABELS[v])
    ax1.plot(p, amdahl_speedup(p, prof_s), ls="--", color="#333333", lw=1.5,
             label=f"Amdahl with profiled s = {prof_s:.2%}")
    ax1.plot(WORKERS, WORKERS, ls=":", color="#999999", lw=1, label="ideal")
    ax2.axhline(prof_s * 100, ls="--", color="#333333", lw=1.5,
                label=f"profiled serial fraction ({prof_s:.2%})")
    for ax in (ax1, ax2):
        style(ax)
    ax1.set_yscale("log", base=2)
    ax1.yaxis.set_major_formatter(ScalarFormatter())
    ax1.set_ylabel("speedup (median)")
    ax1.set_title(f"Amdahl fit on workers <= {AMDAHL_MAX_P} (dots = measured)")
    ax1.legend(frameon=False, fontsize=7)
    ax2.set_ylabel("Karp-Flatt serial fraction e(p) (%)")
    ax2.axhline(0, color="#cccccc", lw=0.8)
    ax2.set_title("Karp-Flatt: effective serial fraction grows with p\n"
                  "(BLAS, e = 81-100 %, left out: see karp_flatt table)")
    ax2.legend(frameon=False, fontsize=7)
    save_fig(fig, "amdahl")
    return fit, kf, prof_s


# ---------------------------------------------------------- business value
def business_value(stats, serial):
    full_serial = serial[serial.n_scenarios == FULL_N].t_total.median()
    full = stats[stats.n_scenarios == FULL_N].copy()
    full["wait_min"] = full["median"] / 60
    full["core_hours"] = full.workers * full["median"] / 3600
    full["serial_wait_min"] = full_serial / 60
    full["serial_core_hours"] = full_serial / 3600
    full["minutes_saved"] = (full_serial - full["median"]) / 60
    # extra core-hours paid per minute of waiting saved, relative to serial
    full["extra_core_h_per_min_saved"] = ((full.core_hours - full.serial_core_hours)
                                          / full.minutes_saved)
    cols = ["version", "workers", "median", "wait_min", "speedup", "efficiency",
            "core_hours", "minutes_saved", "extra_core_h_per_min_saved"]
    bv = full[cols].rename(columns={"median": "elapsed_s"})
    serial_row = pd.DataFrame([dict(version="serial", workers=1, elapsed_s=full_serial,
                                    wait_min=full_serial / 60, speedup=1.0,
                                    efficiency=1.0, core_hours=full_serial / 3600,
                                    minutes_saved=0.0,
                                    extra_core_h_per_min_saved=np.nan)])
    bv = pd.concat([serial_row, bv], ignore_index=True)
    save_table(bv, "business_value")

    # plot the fastest version at full size (lowest median run time)
    best = bv[bv.version != "serial"].sort_values("elapsed_s").version.iloc[0]
    pool = bv[bv.version == best].sort_values("workers")
    fig, ax1 = plt.subplots(figsize=(8, 4.4))
    x = np.arange(len(pool) + 1)
    waits = np.r_[full_serial / 60, pool.wait_min]
    cores = np.r_[full_serial / 3600, pool.core_hours]
    labels = ["serial"] + [str(w) for w in pool.workers]
    bars = ax1.bar(x, waits, color=["#555555"] + [COLORS[best]] * len(pool), width=0.6)
    for b, wv in zip(bars, waits):
        txt = f"{wv:.1f} min" if wv >= 1 else f"{wv * 60:.0f} s"
        ax1.text(b.get_x() + b.get_width() / 2, wv, txt, ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x, labels)
    ax1.set_xlabel(f"{LABELS[best]} workers (fastest version)")
    ax1.set_ylabel("analyst waiting time (min)")
    ax2 = ax1.twinx()
    ax2.plot(x, cores, color="#222222", marker="o", lw=2, label="core-hours per run")
    ax2.set_ylabel("core-hours per run (line)", color="#222222")
    ax2.set_ylim(0, max(cores) * 1.3)
    ax2.legend(frameon=False, loc="upper center")
    ax1.set_title("One VaR run at full size (1.1e9 scenarios): waiting time vs cost")
    ax1.spines[["top"]].set_visible(False)
    ax2.spines[["top"]].set_visible(False)
    save_fig(fig, "business_value")
    return bv


# ------------------------------------------------------------------ job log
def job_log(df):
    jl = (df.groupby(["job_id", "experiment", "version", "node"])
            .agg(runs=("t_total", "size"), n_min=("n_scenarios", "min"),
                 n_max=("n_scenarios", "max"), reps=("rep", lambda r: ",".join(map(str, sorted(set(r))))),
                 load1_min=("load1", "min"), load1_max=("load1", "max"),
                 first=("date", "min"))
            .reset_index().sort_values("first"))
    save_table(jl, "runs_by_job", floatfmt=".1f")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_runs()
    runs, strong, serial = strong_scaling(df)
    weak = weak_scaling(df)
    tb = time_breakdown(runs, serial)
    st, bs = overhead(df)
    ov = oversubscription(df)
    fit, kf, prof_s = amdahl_analysis(strong, serial)
    bv = business_value(strong, serial)
    job_log(df)

    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    print("Strong scaling (median of 5, speedup vs serial of the same job):")
    print(strong[["version", "workers", "median", "speedup", "efficiency", "runs",
                  "baseline"]].round(3).to_string(index=False))
    print("\nWeak scaling efficiency T(1)/T(w):")
    print(weak.pivot(index="workers", columns="version", values="efficiency").round(3))
    print(f"\nAmdahl (workers <= {AMDAHL_MAX_P}); serial fraction from timers = {prof_s:.3%}")
    print(fit.round(4).to_string(index=False))
    print("\nKarp-Flatt e(p):")
    print(kf.pivot(index="workers", columns="version", values="karp_flatt").round(4))
    print("\nBusiness value (full size):")
    print(bv.round(3).to_string(index=False))
    print(f"\nwrote {len(list(OUT.glob('*.png')))} figures and "
          f"{len(list(OUT.glob('*.csv')))} tables to {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
