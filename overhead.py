"""Measure ProcessPoolExecutor start-up overhead: time to create the pool,
run one empty task per worker and shut it down. 5 repetitions per worker
count, one CSV row per repetition."""
import csv, sys, time
from concurrent.futures import ProcessPoolExecutor


def _noop(x):
    return x


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "results/overhead_startup.csv"
    workers_list = [1, 2, 4, 8, 16, 32, 64]
    reps = 5
    with open(out, "a", newline="") as f:
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(["workers", "rep", "startup_s"])
        for w in workers_list:
            for rep in range(1, reps + 1):
                t0 = time.perf_counter()
                with ProcessPoolExecutor(max_workers=w) as pool:
                    list(pool.map(_noop, range(w)))
                dt = time.perf_counter() - t0
                writer.writerow([w, rep, f"{dt:.6f}"])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
