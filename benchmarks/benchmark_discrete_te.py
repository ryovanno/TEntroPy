import argparse
import csv
import subprocess
import types
from pathlib import Path
from time import perf_counter
from statistics import median

import numpy as np
import TEntroPy as optimized


def load_original(ref):

    source = subprocess.check_output(
        ["git", "show", f"{ref}:src/TEntroPy.py"],
        text=True
    )

    module = types.ModuleType("original_tentropy")

    exec(
        compile(source, "original_tentropy.py", "exec"),
        module.__dict__
    )

    return module


def timed_call(function, args, repeats):

    times = []
    result = None

    for _ in range(repeats):
        start = perf_counter()
        result = function(*args)
        times.append(perf_counter() - start)

    return result, median(times)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--reference", default="upstream/main"
    )

    parser.add_argument(
        "--frames", type=int, default=787
    )

    parser.add_argument(
        "--bins", nargs="+", type=int,
        default=[3, 5, 10, 20, 30, 40, 55]
    )

    parser.add_argument(
        "--lags", nargs="+", type=int,
        default=[1, 2, 5]
    )

    parser.add_argument(
        "--surrogates", type=int, default=1
    )

    parser.add_argument(
        "--repeats", type=int, default=3
    )

    parser.add_argument(
        "--output",
        default="benchmarks/discrete_benchmark.csv"
    )

    args = parser.parse_args()

    original = load_original(args.reference)

    rng = np.random.default_rng(42)
    seed = 626440

    # Exclude Numba compilation from timings.
    x = rng.integers(0, 3, 100)
    y = rng.integers(0, 3, 100)

    warmup = (3, x, y, 1, 1, seed)

    original.compute_TE_edge_values(*warmup)
    optimized.compute_TE_edge_values(*warmup)

    rows = []

    for B in args.bins:

        X = rng.integers(0, B, args.frames)
        Y = rng.integers(0, B, args.frames)

        for lag in args.lags:

            inputs = (
                B, X, Y, lag,
                args.surrogates, seed
            )

            print(
                f"Testing B={B}, lag={lag}",
                flush=True
            )

            old, old_time = timed_call(
                original.compute_TE_edge_values,
                inputs,
                args.repeats
            )

            new, new_time = timed_call(
                optimized.compute_TE_edge_values,
                inputs,
                args.repeats
            )

            np.testing.assert_allclose(
                old, new,
                rtol=1e-10,
                atol=1e-12
            )

            error = np.max(
                np.abs(
                    np.asarray(old) - np.asarray(new)
                )
            )

            row = {
                "bins": B,
                "frames": args.frames,
                "lag": lag,
                "surrogates": args.surrogates,
                "repeats": args.repeats,
                "original_seconds": old_time,
                "optimized_seconds": new_time,
                "speedup": old_time / new_time,
                "max_error": error
            }

            rows.append(row)

            output = Path(args.output)
            output.parent.mkdir(
                parents=True, exist_ok=True
            )

            with output.open("w", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=list(row)
                )
                writer.writeheader()
                writer.writerows(rows)

            print(
                f"PASS | "
                f"Speedup={old_time/new_time:.2f}x | "
                f"Error={error:.3e}",
                flush=True
            )

    print("All comparisons passed.")


if __name__ == "__main__":
    main()
