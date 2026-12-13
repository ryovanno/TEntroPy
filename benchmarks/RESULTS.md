# Discrete Transfer Entropy Optimization

## Overview

This optimization replaces exhaustive discrete-state
searches with direct integer indexing while preserving
the original empirical transfer entropy estimator.

### Optimized functions

- `get_probabilities`
- `get_transfer_entropy`
- `get_maximal_TE`

### Computational improvements

- Direct joint-state frequency counting.
- Direct marginal probability indexing.
- Skipping unoccupied joint states.
- Preservation of Numba compilation.
- Unchanged surrogate and normalization methodology.

## Computational complexity

For T trajectory observations and B discrete bins,
probability-counting complexity is reduced from
O(T B^3) to O(T + B^3).

## Preliminary synthetic benchmarks

787 observations, lag 1, compilation excluded.

| Bins | Surrogates | Speedup |
|---:|---:|---:|
| 3 | 10 | 13.63x |
| 5 | 10 | 21.65x |
| 10 | 10 | 47.70x |
| 20 | 10 | 217.79x |
| 30 | 1 | 95.65x |
| 40 | 1 | 150.98x |
| 55 | 1 | 301.46x |

All ten outputs of the bidirectional edge estimator
agreed with the original implementation in these tests.

## Molecular dynamics validation

System: 5-HT2A receptor-containing protein complex.

- 1,263 C-alpha nodes
- 55 discrete bins
- Seven selected residue pairs
- Prediction lags: 1, 2, 5
- Sampling strides: 1, 2, 5
- One surrogate per direction

| Frames | Comparisons | Mean speedup | Maximum error |
|---:|---:|---:|---:|
| 1573 | 21 | 291.00x | 0.0 |
| 787 | 21 | 286.24x | 0.0 |
| 315 | 21 | 286.43x | 0.0 |

Total original runtime: 656.737886 seconds.

Total optimized runtime: 2.282520 seconds.

Aggregate speedup: approximately 287.73x.

Maximum individual molecular speedup: 303.30x.

## Validation summary

| Category | Passed |
|---|---:|
| Independent synthetic signals | 15 |
| Dynamical edge cases | 21 |
| Block-averaged estimator | 21 |
| Molecular comparisons | 63 |
| Total | 120 |

## Limitations

The preliminary timings are single measurements.

The molecular benchmarks use one surrogate per
direction and selected residue pairs from one system.

These results establish computational agreement
with the original estimator under tested conditions,
not independent statistical or causal validity.

Direct indexing assumes consecutive zero-based
integer states and lexicographically ordered state
tables, consistent with the standard TEntroPy workflow.

## Reproducing the tests

From the repository root:

    PYTHONPATH=src python -m unittest discover -s tests -v

## Reproducing the benchmark

Configure the original repository as the upstream
Git remote if it is not already configured.

    git remote add upstream https://github.com/ryovanno/TEntroPy.git
    git fetch upstream

    PYTHONPATH=src python benchmarks/benchmark_discrete_te.py \
        --bins 3 5 10 20 30 40 55 \
        --lags 1 \
        --surrogates 1 \
        --repeats 3

