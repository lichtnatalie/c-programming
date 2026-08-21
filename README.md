# High Performance Programming — Optimised Matrix Library in C

Exam project for **High Performance Programming and Systems** (University of Copenhagen). A small matrix library in C99 where each operation is implemented several times — naive, cache-optimised, parallelised, and both — so the effect of each optimisation can be measured independently.

## What's implemented

**Transposition** (`transpose*`)

| Variant | Optimisation |
|---|---|
| `transpose` | Naive row-major baseline |
| `transpose_parallel` | OpenMP parallel loop |
| `transpose_blocked` | Cache blocking — operates on tiles that fit in cache |
| `transpose_blocked_parallel` | Both |

**Matrix multiplication** (`matmul*`)

| Variant | Optimisation |
|---|---|
| `matmul` | Naive triple loop |
| `matmul_locality` / `_parallel` | Loop reordering for spatial locality |
| `matmul_transpose` / `_parallel` | Transpose B first so both operands are traversed contiguously |
| `matmul_parallel` | OpenMP with `collapse(3)` and reduction |

## Building and benchmarking

```sh
make
./benchmark
```

`benchmark.c` is the course-provided harness: it times each variant with the high-resolution timers in `timing.h`, validates every result against a golden reference implementation, and reports GFLOP/s and memory bandwidth. Note that its matrix dimensions are still the handout's placeholder values (`n=1, m=2, k=3`) — set them to something realistic before drawing conclusions from the timings.

My work is `matlib.c`: the ten implementations and their OpenMP/blocking strategies.

Built with `-std=c99 -Wall -Wextra -pedantic -O3 -fopenmp`.

## What this shows

Low-level performance work in C: memory hierarchy and cache-aware algorithm design, shared-memory parallelism with OpenMP (parallel loops, reductions, collapsed nests), and empirical benchmarking rather than assumed speedups.
