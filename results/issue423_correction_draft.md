**Correction to the step-1 rows above (weekly, 1,522 held-out series, vs laplace)**

Two bugs in the canonical Warp arm (`benchmarks/warp_arm.py`); the tape evaluation was not affected.

1. **Feature-cache key collision.** The per-series cache was keyed on `(len, first, last, sum)`. Sticky series that start and end on a repeat with zero net change collided, so the arm scored the previous series' predictives. 30 series collided directly and 12 more inherited the stale cache: **42 of 1,522**, all sticky. Fix: key on the full series bytes.
2. **Float32 PIT at a bin edge.** At a symmetric laplace atom, u = 0.49999999999999994 in float64 but 0.5 in float32. The heads were fit on float32 PITs (atom rows in bin 50); the arm binned in float64 (bin 49). Hand check, one row: 24.407 (tape / recompute) vs 10.189 (arm). Fix: bin in float32, as in training. This only touches rows that land exactly on a bin edge, i.e. atoms.

Corrected (old → new), W/D/L and median ΔLL:

| arm | posted | corrected |
|---|---|---|
| Warp-PF | 694/729/99 +0.053 | 711/730/81 +0.059 |
| Warp-PT | 532/873/117 +0.051 | 633/789/100 +0.055 |
| Warp-R1 | 584/778/160 +0.046 | 599/779/144 +0.052 |

Split (we report these separately from now on; no mixed number):

Continuous (678 series)

| arm | W/D/L | med ΔLL | med CRPS ratio |
|---|---|---|---|
| Warp-PF | 121/500/57 | +0.007 | 0.987 |
| Warp-PT | 103/520/55 | +0.004 | 0.984 |
| Warp-R1 | 121/481/76 | +0.002 | 0.982 |

Sticky (844 series) — *at atoms: depends on the binning convention, see note*

| arm | W/D/L | med ΔLL | med CRPS ratio |
|---|---|---|---|
| Warp-PF | 590/230/24 | +0.474 | 0.973 |
| Warp-PT | 530/269/45 | +0.514 | 0.976 |
| Warp-R1 | 478/298/68 | +0.360 | 0.986 |

Note: laplace puts near-degenerate components (sd ~1e-9) at repeats, so its density at an atom is close to arbitrary and a warp that re-weights the bin containing the atom can gain a lot of log score there. The sticky gains measure that convention as much as forecasting skill. A proper atom treatment (randomised PIT, score by P\*(atom)/P(atom)) is being run and will be reported separately.
