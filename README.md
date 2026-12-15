# Fusion Turbulence Surrogate (v0)

A compact neural operator that predicts ion-temperature-gradient (ITG) turbulent heat flux in
stellarator flux tubes from magnetic geometry, in about a millisecond, so unstable or
high-transport configurations can be screened before running gyrokinetics.

## Data

[Landreman et al. 2025](https://arxiv.org/abs/2502.11657), Zenodo record
[14867777](https://zenodo.org/records/14867777) (CC-BY-4.0): 100,705 flux tubes from 23,577
equilibria, each with a nonlinear GX gyrokinetic simulation. 24,044 tubes come from 419 QUASR
devices (vacuum and with added pressure); the rest are synthetic equilibria.

Download the `.h5` (678 MB) into `data/raw/` (git-ignored).

- Inputs: 7 geometry functions on 96 points along the field line, plus `a/LT` and `a/Ln`.
- Targets (varied-gradient simulations): unstable if `Q > 0.1` (67% of tubes); `ln Q` when unstable.

QUASR alone has no turbulence labels; this dataset is what links QUASR geometries to turbulence.

## Model

`fts/model.py`: dilated 1-D conv residual network (0.88 M parameters), conditioned on the gradients.

- **Flux-profile head**: predicts a heat-flux density `q(z) = exp(u(z)) >= 0`, and `Q = sum_z q(z)`
  by construction, matching how the simulations define `Q`. Supervised on both `ln Q` and the
  simulated profile shape.
- **Parity invariance** (optional, exact): averaging over `z -> -z` with sign flips of
  `gbdrift0` and `gds21`. This symmetry is assumed from the structure of the gyrokinetic
  equation and has not been checked against the paper.

## Results (test set, one seed, 40 epochs)

Splits are grouped by equilibrium. **ID**: 80/10/10 over everything. **OOD**: train on
synthetic equilibria only, test on all 24,044 QUASR tubes.

| Split | Model | Accuracy | AUROC | Missed unstable | R² (ln Q) | RMSE (ln Q) |
|---|---|---|---|---|---|---|
| ID | Boosted trees on the paper's feature | 0.954 | 0.9920 | 3.5% | 0.891 | 0.589 |
| ID | Net, unconstrained | 0.980 | 0.9985 | 1.5% | 0.980 | 0.253 |
| ID | Net, flux-profile head | 0.982 | 0.9987 | 1.3% | 0.984 | 0.228 |
| ID | Net, flux-profile head + parity | 0.982 | 0.9987 | 1.3% | 0.983 | 0.231 |
| OOD | Boosted trees on the paper's feature | 0.945 | 0.9886 | 4.0% | 0.871 | 0.629 |
| OOD | Net, unconstrained | 0.964 | 0.9945 | 2.7% | 0.949 | 0.394 |
| OOD | Net, flux-profile head | 0.959 | 0.9936 | 3.8% | 0.954 | 0.375 |
| OOD | Net, flux-profile head + parity | 0.955 | 0.9936 | 4.9% | 0.948 | 0.401 |

"Missed unstable" is the fraction of truly unstable tubes classified stable at the default threshold.

Latency on an RTX 4090: 1.2 ms per single tube (2.6 ms with parity), 11–25 µs per tube batched.

What this shows:

- The network clearly beats the hand-built-feature baseline, in and out of distribution.
- The built-in constraints do **not** yet improve QUASR generalisation. The flux-profile head
  gives a small regression gain; exact parity gives none and slightly hurts classification.
  Differences between the three nets are small and from a single seed, so they are not
  established either way.
- Unconstrained nets already satisfy parity to within 0.01–0.04 in `ln Q`.

## Run

```bash
python baseline.py                      # boosted-tree baseline
python train.py --split ood             # full model; --no-sym, --head scalar for ablations
./run_all.sh                            # all six variants, sequentially
```

## Not done yet

- Multiple seeds, and calibration of the stability threshold for a target miss rate.
- Constraints with more leverage: critical-gradient structure / monotonicity in `a/LT`, low-data regimes.
- The coil-to-flux-tube step: going from a QUASR coil set to these geometry functions still
  needs an equilibrium solve, so this is not yet an end-to-end coil screener.
- BoSS (fast-ion confinement for ~180k equilibria) as a second screening target.
