# Likelihood layer — implementation notes

What the tree currently does where
[`../design/likelihood_layer.md`](../design/likelihood_layer.md) states the
contract.  This file is the implementation-side record (measurements and
current-tree deviations); the design stays normative.

## Gram norm precondition (design §7.3)

`IntegratedBackend.compute` / `IntegratedPWABackend.compute` zero
`grads["m0"]` / `grads["g0"]` on the *delegated data-NLL path* too, so
`backend="integrated"` / `"integrated_pwa"` with **free** m0/g0 silently
returns a zero m0/g0 gradient instead of the base backend's correct one — a
wrong fit, no warning.  Tests that pin the bug: `gram` (and `integrated*`)
with a **free** m0/g0 must raise, and the data-NLL m0/g0 gradient must not be
zeroed while they are free.

## Background normalisation (design §7.4)

`Fitter.set_phsp` still derives `N_b` from the phase-space sample (rather
than taking it as an input), but `set_data` no longer requires it: the column
is stored RAW and `s` is resolved at compute time through the norm identity
`log(P/norm + s·b) = log(P/(norm·s) + b) + log s`, so the two setters are
order-free.  At `purity == 1` the column is zeroed at load and `s = 1`
(`log s = 0`), so `N_b` is not needed; the remaining deviation is only the
SOURCE of `N_b`.

## Scale and constants (design §7.4)

The current code scales neither background column: it applies the factor to
`norm` when the objective is evaluated, and `plot_pw_groups` re-derives
`Σ w_phsp·bkg_raw` — the same number twice, which is the drift risk.  The
phsp weights are normalised to `Σw = 1` before the norm integration (raw sum
kept as `meta["sumw_raw"]`), and these currently happen inside `set_phsp`.
The Gram precondition of design §7.3 is not asserted by the current backends.

## Cost model (design §7.7) — measured, not estimated

400 data + 400 phsp events, `cpu_pwa_s0c`, 18 free parameters, idle box:

| component | per iteration |
|---|---|
| norm pass (kernel) | 35.0 us |
| data pass (kernel) | 35.4 us |
| current `Fitter.get_nll` | **186.7 us** |
| -> of which Python (params, constraints, transforms, priors) | ~117 us (62 %) |
| 5-step driver skeleton + dict churn | 0.6 us |
| one 500-element gradient-chain add | 0.8 us |

So the whole step/pipeline layer is **~1-3 us per iteration**:

| shape | compute per iteration | pipeline overhead |
|---|---|---|
| 400 events, 6 waves | 187 us | 0.5-1.6 % |
| 65k events, 198 waves | ~14 ms | ~0.02 % |
| degenerate tiny objective (~50 us) | 50 us | 2-6 % |

Build-time only: `prepare()` scales `bkg` over `ne` floats (~0.2 ms at
262k events) once per dataset load; `Dataset` access is a dict lookup plus an
attribute (~0.1 us).

Rules that keep it at that level (otherwise the overhead is Python, not the
math):

- reuse the `values` / `grads` dicts across calls (clear in place, do not
  allocate per iteration);
- write the gradient chain in place (`np.add(..., out=...)`), no per-step
  temporaries on parameter-sized vectors;
- keep the step count small — the driver is a loop over 3-6 steps, not a
  graph engine;
- the `gram` norm step must call the backend capability when the Gram lives
  on the device; it must not reimplement the matvec in numpy.  (For
  `integrated_pwa` the Gram is already numpy: `np.einsum` to build `D`,
  `ck.conj() @ (D @ ck)` per iteration, so moving it into a step is
  speed-neutral there.)

Two facts this pins down:

1. the per-iteration cost of the *existing* code is dominated by Python in
   `get_nll` at small sizes — 62 % of a 187 us call — so the likelihood layer
   is not where a speed problem would come from;
2. preparation is a one-off: it must never be called from `run()`.

