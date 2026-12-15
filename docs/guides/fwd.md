# Forward-mode duals — implementation

`tabpwa.fwd`: a value plus a dense gradient over the fit's fixed `x` space.

## Forward-mode duals (`tabpwa.fwd`)

`Fwd(value, grad)` is a scalar with a value and a dense gradient over a
**fixed** parameter list; `+ - * / pow sqrt log` propagate the gradient.  No
layout object: the parameter space is the gradient vector's own index space,
fixed once by the fitter —

```python
f.fwd_names()                       # the free parameters, x-slot order
f.fwd_parameter("rho_mass")         # unit tangent: grad[i] = 1 at that slot
f.fwd_of(total, grads, x=x)         # from a compute()'s (value, {name: d}) pair
f.fwd_backward(kernel_grads, resolved)   # ck/m0/g0 blocks -> parameter names
f.sum_stream(fn, batch=50_000)      # sum a chunked contribution
f.sum_stream(params, resolved, x=x, batch=50_000)  # or param dicts
```

`sum_stream` is a **sum**, not a forward-mode feature: a contribution may be a
number, an array or a `Fwd`, or any pytree of those, and the chunks are added
up leaf by leaf (`fwd.batch_sum`: the `tfpwa.data.data_merge` recursion with
`+` as the leaf operation, which also carries plain values — that is how the
finite-difference route streams).  `fwd.data_split` does the chunking, chunks
**outer** so one `load_data` serves every output, and only one accumulated tree
is ever alive.

so every `Fwd` in one fit shares the ordering and the operators raise (not
broadcast) when two different spaces meet.  `sigma(cov)` gives
`sqrt(g C gᵀ)`; `a.cov(b, cov)` / `a.correlation(b, cov)` (alias `corr`) the
pairwise covariance and correlation (`0` when either side is a constant), and
`corr_matrix(duals, cov)` the full matrix for a list of observables.

Elementary functions, usable on duals and plain numbers alike: `sin`, `cos`,
`exp`, `log`, `sqrt`, `erf`, `gamma`, `loggamma` (via
`scipy.special`, derivatives `2/√π·e^{−x²}`, `Γ·ψ`, `ψ`), `atan2(y, x)`,
`mod(a, b)` (floor semantics, gradient `g_a − floor(a/b)·g_b`), `abs` (`abs(x)` = real modulus with the sign in the
gradient; `abs(re, im)` = the complex modulus of a pair), and the
polar/rectangular pair — `reim(magnitude,
phase)` gives the two real parts of `m·e^{iφ}` (`re² + im²` recovers `|z|²`,
gradient included), `polar(re, im)` and `magnitude(re, im)` the inverse.  So
a complex model quantity is carried as two real duals and a real observable
(e.g. `abs(lineshape)**2`) is formed from them.

Each of those is written **once** and decorated with `@dual` (exported),
which simply converts every argument to a `Fwd`: a number is just
`Fwd(value, 0)`, i.e. a **scalar** tangent, and numpy broadcasts it against a
real parameter vector — so a mixed expression like `2*sin(x) + 1` keeps the
vector gradient.  The call always returns a dual (tuples elementwise); take
`.value` for the plain number, and `.sigma` of a constant is 0.  There is no
second implementation to keep in sync:

```python
from tabpwa.fwd import dual, Fwd

@dual
def lorentz(m, m0, w):
    return w * w / ((m * m - m0 * m0) ** 2 + w * w)   # number or dual
```

`AmplitudeFractions` (fraction = `Σ w·|A_mask|² / Σ w·|A_all|²`) provides only
the **per-handle integrand**; chunking, loading and accumulation are the
fitter's (`sum_stream`), never the fraction class's:

```python
af  = AmplitudeFractions(fitter, fit_result)
out = f.sum_stream(lambda h: af.fwd_integrate([[1], [2], [1, 2]], h),
                   data=arrays, batch=50_000)      # [Fwd, Fwd, Fwd]
R   = out[0] / out[2]                              # value + exact gradient
band = R.sigma(fit_result.hess_inv)
```

The sample is given as **arrays** (`data=` a numpy dict) or left `None` for the
fitter's phase space — never a handle.  The handle resolves lazily: the given
arrays (loaded here, freed by `close()`), else `fitter._phsp_holder` from
`set_phsp` (used as-is, never freed), else a load of `fitter._phsp_np`.  A
batched run slices whichever arrays are in play, so it integrates the sample
you asked for, not the fitter's.  The load is **lazy and never whole-sample** in
that mode: `batch=` streams one chunk per `load_data` (a 120-event sample at
`batch=32` gives loads of 32/32/32/24 and leaves `af._handle is None`), so the
peak memory really is one chunk.

A `Fwd`'s gradient is **`x`-space** — the space `hess_inv` lives in — and the
only reduction from the kernel's resolved-name gradient to it is
`cm.full_gradient(grad_dict, resolved, x)`.  Resolved is *not* that space: it
holds aliases (`rhoB_width` is `rhoA_width`), bounded values
(`resolved = bounds(x)`, so `d resolved/dx` is 0.011 for `rhoA_width` in the
`config_amp` fixture) and unpacked names.  Indexing resolved names literally
into the `fwd_names()` vector drops 198 of 349 gradient names and gives
`sigma` 0.00759 instead of the true 0.003813.

**Bounds come in three SHAPES, and the shape is what the transform is.**
`set_range(name, lo, hi)` (config `var_range: {name: [lo, hi]}`) is the
two-sided sine; `set_range(name, lo, None)` / `[lo, null]` is a one-sided LOWER
bound, `set_range(name, None, hi)` the upper mirror, both with the UNIT-SCALED
map `y = lo + sqrt(x²+1) − 1` (branch `x ≥ 0`; upper: `y = hi − sqrt(x²+1) + 1`
on `x ≤ 0`).  No per-parameter `scale` exists and none may be added: a scale
would move the point where the map becomes linear, i.e. make the optimizer's
step unit parameter-dependent, which is what `gtol`/`eps` assume is fixed —
without it `|x| ≈ 1` is the quadratic region for every parameter and
`dy/dx → 1` in the bulk, so a parameter that wants to be large is not compressed
at all (the two-sided sine cannot do that: its branch is `±kπ/2`, half the range
width).  The open side is carried as `±inf` in `a`/`b`, so the code that clips a
value or a step inside a range needs no special case, and the saved JSON writes
`null`.  `cm.initial_values` draws a bounded slot ON the branch (rescaled from
`U(-π,π)`; `|u|/π` for a half-line), and a `default` outside its range WARNS: the
requested value is unreachable (the default and the range disagree — a config
error), so the start is placed just INSIDE the edge instead, at the nearest
point where `|dy/dx| = START_GRAD = 0.1` (`param/boundary.py`).  That inset is what
keeps a start usable: exactly on a wall `dNLL/dx = 0` with `F'' = |g_y|/k > 0`,
so a minimizer reads "converged" at iteration 0 — a wrong answer when the
optimum is INTERIOR.  Every shape is quadratically flat at its wall, so the
inset costs only 0.25 % of a range's width in `y` (5.0e-3 for a half-line)
while keeping 10 % of the y-gradient in `x`, far above any `gtol`.  The wall
itself is untouched — `forward`/`grad`/`inverse` keep their exact meaning — so
a fit genuinely pulled outwards still converges ONTO the edge.

A BINDING soft range is REPORTED, not repaired: the edge of the sine IS the
bound and it sits at a FINITE `x = ±kπ/2` (the arctan needed `1e15`), so
"at the boundary" is `value ≈ a|b` within a share of the width —
`Fitter.WALL_TOL = 1e-3`, since the delta σ is already ~7× wrong there —
`Fitter.boundary_report(result)` lists those slots with their edge, and
`fit()` / `get_uncertainties()` raise a `RuntimeWarning` naming them.  No sigma
exists at a wall — the transform's limit, not the model's: `dy/dx = 0` at the
edge, so the delta σ collapses and `H_xx` there (`= |g_y|/k`) is set by the pull,
not by the likelihood — while the LOCATION and every OTHER parameter stay
correct, because the bound map is per-slot diagonal.  The map is the PLAIN sine
(`x` is never clamped): at the edge `y' = 0`, `y'' = −1/k`, so `F = NLL(y(x))`
has `F'' = |g_y|/k > 0` and the edge is a proper, unique, positively curved
minimum in `x` — MEASURED on a binding range: `x* = 7.4539` against the branch
end `7.4524`, `y* − b = −2.3e-7`, `H_xx = +0.129`, converged.  A clamp would pin
everything past the edge to one value (`dNLL/dx = 0` on a half-line, a
non-unique minimiser, `H_xx = 0`) — the failure this shape avoids, and the reason
the fit is not "pinned" at the edge.  The remedy for a binding range is to
widen/remove it and refit, or to read a one-sided interval from the profile
likelihood; the code warns rather than masking a sub-block.

**Two curvature frames, and only one of them is `hess_inv`.**
`compute_numerical_hessian(x)` defaults to `space='x'` (the optimizer frame:
`inv` of it is the `hess_inv` that `fwd`/`cal_uncertainties`/`profile` chain
through `dx`), and `space='bounded'` differences the AFTER-BOUNDS value
`y = bound(x)` of every free slot instead — `d²NLL/dy²`, with the step taken in
`y` units and clipped inside the range.  It is not a transformed matrix: the
pipeline takes a START CUT, `cm.resolve(..., start_after='bounds')` /
`cm.full_gradient(..., start_after='bounds')` (the mirror of `stop_after`), so
`Fitter.get_nll(y, start_after='bounds')` returns `dNLL/dy` directly and the
shared `fd_hess` (per-slot steps) produces the matrix.  The `d²x/dy²` term comes
out of that by construction; `start_after` is part of the `build_params` cache
key, `get_nll` does not let a `y` call overwrite `_last_xk` (the interrupt
checkpoint is an x vector), and an out-of-range `y` raises instead of being
extrapolated.
`get_uncertainties(space='bounded', use_cached=False)` inverts THAT and reports
the physical sigmas directly (no `|dy/dx|` scaling), which is the only route
that survives a parameter near or at a range edge: there `dy/dx → 0`, so the
x-space route is mis-scaled and drops the `g·d²x/dy²` term.  Measured on the
sine bound (range width 9.49, branch `±7.45`): at mid-range the two frames agree
exactly (ratio 1.000); 1 % from the edge the delta σ is 0.41× the bounded one,
0.1 % → 0.15×, 0.01 % → 0.048× (0.056 against 1.17).  The sine also keeps
`cond(H_x)` sane (1.8e2 there, against 1.1e11 for the arctan it replaced).  A
BINDING soft range converges ONTO the edge (`x* = 7.4539` against the branch end
`7.4524`, `y* − b = −2.3e-7`, `H_xx = +0.129` — PD, because `F'' = |g_y|/k`), but
no σ is defined there: `dy/dx = 0`, so the delta σ collapses and the bounded
route refuses within `_HESS_WALL_TOL = 1e-6` of the width, naming the profile
likelihood as the one-sided answer.  A
bounded-space matrix is returned under its OWN name —
`unc, res.hess_inv_bounded = get_uncertainties(..., return_hess_inv=True,
space='bounded')`, the attribute that `space='bounded'` reads back (assigning it
to `res.hess_inv` is wrong: that one is chained through `dx`); it is also
persisted as its OWN file — `save_params(..., bounded_errors=True)` writes
`*_error_matrix_bounded.npy` BESIDE the x-space `*_error_matrix.npy` (a file name
is the tag a reader sees), `load_results` restores it as
`res.hess_inv_bounded`, and `get_uncertainties(space='bounded')` reuses it
instead of recomputing (`use_cached=False` forces the `2·N` evaluations).  The
JSON states the frame of every block — `error_frame: "value_bounded"`,
`hess_inv_frame: "x"`, `hess_inv_bounded_frame` when the second file exists —
because the `error` dict was ALWAYS after-bounds while the matrix was x, and
nothing said so.  A parameter sitting exactly ON a bound has no finite step and
raises — a one-sided interval is the profile likelihood's job.

`Fitter.fwd_of(value, grad_dict, x)` is that single
assembly point, and **requires** the point: no fallback to `_last_xk` (a stale
`x` chains to the wrong gradient while the value stays identical, so nothing
downstream can notice).  `sum_stream(fn, resolved, x=…, batch=…)`'s param-dict
form demands `x` for the same reason.

`af.fwd_integrate(masks, handle)` delegates to it and returns one `Fwd` per
mask (there are no `phys=`/`x=` overrides: they were removed as silently
wrong); it never loads or frees, which is what makes it a `sum_stream` chunk
callback.  A mask over a *fixed* coupling legitimately has
a zero gradient.

`fractions(masks, denominator=None, param_names=None, jac=True, batch=None)`
— `batch=None` keeps `cal_uncertainties_multi` (analytic gradients by resolved
name, reduced to `x` inside it), `batch=N` streams
through `sum_stream` and takes `R.sigma(hess_inv)` on the dual that already
spans `x`.  All three agree to 1e-9, blinded or not.

**Two-sample ratio — `IntegrationRatio`** divides two `AmplitudeFractions`
(one per sample: ``rec = AmplitudeFractions(f, r, data=rec_arrays)`` and
``flat = AmplitudeFractions(f, r)`` for the fit's phase space) to give

    R(M) = Mean_1(|A_M|²) / Mean_2(|A_M|²)
         = [Σ_1 w|A_M|² / Σ_1 w] / [Σ_2 w|A_M|² / Σ_2 w]

The default samples (reconstructed phase space over flat phase space) make it
``∫|A|² ε(x)/ε0 dx / ∫|A|² dx`` with ``ε0 = N_remain/N_gen``.  It reuses the
same integration and mask interface: ``ratio(masks=None, batch=None)`` returns
``(values, errors)`` (delta method with ``fit_result.hess_inv``, same as
``fractions``), ``fwd(masks=None, batch=None)`` returns the ``Fwd`` duals
``mean(1)/mean(2)`` with gradients in ``x`` so ``R.sigma(C)`` /
``R.cov(R', C)`` include the cross-covariance of the two integrals, and
``from_samples(fitter, fit_result, sample1, sample2=None)`` builds the two
``AmplitudeFractions`` from arrays or a dataset prefix (``sample2=None`` = the
fitter's flat phase space).  A mask is a partial-wave ck subset like
``fractions``, with stricter validation (negative, non-integer and out-of-range
indices are rejected).  ``scripts/calc_integration_ratio.py`` builds this
object for ``data.phsp`` and ``data.phsp_noeff`` and reports
``[mean_noeff(|A_i|²)/mean_noeff(|A|²)] *
[mean_phsp(|A|²)/mean_noeff(|A|²)]`` for all waves and each resonance.
``mean(sample, masks=None, batch=None)`` exposes the per-sample
weighted means as ``Fwd`` duals, so arbitrary expressions stay exact and share
one ``x`` space — e.g. ``m1[0] * m1[2] / m2[1] / m2[1]`` — with ``sigma`` /
``cov`` from the fit covariance.

**Which frame they evaluate at is not a detail.**  Blinding is display-only:
the program always works with the real physics (`build_params(x)[1]`, the
model frame — what the kernel, the likelihood and the fit use), and
`report_params(x)` returns those real values *minus* the seed-derived offset,
i.e. the real value hidden behind an unknown bias, for printing and saving.
Nothing internal consumes the report frame.  So every derivative here is taken around the **model** frame (`fd_jacobian`, `cal_uncertainties_multi`, `fwd_of`'s default).

`jac=False` sweeps finite differences over the flat slots — aliases move
together and the bounds Jacobian is included, so it cannot be wrong — and
`batch=` streams it like the analytic route (at `2·len(x)` evaluations, so the
loads multiply; that is the price of finite differences).

`Fitter.fd_jacobian(fn, …, names=None)` is the one FD entry point: `names=None`
is that flat-slot sweep, `names=[…]` steps those resolved values and chains to
`x` analytically (`2·len(names)` evaluations instead of `2·len(x)`).  The named
form is for an observable with a small **genuinely complete** set (a
Breit-Wigner mass/width — `get_bw_params` passes exactly its 2 names); it is
not a shortcut for a fraction, which depends on every parameter the model
consumes (more names than `x` on the `pwa_gen` fixtures), so `fractions` only
offers the `x` sweep.  A requested name that is not resolved warns rather than
being silently dropped.

The mask memo is cleared per evaluation: a stale memo silently returns zero errors.

`scripts/calc_fractions.py` / `calc_first_decay_fractions.py` expose this as
`--batch N`, and every fraction script takes its sample from
`Fitter.load_dataset(prefix, path=…, max_events=…)` — the config-aware loader,
whose angle layout comes from `kernel_config["angle_k"]`.  The static
`Fitter.load_npz` must not be used for a sample: its `n_angle_comp` defaults
to 3 (legacy B→4π), so a pure-PWA config loads into the wrong shape.

For a **curve or grid** (many outputs, few parameters) don't build one dual
per point by hand — take the FD Jacobian and map it:

```python
def intensity(phys, grid):          # a REAL observable
    return abs(lineshape(phys, grid))**2

y, J = f.fd_jacobian(intensity, (m_grid,), fit_result=result)   # no lambda
duals = rows(y, J)                  # one Fwd per grid point
band  = [d.sigma(cov) for d in duals]
```

`fd_jacobian(fn, args=(), kwargs=None, *, fit_result=…, x=…, rel=…, names=…)` calls
`fn(phys, *args, **kwargs)` with the extra arguments given **explicitly**
(not collected variadically), so the fitter's own keywords can never be
swallowed by the callable's `**kwargs`.  It uses central differences in
**`x` space** — step `j` moves flat slot `j` and re-resolves
(`build_params(x ± h·e_j)[1]`, the model frame — *not* the blinded
`report_params`), so `J[i, j] = ∂values[i]/∂x[j]` and
`rows(y, J).sigma(hinv)` is the correct error.  It costs `2·n_var` evaluations and returns
`(values, J)` with `J[i, j] = ∂ value_i / ∂ x_j` — the row layout `rows()`
turns into duals.  That is the cheap form for a mass scan: one vectorised
evaluation of the grid plus `2·n_var` tangent sweeps, not `n_points` scalar
dual chains.
The observable must be **real** (`Re`, `Im`, `|y|²`, a ratio …): `Fwd` is
real-valued, so a complex return raises rather than being silently truncated
(`abs(lineshape(...))**2` above, not the complex `lineshape` itself).

Scope: linear accumulation per sample (what the kernel already returns as
value + `grads`) plus closed-form post-processing on the accumulated
scalars.  It is **not** a general autodiff — no per-event arrays, no graph,
no model re-evaluation; a quantity that needs the model at changed
parameters stays a kernel call (analytic) or finite differences.  Cost is
O(n_params) per operation and in practice numpy-overhead bound: ~1–2.6 µs
per op at `n_var` 50 *and* 1000 (`tests/benchmark_fwd.py`), i.e. ~20 µs for
a mask set — against a kernel `compute` of 0.5–30 ms.
