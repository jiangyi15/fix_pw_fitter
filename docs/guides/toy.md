# Toy samples — implementation

`generate_toy` / `generate_toy_bg` / `generate_phsp`: the sample law, the
ceiling, progress/persistence and the background column.

## Toy data (`Fitter.generate_toy`) — the sample's law, its ceiling, its norm

THREE entry points, each producing only its own sample:
`generate_toy(x0, n, *, seed, top_p, maxp, fbg, stats)`,
`generate_toy_bg(x0, n, *, purity, bg, …)` (the mixture) and
`generate_phsp(n, *, seed, top_p, bkg, momenta, stats)` (the norm).  There is no
`n_phsp` inside the toy: accept–reject needs only `P` and a ceiling (a constant
factor cancels), so the normalisation integral is a separate call.  The toy's
rows are the MODEL's whole event buffer (mass/q/angle/weight plus whatever the
model adds), never a fixed key set.

WHICH generator runs is the model's: `AmplitudeModel.toy_generator()` returns
`None` for the generic accept–reject (`tabpwa/toy_pwa.py`, which needs only
`build_event_data`, the parameter layer and a backend), and `FlavourTagMix`
returns its own for `frac`/`time` (it refuses `top_p`/`maxp`, building its own
phase space).  A hook is called with the FLAT `x0` and must go through
`build_params`; handing it an already-RESOLVED dict re-resolves it through the
constraint manager and moves the generating point (~2× on the masses) while
`ToyStats.truth` still reports `x0`.

The per-event law lives in the CONFIG, once: `data.extra_var.<name>.random` is a
NUMPY call `{dist: <RandomState method>, **kwargs}` (`uniform`, `choice`,
`exponential`, …), and `AmplitudeModel.mixing_inputs(n, rng)` fills the columns
the model declares in `extra_columns`, so the toy signal and a background drawn
from the same declaration carry the same law.  `default:` alone is a constant,
and an undeclared column falls back to `time ~ U(0, TIME_MAX)` /
`frac ∈ {0, 1}`.  Both sides evaluate it with a `RandomState` (a numpy call on a
`Generator` would accept a different method set).

The ceiling is in/out: `stats.maxp` comes back and goes in as `maxp=` (it is a
property of the parameter point and the topology), `maxp_scale < 1` is refused
(a raise cannot lower a maximum) and the `guess/new` thinning is exact because a
raise precedes its own batch's acceptance — `raise_ceiling` is the ONE
implementation, shared with the background draw and with the time-dependent
engine (whose `p_max_margin` is a MARGIN, not a fixed bound: a later batch above
it raises and re-thins, the same rule).

PROGRESS AND PERSISTENCE ARE OPT-IN KNOBS on both engines:
`progress=True` prints ONE throttled line per second (`ToyProgress`: accepted/
target, batches, flat tried, efficiency, rate, elapsed, ceiling; `None`, the
default, is AUTO — on only for a terminal, so a log or a test stays quiet), and
`cache_dir=` checkpoints to disk and RESUMES: every accepted batch is appended as
`chunk_NNNNNN.npz` and `state.json` (counters, the ceiling, the RNG state) is
replaced atomically after it, so a `max_loops`/wall-clock kill loses nothing and
the next call with the same directory continues the SAME sub-seed stream — the
resumed sample is bit-identical to an uninterrupted run at that seed (gated).
A cache belongs to a SIGNATURE (`toy_cache_signature`: engine, target, seed,
resolved-parameter digest, model name, kernel-config digest), so another point in
the same directory raises instead of blending two samples; a finished one starts
over; and `cache_dir` needs an explicit seed because the seed is part of that
signature.  `ToyCache` is ONE implementation, used by both engines.

THE RUNAWAY GUARD IS A NO-PROGRESS WINDOW, never a total candidate budget:
`stall_loops` (default 1000 batches) raises when that many CONSECUTIVE batches
accept nothing, and `max_loops` defaults to `None` (an optional hard cap).  A
peaked, low-efficiency amplitude runs as long as it keeps accepting — a fixed
candidate cap (the old 20 M) is wrong for exactly that model — while a dead
density (a ceiling far above the true maximum, or a zero support) still fails
in bounded time.  Both engines share the rule: `toy_pwa_generate` and
`toy_generator.toy_generate`.

THE BACKGROUND COLUMN IS A SHAPE, never a normalisation: `bkg = fbg(events)` in
the toy (`None` → ones; `fbg=lambda x: np.zeros(...)` for a strict signal-only
column), `bg(...)` in the mixture and `bkg(...)` in the norm — one evaluator,
`toy_pwa.bkg_values` (uniform for `None`; refuses a wrong length, non-finite or
negative values).  The AMOUNT is `set_data`'s: the scale is
`s = (1-p)/p / N_b` with `N_b` the norm sample's mean, so the norm must be built
with the SAME function — and it is applied at COMPUTE time through the identity
`log(P/norm + s·b) = log(P/(norm·s) + b) + log s` (the data column stays raw;
see `_compute_bkg_scale`).  Counts are two Poisson draws (`n·p`, `n·(1-p)`); an
EMPTY draw raises rather than returning a buffer with no `mass`; `purity`
defaults to `config_purity()` (top-level → `data.purity` → `data.bg_frac`), and
`p` outside `(0, 1]` is generation-only/refused — `set_data` requires
`0 < p <= 1` (the scale divides by `p`).

Tests: `tests/test_gen_toy.py` (every model shape, the TD law, the ceiling, the
refusals) and `tests/test_toy_generator.py` (the `draw_extra` vocabulary).

## Background normalisation is an INPUT (design; not implemented)

`N_b` — the integral of the background shape over the normalisation region — is
a property of the **background model and the data-taking** (a sideband estimate,
an MC integral, an external yield), not of the phase-space sample that happens
to be loaded.  The intended design sets it explicitly
(`set_bkg_normalisation(N_b)` / `N_b=` on the dataset spec) so that `set_data`
does NOT depend on `set_phsp`, and the scale `s = (1-p)/(p·N_b)` and
`log_purity_const` follow from the two inputs.  The tree still derives `N_b`
from the phsp sample in `Fitter.set_phsp`, but the scale is resolved at COMPUTE
time (the norm identity), so `set_data` and `set_phsp` ARE order-independent —
the remaining debt is only that `N_b` is derived rather than explicit, and a
phsp-derived `N_b` must not be read as the physical quantity.  Normative text:
`docs/design/likelihood_layer.md` §7.4.
