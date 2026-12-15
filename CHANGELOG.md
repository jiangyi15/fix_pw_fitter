# Changelog

All notable changes to TabPWA are documented here.  The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) — at `0.x` a minor
bump may change the API, a patch bump may not.

**Where the number lives.** `src/tabpwa/_version.py` is the ONE source;
`pyproject.toml` reads it, and `tabpwa.__version__`,
`python -m tabpwa --version` and `python run_fit.py --version` all report it
(`tests/test_version.py` fails if a surface drifts).

**How to change it.** Every user-visible change (behaviour, API, CLI, numerical
result, file format) gets a bullet under `[Unreleased]`, in the same commit.
A release moves that block under a new dated `## [X.Y.Z]` heading, bumps
`_version.py`, and tags `vX.Y.Z`.

## [Unreleased]

### Added

- **`scripts/calc_integration_ratio.py`**: computes the two-sample ratio
  `(mean_phsp_noeff(|A_i|²)/mean_phsp_noeff(|A|²)) *
  (mean_phsp(|A|²)/mean_phsp_noeff(|A|²))` for all waves or each resonance
  (from `data.phsp` and `data.phsp_noeff`, or `--phsp` / `--phsp-noeff`),
  with errors from `fit_result.hess_inv`, `--batch` streaming and optional CSV.
- **`IntegrationRatio`** (`tabpwa.amp_frac`): ratio of two samples' mean
  `|A|²` — `Mean_1(|A|²) / Mean_2(|A|²)` — divided from two
  `AmplitudeFractions` (reconstructed phase space over flat phase space gives
  `∫|A|² ε/ε0 dx / ∫|A|² dx`, `ε0 = N_remain/N_gen`).  Partial-wave masks,
  `Fwd` gradients in `x`, delta-method errors from `fit_result.hess_inv` and
  `batch=` streaming; `mean(sample)` exposes the per-sample weighted means as
  `Fwd` duals for arbitrary exact combinations, and `from_samples` builds the
  two instances from arrays or a configured dataset prefix.
- **Decay models** (`decay_tree.DecayModel`): a decay vertex gets a registered
  model like a particle (`register_decay_model` / `build_decay_model`, selected
  by the decay entry's `model:`, default `ls` — the LS partial-wave
  enumeration).  `get_ls_list` /
  `get_ls_names` delegate to it — the default reproduces the historical code bit
  for bit — and the barrier is DELEGATED (`bw_form_factor.decay_barrier`, one
  rule behind `BaseModel._barrier` and `DecayModel.barrier(L)`).  `gls_cpv_aabar`
  is accepted as a legacy alias of `ls`.
- **`coupling: <name>`** (a decay kwarg; `helicity_params: true` is the
  historical alias of `coupling: helicity`): a DECLARED coupling basis,
  resolved through `register_coupling_basis` / `build_coupling_transform`, so
  no decay model chooses a basis itself.  `helicity` replaces the fitted `g_ls`
  with the CG-space helicity couplings `H_{λ1,λ2}` (`DecayHelicityTransform`,
  `g = A⁻¹H`; outputs = the decay's `g_ls` slots).  It requires
  `len(ls) == rank` and refuses at construction otherwise, naming
  `ls_selector: qr`; `CKProduct`, the kernel, the norm and the likelihood are
  untouched, and `BuildKernelParams` is unchanged: the transform inverts the
  `g` polar chart itself; at exactly `g = 0` `dQ/dθ = 0` and the pair pins only
  the radial component, so the quotient is set to 0 (a minimal-norm /
  radial-projection CONVENTION, not a computable limit; the exact value would
  need the constraint-side one `CKProduct` would expose — open).  Opt-in per
  decay; the default `pwa` and
  `pwa_gen` lists both include `AmplitudeModel.decay_transforms()`.  The
  constraint plugins are unchanged (they fix names; with `H` a fixed `g_ls` is
  produced and the fix has no effect — pin an `H` slot for the gauge).
  **CP blocks are refused** for the `H` basis in v1 (no `g_lsbar` producer).
  Fixture
  `tests/test_decay_model.py`.

- **`tabpwa.plot_model` / `model_curve` / `plot_argand` / `plot_intensity`**
  (`particle_model.plotting`): illustrative **Argand** + intensity plots of a
  registered particle model.  The input is the particle's normal config entry
  (`config={"model": "BW", "mass": 0.775, "width": 0.1}`) or a whole config;
  the common parts (`DEFAULT_CONFIG`: the `res -> pip pim` decay and the
  daughter masses) keep their defaults, so `q0` is built exactly as a
  `Fitter` builds it.  `plot_model` returns a `ModelPlot` handle
  (`.argand`, `.intensity`, `.figure`), so comparing settings or models is one
  more call with `ax=` on it.  Each particle model's `__doc__` carries the
  script that draws its documentation figure (`.. plot-script::`), which the
  docs build runs and shows on the page.

- `ls_selector: qr` — a per-decay kwarg (`A: [B, C, {ls_selector: qr}]`) that
  keeps only an INDEPENDENT LS basis.  `decay_tree.ls_selector_qr` builds the
  LS → helicity matrix (the `g_ls` pre-factor) and keeps the pivot columns of
  its QR (the first nonzero of each row of R, TFPWA's selection), in the
  original order; the rank is the number of independent helicity amplitudes, so a redundant `(l, s)` pair (a flat `g_ls`
  direction) is dropped.  It matters for RESTRICTED daughter helicities (a
  transverse photon, `spins: [-1, 1]`): measured `J=0 → 1(±1) + 2` has two LS
  waves and one helicity amplitude.  With the full `−J…J` set the basis is
  already independent and nothing is dropped (except a coupling forbidden
  outright, which becomes an empty list and is refused); `qr` is the only
  registration (`register_ls_selector` / `apply_ls_selector`), the list is
  cached on the model (`p_break`/`ls_selector` are construction-time kwargs),
  and a decay without the kwarg is unchanged.  The kept waves are renumbered as a subsequence, so a
  constraint file naming `…_g_ls_2` binds a different physical wave, and
  `BasisModel.default_L` follows the kept list.  Fixture
  `tests/test_ls_selector.py`.

- `preprocessor: kernel` — a compiled CPU row kernel
  (`cpu/kernels_cpu_kin.c`, plan-driven and index-only: leaf order, node
  children, subtree members, block permutations, angle columns) that evaluates
  `mass`/`q`/`angle` for a batch.  MEASURED 120× over the numpy reference on a
  five-final config (0.55 Mev/s numpy → 3.55 single-thread = 6.5×, 44 Mev/s at
  16 threads = 80×, 5·10⁵ events); gated
  as a per-quantity MAX diff on seven fixture shapes, including five finals
  (three levels), identical/CP blocks, a `J=1/2` final and the TD 4π geometry.
  It refuses the ALIGNMENT case (spinful finals shared by more than one active
  topology, where the numpy fill appends Euler columns).  The model's declared
  per-event columns (`frac`/`time`) arrive as constructor arguments and pass
  through, a missing one at its declared default — the class branches on no
  model and no structure, and no `B→4π` rule is needed because the tree rows
  already coincide with the legacy 24-row fill.
  A node's subtree sum is now SORTED (both the numpy path and the kernel):
  `_subtree_sets` returns a set, so an unsorted sum followed `PYTHONHASHSEED` and
  an inner 4-momentum (hence `mass`/`q`, the barrier factors and the last bits
  of P) differed between PROCESSES — a bit-level reproducibility defect, not a
  speed one; measured identical `sub_slot` and `q` digest across seeds now, and
  the change is ulp-level (gated at 1e-12).
- The momentum → kernel-row stage is a registered **preprocessor**
  (`tabpwa/preprocess.py`), selected by `Fitter(preprocessor=…)` or
  `data.preprocessor` — a name, a dict with kwargs, or a LIST, which is a
  pipeline — one dict in, one dict out (`momenta` plus the per-event columns), so
  every stage is `data -> data` and no stage declares a role: the order is the
  whole contract.  Each stage IMPLEMENTS the rows from the decay tree (no
  model, no kernel config); `numpy` is the reference and `kernel` the compiled
  sibling, so the seam is `array_equal` to the primitive; an unknown name fails
  at construction with the registered list.  A model alone builds a working
  preprocessor (the tree and the declared columns are all it needs).  A precomputed `{prefix}_arr` sample
  bypasses it; both toy engines (the generic accept–reject/background loop and
  the TD `toy_generator`) use the same builder, so a toy's rows cannot come from
  a different layout than the fit's (the TD engine's `dat_order → finals` column
  mapping is part of that — see Fixed).  Fixture `tests/test_preprocessor.py`; the two config values that
  named a phantom stage are corrected (`p4_directly` is an amplitude-model
  alias; `strip` never existed).
- Prebuilt kernels: `ensure()` now prefers a binary shipped beside the
  sources (a `tabpwa-cuda` platform wheel) over compiling, via a manifest
  (`.tabpwa_built.json`: source digest, cudart major, SASS archs + the PTX
  virtual archs, so a wheel built for one SM is refused on an older one).  The
  wheel carries its own `libcudart.so.<major>` and finds it with **RPATH
  `$ORIGIN`** — one entry on every kernel, expanded by the loader from the
  kernel's own location, so the runtime is next to it at any cwd and on any
  machine.  An EMPTY ENTRY (`$ORIGIN:`) is not the same thing: it searches the
  working directory (measured), which is non-deterministic and a hijack vector.
  The split ships the binaries, the runtime and the manifest — not the `.cu`
  sources (the core ships those; two owners of one path means uninstalling the
  split deletes them).  A
  local build whose key matches still wins (it is native); an incompatible
  or absent manifest falls back to the source build, and with neither a
  shipped binary nor `nvcc` the failure now says what to install.  No binary
  is committed to this tree — the core wheel still ships sources only.
- `tabpwa.backends` loads the platform families as **optional** imports: `tabpwa.cuda.backends` and `tabpwa.cpu.backends` are imported for their registrations, and a family that is not installed registers nothing (`LOADED_FAMILIES` reports what was found).  A family is a subpackage, so a split distribution keeps the same import path — its wheel ships `tabpwa/cuda/` and must not carry the parent `tabpwa/__init__.py` (a second copy is overwritten on install and deleted on uninstall).  `auto` only names leaves it can see (otherwise it falls back to the NumPy reference) and `cuda_state()` reports `has_cuda=False` for an absent family instead of raising; a missing DEPENDENCY (`cffi`) still raises.  This is the seam that lets a family ship as its own distribution — the bundled tree is unchanged (both families present).
- `tabpwa.backends.PlainHandle`: a ``dict`` subclass with a no-op ``free()``, now returned by the NumPy backends' ``load_data``.  Nothing is allocated on the CPU path (the arrays stay the caller's, zero copy), so the handle had no ``free`` at all and any generic consumer had to ``hasattr`` it; with the subclass the handle contract is uniform (`h["mass"]`, ``isinstance(h, dict)`` and iteration all still work).
- `streaming` backend (`tabpwa/backends/streaming.py`, `delegate`, universal): computes a sample one chunk at a time and keeps none of it on the device.  Model- and device-agnostic: `base` is any registered backend (default `auto`), so it works over the flat tiles, the v4 PWA kernels or the NumPy references on a GPU-less box; the constructor forwards only the keywords the base accepts and refuses a grouped stream (`resolution_size > 1`) on a base with no grouped objective (the base's `resolution_size` is reconciled whatever the spelling — `1` adopts the base's, an explicit `> 1` that disagrees raises).  `load_data` stores the host arrays and a chunk plan aligned to whole `resolution_size` groups (the chunk length is the base's own `cap`), `compute` hands each chunk to `base`, adds the partial Q and gradient blocks, writes `P` at the offset and frees the chunk.  Holds **0.0 MiB** per sample between calls (measured at `load_data` and after a compute) against 138 / 412 MiB for the resident path at 200 k / 600 k events on the production shape, at **4.8-5.2x** the resident time per compute.  Its chunk is its own knob — `chunk_events`, independent of the base's `batch_size` and floored to whole `resolution_size` groups — and a bigger chunk trades memory for speed: at 600 k events, 25 k / 50 k / 200 k / 600 k give 5.2x / 4.85x / 4.6x / 4.6x with peaks of 17 / 34 / 137 / 412 MiB — the base's load runs the interpolation fills, so this is the OOM fallback rather than a speed option.  `create_backend({"name": "streaming", "base": "cuda_flat_pwa_gen_s0e2", "batch_size": 50000}, ...)`; Q and gradients agree with the resident path to 1e-12 (summation order) and `P` is bit-identical.
- `tabpwa.backends.cost_model.CostModel` + `tabpwa.cuda.cost_flat_pwa_gen`: an analytic cost model for the flat `pwa_gen` tiles, declared per kernel.  It predicts a compute's Mev/s from the kernel config and the device's fp64 rate, and reports the GPU memory in three tiers.  The cost unit is the fp64 WARP INSTRUCTION, because on a 1:64 part one occupies the pipe for `32/lanes` cycles whatever fraction of its lanes is active — that quantisation is the shape dependence, and it is why two configs with 2x the waves and 2x the non-zeros cost the same and measure the same 12.8 ns/event.  Counted against ncu: 157.78 / 79.13 / 79.13 / 95.08 / 36.88 instructions per event on five shapes (−3.1 % … +3.4 %), and the rate to −5.5 % … +1.7 %.  MEMORY is three tiers — per event x `ne`, the `cap`-sized scratch allocated once in `create` (`cap = pick_cap(batch_size, rsize)`, a pinned mirror of `gps02_chunk`), and the context's tables as one pool page — and the per-event tier reproduces the `monitor.free_bytes` deltas EXACTLY (138.00 MiB at 200 k and 412.00 MiB at 600 k on the production shape).  `cuda_flat_pwa_gen_s0e`, `_s0e2` and `_ampcache` each declare one (`cost_model = staticmethod(...)`); `cost_model.estimate(kc, backend)` finds it through the registry and answers `None` where none is declared (`gen2`/`s0c` switch binding resource with the shape, so a single fp64 rate does not describe them).  No backend behaviour, kernel or numerical result changes; the harness is `tests/benchmark_cost_model.py`.
- `tabpwa.param.polar_to_reim` / `reim_vjp`: the plain-number polar chart of a
  complex parameter (`z = r·e^{iθ}`, signed radius) and its vector-Jacobian
  product.  Forward: `(x, y) = (r·cos θ, r·sin θ)`; backward:
  `(g_r, g_θ) = Jᵀ(g_x, g_y) = (cos θ·g_x + sin θ·g_y, r·(−sin θ·g_x + cos θ·g_y))`.
  `det J = r`, so the VJP is finite at `r = 0` (where `g_θ = 0`) while the
  inverse map is singular and is not provided; forward-mode duals keep using
  `tabpwa.fwd.reim`.  A transform that reads `re`/`im` can call these inside
  its own `forward`/`backward` instead of being registered as a separate stage.
- `spline_c_idx` particle model (`particle_model/spline_c_idx_model.py`): a
  COMPLEX cubic spline in the daughter invariant mass, carried by the
  NUMERATOR as a `BasisModel` — TFPWA's `Interp1DSplineIdx` construction (the
  `spline_xi_matrix` port; `bc_type: not-a-knot`), with the knot values as the
  fitted complex coefficients (`{name}_point_{i}r` / `{name}_point_{i}i`;
  `with_bound: false` by default pins the end knots to 0 and fits the N−2
  inner ones).  The denominator is the constant row `[1]`, so `pwa_gen`
  expands one flat `ck` slot per fitted knot and
  `|A|^2 ∝ |Σ_i c_i·B_i(m)|^2`; `outside: spline` keeps TFPWA's cubic
  continuation outside the support (`outside: zero` returns 0 there, TFPWA's
  `spline_c` twin), and the plain `pwa` path refuses the model naming
  `amp_model: pwa_gen`.  A numerator model whose weights ARE its parameters is
  now accepted by `pwa_gen` without a basis transform.  `drop_unit_factors`
  additionally requires a factor's NUMERATOR to be 1 before dropping it, so a
  unit denominator no longer hides a numerator expansion (`skip` unchanged),
  and it now raises on a present-but-unreadable numerator axis (a deduped
  config's 2-D `num_table`) instead of silently restoring the old rule.
- Config-declared plugins: a top-level `plugin: [module, …]` (also `plugins:`, or
  a bare string) makes `Fitter` import those modules right after loading the
  config — before the amplitude model is built and before the backend is
  resolved — so a package that registers a backend/model needs no `import` in
  the calling script and no entry-point machinery.  The import is idempotent; a
  failure names the plugin and the config.  `tabpwa.plugins.load_plugins` is the
  same entry for a caller building a `BaseModel` directly.  A config is trusted
  input (importing a plugin runs code).

- `mpi_service` backend (`tabpwa/backends/mpi_service_backend.py`, tags
  `delegate`+`external`): the PROGRAM runs once and the MPI job is a CHILD —
  `mpiexec -n N python -m tabpwa.mpi_worker` started lazily on the first
  `load_data`, rank 0 driven over a Unix socket (stdio cannot carry it: the
  launcher muxes the child's stdin).  The worker loop bcasts each op and calls
  the ORDINARY `mpi` backend on every rank, so slicing, device binding, the
  build barrier and the reduction exist once.  The driver imports no `mpi4py`
  and has no rank, so a program writes output once; `n_procs` is required,
  `local` is a leaf, nesting inside an MPI/Slurm step is refused, and lifecycle
  is `shutdown`→`terminate`→`kill` with an `atexit` reaper.  `ship` loading in
  v1.  Design `docs/mpi_service_design.md`, as built `docs/mpi_service.md`.

- `mpi` backend (`tabpwa/backends/mpi_backend.py`, tags `delegate`+`external`): N ranks
  under `mpiexec`, one contiguous slice each (`split_offsets`, weighted/align-
  aware), with `Q`, every gradient block and `grads["norm"]` reduced by
  `allreduce(SUM)`; the per-event `P` is allgathered only when
  `return_p=True`.  Rank→device binding by node-local rank (a launcher-set
  `CUDA_VISIBLE_DEVICES` wins; a rank with no GPU raises), the first kernel
  build serialised across ranks, and `shard` nested inside a rank refused.
  The package stays transport-agnostic: no rank or launcher logic outside the
  backend; the CLI (`run_fit.py`) asks the backend's `rank` and writes on
  rank 0 only.
  `local` must be one concrete kernel per rank (a delegate/composer is
  refused by tag); a launcher-set `CUDA_VISIBLE_DEVICES` is respected — one
  entry is this task's GPU, a node-level list is indexed by the node-local rank
  (Slurm `--gres=gpu:N`), and an empty value hides every device.  The first compute broadcasts rank 0's parameters (an unseeded
  `initial_values()` differs per process), a rank with an empty slice or no
  device aborts the job with its message instead of hanging the peers, and an
  `mpi` backend inside a `shard` worker is refused.
  Optional extra `tabpwa[mpi]` (mpi4py, lazy import).  Design:
  `docs/mpi_backend_design.md`; as built and measured: `docs/mpi_backend.md`;
  deployment: `docs/slurm.md`.

### Added (pwa_gen factor-level dedup)

- `cuda_flat_pwa_gen_fslot` (`pwa_gen`): a case-1 copy of
  `cuda_flat_pwa_gen2` that runs the coefficient-gradient sweep over distinct
  FACTOR rows — `(wave, factor)` gamma rows grouped across waves and across the
  factor axis — instead of the parent's wave blocks, so two topologies that
  share a resonance compute it once.  Backward only (phase 1, `Q`, `P`, `dck`
  and `norm` are the parent's, and `dcoeff` is the same sum re-associated:
  measured 5 ulp (`_mb`) / 26 ulp (`mb2`) against the parent, at or below gen2's OWN run-to-run spread), and
  gated: it engages only when `n_res > 1` and `n_fslot < n_slot·n_res` — a real
  saving against the parent's own dot count (at equality the extra reduction
  buys nothing and measured 4 % slower), otherwise the parent's path runs
  unchanged (`n_res == 1` always).  No `n_res1`
  tag — it takes a multi-BW chain.

### Added (toy generation)

- `generate_toy(progress=True)` prints one throttled progress line per second
  (accepted/target, batches, flat tried, efficiency, rate, elapsed, ceiling);
  the default `None` is AUTO — on only for a terminal, so scripts and logs stay
  quiet.  Both engines report through the one `toy_pwa.ToyProgress`.
- `generate_toy(cache_dir=…)` checkpoints the accepted pool to a directory and
  RESUMES from it: each accepted batch is appended as `chunk_NNNNNN.npz`, and
  `state.json` (counters, the ceiling, the RNG state) is replaced atomically
  after it, so a wall-clock kill or a crash does not throw a long generation
  away — the next call with the same directory continues the same RNG stream,
  and the resumed sample is bit-identical to an uninterrupted run at that seed.
  A cache belongs to a signature (engine, target, seed, generating point, model
  and kernel config), so another run in the same directory raises instead of
  blending two samples; a finished cache starts over.  `cache_dir` requires an
  explicit seed.  `ToyCache` is one implementation for both engines.
  `scripts/gen_toy_pwa.py` exposes it (`--cache-dir`, `--stall-loops`,
  `--verbose`) and `--max-count` now defaults to `0` (no cap), so the CLI
  follows the no-progress rule instead of stopping a slow but healthy model.

### Added (bounds diagnostics)

- `Fitter.boundary_report(result)` lists the free slots sitting ON a range edge,
  and `fit()` / `get_uncertainties()` emit a `RuntimeWarning` naming them: a
  binding soft range has no sigma (the transform's limit, not the model's:
  `dy/dx = 0` at the wall, so the delta sigma collapses and `H_xx` there is set
  by the pull), while the location and every other parameter stay correct
  because the bound map is per-slot diagonal.  "At the boundary" is
  `value ≈ a|b` within `1e-3` of the width (`Fitter.WALL_TOL`) — the sine puts
  the edge at a finite `x` and the fit converges onto it, where the arctan
  needed `x ~ 1e15` and its `1e15`-scale comparison.  Nothing is
  repaired silently: widen/remove the range and refit, or use the profile.

### Added (uncertainties)

- The constraint pipeline takes a START CUT, the mirror of `stop_after`:
  `cm.resolve` / `cm.flat_resolve` / `cm.full_gradient` and
  `Fitter.build_params` / `get_nll` accept `start_after`, where
  `start_after="bounds"` means the input IS the bounded value — so the bounded
  frame is a first-class variable and `get_nll(y, start_after="bounds")` returns
  `dNLL/dy`.  `compute_numerical_hessian(space="bounded")` is now that ordinary
  engine (one `fd_hess` with per-slot steps) instead of a hand-rolled
  `dNLL/dx·dx/dy` loop; `start_after` is part of the `build_params` cache key,
  a `y` call does not overwrite `_last_xk`, and an out-of-range `y` raises.

- `get_uncertainties(..., return_hess_inv=True)` also returns the inverse
  Hessian that was USED, as `(uncertainties, hess_inv)` — the `(N, N)` matrix in
  the same `x` space `fit_result.x` lives in, so a result that carries none (a
  constrained SLSQP fit, a JSON saved without its error matrix) can be given one
  back with `res.hess_inv = …` and then work with `save_params`,
  `cal_uncertainties_multi`, `fwd` and `profile_scan`.
- `compute_numerical_hessian(space="bounded")` / `get_uncertainties(
  space="bounded", use_cached=False)` take the curvature in the AFTER-BOUNDS
  value of each free slot instead of the optimizer variable, which is what makes
  a parameter near its range edge report a physical sigma: the arctan bound has
  `dy/dx -> 0` at the edge, so the x-space route is mis-scaled and singular
  (measured `cond(H_x) = 1.1e11` and a 154x error at a converged optimum 0.025 %
  inside the range, against a physical sigma that does not move with the
  distance to the edge; measured 21× at 0.01 % inside a soft range, 1.000 at
  mid-range).  `return_hess_inv=True` follows the SPACE: with
  `space='bounded'` it returns the after-bounds covariance, which belongs in
  `res.hess_inv_bounded` (the attribute the bounded route reads back), never in
  `res.hess_inv` — that one is chained through `dx` and is a different matrix.
  It is stored as its OWN file —
  `save_params(..., bounded_errors=True)` writes
  `*_error_matrix_bounded.npy` beside the x-space `*_error_matrix.npy`,
  `load_results` restores it as `res.hess_inv_bounded`, and
  `get_uncertainties(space="bounded")` then reuses it instead of paying the
  `2·N` gradient evaluations.  The JSON now records the frame of every block
  (`error_frame: "value_bounded"`, `hess_inv_frame: "x"`,
  `hess_inv_bounded_frame` when the second file exists), because the `error`
  dict and the matrix were always in different frames and nothing said so.
  `save_hessian(..., space="bounded")` saves the physical one standalone.

### Added (narrow-width factor)

- `model: delta` is a new particle model for the narrow-width approximation:
  the factor is the constant 1 (like `skip`) **and** the phase-space generator
  fixes its invariant mass at the declared `mass_gen` (default `mass`),
  flattening every other intermediate into its parent.  Both halves belong in
  one declaration because a pinned sample only normalises a model that
  vanishes away from the pin, while a constant amplitude needs the full mass
  range — stating them together removes the chance of pairing the wrong
  sample with the amplitude.  `mass` is
  required (a build-time constant, not a fit parameter) and `width` is ignored
  (a point has none).  `mass_gen` (default `mass`) separates the two jobs: it
  is the generator's pin, i.e. the invariant mass the sample carries, while
  `mass` stays the model's `q0` reference.  Several `delta` nodes in one chain
  are pinned independently — both at the same level (two delta daughters of
  one resonance) and nested.  The chain must be binary: a three-element
  `decay:` list is not a three-body amplitude: its third daughter does not
  enter the (l, s)/parity enumeration or the angular factor.  With no `delta`
  in a chain the generated sample is unchanged.

### Changed

- The identical-particle / CP block transformation is computed ONCE from
  `identical_particles` + `cp_particles` (`DecayTree.block_transformations`):
  each block's projection map is the **SAME permutation as its momentum
  order** (`p` base / `c∘p` CP, leaf negated for the negative CP momentum),
  carrying the exchange sign `(-1)^(2s·parity(p))`, applied to that block's
  `matrix_angle` (both `pwa` and `pwa_gen`).  A spinful `cp_particles` PAIR
  now conjugates exactly — every block has `P_cp = P_base` and the coherent
  choice gives `4P`.  A **moved self-conjugate** spinful final is still
  refused: the pre-existing self-conjugate CP phase is only
  intensity-conjugate (measured 3.943 vs 4 even at `n_perm=1`), a separate
  limitation.  Spin-0 / 4π results are unchanged.
- **Spinful finals ALWAYS take the aligned path.**  The single-active-
  topology exception is gone: `need_align` is now `bool(spinful finals)` in
  both the angular-term builder and the event-row builder, so the two can
  never disagree about the angle layout.  A spinful-final config gains 3
  alignment Euler columns per spinful final for any topology count, and the
  compiled `kernel` preprocessor — which does not produce those columns —
  refuses such a model (the `numpy` reference remains).  (`pwa`/`pwa_gen`
  tree paths.)
- **The kernel config carries the wave axis WITHOUT the projection axis.**
  `bw_order`/`fl_order` are per `(block, wave)` (length `n_wave`) instead of
  being repeated over projections, `matrix_angle` keeps `n_proj·n_wave`
  columns, and `config["n_wave"] = len(get_ck_map())` is the ck size
  (`C·N`, NOT the base `ck_map` list length `N`).  `n_proj` is
  `matrix_angle.shape[1] // n_wave` and `n_res`/`n_decay` divide by `n_wave`;
  no `cp_block` special case.  The backends that index per column expand the
  per-wave arrays to `[p][b][w]` (whole-array repeat over projections) in
  `wave_order.tile_wave_orders`, so every frozen kernel and `IntegratedPWA`
  keep the legacy flat layout; `NumpyPWA` uses its own `NumpyPWAKernel`
  (per-wave, no tiling) and the TD `NumpyKernel._compute` is untouched.  The
  block-diagonal `matrix_angle` columns are reordered `[b][p][w] -> [p][b][w]`
  so a projection's whole `C·W` column group dots with the block-major `ck`;
  a `[b][p][w]` ordering scrambles the flat groups whenever
  `n_blocks > 1 and n_proj > 1` (measured ~9 % intensity error).  It is gated
  structurally by
  `tests/test_pwa_blocks.py::test_multiblock_per_wave_config_matches_flat_gram`
  (the config columns equal an independently built block-diagonal interleave)
  and numerically by the CP block tests
  (`test_cp_block_relabels_leaf_projection`,
  `test_cp_block_massive_final_uses_rotation_reference`).
- The spinful-final alignment reference is now the pure rotation `r`
  (lab z -> final momentum) for **every** final, massive included; the
  massive rest-frame boost `inv(r)·Bp·r` of tf-pwa's `aligned_angle_ref_rule2`
  is dropped.  That boost is not parity-covariant (`Euler(R2·Bz·R1) !=
  Euler(R2·R1)`), so under `p -> -p` a massive final's frame picked up an
  event-dependent Wigner rotation and a CP leaf/helicity relabel could not
  reproduce the conjugate amplitude (measured residual ~0.9); with `r` alone
  the residual is the ~1e-8 numerical floor.  A z-boost after `r` is a right
  z-boost and drops out of the Euler extraction, so it is not needed.  For a
  final whose external helicity set is COMPLETE (`2J+1`, the default) this is a
  gauge relabel of the spin frame with the rate unchanged; a declared `spins:`
  subset (or the massless line, whose old reference was `Identity`, not `r`)
  is a real change in the computed intensity, not a gauge transformation.
- The row builder is a PREPROCESSOR implementation, not a model method.  The
  `numpy` stage now fills from the DECAY TREE (`build_tree_event_data(tree, None,
  …)`, deriving `variables`/`phi_mix` itself) and the compiled `kernel` stage
  likewise builds its plan from the tree — neither takes a kernel config, and
  neither holds the model.  A stage carries only the model's COLUMN
  DECLARATIONS (`extra_columns`/`extra_defaults`), so `model.build_event_data`
  is a compatibility shim that delegates to the `numpy` stage and every
  consumer (loader, toys, `scripts/mass_bin_*`, `benchmarks/`) asks
  `Fitter.preprocessor`.  The TD 4π route no longer has a structure rule: it is
  the same tree fill, and the legacy fixed-order 24-row layout is its own stage
  (`preprocessor: legacy`, TD only, and it REFUSES a tree that is not the 4pi
  shape — four pion finals in two identical pairs, 8 blocks x 3 topologies), so
  `momenta_to_data` is reachable by an explicit choice and by nothing else.  Numerical note: the TD 4π momenta route is now the tree fill, so
  its `mass`/`q` agree with `momenta_to_data` at ~1e-14 and its angles at
  1e-13…1e-11, instead of being bit-identical (it used to call it); the `_arr` samples are unaffected
  (they bypass the preprocessor).  `test_flavour_tag_fills_the_4pi_layout_by_the_tree`
  and the toy gate pin it at 1e-12.

- `decay_angles_vectorized` — the momentum→angle stage, ~78 % of
  `build_event_data` — is **1.66×** faster on the angle stage and **1.53×**
  (3-pole fixture) / **1.40×** (flat fixture) on the whole row build at 200 k
  events, and **bit-identical**: the per-event ALLOCATION pattern changed, not
  the arithmetic.  In-place `np.divide(..., out=..., where=...)` replaces
  boolean fancy indexing; the degenerate (collinear) fallback is computed only
  for the rows that need it; the child triad is a preallocated `(N,2,3)` written
  in place instead of `np.tile` + `np.stack`.  The scalar
  `decay_angles_from_momenta` and its helpers (`_unit3_vec`, `_child_xz`,
  `_cross_vec`) are untouched, so `test_decay_angles_vectorized_matches_scalar`
  stays an independent oracle; `mass`/`q`/`angle` are `array_equal` to the old
  implementation on every fixture chain, random and degenerate events.
- The AppImage (`appimag/build.sh`) is a DEPENDENCY bundle and nothing else:
  Python 3.10, the Python deps, and the CUDA runtime + toolkit from
  `TABPWA_CUDA_ROOT` (auto-detected: the active conda env, else `envs/code` =
  CUDA 13.4 here, else `envs/cu12` = 12.9; `nvcc` and `libcudart.so.<major>`
  must agree, and the major names the image).
  It no longer pre-compiles kernels into `usr/lib/tabpwa/cuda` — that step could
  not be used (the loader only looks in its own build directory, the copied
  libraries had no `.hash` companion, and a shipped kernel is keyed by the
  target arch, the nvcc identity and the SOURCE digest, so it is stale for the
  user's checkout) — and `TABPWA_CUDA_DIR`, which both scripts set or exported
  and which nothing has ever read, is gone.  `AppRun` exports
  `PATH`/`LD_LIBRARY_PATH`/`CUDA_HOME`/`CUDA_PATH` and `PYTHONNOUSERSITE=1`
  only; the documented use is `PYTHONPATH=<checkout>/src <image> …`, with
  kernels built on FIRST USE by the bundled nvcc into the checkout (writable)
  or `$XDG_CACHE_HOME/tabpwa/…` — measured ~3-4 s per kernel in one process,
  ~2-3 min for the whole set (the first call also pays a one-off compiler
  probe), with the HOST's `gcc`/`g++`: the image ships no C/C++ compiler and
  cannot, since nvcc's host stage and `detect_gcc()` both need one.  `build.sh`
  refuses early when the base AppImage
  or the toolkit is missing instead of producing an image with an empty CUDA
  directory, and `appimag/test.sh` asserts the contract end to end (`import
  tabpwa` fails without `PYTHONPATH`, no `TABPWA_CUDA_DIR`, a kernel builds into
  a temporary `TABPWA_BUILD_DIR` and links the IMAGE's `libcudart`, and an NLL
  agrees with the reference to 8e-7 on the CUDA backend); only its Python
  bodies were run here, against a system Python.
- `python -m tabpwa.cpu.build` is INCREMENTAL by default (build what is stale),
  with `--force` to rebuild every kernel and `--list` to report
  `absent`/`stale`/`current` per source; it exits non-zero when a build fails.
  It previously force-rebuilt everything on every call and exited 0 regardless,
  and `--force` on a tagged tree (`TABPWA_LIB_TAG`) silently did nothing because
  it deleted the UNTAGGED hash file.
- The CPU v3 kernel's library is now `libcpu_kernels_cpu_v3.so`, derived from
  the source like every other kernel (`lib_name_for`), instead of
  `libcpu_kernels_v3.so`.  A library name is no longer a loader's choice:
  `ensure()` takes the SOURCE only.

- The released CUDA wheel's SASS set now covers the datacenter parts: `sm_80`
  (A100), `sm_90` (H100) and `sm_100` (B100/B200) join `sm_75/86/89/120/121`
  (and `sm_70` on the cu12 wheel).  Without them those GPUs were served by PTX
  JIT of an older virtual arch.  Measured: the cu13 wheel grows from 20.0 MB
  (5 SASS arches) to 29.3 MB (8), 7m27s to build.
- `TABPWA_HASH_DIR` is replaced by `TABPWA_BUILD_DIR`, ONE root for both the
  kernel binaries and their `.hash` companions (the family keeps its package
  subdirectory: `<root>/cuda`, `<root>/cpu`).  The old variable moved only the
  bookkeeping, and the read-only install it existed for is now handled
  automatically.
- The concrete CUDA and CPU backend modules moved beside their kernels:
  `tabpwa.cuda` (`cuda.backends` for the v2/v3/v4/v5/polarised classes, one
  `flat_*_backend` per flat kernel) and `tabpwa.cpu` (`cpu.backends`,
  `cpu.*_backend`).  `tabpwa.backends` keeps `core`, the registry, the
  composers/transports (`integrated*`, `auto`, `_fixed_coeff`, `shard`,
  `mpi*`) and the NumPy/ONNX references.  Registry names, classes and configs
  are unchanged; the deep paths `tabpwa.backends.cuda_*` / `cpu_*` are gone.
- A fresh `Fitter` no longer needs manual `set_data`/`set_phsp` when its
  config declares the datasets: the first `get_nll`/`plot` loads the missing
  ones through `load_dataset` (at most once, never replacing a dataset the
  caller supplied, not re-attempted after that first pass, and a failed load
  is retried without re-reading the other).  A dataset supplied by hand does
  not stop the missing one from being adopted from the config (its declared
  path's file error surfaces if it is broken); `Fitter(autoload=False)` /
  `load_fit(load_data=False)` / `JointFitter(load_data=False)` opt out.  A
  config with no data keys keeps the existing "Data not set" errors.
- `Fitter.set_data()` and `set_phsp()` are order-independent: the data's
  background column is kept RAW and the factor `s = (1-p)/(p·N_b)` is applied
  to the normalisation when the likelihood is evaluated, through
  `log(P/norm + s·b) = log(P/(norm·s) + b) + log s` (the kernel's objective
  shifts by `-log(s)·Σw`, and `dQ/dnorm` is scaled by `s`).  The fitted
  objective is unchanged — the same mixture NLL, up to round-off — and the
  normalisation integral still requires the phase space, so only the setters
  are free.  `p = 1` zeroes the column at load (no `N_b` needed, `log 1 = 0`);
  `p` outside `(0, 1]` is refused with a named error (a `p > 1` used to give a
  negative background scale silently); `N_b` is still derived from the
  phase-space sample.
- The parameter-transform layer moved to the `tabpwa.param` subpackage
  (`constraint.py`, `boundary.py`, `naming.py`).  It is a LEAF: it imports no
  other `tabpwa` module, so it can be extracted as a standalone distribution.
  `BWParamsTransform` — the one transform that reads the particle registry —
  lives in `tabpwa.param_plugins`, and the particle-model transforms stay
  beside their models.  **Breaking for deep imports**: the old import paths
  `tabpwa.param_constraint` and `tabpwa.boundary` are GONE; use `tabpwa.param`
  (the names re-exported by `tabpwa` itself are unchanged).  A `complex_tail`
  that does not expand to exactly two non-empty strings now raises at the
  scope/setter instead of failing deep inside the build (a two-character string
  such as `"rr"` still expands to `("r", "r")`).
- `drop_unit_factors` keeps exactly ONE factor when every factor is the
  identity, so an all-constant chain (all `skip`/`delta`) has `n_res == 1`
  with the constant row instead of the declared factor count.  An empty axis is
  not a shape the builder accepts, and the declared count made a chain with no
  dynamics look like that many resonances.  The kept factor is exactly 1, so
  the numbers do not move (P is unchanged, gated bit-for-bit against
  `drop_unit: false` on the shipped constant rows).  A visible consequence: an
  all-constant chain is now accepted by the `n_res == 1` kernels, which used to
  refuse its declared `n_res == 2` shape.
- Bounds are now the SINE transform, `y = bias + k·sin(x/k)` on
  `|x| ≤ k·π/2` (the map MINUIT and every stepping minimizer of that family
  uses), replacing the arctan: the edge is the FINITE `x = ±k·π/2` instead of
  `tan(π/2)/c ≈ 1e15`, `dy/dx = cos(x/k)` decays linearly there instead of like
  `1/x²` (measured `9.9e-12` → `2.0e-3` at `y = b − 1e-6·w`, `w = 0.5`), and a
  `default` sitting on an edge no longer inverts to a start where the gradient is
  `1e-32`.  `x` is NEVER clamped: the plain sine is periodic, and at the edge
  `y' = 0`, `y'' = -1/k`, so `F = NLL(y(x))` has `F'' = |g_y|/k > 0` — a binding
  soft range converges to a PROPER, unique minimum at the edge (measured
  `x* = 7.4539` vs branch end `7.4524`, `y* - b = -2.3e-7`, `H_xx = +0.129`)
  instead of being pinned by a flat region (`dNLL/dx = 0` on a half-line,
  non-unique minimiser, `H_xx = 0`).  `inverse` is the principal branch, so the
  PHYSICAL value stays single-valued while the optimizer coordinate does not; a
  σ still does not exist at a binding edge (the profile likelihood is the answer),
  which is what `fit()` now reports instead of letting `success=True` speak.
  `initial_values` draws a bounded slot's random start ON the branch (rescaled
  from `U(-π,π)`), so narrowing `var_range` no longer pushes every start onto the
  wall (measured before: `|x|`-spread covering 0.003 % of a width-0.1 range).
  The old `boundary.BoundTransform` behaviour is gone, not selectable.
- ONE-SIDED bounds: `set_range(name, lo, None)` / `var_range: {name: [lo, null]}`
  (and the `None, hi` mirror) use the same `boundary.BoundTransform` with
  `kind="lower"`/`"upper"`, the unit-scaled `y = lo + sqrt(x²+1) − 1` on `x ≥ 0`
  (mirror on `x ≤ 0`).  No
  per-parameter scale — that would make the optimizer's step unit depend on the
  parameter — so `|x| ≈ 1` is the quadratic region everywhere and `dy/dx → 1` in
  the bulk.  The open side is `±inf` internally (the step/clip code is unchanged)
  and `null` in the saved JSON.
- A `default` that maps onto a transform's WALL now starts just INSIDE it:
  `initial_values` places the start at the nearest point with
  `|dy/dx| = START_GRAD = 0.1` (`boundary.BoundTransform.start_inside`) instead
  of exactly on the edge, where `dNLL/dx = 0` and `F'' = |g_y|/k > 0` — a
  stationary, PD point, so a minimizer reported convergence at iteration 0 and
  a default outside its range silently fitted the WRONG (wall) value (the
  `pi1(1600)` case: range `[1.4, 1.9]`, default `1.3544`, interior optimum
  `0.22` away).  The inset is a fraction of the WIDTH, not of the range's
  position, because every shape is quadratically flat at its wall: `0.25 %` of
  a range's width in `y` (`5.0e-3` for a half-line) buys 10 % of the y-gradient
  in `x`, far above any `gtol`.  The warning stays (the default and the range
  disagree — a config error) and the transforms keep their exact meaning, so a
  fit genuinely pulled outwards still converges ONTO the edge.

- `generate_toy`'s runaway guard is now a NO-PROGRESS window, not a total
  candidate budget: `stall_loops` (default 1000 batches) raises when that many
  CONSECUTIVE proposal batches accept nothing, so a low-efficiency (peaked)
  amplitude runs as long as it keeps accepting — the old `max_loops=1000` cut it
  off after 20 M candidates however healthy the acceptance was.
  `max_loops` now defaults to `None` (an optional hard cap) and stays
  available for a caller who wants one.  The time-dependent engine
  (`toy_generator.toy_generate`) gets the same guard, and its `P_max` estimate
  is RAISED to `p_max_margin·max(batch P)` when a later batch exceeds it — the
  accepted pool re-thinned by `old/new` through the shared
  `toy_pwa.raise_ceiling` — instead of a fixed 1.3-margin ceiling that silently
  over-accepted events above it.  `p_max_margin < 1` and a non-positive
  `batch_size`/`compute_batch`/`stall_loops` are refused.

### Fixed

- **`pwa_gen` stored `angle_k` as `int32`, truncating half-integer
  frequencies** (a spin-1/2 final's alignment `0.5 -> 0`).  The base `P`
  still matched, but a `cp_particles` block's coherent sum with the base did
  not.  `angle_k` is now `float64`, and a CP block's angular terms use the
  same projection relabel as the `pwa` model
  (`lambda_i -> -lambda_{CP(i)}`, on the block's own event columns), so a
  spinful pair gives the base `P` for the CP block alone and `4·P` for the
  CP-conserving coherent choice.  Spin-0 results are unchanged; the composed
  `identical+CP` spinful case is still refused by the shared CP projection
  map (`base_model._cp_leaf_projection_perm`), because the base blocks do not
  carry the identical permutation's label map.
- The charge-conjugate (`cp_particles`) block's `matrix_angle` now applies the
  PROJECTION relabel `lambda_i -> -lambda_{CP(i)}`: every LEAF (final-state)
  helicity is mapped to its CP PARTNER and negated, the top index held fixed.
  For a self-conjugate final `CP(i) = i` (the negation alone); for a
  `cp_particles` PAIR the two slots are EXCHANGED as well, matching the
  momentum-column swap of the same block.  Negating in place (the
  self-conjugate map) left a ~0.9 residual on a `p pbar` pair.  The CP
  block's ALIGNMENT euler columns are now derived from the base block's as
  the SU(2) image `(alpha,beta,gamma) -> (shift-alpha, beta, -gamma)`
  (`shift = pi` for an exchanged pair, 0 for a self-conjugate final)
  instead of being recomputed from the swapped momenta — the independent
  euler extraction picked the other `2*pi` branch on some events, a real
  sign for a half-integer spin.  The CP block then reproduces the base's
  per-projection intensity AND the coherent block sum is exact up to a
  fixed per-wave `s_CP` sign (the caller's CP-conserving relation; for the
  proton pair it is a uniform `-1`).  Before, the CP block was a verbatim copy of the base, so its
  per-projection amplitude was the base's with the CP couplings rather than the
  CP-conjugate `A(CP p; c)[sigma[p]] = A(p; s_CP c)[p]`.  This is a no-op when
  every final is spin-0 (the leaf tuple is then all-zero).  The couplings stay
  independent (`g_ls` vs `g_lsbar`): the `s_CP` sign relation between them (an
  example is `s_CP = (-1)^{L+1}` for `B -> rho gamma`; the sign depends on the
  final-state CP) is a CP-conservation choice for the caller, not baked into
  the block build.  (`pwa` tree path; `pwa_gen` builds its config separately.)
- The CP leaf relabel now REFUSES a `cp_particles` config whose declared
  `spins:` set for a final is not closed under `lambda -> -lambda` (a
  restricted set that does not contain the conjugate helicity): the relabel
  has no column to map to, so the config fails at build time instead of
  silently producing a non-conjugate block.  A full `-J..J` set (the default)
  and every spin-0 final are unaffected.
- The spinless-top angle basis is now TOPOLOGY-AWARE, by ONE flag.
  `canonical_variables` drops `phi0`/`theta0`/`phi1` for a spinless top and that
  LAYOUT is topology-independent (a binary tree's vertex count is fixed by its
  final count); the physics is a per-topology column, `phi_mix`.  A global
  rotation shows why: `theta_v` is invariant for `v>=1`, a vertex whose parent
  is the top has a FRAME-DEPENDENT phi and a deeper vertex an invariant phi, so
  zeroing `phi_1` (the gauge) adds it to its SIBLING — the other vertex whose
  parent is the top — and to nothing else.  `B -> R1 R2` has such a column,
  `B -> R1 a, R1 -> R2 b` does not, and a spinning top mixes nothing.
  `kc["phi_mix"]` is one int per topology (`-1` = none, emitted only when some
  topology mixes); the fill, the compiled plan and the kernel apply it to that
  column, and `momenta_to_data`'s legacy layout is what the 4π fill matches
  (1e-13 to 1e-11 depending on the draw — the fp64 angle flow floor, not a
disagreement).  The column is NOT "sum first":
  on a measured nv=4 shape the sibling owns column 1, `phi_2` stays in column 0,
  and "sum first" is off by 0.38 against the numeric amplitude while this layout
  is off by 3e-15.  Only a spin-0 sibling config's tree-path numbers move.
  Gates: the unit in `tests/test_helicity_angle.py`; the tree-vs-legacy
  equality and `matrix_angle`-vs-`amplitude` at the fill's own columns for nv=3
  AND nv=4 (a wrong column is still rotation-invariant, so the rotation gate
  cannot see it) in `tests/test_pwa_build.py`; and the global-rotation
  invariance of the compiled kernel rows (J=0 fixtures) in
  `tests/test_preprocessor.py`.
- The TD 4π momenta route is now the TREE fill like every other structure
  (the legacy `momenta_to_data` branch is retired), so the old column-order
  defect cannot recur: the preprocessor takes momenta in `finals` order — what
  the loader passes — and the one caller that does NOT go through the loader,
  the TD toy engine (`toy_generator`), maps its generator's `data.dat_order`
  into `finals` order itself (without that its rows described the
  column-swapped momenta; measured mass off by 3.7, angle by 6.3).  Pinned by
  `tests/test_gen_toy.py::test_the_td_toy_rows_describe_the_momenta_it_returns`
  and `test_flavour_tag_fills_the_4pi_layout_by_the_tree` (which checks the tree
  rows against `momenta_to_data` at 1e-12).  The `bkg` SHAPE default is ones for
  every route, so switching `preprocessor: numpy` ↔ `kernel` cannot change the
  background column (`momenta_to_data`'s own `bkg_raw` keeps its zero default).
- The CPU build could certify a STALE library as current.  The hash file is
  keyed by the source, and `python -m tabpwa.cpu.build` built
  `libcpu_kernels_cpu_v3.so` while the `cpu_v3`/`cpu64_v3` loader loaded
  `libcpu_kernels_v3.so` — so the build wrote the hash that then vouched for the
  OTHER, untouched binary (measured: after a forced build the loader returned a
  library older than the source).  One name per source now (see Changed), the
  build key also covers the compile FLAGS, and the library is written to a
  private temporary name and `os.replace`d, so a failed or killed build can no
  longer truncate the loaded binary while its hash still matches.  The source is
  compiled by NAME with the package as cwd (parity with the CUDA driver; no CPU
  kernel references `__FILE__`, so both spellings give the same bytes today),
  an unreadable hash
  (another user's cache) is reported stale instead of raising, and the umask is
  read once — a set/restore window is inherited by a forked child.  The CUDA
  driver got the same chmod: a built kernel was mode `0711`, unreadable (and so
  unloadable) to a co-user of a shared build directory.
- The `-lmvec` probe in `src/tabpwa/cpu/build.py` could never succeed (it passed
  the source and `-o` twice, so every probe was a duplicate-symbol link error)
  and the `-fno-tree-vectorize` fallback was what always ran.  The flags are now
  EXPLICIT and part of the build key; the produced libraries are byte-identical
  to the ones the broken probe built (measured, three sources), so no CPU number
  moves.  Removing the flag is measured bit-identical on the flat family and
  4-14 % faster there, but it stays a deliberate per-kernel decision rather than
  a probe side effect.
- Second review of the prebuilt-wheel work: `--out` may no longer be an
  ANCESTOR of the checkout (one `--out ..` would have `rmtree`'d it), the
  vendored `libcudart` is now covered by the RPATH check (its own `$ORIGIN` is
  the one allowed entry), and the manifest is schema 3 with a sha256+size per
  library, so a truncated copy is refused by CONTENT rather than by a 4-byte
  magic.  `--arch compute_86` is accepted, the expected library
  set comes from the sources (a `--keep` leftover cannot ship), a missing
  `readelf` is an error rather than 'no RPATH', `TABPWA_ARCH` is honoured as
  the diagnostics always claimed, and the release digest is parity-gated
  against the consumer's.
- The shipped-binary path is hardened where the first cut was wrong: a package
  carrying a manifest is never built into in place (a rebuild overwrote the
  wheel's own `.so`, and a failed one left it truncated for the manifest to
  accept); a compile is atomic (private temp + `os.replace`); a shipped file
  must match its recorded sha256 and its runtime must be present, digest-verified
  and loadable; an explicit `--arch`
  requires that SASS in the set (PTX is not a substitute); the source digest is
  no longer cached, so an edited kernel invalidates the wheel; `is_current`
  checks the local build before the shipped one, as `ensure` resolves.
  `release/build_cuda_wheel.py` also refuses an `--out` it would delete,
  ignores an ambient `TABPWA_NVCC_FLAGS*` (a developer's A/B knob must not
  become a published wheel), refuses to package a `tabpwa` imported from
  another checkout, checks the RPATH of EVERY binary it ships (and treats an
  unreadable `readelf` as an error), prunes `<proj>/build` before `pip wheel`,
  records the toolkit version in the manifest, and takes the core
  `requires-python` floor from `pyproject.toml` instead of a second copy.
- Compiled kernels no longer embed the build checkout: `_build_one` passes the source by
  NAME with the package as cwd, so `__FILE__` in the `CUDA_CHECK` message reads
  `kernels_x.cu` instead of `/home/<user>/github/.../kernels_x.cu`.  That string went into
  `.rodata` (measured), where `strip` cannot remove it, so it would have shipped in every
  wheel and AppImage.
- Kernel builds no longer need a writable PACKAGE directory: with no
  `TABPWA_BUILD_DIR`, the `.so` and its `.hash` go to the package dir when it
  is writable (unchanged for a checkout) and otherwise to
  `$XDG_CACHE_HOME/tabpwa/<install-key>/<family>` (cuda and cpu share one
  bucket).  A wheel under site-packages used to fail on the hash write with
  `PermissionError`.  The CPU key now also covers the machine (`-march=native`
  binaries are not portable and the cache may be a shared home), and the
  compiler probes use unique names.  The AppImage drops its `/tmp` pin and
  builds with `force=True`.
- `Fitter.set_data` / `set_phsp` now validate their columns and are
  transactional.  `weight`/`bkg` accept a scalar (expanded per event) or a
  `(n,)` array; any other length raises a named `ValueError` instead of a bare
  broadcast error on the CPU and a host over-read on the CUDA tiles (a scalar
  `weight` also made the purity/scale constants use the wrong `Σw`).  A failed
  `backend.load_data` no longer leaves the new host arrays beside the old (or
  no) handle: the setters release the previous handle, clear the state, load,
  and only then publish, so the first-use loader retries the failed dataset.
  `set_data` now frees the previous data handle (it leaked one device buffer
  per re-set; `set_phsp` already did).
- The first-use loader now also serves `Fitter.sum_stream`,
  `AmplitudeFractions` and `PWGroupPlotter` (each used to receive a `None`
  handle from a config-declared fitter); the phase-space-only consumers probe
  `phsp` alone, never the data file.  After `free()` the "not set" error names
  the arrays still held (`_data_np` / `_phsp_np`) and the call that re-sets
  them.
- `VariableRegistry.build_initial` no longer calls `np.random.seed`, so
  `Fitter.initial_values(seed=…)` stops advancing the caller's global numpy
  stream; a `RandomState(seed)` reproduces the same values.
- `tabpwa.bw_form_factor` is the MODULE again (the function alias shadowed it,
  so `tabpwa.bw_form_factor.BarrierFactor` raised); the function is exported as
  `tabpwa.form_factor`, and `tabpwa.Boundary` is exported beside
  `BoundTransform`.  `pyproject.toml` no longer ships the non-existent
  `cuda/*.cuh` glob.
- `rho_observables.read_polar` hardcoded the `"r"`/`"i"` slot suffixes, so it
  read the wrong slots under `build_defaults.scope(complex_tail=("rho", "phi"))`
  (or any non-default tail).  It now reads the active `complex_tail()` and
  converts through `tabpwa.param.polar_to_reim`.
- HALF-INTEGER spins (`J: "1/2"`, `J: 0.5`) were unusable: `_spin_state_count`
  did `int(2*J)` on the raw config value (`ValueError: invalid literal for
  int()`), `_helicity_top_states` did `int(J)`, and `Decay.get_ls_list`
  subtracted the raw values (`TypeError: unsupported operand type(s)`).  All
  three read the spin through `helicity_angle.to_spin`, so a fractional `J`
  works: `s` steps in halves from `|jb-jc|`, the ORBITAL `l` stays an integer
  in `[ceil|ja-s|, floor(ja+s)]`, and the helicity list is `2J+1` values for
  the top AND for every final (one helper, `_helicity_states`; the per-final
  list used to enumerate `-2J … +2J`, i.e. `4J+1`, which agreed with `2J+1`
  only while every final was spin-0).  A config in which NO chain admits a
  wave — a spin-1/2 core decaying to two scalars needs `l = 1/2`, which does
  not exist — is now refused by name at that vertex instead of surfacing as
  `ValueError: need at least one array to stack` from `build_from_groups`; a
  single dead chain beside live ones still builds.
- A HOPELESS toy background was diagnosed after ~33 s: the all-zero check
  samples a 1e6-event budget in batches, the batch was pinned at
  `max(64, 4·(n_bg−have))`, and `build_event_data` costs 55 µs/event at 64 vs
  5.4 at 1e5 — 15 625 rebuilds.  The batch now GROWS while the answer is still
  "zero" (64 → 8192, cap); the 1e6 budget and the message are unchanged and the
  cost is 4.1 s (MEASURED).  A NARROW support costs the same (its first small
  batch already accepts) but a background that is zero on an EARLY batch now
  proposes larger batches, so it draws a DIFFERENT RNG sequence at a fixed
  seed — a different sample from the previous release.  The false "zero over
  1e6" probability is unchanged: it depends on the total sampled events, not on
  how they are chunked.
- `shard` reported nothing when a worker could not be started or died: the
  parent saw `BrokenPipeError` from `p.start()` (spawn's preparation write) or
  blocked forever in `queue.get()` when a worker had already exited
  (`worker_timeout=None` is the default and means "no deadline", not "no
  diagnosis") — on a batch system, a burnt allocation.  Both now raise with the
  worker index and, for `spawn`/`forkserver`, the cause: those methods RE-EXECUTE
  the calling script in every worker (`runpy.run_path(…, run_name="__mp_main__")`,
  since the `Process` object is pickled and its target may live in `__main__`), so
  a program whose top-level code is not under `if __name__ == "__main__":`
  re-runs itself in the child (measured: a bare `multiprocessing` program then
  exits 0 with a dead worker).  Workers are now DAEMON processes owned by the
  backend, and a non-daemon worker is joined by the interpreter at exit, so an
  unhandled error in the parent hung the program on a worker blocked in
  `task_queue.get()`.  One consequence: a NESTED `shard` (a shard worker
  hosting another shard pool, which used to run) is now REFUSED by name, since
  daemonic processes may not start children — use one flat `backends` list.
- A group whose total weight is NEGATIVE was silently dropped by the grouped
  log-sum: the guard asked `W_g > 0`, so a uniform-negative group — which is
  well defined (`S_g/W_g` is still the mean pdf) — contributed nothing, while
  the per-event objective at `resolution_size = 1` kept it (on an 8-event fixture, `Q = -6.6396` against `0`).  The guard is now `|W_g| > 1e-12`: an absolute epsilon, so a total that
  only LOOKS zero (1e-17 of cancellation) stays inert instead of taking a log
  of noise, and the sign of `W_g` enters `-W_g·log(S_g/W_g)` as the formula
  says (`Q(-w) = -Q(w)`, `dQ/dP(-w) = -dQ/dP(w)`).  The mask covers the
  division, so no `w/W_g` is ever formed for an inert group.  Weights no longer
  need to share a sign — a signed (sWeight) bin is a legitimate group, and its
  mean pdf must then come out positive.  This is the group-TOTAL-weight form:
  the `pwa_gen` leaves and `cuda_v5_pwa_s0cw`.  The `-Σ log(S_g)` v5 kernels
  (`cuda_v5_pwa`, `_s0`, `_s0c`, `_s0d`, `cpu_pwa_v5`) are the group-normalised
  form and are UNCHANGED — a negative group there is `log` of a negative number
  (NaN), so a signed sample needs a group-total backend.
- A zero-weight group returned `NaN` gradients on `cuda_flat_pwa_gen_s0c`,
  `cuda_flat_pwa_gen_s0c2` and `cuda_v5_pwa_s0cw` (`dck`, `dm0`, `dg0`, and
  `dcoeff` on the flat pair): the objective declares such a group inert
  (`W_g = 0` contributes no log, no gradient), and the NLL kernel skipped it —
  but the group-scale kernel divided `-W_g` by the group sum, which is 0 as
  well, so `0/0` was multiplied into every `dQ/dP` of that group (`dck` came
  back all-NaN).  Both kernels now publish a scale of 0 for a zero-weight
  group, exactly as their siblings already did.  Nothing changes for a group
  with positive weight (measured bit-identical on `Q`/`P`/every gradient/
  `dnorm`), and `s0c`/`s0c2` remain bit-identical to each other.  The
  `cuda_v5_pwa` / `_s0` / `_s0c` / `_s0d` siblings keep their own objective —
  `Q = -Σ log(pdf)` with no group weight — so they have no such division and
  are unchanged.
- `shard` could leave its workers running when the job was done: `free()`
  delivered the stop message first and only then killed, so a delivery that
  failed (a closed queue, an interpreter shutting down) returned before ANY
  worker was stopped — and because the workers are daemonic, a parent that
  keeps running after the fit kept a GPU worker for the rest of its life.
  `free()` now detaches its state first, treats every step as best-effort, and
  KILLS a worker that is still alive after the join, so the pool always ends
  with the job.  The same for a driver that dies WITHOUT `free()`: a `kill -9`
  (or a scheduler's SIGKILL) runs no `atexit`, so nothing terminated the
  daemonic children and they blocked forever — a worker now checks
  whether the driver that started it is still alive while it waits, and
  exits with it (under `forkserver` its direct parent is the forkserver,
  which outlives the driver, so the driver's pid is checked too).  A
  dropped `ShardDataHandle` also frees its dataset now (it is not a
  `DataHandle` subclass, so it never inherited that `__del__`).
- `shard`'s worker protocol is now exactly the commands a worker receives —
  create, load, compute, free, and an explicit exit command (the former `None`
  stop value is gone, and a malformed task is an error instead of a shutdown).
  A failure of ANY command — a load or a free, not just a compute — is now
  reported as that command's failure, and the pool then refuses further work:
  the failed worker's later replies were still queued, so reusing it could
  return the previous call's numbers.
- `backend: auto` could silently pick a CPU backend for a GPU box: its
  `nvidia-smi` probe turned ANY failure into "no CUDA", including a timeout.
  The DEVICE NODE now decides: if `/dev/nvidia*` exists the box has a GPU, so
  every probe failure (missing or non-executable `nvidia-smi`, a non-zero exit
  from a driver mismatch or a container started without `--gpus`, no usable
  output) raises with the cause instead of downshifting the fit; with no
  device node the same failure is simply a CPU-only box.  The probe has no
  deadline of its own.  `cuda/build`'s arch probe had the same fault — a slow
  `nvidia-smi` fell through to nvcc's default SM instead of the installed GPU
  — and now shares ONE probe with the build key, so a binary built for one SM
  can no longer be accepted under `auto:unknown`.  A device that reports
  several compute capabilities targets the first (a newline from a multi-device
  query used to land inside the `-arch` flag).
- `python -m tabpwa.cuda.build` printed runpy's duplicate-import warning
  (`'tabpwa.cuda.build' found in sys.modules …`) on every run: `auto_backend`
  imported `tabpwa.cuda.build` at module level, and `tabpwa/__init__` imports
  the backend registry before the CLI executes the module.  That import is now
  deferred to `cuda_state()` (its only user), so `import tabpwa` does not load
  it and the CLI runs clean.  Nothing changes for a user except the warning;
  internally, `tabpwa.backends.auto_backend` no longer re-exports the three
  helpers (it was their only user).
- `Fitter.free()` left the phase-space handle the normalisation actually uses
  (`_phsp_scratch`) set, together with `_phsp_n`, so a fitter reused afterwards
  (`free()` then `set_data(...)` then `get_nll(...)`, without `set_phsp()`)
  integrated the norm over FREED memory: a segfault on `cuda_v4_pwa`, which has
  no handle guard, and `Q = 0` on kernels that early-return on a null handle.
  `free()` now clears that state, and the reuse raises "requires set_phsp()"
  instead.
- `set_data()` said "requires set_phsp() first" whenever the background
  normalisation `N_b` was zero — which also happens when the phase space IS set
  and its `bkg` column sums to zero.  The two causes now have their own
  messages, the second naming `N_b` and the `(1-p)/p/N_b` scaling, and a
  **pure-signal** fit (`purity == 1`) no longer requires it at all: there the
  background term is exactly zero, so `N_b` cannot enter the value.  (The
  phsp-derived `N_b` itself is a known design debt; the intended design takes
  it as an explicit input — `docs/likelihood_layer.md` §7.4.)
- `Fitter.angular_moments()` names a model that provides no canonical-variable
  metadata (one `phi`/`theta` kind per angle column) instead of failing inside
  the angle metric; both builders (`base_model` for `pwa`, `amp_model` for
  `pwa_gen`) record WHY the metadata is absent instead of dropping the failure
  silently.  The exception they swallow is now the narrow set a model without
  partial-wave/`J` metadata raises — an unexpected
  `RuntimeError`/`NotImplementedError` from a model's own code propagates out
  of `build_kernel_config()` instead of being hidden.
- A failed CUDA **launch** could be swallowed silently: `launch_compute_all*`
  (the `pwa` v2/v3/v4/v5 families and `polarised`) ended with a bare
  `cudaGetLastError()`, which clears the pending error without printing it, and
  the launches inside it carry no check of their own.  Those flushes now go
  through `CUDA_CHECK`, so a launch failure is printed to stderr like every
  other CUDA failure.  Nothing is returned or raised, and no kernel signature
  changed.
- A config with a spin-1/2 **final** (`J: 1/2` — a muon, a nucleon) could not
  build its event arrays: the builder selected the spinful finals with
  `float(particle["J"])`, which cannot read the string form the partial-wave
  enumeration accepts, so `set_data`/`generate_phsp`/toy generation died with
  `ValueError: could not convert string to float: '1/2'` before any kernel ran.
  Both builders now parse `J` through the same `to_spin` the wave enumeration
  uses.  (The shipped half-integer fixture's `N` is such a final and could not
  generate phase space before.)
- A Clebsch–Gordan call with a projection outside `|m| <= j` crashed instead of
  being zero: the legality test checked only the integer/half-integer parity, so
  `cg(… | 0, 1)` reached `_lf(-2)` and returned `None`, surfacing as
  `TypeError: unsupported operand type(s) for +: 'NoneType' and 'float'`.  A
  `(l = 1, s = 0)` wave does exactly that (`phi -> mu+ mu-` with both muons'
  declared `P` at `-1` produces that wave), so such a config could not build.
  `cg` now enforces `|m| <= j`.
- `fd_hess` divided a Hessian COLUMN by the step of its ROW
  (`/ (2*eps)` with a per-slot `eps` array), so `compute_numerical_hessian(
  space="bounded")` was wrong on the off-diagonals once the bounded values had
  different magnitudes (measured `max|H−A| = 0.79`, ~6 % on the sigmas;
  `2.5e-10` after the fix).  Invisible with the scalar `eps` every other caller
  uses.  Gated by a NON-DIAGONAL SPD reference with two bounded slots of
  different magnitude — a diagonal reference cannot see it.
- `JointFitter` crashed (`float(None)`) on a config with a one-sided bound: it
  intersected the SERIALISED bounds dict; it now uses the live transforms
  (`±inf` for an open side), and an intersection with no bound unsets it.
- `load_results` loaded `*_error_matrix_bounded.npy` by file existence alone, so
  a stale matrix from an earlier save (or another run's shape) was adopted
  silently; it now requires the JSON frame tag AND the `(N,N)` shape, and
  `save_params` removes a bounded file it is not writing.
- A non-PSD curvature matrix no longer produces silent `NaN` sigmas:
  `_params_from_fit` uses `sqrt(|diag|)` and warns, naming a negative slot.
- `profile_scan` warns and clips the first step when it exceeds a bounded
  parameter's branch — the signature of a Hessian passed where the covariance is
  expected (or of a wall), both of which fold the scan.

- `bounds:` in a config raised `KeyError: 'height'` — it read `sb["height"]`
  instead of `sb["high"]`; both `bounds:` and `var_range:` now also accept
  `null` for an open side.

- `get_uncertainties(use_cached=False)` ALWAYS computes the numerical Hessian
  now.  The guard was `not use_cached and hasattr(fit_result, 'hess_inv')`, so a
  result without the attribute (a plain scipy `OptimizeResult`, exactly the
  SLSQP case) fell back to the cached route and reported 0.0 for every
  parameter — measured 4/4 zeros before, the true matrix now.
- A scipy result from `method="L-BFGS-B"` is usable: its `hess_inv` is a
  `LbfgsInvHessProduct` LinearOperator (it has no `toarray`), which made
  `FitResult`'s `np.asarray` raise `TypeError` AFTER the fit had converged.
  `tabpwa.fit_result.as_matrix` densifies it by the operator's own action on the
  identity, and every consumer (`save_params`, `save_hessian`, `profile`,
  `cal_uncertainties*`) goes through it.

## [0.1.0] - 2026-11-24

First version recorded by this changelog.  The framework's earlier development
(backends and CUDA kernels, particle/basis models, the constraint pipeline,
fractions, plots) is in `git log`; the entries below are what landed immediately
before this file was introduced.

### Added

- `tabpwa.phasespace` — a mass-tree phase-space sampler for **any decay
  topology** (`generate_phsp`, `PhaseSpace`, `fix_beam`, `two_body_momentum`,
  `boost`): a slack-simplex proposal per vertex (weight exactly `Π q`, no window
  factor), a rejection ceiling SOLVED per vertex (closed form for 2 daughters, a
  stationary quartic for 3, a nested bracket/ternary table for 4+), and a mass
  pass before angles and boosts.
- `Fitter.generate_toy`, `Fitter.generate_toy_bg`, `Fitter.generate_phsp` —
  model-general toy data: accept–reject on `|A|²` with the ceiling returned for
  reuse (`stats.maxp` / `maxp=`), Poisson signal/background counts
  (`n·p`, `n·(1-p)`), the background sampled flat and accepted on `bg(x)`, and
  the normalisation as a separate phase-space sample (no `n_phsp` inside the
  toy).  The toy's rows are the model's whole event buffer, so every model shape
  works.
- `AmplitudeModel.toy_generator()` and `AmplitudeModel.mixing_inputs()` — a
  model supplies its own generator (the time-dependent model, for
  `frac`/`time`) and declares the extra per-event columns it reads.
- `data.extra_var.<name>.random` — the ONE definition of a sample's per-event
  law, as a numpy call: `{dist: uniform, low: 0, high: 10}`,
  `{dist: choice, a: [0, 1]}`, `{dist: exponential, scale: 1.519}`, …;
  `default:` alone is a constant, and an undeclared column falls back to
  `time ~ U(0, 10)` / `frac ∈ {0, 1}`.
- `Fitter.config_purity()` — the single purity reader shared by `set_data` and
  the toy (top-level → `data.purity` → `data.bg_frac`).
- `tabpwa.__version__`, `python -m tabpwa --version`,
  `python run_fit.py --version`, an installed `tabpwa` console script
  (`[project.scripts]`, the same entry point as `python -m tabpwa`), and this
  changelog.
- `tests/test_packaging.py` — every third-party top-level import in `src/tabpwa`
  must be a declared dependency (or live in an extra), the package must import
  with the optional backends absent, and the console entry point must report
  the version.

### Changed

- `pwa_build.generate_pwa_phsp` dispatches on topology: the frozen 3-body closed
  form is kept bit-identical (pinned by digest) and every other shape goes
  through the mass-tree sampler, compiled once per config.
- Dependency floors for the APIs the tree actually uses: `numpy>=1.17`
  (`default_rng`, `SeedSequence`), `scipy>=1.5` (`root_scalar`,
  `PchipInterpolator`, `CubicSpline`), `sympy>=1.6`, `matplotlib>=3.3`,
  `PyYAML>=5.1`, `cffi>=1.12` — previously every dependency was unversioned.
- `[project] readme = "README.md"` (the wheel metadata carried no long
  description) and a `MANIFEST.in`, so the sdist ships `CHANGELOG.md` and
  `README.md`.
- Kernel BINARIES are not packaged: the wheel/sdist carry the `.cu`/`.c`
  sources (the build key hashes the source, so a binary could not be validated
  on another machine anyway) and the per-machine `.hash` companions are no
  longer shipped.  Prebuilt binaries stay the AppImage's job.
- The `cuda` extra is gone: it only repeated `cffi`, which the base install
  already declares (the CPU kernels load their `.so` through cffi too).  CUDA
  needs `nvcc`, not a pip package, so `pip install tabpwa` is what a GPU host
  installs.

### Fixed

- `FlavourTagMix.build_event_data`'s legacy 4π branch accepted `frac`/`time` and
  silently dropped them (the mixing law was replaced by the defaults).
- `generate_phsp` could write a signal-MC builder's `bkg = 0` into the norm
  sample, leaving `N_b = 0` and making `set_data` refuse; the column is now the
  background SHAPE (`fbg`/`bg`/`bkg`, uniform by default).
- `phasespace.two_body_momentum` returned a spurious momentum for an impossible
  decay (it clamped the Källén product instead of gating on `M ≥ m₁ + m₂`).
- The time-dependent toy generated at a re-resolved parameter point (moving the
  masses by ~2× away from the requested `x0`) and its norm sample was integrated
  over a point measure in (`frac`, `time`) — measured 4.7 % off the law-integrated
  integral.  Both now use the sample's own point and law.
- An empty Poisson split in `generate_toy_bg` (both counts 0) now raises naming
  the draw instead of returning a buffer with no `mass` column.
- Selecting an ONNX backend without `onnxruntime` raises with the extra named
  (`pip install 'tabpwa[onnx]'`) instead of a bare `ModuleNotFoundError`.

### Docs

- README "Toy data" example (executed end to end), an AGENTS.md section for the
  toy layer, and the docstrings that still described deleted string modes
  (`time="uniform"`, `frac="random"`).
