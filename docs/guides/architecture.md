# Architecture and data flow — implementation

The `Fitter`/backend/kernel split, the tree-driven event data, the data
flow, `compute()`, the CK layout and parameter sizing.

## Three-Layer Architecture

```
Fitter (orchestrator) — owns constraints + numpy data (_data_np, _phsp_np)
  │  set_data / set_phsp → backend.load_data() → handle
  │  get_nll(x) → build_params → _compute_norm_batched → get_nll_raw → _flat_gradient
  │
  ├── Backend (standard interface) — wraps kernel, handles batching
  │     load_data(data_np) → Handle
  │     compute(params, handle, norm=None, return_p=?) → (Q, grads, P)
  │     free()
  │     │
  │     ├── _CUDABackend (base for CUDA v2/v3/f32/mixed)
  │     ├── NumpyBackend     — load_data returns a PlainHandle: a dict SUBCLASS
  │     │                       over a shallow copy of the mapping (the arrays
  │     │                       are shared) whose `free()` is a no-op, so a
  │     │                       generic consumer never needs `hasattr(h, "free")`
  │     ├── IntegratedBackend — Gram matrix norm + delegates data NLL to base
  │     └── ONNXBackend       — ONNX Runtime with batching
  │
  └── Kernel (raw compute) — no constraints, no norm, just math
        __init__(config) → set up indices/tables
        load_data(data) → upload to device
        compute(params, handle, norm=None) → (Q, grads, P)
        └── NumpyKernel / CUDAKernelV3/V2 / ONNXKernel
```

**Layering / decay tree**: `decay:` / `particle:` are interpreted by the
standalone value object `tabpwa.decay_tree.DecayTree` — structure, chains,
stable topology index, and the `data.identical_particles` / `cp_particles`
symmetry declarations (`n_perm` / `n_cp` / `n_blocks` + `block_orders()`).
**A vertex is TWO-body in the amplitude**: `Decay.get_ls_list`,
`helicity_angle.tree_info` and `decay_angles_vectorized` read `outs[0]`/`outs[1]`
only, so a three-element entry is a 2-of-3 SPECTATOR shape (by design in
`config_pwa_gen_mb`/`_mb2`/`_cidx_2f` and `config_skip`/`_one`), never a
three-body angular amplitude.

**Decay models** (`decay_tree.DecayModel`, design `docs/design/decay_model_design.md`,
as built `docs/guides/decay_model.md`).  A decay vertex has a registered model, like a
particle: `register_decay_model` / `build_decay_model`, selected by the decay
entry's `model:` (default `ls`, the LS partial-wave enumeration); `Decay.get_model()` builds it lazily, and
`build_decay_chains` attaches it EAGERLY (a bad name fails at build).
`get_ls_list`/`get_ls_names` delegate to it, so the default `ls` is the
historical code bit for bit (the cache lives on the model).  The model names the
WAVE ENUMERATION, not the coupling basis: `coupling: helicity` is a separate
declared choice below.  Nothing in the model branches on a variant NAME: the LS
selector is a registration (`register_ls_selector` / `apply_ls_selector`, `qr`
today), the coupling basis and the barrier are too, and each hook is called
unconditionally (a declaration, or None).  `gls_cpv_aabar` is a legacy alias of `ls` (the shipped
4pi configs carry it).  The barrier is
DELEGATED, not absorbed: `bw_form_factor.decay_barrier(decay, L)` is the one
rule behind `BaseModel._barrier` and `DecayModel.barrier(L)`.

**A decay's coupling BASIS is a declared name**, not a model decision: the
entry says `coupling: <name>` and the base `DecayModel.make_coupling_transform`
resolves it through the coupling-basis registry (`register_coupling_basis` /
`build_coupling_transform`; an unknown name raises with the registered list), so
NO decay model — the default included — carries a basis branch.
`helicity_params: true` is the historical alias of `coupling: helicity`
(`coupling_basis_of`), kept so a shipped config is unchanged.

**`coupling: helicity`** (`helicity_params: true`) swaps the fitted `g_ls` for the
CG-space helicity couplings: `DecayHelicityTransform` outputs the decay's
`g_ls` slots from `{decay}_H_{λ1}_{λ2}` inputs (`g = A⁻¹H`, `Aᵀ⁻¹` backward),
with `A` the LS → helicity matrix (`decay_tree.cg_matrix`) on `rank` independent
ROWS.  It REQUIRES `len(ls) == rank` and refuses at construction otherwise,
naming `ls_selector: qr` (which guarantees it when the full LS basis is
redundant).  The rest of the amplitude is untouched: `CKProduct`, the kernel, the
norm and the likelihood still consume `g_ls`, and `BuildKernelParams` is
UNCHANGED (it stays the `resolved -> ck/m0/g0` mapping).  The transform inverts
the g polar chart ITSELF (`w = e^{-iθ}(dQ/dr − i·dQ/dθ/r)`); at exactly
`g = 0` `dQ/dθ ≡ 0`, so the pair pins only the radial component and the quotient
is set to 0 — a minimal-norm / radial-projection CONVENTION (not a computable
limit; the exact cotangent there would need the constraint-side one `CKProduct`
would expose, design §3.2.1, open).  `AmplitudeModel.decay_transforms()` walks EVERY decay
(including `decays[0]`) and is included by BOTH `particle_transforms()`
overrides (`pwa` and `pwa_gen`); it is opt-in per decay and refuses a ck map
with `g_lsbar` (a CP block has no producer for any declared basis yet).  The constraint PLUGINS
are name-fixing policies and do NOT inspect produced names: with the H basis a
`g_ls` that `ck_redundancy` fixes is produced by the transform, so that fix has
NO effect — pin an H slot for the gauge instead (documented v1 limit).
Fixture `tests/test_decay_model.py`.

**`ls_selector: qr`** — the per-decay kwarg (`A: [B, C, {ls_selector: qr}]`,
i.e. the same flat entry the other decay kwargs use) keeps only an INDEPENDENT
`(l, s)` basis: `decay_tree.ls_selector_qr` builds the LS → helicity matrix
`M[(l,s),(λb,λc)] = sqrt((2l+1)/(2Ja+1))·⟨Jb λb; Jc −λc|s δ⟩·⟨l 0; s δ|Ja δ⟩`
(the pre-factor of `g_ls`), and keeps the QR's pivot columns — the first
nonzero of each row of R, TFPWA's `ls_selector_qr` — in the original ascending
order.  Its RANK is the number of independent helicity
amplitudes, so a redundant LS pair is a FLAT direction in `g_ls` — a
parameter the data cannot measure.  It matters when a daughter's helicities are
RESTRICTED (a photon is transverse: `spins: [-1, 1]`), where two LS waves can
map onto the same helicity amplitude (measured: `J=0 → 1(±1) + 2` has two LS
waves and one amplitude, so the selector keeps one).  A daughter's `spins`
narrows the row set only for a LEAF daughter (the amplitude honours it there,
not for an internal one).  With the full `−J…J` helicities the LS basis is
already independent and nothing is dropped — EXCEPT a coupling forbidden
outright (an all-zero matrix, e.g. an integer core with an all-half-integer
`s`), where the selector returns an empty list and the model refuses the decay
instead of carrying a dead parameter.  `qr` is the only REGISTRATION
(`register_ls_selector` / `apply_ls_selector`; the model names no selector);
the list is cached on the MODEL (`p_break`/`ls_selector` are construction-time
kwargs, and a built `Decay` is never mutated), and a decay without the kwarg is
unchanged.

Two consequences worth stating: the kept waves are RENUMBERED as a subsequence
(`g_ls_0…n−1`), so a constraint file that names `…_g_ls_2` binds a different
physical wave under the selector; and `BasisModel.default_L` is the lowest `l`
of `get_ls_list()`, so a selector that drops a lowest-`l` zero column also
moves a particle model's default barrier `L` (the kept list is the physical
one).
`BaseModel` holds the interpreted physics (DecayTree + index/tables + base
kernel config).  Layer direction is `config_loader -> base_model ->
decay_tree`, plus `amp_model -> base_model`; `base_model` is a leaf w.r.t.
`config_loader`/`amp_model`/`backends`.  Legacy attribute names
(`full_decay`, `decay_struct`, `topo_index`, `n_topo`, `n_decay`, `n_res`,
`n_angles`, `finals`) are aliases of `model.decay_tree`; the
`Particle`/`Decay`/`DecayChain`/`DecayGroup` classes +
`symmetry_factors`/`block_column_orders`/`row_block_factors` +
`_projection_duplicate` are re-exported from `config_loader`.

**AmplitudeModel**: subclasses `BaseModel` — the model *is* the interpreted
physical model plus fitting policy.  It derives its own physics from the raw
config (`AmplitudeModel(raw_config_or_dict)`), so it shares no mutable state
with a Config.  `build_kernel_config()` is the override seam: `PWA` adds the
pure-PWA meta keys on top of the base config; `FlavourTagMix` (the
**time-dependent / TD** model) keeps the base.  `Fitter` keeps the model as `fitter.model` and reads its
policy/kernel config through it.

### Event data (tree-driven)

`Fitter.load_momenta_conf` only reads the file, reorders columns by
`data.dat_order`, and hands the momenta to `Fitter.preprocessor`.  The `numpy`
stage fills from the DECAY TREE for EVERY model and EVERY structure —
`build_tree_event_data(tree, None, chains_by_topo, momenta)` (the kc-free
branch: it derives `variables`/`phi_mix` itself) — a generic tree fill with
**identical-particle / CP block expansion** (`n_blocks = n_perm · n_cp`
blocks; each block reorders the final columns, and a CP block additionally
reverses the 3-momentum `p → −p` **in the CM frame**).  The TD model is not a
special case: it adds only its DECLARED `frac`/`time` columns (defaults
0.5/0.0), and `momenta_to_data` survives as that routine's own public
conversion, not as a model route.  The fill and the kernel config share the
tree's row enumeration (`n_angle_total = max(angle_index)+1`), so the TD
kernel's config-driven contract (`reshape` + slice to `n_mass` /
`n_angle_total·n_angle_comp`) holds for any declared topology.

**The canonical angle basis is TOPOLOGY-AWARE**, by ONE flag.
`helicity_angle.canonical_variables(nv, top_j0)` is the LAYOUT and is
topology-independent (a binary tree's vertex count is fixed by its final
count): a spinless top drops `phi0`/`theta0`/`phi1`, so the columns are
`phi_2 … phi_{nv-1}, theta_1 … theta_{nv-1}`; a spinning top keeps every
vertex (phi block first).  What varies per topology is
`helicity_angle.phi_mix_for_chain` — the ONE phi column that reads
`phi_sibling + phi_1`, or `-1`.  A spinless top has no external frame anchor
(measured by rotating events globally): `theta_v` is invariant for every
`v>=1`; a vertex whose PARENT is the top has a frame-dependent phi, a DEEPER
vertex an invariant phi.  So the gauge that zeroes `phi_1` adds it to its
SIBLING — the other vertex whose parent is the top — and to nothing else:
`B -> R1 R2` has such a column, `B -> R1 a, R1 -> R2 b` does not, and a
SPINNING top mixes nothing (the beam is the anchor: `phi0` physical, every phi
raw).  The kc carries `phi_mix` (a list of ints, one per topology, `-1` = none;
emitted only when some topology mixes) and the fill/plan/kernel apply it to
that column — NOT "sum first": for `nv >= 4` the sibling may own column 1+
(the measured nv=4 shape reads `phi_2` in column 0 and `phi_1+phi_3` in column
1; the "sum first" order is off by 0.38 against the numeric amplitude, this one
by 3e-15).  With that, the 4π tree fill matches the legacy 24-row TD layout on
every block and topology (1e-13 to 1e-11 depending on the draw — the fp64
angle flow floor, near-forward `acos` included), which is
the angular monomials' own gauge.  Gate:
`tests/test_pwa_build.py::test_the_sibling_phi_sum_lands_on_the_right_column`
evaluates `matrix_angle` at the fill's columns and compares it with
`helicity_angle.amplitude` for nv=3 AND nv=4 — a wrong column is still
rotation-invariant, so the rotation test cannot see it.

Block enumeration lives on the tree: `DecayTree.block_orders()` →
`[(column order, is_cp), ...]` (order is arbitrary — all blocks share one
`ck` and are summed).  Geometry-only consumers construct `DecayTree` directly.

### Data flow

A fresh `Fitter` whose config declares `data`/`phsp` needs no manual
`set_data`/`set_phsp`: the first `get_nll`/`plot` calls `_ensure_datasets`,
which loads the MISSING datasets through `load_dataset` and the ordinary
setters — at most once, never replacing one the caller supplied, and never
re-attempted once that pass has COMPLETED (including after `free()`; a failed
pass is retried, and the already loaded dataset is not re-read).  The setters
normalise `weight`/`bkg` (a scalar expands, an array must be `(n,)`) and are
transactional: a failed backend upload leaves NO dataset loaded, so the retry
does not see a stale host copy, and a successful replacement frees the old
handle.  `sum_stream` / `AmplitudeFractions` need only the phase space, so they
probe `phsp` alone.
`Fitter(..., autoload=False)` / `load_fit(load_data=False)` opt out, which is
also the manual-only escape when a dataset is supplied by hand while the
config's path for the other is broken (the config's declared dataset is
otherwise adopted, and its file error surfaces).

```
Fitter._data_np / _phsp_np  (numpy arrays, CPU)
  → backend.load_data(data)
      → NumPy: returns a PlainHandle — a SHALLOW copy of the caller's mapping
        (the arrays are shared, zero copy) with a no-op free
      → CUDA:  uploads to GPU, returns DataHandle
  → backend.compute(params, handle, ...)
      → kernel reads compute-relevant data from handle
      → returns (Q, grads, P)

Fitter._compute_norm_batched(params):
  backend.compute(params, phsp_handle, norm=None, return_p=False)
    → Integrated: uses Gram matrices (cached, O(n²))
    → CUDA/NumPy: full forward pass (batched internally)

Fitter.get_nll_raw(params):
  norm, norm_grads = _compute_norm_batched(params)
  nll, grads, P = backend.compute(params, data_handle, norm=norm)
  total_grad = kernel_grad + dNLL_dnorm * norm_grad
```

- **Fitter** is the only layer that stores numpy arrays.
- **Backend** adds `return_p` semantics, optional pre‑computation (Gram).
- **Kernel** is pure compute — knows nothing about constraints, normalization, or the fitter.
- All batching is handled inside the backend (CUDA C code or numpy backend split loop).
- `_compute_norm_batched` always calls `backend.compute(norm=None, return_p=False)`:
  - IntegratedBackend → Gram path (O(n²) matmul from cached matrices)
  - Other backends → full forward pass (batched internally, `return_p=False` just skips P).

### `compute(params, data_handle, norm=None, return_p=True)`

`return_p=False` → skips per-event P (fast norm).  `return_p=True` (default) → returns P array.
Gradients are dict: `{"ck": ..., "m0": ..., "g0": ..., "scalar": ...}`.

### CK array layout

448 total = 8 blocks × 56 base waves.  Blocks 0–3: B0 (g_ls), Blocks 4–7: B0bar (g_lsbar).
Each block has 4 identical-particle permutations of the 56 base waves.

## Parameter sizing for kernel params

When building random test params, sizes come from kernel_config indices:

```python
# CORRECT:
n_m0 = int(np.max(kc["m0_index"])) + 1   # = 20 (unique BW masses)
n_g0 = int(np.max(kc["g0_index"])) + 1   # = 23 (unique gamma params)
n_ck = len(config.get_ck_map())           # = 448

# WRONG (too large):
n_m0 = len(kc["m0_index"])               # = 216
n_g0 = len(kc["g0_index"])               # = 288
```

`np.take(m0, m0_index)` scatters unique → full internally.

## Key gotchas

1. **g0/m0 sizing**: Params use unique size (`max(index)+1`), not the expanded `len(index)`. The kernel scatters via `np.take()`. ONNX backend reduces automatically; benchmarks must pass correct sizes.

2. **`LinearTransform`** (formerly `ScaleTransform`): `d[name] = factor * d[name] + bias`.  `ScaleTransform` is an alias.  `set_scale()` accepts `{name: factor}` or `{name: (factor, bias)}`.

3. **`get_defaults()`** on particle models returns only parameters that need defaults (the ones the fitter optimises directly).  `OneModel.get_defaults()` returns `{}` (mass/width fixed by transform).  CK matrix returns `{name_mass}` only — width and ck are transform inputs, their defaults come from the model config internally.

4. **`save_params()`** accepts either a `fit_result` object or a **flat `x` vector** directly:
   ```python
   fitter.save_params(x_flat, "checkpoint.json")  # no result object needed
   ```
   Missing hess_inv → errors dict is empty.

5. **Interrupt checkpoint**: Ctrl+C during `fit()` saves the last BFGS iterate to `checkpoint.json` via `fitter._last_xk` (stored by `get_nll()`). Resume with `--init checkpoint.json`.

6. **`get_decay_ck_indices(decay_pairs, wave_idx=)`: `wave_idx` picks a specific LS combination (0=S-wave, 1=D-wave, etc.) within each matching chain.  `_get()` helper in scripts uses OR semantics (each pair resolved independently, then unioned).

7. **`fmt_meas(v, e, pct=False)`** in `tabpwa.utils`: error-threshold decimal formatting.  `e=0 → no ±.  Thresholds: <0.355 → 2dp, <0.950 → 1dp, else 0dp (after 3‑sig‑fig rounding).`

8. **Constraint file format**: JSON with `fixed`, `same`, `scale`, `bounds`.  `scale` values can be `float` or `[factor, bias]`.

9. **Fit restart**: `--init results.json` or `--init checkpoint.json` reconstructs x from saved values. `--save-init [path]` writes the starting vector in the same format (default `<config>_init.json` next to the config; loop mode writes `<config>_init{run}.json`), so a random start can be replayed exactly.

10. **Wirtinger gradients**: ∂Q/∂ck[i] (complex), `backprop_grad` distributes to slot names.  For real params: `dQ/dx = 2·Re(∂Q/∂z · ∂z/∂x)`.

11. **`g0` is not the direct nominal width**: the fitted `g0` parameter is the width at the reference defined by the resonance mass FIXED in the config's particle table (the mass used to build the running-width `gamma_table`/`fl_table`).  It is NOT tied to the `m0` fit parameter — when `m0` is fitted away from that fixed reference mass, the physical Breit–Wigner width changes through the running-width term `g0·γ(m)`.  So treat fitted `g0` values as “width at the config reference mass”, not the width at the fitted mass.

12. **`Config` vs `RawConfig`**: `Config(path)` is a legacy alias for `build_amplitude_model(path)` (it returns the model).  The raw input object is `RawConfig` (`dic` / `_config_path` / `backend_spec`); `Fitter.config` is a `RawConfig` and `Fitter.model` is the `AmplitudeModel`.  Physics/kc members (`full_decay`, `build_kernel_config()`, `m0_phys_name`, …) live on `BaseModel`/`AmplitudeModel`, not on `RawConfig`.

13. **Barrier metadata lives on `BaseModel`, not the kernel config**: the kernel config carries only what the kernels index — `fl_table` / `fl_type` / `fl_q_index` / `fl_order` / `fl_min` / `fl_delta`.  The barrier *forms* (`L` / radius / type / params) are `BaseModel.fl_forms` (a list of `BarrierFactor`); `fl_type` indexes it.  Consumers (`lineshape_common.b_barrier_factor`, `scripts/calc_3pi_lineshape.py`) read `f.model.fl_forms`.  The two `fl` indices are independent: `fl_type[fl_idx]` selects the function (table row), `fl_q_index[fl_idx]` selects the input momentum slot, and `fl_order` maps each (wave, vertex) to the dedup pair.

14. **Build-time defaults via `build_defaults`**: `n_interp`, `d`, `barrier` are read from the `tabpwa.build_defaults` module (a `contextvars` scope), not the config — so configs stay physics-only.  A config's top-level `defaults:` is loaded as a *temporary* context while that model is built (`BaseModel._default_context`).

15. **`load_data` must return a per-load handle, never the context**: `Fitter.set_phsp` loads phase space and `set_data` loads data, and **both handles stay alive for the whole fit** (`_compute_norm_batched` integrates over the phase-space one while `get_nll_raw` evaluates the data one).  A kernel whose `cuda_load_data_*` returns its own context (or whose wrapper keeps one mutable `self._handle` and frees it at the top of `load_data`) makes the two the same object, so the second load silently overwrites the first and the norm is integrated over the **data** — while every kernel-level test still passes, because those call `backend.compute` with an explicit handle.  The established kernels `calloc` a `DataHandle2` per load; `tests/test_fitter_norm_handles.py` pins the contract through the `Fitter` (`norm` through the fitter must equal a fresh instance's phase-space integral, and the two handle identities must differ).
