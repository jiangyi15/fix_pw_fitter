# Amplitude models — implementation

Config/model objects and plugins, the polarised PWA, the basis (`pwa_gen`)
family and `resolution_size`, the spline numerator, barriers and build
defaults.

## Config and model objects

`amp_model` in the config (top-level, or legacy `data.amp_model`) selects an
`AmplitudeModel` (`tabpwa/amp_model.py`) via `build_amplitude_model(source)`,
where *source* is a file path, a config dict, or a `RawConfig`.  Registered
models: `pwa` (default) and `flavour_tag_mix` — the **time-dependent (TD)**
mixing model (aliases `flour_tag_mix`, `p4_directly`); add your own with
`@register_amplitude_model("name")`.

Object roles:
- **`RawConfig`** (`tabpwa/config_loader.py`) — the raw YAML input only:
  `dic`, `_config_path`, `backend_spec` (`load_config`).  No derived physics.
- **`Config(path)`** — a thin **legacy alias** → `build_amplitude_model(path)`
  (returns the model).  Prefer `build_amplitude_model(...)` / `RawConfig`.
- **`BaseModel`** (`tabpwa/base_model.py`) — the interpreted physics: decay
  tree, index/tables, the predefined base kernel config
  (`build_base_kernel_config()`; `build_all_index()` is a compatibility
  shim).  Constructible without a model: `BaseModel(config_or_dict)`.
- **`AmplitudeModel(BaseModel)`** — physics + model policy (`name`, scalar
  policy, `params_transform_cls`, the `build_kernel_config` seam, and
  `build_event_data`); it derives its own physics from the raw config.
- **`Fitter`** — composition root: builds the model (`self.model`) from a
  `RawConfig` (`self.config`) and reads policy/kc through the model.

`build_params_transform()` → `BuildKernelParams` (`tabpwa/kernel_params.py`):
`pwa` = ck/m0/g0 only, `flavour_tag_mix` adds the six time/mixing scalars.

Backends register a **single name per decorator**, scoped by amplitude-model
**name** (a string): `@register_backend("integrated_pwa", model="pwa")`
(`model=None` = universal, e.g. `shard`).  Stack decorators for aliases and
per-model defaults — e.g. `cuda_v4_pwa` is also registered as `"default"` for
`pwa`.  The model knows nothing about backends: `Fitter` asks
`backends_for_model(model.name)` for the allowed set and
`create_backend(..., model=model.name)` resolves `"default"` per model.

## Plugins (`plugin:` in the config)

A plugin is a Python MODULE whose import registers what a config names — a
backend, an amplitude model, a particle model.  The config declares them at the
top level:

    plugin:
      - tabpwa_mpi        # would register `mpi` / `mpi_service`
      - my_lab.models     # registers @register_model / @register_amplitude_model

`Fitter.__init__` imports every entry (also accepted as `plugins:`, and as a
bare string) immediately after `RawConfig` — BEFORE `build_amplitude_model` and
before `resolve_backend_spec` — so the registrations are visible to both the
model builder and the backend resolver, and the calling script needs no
`import`.  There is no entry-point discovery and none is needed: an explicit
import is the mechanism.  `tabpwa.plugins.load_plugins(spec, where=…)` is the
same function for a caller that builds a `BaseModel` directly.  The import is
idempotent (`sys.modules`); a failure raises `ImportError` naming the plugin and
the config.  A config is trusted input: importing a plugin executes code,
exactly as a Python entry point would.

## Polarised PWA (`amp_model: polarised_pwa`)

Projection-sum PWA with a fitted spin-density matrix.  The intensity
couples the top's helicity projections through
`rho = I + sum_l p_l * G_l` — the default basis is the P²−1 traceless
Hermitian generators over the top's helicity states
(`Tr(G_a G_b) = 2 delta_ab`; P = `len(spins)` of the top).  The
polarisation parameters are declared as model scalars, auto-named
`{top}_px`, `{top}_py`, `{top}_pz` (+ `{top}_p4`, ... beyond two
states) — nothing to configure beyond `amp_model: polarised_pwa`;
fixing/freeing them is the constraint system's job.  Zero parameters =>
`rho = I` => exactly the plain `pwa` intensity (validation anchor).
Positivity is not enforced (bounds via `var_range` if needed).

* `tabpwa/spin_density.py` — the generator basis + `rho_matrix`.
* `PolarisedKernelParams` (`kernel_params.py`) — the spin params travel
  through the params dict as `scalar` (the legacy scalar mechanism —
  the norm chain and constraint combination treat them like the
  existing scalars; no `Fitter` changes needed).
* Backend: `cuda_polarised` is the **default** (with `numpy_polarised`
  explicit-only, never a silent fallback) — a standalone kernel
  (`kernels_polarised.cu` + `_polarised.py`, a case-1 copy of the v4
  ampcache machinery, written before the no-rename rule so its symbols carry the
  `..._polarised` prefix — history, not a convention; existing
  kernels untouched) whose reduce computes the ρ-contraction directly:
  `P_e = Re Σ_{p,p'} ρ[p,p']·A_p·conj(A_p')`, `dQ_dA =
  dQ_dP·(ρ·conj(A))`, and the generator basis (uploaded at context
  creation) yields finished `grads["scalar"]` in-kernel (no raw dQ/dρ
  in the API).  ρ is built host-side from `scalar` per call; no Gram
  path (the norm runs via the full-forward phsp pass).
  `numpy_polarised` — the CPU reference: `NumpyPolarisedPWA`
  (`numpy_pwa.py`; `NumpyPWA` itself is rho-free), same
  contraction/finished-scalar-grads contract.  Why a standalone kernel:
  the shared-ck projection-sum interface applies ONE `ck` vector to
  every projection, while the ρ-contraction's per-projection mixing
  weights differ per projection and change every iteration —
  inexpressible without kernel-side changes (kernel policy case 1;
  existing kernels stay untouched).
* Identifiability note: the params are measurable only where the
  helicity projections differ per event; fixtures whose projections are
  identical (e.g. identical angle columns) leave the spin params
  unidentifiable (the FD test documents this).

Same-name collisions auto-deal deterministically (latest registration
wins, `Warning` lines in `joint.log`): fixed values merge (later value
replaces), a name fixed by ANY config stays fixed (`free_var` in a
config explicitly unfreezes), **bounds are intersected**, scale and
mass/width transforms are replaced per name (never stacked), alias
groups (`var_equal`) union-merge, defaults merge.  The per-name
transform replace lives in `ConstraintManager.set_mass_width_transforms`
/`set_scale`: identity is the transform's **output names** (two
transforms producing the same parameter are alternatives; a transform
consuming another's output is a legitimate chain), and only transforms
registered by *earlier* calls are eligible (a model may legitimately
list several transforms producing the same family within one call — TD
models), so single-config behaviour is unchanged.
`setup_mass_width_transforms` therefore always calls with `reset=False`;
a shared cm must never be reset by a joining config.

### Basis PWA (`amp_model: pwa_gen`, alias `pwa_basis`)

Projection-sum PWA on the particle `BasisModel` basis: for a chain whose
resonance is a `BasisModel` the amplitude is
`A_w = ck_w·fa·fl·N_{i(w)}(m) / Σ_j g_j·G_j(m)`, expressed in the existing
kernel vocabulary as an **opaque basis sum** (`BW = Σ_j coeff_j·F_j`) plus a
tabulated **numerator** factor.  Everything is additive — a config where the
resonances use the *default* `BasisModel` basis (`model: basis`) produces
byte-identical `pwa` kernel config / NLL / gradients.

Kernel-config keys (only emitted when a model actually needs them):

* `n_table` (complex `(n_rows, n_bins)`, row 0 ≡ 1), `n_min` / `n_delta`, and
  `n_index` (int32 `[n_fact]`, one entry per **(wave, factor)**
  `f = w·n_res + r`, `0` = constant row) — the per-event numerator factor
  `Π_r N_{n_index[w·n_res+r]}(m_e)`, applied only when some `n_index != 0`.
  Each factor reads **its own BW's mass column**, `mass_index[bw_order[f]]`
  — the same one its denominator propagator uses, so `B → R1 x, R1 → R2 y`
  gives `N_R1(m_R1)·N_R2(m_R2)`.  There is no separate `n_mass_index`: a
  second copy of that mapping could only drift out of sync with it.
* `den_row` (int32 `(n_unique_bw, n_basis)`: `0` = F 1, `1` = F −m²,
  `2+r` = `den_table[r]`, `-1` = 0), `den_table` (complex `(n_extra, n_bins)`,
  the finished extra rows `m⁴`, `−iρ`, `+i·s·ρ`, …), `den_min`/`den_delta`.
  Present when a resonance has a basis transform or extra basis rows; the
  backends then take an explicit `params["coeff"]` `(n_fact, n_basis)` and
  return `grads["coeff"]` instead of deriving `coeff` from `m0`/`g0`.

ck rule: one chain expands into one wave per free numerator row, with
`ck_w = g_ls[chain]·n_i` (the heads go into the `ck_map` tuple, so
`CKProduct` builds the outer product).  `ck_map`/`get_ck_map()` carry the
expanded combinations; `FlatKernelParams` builds the flat `coeff` and chains
`grads["coeff"]` back to the basis *weight* names, and each resonance's own
basis transform — `PWAGen.extra_transforms()` returns exactly the
`_pg_bws[i]["transform"]` list, registered by
`Fitter.setup_mass_width_transforms` as mass/width-style transforms — maps the
weights to/from the physical parameters (the `make_basis_transform` contract;
`PlainBasisWeightsTransform` carries its own EXACT VJP — `s0 = m0²` and
`{g}_t = m0·g` are differentiated in closed form, not by finite differences).  A **combined** wrapper is unnecessary: the constraint manager
already unions the list (inputs added, outputs removed, constants pinned),
de-duplicates by structural signature and chains in registration order, so
`extra_transforms` hands the per-model transforms over as-is.  A model whose
`make_basis_transform()` returns `None` contributes nothing — its weights ARE
the parameters, which is a legitimate model, not an error.

Backends: `numpy_flat` (`default` for `pwa_gen`) — the flat config's
reference implementation.  The GPU siblings `cuda_flat_pwa_gen` and
`cuda_flat_cache_pwa_gen` (cached `F`/basis/`fa`) read the same config.  A
`pwa_gen` config carries none of the `den_row`/`n_index`/`bw_order`/`matrix_angle`
keys, so only backends that read the flat config are registered.
The plain-PWA backends (`numpy_pwa`, `cpu_v5_pwa`, `cpu_pwa_s0c`,
`cuda_v4_pwa`) stay registered for `model="pwa"` alone.

### `resolution_size` — the grouped log-sum objective

Every pwa_gen backend takes `resolution_size` (constructor kwarg, also via
`backend={"name": …, "resolution_size": N}`, default 1).  Groups are
consecutive events aligned to the **global** event index (`g = e // N`),
independent of the tile or `batch_size`:

```
W_g = Σ_{e∈g} w_e                 S_g = Σ_{e∈g} w_e·(P_e/norm + bkg_e)
Q      = -Σ_g W_g·log(S_g/W_g)    (W_g = 0 ⇒ the group is inert)
dQ/dP_e = -(W_g/S_g)·(w_e/norm)
dnorm  = Σ_g W_g·Pb_g/(S_g·norm²)      Pb_g = Σ_{e∈g} w_e·P_e
```

`resolution_size = 1` is exactly the per-event NLL `-Σ w·log(P/norm + bkg)`.
A group is AVAILABLE when `|W_g| > 1e-12` — an ABSOLUTE epsilon, because a
group whose weights cancel can sum to a few 1e-17 that is not exactly `0` — and
the mask covers the ratio `S_g/W_g` — the only division by the TOTAL — so a
numerically-zero total never divides (the scale `-W_g/S_g` divides by the group
SUM `S_g` instead: `S_g = 0` is a separate degenerate case, ±inf, pre-existing
and reachable only with `P = 0` and `bkg = 0`).  The SIGN of `W_g` is part of the
formula, so a negative total is computed rather than dropped (`Q(-w) = -Q(w)`,
`dQ/dP(-w) = -dQ/dP(w)`), and the weights need not share a sign — a signed
(sWeight) bin is a legitimate group — but its MEAN PDF must come out positive:
a group whose `S_g/W_g <= 0` has no log, and the kernels return NaN for it with
no diagnostic (the reference warns once, through numpy).
At `> 1` with **group-normalised** weights (Σw = 1 per group) the log argument
becomes the group's mean pdf — that is a *different* objective from the
per-event sum (a Jensen shift), not an approximation of it; normalising this
way is what keeps `Σw` equal to the group count so the fitter's purity
constant `-log(p)·Σw` stays exact.  `P` returned to the caller is always the
per-event intensity — grouping changes the objective, never `P`.

Real use is **10–100**, i.e. larger than a CUDA tile, so a group straddles
tiles: the kernels accumulate per-group partials in global `gS`/`gPb`/`gW`,
close them in a small per-group kernel that also publishes
`scale_g = -W_g/S_g`, and then the gradient pass reads `dqp[ge] = scale·w/norm`
instead of deriving `dQ/dP` locally.  That costs one extra forward pass only
when `rsize > 1`; `rsize == 1` and `norm=None` keep the single-pass path and
launch no extra kernel.  Cost measured on the 100-wave/2-projection shape at
65k events: 8.6 ms → 11.9 ms, flat across `rsize` 10…100 (the extra pass is
per-tile, not per-group).  A short final group (`ne % rsize != 0`) is handled
everywhere; the CUDA group buffers are sized from the real `ne` at
`load_data`.  Fixture: `tests/test_pwa_gen_resolution_size.py`.

Every registered particle model must subclass `BasisModel` (`register_model` raises otherwise), so the basis protocol is always available.  **Two PARALLEL particle interfaces, `BaseModel(BasisModel)`.  `BasisModel` is the INTERFACE** — `num_basis` / `den_basis` / `get_num_name` / `get_den_name` / `num_slot_names` / `make_basis_transform` (default `None`) / `get_defaults` (default `{}`) / `amp_raw` / `amp` — and it knows nothing about running widths, gamma rows, mass or width.  `den_basis` and `get_den_name` RAISE: a basis cannot invent its own denominator; the denominator WEIGHTS are simply the resolved dict's entries read by name (the model's transform outputs, or its parameters when it has no transform) and the numerator likewise — the transform writes `head{mag}`/`head{phase}`, the amplitude reads them.  There is no weight function on either side.  **`BaseModel(BasisModel)`** adds the other interface (`gamma` / `get_gamma_name` / `get_mass_name` / `get_gamma_count` / `get_defaults` / `get_bw_params` / `get_bw_param_names` / `make_mass_width_transform`) which the plain `pwa` family reads, and is also the interface's DEFAULT implementation: its `den_basis` composes `[1, −m², −i·γ…]` from its OWN `gamma`, so the delegation is the subclass's business, never the interface reaching into a sibling.  The two have SEPARATE evaluation entries — `BasisModel.amp_raw` is the basis ratio at the parameters as given and `amp` is that composed with its BASIS transform; `BaseModel.amplitude_raw` states the denominator through the gamma names at the parameters as given and `amplitude` is that composed with its MASS/WIDTH transform — so neither calls the other's path.  `amp` must be a real method, NOT `amp = amp_raw`: a class-level alias binds the function, so a subclass overriding `amp_raw` silently keeps the stale base implementation.  **`kmatrix_n`** is the K-matrix family (its only classes: `kmatrix_n`, `kmatrix_n_gs`).  Its `ρ` is `bwr_model.phase_space` = `(q/m)·q^{2L}·B'²`, M-FREE (`phase_space(m)/phase_space(M) ≡ running_width(m, M)` exactly, so the coupling carries the scale; no `m_π`-based threshold anywhere).  ONE class whose pole content is a LIST — `mass_list: [m1, m2, …]` / `width_list: [Γ1, Γ2, …]`, so `n_pole = len(mass_list)`; BOTH lists are required and equal length, `n_pole` is not a key at all, and there is no scalar `width` shorthand (poles are different resonances — there is no total to split).  The optional `mass` is only the GS reference `M`, default `mass_list[0]`.  The fitted parameters are `{name}_mass{i}` / `{name}_width{i}` with `i = 0 … N−1` (the `mass_list`/`width_list` entries are their defaults) plus the `{name}_beta{i}{mag,phase}` numerator pairs with `i = 1 … N−1`, which have NO config key and NO default — a coupling is linear in the amplitude and zero at the origin, so like `g_ls` it starts random (`U(-π, π)`) and is set by `--init` / the constraint file (magnitude/phase suffixes from `complex_tail`).  `beta0 ≡ 1` is the GAUGE head: the numerator's overall complex scale is unobservable (`P → |c|²P`, `norm → |c|²norm`, so `P/norm` is invariant), so fixing it leaves `2N + 2(N−1)` free parameters — the same count as N Breit-Wigners with one overall reference fixed (at N = 1 there is no numerator parameter); `L` defaults to `BasisModel.default_L()` — the lowest partial wave of the particle's own decay, `min(l for l, s in decay[0].get_ls_list())` — one rule shared by `BWR`/`BWRS` and both `kmatrix_n` classes (the class fallback is 0, the GS variants 1, and it applies only when no tree is attached; an explicit `L:` always wins); the scalar `mass` is build-time only (the reference `M`) and is NOT a parameter.  There is NO `g{i}` parameter — the basis transform derives `g_i²` from the width — and an unknown per-pole key is simply ignored, so only `beta{i}` is read for the numerator.  `widths` means WIDTHS — the convention is `m·Γ(m) = m_i·Γ_i·ρ(m)/Re ρ(m_i)` (the FULL, possibly complex `ρ(m)`; only the normalisation at the pole is `Re`), the `−i` coefficient of the propagator, so `Γ(m_i) = Γ_i`; the transform computes that coefficient once, `g_i² = m_i·Γ_i/Re ρ(m_i)` (the `−i` already sits in the basis row, so the absorptive part is `Re ρ`; `Re ρ_gs(m_i) = 1` exactly, so the GS subclass overrides only `ρ`), and feeds it to the polynomial weights without a sqrt round trip.  `mass_list: [m0]` / `width_list: [Γ0]` alone therefore reproduces `BWRS` / `GS_rho` with no manual coupling arithmetic.  `width_norm: false` switches that pole normalisation OFF (`g_i² = m_i·Γ_i`) — for a unit already normalised at the pole, or to drop the `Re ρ(m0)` dependence entirely; the declared width is then reproduced only where `Re ρ(m_i) = 1` (`width_norm: true` is the default; anything that is not a bool raises).  It also makes the basis transform's VJP ANALYTIC (`KMatrixNWeightsTransform.backward` is closed form — every weight is a polynomial in `m_i²` and `Γ_i`, linear in `β` — with no extra `forward` calls).  `width_norm: true` is analytic too: its one non-polynomial piece, `dRe ρ/dm`, is the `KMatrixNModel.drho_dm` hook — a centred difference of `ρ` (two evaluations) by default, or whatever a subclass/instance sets (an exact expression) — not a difference of the whole transform.  Its phase space is the METHOD `_rho` (`bwr_model.phase_space`) — THERE IS NO `rho:` CONFIG OPTION — and the GS variant is the SUBCLASS `kmatrix_n_gs`, which overrides that one method with the complex `gs_unit`; daughters come from the decay tree, else `daug2Mass`/`daug3Mass`.  It emits `2N+1` denominator rows (`[s^k]` + `[−iρ·s^k]`) and `N` numerator heads; the weights are the polynomial coefficients of `Π(m_i²−s)` / `Σ g_i² Π_{j≠i}`.  At N=1 it IS `BWRS` / `GS_rho` (gated) — that anchor is what let the fixed-arity two- and three-pole models be deleted once `kmatrix_n` reproduced them bit for bit; N ≥ 2 are plain instances of the same class.  A pure `BasisModel` — both classes.  **`kmatrix_n_ieps` / `kmatrix_n_gs_ieps`** are case-1 copies (the parent is untouched) that add the `m² − iε` prescription to EVERY pole factor, linearised: `Π_i(m_i²−s+iε) = Π + iε·D + O(ε²)` with `D = −Π' = Σ_i Π_{j≠i}`, so the extra rows are `i·s^k` (k = 0 … N−1) with the DERIVED weights `−ieps·(k+1)·w_{k+1}` (no new parameter — only `ieps`, whose weight slots are transform outputs, never fitted).  It turns a simple real-axis pole (below-threshold mass, zero width) into a finite amplitude; a DEGENERATE pair is a double root where `D = 0`, so the linear term cannot lift it, and `gs_unit` is `nan` below threshold, so the GS variant cannot regulate there.  `ieps: 0` (the default) is bit-identical to `kmatrix_n`.  **`ExpCheb`** is the exponential lineshape `exp(-k(m²-m0²))` as a basis model: rows `T_n(t)` (Chebyshev, `t = ((m_lo²+m_hi²)/2 - m²)/((m_hi²-m_lo²)/2)`) and ONE denominator row (1), with the fitted `(m0, k)` entering ONLY the weights `e^{k(m0²-s_c)}·(1 or 2)·I_n(k·half)` — closed-form (Bessel), analytic in both, no `k`-grid / spline / SVD, and no growing envelope in the rows (which is what forces `gamma_clip` in `ExpSpline`/SVD).  11 rows → 7e-9, 15 → 2e-13, UNIFORM in the fitted `m0` (a drift only changes the scalar prefactor); the end-to-end floor is then the kernel's table interpolation (~`1.4e-3/n_interp²`, 2.8e-7 at the default 2000), so raise `n_interp` through `build_defaults.scope` rather than adding rows.  Config keys: `mass`, `k`, `n_cheb`, `m_range` (default `[2·M_PION, M_B - M_PION]`).  **A basis-only model is refused by the plain-`pwa` path** with a message naming `amp_model: pwa_gen` — the interface consequence, not a flag: `kmatrix_n` has no `gamma` / `get_gamma_name` / `make_mass_width_transform`, and it brings its own basis transform (`KMatrixNWeightsTransform`).  `BaseModel`'s default basis is `[1, -m², -i·γ_j(m)]` with weights `[m0², +1, m0·g_j]` — the m² weight is the SHARED literal `"one"`, fixed to 1, so the NAME READS AS ITS VALUE; `poly` is deliberately NOT used, because it reads like a FITTED coefficient while this weight is a fixed -1.  The pair is self-consistent and reproduces the plain BW denominator `m0² - m² - i·m0·Σ g_j γ_j`, so a plain model, a BasisModel and the pwa_gen kernel share ONE implementation instead of three copies that can drift.  `BaseModel.make_basis_transform()` returns `PlainBasisWeightsTransform` (in `particle_model/base.py`, NOT in `pwa_gen_transform` — it reads `get_gamma_name()`, which only `BaseModel` has), which publishes those weights as transform OUTPUTS.  Models with a non-uniform basis override the transform (`kmatrix_n` does).  `RhoOmegaGS` (10 basis rows) needs no override: the default basis transform holds its coupling stage, so the two paths agree.  `_pg_den_basis` calls `model.den_basis(grid)` and does NOT restate the default: a second copy can drift out of sync with `_den_weights` and silently flip the m² term.

**Pole positions (`solve_pole`)** — a K-matrix pole is NOT a Breit-Wigner peak, so `get_bw_params` (a real running-width peak) is meaningless here: the pole is the zero of `D(m) = P(m²) − i·ρ(m; sheet)·Q(m²)` in the complex MASS plane, where `P`/`Q` are the two real-row weight polynomials (the amplitude's own denominator — `β` cancels, it only normalises the numerator).  `KMatrixNModel.den(m, sheet=1)` evaluates it at a complex mass, and `solve_pole(inits=None, sheet=1, tol=1e-9)` runs a capped Newton from each `mass_list` entry (or from the given complex-`m` `inits`) returning one record per init: `m` (=√s), `s`, `mass = Re m`, `width = −2·Im m` (i.e. `√s = M − iΓ/2`; a physical resonance has `Im √s < 0`), `residual = |D|`, `converged`, `n_iter`.  `sheet` is the INT `1` / `−1` and it is NOTHING BUT THE SIGN OF THE PHASE-SPACE SQUARE ROOT — `q = ±sqrt(p²)/(2m)`, threaded through `_two_body_cm_mom` / `phase_space` / `gs_unit` / `_rho(m, sheet)`.  It lives on the ROOT, not on ρ as a whole, because a multi-channel model (Flatté-like) has one `sqrt` per channel and can put them on different branches.  For this one-channel family ρ is odd in `q`, so `ρ(m, −1) = −ρ(m, 1)` exactly and `den(m, 1) + den(m, −1) = 2·P(m²)`; the GS unit additionally moves `fs` through the `log` of `h(s)`, so there the two branches are NOT exact negatives (measured 0.8 % apart at `0.775−0.05i`, 5.5 % at `0.70−0.10i`, pole shifted by 1e-5).  Measured: zero widths reproduce `mass_list` exactly (residual 0, one iteration); a constant ρ (sheet-blind) gives `s = m₀² − i·m₀Γ₀` to 1e-10; ππ P-wave `m₀ = 0.775, Γ₀ = 0.149` → `0.76996 − 0.07501i`; the production `a2(1320)` 4-pole set converges on all four poles (residual ~1e-14) on every sheet.  A COMPLEX mass needed the analytic continuation of ρ: `_two_body_cm_mom` (both `bwr_model` and `gs_rho_model`) keeps its below-threshold clamp on the real path and takes `±sqrt(p²)/(2m)` (no clamp) for a complex one, and `gs_unit` / `_rho` no longer force `dtype=float` — real inputs are unchanged bit for bit.  `kmatrix_n_gs` degenerates to the `GS_rho` propagator at `width_norm: false` with `width_list = [g0]`, so its pole IS the GS pole; `kmatrix_n_ieps` inherits `solve_pole` and reports the ε→0 pole (`ieps` is a real-axis regulator, not part of the pole condition).  `Fitter.get_bw_params` / `particle_bw_params` still refuse a basis model — the report is a 2-number BW peak — so `solve_pole` is the model-level answer.

**Which models are dispersive at all.**  PLAIN `kmatrix_n` contains NO dispersion: its ρ is the real M-free phase space (0 below threshold, real above), measured `Re ρ` only — nothing in it is a dispersion integral.  The complex unit, and with it any Re/Im structure, belongs to `kmatrix_n_gs` / `GS_rho` alone (`ρ = Γ/g0 + i·fs/M`).
**The GS unit's h is the analytic function, for EQUAL daughters.**  With `m1 == m2 == m` the h function has the closed analytic form `h(s) = (2/π)(q/√s)·arccosh(√s/2m)`, `q = sqrt(s−4m²)/2` — single-valued on the s-plane cut along `[0, 4m²]`, so `Re h` and `Im h` are a Cauchy (dispersion) pair on that cut.  The implementation is the log form `(2/π)(q/√s)·ln((√s+2q)/sm)`; the two agree to 4e-16 (ππ) and 2e-15 (K Kbar), gated in `tests/test_rho_omega_gs.py::test_h_is_the_analytic_arccosh_form_for_equal_daughters`.  That is a statement about h's OWN cut — NOT that `fs` equals a Γ-dispersion integral over `[4m², ∞)`: no code integrates anything (`fs` IS the closed form), and such an integral is only conditionally convergent for a linearly growing Γ.  On the cut h is real, so the discontinuity of the unit there comes from the `q³` factor and is purely imaginary.  With UNEQUAL daughters the same log form uses `sm = m1 + m2`, which is the equal-mass formula, NOT the general unequal-mass loop: the difference is nearly degenerate with using the mean mass (measured ratios 1.00…1.05 for `|m2−m1|` = 0.02…0.20) but it remains an approximation.  It is not exercised in production: the GS-unit users are `GS_rho` (ρ770/r1450/r1900) and `RhoOmegaGS`, both ππ, i.e. equal-mass; the unequal-mass channels (πη) go through `BWR` / `one` / `ExpSplineSVD`, which have no h at all.

**Wave indexing**: a basis resonance expands ONE geometry wave into `count` FLAT ck slots (one per free numerator row), contiguous and in base order — `AmplitudeModel.wave_expansion() -> [(base_index, offset, count)]`, whose base default is the IDENTITY (plain `pwa`) and which `PWAGen` overrides; `sum(count)` is the FLAT base wave count (equal to `len(get_partial_waves_params())`, i.e. `get_ck_map()` pre-block) and therefore the block stride of the flat ck vector.  `full_decay.get_partial_waves_params()` is GEOMETRY-only (one entry per wave, no heads) and must never be used as the stride or as a flat ck index — that is a silent mis-mask, not an error: measured on the `kmatrix_n` production config (20 geometry waves, 26 flat slots) the geometry-based grouping claimed 20 of 26 slots, pointing every wave after the first expanded one at a neighbour's slot.  Consumers route through the expansion: `scripts/calc_first_decay_fractions.py` / `calc_sub_decay_ratios.py` (the stem regex still reads the geometry list — the numerator head is appended LAST, so `pw[1]` is unchanged) and `plot_pwa_groups.discover_pwa_groups`, whose block expansion is `block · sum(count) + slot`.

**The `Fitter` never touches particle models.**  `AmplitudeModel` owns the tree, so it owns every sweep over it: `particle_transforms()`, `particle_defaults()`, `particle_model(name)` and `particle_bw_params(name, resolved)` (the pole report: the model names the parameters it depends on — `get_bw_param_names`, overridden by `ck_matrix_v2` for its standalone width — and computes the pole).  `Fitter.setup_mass_width_transforms` just registers the list — it holds no model-specific knowledge.

The walk lives in `_particle_mw_transforms()` and `AmplitudeModel.particle_transforms()` returns exactly it — the `pwa` list.  **`PWAGen` overrides `particle_transforms()` outright** with its own: per-resonance basis transforms (`extra_transforms()`, which also drops a transform declaring neither inputs nor outputs — a no-op cannot change a value or a gradient) plus one `FixedValueTransform` built from its own `constant_weight_values()`.  No particle transforms: its coefficients ARE the basis weights and each basis transform is self-contained, so a particle transform would feed nothing while running on every `resolve`/`chain_gradient` and striking its outputs off the fitted surface.  The base class has no switch and no `constant_weight_values()` / `extra_transforms()` hook at all.

**The default basis transform is SELF-CONTAINED.**  `PlainBasisWeightsTransform` is every model's one answer to "physical parameters → basis weights": it holds the model's own `make_mass_width_transform()` stage in `self._mw` whenever a coupling it reads is DERIVED (`RhoOmegaGS`: `w0..w7` from `mass/width/mass2/width2`; `BWRS`: `{p}_width_t` from mass and width), and declares THAT stage's inputs — the physical parameters — as its own.  The mass name comes from `get_mass_name()` and is declared only when the stage does not produce it (`KToSVDWeightsTransform` returns it); declaring it anyway puts a direction on the fitted surface that the stage then overwrites.  A model whose couplings ARE its parameters (the default plain BW) declares them directly and holds no stage.  Measured `input_names`: `RhoOmegaGS` → `[mass, width, mass2, width2]`; plain basis → `[mass, width]`; `OneModel` (constant basis) → nothing.  So no transform has to be registered before it for it to be correct.

`amplitude` is `BaseModel`'s evaluation and states the denominator through the GAMMA names (`m0² − m² − i·m0·Σ g_l·γ_l(m)`); `amplitude_raw` is its own basis ratio and `amp_raw` is `BasisModel`'s.  `PlainBasisWeightsTransform` is that one conversion WITH the gradient: `forward` computes `s0 = m0²` and each `{g}_t = m0·g` and publishes every `get_den_name()` slot except `one`, and `backward` is the exact VJP of it.  The names are the layout: `{name}_s0` carries m0² and each `{g}_t` carries `m0·g`, so `backward` states the derivative of that same conversion against those exact names — no stored classification, no index into a list.  `_resolved()` MERGES (`{**d, **self._mw.forward(d)}`), the VJP chains the coupling gradients through `self._mw.backward`, and a missing declared input raises rather than resolving to 0.  A transform's `forward` returns ONLY its outputs, so the mass must be carried through explicitly.

**A transform must NOT emit one of its own input names.**  `apply_forward` writes `output_names` into the resolved dict, so an overlapping name OVERWRITES its input and the physical value is lost.  The kernel-facing `m0·g` slot is therefore named `{gamma}_t` (`bwr_model.BWRSModel.get_gamma_name` uses this convention), and `PlainBasisWeightsTransform` reads `{gamma}` while producing `{gamma}_t`.

`"one"` is NOT a per-resonance transform output: it is the constant m² coefficient (+1, the row is `-m²`), independent of every parameter.  It is produced ONCE for the whole fit by a `FixedValueTransform` (`param/constraint.py`) built from `PWAGen.constant_weight_values()` — `{"one": 1.0}` when its `den_names` contains it — and appended **last** in `PWAGen.particle_transforms()`, after every per-model transform.  One producer per name matters: two transforms declaring the same output are treated as alternatives by the constraint layer, so with a second producer the surviving value would depend on registration order.  `PlainBasisWeightsTransform` therefore excludes it from `output_names`, and no consumer patches another transform's output.

**`PWAGen.build_kernel_config` must NOT call `build_single_index()`.**  That method is the PLAIN-PWA index builder: it emits `g0_index` / `g0_mass_index` / `gamma_table` for a kernel whose denominator is `s0 − m² − i·mult·γ(m)`.  The basis path has no gamma table — it reads each resonance's BASIS rows — so `_pg_host_records` derives its BW list straight from the decay tree (`bw_names = [dec.core.name for dec in ch.decays[1:]]`, first occurrence, chain order) and never touches `unique_bw`.  Deriving from the tree keeps the basis path independent of the plain-PWA index structures.  The loops `unique_bw` / `unique_gamma` / `unique_fl` are then only exercised by the `pwa` path, where they belong.

**Consequence for the fp32 gates:** the `float2` cache floor tracks `P`'s DYNAMIC RANGE, not `n_basis`.  Measured: `_km`/`_same` agree with `numpy_flat` to ~1e-7, while `_ident`/`_cp` (P spans 7.5e-4 .. 7.2e2) reach ~6e-6 in `Q`, ~3e-5 in `dck`/`dcoeff`.  `_rel` divides the worst ABSOLUTE error by the global max, so the near-zero events dominate it.  The kernels agree with EACH OTHER to 1e-16 and the per-event MEDIAN relative error stays ~1e-7; the tests use per-quantity bounds (`CACHE_FLOOR`, `CACHE_FLOOR_P`, `CACHE_FLOOR_COEFF`).

Basis mixing: a config may put a `BasisModel` resonance and an ordinary
resonance side by side — the generic path then tabulates *every* resonance's
rows past the two built-ins, and a plain resonance contributes
`[m0², −1, m0·g_l]` with the same numbers as the non-generic path.

**Identical-particle / CP blocks (`n_blocks > 1`) ARE supported, and it is
purely a build-time index rebasing** — no backend knows blocks exist.
`build_from_groups` emits the wave axis as `n_blocks · n_base` and rebases
every per-use index onto its block's column band; the backends already read
`fl_q_index` / `num_m_index` / `angle_index` as plain column numbers and
iterate `k` over `fl_table.shape[0]`, so `n_wave == len(ck)` holds by
construction.

The block bands come from `build_tree_event_data`, which concatenates one band
per block: `mass` → `n_blocks·n_topo·n_res`, `q` → `n_blocks·n_topo·n_decay`,
`angle` → `n_blocks·n_topo`.  So the strides are exactly those three
quantities, and block `b` owns `[b·stride, (b+1)·stride)`.

The block ORDER must match `get_ck_map()` (cp-outer, perm-inner, combo
innermost), which is what `DecayTree.block_orders()` already yields (all
permutations, then their CP copies), so block `b` is ck block `b` — the two
orderings were checked rather than assumed.

The angle formula is block-**invariant** (`_wave_angle_terms` depends only on
`chain, ls, projection`); a CP block is the same chain evaluated on conjugated
momenta, and the CP/parity transform is applied to the DATA.  The angle basis
KEY, however, uses the block-rebased column, so a CP block gets its own rows —
its columns are a different function of the event.

A spinful final needs the CP projection relabel
`lambda_i -> -lambda_{CP(i)}` (self-conjugate finals included: their helicity
is negated), which the builder applies to the CP block's projection terms
only; the block's data is the conjugated event band.  `angle_k` is `float64`
because a spin-1/2 alignment uses HALF-INTEGER frequencies (an `int32` cast
used to turn `0.5` into `0`, breaking the CP/base coherent sum while the base
`P` still matched).  A spinful `cp_particles` pair therefore reproduces the
`pwa` amplitude, and so does a spinful PAIR moved by an identical
permutation: `DecayTree.block_transformations` maps the helicity slots with
the SAME permutation as the momentum columns (`p` base, `c∘p` CP) and
negates them for the CP momentum, so every block conjugates
(`P_cp = P_base`, coherent `4P`).  Only a moved SELF-CONJUGATE spinful final
is still refused — the pre-existing self-conjugate CP phase is only
intensity-conjugate (3.943 vs 4 even at `n_perm=1`).  Spin-0 CP (the
fixtures below) is unchanged.

Fixtures: `tests/config_pwa_gen_ident.yml` (identical only, 2 blocks) and
`tests/config_pwa_gen_cp.yml` (identical AND CP on the same pair, 4 blocks —
the hardest case).  Gates in `tests/test_pwa_gen_blocks.py`, including two
that do not trust the backends: block 0 must be byte-identical to the
`n_blocks == 1` config once un-rebased, and the objective must equal the
quadratic form its own unit responses imply (with a non-zero off-diagonal
block, i.e. the blocks interfere as amplitudes rather than summing as
independent intensities).

In the generic path the fitted `coeff` block replaces `m0`/`g0`, so the
`{name}_mass` / `{name}_width` parameters are **not** free there unless they
are also basis-transform inputs (otherwise they would be identically-zero
gradient directions).

Fixtures: `tests/config_pwa_gen.yml` (default basis, gate A),
`tests/config_pwa_gen_km.yml` (`kmatrix_n`, gate B/C), `tests/test_pwa_gen.py`
(includes mixed-basis, two-K-matrix, CP-block and numpy/cpu parity cases),
`tests/test_flat_tile.py` (the s0e compute family) and
`tests/benchmark_flat_pwa_gen.py`.

**`skip`** (`model: skip`) is a particle model whose denominator basis is the single constant row `[1]` —
the way a config STATES "this factor is 1".  It carries no flag: the decision is a DICT-ONLY optimisation
of the built flat config, `tabpwa/pwa_gen_config.drop_unit_factors(kc)`, applied once inside `build_from_groups`
(`return drop_unit_factors(config)`), so every `pwa_gen` backend — `numpy_flat` included — receives it.  `drop_unit_factors`
drops every factor `r` whose DENOMINATOR is the constant 1 in EVERY wave — the check is the whole
chain `gamma_matrix[:, r]` (which rows it selects) → `basis_table` (the row really is 1, not merely named
`one`) → the weight (`den_names == "one"`, the fixed parameter-free coefficient) → the NUMERATOR
(`num_table[:, r]` must be the constant 1 in every wave).  The numerator check is what keeps
`spline_c_idx` — a unit DENOMINATOR carrying the whole lineshape in its numerator — from being dropped
(measured: dropping it silently deleted the expansion); `skip`'s numerator IS 1, so `skip` still drops.
A numerator axis that is PRESENT but unreadable (not 3-D, or the wrong `n_res`) **raises** instead of
falling back to the denominator-only rule — `dedup()` emits a 2-D `num_table`, so a deduped config
cannot answer the question at all and must be passed in its full form.
It shrinks ONLY the factor axis: `num_table`, `gamma_matrix`, and the basis rows only that factor selected
(`basis_table`, `basis_m_index` ROWS, `basis_m_key`, `basis_kind`, `den_names`, `basis_key`); the shared
`one` row survives.  `num_m_index`
and `basis_m_index` keep their STRUCTURAL values — they ARE the mass column (`n_res·topo + r`), so nothing
is remapped and the event buffer keeps a column per structural factor (`pwa_build` and `read_var` stay
structural; the kernel simply never reads the dropped column).  A factor that is 1 in only SOME waves is
LEFT ALONE (the axis is shared), and `drop_unit_factors` returns `kc` ITSELF when nothing is droppable, so
every existing config is bit-identical.  When EVERY factor is droppable the axis is NOT emptied — the FIRST
factor is kept, so an all-constant chain is `n_res == 1` with the constant row (`n_res == 0` is not a shape
the builder/kernels represent, and the declared count made it look like that many resonances); the numbers
cannot move, because the kept factor is the constant 1.  `model.n_res` / `decay_tree.n_res` stay the
STRUCTURAL `n_decay − 1`.
A config switches it off with `drop_unit: false`, which keeps every factor — the reference the drop has to
agree with (same P, Q within 1e-13).  `skip` is `pwa_gen` only: on the plain `pwa` path it declares no
running width, so that guard is the error.  `one` is NOT this — numerically 1 but occupying a slot, so its
users' configs are untouched.

**`delta`** (`model: delta`) is the NARROW-WIDTH declaration: a factor whose
invariant mass is a point.  It states BOTH halves, because they must agree —
the phase-space GENERATOR nests the node as `(mass_gen, [daughters])` (TFPWA's
`phasespace` pin syntax) and FLATTENS every other intermediate, while the
AMPLITUDE is the constant 1 exactly like `skip` (so the factor is dropped by
`drop_unit_factors` too).  A pinned sample over a mass-dependent amplitude, or
a constant amplitude over a pinned sample, would normalise the model over a
sub-manifold; one declaration removes that choice.  `mass` is REQUIRED and is the MODEL's reference (the `q0` of the running
width / barrier factors, and what a parent's `q0` reads); `mass_gen`
(default: `mass`) is the GENERATOR's pin — the invariant mass the SAMPLE
carries — so a width defined at one mass can be generated at another.  Both are
BUILD-TIME constants, not fit parameters: moving either would move the sample.
A `width` is ignored (a point has none).  The walk that builds the tree is
`pwa_build._pinned_mass_tree`, and `generate_pwa_phsp` takes that path only when
some node pins its mass — with no `delta` in the chain the sample is the same
flat n-body (or 3-body closed-form) sample as before.  SEVERAL delta nodes in
one chain are pinned independently — at the same level (two delta daughters of
one resonance, e.g. `B+ -> X K+, X -> D*+ D*-` with both `D* -> D0 pi` columns
exact) and nested (a delta inside a delta), because the walk recurses.  Such a
chain must be BINARY: the decay grammar and the angular amplitude are two-body
(`Decay.get_ls_list`, `helicity_angle.tree_info`, `decay_angles_vectorized` all
read `outs[0]`/`outs[1]`), so a three-element `decay:` list is NOT a 3-body
amplitude — its third daughter enters neither the (l, s)/parity enumeration nor
the angular factor.  Fixtures
`tests/config_pwa_gen_delta.yml` (one pin), `tests/config_pwa_gen_delta_2.yml`
(two at the same level) / `tests/test_pwa_gen_delta.py`.

### Complex cubic spline in the numerator (`model: spline_c_idx`)

`SplineCIdx` (`particle_model/spline_c_idx_model.py`) is TFPWA's
`Interp1DSplineIdx` (`tf_pwa/amp/interpolation.py`) ported onto a
`BasisModel`: a **complex cubic spline in the daughter invariant mass, carried
by the NUMERATOR**.  The rows are solved ONCE at construction by
`spline_k_model.spline_basis_matrix` — the VERBATIM port of TFPWA's
`spline_xi_matrix` (piecewise cubic monomials `a + b·m + c·m² + d·m³` per
interval, one column per knot) — with **`bc_type: not-a-knot`** (the default;
`natural` differs by up to 0.449 in a cardinal row, so the choice is not
cosmetic; TFPWA's `clamped` has no port and is refused by name).
`with_bound` (default `False`) pins the two END knots to 0 by DROPPING columns
0 and N−1 (`n_free = N − 2`); `True` keeps all `N` (`n_free = N`) — column
omission is exact because the matrix is linear in the knot values.  The rows
are REAL; the coefficient is COMPLEX, one per FITTED knot, so `c_i = A(
points[i])` and `A` is the complex cubic spline through `(points[i], c_i)`.
`points` (or `min_m` / `max_m` / `interp_N`) needs `N > 2`, finite, unique,
ascending (not-a-knot is SINGULAR at exactly three knots and says so — use
`natural` there).  The denominator is the single constant row `[1]` (the
shared fixed `"one"` — the `SkipModel` shape), so `|A|² ∝ |Σ_i c_i·B_i(m)|²`
and the normalisation is the fit's.  `pwa_gen` expands ONE FLAT `ck` SLOT PER
ROW, so a geometry wave owns `n_free` contiguous slots
`ck_{w,i} = g_ls(w)·c_i` and `len(ck) == n_wave·n_free`.  **Nothing but the
coefficients is fitted**: the knots are config constants, so
`make_basis_transform() -> None` (a coefficient IS its knot's value) and
`get_defaults() == {}`; the heads are plain ck parameters, which
`_pg_chain_factors` accepts WITHOUT a transform (a DERIVED weight — `kmatrix_n`'s
β, `ExpCheb`'s Bessel weights — still needs one).  The spelling is TFPWA's:
`{name}_point_{i}r` / `{name}_point_{i}i` (`complex_tail`; the pair
`CKProduct` already builds) — no doubled row axis, and `polar: false` has no
tabpwa counterpart (refused).  GAUGE: TFPWA pins `point_value[fix_idx] = 1`
(default `fix_idx = N//2 − 1`); tabpwa's `ck_redundancy` constrain removes the
same redundancy but pins the FIRST fitted coefficient, so the model only
VALIDATES and EXPOSES `fix_idx` (`fixed_values()` returns the slot dict) — to
reproduce TFPWA's middle knot, free the default pin and `set_fixed(...)`.
`outside` (default `"spline"`, TFPWA's `spline_c_idx`): the interval index is
clipped to `[0, N−2]` and the end interval's CUBIC is evaluated — cubic
continuation, which GROWS (measured on the 6-knot fixture with random
coefficients: `|A|` = 4.8 / 10.5 / 142 at h/2, h, 4h BELOW the support and
5.9 / 15.1 / 236 ABOVE); `outside="zero"` is TFPWA's twin `spline_c` (exactly
0 outside; the two agree inside).  Rows MEASURED on the 6-knot fixture: vs
`scipy.CubicSpline` 5.8e-14 (not-a-knot) / 1.0e-13 (natural), vs an
independent tridiagonal solve 1.1e-13, partition of unity 9.5e-14,
cardinality 2.8e-14 (4.6e-12 over 18 knots); `num_basis` costs 0.14 ms on the
2000-point build grid (0.31 ms at 18 knots; one memoised evaluation per build,
the builder asks once per row on the same object).  TABULATION: TFPWA
evaluates the cubic exactly per event; here `num_basis` is sampled on
`gamma_grid` (`n_interp`, default 2000) and the kernels re-interpolate with
Catmull-Rom, so the amplitude is CR∘spline — keep `points` inside the grid
window (`m_min − 0.01 … m_max + 0.01`) and raise `n_interp` via
`build_defaults.scope` to shrink that extra error, which is ≈2.1e-7 at the
default and falls as `n_interp⁻³` (`~1.6e3/n³`; measured 1.07e-4, 1.33e-5,
1.61e-6, 2.05e-7, 2.46e-8 at n = 250/500/1000/2000/4000).  `drop_unit_factors` checks the NUMERATOR too: a unit
denominator does not make a factor the identity (`skip` still drops, this model
must not).  Fixtures `tests/config_pwa_gen_cidx.yml` (6 points, `with_bound`
default ⇒ 4 slots) and `tests/config_pwa_gen_cidx_2f.yml` (a two-factor chain:
the spline beside an ordinary BW, where the denominator-only rule would have
dropped the expansion); gates `tests/test_spline_c_idx.py` for the model and
`tests/test_skip_model.py` for `drop_unit_factors` (the owner of that function).

## Barrier factors & build-time defaults

The Blatt-Weisskopf form factor `F_L(q)` of every decay vertex is baked into
the kernel config's `fl_table` (all backends / `onnx_cpu` / `onnx_cuda` only
interpolate it), so barrier **forms** are pluggable in pure Python:

- `tabpwa.bw_form_factor.BarrierFactor` — base class (`L`, `q0_ref`, `d`);
  override `factor(q)` and `get_params()` (extra parameters go in
  `get_params`, which feeds `get_id()` and the model's `fl_forms`).
  `register_barrier(name)` registers a subclass; built-ins: `"bw"` (default,
  Blatt-Weisskopf, unchanged) and `"exp"` (`exp(-(q·d)²/2)`).
- Selected **per decay** with the existing decay-entry kwargs:
  `barrier: <name>` or `barrier: {type: exp, d: 1.5, alpha: 2.0}` (extra keys
  go to the class constructor); a sibling `d:` sets the radius.  Defaults are
  `bw` / `3.0`.

**Build-time defaults come from the global build context, not the config.**
`tabpwa.build_defaults` is the module; its `scope(**kw)` is a
`contextvars`-backed `with` scope:
`with build_defaults.scope(n_interp=4000, d=1.5): …`
(`from tabpwa.build_defaults import scope`).  Inside the scope the
given overrides apply; on exit everything is back to the global defaults
(`n_interp=2000`, `d=3.0`, `barrier="bw"`, in `build_defaults.DEFAULTS`).
Recognised keys: `n_interp` (sampling of `fl_table` / `gamma_table`), `d`
(Blatt-Weisskopf radius), `barrier` (default type), `complex_tail`
(`(magnitude, phase)` suffixes naming a complex ck parameter's two slots —
default `("r", "i")`, alternatively `("rho", "phi")`; captured when the model/
transform is built, so set it before constructing the `Fitter`).
Build code reads it when a particle/decay omits the value (`BaseModel._barrier`,
`build_fl_table`, `build_gamma_table`, `particle_model.build_particle`), so
config files stay physics-only.  `complex_tail` is the exception: the
AUTHORITATIVE copy is `tabpwa.param.naming`'s context variable (the transform
layer cannot import `build_defaults`), `scope` mirrors it there, and
`build_defaults.get("complex_tail")` reads it back — the two views cannot
disagree.  A config may also carry a `defaults:` mapping
(`defaults: {d: 1.5, n_interp: 4000}`); `BaseModel` loads it as a **temporary**
context for its own build — it does not leak into the global context.

`BaseModel.fl_forms` is the ordered list of unique `BarrierFactor` objects
(model metadata for the `fl_table` rows); the kernel config keeps only the
arrays the kernels index (see gotcha 13).

### `fl_*` arrays: kernel inputs vs model metadata

`fl_table` is `(n_forms, n_interp)` and the kernels pick a row per
(wave, decay-vertex) with **two independent indices**:

```c
int fl_idx = fl_order[w * n_decay + d];                          // (wave, vertex) -> pair
double q   = momentum[event * n_momentum + fl_q_index[fl_idx]];   // INPUT: which q
fl *= interp(fl_table, fl_type[fl_idx], q, …);                    // FUNCTION: which row
```

- `fl_type` — the `fl_table` **row** (which form / function),
- `fl_q_index` — the momentum **slot** (which input `q`),
- `fl_order` — per (wave, vertex) → the dedup pair `(row, q-slot)`,
- `fl_min` / `fl_delta` — the table grid.

Those five are genuine kernel inputs and stay in the kernel config.  The
*meaning* of each row (`L`, radius, type, params) is not — it lives on the
model as `BaseModel.fl_forms` (a list of `BarrierFactor`); `fl_type` indexes
it.
