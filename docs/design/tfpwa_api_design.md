# TFPWA-compatible configuration and API (design)

Status: design, not implemented.

## 1. Why

Users come from TFPWA, and TFPWA already expresses polarisation, flavour
mixtures, joint fits, data/background handling and the fitting scripts through
a small, familiar vocabulary (`config.yml`, `ConfigLoader`, `MultiConfig`,
`MixConfig`, `polarization`, …).  Making them learn a second vocabulary for the
same physics is a cost with no physics payoff: two dialects drift, and a key
that one framework understands is silently dropped by the other.

**Principle: the public configuration and API mirror TFPWA's, so a user can
switch engines without relearning.**  The same `config.yml` builds the same
amplitude and the same parameters; the same class and method names do the same
things.  Where tabpwa adds something TFPWA does not have it is an explicit,
documented extension, never a redefinition of a TFPWA name; and a key tabpwa
does not implement is reported, not ignored.

The parts that belong to this package — the compute kernels, the exact
gradients, the parameter-transform engine, the fitter core — stay ours.  The
compatibility layer is the front half: configuration, model objects, data and
likelihood, and the high-level classes.

## 2. Compatibility levels

* **C1 — configuration.**  A TFPWA `config.yml` loads in tabpwa and yields the
  same decay structure, partial waves, particle lineshapes, parameter names,
  bounds/float policy, data ordering and likelihood definition.
* **C2 — API.**  The TFPWA names exist with the same meaning: `get_particle`
  / `Particle` / `Decay` / `DecayGroup`, `ConfigLoader`, `MultiConfig`,
  `MixConfig`, `AmplitudeModel`, `Model` / `FCN` / `CombineFCN` /
  `MixLogLikehoodFCN`, `Variable` / `VarsManager`, and the
  `ConfigLoader`-level methods (`get_amplitude`, `get_params`, `set_params`,
  `get_fcn`, `fit`, `get_params_error`, `cal_fitfractions`,
  `plot_partial_wave`, `generate_phsp`, …).  Returns are plain Python/NumPy
  objects where TFPWA returns TensorFlow tensors.
* **C3 — numbers.**  For a reference configuration the NLL, the gradient and
  a short fit agree with TFPWA within the numerical floor of the two engines.

Nothing is "close but different": a convention that cannot be matched exactly
is listed in §6 and fails loudly when used.

## 3. The configuration dialect

The TFPWA schema is the base; tabpwa keys are additions at the same level.

### 3.1 Top level

`data`, `decay`, `particle`, `constrains`, `plot` — the TFPWA sections.  Tabpwa
extensions (`plugin`, path maps, …) live beside them without changing the
meaning of the TFPWA keys.

A TFPWA config needs no amplitude-model selector: the single construction path
is the TFPWA helicity amplitude, registered under the name `pwa` (the name the
backend registry resolves by, so `backends_for_model(model.name)` keeps
working).  `pwa_gen` stops being a user-visible amplitude model — it is the
internal flat-kernel strategy of the basis-style lineshapes; `amp_model:`
remains only as an explicit selector for a genuinely different construction.

### 3.2 `particle`

* Common keys with TFPWA defaults: `J` (0), `P` (-1), `C`, `mass`, `width`,
  `spins` (`[-J … J]`), `display`, `disable`.
* Aliases accepted exactly as TFPWA does: `m0 → mass`, `g0 → width`,
  `Par → P`, `bw → model`.
* Section directives: `$top`, `$finals`, `$include` (merge another YAML file's
  particle section), particle aliases as a list (`X1: [X1a, X1b]`).
* Default particle model: `model` omitted or `"default"` is the running-width
  Breit–Wigner (`"BWR"`): `1/(m0² − m² − i·m0·Γ(m))` with the Blatt–Weisskopf
  barrier at `d = 3.0` and `L` (the model's `bw_l`) defaulting to the lowest
  partial wave of the particle's own decay.  A particle with no `width` has
  amplitude 1.  `running_width: false` selects the constant-width `BW`.
  `bw_l: <int>` fixes `L`.
* Particle-model options are passed through: TFPWA's own keys (`mass_list`,
  `width_list`, `interp_N`, `min_m`, `max_m`, `with_bound`, `file`, `points`,
  `bw_l`, `running_width`, …) and tabpwa extensions where a tabpwa lineshape
  has no TFPWA counterpart (`knots`, `L`, …).
* Fit policy: masses and widths are fixed unless declared with `float`
  (`m`, `g`, `mg`; or a list of attribute names), and per-parameter options
  follow TFPWA (`mass_min/mass_max`, `width_min/width_max`, `gauss_constr`,
  `params` with `_free/_range/_sigma/_constr`).  Standalone
  `gauss_constr: {mass: σ, width: σ}` supplies its own sigmas;
  `m_sigma/g_sigma` take effect through the `mass_constr`/`width_constr`
  switch (or a `params` entry's `_constr`), as in TFPWA.  The `constrains:`
  section remains the place for global constraints.

### 3.3 `decay`

* A binary vertex is `core: [[d1, d2, {options}], …]` (or the single-list
  shorthand); options are passed to the decay model.
* Decay models default to `"default"` / `"gls-bf"` (the helicity-amplitude
  model with LS couplings); `"helicity_full"`, `"helicity_parity"`, `"gls-cpv"`
  and `"gls_reduce_h0"` name the other TFPWA models where supported.
* Common options: `p_break`, `has_barrier_factor` (false removes the whole
  `q^L·B'_L`), `has_bprime` (false keeps `q^L` only), `l_list`, `ls_list`,
  `aligned`, `allow_cc`.  Tabpwa's barrier selector (`barrier: bw | exp`,
  `d:`) is the extension form of the same choice; both spellings map to one
  barrier object.
* Per-particle `decay_params` / `production_params` pass options to the
  decays of / producing that resonance.

### 3.4 `data`

* Inputs: `dat_order`, `data`, `phsp`, `bg`, `inmc`, the per-prefix sidecars
  `<prefix>_weight` and `<prefix>_charge`; the background/efficiency value
  files `<prefix>_bg_value` and `<prefix>_eff_value` are recognised in `multi`
  mode with `data.model: cfit` (or a matching `extra_var` entry).  Multi-dataset
  groups follow TFPWA's `simple`/`multi` data modes.
* Frame/angle options `center_mass`, `r_boost`, `random_z` keep their TFPWA
  meaning on the input momenta (the angle construction is frame-covariant;
  an option that is a no-op must be documented as such, not silently
  dropped).
* `plot:` describes the histogram variables/labels/ranges for
  `plot_partial_wave`, as in TFPWA.

### 3.5 `constrains`

TFPWA keys at the same names: `fix_var`, `var_range`, `var_equal`,
`decay` (`fix_chain_idx`, `fix_chain_val`), `particle` (`equal`).  Tabpwa's
structural helpers (`prefix_same`, `cp_symmetry`, …) are additions.

### 3.6 Definitions that must not diverge

* **Polarisation** is a property of the production (top) particle:
  `polarization: vector` adds the polarisation vector (and its components) to
  the model exactly as TFPWA's `DecayGroup` does — not a separate amplitude
  model.
* **Flavour mixtures** are `MixConfig` / `MixLogLikehoodFCN` (mixture of
  amplitudes with shared and private variables), not a dedicated amplitude
  model.
* **Joint fits** over several datasets/configs are `MultiConfig` (one shared
  variable manager, optional shared chain total, `CombineFCN`), not a parallel
  `JointFitter`.
* **Parameter values** are named `Variable` objects with value, free/fixed
  state, bounds and optional Gaussian prior; a config key fixes or frees them
  by name.
* **Chain totals** are variables like TFPWA's, fixed per `constrains.decay`
  (chain 0 fixed by default) so the overall scale gauge is not a flat
  direction.

## 4. API surface

| TFPWA | Meaning kept |
|---|---|
| `ConfigLoader(file)` | loads one config; `get_amplitude()`, `get_all_data()`, `get_fcn()`, `get_params()/set_params()`, `fit()`, `get_params_error()`, `cal_fitfractions()`, `plot_partial_wave()`, `generate_phsp()`, `generate_toy()`, `save_params()` |
| `MultiConfig(file_names, total_same=…)` | several configs sharing a `VarsManager`, one combined NLL |
| `MixConfig([config, …], total_same=…, same_data=…, no_scale=…)` | mixed-amplitude model (flavour tags); a `MultiConfig` subclass wrapping `MixAmplitude` |
| `get_particle(name, **kwargs)` / `Particle` | particle registry + lineshape; `get_decay`, `Decay`, `DecayGroup` |
| `Model`; `FCN`, `CombineFCN`, `MixLogLikehoodFCN` | likelihood objects: `Model.nll(data, mcdata)`; the FCN family has `get_nll`/`__call__`, `nll_grad`/`get_nll_grad`, `get_params`; `MixLogLikehoodFCN` is a `CombineFCN` subclass chosen by `data.using_mix_likelihood` |
| `Variable`, `VarsManager` | named value/free/bound/prior state |
| `config.get_amplitude()(data)` | amplitude evaluation on prepared data |

tabpwa's own spelling (`polarised_pwa`, `flavour_tag_mix`, `p4_directly`,
`JointFitter`/`SameTopoJointFitter`, the `pwa_gen`/`pwa_basis` amplitude-model
selectors, `Config`/`RawConfig`) is migrated onto the rows above and then
retired (§7).

## 5. Where the engine sits

The compatibility layer constructs the same objects the current engine already
consumes:

```
config.yml ── ConfigLoader / MultiConfig / MixConfig
               │  particle & decay models, variables, constraints
               ▼
          amplitude model (one construction path)
               │  kernel config: waves, tables, ck/m0/g0 scalar layout
               ▼
          tabpwa compute core  (kernels, transforms/Jacobians, Fitter core)
```

`pwa_gen`'s flat basis kernel becomes an implementation detail of the
basis-style lineshapes (`kmatrix_n`, `spline_c_idx`, `ck_matrix_*`, …), not a
user-facing separate amplitude model.  Kernel and transform code is untouched
by this design (kernel policy).

## 6. Explicit deviations and limits

* **No TensorFlow.**  Evaluation is NumPy/CUDA/ONNX through tabpwa's kernels;
  gradients come from the analytic transform/Jacobian engine, not
  `tf.GradientTape`.
* **`Variable` is not a TF variable.**  It carries the same value/fix/bound
  semantics; `tf.function` and TF-graph options (`use_tf_function`,
  `cached_amp`/`cached_int` as TF graphs, `save_tensorflow_model`) are
  accepted as no-op/refused with a message, not silently reinterpreted.
* **`model: {expr: …, where: …}`** sympy-expression lineshapes: mapped onto
  tabpwa's transform registry where the operation is linear in a registered
  model, otherwise refused by name.
* **Three-body vertices** (`AngSam3` / 3-out default decay) are refused with a
  message until a decay model implements them.
* **Data file formats**: the same array content is accepted in tabpwa's
  formats; a TFPWA text file is converted on read or refused naming the
  expected layout.
* Every unimplemented TFPWA key fails loudly or warns once — never ignored.

## 7. Migration and removal

1. **Front layer first.**  Build `ConfigLoader`/`MultiConfig`/`MixConfig`, the
   one amplitude construction, the polarisation option, the `data`/`plot`
   handling and the `Variable` layer on the current engine.
2. **Equivalence gates.**  For each reference configuration (including the
   TFPWA comparison configs) the canonical construction must match the
   explicit tabpwa form in kernel config, amplitude, NLL and gradient; the API
   names are pinned by a snapshot test; unknown keys are tested to warn.
3. **Migrate shipped configs and tutorials** to the one dialect; old names
   (`polarised_pwa`, `flavour_tag_mix`, `p4_directly`, `JointFitter`,
   `SameTopoJointFitter`, the `amp_model: pwa_gen` / `amp_model: pwa_basis`
   selector values — the `amp_model:` key itself stays, per §3.1 —
   `Config`/`RawConfig`) emit a deprecation pointing at the new spelling.
4. **Delete** the retired modules and alias entry points once nothing in the
   tree or tests references them, and record the deletion in the changelog.
   The kernel family and the transform engine are not part of the deletion.

## 8. Open questions

* Package name for the compatibility façade: keep everything under `tabpwa`,
  or also publish a `tf_pwa`-named shim that re-exports it.
* Whether the sympy `expr` particle model is worth a transform-backed
  implementation or stays refused.
* Whether to mirror TFPWA's two-level mixture structure (`MixConfig` as a
  `MultiConfig` subclass wrapping `MixAmplitude`, with `MixLogLikehoodFCN` a
  `CombineFCN` subclass chosen by `data.using_mix_likelihood`) or implement
  mixtures more simply behind the same names.
