# Decay models and the helicity-coupling basis (design)

**Status: implemented (v1) with the deviations recorded below.**  What is in
the tree, with its files, behaviour, limits and gates, is
`docs/guides/decay_model.md`.  The DEVIATIONS are explicit: the coupling surface is
frozen (`BuildKernelParams` unchanged), so the transport of the gradient at
`g = 0` is a convention (§3.2.1); the constraint plugins stay unchanged, so a
`ck_redundancy` fix on a produced `g_ls` has no effect (§4); and CP blocks are
refused rather than served (§3.3).  Those sections remain the TARGET design;
the open items are the `Hbar` producer, the full constraint re-expression and
the optional inverse.

## 1. Why

Two things are asked of a **decay vertex** that currently live in three
different places:

1. *Which partial waves exist* — `Decay.get_ls_list()` hard-codes the parity
   filter, `p_break`, and (now) `ls_selector`.
2. *How the couplings are parameterized* — the fitted parameters are the LS
   couplings `g_ls`, created by `get_ls_names()` and consumed by `CKProduct`.
   A physically equivalent basis is the **CG-space helicity couplings**
   `H_{λ1,λ2} = Σ_ls M_{ls,λ1λ2}·g_ls`, a linear re-basing of the same
   couplings (the amplitude forms `Σ g_ls·F_l(q)·D^J(φ,θ)·M`, so `H` carries
   the CG sum only — not the barrier, not the Wigner D).
3. *How the vertex amplitude is built* — `AmplitudeModel._wave_angle_terms`
   turns an `(l, s)` pair into monomials; a decay model that is not the plain
   helicity one (a covariant-term model, a different angular basis) has no
   place to live.

A **decay model** is to a `Decay` what a **particle model** is to a
`Particle`: a registered class that owns the decay's behaviour, selected in the
config, while the `Decay` object stays a value (core, daughters, tree
position).  It is the natural home for the LS basis, the LS selector and the
helicity-coupling transform.

## 2. The interface

```python
class DecayModel:
    name = "ls"

    def __init__(self, decay): ...                 # the Decay object (a value)

    # -- the basis ------------------------------------------------------
    def get_ls_list(self) -> list[tuple[int, Fraction]]: ...
    def get_ls_names(self) -> list[str]: ...        # the coupling base names

    # -- the barrier: DELEGATE to the separate barrier model ------------
    def barrier(self, L) -> BarrierFactor:
        """The form factor for this wave's orbital L (from ``register_barrier``)."""

    # -- the coupling parameterization (optional, MODEL-AGNOSTIC) ------
    def make_coupling_transform(self):
        """None, or a Transform mapping this decay's H slots -> its g_ls slots.

        The generic model leaves the barrier OUT of the map (it is applied per
        event by the kernel); a model may include a REFERENCE value
        ``F_l(q0_ref)`` here, but a q-dependent map is not a parameter
        transform (parameters are constant per fit).
        """

    # -- save/load (the transform's to_dict is the dedup key, §4) ------
    def to_dict(self) / from_dict(cls, ...)
```

It is a **third parallel interface**, not a widening of `BasisModel`:
`BasisModel` describes a resonance's denominator, `DecayModel` describes a
vertex.  Following the class policy, the *default* implementation carries the
present behaviour and subclasses override only what they need.

`register_decay_model(name)` / `build_decay_model(decay, model=None)`
mirror `register_model` / `build_particle`; the decay entry selects it with the
same `model:` key the particle entry uses:

```yaml
decay:
  B: [R1, R2, {model: ls, ls_selector: qr, coupling: helicity}]
```

The default is `ls` — it names the WAVE ENUMERATION (LS partial waves), not a
coupling basis — and its `get_ls_list` is today's function verbatim (parity /
`p_break` / `ls_selector`), so every existing config is unchanged.

Variants are RESOLVED, never branched on: the LS selector is a registered name
(`register_ls_selector` / `apply_ls_selector`, `qr` today), the coupling basis
is a registered name (`coupling: <name>`), and the barrier is a registered form
(`barrier: <name>`).  A new variant is a registration; the model calls each
hook unconditionally and names none of them.  The only conditions in the model
are its PHYSICS (the parity filter) and the construction-time refusals.

## 2.1 The coupling count standard

There is ONE coupling SURFACE: the **ck map** (`get_ck_map()`), which is also
`kernel_config["ck_map"]` and the names `PWAKernelParams.param_names()` turns
into fitted slots.  How it is generated is the model's business:

* **plain `pwa`**: `get_ls_list()` IS the standard.  `get_ls_names()` names one
  slot per LS combination, `DecayChain.get_gls_combination()` multiplies them
  over the chain's decays, `DecayGroup.get_partial_waves_params()` sums the
  chains, and `get_ck_map()` applies the identical/CP block expansion.  The
  SLOT count is `n_blocks · Σ_chains Π_decays len(get_ls_list())`.
* **basis models (`pwa_gen`)**: `get_ls_list()` is the **geometry wave**
  standard, and each geometry wave expands into the basis model's free
  numerator rows (`wave_expansion`: `N` for `kmatrix_n`, `n_cheb+1` for
  `ExpCheb`, one per free knot for `spline_c_idx`).  The slot count is
  `n_blocks · Σ_geom count(geom)`, not `len(LS)`.

Two qualifications the word "standard" must carry:

* the ck map is **slots, not distinct couplings**: every chain contributes one
  complex **chain total** (`…_total_0`, from `get_gls_combination`'s leading
  element) that does NOT come from `get_ls_list()`, and identical/CP blocks
  REPEAT names (`config_angle`: 448 slots, 138 distinct);
* for a basis model the per-wave multiplicity belongs to the basis model, not
  to `get_ls_list()`; forcing `len(LS)` there would delete its couplings.

So a transform's `output_names` are the **ck-map names it replaces**:
* the geometry `g_ls` slots on **both** paths (the basis transform composes
  with it, producing the basis weights from those same `g_ls`), and
* the `H` transform below replaces exactly those geometry `g_ls` slots.

## 2.2 Barrier factors

The barrier is a **per-event, per-LS** factor `F_l(q) = q^l · B'_l(q, q0_ref, d)`
(the `bw` default; `exp` has no `q^l`), normalised at `q0_ref = 1 GeV`, so it
does not belong to the constant `H ↔ g` map:

* **it stays in the amplitude/kernel.**  The per-wave amplitude is
  `g_ls · F_l(q) · angular_ls`; the kernel reads `F_l` from `fl_table` by
  `fl_type`/`fl_q_index` and applies it per event.  The `H` transform only
  reparameterizes `g_ls`, so the `H` parameters are the **barrier-free CG
  couplings** — not the on-shell helicity amplitudes.  (Absorbing the barrier
  at a reference momentum, `g = diag(1/F_l(q0_ref))·A⁻¹·H`, is a convention a
  decay model may choose, not part of the generic model; the default keeps
  today's `g_ls` meaning.)
* **the FORM is a SEPARATE model family, DELEGATED to by the decay model.**  A
  barrier is already its own registered, pluggable component
  (`BarrierFactor` + `register_barrier`, `build_barrier(name, L=…, d=…)`) with
  its own parameters (`d`, `alpha`, …), its own `get_id` and its own table
  de-dup.  The decay model does **not** absorb that class; it *delegates* one
  per `L`: `DecayModel.barrier(L) -> BarrierFactor`, selected from the entry's
  `barrier:`/`d:` (the default reproduces `BaseModel._barrier`).  The
  delegation direction is one-way: the barrier model knows nothing about the
  decay or the couplings, and the decay model is free to USE the value it
  returns in its own transform (above).
  Note what the split does and does not buy: the TABLE DE-DUP is unaffected
  either way (it is keyed by the instance's `get_id`, wherever the class lives,
  and the builder still collects unique forms).  What the split buys is an
  independent SELECTION AXIS — the same vertex behaviour with different form
  factors, and a new form without a new decay model — the same rule as
  `BasisModel` referencing particle models.
* **it follows the LS list.**  `L` is the wave's `l`, so a wave the
  `ls_selector` drops loses its `fl_order` ENTRY (the `fl_table` row survives
  if another wave shares the form); the `fl_forms` de-dup (`get_id` over
  type/`d`/`L`) is unchanged, and `BasisModel.default_L` follows the kept list.
* **the analogy to `BasisModel` is exact in the numerator only.**  A basis wave
  is `Σ_j w_j·N_j(m)`; the decay wave is `g_ls · angular_ls(Ω) · F_l(q)`.  The
  three axes are independent: the **decay model** owns the angular numerator,
  the LS enumeration and the COMPOSITION; the **barrier model** owns
  `F_l(q)`; the **coupling transform** owns `g_ls`/`H`.  (There is no decay
  denominator: the propagator belongs to the resonance the decay points at.)

## 3. The helicity-coupling transform (`H_{λ1,λ2}` instead of `g_ls`)

This is the reason the decay model is worth having: it is a **separate
transform per decay**, like the per-resonance transforms, and it belongs to the
decay model that defines the basis.

### 3.1 The map

The amplitude is `H = M · g`, with

```
M[(l,s),(λ1,λ2)] = sqrt((2l+1)/(2Ja+1))
                   · <J1 λ1; J2 -λ2 | s δ> · <l 0; s δ | Ja δ>,
δ = λ1 - λ2
```

(the same matrix `ls_selector_qr` builds, and the same one the amplitude's
`vertex_amplitude` uses — one implementation, `decay_tree.cg_matrix(decay,
ls_list)`, shared by the selector and the transform).

`M` is `n_hel × n_ls`.  Choose `r = rank(M)` independent ROWS (a QR of `Mᵀ`,
the first nonzero of each row of `R`, the same deterministic rule the selector
uses for columns).  Let `A` be that `r × n_ls` block:

* `len(ls_list) == r` — the LS basis is independent, which holds for full
  daughter helicities and is guaranteed by `ls_selector: qr` when it is not —
  then `A` is square and invertible;
* otherwise the map from `H` to `g` is not unique; the transform must REFUSE
  **at construction**, naming `ls_selector: qr`.  It never silently picks a
  pseudo-inverse.

So the fitted parameters are the `r` complex helicity couplings at the
independent helicity combinations, and

```
g = A^{-1} H        (forward)
dH = A^{-T} dg      (backward, in COMPLEX cotangent space — §3.2)
```

`A^{-1}` and `A^{-T}` are computed once in `__init__`.  This is a
**reparameterization** (same `r` parameters, same amplitude space), not a
truncation.

### 3.2 The transform, and the complex-cotangent requirement

```python
class DecayHelicityTransform(Transform):
    # input_names  = [f"{decay}_H_{λ1}_{λ2}{mag/phase}" ...]   (complex_tail)
    # output_names = [f"{decay}_g_ls_{i}{mag/phase}" ...]      (get_ls_names + tail)
    def forward(d):  H = polar(slots); g = A_inv @ H; write the g slots
    def backward(grad_out, d_in):
        w  = complex_cotangent(grad_out)    # 2·∂Q/∂g  — §3.2.1
        wH = A_T @ w
        -> (dQ/dr_H, dQ/dθ_H)              # complex_ops.reim_vjp
```

#### 3.2.1 The `(dQ/dr, dQ/dθ)` pair does not represent `g = 0`

`CKProduct.backprop_grad` returns `(dQ/dr, dQ/dθ)` for a complex slot
`z = r·e^{iθ}` and itself computes `dQ/dθ` from `z`, so **`dQ/dθ = 0` exactly
at `r = 0`** (the chart's own VJP, `complex_ops.reim_vjp`).  Recovering the
complex cotangent `w = 2·∂Q/∂z` from that pair is
`w = e^{-iθ}(dQ/dr − i·dQ/dθ/r)` — a division by `r`, i.e. 0/0 at `g = 0`;
the direction orthogonal to `e^{iθ}` is genuinely lost from the pair (the
inverse of the polar chart is *deliberately* not provided by
`complex_ops`).

**v1 decision (as built).**  `BuildKernelParams` stays a pure
`resolved → ck/m0/g0` mapping and `param/constraint.py` is FROZEN, so no
complex cotangent is exposed.  The transform reconstructs `w` from the pair and
sets the quotient to 0 at `r = 0` — a **minimal-norm / radial-projection
CONVENTION**, not the exact cotangent: the pair pins only the radial component
there, so a fit passing EXACTLY through an amplitude zero sees an approximate
gradient at that measure-zero point (every other point is exact).  This is the
documented v1 limit; a config that sits at `g = 0` is not a supported fit
point.

**The upgrade this design still wants (OPEN).**  Expose the complex cotangent
`w = 2·∂Q/∂z` per base name from `CKProduct` (finite at `r = 0`), have the
transform apply `A^{-T}` on `w`, and convert only on the **H** side with
`complex_ops.reim_vjp(gx=Re w_H, gy=−Im w_H, r_H, θ_H)` (the `−Im` is the
`dQ/dy = −2·Im(∂Q/∂z)` convention).  The polar chart is then used in ONE
direction only (value + H-side VJP), exactly as `complex_ops` states.  This
needs a change to `param/constraint.py`, which v1 forbids.

The chart is **signed** (`r ∈ U(−π, π)`; `(r, θ)` and `(−r, θ+π)` are the same
`z`), so `forward` writes a consistent representative (`r = |g|`, `θ = arg g`);
`backward` reconstructs from the SAME representative.

#### 3.2.2 What is untouched

`CKProduct`, the kernel, the norm and the likelihood keep consuming the `g_ls`
slots, now produced by the transform.  This is a **plain-decay** transform (one
complex parameter per LS wave); a basis model already has its own coupling
parameterization (`wave_expansion`), so an `H` transform composes with the
basis transform rather than replacing it.

### 3.3 CP

There is **no CP-conjugate `Decay` object**: a CP block re-uses the same tree
and the ck map rewrites the **chain's first decay's** `g_ls` names to
`g_lsbar` (`base_model.get_ck_map` / `amp_model.get_ck_map` do
`j[1].replace("g_ls", "g_lsbar")`; the inner decays' `g_ls` are SHARED between
the CP blocks).  So a per-decay H transform emits only the unbarred names and
the barred ones would have no producer.

The design therefore has the H transform for the affected decay emit **both
name sets** (`H` and `Hbar`, the same `A`, one H parameter per vertex) when the
ck map contains the barred rewrite; the alternative — refuse
`helicity_params` when `n_cp > 1` — is the fallback if that proves wrong.  The
§8 gate pins the barred names.

## 4. Integration points

* **`Decay`** is built from its kwargs in `build_decay_chains`
  (`Decay(core, outs, **j[2])`); the model is attached THERE, mirroring
  `Particle._model = build_particle(...)` (not in `Particle.__init__`), so
  directly constructed `Decay` objects in tests keep working.  The kwargs are
  set before the model is built.  `replace_chain` keeps `decay[2:]`, so a
  per-decay option survives resonance replacement.
* **`Decay.get_ls_list` / `get_ls_names`** delegate to `_model`; the amplitude
  path (`decay_chain_ls_sets`, `_wave_angle_terms`, `pwa_gen_config`) keeps
  reading those two methods, so it needs no change.  The cache lives on the
  MODEL (`LSDecayModel._ls_list_cache`), and `p_break`/`ls_selector` remain
  CONSTRUCTION-time options.
* **`AmplitudeModel.particle_transforms()`** appends
  `decay._model.make_coupling_transform()` for every decay in the tree.  Two
  deviations from the particle template are REQUIRED: the walk must include
  `decays[0]` (the top; `_particle_mw_transforms` skips it) and must de-dup by
  decay CONTENT, not by particle-model instance.  `PWAGen` overrides
  `particle_transforms()` outright, so it must call the same shared
  `decay_transforms()`; a copy of the base would silently drop the H
  transforms on every `pwa_gen` config.
* **`Fitter`** only registers the list (no decay-specific knowledge), as it does
  for the mass/width transforms.
* **The default constraints must follow (OPEN).**  `ck_redundancy` fixes
  `g_ls` slots and `cp_symmetry` same/scales `g_ls`/`g_lsbar`; the pipeline
  applies fixed/same/scale BEFORE the custom transforms, so with a coupling
  basis on those writes would be silently overwritten.  The handlers must be
  re-expressed on the H slots (the gauge is an overall complex scale of the H
  vector; the CP pairs are H/Hbar), or the option must refuse to combine with
  them.  **v1 deviates deliberately:** the plugins are UNCHANGED (name-fixing
  policies do not inspect produced names), so a `g_ls` that `ck_redundancy`
  fixes is produced by the transform and the fix has NO effect — the gauge must
  be pinned on an `H` slot instead.  §8 keeps `fixed_slots ∩ produced == ∅` as
  the OPEN gate.
* **`to_dict`/`from_dict` and the dedup key.**  `ConstraintManager._transform_sig`
  uses `tr.to_dict()` as the dedup key, and one vertex appears as N distinct
  `Decay` objects (8 top decays in `config_pwa`).  The decay model's
  `to_dict` must contain the class + options + the decay identity (`A` is
  derived), the transform's `to_dict` must be canonical, and the H names must be
  keyed on `str(decay)` so the N copies share ONE H parameter across chains.
  The MODEL is persisted in the config; `save_params` stores values, not models.
* **Ducks**: `_duck_chain_from_struct` objects are `SimpleNamespace`s with no
  `_model`; they are never asked for an LS list today, so nothing breaks — but
  say it (a `get_ls_list` on a duck would AttributeError).

## 5. Feasibility (can a decay have a model like a particle?)

**Yes, with the following scope.**  The pieces that make it cheap:

* `Decay` is already constructed from a kwargs dict (`Decay(core, outs,
  **j[2])`), so `model:`/`helicity_params:` need no grammar change.
* Every consumer already reads `get_ls_list()`/`get_ls_names()`, so moving
  their *implementation* behind `_model` is invisible to the amplitude,
  the kernel config and the backends.
* The transform layer already has per-object transforms with names, forward,
  backward, save/load; the mass/width transform is the template.
* `Decay` objects are per chain (built after `replace_chain`), so no sharing.

The pieces that are **not** in this design (v2, and they are why it is a design
first):

* the per-vertex *amplitude formula* is still the amplitude model's
  (`_wave_angle_terms` / `amplitude_monomials`).  A decay model that changes the
  angular basis (a covariant-term model, a different spin algebra) needs a hook
  there, and that is a larger change than moving the LS enumeration.
* a decay model is not a particle model: it does not own a running width, a
  mass, or a denominator basis.  The two registries stay separate.
* the pre-existing `nv == 1` limitation (`_reduce_layout(mono, 1, …)` raises
  `IndexError`, so a 2-body TOP cannot build a kernel config) is orthogonal:
  an H transform for such a decay cannot be exercised in a fit until that is
  fixed separately.

## 6. Compatibility and defaults

* The default `ls` model reproduces today's `get_ls_list` and
  `get_ls_names` **bit for bit** (the code moves, it does not change), so every
  existing config, kernel config, constraint file and saved fit is unchanged.
* `ls_selector` keeps its current spelling and default; it becomes an option of
  the default model, not a new mechanism.  The `get_ls_list` cache moves with
  the delegation; `p_break`/`ls_selector` are construction-time options.
* `helicity_params` (the H basis) is **opt-in per decay**; its transform
  requires `len(ls) == rank` and refuses at construction otherwise.  Making it
  the default would rename every fit's coupling surface (constraint files,
  `--init`, saved results), so it is a config decision.
* The `g_ls` slots keep their names and order; the H slots are new names, so a
  constraint file written for `g_ls` keeps working when the option is off.
  With the option ON the default gauge/CP constraints would have to be
  re-expressed on the H slots (§4).  **v1 does not do this** (the plugins are
  frozen): a `g_ls` fixed by `ck_redundancy` is produced by the transform, so
  the fix has no effect and the gauge must be pinned on an `H` slot.  The
  re-expression stays the target (§4, §8 OPEN).

## 7. Open questions

1. The `g = 0` chart: is the complex-cotangent extension of `CKProduct`
   (§3.2.1) the accepted route, or should `helicity_params` simply refuse a
   fit that reaches `g = 0`?  (The extension is small and finite everywhere;
   refusing is a fit-time surprise.)
2. `ck_redundancy`/`cp_symmetry` under `helicity_params`: re-express on the H
   slots, or refuse the combination?  (Re-expressing is the useful answer; it
   needs the H vector's gauge/CP semantics in the plugin.)
3. CP: emit H and Hbar from one transform (preferred), or refuse
   `helicity_params` when `n_cp > 1` (fallback)?
4. Is `helicity_params` per decay, per model, or never default?  This design
   assumes per decay.
5. Do we want an `inverse` (g -> H) so an existing `g_ls` fit can be re-expressed
   in H?  The map is invertible when `A` is square; a convenience, not a need.

## 8. Gates

**Met in v1** (`tests/test_decay_model.py`, `tests/test_ls_selector.py`):

* default: every fixture's `get_ls_list`, `ck_map`, NLL and gradients are
  bit-identical to the pre-change tree;
* a declared coupling basis: the free names are the H slots (no `g_ls` on the
  surface), and `get_nll` equals the `g_ls` model at the mapped point — the
  WHOLE `get_nll`, on the same data and phase space — where the point is built
  INDEPENDENTLY of the transform, `g = solve(cg_matrix(d, ls)[rows], H)`;
* `A` is the SELECTED ROWS of that `cg_matrix` and `A · A_inv = I` (a
  self-consistent but wrong map, e.g. `A_inv = A`, passes a VJP check yet fails
  these);
* the transform's VJP against finite differences on a 1×1 AND a 4×4 `A`
  (rows selected from 5 helicity rows), at a generic `r`;
* `len(ls) != rank` is refused **at construction**, naming `ls_selector: qr`;
* `helicity_rows` / `cg_matrix` equal this suite's independent oracle;
* a CP config with a declared coupling basis is refused (naming `g_lsbar`);
* `pwa_gen` builds the coupling transform too (the `PWAGen.particle_transforms`
  override includes the shared `decay_transforms()`);
* the registries: an unknown name fails with the registered list, and a
  non-`DecayModel` class is refused at registration.

**Open (a v1 deviation is recorded above for each):**

* the exact `g = 0` cotangent (the complex-cotangent route, §3.2.1) — v1 uses
  the radial projection, and the gate is that the pair's phase is IGNORED there;
* `fixed_slots ∩ produced == ∅` under `ck_redundancy` — v1 leaves the plugins
  unchanged, so the fix is a documented no-op (pin an `H` slot);
* a CP config's `Hbar` names (the §3.3 rewrite) — v1 refuses instead (broader
  than §3.3 needs: ANY ck-map `g_lsbar`, not only the chain's first decay);
* save/load round-trips the decay MODEL: v1 has `to_dict` as the dedup key and
  stores the model in the config, but no `from_dict` reconstruction.
