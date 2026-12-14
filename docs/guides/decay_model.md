# Decay models and the `H` coupling basis — implementation (v1)

What the tree does, after `docs/design/decay_model_design.md`.  v1 covers the registry,
the delegation and the `H` basis on the `pwa` and `pwa_gen` paths; CP-block
coupling pairs and the full constraint re-expression remain the open pieces of
the design (§3.3, §7) and are REFUSED by name where they would otherwise be
silent.

## Files

* `tabpwa/decay_tree.py`
  * `DecayModel`, `LSDecayModel` (the default, `ls`), `ALL_DECAY_MODELS`,
    `register_decay_model`, `build_decay_model`.
    `Decay.get_model()` builds it lazily for a directly constructed `Decay` and
    `build_decay_chains` attaches it EAGERLY (`model:`/`coupling:` fail at
    build, not at fit).
  * `ALL_COUPLING_BASES` / `register_coupling_basis` / `build_coupling_transform`
    — the coupling-basis registry.  The base `DecayModel.make_coupling_transform`
    asks the DECAY which basis it declares (`coupling: <name>`; the historical
    alias `helicity_params: true` = `coupling: helicity`, via
    `coupling_basis_of`), so no decay model — the default included — chooses a
    basis; an unknown name raises with the registered list.
  * `ALL_LS_SELECTORS` / `register_ls_selector` / `apply_ls_selector` — the
    selector registry; `LSDecayModel` applies the DECLARED one (`qr` is the
    only registration) and carries no selector branch.
  * `Particle.external_spins` — the leaf rule (a `spins` declaration applies
    only to a final-state particle; the particle owns `_decays`), so
    `helicity_rows` reads a property instead of testing internals.
  * `helicity_rows(decay)` and `cg_matrix(decay, ls_list)` — the LS → helicity
    matrix `M[(l,s),(λ1,λ2)] = sqrt((2l+1)/(2Ja+1))·⟨J1λ1;J2−λ2|sδ⟩·⟨l0;sδ|Jaδ⟩`,
    one implementation shared by `ls_selector_qr` and the transform.
  * `DecayHelicityTransform` — the per-decay `H → g_ls` transform
    (`g = A⁻¹H` on `rank` independent rows; `A⁻ᵀ` backward; `to_dict` is the
    de-dup key).  It requires `len(ls) == rank` and refuses otherwise, naming
    `ls_selector: qr`.
  * `Decay.get_ls_list`/`get_ls_names` delegate to the model; the cache lives
    on the model.  `gls_cpv_aabar` is a legacy alias of `ls` (the shipped
    4pi configs carry it).
* `tabpwa/bw_form_factor.py` — `decay_barrier(decay, L)` (the entry's
  `barrier:`/`d:` + the build defaults); `BaseModel._barrier` and
  `DecayModel.barrier` both delegate to it, so the vertex and the builder share
  one rule and one `fl_table` row.
* `tabpwa/amp_model.py` — `AmplitudeModel.decay_transforms()` (walks ALL decays,
  including `decays[0]`), included by BOTH `particle_transforms()` overrides
  (`pwa` and `pwa_gen`).  It collects whatever the decay models return and
  knows no basis; it REFUSES any per-decay coupling transform when the ck map
  carries `g_lsbar` (a CP block has no producer in v1).
* `BuildKernelParams` is UNCHANGED: a pure `resolved -> ck/m0/g0` mapping.  The
  H transform's backward inverts the g polar chart itself
  (`w = e^{-iθ}(dQ/dr - i·dQ/dθ/r)`); at exactly `g = 0` `dQ/dθ ≡ 0`, so the
  pair pins only the radial component and the quotient is set to 0 — a
  minimal-norm / radial-projection CONVENTION (the orthogonal part is not
  recoverable from the pair; the exact cotangent would need the constraint-side
  one `CKProduct` would expose, design §3.2.1, open).
* `tabpwa/constrain_plugins.py` — UNCHANGED: `ck_redundancy` and `cp_symmetry`
  are name-fixing policies and do not inspect transform outputs.  With the `H`
  basis a `g_ls` that `ck_redundancy` fixes is PRODUCED by the transform, so
  that fix has no effect: pin an `H` slot for the gauge instead (a v1 limit;
  the CP combination is refused upstream).

## Behaviour

* Default (`ls`): `get_ls_list`/`get_ls_names` are the historical ones —
  bit-identical (the code moved).
* `A: [B, C, {coupling: helicity, ls_selector: qr}]` (equivalently the legacy
  `helicity_params: true`): the decay's `g_ls` slots are produced by
  `DecayHelicityTransform`; the fitted parameters are
  `{decay}_H_{λ1}_{λ2}{r/i}` at the independent helicity combinations.  The
  kernel, `CKProduct`, the norm and the likelihood are untouched.
* `ls_selector` and `coupling` are independent entry options;
  `coupling: helicity` requires an independent LS basis, which the selector
  provides when the full one is redundant.
* CP blocks: refused (`decay_transforms` raises, naming `g_lsbar`).

## The coupling-basis hook

A basis is a `decay -> Transform` factory registered under a name
(`register_coupling_basis("helicity")(DecayHelicityTransform)`), and the DECAY
entry names it.  The interface hook is `make_coupling_transform()`; a decay
model that wants a different basis resolution overrides it, but the default
implementation is basis-agnostic and the `ls` MODEL has no override at
all — `coupling: helicity` is looked up by name like any other.  The registry
refuses an unknown name rather than silently fitting the plain `g_ls`.

## Limits (v1)

* CP: no `Hbar` producer, so a declared coupling basis is refused when the ck
  map has `g_lsbar` anywhere (broader than design §3.3, which only needs the
  chain's first decay).
* The gauge: the default `ck_redundancy` policy fixes `g_ls`, which with `H`
  is a produced name — its fix has no effect; pin an `H` slot instead (or let
  the chain total carry the overall scale).
* `g = 0`: the g slot pair loses the component orthogonal to `e^{iθ}` there
  (`dQ/dθ ≡ 0`); the backward sets that quotient to 0 (radial projection), so a
  fit exactly at that measure-zero point sees an approximate gradient.
* No `inverse` (g → H) on the transform (`_has_inverse = False`).
* The per-vertex angular FORMULA is still the amplitude model's
  (`_wave_angle_terms`); only the enumeration/couplings moved.
* The pre-existing `nv == 1` layout limitation still prevents a two-body TOP
  from building a kernel config (an H transform there cannot be exercised).

## Gates

`tests/test_decay_model.py`: the registry (default `ls`, a registered stub,
the legacy alias, an unknown name, a non-`DecayModel` class, no model choosing
a coupling basis), the delegation (`get_ls_list`/`get_ls_names`), the barrier
delegation, the coupling-basis resolution (a declared stub basis, the
`helicity_params` alias, an unknown name), the transform's `forward`/VJP
against finite differences on a 1×1 and a 4×4 `A` (whose rows and inverse are
pinned against `cg_matrix`), the `g = 0` radial convention (the phase is
IGNORED), the cross-model gate (`get_nll` of the H model equals the plain
`g_ls` model at `g = solve(cg_matrix[rows], H)`, built independently of the
transform), a config where a coupling basis swaps the fitted names (H present,
`g_ls` gone) and whose `get_nll` gradient matches finite differences in the
flat `x`, the square-map refusal, and the CP refusal.
`tests/test_ls_selector.py` pins `helicity_rows`/`cg_matrix` against its
independent oracle and the selector registry (a registered stub selector is
applied).  The default path's bit-identity is pinned by the existing
kernel-config/fit gates.
