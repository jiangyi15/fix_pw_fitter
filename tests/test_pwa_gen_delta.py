"""`model: delta` — a mass POINT in the sample AND in the amplitude.

A fixed-mass sample is the normalisation of a model that vanishes away from the
pin; a constant amplitude needs the full mass range.  `delta` states both halves
in one place, so they cannot be paired wrongly:

* the generator nests the node as `(mass_gen, [daughters])` and flattens every
  OTHER intermediate, so that mass column never moves while the others stay
  phase-space variables;
* the amplitude is the constant 1 (the factor is dropped from the flat config,
  exactly like `skip`), so the model is non-zero only where the sample lives.

Gates: the pin (spread ~1e-15), the free sibling mass, the dropped factor, the
`skip` twin staying flat, and the refusal of a delta without a mass.
"""
import numpy as np
import pytest

from tabpwa import Fitter
from tabpwa.particle_model.models_builtin import DeltaModel

CFG = "tests/config_pwa_gen_delta.yml"
PIN = 2.01026


def _fitter(cfg=CFG):
    f = Fitter(cfg)
    f.apply_constrains()
    return f


def test_the_sample_pins_the_delta_and_leaves_the_other_mass_free():
    f = _fitter()
    ev = f.generate_phsp(2000, seed=1)
    d = ev["mass"][:, -1]                     # the D* (D0 pi) column
    psi = ev["mass"][:, 0]                    # the flattened psi column
    assert np.abs(d - PIN).max() < 1e-12, np.abs(d - PIN).max()
    assert psi.std() > 0.05, psi.std()        # a real phase-space variable
    assert psi.min() >= 2.01026 + 1.86966 - 1e-9   # the D*+D- threshold


def test_the_delta_factor_is_dropped_from_the_kernel_config():
    """Constant 1 in the amplitude, like `skip`: no BW slot, no parameters."""
    f = _fitter()
    kc = f.kernel_config
    assert kc["num_table"].shape[1] == 1      # only the psi factor survives
    assert f.fwd_names() == ["k_psi_mass", "k_psi_width"]


def _P(fitter):
    params = fitter.build_params(fitter.initial_values(seed=1))[0]
    norm, _ = fitter._compute_norm_batched(params)
    return fitter.backend.compute(params, fitter._data_holder,
                                  norm=norm, return_p=True)[2]


def test_the_amplitude_ignores_the_pinned_mass_column_and_uses_the_free_one():
    """The delta factor is the constant 1, so P cannot move with its own mass.

    `isfinite(nll)` would pass a model that still had a propagator there; this
    distinguishes the two: shifting ONLY the pinned column leaves P
    bit-identical, while shifting the free psi column changes it.
    """
    f = _fitter()
    ev = f.generate_phsp(300, seed=2)
    f.set_phsp(ev)
    f.set_data(ev)
    P0 = _P(f)

    def P_shifted(col, dm):
        e = dict(ev)
        e["mass"] = np.array(ev["mass"], copy=True)
        e["mass"][:, col] += dm
        f.set_data(e)
        return _P(f)

    assert np.array_equal(P0, P_shifted(1, 0.05))     # the pinned D* column
    assert not np.allclose(P0, P_shifted(0, 0.05))    # the free psi column


def test_a_delta_inside_a_delta_pins_both_masses():
    """The walk recurses: a pinned node whose daughter is also pinned."""
    from tabpwa.config_loader import load_config
    dic = load_config(CFG)
    dic["particle"]["k_psi"]["model"] = "delta"      # keeps mass 4.191
    f = Fitter(dic)
    f.apply_constrains()
    m = f.generate_phsp(800, seed=5)["mass"]
    assert np.abs(m[:, 0] - 4.191).max() < 1e-12, np.abs(m[:, 0] - 4.191).max()
    assert np.abs(m[:, 1] - PIN).max() < 1e-12, np.abs(m[:, 1] - PIN).max()


def test_a_config_delta_without_a_mass_is_refused():
    """The refusal is at CONFIG build, not only in the direct constructor."""
    from tabpwa.config_loader import load_config
    dic = load_config(CFG)
    del dic["particle"]["k_dstar"]["mass"]
    with pytest.raises(ValueError, match="needs `mass`"):
        Fitter(dic).apply_constrains()


def test_chains_that_disagree_about_a_pin_are_refused():
    """One sample serves every chain: a delta in ONE replacement is refused.

    `k_dstar: [k_delta, k_bwr]` would give two chains of the same topology with
    different measures, so whichever came first would normalise the other over
    a sub-manifold.
    """
    from tabpwa.config_loader import load_config
    dic = load_config(CFG)
    dic["particle"]["k_dstar"] = {
        "J": 1, "P": -1, "mass": PIN, "model": "delta"}
    dic["particle"]["k_dstar_bw"] = {
        "J": 1, "P": -1, "mass": PIN, "width": 0.1, "model": "BWR"}
    dic["particle"]["Dstar"] = ["k_dstar", "k_dstar_bw"]
    f = Fitter(dic)
    f.apply_constrains()
    with pytest.raises(ValueError, match="pinned masses"):
        f.generate_phsp(50, seed=1)
    with pytest.raises(ValueError, match="pinned masses"):
        f.generate_toy(f.initial_values(seed=1), 20, seed=2)


def test_a_skip_twin_keeps_the_same_mass_free():
    """The pin is the MODEL's declaration, not the topology's."""
    from tabpwa.config_loader import load_config
    dic = load_config(CFG)
    dic["particle"]["k_dstar"] = {"J": 1, "P": -1, "mass": PIN,
                                  "model": "skip"}
    f = Fitter(dic)
    f.apply_constrains()
    d = f.generate_phsp(2000, seed=1)["mass"][:, -1]
    assert d.std() > 0.05, d.std()            # flat: the mass is integrated


def test_a_delta_without_a_mass_is_refused():
    with pytest.raises(ValueError, match="needs `mass`"):
        DeltaModel("k", J=1, P=-1)


def test_mass_gen_separates_the_pin_from_the_reference_mass():
    """`mass_gen` is the SAMPLE's pin; `mass` stays the model's q0 reference.

    Two numbers, two jobs: the generator must produce events at `mass_gen`,
    while the amplitude's conventions (q0, the running width, a parent's q0)
    are written against `mass`.  Default: equal.
    """
    from tabpwa.config_loader import load_config
    dic = load_config(CFG)
    dic["particle"]["k_dstar"]["mass_gen"] = 2.02
    f = Fitter(dic)
    f.apply_constrains()
    d = f.generate_phsp(500, seed=3)["mass"][:, -1]
    assert np.abs(d - 2.02).max() < 1e-12
    mdl = f.model.particle_model("k_dstar")   # the model name in the chain
    assert mdl.kwargs["mass"] == PIN          # the amplitude's reference
    assert mdl.pinned_mass == 2.02            # the generator's pin



TWO = "tests/config_pwa_gen_delta_2.yml"


def test_two_delta_daughters_of_one_resonance_pin_both_columns():
    """`B -> X K, X -> D*+ D*-` with BOTH D* delta: two pins at one level.

    X is a real factor, so it is the ONE kernel factor left (`n_res == 1`):
    the two delta factors are dropped, and each `D* -> D0 pi` mass column is
    exact while X's D*D* mass stays a phase-space variable.
    """
    f = Fitter(TWO)
    f.apply_constrains()
    kc = f.kernel_config
    assert kc["num_table"].shape[1] == 1        # only X survives the drop

    ev = f.generate_phsp(1500, seed=1)
    m = ev["mass"]
    assert m.shape[1] == 3                      # X, D*+, D*-
    assert m[:, 0].std() > 0.05, m[:, 0].std()  # X's mass is integrated
    for c in (1, 2):
        assert np.abs(m[:, c] - PIN).max() < 1e-12, (c, np.abs(m[:, c] - PIN).max())
    assert "k_x_mass" in f.fwd_names()


def test_a_delta_is_the_skip_amplitude_on_the_same_events():
    """`delta` changes the SAMPLE (the pin), not the AMPLITUDE.

    Replacing both deltas by `skip` must leave P bit-identical on the SAME
    events: both are the constant 1, and both are dropped from the flat
    config, so the kernel config is unchanged.  The difference is that
    `skip`'s sample would cover the whole D* mass range.
    """
    from tabpwa.config_loader import load_config

    f = Fitter(TWO)
    f.apply_constrains()
    ev = f.generate_phsp(400, seed=2)

    dic = load_config(TWO)
    for nm in ("k_dstarP", "k_dstarM"):
        dic["particle"][nm]["model"] = "skip"
    g = Fitter(dic)
    g.apply_constrains()

    for fitter in (f, g):
        fitter.set_phsp(ev)
        fitter.set_data(ev)
    P = []
    for fitter in (f, g):
        params = fitter.build_params(fitter.initial_values(seed=1))[0]
        norm, _ = fitter._compute_norm_batched(params)
        P.append(fitter.backend.compute(params, fitter._data_holder,
                                        norm=norm, return_p=True)[2])
    assert np.array_equal(P[0], P[1])
