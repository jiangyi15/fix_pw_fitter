"""The per-decay model registry and the `H_{λ1,λ2}` coupling basis.

A decay model is to a `Decay` what a particle model is to a `Particle`: a
registered class that owns the vertex's partial waves (and, optionally, the
coupling parameterization).  The default `ls` reproduces the historical
`Decay.get_ls_list`; `helicity_params` swaps the fitted `g_ls` for the CG-space
helicity couplings `H`.
"""
import numpy as np
import pytest

from tabpwa.decay_tree import (Decay, Particle, ALL_DECAY_MODELS,
                               DecayHelicityTransform, register_decay_model,
                               register_coupling_basis)


def _P(name, J, spins=None, **kw):
    d = {"J": J, "P": -1}
    d.update(kw)
    if spins is not None:
        d["spins"] = spins
    return Particle(name, **d)


def _decay(jb, jc, ja=0, spins_b=None, **kw):
    return Decay(_P("A", ja), [_P("B", jb, spins_b), _P("C", jc)], **kw)


# ── the registry ────────────────────────────────────────────────────

@register_decay_model("test_one")
class _OneWave(ALL_DECAY_MODELS["ls"]):
    """A probe model: one wave, so the delegation is visible."""

    def get_ls_list(self):
        return [(0, 0)]


def test_the_default_model_is_the_ls_enumeration():
    d = _decay(1, 1, ja=1)
    assert type(d.get_model()).__name__ == "LSDecayModel"
    assert d.get_ls_list() == [(1, 0), (1, 1), (1, 2), (3, 2)]
    assert d.get_ls_names() == ["A->B.C_g_ls_0", "A->B.C_g_ls_1",
                                "A->B.C_g_ls_2", "A->B.C_g_ls_3"]


def test_a_registered_model_owns_the_basis():
    d = _decay(1, 1, ja=1, model="test_one")
    assert d.get_ls_list() == [(0, 0)]
    assert d.get_ls_names() == ["A->B.C_g_ls_0"]


def test_the_legacy_annotation_is_accepted():
    d = _decay(1, 1, ja=1, model="gls_cpv_aabar")
    assert d.get_ls_list() == [(1, 0), (1, 1), (1, 2), (3, 2)]


def test_an_unknown_model_fails_with_the_registered_list():
    d = _decay(1, 1, ja=1, model="nope")
    with pytest.raises(ValueError, match="registered"):
        d.get_ls_list()


def test_a_non_decay_model_is_refused():
    with pytest.raises(TypeError, match="DecayModel"):
        @register_decay_model("test_bad")
        class _Bad:
            pass


def test_the_barrier_is_delegated():
    d = _decay(1, 1, barrier="exp", d=1.5)
    b = d.get_model().barrier(2)
    assert b.L == 2 and b.d == 1.5
    assert type(b).__name__ == "ExpBarrier" or b.name == "exp"


# ── the H basis ─────────────────────────────────────────────────────

def _photon(hp=False):
    kw = {"ls_selector": "qr"}
    if hp:
        kw["helicity_params"] = True
    return _decay(1, 2, spins_b=[-1, 1], **kw)


def test_the_h_transform_needs_a_square_map():
    d = _decay(1, 2, spins_b=[-1, 1], helicity_params=True)   # no selector
    with pytest.raises(ValueError, match="ls_selector: qr"):
        DecayHelicityTransform(d)


def _fd_error(tr, seed=0):
    """Max |backward - central FD| over the H slots at a random point."""
    rng = np.random.RandomState(seed)
    d_in = {n: rng.uniform(-1, 1) for n in tr.input_names}
    w = {n: complex(rng.randn(), rng.randn()) for n in tr.ls_names}

    def Q(x):
        dd = dict(d_in)
        dd.update({k: x[i] for i, k in enumerate(tr.input_names)})
        g = tr.forward(dd)
        return sum(np.real(w[n] * (g[n + "r"] * np.exp(1j * g[n + "i"])))
                   for n in tr.ls_names)

    # the transform receives the g SLOT cotangents (polar), not w itself
    g = tr.forward(d_in)
    grad_out = {}
    for n in tr.ls_names:
        r, th = g[n + "r"], g[n + "i"]
        grad_out[n + "r"] = float(np.real(w[n] * np.exp(1j * th)))
        grad_out[n + "i"] = float(np.real(w[n] * 1j * r * np.exp(1j * th)))

    x0 = np.array([d_in[k] for k in tr.input_names])
    grad = tr.backward(grad_out, d_in=d_in)
    h = 1e-6
    worst = 0.0
    for i, k in enumerate(tr.input_names):
        xp, xm = x0.copy(), x0.copy()
        xp[i] += h
        xm[i] -= h
        worst = max(worst, abs((Q(xp) - Q(xm)) / (2 * h) - grad[k]))
    return worst


def test_the_h_transform_forward_and_vjp():
    tr = DecayHelicityTransform(_photon(True))
    assert tr.output_names == ["A->B.C_g_ls_0r", "A->B.C_g_ls_0i"]
    assert len(tr.input_names) == 2
    assert _fd_error(tr) < 1e-8


def test_the_h_transform_on_a_non_trivial_matrix():
    """Four LS waves against FIVE helicity rows: the row selection and a real
    4x4 A / A^-1 are exercised (a 1x1 map proves none of them)."""
    from tabpwa.decay_tree import cg_matrix

    d = _decay(2, 1, ja=1, ls_selector="qr", helicity_params=True)
    tr = DecayHelicityTransform(d)
    assert tr.A.shape == (4, 4)
    assert len(tr.rows) == 4 and len(tr.hel) == 4
    assert not np.allclose(tr.A, np.eye(4))
    # A is the SELECTED ROWS of the matrix `cg_matrix` (pinned against the
    # amplitude in tests/test_ls_selector.py), so this catches a wrong row set
    m = cg_matrix(d, d.get_ls_list())
    assert np.array_equal(tr.A, m[tr.rows])
    # ... and A_inv really is its inverse (a self-consistent wrong map, e.g.
    # A_inv = A, would pass the FD check but not this)
    assert np.allclose(tr.A @ tr.A_inv, np.eye(4), atol=1e-12)
    assert _fd_error(tr, seed=3) < 1e-7


def test_the_h_basis_reproduces_the_plain_model_at_the_mapped_point():
    """The design's key gate: at ``g = A^-1 H`` the H model and the plain
    ``g_ls`` model are the SAME likelihood (on the same data and phase space)."""
    from tabpwa import Fitter

    def cfg(coupling):
        opts = {"ls_selector": "qr"}
        if coupling:
            opts["coupling"] = "helicity"
        # R -> B E must be the 4x4 (5 helicity rows) shape: a 1x1 map is only
        # an overall scale, and the likelihood is scale-invariant, so it could
        # not detect a wrong A_inv
        return {"amp_model": "pwa", "data": {"dat_order": ["B", "E", "C"]},
                "decay": {"A": ["R", "C"], "R": ["B", "E", opts]},
                "particle": {"$top": "A", "$finals": ["B", "E", "C"],
                             "A": {"J": 1, "P": -1, "mass": 5.0},
                             "R": {"J": 1, "P": -1, "mass": 1.6,
                                   "width": 0.1, "model": "BWR"},
                             "C": {"J": 0, "P": -1, "mass": 0.5},
                             "B": {"J": 2, "P": -1, "mass": 0.3},
                             "E": {"J": 1, "P": -1, "mass": 1.2}}}

    fh = Fitter(cfg(True), backend="numpy_pwa", autoload=False)
    fg = Fitter(cfg(False), backend="numpy_pwa", autoload=False)
    rs = np.random.RandomState(0)
    mom = rs.uniform(-1, 1, size=(30, 3, 4))
    mom[:, :, 0] = np.sum(np.abs(mom[:, :, 1:]), axis=-1) + 0.4
    rows = fh.preprocessor({"momenta": mom})
    for f in (fh, fg):
        f.set_data(rows)
        f.set_phsp(rows)

    xh = fh.initial_values(seed=1)
    _, resolved = fh.build_params(xh)
    tr = fh.model.decay_transforms()[0]
    # INDEPENDENT of `tr.forward`: H -> g through the pinned cg_matrix, so a
    # wrong A_inv in the transform cannot make both sides agree
    from tabpwa.decay_tree import cg_matrix
    m = cg_matrix(tr.decay, tr.decay.get_ls_list())
    H = np.array([resolved[n + "r"] * np.exp(1j * resolved[n + "i"])
                  for n in tr.h_names])
    g = np.linalg.solve(m[tr.rows], H)
    gvals = {}
    for n, z in zip(tr.ls_names, g):
        gvals[n + "r"] = float(np.abs(z))
        gvals[n + "i"] = float(np.angle(z))
    names_h = list(fh.cm.var_registry.flat_names)
    names_g = list(fg.cm.var_registry.flat_names)
    vh = dict(zip(names_h, xh))
    assert set(names_g) == (set(names_h) - set(tr.input_names)) | set(tr.output_names)
    xg = np.array([vh[n] if n in vh else gvals[n] for n in names_g])

    nll_h, _ = fh.get_nll(xh)
    nll_g, _ = fg.get_nll(xg)
    assert abs(nll_g - nll_h) < 1e-10 * max(1.0, abs(nll_h))


def test_helicity_params_swaps_the_fitted_couplings():
    from tabpwa import Fitter

    def cfg(hp):
        entry = ["B", "E"]
        if hp:
            entry.append({"helicity_params": True, "ls_selector": "qr"})
        return {"amp_model": "pwa", "data": {"dat_order": ["B", "E", "C"]},
                "decay": {"A": ["R", "C"], "R": entry},
                "particle": {"$top": "A", "$finals": ["B", "E", "C"],
                             "A": {"J": 0, "P": 1, "mass": 5.0},
                             "R": {"J": 0, "P": -1, "mass": 1.6,
                                   "width": 0.1, "model": "BWR"},
                             "C": {"J": 0, "P": -1, "mass": 0.5},
                             "B": {"J": 1, "P": -1, "mass": 0.3,
                                   "spins": [-1, 1]},
                             "E": {"J": 2, "P": -1, "mass": 1.2}}}

    f = Fitter(cfg(True), backend="numpy_pwa", autoload=False)
    names = list(f.cm.var_registry.flat_names)
    assert any("_H_" in n for n in names)
    assert not any("R->B.E_g_ls" in n for n in names)

    rs = np.random.RandomState(0)
    mom = rs.uniform(-1, 1, size=(30, 3, 4))
    mom[:, :, 0] = np.sum(np.abs(mom[:, :, 1:]), axis=-1) + 0.4
    rows = f.preprocessor({"momenta": mom})
    f.set_data(rows)
    f.set_phsp(rows)
    x0 = f.initial_values(seed=1)
    nll, grad = f.get_nll(x0)
    assert np.isfinite(nll) and np.all(np.isfinite(grad))
    h = 1e-6
    for i in range(len(x0)):
        xp, xm = x0.copy(), x0.copy()
        xp[i] += h
        xm[i] -= h
        fd = (f.get_nll(xp)[0] - f.get_nll(xm)[0]) / (2 * h)
        assert abs(fd - grad[i]) < 1e-7, i


def test_helicity_params_with_cp_blocks_is_refused():
    from tabpwa.amp_model import build_amplitude_model
    cfg = {
        "amp_model": "pwa",
        "data": {"dat_order": ["B", "C"], "cp_particles": [["B", "C"]]},
        "decay": {"A": ["B", "C", {"helicity_params": True}]},
        "particle": {"$top": "A", "$finals": ["B", "C"],
                     "A": {"J": 0, "P": 1, "mass": 5.0},
                     "B": {"J": 0, "P": -1, "mass": 1.0},
                     "C": {"J": 0, "P": -1, "mass": 0.5}},
    }
    with pytest.raises(ValueError, match="CP blocks"):
        build_amplitude_model(cfg).decay_transforms()


def test_the_g_zero_point_uses_the_radial_convention():
    """At exactly g = 0 ``dQ/dtheta`` is identically 0, so the polar pair
    carries no phase information; the backward must IGNORE it (radial
    projection), not divide by r."""
    tr = DecayHelicityTransform(_photon(True))
    d_in = {n: 0.0 for n in tr.input_names}        # H = 0 -> g = 0
    assert all(v == 0.0 for v in tr.forward(d_in).values())
    mag = {n + "r": 1.0 for n in tr.ls_names}
    out0 = tr.backward(mag | {n + "i": 0.0 for n in tr.ls_names}, d_in=d_in)
    out1 = tr.backward(mag | {n + "i": 5.0 for n in tr.ls_names}, d_in=d_in)
    assert out0 == out1
    assert all(np.isfinite(v) for v in out1.values())


# ── the coupling-basis hook is MODEL-AGNOSTIC ───────────────────────

def test_no_decay_model_chooses_a_coupling_basis():
    """The hook lives on the INTERFACE and resolves a DECLARED name, so no
    model (the default included) carries a basis decision of its own."""
    from tabpwa.decay_tree import DecayModel, LSDecayModel

    assert "make_coupling_transform" in DecayModel.__dict__
    assert "make_coupling_transform" not in LSDecayModel.__dict__


@register_coupling_basis("test_basis")
def _test_basis(decay):
    return ("test_basis", decay)


def test_any_model_resolves_the_declared_basis():
    d = _decay(1, 1, ja=1, model="test_one", coupling="test_basis")
    assert d.get_model().make_coupling_transform() == ("test_basis", d)
    # no declaration -> no transform, for the default model too
    assert _decay(1, 1, ja=1).get_model().make_coupling_transform() is None


def test_the_helicity_params_spelling_is_an_alias():
    from tabpwa.decay_tree import coupling_basis_of

    assert coupling_basis_of(_decay(1, 1, helicity_params=True)) == "helicity"
    assert coupling_basis_of(_decay(1, 1, coupling="helicity")) == "helicity"
    assert coupling_basis_of(_decay(1, 1)) is None


def test_an_unknown_basis_fails_with_the_registered_list():
    d = _decay(1, 1, ja=1, coupling="nope")
    with pytest.raises(ValueError, match="registered"):
        d.get_model().make_coupling_transform()


def test_the_ls_names_delegate_to_the_model():
    """`Decay.get_ls_names` must ask the MODEL; the stub's different string is
    only the probe that makes the delegation observable — the production
    `helicity` names are unchanged (pinned by the test above)."""
    @register_decay_model("test_names")
    class _Renamed(_OneWave):
        def get_ls_names(self):
            return ["renamed"]

    assert _decay(1, 1, ja=1, model="test_names").get_ls_names() == ["renamed"]
