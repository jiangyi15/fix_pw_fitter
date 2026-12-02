"""`ls_selector: qr` — an INDEPENDENT LS basis for a decay.

The LS -> helicity matrix's rank is the number of independent helicity
amplitudes, so an LS pair beyond it is a flat direction in `g_ls`.  The
selector matters when a daughter's helicities are RESTRICTED (a photon is
transverse only): then two LS waves can map onto the same helicity amplitude.
"""
import math

import numpy as np
import pytest

from tabpwa.decay_tree import Decay, Particle, ls_selector_qr
from tabpwa.helicity_angle import (cg, helicity_values, to_spin,
                                   vertex_amplitude, wigner_D_conj)


def _particle(name, J, spins=None):
    kw = {"J": J, "P": -1}
    if spins is not None:
        kw["spins"] = spins
    return Particle(name, **kw)


def _decay(ja, jb, jc, spins_b=None, spins_c=None, **kw):
    return Decay(_particle("A", ja),
                 [_particle("B", jb, spins_b), _particle("C", jc, spins_c)],
                 **kw)


def _hel(decay):
    """The helicity rows the amplitude sums over (leaves' `spins` only)."""
    def spins(p):
        return getattr(p, "spins", None) if not getattr(p, "_decays", None) \
            else None

    ja = to_spin(decay.core.J)
    hel = []
    for lb in helicity_values(to_spin(decay.outs[0].J), spins(decay.outs[0])):
        for lc in helicity_values(to_spin(decay.outs[1].J),
                                  spins(decay.outs[1])):
            if abs(lb - lc) > ja:
                continue
            if not getattr(decay, "p_break", False) and (-lb, -lc) in hel:
                continue
            hel.append((lb, lc))
    return hel


def _cg_matrix(decay, ls_list):
    """The LS -> helicity matrix, the pre-factor of `g_ls`.

    A TEST-SIDE re-statement of the formula; `test_the_matrix_is_the_amplitude_prefactor`
    pins it against the amplitude path (the oracle this one cannot be).
    """
    ja, jb, jc = (to_spin(x) for x in (decay.core.J, decay.outs[0].J,
                                      decay.outs[1].J))
    hel = _hel(decay)
    m = np.zeros((len(hel), len(ls_list)))
    for i, (lb, lc) in enumerate(hel):
        d = lb - lc
        for j, (l, s) in enumerate(ls_list):
            m[i, j] = (math.sqrt(float(2 * l + 1) / float(2 * ja + 1))
                       * cg(jb, lb, jc, -lc, s, d)
                       * cg(l, 0, s, d, ja, d))
    return m


def test_the_matrix_is_the_amplitude_prefactor():
    """`M` is the `(l, s)` coefficient the AMPLITUDE uses: divide
    `vertex_amplitude` by its Wigner D and compare.  This is the oracle the
    formula-copy in `_cg_matrix` cannot be."""
    d = _decay(1, 1, 2)                  # several rows, nonzero delta
    full = d.get_ls_list()
    m = _cg_matrix(d, full)
    phi, theta = 0.37, 1.1
    for i, (lb, lc) in enumerate(_hel(d)):
        delta = lb - lc
        den = wigner_D_conj(1, delta, delta, phi, theta)
        for j, (l, s) in enumerate(full):
            ref = vertex_amplitude(1, 1, 2, delta, lb, lc, l, s, phi, theta)
            assert abs(ref / den - m[i, j]) < 1e-12, (l, s, lb, lc)


def test_a_photon_like_daughter_leaves_one_independent_wave():
    """J=0 -> 1(transverse) + 2: two LS waves, ONE helicity amplitude."""
    d = _decay(0, 1, 2, spins_b=[-1, 1])
    full = d.get_ls_list()
    assert full == [(1, 1), (3, 3)]
    assert ls_selector_qr(d, full) == [(1, 1)]

    m = _cg_matrix(d, full)
    assert np.linalg.matrix_rank(m) == 1
    keep = [full.index(x) for x in ls_selector_qr(d, full)]
    assert np.linalg.matrix_rank(m[:, keep]) == 1
    # the full basis' helicity amplitudes are still reachable from the kept set
    rng = np.random.RandomState(0)
    g = rng.randn(len(full)) + 1j * rng.randn(len(full))
    target = m @ g
    gs, *_ = np.linalg.lstsq(m[:, keep], target, rcond=None)
    assert np.allclose(m[:, keep] @ gs, target, atol=1e-12)


def test_full_helicities_keep_every_wave():
    """An unrestricted spin-1 daughter has enough helicity amplitudes for both
    LS waves, so nothing is dropped."""
    d = _decay(0, 1, 2)
    full = d.get_ls_list()
    assert full == [(1, 1), (3, 3)]
    assert ls_selector_qr(d, full) == full


def test_the_decay_applies_the_selector_and_caches():
    d = _decay(0, 1, 2, spins_b=[-1, 1], ls_selector="qr")
    assert d.get_ls_list() == [(1, 1)]
    assert d.get_ls_list() is d.get_ls_list()          # cached
    plain = _decay(0, 1, 2, spins_b=[-1, 1])
    assert plain.get_ls_list() == [(1, 1), (3, 3)]     # default: unchanged


def test_an_unknown_selector_is_refused():
    d = _decay(0, 1, 2, spins_b=[-1, 1], ls_selector="weight")
    with pytest.raises(ValueError, match="registered"):
        d.get_ls_list()


def test_p_break_keeps_the_other_parity_series_and_still_selects():
    """`p_break` drops the parity filter and the ±(λb,λc) dedup, so BOTH parity
    series are allowed; the selector still keeps a full-rank subset (the rank
    grows with the helicity list) and the amplitudes stay reachable."""
    d = _decay(0, 1, 2, spins_b=[-1, 1], p_break=True)
    full = d.get_ls_list()
    assert full == [(1, 1), (2, 2), (3, 3)]       # both parity series
    keep = ls_selector_qr(d, full)
    assert len(keep) == 2                         # the rank, not 1
    m = _cg_matrix(d, full)
    assert np.linalg.matrix_rank(m) == 2
    assert np.linalg.matrix_rank(_cg_matrix(d, keep)) == 2
    rng = np.random.RandomState(0)
    g = rng.randn(len(full)) + 1j * rng.randn(len(full))
    target = m @ g
    gs, *_ = np.linalg.lstsq(_cg_matrix(d, keep), target, rcond=None)
    assert np.allclose(_cg_matrix(d, keep) @ gs, target, atol=1e-12)
    # a full-spin p_break decay keeps everything (full column rank)
    d2 = _decay(2, 2, 2, p_break=True)
    full2 = d2.get_ls_list()
    assert ls_selector_qr(d2, full2) == full2
    assert len(full2) == 19


def test_a_config_can_select_the_qr_basis():
    """End to end: a 2-vertex chain whose INNER decay has the selector — the
    wave count and the kernel config's `matrix_angle` shrink, and the fit runs."""
    from tabpwa import Fitter
    from tabpwa.amp_model import build_amplitude_model

    def cfg(selector):
        entry = ["B", "E"]
        if selector is not None:
            entry.append({"ls_selector": selector})
        return {
            "amp_model": "pwa",
            "data": {"dat_order": ["B", "E", "C"]},
            "decay": {"A": ["R", "C"], "R": entry},
            "particle": {
                "$top": "A", "$finals": ["B", "E", "C"],
                "A": {"J": 0, "P": 1, "mass": 5.0},
                "R": {"J": 0, "P": -1, "mass": 1.6, "width": 0.1,
                      "model": "BWR"},
                "C": {"J": 0, "P": -1, "mass": 0.5},
                "B": {"J": 1, "P": -1, "mass": 0.3, "spins": [-1, 1]},
                "E": {"J": 2, "P": -1, "mass": 1.2},
            },
        }

    full = build_amplitude_model(cfg(None))
    reduced = build_amplitude_model(cfg("qr"))
    n_full = len(full.get_ck_map())
    n_reduced = len(reduced.get_ck_map())
    assert (n_full, n_reduced) == (2, 1)
    c_full = full.build_kernel_config()["matrix_angle"].shape[1]
    c_reduced = reduced.build_kernel_config()["matrix_angle"].shape[1]
    assert (c_full, c_reduced) == (20, 10)        # P·n_wave, P=1

    f = Fitter(cfg("qr"), backend="numpy_pwa", autoload=False)
    f.apply_constrains()
    rs = np.random.RandomState(0)
    mom = rs.uniform(-1, 1, size=(20, 3, 4))
    mom[:, :, 0] = np.sum(np.abs(mom[:, :, 1:]), axis=-1) + 0.4
    rows = f.preprocessor({"momenta": mom})
    f.set_data(rows)
    f.set_phsp(rows)
    nll, grad = f.get_nll(f.initial_values(seed=1))
    assert np.isfinite(nll) and np.all(np.isfinite(grad))


def test_a_declared_selector_is_resolved_from_the_registry():
    """The model hard-codes NO selector: `ls_selector: <name>` is looked up,
    so a new reduction is a registration, not an `if` in the model."""
    from tabpwa.decay_tree import register_ls_selector

    @register_ls_selector("test_first")
    def _first(decay, ls_list):
        return ls_list[:1]

    d = _decay(1, 1, 1, ls_selector="test_first")
    assert d.get_ls_list() == [(1, 0)]


def test_the_shared_helicity_helpers_match_this_oracle():
    """`decay_tree.helicity_rows` / `cg_matrix` are the ONE implementation the
    selector, the H transform and this oracle all read."""
    from tabpwa.decay_tree import cg_matrix, helicity_rows

    for d in (_decay(1, 1, 2), _decay(0, 1, 2, spins_b=[-1, 1]),
              _decay(1, 1, 1, p_break=True)):
        assert helicity_rows(d) == _hel(d)
        ls = d.get_ls_list()
        assert np.array_equal(cg_matrix(d, ls), _cg_matrix(d, ls))
