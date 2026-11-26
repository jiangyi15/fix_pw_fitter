"""`Fitter.set_data`'s background/precondition contract.

`set_data` scales the background by `(1-p)/(p*N_b)` and adds the purity
constant, where `N_b` is CURRENTLY derived from the phase-space sample — a
coupling the design removes by taking `N_b` as an explicit input
(`docs/likelihood_layer.md` section 7.4; not implemented).  These gates pin
what the present coupling may and may not claim:

* a missing phase space and a zero background normalisation are DIFFERENT
  failures, and each message names its own cause;
* `purity == 1` has no background term, so `N_b` cannot block it;
* an empty phase-space sample says so, instead of blaming `set_phsp`.
"""
import numpy as np
import pytest

from tabpwa import Fitter

CFG = "tests/config_pwa_gen_km.yml"


def _events(n, mass, q, weight_total, bkg=None):
    out = {
        "mass": np.full((n, 1), mass),
        "q": np.full((n, 2), q),
        "angle": np.zeros((n, 1, 4)),
        # the fitter's convention: phase-space weights sum to 1
        "weight": np.full(n, weight_total / n),
        "bkg": np.full(n, 0.1) if bkg is None else np.asarray(bkg, float),
    }
    return out


def test_set_data_names_an_empty_background_not_a_missing_phase_space(monkeypatch):
    """`N_b <= 0` is a property of the phsp's `bkg` column, not a missing phsp.

    The old message sent the user to `set_phsp()` even though it HAD been
    called; the cause was a zero background normalisation.  (`numpy_flat`'s
    fixture config has no purity, so it defaults to 1.0 — where `N_b` is
    irrelevant — hence the explicit 0.8 here.)
    """
    missing = Fitter(CFG, backend="numpy_flat")
    with pytest.raises(RuntimeError, match="requires set_phsp"):
        missing.set_data(_events(8, 2.1, 0.5, 1.0))

    f = Fitter(CFG, backend="numpy_flat")
    monkeypatch.setattr(f, "config_purity", lambda: 0.8)
    phsp = _events(8, 1.9, 0.5, 1.0, bkg=np.zeros(8))
    f.set_phsp(phsp)                        # the phsp IS set; N_b is zero
    assert f._N_b == 0.0
    with pytest.raises(RuntimeError) as ei:
        f.set_data(_events(8, 2.1, 0.5, 1.0))
    msg = str(ei.value)
    assert "requires set_phsp" not in msg, msg
    assert "no background normalisation" in msg and "N_b" in msg, msg


def test_a_pure_signal_fit_needs_no_background_normalisation(monkeypatch):
    """At `purity == 1` the background term is zero, so `N_b` cannot matter.

    `(1-p)/p/N_b` is `0/N_b`; a phase space whose `bkg` column is zero used to
    block the fit with a message about `N_b`.  The scaling is 0 instead.
    """
    f = Fitter(CFG, backend="numpy_flat")
    phsp = _events(8, 1.9, 0.5, 1.0, bkg=np.zeros(8))
    f.set_phsp(phsp)
    assert f._N_b == 0.0
    monkeypatch.setattr(f, "config_purity", lambda: 1.0)
    f.set_data(_events(8, 2.1, 0.5, 1.0))
    assert f._bkg_scale == 0.0
    assert np.all(f._data_np["bkg"] == 0.0)
    nll, _ = f.get_nll(f.initial_values(seed=1))
    assert np.isfinite(nll)


def test_an_empty_phase_space_is_named_as_empty(monkeypatch):
    """0 events is not "set_phsp was not called"."""
    f = Fitter(CFG, backend="numpy_flat")
    empty = {k: v[:0] for k, v in _events(8, 1.9, 0.5, 1.0).items()}
    f.set_phsp(empty)
    assert f._phsp_scratch is not None and f._phsp_n == 0
    with pytest.raises(RuntimeError, match="empty"):
        f.set_data(_events(8, 2.1, 0.5, 1.0))
