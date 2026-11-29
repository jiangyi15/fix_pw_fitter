"""`Fitter.set_data`'s background contract: the column is RAW, the scale is late.

The objective is the mixture

    Q = -Σ w·log( p·P/norm + (1-p)·b/N_b )

and the kernel only knows ``P/norm + b``.  The fitter bridges the two with the
identity

    log(P/norm + s·b) = log(P/(norm·s) + b) + log(s),    s = (1-p)/(p·N_b)

so ``s`` is applied to the NORMALISATION at compute time.  ``N_b`` still comes
from the phase space, but only when the likelihood is evaluated — hence
``set_data`` and ``set_phsp`` are order-independent.  ``p == 1`` is the
exception the identity cannot express (``log 0``): the column is zeroed at
load, which needs no ``N_b``.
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


def _impure(monkeypatch, p=0.8):
    f = Fitter(CFG, backend="numpy_flat")
    # these tests exercise the MANUAL setters (and the missing-dataset errors);
    # first-use loading of the config's data/phsp has its own file
    f._autoload = False
    monkeypatch.setattr(f, "config_purity", lambda: p)
    return f


# ── order independence ───────────────────────────────────────────

def test_set_data_does_not_require_phase_space(monkeypatch):
    f = _impure(monkeypatch)
    f.set_data(_events(8, 2.1, 0.5, 1.0))        # must not raise
    with pytest.raises(RuntimeError, match="Phase space not set"):
        f.get_nll(f.initial_values(seed=1))


def test_the_two_orders_give_the_same_nll(monkeypatch):
    data_first = _impure(monkeypatch)
    phsp_first = _impure(monkeypatch)
    data = _events(8, 2.1, 0.5, 1.0)
    phsp = _events(8, 1.9, 0.5, 1.0)

    data_first.set_data(dict(data))
    data_first.set_phsp(dict(phsp))
    phsp_first.set_phsp(dict(phsp))
    phsp_first.set_data(dict(data))

    x = data_first.initial_values(seed=1)
    q_d, g_d = data_first.get_nll(x)
    q_p, g_p = phsp_first.get_nll(x)
    # the same inputs through the same path: bit-identical, not just close
    assert q_d == q_p
    assert np.array_equal(g_d, g_p)


# ── the identity is the pre-scaled objective ────────────────────

def test_the_raw_plus_identity_reproduces_the_prescaled_column(monkeypatch):
    f = _impure(monkeypatch)
    f.set_data(_events(8, 2.1, 0.5, 1.0))
    f.set_phsp(_events(8, 1.9, 0.5, 1.0))

    x = f.initial_values(seed=1)
    params, _ = f.build_params(x)
    norm, _ = f._compute_norm_batched(params)
    norm = float(norm)
    s = f._compute_bkg_scale()
    assert s > 0

    # the kernel's objective on the RAW column at norm*s ...
    q_raw, g_raw, _ = f.backend.compute(
        params, f._data_holder, norm=norm * s)
    # the loaded column is the LITERAL raw input (nothing scaled it at load)
    assert np.all(f._data_np["bkg"] == 0.1)
    # ... and the pre-scaled reference at norm (what the old code loaded)
    ref = dict(f._data_np)
    ref["bkg"] = np.full(8, 0.1) * s
    h = f.backend.load_data(ref)
    q_pre, g_pre, _ = f.backend.compute(params, h, norm=norm)

    assert q_raw - np.log(s) * f._sumw == pytest.approx(q_pre, rel=1e-14)
    assert g_raw["norm"] * s == pytest.approx(g_pre["norm"], rel=1e-14)

    # the fitter's total is the same mixture NLL as the pre-scaled route
    nll, _ = f.get_nll(x)
    assert nll == pytest.approx(
        q_pre + f._log_purity_const, rel=1e-13, abs=1e-12)


@pytest.mark.parametrize("signed", [False, True])
def test_the_objective_is_the_mixture_nll_against_an_independent_scale(
        monkeypatch, signed):
    """``s`` must have the right VALUE, not merely satisfy the identity.

    The reference builds the mixture from the literal inputs — ``p`` from the
    config, ``N_b`` = the phsp column's weighted mean, ``b`` = the data's raw
    column, ``norm`` = the phsp integral — and never calls
    ``_compute_bkg_scale``.  A dropped ``N_b``, a squared one, an ignored
    scale or a sign error all move ``Q`` by O(0.1-1).
    """
    p = 0.8
    f = Fitter(CFG, backend="numpy_flat")
    monkeypatch.setattr(f, "config_purity", lambda: p)
    data = _events(8, 2.1, 0.5, 1.0, bkg=0.25)
    if signed:
        data["weight"][3] = -0.05          # Sum w != Sum |w|: pins the offset
    f.set_data(data)
    f.set_phsp(_events(8, 1.9, 0.5, 1.0, bkg=0.1))

    x = f.initial_values(seed=1)
    params, _ = f.build_params(x)
    P_data = f.backend.compute(params, f._data_holder, norm=None)[2]
    P_phsp = f.backend.compute(params, f._phsp_holder, norm=None)[2]
    w_p = f._phsp_np["weight"]
    N_b = float(np.sum(w_p * f._phsp_np["bkg"]))
    norm = float(np.sum(w_p * P_phsp))
    w = f._data_np["weight"]
    b = 0.25
    expected = -np.sum(w * np.log(p * P_data / norm + (1.0 - p) * b / N_b))

    assert f._compute_bkg_scale() == pytest.approx(2.5)    # (1-p)/(p*N_b)
    nll, _ = f.get_nll(x)
    assert nll == pytest.approx(expected, rel=1e-12, abs=1e-12)


# ── the edge cases ──────────────────────────────────────────────

def test_purity_one_needs_no_background_normalisation(monkeypatch):
    """p = 1 zeroes the column at load; N_b cannot matter (and is not read)."""
    f = _impure(monkeypatch, p=1.0)
    f.set_data(_events(8, 2.1, 0.5, 1.0))        # no phsp required
    assert f._compute_bkg_scale() == 1.0
    assert np.all(f._data_np["bkg"] == 0.0)
    f.set_phsp(_events(8, 1.9, 0.5, 1.0, bkg=np.zeros(8)))
    assert f._N_b == 0.0
    nll, _ = f.get_nll(f.initial_values(seed=1))
    assert np.isfinite(nll)


def test_a_zero_background_normalisation_is_named_at_the_first_compute(
        monkeypatch):
    """N_b <= 0 is a property of the phsp's bkg column, not a missing phsp."""
    f = _impure(monkeypatch)
    f.set_phsp(_events(8, 1.9, 0.5, 1.0, bkg=np.zeros(8)))
    assert f._N_b == 0.0
    f.set_data(_events(8, 2.1, 0.5, 1.0))        # the setter is order-free
    with pytest.raises(RuntimeError) as ei:
        f.get_nll(f.initial_values(seed=1))
    msg = str(ei.value)
    assert "background normalisation" in msg and "N_b" in msg, msg
    assert "requires set_phsp" not in msg, msg


def test_an_empty_phase_space_is_named_as_empty(monkeypatch):
    """0 events is not "set_phsp was not called"."""
    f = _impure(monkeypatch)
    empty = {k: v[:0] for k, v in _events(8, 1.9, 0.5, 1.0).items()}
    f.set_phsp(empty)
    assert f._phsp_scratch is not None and f._phsp_n == 0
    f.set_data(_events(8, 2.1, 0.5, 1.0))
    with pytest.raises(RuntimeError, match="empty"):
        f.get_nll(f.initial_values(seed=1))


@pytest.mark.parametrize("p", [0.0, -0.1, 1.5])
def test_purity_outside_the_unit_interval_is_refused(monkeypatch, p):
    """0 divides by zero; > 1 used to give a negative background scale."""
    f = _impure(monkeypatch, p=p)
    with pytest.raises(ValueError, match="purity must be in"):
        f.set_data(_events(8, 2.1, 0.5, 1.0))


@pytest.mark.parametrize("rsize", [1, 4])
def test_the_gradient_matches_finite_differences_at_purity_below_one(
        monkeypatch, rsize):
    """The whole chain is exact, including the GROUPED objective (rsize > 1)."""
    f = Fitter(CFG, backend={"name": "numpy_flat", "resolution_size": rsize})
    monkeypatch.setattr(f, "config_purity", lambda: 0.8)
    f.set_data(_events(8, 2.1, 0.5, 1.0))
    f.set_phsp(_events(8, 1.9, 0.5, 1.0))
    x = f.initial_values(seed=1)
    _, grad = f.get_nll(x)

    h = 1e-6
    for i in range(len(x)):          # every slot, not just the gauge ones
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        fd = (f.get_nll(xp)[0] - f.get_nll(xm)[0]) / (2 * h)
        assert grad[i] == pytest.approx(fd, rel=1e-5, abs=2e-6), i


# ── the setters' own input contract ─────────────────────────────

def test_a_scalar_weight_is_expanded_per_event(monkeypatch):
    """``_sumw`` must count every event, like the kernel's broadcast."""
    def make(weight):
        f = _impure(monkeypatch)
        d = _events(8, 2.1, 0.5, 1.0)
        d["weight"] = weight
        f.set_data(d)
        f.set_phsp(_events(8, 1.9, 0.5, 1.0))
        return f

    array, scalar = make(np.full(8, 0.125)), make(0.125)
    x = array.initial_values(seed=1)
    assert scalar.get_nll(x)[0] == pytest.approx(array.get_nll(x)[0],
                                                 rel=1e-15)
    assert scalar._sumw == pytest.approx(1.0)
    assert np.all(scalar._data_np["weight"] == 0.125)


@pytest.mark.parametrize("key", ["weight", "bkg"])
def test_a_short_data_column_is_refused_by_name(monkeypatch, key):
    f = _impure(monkeypatch)
    d = _events(8, 2.1, 0.5, 1.0)
    d[key] = np.ones(3)
    with pytest.raises(ValueError, match=key):
        f.set_data(d)


@pytest.mark.parametrize("key", ["weight", "bkg"])
def test_a_short_phsp_column_is_refused_by_name(monkeypatch, key):
    f = _impure(monkeypatch)
    d = _events(8, 1.9, 0.5, 1.0)
    d[key] = np.ones(3)
    with pytest.raises(ValueError, match=key):
        f.set_phsp(d)


def test_a_scalar_phsp_weight_is_normalised(monkeypatch):
    """A scalar used to become ``w/w_sum == 1.0`` for every event."""
    f = _impure(monkeypatch)
    d = _events(8, 1.9, 0.5, 1.0)
    d["weight"] = 1.0
    f.set_phsp(d)
    assert np.allclose(f._phsp_np["weight"], 1.0 / 8)
    assert f._phsp_np["bkg"].shape == (8,)     # scalar -> per-event, too
    assert f._N_b == pytest.approx(0.1)


def test_set_data_frees_the_previous_handle(monkeypatch):
    """A re-set must not leak the old device buffer (set_phsp already frees)."""
    f = _impure(monkeypatch)

    class Handle:
        def __init__(self, data):
            self.data, self.freed = data, False

        def free(self):
            self.freed = True

    f.backend.load_data = lambda d: Handle(d)
    f.set_data(_events(8, 2.1, 0.5, 1.0))
    first = f._data_holder
    f.set_data(_events(8, 2.2, 0.5, 1.0))
    assert first.freed and not f._data_holder.freed


def test_purity_one_is_exactly_the_signal_only_objective(monkeypatch):
    f = _impure(monkeypatch, p=1.0)
    f.set_data(_events(8, 2.1, 0.5, 1.0, bkg=0.25))
    f.set_phsp(_events(8, 1.9, 0.5, 1.0, bkg=0.1))
    x = f.initial_values(seed=1)
    params, _ = f.build_params(x)
    P = f.backend.compute(params, f._data_holder, norm=None)[2]
    norm = float(f._compute_norm_batched(params)[0])
    expected = -np.sum(f._data_np["weight"] * np.log(P / norm))
    assert f.get_nll(x)[0] == pytest.approx(expected, rel=1e-14, abs=1e-14)


def test_the_shard_backend_carries_the_scale_too(monkeypatch):
    """The p < 1 scale is fitter-level, so a sharded pass matches serial."""
    def make(backend):
        f = Fitter(CFG, backend=backend)
        monkeypatch.setattr(f, "config_purity", lambda: 0.8)
        f._autoload = False
        f.set_data(_events(8, 2.1, 0.5, 1.0, bkg=0.25))
        f.set_phsp(_events(8, 1.9, 0.5, 1.0, bkg=0.1))
        return f

    serial = make("numpy_flat")
    shard = make({"name": "shard",
                  "backends": ["numpy_flat", "numpy_flat"],
                  "n_workers": 2})
    try:
        x = serial.initial_values(seed=1)
        qa, ga = serial.get_nll(x)
        qb, gb = shard.get_nll(x)
        assert qb == pytest.approx(qa, rel=1e-15)
        assert np.allclose(ga, gb, rtol=1e-13, atol=1e-15)
    finally:
        shard.free()
