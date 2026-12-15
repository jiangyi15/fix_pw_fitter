"""IntegrationRatio: ratio of two samples' |A|^2 means, via AmplitudeFractions."""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

CONFIG = os.path.join(ROOT, "tests", "config_pwa.yml")


class _StubResult:
    """Minimal OptimizeResult stand-in (only ``x`` / ``hess_inv`` are read)."""

    def __init__(self, x, hess_inv=None):
        self.x = x
        self.hess_inv = hess_inv


def _make():
    from tabpwa import Fitter

    f = Fitter(CONFIG, backend="numpy_pwa")
    f.apply_constrains()
    x = f.initial_values(seed=3)
    return f, x


def _samples(f):
    """A flat sample and a reconstructed subset of it (efficiency kept events)."""
    from test_pwa_gen import _synth

    kc = f.kernel_config
    flat = _synth(kc, 300, 5)
    flat["weight"] = np.ones(flat["mass"].shape[0])
    # an acceptance depending on the kinematics (the first final's mass)
    keep = flat["mass"][:, 0] > 0.95
    rec = {}
    for k, v in flat.items():
        if isinstance(v, np.ndarray) and v.shape[0] == flat["mass"].shape[0]:
            rec[k] = np.array(v[keep], copy=True)
        else:
            rec[k] = v
    assert 0 < rec["mass"].shape[0] < flat["mass"].shape[0]
    return rec, flat, int(rec["mass"].shape[0]), int(flat["mass"].shape[0])


def _mean(f, x, data, mask=None):
    """Mean(|A_mask|^2) of one sample, computed directly with the kernel."""
    params, _ = f.build_params(x)
    ck = np.array(params["ck"], copy=True)
    if mask is not None:
        keep = np.zeros(ck.shape[0], dtype=bool)
        keep[list(mask)] = True
        ck[~keep] = 0.0j
    p = dict(params, ck=ck)
    h = f.backend.load_data(data)
    try:
        Q = float(f.backend.compute(p, h, norm=None)[0])
    finally:
        if hasattr(h, "free"):
            h.free()
    w = data.get("weight")
    W = (float(np.sum(w)) if w is not None else float(data["mass"].shape[0]))
    return Q / W


def test_ratio_is_mean1_over_mean2():
    """R = Mean_1/Mean_2, matching the efficiency integral identity."""
    from tabpwa.amp_frac import IntegrationRatio

    f, x = _make()
    try:
        rec, flat, n_acc, n_gen = _samples(f)
        r = _StubResult(x, np.eye(len(x)) * 0.02)
        ratio = IntegrationRatio.from_samples(f, r, sample1=rec, sample2=flat)
        try:
            v, e = ratio.ratio()
            assert len(v) == 1 and len(e) == 1
            m1 = _mean(f, x, rec)
            m2 = _mean(f, x, flat)
            assert v[0] == pytest.approx(m1 / m2, rel=1e-12)
            assert e[0] >= 0.0
            # R * eps0 = int |A|^2 eps dx / int |A|^2 dx (flat-MC estimate),
            # eps0 = N_remain / N_gen of the flat MC
            eps0 = n_acc / n_gen
            assert v[0] * eps0 == pytest.approx(
                _mean(f, x, rec) * eps0 / m2, rel=1e-12)

            # partial-wave masks use the same mean ratio of the subset
            masks = [[0], [1], [2], [0, 1, 2]]
            vals, errs = ratio.ratio(masks=masks)
            assert len(vals) == len(errs) == len(masks)
            for m, val in zip(masks, vals):
                expect = _mean(f, x, rec, m) / _mean(f, x, flat, m)
                assert val == pytest.approx(expect, rel=1e-12)
            # mask None is all partial waves
            v_none, _ = ratio.ratio(masks=[None])
            assert v_none[0] == pytest.approx(vals[-1], rel=1e-12)
        finally:
            ratio.close()
    finally:
        f.backend.free()


def test_identical_samples_ratio_is_one_with_zero_gradient():
    from tabpwa.amp_frac import AmplitudeFractions, IntegrationRatio

    f, x = _make()
    try:
        rec, flat, _n1, _n2 = _samples(f)
        r = _StubResult(x, np.eye(len(x)) * 0.02)
        af1 = AmplitudeFractions(f, r, data=rec)
        af2 = AmplitudeFractions(f, r, data=rec)
        ratio = IntegrationRatio(af1, af2)
        masks = [None, [0], [1, 2]]
        duals = ratio.fwd(masks=masks)
        for d in duals:
            assert d.value == pytest.approx(1.0, rel=1e-13)
            assert np.allclose(d.grad, 0.0, atol=1e-14)
            assert d.sigma(r.hess_inv) == 0.0
        vals, errs = ratio.ratio(masks=masks)
        assert np.allclose(vals, 1.0, rtol=1e-13)
        assert np.allclose(errs, 0.0, atol=1e-14)
        # different samples are not 1
        af3 = AmplitudeFractions(f, r, data=flat)
        assert IntegrationRatio(af1, af3).fwd()[0].value != pytest.approx(
            1.0, rel=1e-3)
    finally:
        f.backend.free()


def test_gradient_matches_finite_differences():
    from tabpwa.amp_frac import AmplitudeFractions, IntegrationRatio

    f, x = _make()
    try:
        rec, flat, _n1, _n2 = _samples(f)
        cov = np.eye(len(x)) * 0.02
        r = _StubResult(x, cov)
        af1 = AmplitudeFractions(f, r, data=rec)
        af2 = AmplitudeFractions(f, r, data=flat)
        ratio = IntegrationRatio(af1, af2)
        masks = [[0], None]
        duals = ratio.fwd(masks=masks)
        for d in duals:
            assert d.grad.shape == (len(x),)
        # a single-wave ratio is invariant under that wave's overall scale
        # (the free totals only scale the chain), so its gradient is zero;
        # the total ratio depends on the relative chain scales -> nonzero
        assert np.allclose(duals[0].grad, 0.0, atol=1e-13)
        assert duals[1].sigma(cov) > 0.0
        assert np.any(duals[1].grad != 0.0)

        def value_at(xp, mask):
            rp = _StubResult(xp, cov)
            a1 = AmplitudeFractions(f, rp, data=rec)
            a2 = AmplitudeFractions(f, rp, data=flat)
            return IntegrationRatio(a1, a2).fwd(masks=[mask])[0].value

        h = 1e-6
        for j in range(len(x)):
            xp = np.array(x, dtype=float)
            xp[j] += h
            xm = np.array(x, dtype=float)
            xm[j] -= h
            for k, mask in enumerate(masks):
                fd = (value_at(xp, mask) - value_at(xm, mask)) / (2.0 * h)
                assert duals[k].grad[j] == pytest.approx(fd, rel=2e-4,
                                                         abs=1e-7)

        # the reported errors are root(g C g) of the dual gradient
        vals, errs = ratio.ratio(masks=masks)
        for d, v, e in zip(duals, vals, errs):
            assert v == pytest.approx(d.value, rel=1e-14)
            assert e == pytest.approx(d.sigma(cov), rel=1e-14)
    finally:
        f.backend.free()


def test_partial_wave_interference_and_covariance():
    from tabpwa.amp_frac import IntegrationRatio

    f, x = _make()
    try:
        rec, flat, _n1, _n2 = _samples(f)
        cov = np.eye(len(x)) * 0.03
        r = _StubResult(x, cov)
        ratio = IntegrationRatio.from_samples(f, r, sample1=rec, sample2=flat)
        try:
            masks = [[0], [1], [2], [0, 1, 2]]
            duals = ratio.fwd(masks=masks)
            vals, errs = ratio.ratio(masks=masks)
            # coherent subset includes interference: not the sum of singles
            assert vals[3] != pytest.approx(vals[0] + vals[1] + vals[2],
                                            rel=1e-6)
            for d, v, e in zip(duals, vals, errs):
                assert d.value == pytest.approx(v, rel=1e-14)
                assert e == pytest.approx(d.sigma(cov), rel=1e-14)
            # gradients live in one space, so a cross-covariance exists
            c01 = duals[0].cov(duals[1], cov)
            assert np.isfinite(c01)
            corr = duals[0].correlation(duals[1], cov)
            assert -1.0 <= corr <= 1.0
        finally:
            ratio.close()
    finally:
        f.backend.free()


def test_batch_streaming_matches_whole_sample():
    from tabpwa.amp_frac import IntegrationRatio

    f, x = _make()
    try:
        rec, flat, _n1, _n2 = _samples(f)
        r = _StubResult(x, np.eye(len(x)) * 0.02)
        ratio = IntegrationRatio.from_samples(f, r, sample1=rec, sample2=flat)
        try:
            masks = [[0], [1], [1, 2], None]
            v0, e0 = ratio.ratio(masks=masks)
            for batch in (64, 10 ** 6):
                v1, e1 = ratio.ratio(masks=masks, batch=batch)
                np.testing.assert_allclose(v1, v0, rtol=1e-12, atol=1e-15)
                np.testing.assert_allclose(e1, e0, rtol=1e-10, atol=1e-15)
                d0 = ratio.fwd(masks=masks)
                d1 = ratio.fwd(masks=masks, batch=batch)
                for a, b in zip(d0, d1):
                    assert a.value == pytest.approx(b.value, rel=1e-12)
                    np.testing.assert_allclose(a.grad, b.grad, rtol=1e-10,
                                               atol=1e-14)
        finally:
            ratio.close()
    finally:
        f.backend.free()


def test_weights_and_defaults():
    from tabpwa.amp_frac import AmplitudeFractions, IntegrationRatio

    f, x = _make()
    try:
        rec, flat, _n1, _n2 = _samples(f)
        r = _StubResult(x, np.eye(len(x)) * 0.02)

        # scaling all weights of a sample does not change its mean
        flat2 = dict(flat)
        flat2["weight"] = np.asarray(flat["weight"]) * 3.0
        ratio1 = IntegrationRatio.from_samples(f, r, rec, flat)
        ratio2 = IntegrationRatio.from_samples(f, r, rec, flat2)
        try:
            assert ratio1.ratio()[0][0] == pytest.approx(
                ratio2.ratio()[0][0], rel=1e-12)
            np.testing.assert_allclose(ratio1.fwd()[0].grad,
                                       ratio2.fwd()[0].grad, rtol=1e-11,
                                       atol=1e-15)
        finally:
            ratio1.close()
            ratio2.close()

        # missing weight == all ones
        flat_nw = {k: v for k, v in flat.items() if k != "weight"}
        flat_ones = dict(flat)
        flat_ones["weight"] = np.ones(flat["mass"].shape[0])
        v_nw = IntegrationRatio.from_samples(f, r, rec, flat_nw).ratio()[0][0]
        v_one = IntegrationRatio.from_samples(f, r, rec, flat_ones).ratio()[0][0]
        assert v_nw == pytest.approx(v_one, rel=1e-12)

        # zero total weight raises rather than dividing by zero
        flat_zero = dict(flat)
        flat_zero["weight"] = np.zeros(flat["mass"].shape[0])
        ratio_z = IntegrationRatio.from_samples(f, r, rec, flat_zero)
        try:
            with pytest.raises(ZeroDivisionError):
                ratio_z.ratio()
        finally:
            ratio_z.close()

        # sample2=None uses the fitter's phase space
        f.set_phsp(rec)
        af1 = AmplitudeFractions(f, r, data=rec)
        af2 = AmplitudeFractions(f, r)              # fitter's phsp
        v_a = IntegrationRatio(af1, af2).ratio()[0][0]
        ratio_b = IntegrationRatio.from_samples(f, r, rec, None)
        try:
            assert ratio_b.ratio()[0][0] == pytest.approx(v_a, rel=1e-12)
        finally:
            ratio_b.close()
    finally:
        f.backend.free()


def test_validation_errors():
    from tabpwa.amp_frac import AmplitudeFractions, IntegrationRatio

    f, x = _make()
    try:
        rec, flat, _n1, _n2 = _samples(f)
        r = _StubResult(x, np.eye(len(x)) * 0.02)
        af1 = AmplitudeFractions(f, r, data=rec)
        af2 = AmplitudeFractions(f, r, data=flat)

        with pytest.raises(TypeError, match="AmplitudeFractions"):
            IntegrationRatio(af1, flat)
        with pytest.raises(TypeError, match="AmplitudeFractions"):
            IntegrationRatio(rec, af2)

        # a different fit point is refused
        r2 = _StubResult(x + 0.01, np.eye(len(x)) * 0.02)
        af_other_x = AmplitudeFractions(f, r2, data=flat)
        with pytest.raises(ValueError, match="different fit points"):
            IntegrationRatio(af1, af_other_x)

        # a different fitter instance is refused
        f2, x2 = _make()
        try:
            af_other_f = AmplitudeFractions(f2, _StubResult(x2), data=flat)
            with pytest.raises(ValueError, match="share one Fitter"):
                IntegrationRatio(af1, af_other_f)
        finally:
            f2.backend.free()
    finally:
        f.backend.free()

def test_mean_and_fwd_can_be_combined():
    """The Fwd means are general building blocks (e.g. A*C/B/B)."""
    from tabpwa.amp_frac import IntegrationRatio

    f, x = _make()
    try:
        rec, flat, _n1, _n2 = _samples(f)
        cov = np.eye(len(x)) * 0.02
        r = _StubResult(x, cov)
        ratio = IntegrationRatio.from_samples(f, r, sample1=rec, sample2=flat)
        try:
            masks = [[0], [1], [0, 1]]
            m1 = ratio.mean(1, masks=masks)
            m2 = ratio.mean(2, masks=masks)
            assert len(m1) == len(m2) == 3
            for a, mask in zip(m1, masks):
                assert a.value == pytest.approx(_mean(f, x, rec, mask),
                                                rel=1e-12)
            for a, mask in zip(m2, masks):
                assert a.value == pytest.approx(_mean(f, x, flat, mask),
                                                rel=1e-12)
            # ratio().fwd() == mean1 / mean2
            for a, b, d in zip(m1, m2, ratio.fwd(masks=masks)):
                assert d.value == pytest.approx((a / b).value, rel=1e-14)
                np.testing.assert_allclose(d.grad, (a / b).grad, rtol=1e-13)

            # an arbitrary combination: A*C/B/B with exact gradient and sigma
            combo = m1[0] * m1[2] / m2[1] / m2[1]
            assert combo.grad.shape == (len(x),)
            assert combo.sigma(cov) >= 0.0
            # its value is the pointwise product/quotient of the means
            expect = (m1[0].value * m1[2].value
                      / m2[1].value / m2[1].value)
            assert combo.value == pytest.approx(expect, rel=1e-14)
            c = m1[0].cov(m1[2], cov)
            assert np.isfinite(c)

            with pytest.raises(ValueError, match="sample must be 1 or 2"):
                ratio.mean(3)
            for bad in (True, 1.0, "1", np.bool_(True)):
                with pytest.raises(ValueError, match="sample must be 1 or 2"):
                    ratio.mean(bad)
        finally:
            ratio.close()
    finally:
        f.backend.free()


def test_hess_inv_none_gives_zero_errors():
    from tabpwa.amp_frac import IntegrationRatio

    f, x = _make()
    try:
        rec, flat, _n1, _n2 = _samples(f)
        r = _StubResult(x, None)
        ratio = IntegrationRatio.from_samples(f, r, sample1=rec, sample2=flat)
        try:
            vals, errs = ratio.ratio(masks=[[0], None])
            assert np.all(np.isfinite(vals))
            np.testing.assert_allclose(errs, 0.0)
            # the duals are still exact; sigma needs a covariance (None is
            # only handled by ratio(), which reports zero errors)
            assert ratio.fwd()[0].grad.shape == (len(x),)
        finally:
            ratio.close()
    finally:
        f.backend.free()


def test_zero_gradient_mask_has_zero_error():
    from tabpwa.amp_frac import IntegrationRatio

    f, x = _make()
    try:
        rec, flat, _n1, _n2 = _samples(f)
        cov = np.eye(len(x)) * 0.02
        r = _StubResult(x, cov)
        ratio = IntegrationRatio.from_samples(f, r, sample1=rec, sample2=flat)
        try:
            vals, errs = ratio.ratio(masks=[[0], None])
            # a single-wave ratio is scale-invariant w.r.t. the free totals
            # (zero gradient -> zero propagated error), while the coherent
            # total ratio has a nonzero gradient and error
            assert vals[0] != pytest.approx(vals[1], rel=1e-6)
            assert errs[0] == pytest.approx(0.0)
            assert errs[1] > 0.0
        finally:
            ratio.close()
    finally:
        f.backend.free()


def test_mask_validation_and_bad_samples(tmp_path):
    from test_loader_utils import _momentum
    from tabpwa.amp_frac import AmplitudeFractions, IntegrationRatio

    f, x = _make()
    try:
        rec, flat, _n1, _n2 = _samples(f)
        r = _StubResult(x, np.eye(len(x)) * 0.02)
        ratio = IntegrationRatio.from_samples(f, r, rec, flat)
        try:
            with pytest.raises(ValueError, match="out of range"):
                ratio.ratio(masks=[[-1]])
            with pytest.raises(ValueError, match="out of range"):
                ratio.ratio(masks=[[3]])
            with pytest.raises(TypeError, match="integer"):
                ratio.ratio(masks=[[0.5]])
            with pytest.raises(ValueError, match="out of range"):
                ratio.mean(1, masks=[(3,)])
        finally:
            ratio.close()

        # scalar weight is refused with a clear message (the kernel does not
        # broadcast it either)
        flat_sc = dict(flat)
        flat_sc["weight"] = 1.0
        ratio_sc = IntegrationRatio.from_samples(f, r, rec, flat_sc)
        try:
            with pytest.raises(ValueError, match="1-D array"):
                ratio_sc.ratio()
        finally:
            ratio_sc.close()

        # empty sample raises an empty-sample error, not ZeroDivisionError
        n_mass = flat["mass"].shape[1]
        n_q = flat["q"].shape[1]
        n_at, nac = flat["angle"].shape[1], flat["angle"].shape[2]
        empty = {
            "mass": np.zeros((0, n_mass)),
            "q": np.zeros((0, n_q)),
            "angle": np.zeros((0, n_at, nac)),
            "weight": np.zeros(0),
        }
        ratio_e = IntegrationRatio.from_samples(f, r, empty, flat)
        try:
            with pytest.raises(ValueError, match="empty sample"):
                ratio_e.ratio()
        finally:
            ratio_e.close()

        # from_samples with a dataset prefix: a configured momenta prefix is
        # loaded through Fitter.load_dataset; an unknown prefix is refused
        mom = tmp_path / "rec_mom.npy"
        np.save(mom, _momentum(40, seed=3))
        f.config.dic["data"]["rec"] = str(mom)
        loaded = f.load_dataset("rec")
        assert loaded is not None and loaded["mass"].shape[0] == 40
        ratio_p = IntegrationRatio.from_samples(f, r, "rec", flat)
        try:
            af_loaded = AmplitudeFractions(f, r, data=loaded)
            af_flat = AmplitudeFractions(f, r, data=flat)
            v_manual = IntegrationRatio(af_loaded, af_flat).ratio()[0][0]
            assert ratio_p.ratio()[0][0] == pytest.approx(v_manual, rel=1e-12)
        finally:
            ratio_p.close()
        with pytest.raises(ValueError, match="not configured"):
            IntegrationRatio.from_samples(f, r, "nope", flat)
    finally:
        f.backend.free()


def test_ownership_and_fit_result_validation():
    from tabpwa.amp_frac import AmplitudeFractions, IntegrationRatio

    f, x = _make()
    try:
        rec, flat, _n1, _n2 = _samples(f)
        cov = np.eye(len(x)) * 0.02
        r = _StubResult(x, cov)
        af1 = AmplitudeFractions(f, r, data=rec)
        af2 = AmplitudeFractions(f, r, data=flat)
        # direct construction: close() must not free the user's handles
        ratio = IntegrationRatio(af1, af2)
        h1 = af1._get_handle()
        ratio.close()
        assert af1._handle is h1 and af1._handle is not None
        af1.close()

        # a fit_result at a different point is rejected
        r_other = _StubResult(x + 0.01, cov)
        with pytest.raises(ValueError, match="different point"):
            IntegrationRatio(af1, af2, fit_result=r_other)

        # from_samples owns its two AmplitudeFractions and close() frees them
        ratio2 = IntegrationRatio.from_samples(f, r, rec, flat)
        assert ratio2._own is not None
        ratio2.fwd()
        ratio2.close()
        assert ratio2.amp_frac1._handle is None
        assert ratio2.amp_frac2._handle is None
        # reused after close(): handles reload and a second close frees them
        ratio2.fwd()
        ratio2.close()
        assert ratio2.amp_frac1._handle is None
        assert ratio2.amp_frac2._handle is None
    finally:
        f.backend.free()
