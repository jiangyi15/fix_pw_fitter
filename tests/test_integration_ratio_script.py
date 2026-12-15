"""scripts/calc_integration_ratio.py: resonance masks, formula, CLI loading."""

import csv
import importlib.util
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _load_script():
    path = os.path.join(ROOT, "scripts", "calc_integration_ratio.py")
    spec = importlib.util.spec_from_file_location("calc_integration_ratio", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cir = _load_script()


def test_resonance_masks_basis_expansion_and_blocks():
    from tabpwa import Fitter

    f = Fitter(os.path.join(ROOT, "tests", "config_pwa.yml"),
               backend="numpy_pwa")
    try:
        assert cir.resonance_masks(f) == [
            ("MI1m", [0]), ("MI2p", [1]), ("MI3m", [2])]
    finally:
        f.backend.free()

    # a basis resonance expands one geometry wave into four flat ck slots
    f = Fitter(os.path.join(ROOT, "tests", "config_pwa_gen_cidx.yml"),
               backend="numpy_flat")
    try:
        assert cir.resonance_masks(f) == [("k2", [0, 1, 2, 3])]
    finally:
        f.backend.free()

    # identical-particle + CP blocks repeat the block stride
    f = Fitter(os.path.join(ROOT, "tests", "config_pwa_gen_cp.yml"),
               backend="numpy_flat")
    try:
        assert cir.resonance_masks(f) == [("k2", list(range(8)))]
    finally:
        f.backend.free()


def test_formula_matches_direct_kernel_means():
    from test_integration_ratio import _StubResult, _make, _mean, _samples

    f, x = _make()
    try:
        rec, flat, _n1, _n2 = _samples(f)
        cov = np.eye(len(x)) * 0.02
        r = _StubResult(x, cov)
        # sample1 = phsp, sample2 = phsp_noeff
        names, vals, errs = cir.compute_ratios(f, r, flat, rec)
        assert names == ["all", "MI1m", "MI2p", "MI3m"]
        m_phsp = _mean(f, x, flat, None)
        m_noeff = _mean(f, x, rec, None)
        assert vals[0] == pytest.approx(m_phsp / m_noeff, rel=1e-12)
        assert errs[0] > 0.0
        masks = dict(cir.resonance_masks(f))
        for name, val, err in zip(names[1:], vals[1:], errs[1:]):
            mi = _mean(f, x, rec, masks[name])
            expect = (mi / m_noeff) * (m_phsp / m_noeff)
            assert val == pytest.approx(expect, rel=1e-12)
            assert err >= 0.0 and np.isfinite(err)

        # --resonance restricts the rows
        n2, v2, e2 = cir.compute_ratios(f, r, flat, rec,
                                        resonances=["MI2p"])
        assert n2 == ["all", "MI2p"]
        assert v2 == pytest.approx([vals[0], vals[2]], rel=1e-13)
        assert e2 == pytest.approx([errs[0], errs[2]], rel=1e-13)

        # batch streaming gives the same numbers
        nb, vb, eb = cir.compute_ratios(f, r, flat, rec, batch=64)
        assert nb == names
        np.testing.assert_allclose(vb, vals, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(eb, errs, rtol=1e-10, atol=1e-15)
    finally:
        f.backend.free()


def test_cli_loads_both_datasets_and_writes_csv(tmp_path, capsys):
    from tabpwa import Fitter
    from tabpwa.fit_result import FitResult
    from test_pwa_gen import _synth

    cfg_src = os.path.join(ROOT, "tests", "config_pwa.yml")
    f = Fitter(cfg_src, backend="numpy_pwa")
    f.apply_constrains()
    try:
        kc = f.kernel_config
        phsp = _synth(kc, 80, 2)
        noeff = _synth(kc, 90, 3)
        for name, data in (("phsp", phsp), ("phsp_noeff", noeff)):
            np.savez(tmp_path / f"{name}.npz", mass=data["mass"], q=data["q"],
                     angle=data["angle"], weight=data["weight"])
        text = open(cfg_src).read()
        text = text.replace("    data: ./data_slice.npy",
                            f"    data: {tmp_path / 'phsp.npz'}")
        text = text.replace("    phsp: ./phsp_slice.npy",
                            f"    phsp: {tmp_path / 'phsp.npz'}\n"
                            f"    phsp_noeff: {tmp_path / 'phsp_noeff.npz'}")
        cfg = tmp_path / "config.yml"
        cfg.write_text(text)

        x = f.initial_values(seed=3)
        res = FitResult(x=x, hess_inv=np.eye(len(x)) * 0.02)
        jp = tmp_path / "fit_results.json"
        f.save_params(res, str(jp))
        f.save_constraints(str(tmp_path / "fit_results_constraints.json"))

        old_argv = sys.argv
        sys.argv = ["calc_integration_ratio.py", str(jp),
                    "--config", str(cfg), "--backend", "numpy_pwa",
                    "-o", str(tmp_path / "out")]
        try:
            cir.main()
        finally:
            sys.argv = old_argv
    finally:
        f.backend.free()

    out = capsys.readouterr().out
    assert "Integration ratio" in out
    rows = list(csv.reader(open(tmp_path / "out.csv")))
    assert rows[0] == ["Resonance", "Value", "Error"]
    assert [r[0] for r in rows[1:]] == ["all", "MI1m", "MI2p", "MI3m"]
    vals = [float(r[1]) for r in rows[1:]]
    errs = [float(r[2]) for r in rows[1:]]
    assert all(np.isfinite(vals)) and vals[0] > 0.0
    assert all(e > 0.0 for e in errs)
