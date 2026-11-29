"""First-use loading of the config's datasets (no manual setters needed).

A fresh ``Fitter`` whose config declares ``data``/``phsp`` loads them on the
first ``get_nll``/``plot``; a dataset the caller supplied is never replaced,
and the load happens at most once (so ``free()`` does not silently reload).
``Fitter(..., autoload=False)`` / ``load_fit(..., load_data=False)`` opt out.
"""
import numpy as np
import pytest

from tabpwa import Fitter

CFG = "tests/config_pwa_gen_km.yml"


def _events(n, mass, q, weight_total, bkg=0.1):
    # the shapes the flat reference backend accepts (the same as the
    # set_data contract tests); weights sum to 1, as the fitter expects
    return {
        "mass": np.full((n, 1), mass),
        "q": np.full((n, 2), q),
        "angle": np.zeros((n, 1, 4)),
        "weight": np.full(n, weight_total / n),
        "bkg": np.full(n, bkg),
    }


def _counter(f, data=True, phsp=True):
    """Replace the loader; return the list of prefixes it was asked for."""
    calls = []

    def load(prefix, **kwargs):
        calls.append(prefix)
        if prefix == "data" and data:
            return _events(8, 2.1, 0.5, 1.0)
        if prefix == "phsp" and phsp:
            return _events(8, 1.9, 0.5, 1.0)
        return None

    f.load_dataset = load
    return calls


def test_a_fresh_fitter_loads_both_datasets_once():
    f = Fitter(CFG, backend="numpy_flat")
    calls = _counter(f)
    x = f.initial_values(seed=1)
    q1, _ = f.get_nll(x)
    assert calls == ["data", "phsp"]
    q2, _ = f.get_nll(x)
    assert q2 == q1                     # same handles, same value
    assert calls == ["data", "phsp"]    # and no second load


def test_a_manual_dataset_is_never_replaced():
    f = Fitter(CFG, backend="numpy_flat")
    calls = _counter(f)
    f.set_data(_events(8, 2.1, 0.5, 1.0))
    f.set_phsp(_events(8, 1.9, 0.5, 1.0))
    f.get_nll(f.initial_values(seed=1))
    assert calls == []


def test_only_the_missing_dataset_is_loaded():
    f = Fitter(CFG, backend="numpy_flat")
    calls = _counter(f)
    f.set_data(_events(8, 2.1, 0.5, 1.0))
    f.get_nll(f.initial_values(seed=1))
    assert calls == ["phsp"]


def test_autoload_off_leaves_the_manual_contract():
    f = Fitter(CFG, backend="numpy_flat", autoload=False)
    calls = _counter(f)
    with pytest.raises(RuntimeError, match="Data not set"):
        f.get_nll(f.initial_values(seed=1))
    assert calls == []


def test_free_does_not_reload():
    f = Fitter(CFG, backend="numpy_flat")
    calls = _counter(f)
    x = f.initial_values(seed=1)
    f.get_nll(x)
    f.free()
    f.set_data(_events(8, 2.1, 0.5, 1.0))   # explicit; the phsp stays missing
    with pytest.raises(RuntimeError, match="released by free") as ei:
        f.get_nll(x)
    assert "_phsp_np" in str(ei.value)      # names the array to re-set
    assert calls == ["data", "phsp"]        # free() is not a reload trigger


def test_a_config_without_datasets_is_a_noop():
    f = Fitter(CFG, backend="numpy_flat")
    calls = _counter(f, data=False, phsp=False)
    with pytest.raises(RuntimeError, match="Data not set"):
        f.get_nll(f.initial_values(seed=1))
    assert calls == ["data", "phsp"]    # both probed, neither found


def test_a_loader_error_propagates():
    f = Fitter(CFG, backend="numpy_flat")

    def boom(prefix, **kwargs):
        raise FileNotFoundError(f"data.{prefix}: no such file")

    f.load_dataset = boom
    with pytest.raises(FileNotFoundError, match="no such file"):
        f.get_nll(f.initial_values(seed=1))


def test_load_fit_load_data_false_opts_out():
    from tabpwa import load_fit
    f = load_fit(CFG, backend="numpy_flat", load_data=False)
    assert f._autoload is False

def test_end_to_end_npz_arrays(tmp_path):
    """The full chain: config -> load_dataset -> set_* -> get_nll."""
    import yaml

    base = yaml.safe_load(open(CFG))
    for name, arr, bkg in (("data", _events(8, 2.1, 0.5, 1.0, 0.25), 0.25),
                           ("phsp", _events(8, 1.9, 0.5, 1.0, 0.1), 0.1)):
        np.savez(tmp_path / f"{name}.npz", mass=arr["mass"], q=arr["q"],
                 angle=arr["angle"], weight=arr["weight"],
                 bkg_raw=np.full(8, bkg))
    base["data"]["data_arr"] = "data.npz"
    base["data"]["phsp_arr"] = "phsp.npz"
    cfg = tmp_path / "cfg.yml"
    cfg.write_text(yaml.safe_dump(base))

    f = Fitter(str(cfg), backend="numpy_flat")
    assert f._data_holder is None and f._phsp_holder is None
    x = f.initial_values(seed=1)
    q1, g1 = f.get_nll(x)
    assert f._data_holder is not None and f._phsp_holder is not None
    q2, g2 = f.get_nll(x)
    assert q2 == q1 and np.array_equal(g1, g2)


def test_a_failed_load_is_retried_without_rereading_the_other():
    """A transient error keeps the probe armed; the loaded dataset stays."""
    f = Fitter(CFG, backend="numpy_flat")
    calls = []
    state = {"fail": True}

    def load(prefix, **kwargs):
        calls.append(prefix)
        if prefix == "phsp" and state["fail"]:
            state["fail"] = False
            raise FileNotFoundError("transient: phsp not mounted yet")
        return _events(8, 2.1 if prefix == "data" else 1.9, 0.5, 1.0)

    f.load_dataset = load
    x = f.initial_values(seed=1)
    with pytest.raises(FileNotFoundError, match="transient"):
        f.get_nll(x)
    f.get_nll(x)
    assert calls == ["data", "phsp", "phsp"]     # data not read twice


def test_plot_loads_the_datasets_too(tmp_path):
    f = Fitter(CFG, backend="numpy_flat")
    calls = _counter(f)
    f.plot(x=f.initial_values(seed=1), prefix=str(tmp_path), show=False)
    assert calls == ["data", "phsp"]
    assert (tmp_path / "mass.png").is_file()


def test_plot_validates_its_arguments_before_loading():
    """A missing argument must not trigger file I/O."""
    f = Fitter(CFG, backend="numpy_flat")
    calls = _counter(f)
    with pytest.raises(ValueError, match="Provide result"):
        f.plot()
    assert calls == []


def test_a_failed_upload_is_retried():
    """The retry contract covers ``backend.load_data``, not just the file read."""
    f = Fitter(CFG, backend="numpy_flat")
    calls = _counter(f)
    orig = f.backend.load_data
    state = {"failed": False}

    def load(d):
        if d["mass"][0, 0] == 1.9 and not state["failed"]:
            state["failed"] = True
            raise MemoryError("simulated upload failure")
        return orig(d)

    f.backend.load_data = load
    x = f.initial_values(seed=1)
    with pytest.raises(MemoryError, match="simulated"):
        f.get_nll(x)
    # the data did load; the phase space is EMPTY (not a stale np with no handle)
    assert f._data_holder is not None and f._data_np is not None
    assert f._phsp_holder is None and f._phsp_np is None

    f.get_nll(x)                            # retried
    assert f._phsp_holder is not None and f._phsp_np is not None
    assert calls == ["data", "phsp", "phsp"]   # only the failed one is re-read


def test_sum_stream_loads_the_phase_space():
    """A phase-space-only consumer fetches just phsp (not the data file)."""
    f = Fitter(CFG, backend="numpy_flat")
    calls = _counter(f)
    total = f.sum_stream(lambda h: float(np.sum(h["data"]["mass"])))
    assert total == pytest.approx(8 * 1.9)
    assert calls == ["phsp"]
    assert f._phsp_holder is not None


def test_sum_stream_names_a_missing_phase_space():
    f = Fitter(CFG, backend="numpy_flat")
    _counter(f, data=False, phsp=False)
    with pytest.raises(RuntimeError, match="phase space is not loaded"):
        f.sum_stream(lambda h: 1.0)


def test_amplitude_fractions_load_the_phase_space():
    from tabpwa.amp_frac import AmplitudeFractions

    class Result:
        pass

    f = Fitter(CFG, backend="numpy_flat")
    calls = _counter(f)
    r = Result()
    r.x = f.initial_values(seed=1)
    af = AmplitudeFractions(f, r)
    try:
        af._get_handle()
        assert calls == ["phsp"]
        assert f._phsp_holder is not None
    finally:
        af.close()


def test_group_plotter_loads_the_datasets():
    from tabpwa.plot_pw_groups import PWGroupPlotter

    class Result:
        pass

    f = Fitter(CFG, backend="numpy_flat")
    calls = _counter(f)
    r = Result()
    r.x = f.initial_values(seed=1)
    p = PWGroupPlotter(f, r, {})
    p.compute()
    assert calls == ["data", "phsp"]
