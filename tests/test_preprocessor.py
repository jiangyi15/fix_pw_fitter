"""The preprocessor seam: momenta (+ extras) -> the arrays a kernel loads.

The model OWNS the layout; this file pins the SEAM around it:

* the reference (``numpy``) preprocessor is ``array_equal`` to
  ``model.build_event_data`` for every model family (``pwa``, ``pwa_gen``, the
  TD model) — so the seam cannot drift from the implementation it wraps;
* the KERNEL CONFIG IS OPTIONAL: a model alone builds a working preprocessor
  (a standalone consumer has no ``Fitter``);
* selection: name / dict / the legacy list form / ``data.preprocessor`` / the
  ``Fitter`` kwarg, in that precedence, with an unknown name failing loudly;
* a precomputed ``{prefix}_arr`` sample BYPASSES the preprocessor — those arrays
  are already kernel rows.
"""
import numpy as np
import pytest

from tabpwa import Fitter
from tabpwa.preprocess import (Preprocessor, SequencePreprocessor,
                               create_preprocessor, preprocessors_for_model,
                               register_preprocessor,
                               resolve_preprocessor_spec)

CONFIGS = [
    ("tests/config_pwa.yml", "numpy_pwa"),
    ("tests/config_pwa_gen.yml", None),
    ("tests/config_angle.yml", None),
]


def _fitter(cfg, backend=None, **kw):
    f = Fitter(cfg, backend=backend, autoload=False, **kw)
    f.apply_constrains()
    return f


def _sample(f, n=20, seed=0):
    rs = np.random.RandomState(seed)
    mom = rs.uniform(-1, 1, size=(n, len(f.model.decay_tree.finals), 4))
    mom[:, :, 0] = np.sum(np.abs(mom[:, :, 1:]), axis=-1) + 0.5
    return mom, rs.rand(n), np.abs(rs.randn(n)) * 0.1


def _extras(f, n):
    return (f.model.mixing_inputs(n, np.random.RandomState(1))
            if f.model.name == "flavour_tag_mix" else {})


def _inputs(mom, w, b, extras=None):
    """The unified input dict: momenta + the per-event COLUMNS."""
    return {"momenta": mom, "weight": w, "bkg": b, **(extras or {})}


# ── the reference is the model's own builder ─────────────────────────

@pytest.mark.parametrize("cfg,backend", CONFIGS)
def test_the_reference_is_the_model_builder(cfg, backend):
    f = _fitter(cfg, backend)
    mom, w, b = _sample(f)
    extras = _extras(f, len(mom))
    got = f.preprocessor(_inputs(mom, w, b, extras))
    ref = f.model.build_event_data(mom, f.kernel_config, weight=w, bkg=b,
                                   **(extras or {}))
    assert set(got) == set(ref)
    for key in ref:
        assert np.array_equal(got[key], ref[key]), key


@pytest.mark.parametrize("cfg,backend", CONFIGS)
def test_a_model_alone_builds_a_working_preprocessor(cfg, backend):
    """No kernel config handed in: the property resolves it from the model."""
    f = _fitter(cfg, backend)
    mom, w, b = _sample(f)
    p = create_preprocessor(None, model=f.model)
    got = p(_inputs(mom, w, b))
    ref = f.model.build_event_data(mom, f.kernel_config, weight=w, bkg=b)
    for key in ref:
        assert np.array_equal(got[key], ref[key]), key


def test_the_kernel_config_is_resolved_once_and_shared():
    f = _fitter("tests/config_pwa.yml", "numpy_pwa")
    p = create_preprocessor(None, model=f.model)
    kc = p.kernel_config
    assert p.kernel_config is kc                    # resolved once, cached
    # ... and a caller that already has one hands it over (no rebuild)
    from tabpwa.preprocess import create_preprocessor as make
    q = make("numpy", model=f.model, kernel_config=f.kernel_config)
    assert q.kernel_config is f.kernel_config


# ── selection ────────────────────────────────────────────────────────

@register_preprocessor("test_stub", tags=("probe",))
class _StubPreprocessor(Preprocessor):
    """Selection-only stub: proves which spec built the object."""

    def __call__(self, data):
        raise AssertionError("the stub is selected, never called")


@register_preprocessor("test_scaled", tags=("probe",))
class _ScaleStage(Preprocessor):
    """Pipeline probe: doubles the weight column of whatever dict it is given."""

    def __call__(self, rows):
        rows = dict(rows)
        rows["weight"] = 2.0 * np.asarray(rows["weight"])
        return rows


@register_preprocessor("test_marker", tags=("probe",))
class _MarkerStage(Preprocessor):
    """Pipeline probe that needs BUILT rows (it reads ``mass``)."""

    def __call__(self, rows):
        rows = dict(rows)
        rows["marker"] = rows["mass"].shape[0]
        return rows


def test_selection_by_name_and_dict():
    f = _fitter("tests/config_pwa.yml", "numpy_pwa")
    assert "numpy" in preprocessors_for_model("pwa")
    assert "numpy" in preprocessors_for_model(f.model)          # object too
    assert create_preprocessor(None, model=f.model).name == "numpy"
    assert create_preprocessor("numpy", model=f.model).name == "numpy"
    assert create_preprocessor({"name": "numpy"}, model=f.model).name == "numpy"
    assert create_preprocessor(["numpy"], model=f.model).name == "numpy"
    with pytest.raises(ValueError) as exc:
        create_preprocessor("nope", model=f.model)
    assert "numpy" in str(exc.value)                  # the registered list


def test_a_list_is_a_pipeline_applied_in_order():
    f = _fitter("tests/config_pwa.yml", "numpy_pwa")
    mom, w, b = _sample(f)
    ref = f.model.build_event_data(mom, f.kernel_config, weight=w, bkg=b)
    p = create_preprocessor(["numpy", "test_scaled"], model=f.model)
    assert isinstance(p, SequencePreprocessor)
    assert p.name == "numpy -> test_scaled"
    out = p(_inputs(mom, w, b))
    assert np.allclose(out["weight"], 2.0 * ref["weight"])      # the transform ran
    for key in ("mass", "q", "angle"):                          # builder unchanged
        assert np.array_equal(out[key], ref[key]), key


def test_no_stage_role_is_assumed_order_is_the_contract():
    """Every stage is ``dict -> dict``, so the pipeline is a reduce.

    Nothing declares (or is checked for) a kind: a stage that consumes BUILT
    rows works after the builder and fails before it, and that is the whole
    contract — the ORDER, not a role.
    """
    f = _fitter("tests/config_pwa.yml", "numpy_pwa")
    mom, w, b = _sample(f)
    ok = create_preprocessor(["numpy", "test_marker"], model=f.model)
    assert isinstance(ok, SequencePreprocessor)
    assert ok(_inputs(mom, w, b))["marker"] == len(mom)
    early = create_preprocessor(["test_marker", "numpy"], model=f.model)
    with pytest.raises(KeyError):                 # the input dict has no "mass"
        early(_inputs(mom, w, b))


def test_the_kwarg_wins_over_the_config_key():
    import yaml
    with open("tests/config_pwa.yml") as fh:
        dic = yaml.safe_load(fh)
    dic.setdefault("data", {})["preprocessor"] = "test_stub"
    f = Fitter(dic, backend="numpy_pwa", autoload=False)
    assert f.preprocessor.name == "test_stub"          # from data.preprocessor
    g = Fitter(dic, backend="numpy_pwa", autoload=False, preprocessor="numpy")
    assert g.preprocessor.name == "numpy"              # explicit kwarg wins
    # `resolve_…` is the pure form of the same precedence
    assert resolve_preprocessor_spec("numpy", config_spec="test_stub",
                                     model=f.model) == "numpy"


def test_an_unknown_config_value_fails_at_construction():
    import yaml
    with open("tests/config_pwa.yml") as fh:
        dic = yaml.safe_load(fh)
    dic.setdefault("data", {})["preprocessor"] = "p4_directly"  # a model alias
    with pytest.raises(ValueError) as exc:
        Fitter(dic, backend="numpy_pwa", autoload=False)
    assert "preprocessor" in str(exc.value)


# ── the compiled row kernel ──────────────────────────────────────────

KERNEL_CONFIGS = [
    "tests/config_pwa.yml",              # pwa, a duck topology among three
    "tests/config_pwa_gen.yml",          # flat, one topology
    "tests/config_pwa_gen_cp.yml",       # identical particles AND CP: 4 blocks
    "tests/config_pwa_gen_ident.yml",    # identical particles: 2 blocks
    "tests/config_pwa_gen_mb.yml",       # FIVE finals, three levels, n_res=2
    "tests/config_skip_one.yml",         # FIVE finals on the pwa path
    "tests/config_pwa_gen_spin_half.yml",  # a J=1/2 final (one active topology)
]


def _np_backend(cfg):
    return "numpy_pwa" if cfg.startswith(("tests/config_pwa.yml",
                                          "tests/config_skip")) else None


@pytest.mark.parametrize("cfg", KERNEL_CONFIGS)
def test_the_kernel_preprocessor_matches_the_numpy_one(cfg):
    """The compiled row kernel vs the reference: mass/q/angle at the fit floor,
    weight/background bit-identical.  Covers a duck topology (config_pwa has
    three, two without partial waves) and the identical/CP blocks."""
    f = Fitter(cfg, backend=_np_backend(cfg), autoload=False,
               preprocessor="kernel")
    f.apply_constrains()
    assert f.preprocessor.name == "kernel"
    mom, w, b = _sample(f)
    got = f.preprocessor(_inputs(mom, w, b))
    ref = f.model.build_event_data(mom, f.kernel_config, weight=w, bkg=b)
    for key in ("mass", "q", "angle"):
        np.testing.assert_allclose(got[key], np.asarray(ref[key]),
                                   rtol=1e-12, atol=1e-12, err_msg=key)
    assert np.array_equal(got["weight"], np.asarray(ref["weight"]))
    assert np.array_equal(got["bkg"], np.asarray(ref["bkg"]))
    # ... and WITHOUT a background column the reference still carries `bkg`
    # (ones), which the kernel must reproduce rather than omit
    bare_k = f.preprocessor({"momenta": mom})
    bare_ref = f.model.build_event_data(mom, f.kernel_config)
    assert sorted(bare_k) == sorted(bare_ref), (sorted(bare_k), sorted(bare_ref))
    assert np.array_equal(bare_k["bkg"], np.asarray(bare_ref["bkg"]))


def test_the_alignment_refusal_follows_the_numpy_condition():
    """`pwa_event_data_tree` adds alignment columns only when spinful finals are
    SHARED by more than one ACTIVE topology — a single active one needs none,
    and a spinful final alone is therefore not a reason to refuse."""
    from tabpwa.kinematics import needs_alignment_columns as need

    assert need(1, 1) is False          # one active topology: no columns
    assert need(2, 1) is True           # shared: the numpy fill adds 3 per final
    assert need(2, 0) is False          # no spinful final at all


def test_the_kernel_preprocessor_is_registered_for_pwa_models_only():
    for model in ("pwa", "pwa_gen"):
        assert "kernel" in preprocessors_for_model(model), model
    assert "kernel" not in preprocessors_for_model("flavour_tag_mix")
    with pytest.raises(ValueError) as exc:
        Fitter("tests/config_angle.yml", autoload=False, preprocessor="kernel")
    assert "kernel" in str(exc.value)


def test_the_kernel_preprocessor_refuses_an_unsupported_column():
    f = Fitter("tests/config_pwa_gen.yml", autoload=False,
               preprocessor="kernel")
    mom, w, _b = _sample(f)
    with pytest.raises(ValueError) as exc:
        f.preprocessor({"momenta": mom, "time": np.zeros(len(mom))})
    assert "time" in str(exc.value)


def test_the_kernel_preprocessor_drives_a_toy():
    """The toy routes through the preprocessor, so a kernel build must produce a
    usable sample (shapes and a finite P), not just rows."""
    f = Fitter("tests/config_pwa_gen.yml", autoload=False,
               preprocessor="kernel")
    f.apply_constrains()
    x0 = f.initial_values(seed=1)
    data, st = f.generate_toy(x0, 10, seed=3, stats=True)
    assert data["mass"].shape[0] == 10 == st.n_events
    assert data["mass"].shape[1] == f.preprocessor.plan.n_mass


# ── the toy uses the same builder as the fit ─────────────────────────

def test_toy_generation_goes_through_the_selected_preprocessor():
    """The toy's rows must come from the SAME builder the fit reads — a
    registered preprocessor that differed would otherwise change only one side.
    (`toy_pwa` used to call `model.build_event_data` directly.)"""
    f = _fitter("tests/config_pwa.yml", "numpy_pwa")
    real = f.preprocessor
    calls = []

    class _Counting:
        def __call__(self, data):
            calls.append(1)
            return real(data)

    f.preprocessor = _Counting()
    x0 = f.initial_values(seed=1)
    f.generate_toy(x0, 20, seed=3, stats=True)
    assert calls, "the toy built its rows without the preprocessor"
    # and the BACKGROUND loop is its own site (the extras are spread there):
    # purity=0 draws no signal, so ONLY that site can produce a call
    calls.clear()
    f.generate_toy_bg(x0, 20, purity=0.0, seed=4)
    assert calls, "the background rows bypassed the preprocessor"


def test_the_time_dependent_toy_engine_uses_it_too():
    """`flavour_tag_mix` has its OWN toy engine (`toy_generator`), which built
    its rows from `momenta_to_data` directly — the fit's rows and the toy's
    could then come from different builders."""
    f = _fitter("tests/config_angle.yml")
    real = f.preprocessor
    calls = []

    class _Counting:
        def __call__(self, data):
            calls.append(1)
            return real(data)

    f.preprocessor = _Counting()
    x0 = f.initial_values(seed=1)
    f.generate_toy(x0, 20, seed=3, stats=True)
    # TWO phases use it: the accept-reject batches and the final sample build
    assert len(calls) >= 2, f"the TD engine used {len(calls)} call(s)"


# ── a precomputed sample bypasses it ─────────────────────────────────

def test_a_precomputed_arr_bypasses_the_preprocessor(tmp_path):
    """The CONFIG route (`data.data_arr`) is the documented bypass — not the
    `path=` argument, which takes a different branch of `load_dataset`."""
    import yaml

    f = _fitter("tests/config_pwa.yml", "numpy_pwa")
    mom, w, b = _sample(f, n=8)
    rows = f.preprocessor(_inputs(mom, w, b))
    path = tmp_path / "rows.npz"
    np.savez(path, mass=rows["mass"], q=rows["q"], angle=rows["angle"],
             weight=rows["weight"], bkg_raw=rows["bkg"])
    with open("tests/config_pwa.yml") as fh:
        dic = yaml.safe_load(fh)
    dic.setdefault("data", {})["data_arr"] = str(path)     # the config branch
    dic["data"].pop("phsp_arr", None)

    g = Fitter(dic, backend="numpy_pwa", autoload=False)

    class _Boom:
        def __call__(self, *a, **k):
            raise AssertionError("a precomputed _arr must not be converted")

    g.preprocessor = _Boom()
    got = g.load_dataset("data")                           # no `path=`
    for key in ("mass", "q", "weight"):
        assert np.array_equal(got[key], np.asarray(rows[key])), key
    assert np.array_equal(got["angle"],
                          np.asarray(rows["angle"]).reshape(got["angle"].shape))
