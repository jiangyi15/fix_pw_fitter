"""The preprocessor seam: momenta (+ extras) -> the arrays a kernel loads.

Each stage IMPLEMENTS the rows from the decay tree (no model, no kernel
config).  This file pins the seam:

* ``numpy`` is ``array_equal`` to ``pwa_build.build_tree_event_data`` on the
  tree for every model family (``pwa``, ``pwa_gen``, the TD model), and the
  other stages are gated against it;
* a MODEL alone builds a working preprocessor (the tree and the declared
  columns are derived; a bare tree needs no ``Fitter``);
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
def test_the_numpy_stage_is_the_tree_fill(cfg, backend):
    """The stage's rows are `build_tree_event_data` on the DECAY TREE — the
    primitive, not a model method (a model no longer implements a fill).

    This pins the WIRING (the spinful list, `chunk`, the kc-free branch); the
    numerical references are the kernel-vs-numpy gate and the legacy
    bit-equality gate."""
    from tabpwa.pwa_build import build_tree_event_data, spinful_finals

    f = _fitter(cfg, backend)
    mom, w, b = _sample(f)
    extras = _extras(f, len(mom))
    got = f.preprocessor(_inputs(mom, w, b, extras))

    tree = f.model.decay_tree
    chains = {int(tree.topo_index[ch.topo_id()]): ch
              for _, ch in tree.full.get_partial_waves()}
    ref = build_tree_event_data(tree, None, chains, mom,
                                spinful_names=spinful_finals(tree))
    for key in ("mass", "q", "angle"):
        assert np.array_equal(np.asarray(got[key]), np.asarray(ref[key])), key
    assert np.array_equal(got["weight"], np.asarray(w))
    assert np.array_equal(got["bkg"], np.asarray(b))
    for key in extras:
        assert np.array_equal(got[key], np.asarray(extras[key])), key


@pytest.mark.parametrize("cfg,backend", CONFIGS)
def test_a_model_alone_builds_a_working_preprocessor(cfg, backend):
    """Only the model is handed in: the stage derives the tree and the
    declared columns, and needs no kernel config."""
    f = _fitter(cfg, backend)
    mom, w, b = _sample(f)
    p = create_preprocessor(None, model=f.model)
    assert p.tree is f.model.decay_tree
    assert p.columns == tuple(getattr(f.model, "extra_columns", ()))
    got = p(_inputs(mom, w, b))
    assert got["mass"].shape[0] == len(mom)


def test_a_stage_holds_the_tree_and_the_declarations_not_the_model():
    """A stage is built from the tree plus the model's column DECLARATIONS; no
    kernel config exists on it, and a bare tree builds the same plan."""
    from tabpwa.kinematics import KinematicsPlan

    f = _fitter("tests/config_angle.yml")
    p = create_preprocessor("kernel", model=f.model)
    assert p.tree is f.model.decay_tree
    assert p.columns == ("frac", "time")
    assert p.defaults == {"frac": 0.5, "time": 0.0}
    assert not hasattr(p, "kernel_config"), "the kc is not a stage input"
    plan = KinematicsPlan.build(f.model.decay_tree)
    assert plan.n_comp == p.plan.n_comp
    assert np.array_equal(plan.var_vertex, p.plan.var_vertex)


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
    "tests/config_angle.yml",            # TD: 4pi, frac/time pass through
]


def _np_backend(cfg):
    if cfg.startswith(("tests/config_pwa.yml", "tests/config_skip")):
        return "numpy_pwa"
    if cfg == "tests/config_angle.yml":      # TD reference backend
        return "numpy"
    return None


@pytest.mark.parametrize("cfg", KERNEL_CONFIGS)
def test_the_kernel_preprocessor_matches_the_numpy_one(cfg):
    """The compiled row kernel vs the reference: mass/q/angle at the fit floor,
    weight/background bit-identical.  Covers a duck topology (config_pwa has
    three, two without partial waves), the identical/CP blocks, and the TD
    model (whose declared `frac`/`time` columns must pass through UNCHANGED)."""
    f = Fitter(cfg, backend=_np_backend(cfg), autoload=False,
               preprocessor="kernel")
    f.apply_constrains()
    assert f.preprocessor.name == "kernel"
    mom, w, b = _sample(f)
    extras = _extras(f, len(mom))
    got = f.preprocessor(_inputs(mom, w, b, extras))
    ref = f.model.build_event_data(mom, f.kernel_config, weight=w, bkg=b,
                                   **extras)
    for key in ("mass", "q", "angle"):
        # an angle is periodic: the two sides can sit on opposite sides of the
        # +-pi cut without disagreeing
        d = np.abs(got[key] - np.asarray(ref[key]))
        if key == "angle":
            d = np.minimum(d % (2 * np.pi), 2 * np.pi - d % (2 * np.pi))
        # 1e-9, not 1e-11: both paths are fp64, and a near-forward direction
        # (theta ~ 0.08 rad) loses ~4e-11 to `acos` conditioning on SOME draws
        # — the floor is the angle flow, not a disagreement between the paths
        assert d.max() < 1e-9, (key, float(d.max()))
    assert np.array_equal(got["weight"], np.asarray(ref["weight"]))
    assert np.array_equal(got["bkg"], np.asarray(ref["bkg"]))
    # the model's declared per-event columns survive the kernel stage verbatim
    for key in extras:
        assert np.array_equal(got[key], np.asarray(ref[key])), key
    # ... and a `momenta`-ONLY input comes back with the MODEL's own defaults:
    # the TD `frac`/`time` (0.5 / 0.0) and a `bkg` of ones.  Same key set, so
    # switching `preprocessor:` cannot change what the backend indexes.
    bare_k = f.preprocessor({"momenta": mom})
    bare_ref = f.model.build_event_data(mom, f.kernel_config)
    assert set(bare_k) == set(bare_ref), (sorted(bare_k), sorted(bare_ref))
    assert np.array_equal(bare_k["bkg"], np.asarray(bare_ref["bkg"]))
    for key in ("frac", "time"):
        if key in bare_ref:
            assert np.array_equal(bare_k[key], np.asarray(bare_ref[key])), key


def test_the_alignment_refusal_follows_the_numpy_condition():
    """`pwa_event_data_tree` adds 3 alignment columns per SPINFUL final
    whenever the process has any of them (single active topology included),
    so the compiled row kernel — which does not produce those columns —
    must refuse."""
    from tabpwa.kinematics import needs_alignment_columns as need

    assert need(1, 1) is True           # a spinful final: always aligned
    assert need(2, 1) is True           # shared by two topologies
    assert need(2, 0) is False          # no spinful final at all

    # a single-active-topology spinful fixture is refused by name
    with pytest.raises(ValueError, match="alignment Euler"):
        Fitter("tests/config_pwa_gen_spin_half.yml", backend="numpy_flat",
               autoload=False, preprocessor="kernel")


def test_the_kernel_preprocessor_is_registered_for_every_structured_model():
    """`kernel` is a per-model registration, not a universal one: it needs a
    tree-shaped row layout, which the `pwa`, `pwa_gen` and TD models all have.
    The TD 4pi geometry is NOT a special case — the kernel branches on no
    structure (its tree rows coincide with the legacy 24-row fill there).  The
    registration is a model-scoped OPT-IN: the plan itself needs only the tree,
    but the registry is per model, so a bare tree resolves the universal stages
    only."""
    for model in ("pwa", "pwa_gen", "flavour_tag_mix"):
        assert "kernel" in preprocessors_for_model(model), model
    # the SAME class serves TD; its declared columns arrive from the model
    td = _fitter("tests/config_angle.yml", preprocessor="kernel")
    pwa = _fitter("tests/config_pwa_gen.yml", preprocessor="kernel")
    mom, _w, _b = _sample(td)
    assert {"frac", "time"} <= set(td.preprocessor({"momenta": mom}))
    with pytest.raises(ValueError):
        pwa.preprocessor({"momenta": mom, "time": np.zeros(len(mom))})


def test_the_kernel_preprocessor_refuses_an_unsupported_column():
    """A column the model declares NOTHING about is refused by name, so a
    model's declared extra can never be dropped silently.  The TD model DOES
    declare `frac`/`time`, and those pass through."""
    f = Fitter("tests/config_pwa_gen.yml", autoload=False,
               preprocessor="kernel")
    mom, _w, _b = _sample(f)
    with pytest.raises(ValueError) as exc:
        f.preprocessor({"momenta": mom, "time": np.zeros(len(mom))})
    assert "time" in str(exc.value)

    td = _fitter("tests/config_angle.yml", preprocessor="kernel")
    mom, _w, _b = _sample(td)
    frac = np.linspace(0.0, 1.0, len(mom))
    time = np.linspace(-2.0, 2.0, len(mom))
    rows = td.preprocessor({"momenta": mom, "frac": frac, "time": time})
    assert np.array_equal(rows["frac"], frac)
    assert np.array_equal(rows["time"], time)


@pytest.mark.parametrize("cfg", ["tests/config_pwa_gen.yml",
                                 "tests/config_angle.yml"])
def test_the_kernel_preprocessor_drives_a_toy(cfg):
    """The toy routes through the preprocessor, so a kernel build must produce a
    usable sample (shapes and a finite P), not just rows — the TD model through
    its OWN engine (and the same `kernel` class, with its declared columns)."""
    f = Fitter(cfg, autoload=False, preprocessor="kernel")
    f.apply_constrains()
    x0 = f.initial_values(seed=1)
    data, st = f.generate_toy(x0, 10, seed=3, stats=True)
    assert data["mass"].shape[0] == 10 == st.n_events
    assert data["mass"].shape[1] == f.preprocessor.plan.n_mass
    if f.model.name == "flavour_tag_mix":
        assert "frac" in data and "time" in data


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


def _rotation(axis, ang):
    c, s = np.cos(ang), np.sin(ang)
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s,
                      x * z * (1 - c) + y * s],
                     [y * x * (1 - c) + z * s, c + y * y * (1 - c),
                      y * z * (1 - c) - x * s],
                     [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s,
                      c + z * z * (1 - c)]])


@pytest.mark.parametrize("cfg", ["tests/config_angle.yml",
                                 "tests/config_pwa_gen_delta.yml"])
def test_the_kernel_rows_are_rotation_invariant_for_a_spinless_top(cfg):
    """A spinless top has NO external frame anchor, so a global 3-D rotation
    must not move one row.

    That is what makes the canonical angular basis physical: with two
    first-level sub-decays the only invariant azimuth is ``phi_1+phi_2`` (a raw
    ``phi_2`` moved by 5.8 rad in the measurement that motivated the rule),
    while a deeper vertex's phi stands alone.  The compiled kernel's per-column
    scatter must follow the same topology table the numpy fill uses.
    """
    from tabpwa.kinematics import KinematicsPlan
    from tabpwa.cpu._kin import KinematicsKernel

    f = _fitter(cfg)
    plan = KinematicsPlan.build(f.model)
    mom, _w, _b = _sample(f, n=40, seed=5)
    rot = mom.copy()
    rot[:, :, 1:] = np.einsum("ij,enj->eni",
                              _rotation([0.3, -0.5, 0.8], 0.7), mom[:, :, 1:])
    kern = KinematicsKernel(plan)
    a, b = kern.rows(mom), kern.rows(rot)
    for key in ("mass", "q", "angle"):
        d = np.abs(np.asarray(a[key]) - np.asarray(b[key]))
        if key == "angle":              # an angle is periodic
            d = np.minimum(d % (2 * np.pi), 2 * np.pi - d % (2 * np.pi))
        assert d.max() < 1e-10, (key, cfg, float(d.max()))


def test_the_legacy_stage_is_a_separate_fixed_order_fill():
    """`legacy` is its OWN stage, selected by name: it takes the FILE's
    `dat_order` (the loader has mapped it to `finals`, so the stage maps back)
    and emits `momenta_to_data`'s 24-row layout bit for bit.

    Nothing routes to it — `numpy` and `kernel` keep the single `finals`
    convention, and selecting it on a model whose tree is not the 4pi shape
    raises at construction."""
    from tabpwa.momenta_to_data import momenta_to_data

    assert "legacy" in preprocessors_for_model("flavour_tag_mix")
    assert "legacy" not in preprocessors_for_model("pwa")

    f = _fitter("tests/config_angle.yml", preprocessor="legacy")
    mom, w, b = _sample(f)                       # `_sample` is finals order
    gen = ["pip1", "pim1", "pip2", "pim2"]       # the legacy documented order
    finals = [str(x) for x in f.model.finals]
    mom_gen = mom[:, [finals.index(g) for g in gen]]
    got = f.preprocessor({"momenta": mom, "weight": w, "bkg": b})
    ref = momenta_to_data(mom_gen, weight=w)
    n = len(mom)
    assert np.array_equal(np.asarray(got["mass"]).reshape(n, 24, 2), ref["mass"])
    assert np.array_equal(np.asarray(got["q"]).reshape(n, 24, 3), ref["q"])
    assert np.array_equal(np.asarray(got["angle"]), ref["angles"])
    assert np.array_equal(got["weight"], np.asarray(w))
    assert np.array_equal(got["frac"], ref["frac"])
    assert np.array_equal(got["time"], ref["time"])


def test_default_is_a_registered_alias_of_numpy():
    """`None` resolves to the REGISTERED spec `"default"`, which the registry
    maps to the reference stage — there is no `if spec == "default"` branch."""
    from tabpwa.preprocess import _lookup

    f = _fitter("tests/config_pwa_gen.yml")
    assert f.preprocessor.name == "numpy"
    assert "default" in preprocessors_for_model("pwa_gen")
    for model in (None, "pwa", "flavour_tag_mix"):
        assert _lookup(model, "default") is _lookup(model, "numpy")
    stage = create_preprocessor({"name": "default"}, model=f.model)
    assert type(stage) is type(f.preprocessor)


def test_the_legacy_stage_refuses_a_non_4pi_tree():
    """`legacy` is the 4π fixed-order routine and nothing else: a TD config
    with a different structure is refused at CONSTRUCTION (the old
    `_legacy_td_structure` guard now lives in the stage, which is the only
    place that needs it)."""
    import yaml

    cfg = yaml.safe_load(open("tests/config_amp.yml"))
    cfg["data"].pop("identical_particles", None)
    from tabpwa.amp_model import build_amplitude_model
    model = build_amplitude_model(cfg)
    with pytest.raises(ValueError, match="4pi structure"):
        create_preprocessor("legacy", model=model)
    # ... and the default stage still works for that tree
    assert create_preprocessor(None, model=model).name == "numpy"


def test_an_explicit_none_column_uses_the_default():
    """`frac=None` is the old builder's "not given"; it must fill the default
    (0.5), not build a one-element NaN column."""
    f = _fitter("tests/config_angle.yml")
    mom, w, b = _sample(f)
    rows = f.preprocessor({"momenta": mom, "weight": w, "bkg": b,
                           "frac": None, "time": None})
    assert rows["frac"].shape == (len(mom),)
    assert np.all(rows["frac"] == 0.5) and np.all(rows["time"] == 0.0)
    # the compatibility entry takes the same path
    d = f.model.build_event_data(mom, frac=None, time=None)
    assert np.all(d["frac"] == 0.5) and np.all(d["time"] == 0.0)


def test_the_legacy_stage_refuses_a_tree_the_routine_cannot_serve():
    """The routine emits a FIXED 24 rows (8 blocks × 3 topologies); a 4π tree
    with another block count would be silently sliced by the backend."""
    import yaml

    from tabpwa.amp_model import build_amplitude_model

    cfg = yaml.safe_load(open("tests/config_amp.yml"))
    cfg["data"].pop("cp_particles", None)          # 4 blocks × 3 → 12 rows
    model = build_amplitude_model(cfg)
    with pytest.raises(ValueError, match="24"):
        create_preprocessor("legacy", model=model)
    assert create_preprocessor(None, model=model).name == "numpy"
