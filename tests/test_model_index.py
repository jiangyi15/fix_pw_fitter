"""The generated model index/pages cover the registries, deterministically."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "model_index", ROOT / "docs" / "_ext" / "model_index.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_collect_covers_every_registry():
    from tabpwa.amp_model import AMPLITUDE_MODELS
    from tabpwa.decay_tree import ALL_DECAY_MODELS
    from tabpwa.particle_model.base import ALL_MODELS

    mod = _load()
    got = {(kind, name) for kind, name, _cls in mod.collect_models()}
    want = ({("amplitude", n) for n in AMPLITUDE_MODELS}
            | {("particle", n) for n in ALL_MODELS}
            | {("decay", n) for n in ALL_DECAY_MODELS})
    assert got == want


def test_generated_tree_is_complete_and_deterministic(tmp_path):
    mod = _load()
    records = mod.collect_models()
    root = mod.write_generated(tmp_path, plots=False)
    index = (root / "models_index.md").read_text()
    for kind, name, _cls in records:
        assert f"`{name}`" in index
        assert (root / "models" / kind / f"{mod._slug(name)}.md").exists()
    # the same registries render the same bytes (no timestamps / ordering)
    assert mod.render_index(records) == index
    assert mod.write_generated(tmp_path, plots=False) == root
    assert (root / "models_index.md").read_text() == index
    # a known page carries its class path and docstring summary
    page = (root / "models" / "particle" / "BSpline.md").read_text()
    assert "spline_gamma_model.BSplineGammaModel" in page
    assert "B-spline running width" in page


def test_a_removed_model_does_not_leave_a_stale_page(tmp_path):
    """A rebuild drops pages for models no longer registered."""
    mod = _load()
    root = mod.write_generated(tmp_path, plots=False)
    stale = root / "models" / "particle" / "NO_LONGER_REGISTERED.md"
    stale.write_text("stale")
    mod.write_generated(tmp_path, plots=False)
    assert not stale.exists()

def test_backends_cover_the_registry():
    from tabpwa.backends.core import MODEL_BACKENDS, UNIVERSAL_BACKENDS

    mod = _load()
    got = {(model, name) for model, name, _cls, _tags in mod.collect_backends()}
    want = {((None), n) for n in UNIVERSAL_BACKENDS}
    want |= {(m, n) for m, names in MODEL_BACKENDS.items() for n in names}
    assert got == want


def test_backend_pages_are_generated_and_deterministic(tmp_path):
    mod = _load()
    root = mod.write_generated(tmp_path, plots=False)
    index = (root / "backends_index.md").read_text()
    for model, name, _cls, _tags in mod.collect_backends():
        assert f"`{name}`" in index
        page = root / "backends" / mod._model_dir(model) / f"{mod._slug(name)}.md"
        assert page.exists()
    assert mod.render_backends_index(mod.collect_backends()) == index
    page = (root / "backends" / "pwa" / "numpy_pwa.md").read_text()
    assert "NumpyPWABackend" in page
    assert "`reference`" in page
    # a rebuild drops a stale page
    stale = root / "backends" / "pwa" / "STALE.md"
    stale.write_text("stale")
    mod.write_generated(tmp_path, plots=False)
    assert not stale.exists()

def test_summary_and_fence_are_safe():
    """A docstring's pipe/backticks/fence run cannot break the table or page."""
    mod = _load()

    class Weird:
        """A | pipe with `tick` and a line

        ```` not a fence
        """
        __module__ = "fake.module"
        __qualname__ = "Weird"

    class NoDoc:
        __doc__ = None
        __module__ = "fake.module"
        __qualname__ = "NoDoc"

    index = mod.render_index([("particle", "Weird", Weird)])
    assert r"A \| pipe with tick and a line" in index
    page = mod.render_page("particle", "Weird", Weird)
    assert "`````{eval-rst}" in page        # longer than the docstring's runs
    assert "```` not a fence" in page
    backend = mod.render_backends_index([(None, "x", NoDoc, ())])
    assert "| — |" in backend               # no docstring -> em dash

def test_summary_strips_rst_roles():
    """The index cell must not show raw :class: roles from the docstring."""
    mod = _load()

    class Titled:
        """Overview of :class:`AmplitudeModel` construction."""
        __module__ = "fake.module"
        __qualname__ = "Titled"

    summary = mod._summary(Titled)
    assert ":class:" not in summary and "AmplitudeModel" in summary
    index = mod.render_index([("amplitude", "Titled", Titled)])
    assert ":class:" not in index
    backend = mod.render_backends_index([(None, "Titled", Titled, ())])
    assert ":class:" not in backend


def test_plot_pages_images_and_reproducibility(tmp_path):
    """Each particle page gets its comparison plot, deterministically."""
    mod = _load()
    root = mod.write_generated(tmp_path)
    page = (root / "models" / "particle" / "BW.md").read_text()
    assert ":::{figure} ../../argand/BW.svg" in page
    assert ":alt: Argand and intensity of BW" in page
    assert "### Plot script" in page
    assert "plot_model(" in page
    assert "config=particle" in page
    assert "width = 0.1 (default)" in page

    # a narrow resonance plots its own dense mass window
    page = (root / "models" / "particle" / "RhoOmega2.md").read_text()
    assert "np.linspace(0.6, 0.95, 900)" in page

    # a model that needs external tables gets a note, not an image
    page = (root / "models" / "particle" / "ck_matrix_v2.md").read_text()
    assert "No default plot" in page
    assert not (root / "argand" / "ck_matrix_v2.svg").exists()

    # byte-identical rebuilds (pinned svg hash salt, no Date), stale pruned
    first = {p.name: p.read_bytes() for p in (root / "argand").glob("*.svg")}
    assert first
    stale = root / "argand" / "STALE.svg"
    stale.write_text("stale")
    mod.write_generated(tmp_path)
    for name, data in first.items():
        assert (root / "argand" / name).read_bytes() == data
    assert not stale.exists()


def test_every_registered_particle_model_has_a_page_and_a_spec():
    """No particle model can silently lose its plot section."""
    from tabpwa.particle_model.base import ALL_MODELS

    mod = _load()
    for name in ALL_MODELS:
        script = mod._plot_script(ALL_MODELS[name])
        if script is None:
            assert "No default plot" in mod.render_page(
                "particle", name, ALL_MODELS[name])
            continue
        assert "plot_model" in script, name
        page = mod.render_page("particle", name, ALL_MODELS[name])
        assert f"../../argand/{mod._slug(name)}.svg" in page
        assert "### Plot script" in page
        assert "``.. plot-script::``" not in page
        script = page.split("### Plot script")[1]
        compile(script.split("```python")[1].split("```")[0], name, "exec")
