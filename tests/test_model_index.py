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
    root = mod.write_generated(tmp_path)
    index = (root / "models_index.md").read_text()
    for kind, name, _cls in records:
        assert f"`{name}`" in index
        assert (root / "models" / kind / f"{mod._slug(name)}.md").exists()
    # the same registries render the same bytes (no timestamps / ordering)
    assert mod.render_index(records) == index
    assert mod.write_generated(tmp_path) == root
    assert (root / "models_index.md").read_text() == index
    # a known page carries its class path and docstring summary
    page = (root / "models" / "particle" / "BSpline.md").read_text()
    assert "spline_gamma_model.BSplineGammaModel" in page
    assert "B-spline running width" in page


def test_a_removed_model_does_not_leave_a_stale_page(tmp_path):
    """A rebuild drops pages for models no longer registered."""
    mod = _load()
    root = mod.write_generated(tmp_path)
    stale = root / "models" / "particle" / "NO_LONGER_REGISTERED.md"
    stale.write_text("stale")
    mod.write_generated(tmp_path)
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
    root = mod.write_generated(tmp_path)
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
    mod.write_generated(tmp_path)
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
    assert "`````text" in page              # longer than the 4-tick run
    backend = mod.render_backends_index([(None, "x", NoDoc, ())])
    assert "| — |" in backend               # no docstring -> em dash
