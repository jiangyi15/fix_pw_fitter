"""The platform families are OPTIONAL imports: an install ships core alone.

Each family (``tabpwa.cuda``, ``tabpwa.cpu``) is imported by the backend
package only for the registrations its modules perform.  That is what lets a
family move to its own distribution while KEEPING the import path — the split
wheel ships ``tabpwa/cuda/`` and not the parent ``tabpwa/__init__.py`` (see
``_load_family``), so ``tabpwa.cuda.backends`` is the same module either way.
Its absence is not an error — ``auto`` then names leaves it can actually see.
The rule itself (`is_absent`) is pinned below; it distinguishes an ABSENT
family (no package, or a leftover empty directory) from a BROKEN one.

The gates run in a SUBPROCESS with a meta-path blocker, because the families
are imported once per process and this suite's own process has them loaded.

The last gate is the other half of the rule: a missing DEPENDENCY (``cffi``) is
a broken install and must raise, never be read as "this box has no CUDA".
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BLOCKER = """
import sys, importlib.abc


class Block(importlib.abc.MetaPathFinder):
    def __init__(self, prefixes):
        self.prefixes = tuple(prefixes)

    def find_spec(self, name, path=None, target=None):
        for p in self.prefixes:
            if name == p or name.startswith(p + "."):
                raise ModuleNotFoundError(f"blocked: {name}", name=name)
        return None


sys.meta_path.insert(0, Block(sys.argv[1:]))
"""


def _run(code, prefixes, env=None):
    return subprocess.run([sys.executable, "-c", BLOCKER + code, *prefixes],
                          capture_output=True, text=True, cwd=ROOT, timeout=600,
                          env=env)


def test_core_works_with_no_platform_family():
    """No CUDA, no CPU: the NumPy references must carry a whole fit."""
    code = """
import numpy as np
import tabpwa
from tabpwa.backends import LOADED_FAMILIES, backends_for_model
from tabpwa import Fitter

assert "cuda" not in LOADED_FAMILIES and "cpu" not in LOADED_FAMILIES, \
    LOADED_FAMILIES
for model, absent, present in (("pwa", "cuda_v4_pwa", "numpy_pwa"),
                               ("pwa_gen", "cuda_flat_pwa_gen_s0e",
                                "numpy_flat")):
    have = backends_for_model(model)
    assert absent not in have, (model, absent)
    assert present in have, (model, present)
    assert "cpu_v5_pwa" not in have

# `auto` must name only what is registered, on both models
for cfg, model in (("tests/config_pwa.yml", "pwa"),
                   ("tests/config_pwa_gen.yml", "pwa_gen")):
    f = Fitter(cfg, backend="auto")
    assert "cuda" not in f.backend.chosen and "cpu" not in f.backend.chosen

# a grouped objective has NO reference implementation — say so, do not hand
# `numpy_pwa` a kwarg it does not take (the TypeError used to come from
# create_backend, with no hint of the fix)
from tabpwa.backends import create_backend
f = Fitter("tests/config_pwa.yml", backend="numpy_pwa")
try:
    create_backend({"name": "auto", "resolution_size": 4}, f.kernel_config,
                   model="pwa")
except ValueError as exc:
    assert "resolution_size=4" in str(exc), exc
else:
    raise AssertionError("auto accepted a grouped objective with no backend")

# and a fit runs end to end on the reference
f = Fitter("tests/config_pwa.yml", backend="numpy_pwa")
x = f.initial_values(seed=1)
f.set_data(f.generate_toy(x, 400, seed=5))
f.set_phsp(f.generate_phsp(400, seed=6))
q, g = f.get_nll(x)
assert np.isfinite(q) and np.all(np.isfinite(g))
print("ok")
"""
    r = _run(code, ["tabpwa.cuda", "tabpwa.cpu"])
    assert r.returncode == 0, r.stderr[-2000:]
    assert "ok" in r.stdout


def test_is_absent_distinguishes_a_leftover_directory(monkeypatch):
    """A directory left behind after an uninstall imports as an EMPTY namespace
    package: that is an ABSENT family, and a narrow rule that called it broken
    made `import tabpwa` fail after a normal uninstall.  A real package whose
    submodule is missing stays BROKEN."""
    from tabpwa.backends import _families

    exc = ModuleNotFoundError("No module named 'tabpwa.cuda.backends'",
                              name="tabpwa.cuda.backends")

    class Empty:
        origin = None                       # namespace: a bare directory

    class Real:
        origin = "/site-packages/tabpwa/cuda/__init__.py"

    monkeypatch.setattr(_families.importlib.util, "find_spec",
                        lambda name: Empty())
    assert _families.is_absent(exc, "tabpwa.cuda.backends") is True
    monkeypatch.setattr(_families.importlib.util, "find_spec",
                        lambda name: Real())
    assert _families.is_absent(exc, "tabpwa.cuda.backends") is False

    # a missing PARENT is the vocabulary's absence, without a filesystem query
    parent = ModuleNotFoundError("No module named 'tabpwa.cuda'",
                                 name="tabpwa.cuda")
    assert _families.is_absent(parent, "tabpwa.cuda.backends") is True
    # unknown / empty names are never read as an absence
    assert _families.is_absent(ModuleNotFoundError("x"), "tabpwa.cuda") is False


def test_a_broken_core_module_is_not_an_absent_family():
    """A family that half-imports must RAISE.

    Measured before the rule was narrowed: blocking ``tabpwa.backends.cost_model``
    (which the flat CUDA shims import) left 16 pwa CUDA names REGISTERED while
    ``LOADED_FAMILIES`` reported cuda absent — a half-loaded family, and a
    silent NumPy downshift on a GPU box.
    """
    r = _run("import tabpwa\n", ["tabpwa.backends.cost_model"])
    assert r.returncode != 0
    assert "cost_model" in r.stderr, r.stderr[-2000:]


def test_a_broken_submodule_of_an_installed_family_raises():
    """`tabpwa.cuda.build` deleted: `import tabpwa` succeeds (the wrappers load
    it lazily), and the failure must surface at the GPU probe — not be read as
    "no CUDA on this box"."""
    code = """
import tabpwa
from tabpwa import Fitter
from tabpwa.backends import create_backend
f = Fitter("tests/config_pwa.yml", backend="numpy_pwa")
try:
    create_backend({"name": "auto"}, f.kernel_config, model="pwa")
except ModuleNotFoundError as exc:
    assert "build" in (exc.name or ""), exc
else:
    raise AssertionError("a broken CUDA family was read as absent")
print("ok")
"""
    r = _run(code, ["tabpwa.cuda.build"])
    assert r.returncode == 0, r.stderr[-2000:]
    assert "ok" in r.stdout


def test_one_family_present_keeps_the_other_absent():
    """A realistic split install: CUDA here, CPU not.  The absent member must
    stay out of the registry, and `auto` must still answer."""
    code = """
import tabpwa
from tabpwa import Fitter
from tabpwa.backends import LOADED_FAMILIES, backends_for_model, create_backend

assert "cuda" in LOADED_FAMILIES and "cpu" not in LOADED_FAMILIES, \
    LOADED_FAMILIES
have = backends_for_model("pwa")
assert "cpu_v5_pwa" not in have
assert "cuda_v5_pwa" in have and "cuda_v4_pwa" in have

f = Fitter("tests/config_pwa.yml", backend="numpy_pwa")
name = create_backend({"name": "auto"}, f.kernel_config, model="pwa").chosen
assert name in have, name
# a grouped objective either finds the CUDA leaf or names the reason
try:
    g = create_backend({"name": "auto", "resolution_size": 4},
                       f.kernel_config, model="pwa")
except ValueError as exc:
    assert "resolution_size=4" in str(exc), exc
else:
    assert g.chosen == "cuda_v5_pwa", g.chosen
print("ok")
"""
    r = _run(code, ["tabpwa.cpu"])
    assert r.returncode == 0, r.stderr[-2000:]
    assert "ok" in r.stdout


def test_a_missing_dependency_is_not_read_as_an_absent_family():
    """``cffi`` missing is a broken install: it must raise, not skip the family
    (and so silently fit on a CPU reference for a GPU box)."""
    code = """
import tabpwa
"""
    r = _run(code, ["cffi"])
    assert r.returncode != 0
    assert "cffi" in r.stderr, r.stderr[-2000:]


def test_this_tree_loads_both_families():
    """The bundled tree still registers everything (the default install)."""
    from tabpwa.backends import LOADED_FAMILIES, backends_for_model

    assert "cuda" in LOADED_FAMILIES and "cpu" in LOADED_FAMILIES
    assert "cuda_v4_pwa" in backends_for_model("pwa")
    assert "cuda_flat_pwa_gen_s0e2" in backends_for_model("pwa_gen")