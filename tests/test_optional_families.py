"""The platform families are OPTIONAL imports: an install ships core alone.

Each family (``tabpwa.cuda``, ``tabpwa.cpu``) is imported by the backend
package only for the registrations its modules perform.  That is what lets a
family move to its own distribution while KEEPING the import path — the split
wheel ships ``tabpwa/cuda/`` and not the parent ``tabpwa/__init__.py`` (see
``_load_family``), so ``tabpwa.cuda.backends`` is the same module either way.
Its absence is not an error — ``auto`` then names leaves it can actually see.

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

assert LOADED_FAMILIES == [], LOADED_FAMILIES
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
    assert f.backend.chosen in backends_for_model(model), f.backend.chosen
    assert "cuda" not in f.backend.chosen and "cpu" not in f.backend.chosen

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