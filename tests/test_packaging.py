"""The package's declarations match its imports and its entry point.

An import added without a declared dependency fails here, a dependency only an
OPTIONAL backend needs must not sit in the base install, and the installed
console entry point must report the version.
"""

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import tabpwa

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "tabpwa"

#: top-level import name -> the distribution that provides it
_DIST = {
    "numpy": "numpy",
    "scipy": "scipy",
    "sympy": "sympy",
    "matplotlib": "matplotlib",
    "yaml": "pyyaml",
    "cffi": "cffi",
    "onnx": "onnx",
    "onnxruntime": "onnxruntime",
    "mpi4py": "mpi4py",
}


def _norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def _names(body):
    return {_norm(re.split(r"[<>=!~\[; ]", n.strip())[0])
            for n in re.findall(r'"([^"]+)"', body)}


def _tables():
    """(base dependencies, {extra: dependencies}) from pyproject."""
    text = (ROOT / "pyproject.toml").read_text()
    base = re.search(r"^dependencies = \[(.*?)^\]", text, re.S | re.M)
    assert base is not None, "pyproject has no [project] dependencies list"
    extras_text = re.search(r"^\[project\.optional-dependencies\]$(.*?)(?=^\[)",
                            text, re.S | re.M)
    assert extras_text is not None, "pyproject has no optional-dependencies"
    extras = {name: _names(body) for name, body
              in re.findall(r"^([A-Za-z0-9_-]+) = \[(.*?)\]",
                            extras_text.group(1), re.S | re.M)}
    return _names(base.group(1)), extras


def _third_party_imports():
    mods = set()
    for p in SRC.rglob("*.py"):
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, ast.Import):
                mods |= {a.name.split(".")[0] for a in n.names}
            elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
                mods.add(n.module.split(".")[0])
    return {m for m in mods
            if m not in sys.stdlib_module_names and m != "tabpwa"}


def _env():
    path = str(ROOT / "src")
    if os.environ.get("PYTHONPATH"):
        path += os.pathsep + os.environ["PYTHONPATH"]
    return dict(os.environ, PYTHONPATH=path)


def test_every_third_party_import_is_declared():
    base, extras = _tables()
    declared = set(base)
    for deps in extras.values():
        declared |= deps
    imports = _third_party_imports()
    unmapped = imports - set(_DIST)
    assert not unmapped, (
        f"src imports {sorted(unmapped)} with no distribution mapping — add it "
        f"to _DIST here and to pyproject.toml")
    missing = {_DIST[m] for m in imports} - declared
    assert not missing, (
        f"imported but declared nowhere in pyproject.toml: {sorted(missing)}")


def test_no_extra_repeats_a_base_dependency():
    """An extra is for what the base install does NOT already bring.

    The `cuda` extra repeated `cffi` (a base dependency, needed by the CPU
    kernels too) and was removed.
    """
    base, extras = _tables()
    assert "cffi" in base, "the CPU kernels load their .so through cffi"
    for name, deps in extras.items():
        assert not (deps & base), (name, sorted(deps & base))


def test_the_barrier_module_is_not_shadowed_by_its_function():
    """``tabpwa.bw_form_factor`` is the MODULE; the function is ``form_factor``."""
    import importlib

    mod = importlib.import_module("tabpwa.bw_form_factor")
    assert not callable(tabpwa.bw_form_factor)
    assert tabpwa.bw_form_factor is mod
    assert tabpwa.bw_form_factor.BarrierFactor is tabpwa.BarrierFactor
    assert tabpwa.form_factor is mod.form_factor


def test_the_transform_layer_is_a_leaf():
    """``tabpwa.param`` must not import another ``tabpwa`` module.

    It is the part that can be extracted as a standalone distribution, so the
    dependency direction is one-way: the tree imports it.  A relative import
    that leaves the package (``from ..x``) would couple it to a sibling, and an
    absolute ``tabpwa.*`` import would couple it to the tree.
    """
    offenders = []
    for p in sorted((SRC / "param").rglob("*.py")):
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, ast.Import):
                bad = [a.name for a in n.names
                       if a.name == "tabpwa" or a.name.startswith("tabpwa.")]
            elif isinstance(n, ast.ImportFrom):
                if n.level == 0 and n.module:
                    bad = [n.module] if (n.module == "tabpwa"
                                         or n.module.startswith("tabpwa.")) else []
                elif n.level > 1:
                    bad = [f"{'.' * n.level}{n.module or ''}"]
                else:
                    bad = []
            else:
                continue
            offenders += [f"{p.name}:{n.lineno}: {b}" for b in bad]
    assert not offenders, (
        "tabpwa.param is a leaf and must import no other tabpwa module:\n"
        + "\n".join(offenders))


def test_the_transform_layer_imports_without_the_host_package():
    """Extraction proof at IMPORT time: a blocker on ``tabpwa.*`` is never hit.

    The AST gate above catches a literal import that never runs; this catches
    what actually executes (a dynamic import would fail here).  ``src/tabpwa``
    is on ``sys.path`` in the child, so the subpackage is imported as a
    top-level package named ``param``.
    """
    code = (
        "import sys\n"
        "import os\n"
        "sys.path.insert(0, os.getcwd())   # survive -P / PYTHONSAFEPATH\n"
        "class _Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'tabpwa' or name.startswith('tabpwa.'):\n"
        "            raise ImportError('blocked: ' + name)\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Block())\n"
        "import param\n"
        "from param import ConstraintManager, BoundTransform, Transform\n"
        "assert 'tabpwa' not in sys.modules, sorted(sys.modules)\n"
        "print(param.__file__)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=SRC, env=_env(),
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-800:]
    assert Path(out.stdout.strip()).resolve() == (SRC / "param" / "__init__.py").resolve(), \
        out.stdout


def test_the_transform_layer_is_exported_through_the_package():
    """The public route is unchanged; the deep path is the package."""
    import tabpwa.param as P
    for name in ("Transform", "ConstraintManager", "CKProduct",
                 "BoundTransform", "transform_from_dict"):
        assert getattr(tabpwa, name) is getattr(P, name), name
    assert all(hasattr(tabpwa, n) for n in tabpwa.__all__), (
        [n for n in tabpwa.__all__ if not hasattr(tabpwa, n)])
    # The plugin lives outside the leaf, so this pins BOTH the export and the
    # `tabpwa/__init__.py` import that registers it.
    assert tabpwa.BWParamsTransform is tabpwa.param_plugins.BWParamsTransform


def test_the_package_ships_kernel_sources_not_binaries():
    """A built kernel cannot travel: the tag is ``py3-none-any``.

    The binary is keyed by the SOURCE plus the target arch and nvcc identity, so
    another machine cannot validate it, and a ``.hash`` whose ``.so`` is absent
    is never consulted.  Sources must ship (the key hashes them); prebuilt
    binaries belong to the PLATFORM wheel (``release/build_cuda_wheel.py``),
    not here and not in the AppImage — which is a dependency bundle only.
    """
    text = (ROOT / "pyproject.toml").read_text()
    block = re.search(r"^\[tool\.setuptools\.package-data\]$(.*?)(?=^\[|\Z)",
                      text, re.S | re.M)
    assert block is not None
    patterns = re.findall(r'"([^"]+)"', block.group(1))
    assert any(p.endswith(".cu") for p in patterns), patterns
    assert any(p.endswith(".c") for p in patterns), patterns
    assert not [p for p in patterns if p.endswith((".so", ".hash"))], patterns
    assert list(SRC.glob("cuda/*.cu")) and list(SRC.glob("cpu/*.c"))


def test_optional_backends_are_not_in_the_base_install():
    base, extras = _tables()
    assert "onnx" not in base and "onnxruntime" not in base
    assert {"onnx", "onnxruntime"} <= extras["onnx"]
    assert "onnxruntime-gpu" in extras["onnx-gpu"]
    assert "mpi4py" not in base
    assert "mpi4py" in extras["mpi"]


def test_the_package_imports_without_the_optional_backends():
    code = ("import sys; sys.modules['onnx'] = None; "
            "sys.modules['onnxruntime'] = None; "
            "import tabpwa; print(tabpwa.__version__)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=_env(),
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-800:]
    assert out.stdout.strip() == tabpwa.__version__


def test_the_onnx_backend_refuses_with_the_extra_named():
    code = ("import sys; sys.modules['onnxruntime'] = None\n"
            "from tabpwa.backends.onnx_backend import _ONNXBackendBase\n"
            "try:\n"
            "    _ONNXBackendBase()\n"
            "except RuntimeError as e:\n"
            "    print(e)\n")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=_env(),
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-800:]
    assert "tabpwa[onnx]" in out.stdout


def test_the_console_entry_point_reports_the_version(capsys):
    text = (ROOT / "pyproject.toml").read_text()
    assert "[project.scripts]" in text
    assert 'tabpwa = "tabpwa.__main__:main"' in text

    from tabpwa.__main__ import main
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"tabpwa {tabpwa.__version__}"
