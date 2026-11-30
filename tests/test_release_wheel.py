"""The platform-wheel contract: what a ``tabpwa-cuda`` wheel may carry.

``release/build_cuda_wheel.py`` builds it; these gates cover everything that
needs no nvcc — the generated project (file list and tag), the manifest the
wheel ships, and the arch/toolkit rules.  The compile path is exercised by the
kernels' own fixtures.
"""
import importlib.util
import json
import pathlib
import shutil
import subprocess
import sys
import zipfile

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _script():
    spec = importlib.util.spec_from_file_location(
        "build_cuda_wheel", ROOT / "release" / "build_cuda_wheel.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_wheel_owns_the_subpackage_and_not_the_parent(tmp_path):
    """The measured rule: a split wheel owns `tabpwa/cuda/` and NOT
    `tabpwa/__init__.py` (a second copy is overwritten on install and its
    uninstall deletes `import tabpwa`)."""
    W = _script()
    proj = tmp_path / "proj"
    stage = proj / "src" / "tabpwa" / "cuda"
    stage.mkdir(parents=True)
    (stage / "__init__.py").write_text("K = 1")
    (stage / "kernels_x.cu").write_text("// x")
    (stage / "libcuda_x.so").write_bytes(b"\x7fELF")
    (stage / W.MANIFEST).write_text("{}")
    (stage / "libcudart.so.13").write_bytes(b"\x7fELF")
    W.wheel_project(proj, version="9.9.9", cudart="13", plat="linux_x86_64")

    r = subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps",
                        "--no-build-isolation", "-w", str(tmp_path / "dist"),
                        str(proj)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    wheel = next((tmp_path / "dist").glob("*.whl"))
    assert wheel.name.endswith("-py3-none-linux_x86_64.whl"), wheel.name
    names = zipfile.ZipFile(wheel).namelist()
    assert "tabpwa/cuda/libcuda_x.so" in names
    assert "tabpwa/cuda/libcudart.so.13" in names
    assert "tabpwa/cuda/" + W.MANIFEST in names
    assert "tabpwa/__init__.py" not in names
    assert not [n for n in names if n.endswith(".hash")]
    meta = zipfile.ZipFile(wheel).read(
        next(n for n in names if n.endswith("METADATA"))).decode()
    assert "Name: tabpwa-cuda-cu13" in meta
    assert "Version: 9.9.9" in meta
    assert "Requires-Dist: tabpwa==9.9.9" in meta


def test_the_manifest_is_what_ensure_reads(tmp_path, monkeypatch):
    """The payload the script writes is accepted by ``shipped_lib``."""
    from tabpwa.cuda import build as B

    W = _script()
    (tmp_path / "libcuda_x.so").write_bytes(b"#fake")
    (tmp_path / "libcudart.so.13").write_bytes(b"#fake")
    payload = W.manifest_payload(cudart="13", sass=["sm_120"], ptx=["sm_120"],
                                 sources="dg", libs=["libcuda_x.so"])
    (tmp_path / B.MANIFEST_NAME).write_text(json.dumps(payload))
    monkeypatch.setattr(B, "SCRIPT_DIR", str(tmp_path))
    monkeypatch.setattr(B, "_sources_digest", lambda: "dg")
    monkeypatch.setattr(B, "_gpu_compute_caps", lambda: ["12.0"])
    assert B.shipped_lib("libcuda_x.so") == str(tmp_path / "libcuda_x.so")


def test_the_default_arch_set_follows_the_toolkit():
    """sm_70 is cu12-only and sm_120 needs 12.8+: the default is what the
    toolkit can actually emit, and asking for the impossible is an error."""
    W = _script()
    cu12 = W.default_archs("12", ["sm_70", "sm_75", "sm_86", "sm_89", "sm_120"])
    cu13 = W.default_archs("13", ["sm_75", "sm_86", "sm_89", "sm_120"])
    assert cu12[0] == "sm_70" and "sm_120" in cu12
    assert "sm_70" not in cu13
    with pytest.raises(ValueError, match="sm_70"):
        W.check_archs(["sm_70"], ["sm_75", "sm_86"], "nvcc")
    assert W.default_archs("12", ["sm_75"]) == ["sm_75"]


def test_any_rpath_is_an_error(tmp_path):
    """The wheel ships NO RPATH: an absolute one embeds the builder's prefix
    (measured: a conda gcc adds its own), and even `$ORIGIN` pins a loader
    decision the artifact does not need — the runtime is preloaded."""
    W = _script()
    if not shutil.which("gcc"):
        pytest.skip("no gcc to build a probe")
    src = tmp_path / "x.c"
    src.write_text("int f(void){return 1;}\n")
    for i, rpath in enumerate(("/opt/nope", "$ORIGIN")):
        lib = tmp_path / f"x{i}.so"
        subprocess.run(["gcc", "-shared", "-fPIC", "-Wl,-rpath," + rpath,
                        "-o", str(lib), str(src)], check=True)
        bad = W.rpath_offenders([str(lib)])
        assert bad and bad[0][1] == rpath, (rpath, bad)