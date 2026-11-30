"""The platform-wheel contract: what a ``tabpwa-cuda`` wheel may carry.

``release/build_cuda_wheel.py`` builds it; these gates cover everything that
needs no nvcc — the generated project (file list and tag), the manifest the
wheel ships, and the arch/toolkit rules.  The compile path is exercised by the
kernels' own fixtures.
"""
import hashlib
import importlib.util
import json
import pathlib
import re

from tabpwa.cuda import build as B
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
    W.wheel_project(proj, version="9.9.9", cudart="13",
                    plat="linux_x86_64", requires_python=">=3.10")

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
    # the .cu sources belong to the CORE wheel (a pinned dependency): two owners
    # of one path means uninstalling the split deletes them and leaves tabpwa
    # naming CUDA backends it can no longer build (measured)
    assert not [n for n in names if n.endswith(".cu")]
    meta = zipfile.ZipFile(wheel).read(
        next(n for n in names if n.endswith("METADATA"))).decode()
    assert "Name: tabpwa-cuda-cu13" in meta
    assert "Version: 9.9.9" in meta
    assert "Requires-Dist: tabpwa==9.9.9" in meta


def test_the_manifest_is_what_ensure_reads(tmp_path, monkeypatch):
    """The payload the script writes is accepted by ``shipped_lib``."""
    from tabpwa.cuda import build as B

    W = _script()
    (tmp_path / "libcuda_x.so").write_bytes(b"\x7fELF\x02\x01\x01" + b"\0" * 8)
    (tmp_path / "libcudart.so.13").write_bytes(
        b"\x7fELF\x02\x01\x01" + b"\0" * 8)
    blob = (tmp_path / "libcuda_x.so").read_bytes()
    rt = (tmp_path / "libcudart.so.13").read_bytes()
    payload = W.manifest_payload(
        cudart="13", sass=["sm_120"], ptx=["sm_120"], sources="dg",
        libs=["libcuda_x.so"], runtime="libcudart.so.13", rpath=["$ORIGIN"],
        files={"libcuda_x.so": {"sha256": hashlib.sha256(blob).hexdigest(),
                                "size": len(blob)},
               "libcudart.so.13": {"sha256": hashlib.sha256(rt).hexdigest(),
                                   "size": len(rt)}})
    (tmp_path / B.MANIFEST_NAME).write_text(json.dumps(payload))
    monkeypatch.setattr(B, "SCRIPT_DIR", str(tmp_path))
    monkeypatch.setattr(B, "_sources_digest", lambda: "dg")
    monkeypatch.setattr(B, "_gpu_compute_caps", lambda: ["12.0"])
    monkeypatch.setattr(B, "_runtime_loads", lambda path: True)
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


def test_only_origin_is_allowed(tmp_path):
    """A path-bearing entry is always an offender (it belongs to the builder),
    `$ORIGIN` is the ONE entry the kernels carry — and it must be the WHOLE
    entry: an EMPTY field (``$ORIGIN:``) makes the loader search the cwd."""
    W = _script()
    if not shutil.which("gcc") or not shutil.which("readelf"):
        pytest.skip("needs gcc and readelf")
    src = tmp_path / "x.c"
    src.write_text("int f(void){return 1;}\n")
    for i, rpath in enumerate(("/opt/nope", "$ORIGIN")):
        lib = tmp_path / f"x{i}.so"
        subprocess.run(["gcc", "-shared", "-fPIC", "-Wl,-rpath," + rpath,
                        "-o", str(lib), str(src)], check=True)
        bad = W.rpath_offenders([str(lib)])
        assert bad and bad[0][1] == rpath, (rpath, bad)
        if rpath == "$ORIGIN":
            # the VENDORED runtime is the one exception: NVIDIA ships it with
            # $ORIGIN, which is relocatable (measured)
            assert W.rpath_offenders([str(lib)], allow={"$ORIGIN"}) == []
            if not shutil.which("patchelf"):
                pytest.skip("needs patchelf for the empty-entry case")
            subprocess.run(["patchelf", "--set-rpath", "$ORIGIN:",
                            str(lib)], check=True)
            assert W.rpath_entries(str(lib)) == ["$ORIGIN", ""]
            assert W.rpath_entries(str(lib)) != ["$ORIGIN"]

def test_an_unreadable_binary_is_an_error_not_an_absence(tmp_path):
    """A probe that did not answer is not "no RPATH" (the GPU probe's rule)."""
    W = _script()
    if not shutil.which("readelf"):
        pytest.skip("needs readelf")
    with pytest.raises(RuntimeError):
        W.rpath_offenders([str(tmp_path / "missing.so")])


def test_the_staging_dir_cannot_be_the_cwd_or_the_sources(tmp_path):
    """`rmtree` runs on --out, so an empty path, the CWD or src/ is refused."""
    W = _script()
    for bad in ("", ".", "/"):
        with pytest.raises(ValueError):
            W.safe_out(bad)
    with pytest.raises(ValueError):
        W.safe_out(str(pathlib.Path(W.REPO) / "src" / "x"))
    for ancestor in (W.REPO, str(pathlib.Path(W.REPO).parent)):   # rmtree!
        with pytest.raises(ValueError):
            W.safe_out(ancestor)
    assert W.safe_out(str(tmp_path / "stage")) == str(tmp_path / "stage")


def test_the_generated_project_takes_the_core_python_floor(tmp_path):
    W = _script()
    proj = tmp_path / "p"
    W.wheel_project(proj, version="1.0", cudart="13", plat="linux_x86_64",
                    requires_python=">=3.12")
    assert 'requires-python = ">=3.12"' in (proj / "pyproject.toml").read_text()
    core = (pathlib.Path(W.REPO) / "pyproject.toml").read_text()
    m = re.search(r'requires-python\s*=\s*"([^"]+)"', core)
    assert m and W.core_requires_python() == m.group(1)   # no second copy


def test_the_manifest_records_the_toolkit():
    W = _script()
    p = W.manifest_payload(cudart="13", sass=["sm_120"], ptx=["sm_120"],
                           cuda="13.4", sources="dg", libs=["libcuda_x.so"],
                           files={"libcuda_x.so": {"sha256": "0" * 64,
                                                   "size": 4}})
    assert p["cuda"] == "13.4" and p["ptx"] == ["sm_120"]
    assert p["schema"] == 3 and p["files"]["libcuda_x.so"]["size"] == 4


def test_the_release_digest_matches_the_consumer(tmp_path):
    """`release/` re-implements the source digest; a drift would ship wheels that
    every box silently refuses."""
    W = _script()
    src = pathlib.Path(W.REPO) / "src" / "tabpwa" / "cuda"
    files = {p.name: str(p) for p in sorted(src.glob("kernels_*.cu"))}
    assert W._sources_digest(files) == B._sources_digest()


def test_patchelf_sets_origin_and_nothing_else(tmp_path):
    """The wheel's contract for a kernel: exactly one RPATH entry, `$ORIGIN`.
    patchelf REPLACES what the compiler injected (a conda gcc adds its own
    absolute one)."""
    W = _script()
    if not (shutil.which("gcc") and shutil.which("patchelf")
            and shutil.which("readelf")):
        pytest.skip("needs gcc, readelf and patchelf")
    src = tmp_path / "x.c"
    src.write_text("int f(void){return 1;}\n")
    lib = tmp_path / "x.so"
    subprocess.run(["gcc", "-shared", "-fPIC", "-Wl,-rpath,/opt/nope",
                    "-o", str(lib), str(src)], check=True)
    assert W.rpath_entries(str(lib)) == ["/opt/nope"]
    subprocess.run(["patchelf", "--set-rpath", "$ORIGIN", str(lib)], check=True)
    assert W.rpath_entries(str(lib)) == ["$ORIGIN"]
    assert W.rpath_offenders([str(lib)], allow={"$ORIGIN"}) == []
    assert W.rpath_offenders([str(lib)]) == [(str(lib), "$ORIGIN")]
