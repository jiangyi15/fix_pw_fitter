"""Where a build may write: an env root, the package dir, or a per-install cache.

The rule is one function (`tabpwa._builddirs.build_dir`), but it is the only
thing standing between a read-only install and a `PermissionError` at first
import, so its three branches and the env -> module wiring are gates here.
"""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_a_writable_package_dir_is_used_as_before(tmp_path, monkeypatch):
    """A checkout writes next to its sources — unchanged behaviour."""
    from tabpwa._builddirs import build_dir

    monkeypatch.delenv("TABPWA_BUILD_DIR", raising=False)
    assert build_dir(str(tmp_path)) == str(tmp_path)


def test_one_env_pin_is_a_root_and_keeps_the_family_layout(
        tmp_path, monkeypatch):
    """ONE variable (`TABPWA_BUILD_DIR`) is the ROOT; the family keeps its
    package subdirectory under it, so cuda and cpu never mix and there is no
    separate hash directory to set."""
    from tabpwa._builddirs import build_dir
    from tabpwa.cuda import build as B

    pkg = tmp_path / "site-packages" / "tabpwa" / "cuda"
    pkg.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("TABPWA_BUILD_DIR", "~/pinned")
    got = build_dir(str(pkg))
    assert got == str(tmp_path / "pinned" / "cuda")
    # the driver puts BOTH files there (same directory, no second knob)
    monkeypatch.setattr(B, "BUILD_DIR", got)
    assert B._hash_path("kernels_v2.cu", "") == str(
        tmp_path / "pinned" / "cuda" / "kernels_v2.cu.hash")


def test_a_readonly_package_dir_mirrors_the_layout_under_the_cache(
        tmp_path, monkeypatch):
    """A wheel under site-packages cannot be written: the build goes to
    `<cache>/<install>/cuda` — the package's OWN layout, with cuda and cpu in
    one bucket and another install in another."""
    if os.geteuid() == 0:
        pytest.skip("root can write any directory")
    from tabpwa._builddirs import build_dir, install_key

    root = tmp_path / "site-packages" / "tabpwa"
    (root / "cuda").mkdir(parents=True)
    (root / "cpu").mkdir()
    for d in (root / "cuda", root / "cpu"):
        d.chmod(0o500)
    monkeypatch.delenv("TABPWA_BUILD_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    try:
        got = build_dir(str(root / "cuda"))
        other = build_dir(str(root / "cpu"))
        elsewhere = build_dir(str(tmp_path / "other" / "cuda"))
    finally:
        for d in (root / "cuda", root / "cpu"):
            d.chmod(0o700)
    bucket = os.path.join(str(tmp_path / "cache"), "tabpwa",
                          install_key(str(root)))
    assert got == os.path.join(bucket, "cuda")
    assert other == os.path.join(bucket, "cpu")      # one root, two families
    assert os.path.dirname(elsewhere) != bucket      # another install


def test_a_shipped_install_is_never_built_into(tmp_path, monkeypatch):
    """A wheel's own `.so` must not be overwritten — or truncated by a failed
    compile while its manifest still points at it."""
    from tabpwa._builddirs import build_dir, install_key

    monkeypatch.delenv("TABPWA_BUILD_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    pkg = tmp_path / "site-packages" / "tabpwa" / "cuda"
    pkg.mkdir(parents=True)
    assert build_dir(str(pkg)) == str(pkg)        # writable, not shipped
    assert build_dir(str(pkg), shipped=True) == os.path.join(
        str(tmp_path / "cache"), "tabpwa", install_key(str(pkg.parent)), "cuda")


def test_an_explicit_pin_back_at_the_package_yields_to_the_cache(
        tmp_path, monkeypatch):
    """A shipped package is never built into in place, even when TABPWA_BUILD_DIR
    points back at it."""
    from tabpwa._builddirs import build_dir

    pkg = tmp_path / "site" / "tabpwa" / "cuda"
    pkg.mkdir(parents=True)
    monkeypatch.setenv("TABPWA_BUILD_DIR", str(pkg.parent))   # <root>/cuda == pkg
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    got = build_dir(str(pkg), shipped=True)
    assert os.path.realpath(got) != os.path.realpath(str(pkg))
    assert str(tmp_path / "cache") in got


def test_the_cache_root_honours_xdg(tmp_path, monkeypatch):
    from tabpwa._builddirs import cache_root

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert cache_root() == os.path.join(str(tmp_path), "tabpwa")


def test_the_build_modules_resolve_the_family_under_the_root(tmp_path):
    """The env -> module wiring (invisible to an in-process gate): with a
    pinned root the two families resolve to `<root>/cuda` and `<root>/cpu`."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("TABPWA_")}
    env["TABPWA_BUILD_DIR"] = str(tmp_path / "root")
    r = subprocess.run(
        [sys.executable, "-c",
         "import tabpwa.cuda.build as c, tabpwa.cpu.build as p\n"
         "print(c.BUILD_DIR)\nprint(p.BUILD_DIR)"],
        capture_output=True, text=True, cwd=ROOT, timeout=600, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip().splitlines() == [
        str(tmp_path / "root" / "cuda"), str(tmp_path / "root" / "cpu")]


def test_a_readonly_package_dir_still_builds(tmp_path):
    """The resolver's strings are not the contract — the BUILD is.

    A package dir that cannot be written must produce the `.so` AND its `.hash`
    in the cache.  (Without this, a missing `os.makedirs` or a hash written to
    the wrong directory passes every string-level gate.)
    """
    if os.geteuid() == 0:
        pytest.skip("root can write any directory")
    import shutil

    src = os.path.join(ROOT, "src", "tabpwa", "cpu")
    pkg = tmp_path / "site" / "tabpwa" / "cpu"
    pkg.mkdir(parents=True)
    for name in sorted(os.listdir(src)):
        if name == "build.py" or (name.startswith("kernels_")
                                  and name.endswith(".c")):
            shutil.copy(os.path.join(src, name), pkg / name)
    pkg.chmod(0o500)
    env = {k: v for k, v in os.environ.items() if not k.startswith("TABPWA_")}
    env["XDG_CACHE_HOME"] = str(tmp_path / "cache")
    env["CPU_BUILD_COPY"] = str(pkg / "build.py")
    code = (
        "import importlib.util, os\n"
        "spec = importlib.util.spec_from_file_location('cpub', os.environ['CPU_BUILD_COPY'])\n"
        "m = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(m)\n"
        "src, lib = m.VARIANTS[0]\n"
        "print('BUILD=' + m.BUILD_DIR)\n"
        "print('LIB=' + str(m.ensure(src, lib)))\n"
        "print('LIST=' + ','.join(sorted(os.listdir(m.BUILD_DIR))))\n")
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                           text=True, cwd=ROOT, timeout=600, env=env)
        listing = os.listdir(pkg)
    finally:
        pkg.chmod(0o700)
    assert r.returncode == 0, r.stderr[-2000:]
    got = dict(line.split("=", 1) for line in r.stdout.splitlines()
               if line.startswith(("BUILD=", "LIB=", "LIST=")))
    build_dir, lib_path = got["BUILD"], got["LIB"]
    built = got["LIST"].split(",")
    assert build_dir.startswith(str(tmp_path / "cache")), build_dir
    assert os.path.dirname(lib_path) == build_dir
    assert lib_path.endswith(".so")
    assert any(x.endswith(".hash") for x in built), built
    assert not any(x.endswith(".so") for x in listing), listing


def test_the_cpu_key_covers_the_machine(monkeypatch):
    """`-march=native` binaries are machine-specific and the cache can be on a
    SHARED home: the key must move when the CPU signature does."""
    from tabpwa.cpu import build as C

    src = C.VARIANTS[0][0]
    monkeypatch.setattr(C, "_machine_signature", lambda: "cpu-A")
    a = C._build_key(src, "", "gcc-x")
    monkeypatch.setattr(C, "_machine_signature", lambda: "cpu-B")
    b = C._build_key(src, "", "gcc-x")
    assert a != b
