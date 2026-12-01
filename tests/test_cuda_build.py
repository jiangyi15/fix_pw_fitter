"""``tabpwa.cuda.build`` — discovery, subset selection and incremental builds.

The builder is what stands between every CUDA backend and a missing ``.so``,
and it is invoked three ways: implicitly on import (``ensure``), by hand
(``python -m tabpwa.cuda.build``) and by the packaging scripts
(``build()``).  These tests pin the parts that are easy to get wrong and
cheap to check without nvcc.

Nothing here compiles a kernel: the selection / staleness logic is pure
filesystem work, and the compile path is covered by the kernels' own
fixtures (which rebuild through ``ensure`` on import).
"""
import os
import subprocess
import sys

import pytest

from tabpwa.cuda import build as B


# ── discovery (glob) ────────────────────────────────────────────────

def test_discovery_finds_every_kernel_source():
    """``kernels_*.cu`` -> ``libcuda_kernels_*.so``, sorted, one pair each."""
    found = B.variants()
    on_disk = sorted(f for f in os.listdir(B.SCRIPT_DIR)
                     if f.startswith("kernels_") and f.endswith(".cu"))
    assert on_disk, "no kernel sources found"
    assert [s for s, _l in found] == on_disk
    for src, lib in found:
        assert lib == "libcuda_" + os.path.splitext(src)[0] + ".so"
    # no duplicates, and the live view agrees with the import-time snapshot
    assert len({l for _s, l in found}) == len(found)
    assert [s for s, _ in B.VARIANTS] == [s for s, _ in found]


def test_discovery_is_live(tmp_path, monkeypatch):
    """A kernel added after import is picked up without a restart."""
    (tmp_path / "kernels_a.cu").write_text("// a")
    monkeypatch.setattr(B, "SCRIPT_DIR", str(tmp_path))
    assert [s for s, _ in B.variants()] == ["kernels_a.cu"]
    (tmp_path / "kernels_b.cu").write_text("// b")
    assert [s for s, _ in B.variants()] == ["kernels_a.cu", "kernels_b.cu"]


# ── subset selection ───────────────────────────────────────────────

def test_empty_selection_means_everything():
    assert B.select() == B.variants()
    assert B.select([]) == B.variants()
    assert B.select(("",)) == B.variants()


def test_substring_selection():
    """A bare word is a substring match — no wildcards needed."""
    got = {s for s, _l in B.select(["pwa_s0"])}
    assert got == {s for s, _l in B.variants() if "pwa_s0" in s}
    assert len(got) >= 3                       # s0e, flat, bw, bwt
    assert all("pwa_s0" in s for s in got)


def test_glob_selection():
    got = {s for s, _l in B.select(["kernels_v5_*"])}
    assert got and all(s.startswith("kernels_v5_") for s in got)
    # a pattern can also address the library name
    by_lib = {s for s, _l in B.select(["libcuda_kernels_v5_pwa_s0*"])}
    assert by_lib and all("pwa_s0" in s for s in by_lib)


def test_multiple_patterns_are_unioned():
    a = {s for s, _l in B.select(["pwa_s0c"])}
    b = {s for s, _l in B.select(["pwa_s0e"])}
    both = {s for s, _l in B.select(["pwa_s0c", "pwa_s0e"])}
    assert both == a | b
    assert a and b and not (a & b)


def test_unmatched_pattern_is_an_error():
    """A typo must not look like a successful no-op build."""
    with pytest.raises(ValueError, match="no kernel matches"):
        B.select(["there_is_no_such_kernel"])
    with pytest.raises(ValueError, match="no kernel matches"):
        B.select(["pwa_s0", "there_is_no_such_kernel"])    # one bad, one good


# ── incremental default ────────────────────────────────────────────

def test_staleness_matches_the_hash_bookkeeping():
    """``is_current`` agrees with what ``ensure`` would decide."""
    src, lib = B.variants()[0]
    tag = B.resolve_tag()
    lib_path = os.path.join(B.BUILD_DIR, B.lib_file_name(lib, tag))
    hash_path = B._hash_path(src, tag)
    current = B.is_current(src, lib)
    if current:
        assert os.path.exists(lib_path) and os.path.exists(hash_path)
        assert open(hash_path).read().strip() == B._build_key(src, tag,
                                                              B.find_nvcc())
    else:
        # either half missing, or the key really changed
        assert (not os.path.exists(lib_path)
                or not os.path.exists(hash_path)
                or open(hash_path).read().strip()
                != B._build_key(src, tag, B.find_nvcc()))


def test_a_missing_hash_file_makes_a_kernel_stale():
    """Deleting the companion hash forces a rebuild (``is_current`` False)."""
    src, lib = B.variants()[0]
    tag = B.resolve_tag()
    hash_path = B._hash_path(src, tag)
    if not os.path.exists(hash_path):
        pytest.skip("this kernel has no companion hash to remove")
    # a hash with the CURRENT key (the tree's own may predate a key change)
    saved = B._build_key(src, tag, B.find_nvcc())
    try:
        os.remove(hash_path)
        assert B.is_current(src, lib) is False
    finally:
        open(hash_path, "w").write(saved)
    assert B.is_current(src, lib) is True


def test_build_cli_lists_and_reports_status(capsys=None):
    """``--list`` prints one line per selected kernel and exits 0."""
    env = dict(os.environ)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = os.path.join(root, "src") + os.pathsep + \
        env.get("PYTHONPATH", "")
    r = subprocess.run([sys.executable, "-m", "tabpwa.cuda.build", "--list",
                        "pwa_s0"], capture_output=True, text=True, env=env,
                       timeout=300)
    assert r.returncode == 0, r.stderr[-800:]
    lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
    assert lines and all("libcuda_kernels_" in ln for ln in lines)
    assert all("pwa_s0" in ln for ln in lines)


def test_build_cli_rejects_an_unknown_kernel():
    env = dict(os.environ)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = os.path.join(root, "src") + os.pathsep + \
        env.get("PYTHONPATH", "")
    r = subprocess.run([sys.executable, "-m", "tabpwa.cuda.build", "--list",
                        "not_a_kernel"], capture_output=True, text=True,
                       env=env, timeout=300)
    assert r.returncode != 0
    assert "no kernel matches" in (r.stdout + r.stderr)


# ── the build does not compile the same file twice ─────────────────

def test_compiler_flags_are_probed_once():
    """The toolchain probe is cached, not re-run per kernel.

    It used to run ``detect_gcc_compat`` plus a validating probe compile on
    every ``ensure``, and the probe target was a *real kernel source* — so a
    two-kernel build compiled one of them twice and wasted ~10 s per kernel.
    """
    if B.find_nvcc() is None:
        pytest.skip("no nvcc")
    B._flags_cache = None
    first = B._compiler_flags()
    assert first and B._flags_cache is first
    again = B._compiler_flags()
    assert again is first                       # cached, no second probe


def test_set_arch_invalidates_the_cached_flags():
    if B.find_nvcc() is None:
        pytest.skip("no nvcc")
    try:
        B._flags_cache = None
        B._compiler_flags()
        assert B._flags_cache is not None
        B.set_arch("sm_86")
        assert B._flags_cache is None
        flags = B._compiler_flags()
        assert any("compute_86" in f for f in flags)
    finally:
        B.set_arch(None)


def test_force_reaches_ensure(tmp_path, monkeypatch):
    """``build(force=True)`` must compile even when the key matches.

    It did not: ``build`` called ``ensure`` without forwarding ``force``, so
    the ``--force`` flag printed a "rebuilding" pre-pass and then compiled
    nothing — a silent no-op that leaves a stale binary in place.
    """
    src, lib = B.variants()[0]
    calls = []

    def fake_build_one(src_name, out_file):
        calls.append(src_name)
        # write INSIDE tmp_path: this test must never touch a real .so
        open(os.path.join(str(tmp_path), os.path.basename(out_file)),
             "wb").write(b"#fake")
        return True

    monkeypatch.setattr(B, "BUILD_DIR", str(tmp_path))
    monkeypatch.setattr(B, "_build_one", fake_build_one)
    monkeypatch.setattr(B, "find_nvcc", lambda: "/usr/bin/true")
    monkeypatch.setattr(B, "_build_key", lambda *a, **k: "fixed-key")
    # redirect the library path into tmp_path as well
    monkeypatch.setattr(B, "SCRIPT_DIR", str(tmp_path))
    monkeypatch.setattr(B, "variants", lambda: [(src, lib)])
    monkeypatch.setattr(B, "select",
                        lambda pats=(), all_variants=None: [(src, lib)])

    assert B.build([src], force=True, quiet=True) is True
    assert calls == [src]
    calls.clear()
    assert B.build([src], force=True, quiet=True) is True   # forced again
    assert calls == [src]
    calls.clear()
    assert B.build([src], quiet=True) is True                # up to date now
    assert calls == []
    assert os.path.exists(os.path.join(str(tmp_path), lib))


def test_build_key_covers_the_target_architecture():
    """A native binary is not interchangeable with a fat one.

    Without the arch in the key, ``set_arch('sm_70,sm_75,sm_86')`` (what the
    AppImage scripts do) accepted the locally built ``sm_120`` cubins and
    packaged binaries that cannot load on the target machines.
    """
    if B.find_nvcc() is None:
        pytest.skip("no nvcc")
    tag = B.resolve_tag()
    try:
        B.set_arch("sm_75,sm_86")
        fat = B._build_key("kernels_v2.cu", tag, B.find_nvcc())
        B.set_arch("sm_89")
        other = B._build_key("kernels_v2.cu", tag, B.find_nvcc())
        B.set_arch(None)
        native = B._build_key("kernels_v2.cu", tag, B.find_nvcc())
    finally:
        B.set_arch(None)
    assert len({fat, other, native}) == 3
    assert B._arch_signature().startswith("auto:") or \
        B._arch_signature().startswith("arch:")


def test_nvcc_selection_prefers_an_explicit_toolkit(monkeypatch, tmp_path):
    """``TABPWA_NVCC`` / ``CUDA_HOME`` outrank ``PATH``.

    A project that pins a toolkit (CUDA 12 for ``sm_70`` support) must not be
    silently overridden by a newer nvcc earlier on ``PATH``.
    """
    fake = tmp_path / "bin" / "nvcc"
    fake.parent.mkdir()
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    monkeypatch.setenv("TABPWA_NVCC", str(fake))
    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "elsewhere"))
    cands = B._nvcc_candidates()
    assert cands[0] == str(fake)
    assert B.find_nvcc() == str(fake)


def test_nvcc_selection_looks_for_a_toolkit_that_has_the_arch(monkeypatch):
    """When ``--arch`` needs an SM the preferred nvcc lacks, pick one that has it.

    CUDA 13 dropped ``compute_70``; the resolved toolkit must then be the
    older one that still emits it, rather than failing.
    """
    modern = {"compute_75", "compute_86", "compute_120"}   # CUDA 13-ish
    legacy = {"compute_70", "compute_75", "compute_86"}    # CUDA 12-ish
    monkeypatch.setattr(B, "_nvcc_candidates", lambda: ["/n13/nvcc", "/n12/nvcc"])
    monkeypatch.setattr(B, "_supported_sms",
                        lambda n: modern if "n13" in n else legacy)
    monkeypatch.setattr(B, "_override_arch", None)
    assert B.find_nvcc() == "/n13/nvcc"          # no arch requested: preferred
    monkeypatch.setattr(B, "_override_arch", "sm_75")
    assert B.find_nvcc() == "/n13/nvcc"          # satisfiable by the preferred
    monkeypatch.setattr(B, "_override_arch", "sm_70")
    assert B.find_nvcc() == "/n12/nvcc"          # only the legacy one can


def test_detect_gcc_prefers_a_versioned_host_compiler(monkeypatch):
    """CUDA rejects FUTURE gcc majors, so gcc-13 must win over plain gcc 15."""
    monkeypatch.delenv("TABPWA_CC", raising=False)
    monkeypatch.delenv("CC", raising=False)
    monkeypatch.setattr("shutil.which",
                        lambda n: "/usr/bin/gcc-13" if n == "gcc-13" else
                        ("/usr/bin/gcc" if n == "gcc" else None))
    assert B.detect_gcc() == "/usr/bin/gcc-13"
    # and the conda-forge triple compiler is found when no versioned gcc exists
    monkeypatch.setattr("shutil.which",
                        lambda n: "/conda/bin/x86_64-conda-linux-gnu-g++"
                        if n == "x86_64-conda-linux-gnu-g++" else
                        ("/usr/bin/gcc" if n == "gcc" else None))
    assert B.detect_gcc() == "/conda/bin/x86_64-conda-linux-gnu-g++"


def test_set_arch_rejects_an_unsupported_sm():
    """A dropped architecture must fail loudly, not as 28 quiet FAILEDs.

    CUDA 13 no longer emits ``compute_70``; ``set_arch('sm_70,...')`` used to
    be accepted and every kernel then failed to compile.
    """
    if B.find_nvcc() is None:
        pytest.skip("no nvcc")
    supported = B._supported_sms(B.find_nvcc())
    if "compute_70" in supported:
        pytest.skip("this toolchain still supports sm_70")
    with pytest.raises(ValueError, match="not supported"):
        B.set_arch("sm_70")
    with pytest.raises(ValueError, match="not supported"):
        B.set_arch("sm_70,sm_75")
    # a supported one is accepted, and the override is restored afterwards
    B.set_arch("sm_75,sm_86")
    assert B._override_arch == "sm_75,sm_86"
    B.set_arch(None)
    assert B._override_arch is None


def test_the_build_dir_is_honoured(tmp_path, monkeypatch):
    """One directory holds the ``.hash`` companions (and the binaries)."""
    monkeypatch.setattr(B, "BUILD_DIR", str(tmp_path))
    p = B._hash_path("kernels_v2.cu", "")
    assert os.path.dirname(p) == str(tmp_path)
    assert p.endswith("kernels_v2.cu.hash")
    # a tag keeps its namespace inside the hash dir too
    pt = B._hash_path("kernels_v2.cu", "sm86")
    assert os.path.dirname(pt) == str(tmp_path)
    assert pt.endswith(".sm86.hash")


def test_importing_tabpwa_does_not_load_the_build_module():
    """`import tabpwa` must NOT pull `tabpwa.cuda.build`.

    `python -m tabpwa.cuda.build` executes that module as `__main__`; if the
    package had already imported it, runpy warns about the duplicate.  The ONE
    eager importer was `auto_backend`, which now imports it inside
    `cuda_state()`.  A SUBPROCESS on purpose: this session has the module
    loaded by other tests.
    """
    r = subprocess.run(
        [sys.executable, "-c",
         "import tabpwa, sys; print('tabpwa.cuda.build' in sys.modules)"],
        capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-800:]
    assert r.stdout.strip() == "False", r.stdout


def test_the_build_cli_does_not_warn_about_a_duplicate_module():
    """The documented entry point runs without runpy's duplicate warning.

    The child gets a CLEAN build environment (no `TABPWA_ARCH`/`TABPWA_LIB_TAG`/
    `TABPWA_NVCC`/`TABPWA_BUILD_DIR`/`TABPWA_CUDA_PTX`, no nvcc needed): `--list`
    only selects sources and compares build keys, and on a box where the arch
    probe cannot run `_build_key` degrades to "stale" rather than failing, so
    the exit status stays 0 either way.
    """
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("TABPWA_")}
    r = subprocess.run([sys.executable, "-m", "tabpwa.cuda.build", "--list"],
                       capture_output=True, text=True, timeout=600, env=env)
    assert r.returncode == 0, r.stderr[-800:]
    assert "found in sys.modules" not in r.stderr, r.stderr[-800:]


# ── prebuilt binaries (the platform-wheel path) ─────────────────────

DIGEST = "sources-digest"


BLOB = b"\x7fELF\x02\x01\x01" + b"\0" * 8


def _shipped(tmp_path, monkeypatch, *, libs=("libcuda_x.so",),
             sass=("sm_120",), ptx=("sm_120",), cudart="13", sources=DIGEST,
             caps=("12.0",), write_lib=True, rpath=("$ORIGIN",),
             runtime_record=True, runtime=None):
    ptx = () if ptx is False else ptx
    """A fake wheel: a lib, its cudart and a manifest, with SCRIPT_DIR -> tmp."""
    import hashlib
    import json

    if write_lib:
        (tmp_path / "libcuda_x.so").write_bytes(BLOB)
    files = {"libcuda_x.so": {"sha256": hashlib.sha256(BLOB).hexdigest(),
                              "size": len(BLOB)}}
    if cudart == "13":                  # cudart="99" models an incomplete wheel
        (tmp_path / "libcudart.so.13").write_bytes(BLOB)
        if runtime_record:
            files["libcudart.so.13"] = {
                "sha256": hashlib.sha256(BLOB).hexdigest(), "size": len(BLOB)}
    (tmp_path / B.MANIFEST_NAME).write_text(json.dumps({
        "schema": 3, "cudart": cudart, "sass": list(sass), "ptx": list(ptx),
        "sources": sources, "libs": list(libs),
        "runtime": runtime or "libcudart.so.%s" % cudart,
        "rpath": list(rpath) if rpath is not None else [],
        "files": files}))
    monkeypatch.setattr(B, "SCRIPT_DIR", str(tmp_path))
    monkeypatch.setattr(B, "_sources_digest", lambda: DIGEST)
    monkeypatch.setattr(B, "_gpu_compute_caps", lambda: list(caps))
    monkeypatch.setattr(B, "_runtime_loads", lambda path: True)


def test_a_shipped_binary_is_used_without_nvcc(tmp_path, monkeypatch):
    """The wheel path: no nvcc, no build — ``ensure`` returns the shipped file."""
    _shipped(tmp_path, monkeypatch)
    monkeypatch.setattr(B, "BUILD_DIR", str(tmp_path / "build"))
    monkeypatch.setattr(B, "find_nvcc", lambda: None)
    monkeypatch.setattr(B, "resolve_tag", lambda: "")

    def boom(*a, **k):
        raise AssertionError("compiled although a shipped binary matched")

    monkeypatch.setattr(B, "_build_one", boom)
    assert B.ensure("kernels_x.cu", "libcuda_x.so") == str(
        tmp_path / "libcuda_x.so")


def test_a_shipped_binary_needs_sass_or_ptx_for_the_device(tmp_path, monkeypatch):
    """SASS for the SM, or PTX whose VIRTUAL arch is <= it (JIT is forward-only)."""
    _shipped(tmp_path, monkeypatch, sass=("sm_75",), ptx=False)
    assert B.shipped_lib("libcuda_x.so") is None
    _shipped(tmp_path, monkeypatch, sass=("sm_75",), ptx=("sm_75",))
    assert B.shipped_lib("libcuda_x.so") == str(tmp_path / "libcuda_x.so")
    # a per-SM wheel built for sm_120 must NOT be accepted on sm_86: its PTX
    # is compute_120, which cannot JIT below CC 12.0
    _shipped(tmp_path, monkeypatch, sass=("sm_120",), ptx=("sm_120",),
             caps=("8.6",))
    assert B.shipped_lib("libcuda_x.so") is None
    _shipped(tmp_path, monkeypatch, sass=("sm_120",), ptx=("sm_120",),
             caps=("12.0",))
    assert B.shipped_lib("libcuda_x.so") == str(tmp_path / "libcuda_x.so")
    # a corrupt ptx entry is REFUSED, not a crash; the compute_ spelling works
    _shipped(tmp_path, monkeypatch, sass=("sm_120",), ptx=("nonsense",),
             caps=("8.6",))
    assert B.shipped_lib("libcuda_x.so") is None
    _shipped(tmp_path, monkeypatch, sass=("sm_120",), ptx=("compute_75",),
             caps=("8.6",))
    assert B.shipped_lib("libcuda_x.so") == str(tmp_path / "libcuda_x.so")


def test_an_explicit_arch_must_be_in_the_shipped_sass(tmp_path, monkeypatch):
    """``--arch`` is a BUILD TARGET: a wheel whose cubins are for another SM is
    not interchangeable with it (PTX is not a substitute), which is the very
    invariant ``_arch_signature`` exists for."""
    _shipped(tmp_path, monkeypatch, sass=("sm_120",), ptx=("sm_120",))
    monkeypatch.setattr(B, "_override_arch", "sm_120")
    assert B.shipped_lib("libcuda_x.so") == str(tmp_path / "libcuda_x.so")
    monkeypatch.setattr(B, "_override_arch", "sm_86")          # PTX is not it
    assert B.shipped_lib("libcuda_x.so") is None
    monkeypatch.setattr(B, "_override_arch", "sm_120,sm_86")
    assert B.shipped_lib("libcuda_x.so") is None
    _shipped(tmp_path, monkeypatch, sass=("sm_120", "sm_121"),
             ptx=("sm_120", "sm_121"))
    monkeypatch.setattr(B, "_override_arch", "compute_86")
    assert B.shipped_lib("libcuda_x.so") is None      # still not an sm_86 cubin
    monkeypatch.setattr(B, "_override_arch", "sm_120,sm_121")
    assert B.shipped_lib("libcuda_x.so") == str(tmp_path / "libcuda_x.so")


def test_a_truncated_or_non_elf_shipped_binary_is_refused(tmp_path, monkeypatch):
    """An interrupted copy leaves a zero-length file; the manifest must not
    hand it to `dlopen`."""
    _shipped(tmp_path, monkeypatch)
    (tmp_path / "libcuda_x.so").write_bytes(b"")
    assert B.shipped_lib("libcuda_x.so") is None
    (tmp_path / "libcuda_x.so").write_bytes(b"#" * len(BLOB))   # same size
    assert B.shipped_lib("libcuda_x.so") is None


def test_a_shipped_binary_needs_its_bundled_runtime(tmp_path, monkeypatch):
    """$ORIGIN finds the runtime NEXT TO the kernel, so an incomplete wheel (the
    manifest names a major the directory does not carry) must be refused."""
    _shipped(tmp_path, monkeypatch, cudart="99")
    assert B.shipped_lib("libcuda_x.so") is None


def test_a_manifest_without_the_rpath_or_runtime_record_is_refused(
        tmp_path, monkeypatch):
    """Both are part of schema 3: a wheel built without the patchelf step, or
    without vouching for its runtime, must not be trusted."""
    _shipped(tmp_path, monkeypatch, rpath=None)
    assert B.shipped_lib("libcuda_x.so") is None
    _shipped(tmp_path, monkeypatch, runtime_record=False)
    assert B.shipped_lib("libcuda_x.so") is None
    _shipped(tmp_path, monkeypatch, runtime="libcudart.so.12")   # disagrees
    assert B.shipped_lib("libcuda_x.so") is None


def test_a_shipped_binary_needs_a_runtime_that_actually_loads(
        tmp_path, monkeypatch):
    """Present + digest-correct is not enough: the runtime NEEDs the system
    libstdc++/libgcc, so it is probe-loaded once and refused when unusable."""
    import hashlib
    import json

    real = "/usr/lib/x86_64-linux-gnu/libm.so.6"   # any loadable ELF
    if not os.path.exists(real):
        pytest.skip("no libm to stand in for a runtime")
    real_load = B._runtime_loads
    _shipped(tmp_path, monkeypatch)                # patches _runtime_loads True
    monkeypatch.setattr(B, "_runtime_loads", real_load)
    monkeypatch.setattr(B, "_runtime_ok", {})

    def revouch(blob):
        (tmp_path / "libcudart.so.13").write_bytes(blob)
        m = json.loads((tmp_path / B.MANIFEST_NAME).read_text())
        m["files"]["libcudart.so.13"] = {
            "sha256": hashlib.sha256(blob).hexdigest(), "size": len(blob)}
        (tmp_path / B.MANIFEST_NAME).write_text(json.dumps(m))

    revouch(b"not a library")                      # digest OK, load fails
    assert B.shipped_lib("libcuda_x.so") is None
    monkeypatch.setattr(B, "_runtime_ok", {})
    revouch(open(real, "rb").read())               # a real ELF loads
    assert B.shipped_lib("libcuda_x.so") == str(tmp_path / "libcuda_x.so")


def test_sm_and_compute_spellings_are_one_build_key(monkeypatch):
    """`compute_86`/`86` and `sm_86` name one target, so they must not trigger a
    gratuitous rebuild (the build key stores the arch signature)."""
    if B.find_nvcc() is None:
        pytest.skip("no nvcc")
    tag = B.resolve_tag()
    keys = []
    try:
        for spelling in ("sm_86", "compute_86", "86"):
            B.set_arch(spelling)
            keys.append(B._build_key("kernels_v2.cu", tag, B.find_nvcc()))
    finally:
        B.set_arch(None)
    assert len(set(keys)) == 1, [B._arch_signature() for _ in keys]


def test_a_shipped_binary_cannot_outlive_its_sources(tmp_path, monkeypatch):
    _shipped(tmp_path, monkeypatch, sources="another-digest")
    assert B.shipped_lib("libcuda_x.so") is None


def test_a_partial_or_unreadable_manifest_is_ignored(tmp_path, monkeypatch):
    _shipped(tmp_path, monkeypatch, libs=("other.so",))
    assert B.shipped_lib("libcuda_x.so") is None          # not listed
    _shipped(tmp_path, monkeypatch)
    (tmp_path / "libcuda_x.so").unlink()
    assert B.shipped_lib("libcuda_x.so") is None          # listed but absent
    (tmp_path / B.MANIFEST_NAME).write_text("{not json")
    assert B.shipped_manifest() is None
    (tmp_path / B.MANIFEST_NAME).write_text('{"schema": 1}')
    assert B.shipped_manifest() is None      # the pre-digest schema


def test_is_current_sees_a_shipped_binary(tmp_path, monkeypatch):
    """``--list`` / ``build()`` must not call a wheel install stale."""
    _shipped(tmp_path, monkeypatch)
    monkeypatch.setattr(B, "BUILD_DIR", str(tmp_path / "build"))
    monkeypatch.setattr(B, "resolve_tag", lambda: "")
    assert B.is_current("kernels_x.cu", "libcuda_x.so") is True
    _shipped(tmp_path, monkeypatch, sources="another-digest")
    assert B.is_current("kernels_x.cu", "libcuda_x.so") is False


def test_without_a_binary_or_nvcc_the_failure_names_the_wheel(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(B, "SCRIPT_DIR", str(tmp_path))
    monkeypatch.setattr(B, "BUILD_DIR", str(tmp_path / "build"))
    monkeypatch.setattr(B, "find_nvcc", lambda: None)
    monkeypatch.setattr(B, "resolve_tag", lambda: "")
    assert B.ensure("kernels_x.cu", "libcuda_x.so") is None
    err = capsys.readouterr().err
    assert "tabpwa-cuda" in err and "nvcc" in err


# ── the artifact must not embed the checkout ───────────────────────

def test_the_compile_uses_a_relative_source_path(monkeypatch):
    """``__FILE__`` (every kernel's CUDA_CHECK message) must not carry the
    builder's path: an absolute one reached ``.rodata`` of the shipped binary,
    where ``strip`` cannot remove it (it is a real string, not debug info).
    The source is therefore passed by NAME, compiled with the package as cwd.
    """
    seen = {}

    class Done:
        returncode = 0
        stdout = stderr = ""

    def fake_run(cmd, **kw):
        seen["cmd"], seen["cwd"] = list(cmd), kw.get("cwd")
        with open(cmd[cmd.index("-o") + 1], "wb") as fh:   # the temp output
            fh.write(b"#fake")
        return Done()

    monkeypatch.setattr(B, "find_nvcc", lambda: "/usr/bin/true")
    monkeypatch.setattr(B, "_compiler_flags", lambda: ["cc"])
    monkeypatch.setattr(B.subprocess, "run", fake_run)
    assert B._build_one("kernels_x.cu", os.path.join("/tmp", "out.so")) is True
    assert seen["cmd"][-1] == "kernels_x.cu"          # a NAME, not a path
    assert os.path.abspath(seen["cwd"]) == os.path.abspath(B.SCRIPT_DIR)


# ── the release mechanism end to end (no nvcc needed) ──────────────


def test_a_manifest_package_builds_outside_itself(tmp_path, monkeypatch):
    """The `shipped=` wiring, not just the function: a package that carries a
    manifest resolves BUILD_DIR outside itself (a rebuild must not overwrite
    the wheel's own files)."""
    import importlib.util
    import shutil

    pkg = tmp_path / "site" / "tabpwa" / "cuda"
    pkg.mkdir(parents=True)
    shutil.copy(B.__file__, pkg / "build.py")
    (pkg / B.MANIFEST_NAME).write_text('{"schema": 3}')
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv("TABPWA_BUILD_DIR", raising=False)
    spec = importlib.util.spec_from_file_location("cudabuild_x", pkg / "build.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert os.path.realpath(mod.SCRIPT_DIR) == os.path.realpath(str(pkg))
    assert os.path.realpath(mod.BUILD_DIR) != os.path.realpath(str(pkg))
    assert str(tmp_path / "cache") in mod.BUILD_DIR


def test_a_built_kernel_gets_the_umask_mode(tmp_path, monkeypatch):
    """`mkstemp` is 0600 and the compiler keeps it: a built kernel must get the
    mode a direct compile gives, or a co-user of a shared BUILD_DIR cannot read
    (and so cannot dlopen) it."""
    out = tmp_path / "libx.so"

    class Done:
        returncode = 0
        stdout = stderr = ""

    def fake_run(cmd, **kw):
        with open(cmd[cmd.index("-o") + 1], "wb") as fh:
            fh.write(b"#fake")
        return Done()

    monkeypatch.setattr(B, "find_nvcc", lambda: "/usr/bin/true")
    monkeypatch.setattr(B, "_compiler_flags", lambda: ["cc"])
    monkeypatch.setattr(B.subprocess, "run", fake_run)
    assert B._build_one("kernels_x.cu", str(out)) is True
    assert out.stat().st_mode & 0o777 == 0o777 & ~B._umask()


def test_a_failed_compile_leaves_the_target_untouched(tmp_path, monkeypatch):
    """The compile is atomic: an interrupted/failed build must not truncate a
    file that `ensure` (or a manifest) would load."""
    out = tmp_path / "libx.so"
    out.write_bytes(b"SENTINEL")

    class R:
        returncode = 1
        stdout = stderr = "boom"

    monkeypatch.setattr(B, "find_nvcc", lambda: "/usr/bin/true")
    monkeypatch.setattr(B, "_compiler_flags", lambda: ["cc"])
    monkeypatch.setattr(B.subprocess, "run", lambda *a, **k: R())
    assert B._build_one("kernels_x.cu", str(out)) is False
    assert out.read_bytes() == b"SENTINEL"
    assert not [n for n in os.listdir(tmp_path) if n.endswith(".tmp")]


def test_a_local_build_wins_over_a_shipped_one(tmp_path, monkeypatch):
    """`ensure`'s precedence: a matching local build is native, so it is used
    even when a shipped manifest is present."""
    _shipped(tmp_path, monkeypatch)
    build = tmp_path / "build"
    build.mkdir()
    local = build / "libcuda_x.so"
    local.write_bytes(b"local")
    (build / "kernels_x.cu.hash").write_text("K")
    monkeypatch.setattr(B, "BUILD_DIR", str(build))
    monkeypatch.setattr(B, "resolve_tag", lambda: "")
    monkeypatch.setattr(B, "_hash_path",
                        lambda src, tag=None: str(build / "kernels_x.cu.hash"))
    monkeypatch.setattr(B, "_build_key", lambda *a, **k: "K")
    monkeypatch.setattr(B, "find_nvcc", lambda: None)
    assert B.ensure("kernels_x.cu", "libcuda_x.so") == str(local)


# ── the wheel's runtime mechanism end to end (no nvcc) ─────────────

def test_origin_resolves_the_bundled_runtime_from_any_cwd(tmp_path):
    """A stub with RPATH ``$ORIGIN`` and its runtime beside it loads from ANY
    working directory, with no preload and no LD_LIBRARY_PATH — the mechanism the
    wheel relies on (an EMPTY ENTRY such as `$ORIGIN:` would search the cwd
    instead, measured)."""
    import ctypes.util
    import shutil

    sys_py = "/usr/bin/python3"
    if not os.path.exists(sys_py) or not os.path.exists("/usr/bin/gcc"):
        pytest.skip("needs a system python3 and gcc")
    found = ctypes.util.find_library("cudart")
    if not found or not os.path.isfile(found):
        pytest.skip("no filesystem libcudart to link against")
    runtime = os.path.realpath(found)
    soname = ".".join(os.path.basename(runtime).split(".")[:3])   # .so.<major>
    src = tmp_path / "x.c"
    src.write_text("extern int cudaGetDeviceCount(int *);\n"
                   "int probe(void){int n = 0; cudaGetDeviceCount(&n); return n;}\n")
    lib = tmp_path / "libx.so"
    subprocess.run(["/usr/bin/gcc", "-shared", "-fPIC",
                    "-Wl,-rpath,$ORIGIN", "-o", str(lib), str(src),
                    "-L", os.path.dirname(runtime), "-l:" + soname], check=True)
    shutil.copyfile(runtime, tmp_path / soname)      # beside the kernel
    dyn = subprocess.run(["readelf", "-d", str(lib)],
                         capture_output=True, text=True).stdout
    assert "$ORIGIN" in dyn and "libcudart" in dyn

    code = ("import ctypes, sys\n"
            "h = ctypes.CDLL(sys.argv[1])\n"
            "h.probe.restype = ctypes.c_int\n"
            "print('probe', h.probe())\n")
    child = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    r = subprocess.run([sys_py, "-c", code, str(lib)], capture_output=True,
                       text=True, timeout=120, cwd="/tmp", env=child)
    assert r.returncode == 0, r.stderr[-1500:]
    assert "probe" in r.stdout, r.stdout
    # NEGATIVE control: the same stub without the runtime beside it must FAIL,
    # or this box resolves the soname by itself and the test proves nothing
    import shutil
    away = tmp_path / "away"
    away.mkdir()
    shutil.copyfile(lib, away / "libx.so")
    r2 = subprocess.run([sys_py, "-c", code, str(away / "libx.so")],
                        capture_output=True, text=True, timeout=120, cwd="/tmp",
                        env=child)
    if r2.returncode == 0:
        pytest.skip("this box resolves the soname through the default search "
                    "path; $ORIGIN cannot be isolated here")


def test_a_symlinked_kernel_finds_the_runtime_beside_the_real_file(
        tmp_path, monkeypatch):
    """`$ORIGIN` follows the name given to dlopen, so the returned path must be a
    spelling whose OWN directory holds the runtime — in both directions."""
    import hashlib
    import json

    real = tmp_path / "real"
    link = tmp_path / "link"
    real.mkdir()
    link.mkdir()
    (real / "libcuda_x.so").write_bytes(BLOB)
    (real / "libcudart.so.13").write_bytes(BLOB)
    __import__("os").symlink(real / "libcuda_x.so", link / "libcuda_x.so")
    files = {name: {"sha256": hashlib.sha256(BLOB).hexdigest(),
                    "size": len(BLOB)}
             for name in ("libcuda_x.so", "libcudart.so.13")}
    (link / B.MANIFEST_NAME).write_text(json.dumps({
        "schema": 3, "cudart": "13", "sass": ["sm_120"], "ptx": ["sm_120"],
        "sources": DIGEST, "libs": ["libcuda_x.so"],
        "runtime": "libcudart.so.13", "rpath": ["$ORIGIN"], "files": files}))
    monkeypatch.setattr(B, "SCRIPT_DIR", str(link))
    monkeypatch.setattr(B, "_sources_digest", lambda: DIGEST)
    monkeypatch.setattr(B, "_gpu_compute_caps", lambda: ["12.0"])
    monkeypatch.setattr(B, "_runtime_loads", lambda path: True)

    # the runtime is beside the REAL file: return the realpath
    assert B.shipped_lib("libcuda_x.so") == os.path.realpath(
        str(real / "libcuda_x.so"))
    # the runtime is beside the SYMLINK: return the given name
    (real / "libcudart.so.13").unlink()
    (link / "libcudart.so.13").write_bytes(BLOB)
    assert B.shipped_lib("libcuda_x.so") == str(link / "libcuda_x.so")
