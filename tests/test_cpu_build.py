"""The CPU build driver: one library per source, atomic, honest CLI.

These gates are about the ARTEFACT and the recipe, never about a kernel's
numbers: the CPU family's numeric contracts live in ``tests/_flat_compute.py``
(shared) and ``tests/test_cpu_*.py`` (per kernel).  What is pinned here is the
class of defect that shipped once — a loader naming a library the builder never
writes, with the hash still certifying the stale file as current.
"""
import importlib
import inspect
import os
import time

import pytest

from tabpwa.cpu import build as C

#: the module that loads each kernel source — every source must have one, and
#: every loader must ask for its source by NAME only.
LOADERS = {
    "tabpwa.cpu._v3": "kernels_cpu_v3.c",
    "tabpwa.cpu._pwa_s0c": "kernels_cpu_pwa_s0c.c",
    "tabpwa.cpu._pwa_v5": "kernels_cpu_pwa_v5.c",
    "tabpwa.cpu._kin": "kernels_cpu_kin.c",
    "tabpwa.cpu.flat_pwa_gen_backend": "kernels_cpu_flat_pwa_gen.c",
    "tabpwa.cpu.flat_pwa_gen_cached_backend":
        "kernels_cpu_flat_pwa_gen_cached.c",
    "tabpwa.cpu.flat_pwa_gen_cached2_backend":
        "kernels_cpu_flat_pwa_gen_cached2.c",
}

TINY = "int cpu_build_gate_fn(void) { return 1; }\n"


def _needs_gcc():
    if not C.detect_gcc():
        pytest.skip("no C compiler")


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """A private SCRIPT_DIR/BUILD_DIR with one trivial kernel source."""
    src = tmp_path / "src"
    out = tmp_path / "build"
    src.mkdir()
    out.mkdir()
    (src / "kernels_gate.c").write_text(TINY)
    monkeypatch.setattr(C, "SCRIPT_DIR", str(src))
    monkeypatch.setattr(C, "BUILD_DIR", str(out))
    monkeypatch.setattr(C, "_machine", None)
    return src, out


# ── one name per source ────────────────────────────────────────���─────────

def test_the_library_name_is_derived_from_the_source_alone():
    assert C.lib_name_for("kernels_cpu_v3.c") == "libcpu_kernels_cpu_v3.so"
    assert C.lib_name_for("kernels_flat_pwa_gen.c") == \
        "libcpu_kernels_flat_pwa_gen.so"
    # VARIANTS is the derivation itself — never a second spelling
    for src_name, lib_name in C.VARIANTS:
        assert lib_name == C.lib_name_for(src_name)
    assert len({lib for _src, lib in C.VARIANTS}) == len(C.VARIANTS)


def test_ensure_takes_no_library_name():
    """A second name for one source shares its hash; the API forbids it."""
    params = set(inspect.signature(C.ensure).parameters)
    assert params == {"src_name", "force"}, params


def test_every_loader_asks_for_its_source_by_name_only(monkeypatch):
    """`ensure(src)` at every call site: the NAME is never a loader's choice."""
    calls = []

    class _Stop(Exception):
        pass

    def fake(src_name, *args, **kwargs):
        calls.append((src_name, args, kwargs))
        raise _Stop

    monkeypatch.setattr(C, "ensure", fake)
    for module_name, expected in LOADERS.items():
        mod = importlib.import_module(module_name)
        if hasattr(mod, "_lib"):
            monkeypatch.setattr(mod, "_lib", None)      # force the build path
        with pytest.raises((_Stop, RuntimeError)):
            mod._load_lib()
        assert calls and calls[-1][0] == expected, (module_name, calls[-1:])
        _src, args, kwargs = calls[-1]
        assert args == () and kwargs == {}, (module_name, args, kwargs)
    # covered sources == built sources, both directions
    assert {s for s, _a, _k in calls} == {s for s, _l in C.VARIANTS}
    assert {s for s, _l in C.VARIANTS} == set(LOADERS.values())


def test_the_build_key_covers_the_flags(monkeypatch):
    """The recipe is part of the key: a flag change must rebuild."""
    monkeypatch.setattr(C, "_machine_signature", lambda: "cpu")
    src = C.VARIANTS[0][0]
    a = C._build_key(src, "", "gcc-x")
    monkeypatch.setattr(C, "COMPILE_FLAGS", C.COMPILE_FLAGS + ("-O2",))
    b = C._build_key(src, "", "gcc-x")
    assert a != b


# ── the artifact is written atomically ───────────────────────────────

def test_a_failed_build_leaves_the_previous_library_intact(sandbox):
    _needs_gcc()
    src, out = sandbox
    lib_path = C.ensure("kernels_gate.c")
    assert lib_path and os.path.isfile(lib_path)
    before = open(lib_path, "rb").read()
    key_before = C._state("kernels_gate.c", "")[2]

    (src / "kernels_gate.c").write_text("this is not C\n")
    assert C.ensure("kernels_gate.c") is None
    assert open(lib_path, "rb").read() == before      # not truncated/removed
    assert C._state("kernels_gate.c", "")[2] != key_before   # key moved on
    # and no private temp file survives either outcome
    assert not [n for n in os.listdir(out) if n.endswith(".tmp")]


def test_the_built_artifacts_get_the_umask_mode_not_0600(sandbox):
    """`mkstemp` creates 0600; a shared cache must stay readable."""
    _needs_gcc()
    umask = C._umask()
    lib_path = C.ensure("kernels_gate.c")
    hash_path = C._state("kernels_gate.c", "")[1]
    assert os.stat(lib_path).st_mode & 0o777 == 0o777 & ~umask
    assert os.stat(hash_path).st_mode & 0o777 == 0o666 & ~umask


def test_the_compile_uses_a_relative_source_path(sandbox, monkeypatch):
    """The source is passed by NAME with the package as cwd — the CUDA driver's
    rule, where a `__FILE__` would pick the checkout path up (the build key
    covers no path).  A binary-bytes assertion would NOT gate this: measured,
    no CPU kernel references `__FILE__`, so both spellings embed nothing."""
    seen = {}

    class Done:
        returncode = 0
        stdout = stderr = ""

    def fake_run(cmd, **kw):
        seen["cmd"], seen["cwd"] = list(cmd), kw.get("cwd")
        with open(cmd[cmd.index("-o") + 1], "wb") as fh:
            fh.write(b"#fake")
        return Done()

    _src, out = sandbox
    monkeypatch.setattr(C, "detect_gcc", lambda: "cc")
    monkeypatch.setattr(C.subprocess, "run", fake_run)
    assert C._build_one("kernels_gate.c", "libcpu_kernels_gate.so") is True
    assert seen["cmd"][-2] == "kernels_gate.c"          # a NAME, not a path
    assert seen["cmd"][-1] == "-lm"
    assert os.path.abspath(seen["cwd"]) == os.path.abspath(C.SCRIPT_DIR)
    assert os.path.isfile(os.path.join(out, "libcpu_kernels_gate.so"))


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
def test_an_unreadable_hash_is_stale_not_an_error(sandbox):
    """A co-user's / a root-owned hash must force a rebuild, never raise."""
    _needs_gcc()
    _src, _out = sandbox
    lib_path = C.ensure("kernels_gate.c")
    hash_path = C._state("kernels_gate.c", "")[1]
    os.chmod(hash_path, 0o000)
    try:
        assert C._state("kernels_gate.c", "")[3] == "stale"
        assert C.ensure("kernels_gate.c") == lib_path      # rebuilds
    finally:
        if os.path.exists(hash_path):
            os.chmod(hash_path, 0o600)


def test_a_successful_build_leaves_no_temp_file(sandbox):
    _needs_gcc()
    _src, out = sandbox
    assert C.ensure("kernels_gate.c")
    assert not [n for n in os.listdir(out) if n.endswith(".tmp")]


# ── incremental, forced, tagged, listed ──────────────────────────────

def test_the_build_is_incremental_unless_forced(sandbox, monkeypatch):
    _needs_gcc()
    real = C._build_one
    count = []

    def counting(*a, **k):
        count.append(1)
        return real(*a, **k)

    monkeypatch.setattr(C, "_build_one", counting)
    assert C.ensure("kernels_gate.c")
    assert len(count) == 1
    assert C.ensure("kernels_gate.c")                  # current: no rebuild
    assert len(count) == 1
    assert C.ensure("kernels_gate.c", force=True)
    assert len(count) == 2


def test_a_tagged_library_is_forced_too(sandbox, monkeypatch):
    """`--force` used to delete the UNTAGGED hash, so a tagged tree no-op'd."""
    _needs_gcc()
    _src, out = sandbox
    monkeypatch.setenv("TABPWA_LIB_TAG", "gate")
    lib_path = C.ensure("kernels_gate.c")
    assert os.path.basename(lib_path) == "libcpu_kernels_gate.gate.so"
    assert os.path.isfile(lib_path)
    mtime_before = os.stat(lib_path).st_mtime_ns
    time.sleep(0.01)
    assert C.ensure("kernels_gate.c", force=True) == lib_path
    assert os.stat(lib_path).st_mtime_ns > mtime_before


def test_status_reports_absent_stale_current(sandbox):
    _needs_gcc()
    src, _out = sandbox
    assert C._state("kernels_gate.c", "")[3] == "absent"
    C.ensure("kernels_gate.c")
    assert C._state("kernels_gate.c", "")[3] == "current"
    (src / "kernels_gate.c").write_text(TINY + "/* edit */\n")
    assert C._state("kernels_gate.c", "")[3] == "stale"


def test_the_cli_reports_and_refuses_a_typo(capsys):
    assert C.main(["--list"]) is True
    out = capsys.readouterr().out
    for src_name, _lib in C.VARIANTS:
        assert src_name in out
    assert C.main(["--list", "--destroy"]) is False
    assert "--destroy" in capsys.readouterr().err
