#!/usr/bin/env python3
"""Build the platform wheel that SHIPS prebuilt CUDA kernels.

    python release/build_cuda_wheel.py --cudart 13 --plat linux_x86_64

What it does (see AGENTS, "Packaging: sources by default, binaries only in a
PLATFORM wheel"):

1. checks the toolkit really is the requested CUDA major and can emit every
   requested arch (cu13 cannot emit ``sm_70``; cu12 before 12.8 cannot emit
   ``sm_120``), and picks the default arch set from what it finds;
2. compiles every kernel into ``<proj>/src/tabpwa/cuda`` with PTX enabled and a
   ``-ccbin`` host compiler, then gives EVERY kernel ``RPATH $ORIGIN`` with
   ``patchelf`` — the loader then finds the bundled ``libcudart`` next to the
   kernel, at any cwd and on any machine.  ``patchelf --set-rpath`` REPLACES
   whatever the compiler injected (a conda gcc adds its own absolute
   ``-rpath``, measured; CUDA 12.9 cannot use the system gcc 15, so its builds
   use the conda gcc 14.3), and the check afterwards requires exactly one
   entry, ``$ORIGIN``;
3. copies the toolkit's ``libcudart.so.<major>`` beside the kernels (dynamic
   cudart: a cu12 binary NEEDs ``libcudart.so.12``, which the driver does not
   provide; every kernel's ``$ORIGIN`` finds it there) and writes
   ``.tabpwa_built.json`` (source digest, toolkit version, cudart major, SASS
   archs, PTX archs, libs, per-file sha256+size, the runtime and the rpath);
4. writes a pyproject whose wheel owns **``tabpwa.cuda`` only** — NOT the
   parent ``tabpwa/__init__.py`` (a second copy is overwritten on install and
   its uninstall deletes ``import tabpwa``, measured) — and runs ``pip wheel``.

Nothing here is imported by the package; the manifest is what ``ensure`` reads.
"""
import argparse
import hashlib
import ctypes
import os
import re
import shutil
import subprocess
import sys

# SASS for the parts this project actually runs on: V100 (70, cu12 only),
# T4/RTX (75), A100 (80), RTX 30/40 (86/89), H100 (90), B100/B200 (100),
# Blackwell consumer (120/121).  Anything newer JITs from the highest PTX
# <= its CC; PTX cannot substitute for an older device.
PREFERRED = ("sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100",
             "sm_120", "sm_121")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_NAME = "tabpwa-cuda-cu%d"
MANIFEST = ".tabpwa_built.json"


# ── toolkit facts ──────────────────────────────────────────────────
def toolkit_version(nvcc):
    """(major:str, full:str) from ``nvcc --version``."""
    r = subprocess.run([nvcc, "--version"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{nvcc} --version failed: {r.stderr.strip()[:300]}")
    m = re.search(r"release (\d+)\.(\d+)", r.stdout)
    if not m:
        raise RuntimeError(f"cannot read a CUDA release from:\n{r.stdout[-400:]}")
    return m.group(1), f"{m.group(1)}.{m.group(2)}"


def supported_archs(nvcc):
    """The ``sm_XX`` the toolkit can EMIT (``--list-gpu-arch``)."""
    r = subprocess.run([nvcc, "--list-gpu-arch"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[:300])
    out = []
    for token in r.stdout.split():
        m = re.match(r"compute_(\d+)$", token)
        if m:
            out.append("sm_" + m.group(1))
    return out


def default_archs(major, supported):
    """The widest set this toolkit can emit: sm_70 is cu12-only."""
    wanted = [a for a in PREFERRED if a != "sm_70" or major == "12"]
    return [a for a in wanted if a in supported]


def check_archs(archs, supported, nvcc):
    missing = [a for a in archs if a not in supported]
    if missing:
        raise ValueError(
            f"{nvcc} cannot emit {missing} (has: {', '.join(supported)}); "
            f"a cu13 toolkit dropped compute_70 — build the cu12 wheel with a "
            f"CUDA 12 toolkit instead")


# ── manifest / project ─────────────────────────────────────────────
def core_requires_python():
    """The core project's floor, read from its pyproject (one source)."""
    text = open(os.path.join(REPO, "pyproject.toml")).read()
    m = re.search(r'requires-python\s*=\s*"([^"]+)"', text)
    return m.group(1) if m else ">=3.10"


def safe_out(path):
    """The staging dir must be a NEW, disposable directory.

    ``rmtree`` runs on it, so an empty path, the CWD, ``/`` or anything under
    ``src/`` is refused rather than deleted.
    """
    if not str(path).strip():
        raise ValueError("--out must not be empty")
    out = os.path.realpath(path)
    if out in ("/", os.path.realpath(os.getcwd())):
        raise ValueError(f"--out {out!r} would delete the working directory")
    if os.path.isfile(out):
        raise ValueError(f"--out {out!r} is a file")
    # src/ is off limits in BOTH directions (a build there would ship itself);
    # the repo may not be CONTAINED (an ancestor would be rmtree'd), but an
    # --out inside it is the normal case
    src = os.path.realpath(os.path.join(REPO, "src"))
    if (out == src or os.path.commonpath([out, src]) == out
            or os.path.commonpath([out, src]) == src):
        raise ValueError(f"--out {out!r} touches the package sources")
    repo = os.path.realpath(REPO)
    if out == repo or os.path.commonpath([out, repo]) == out:
        raise ValueError(f"--out {out!r} would delete the checkout")
    return out


def manifest_payload(*, cudart, sass, ptx, cuda=None, sources, libs,
                     files=None, runtime=None, rpath=None):
    """``ptx`` is the list of VIRTUAL archs (spelled ``sm_X`` like ``sass``:
    a ``compute_120`` image only JITs on CC >= 12.0, so the consumer must be
    able to check it — see ``tabpwa.cuda.build._ptx_covers``).  ``runtime`` is
    the bundled ``libcudart`` NAME (it is in ``files`` too) and ``rpath`` the
    entry the kernels must carry."""
    payload = {"schema": 3, "cudart": str(cudart), "sass": list(sass),
               "ptx": sorted(ptx or ()), "sources": sources,
               "libs": sorted(libs), "files": dict(files or {}),
               "runtime": runtime or "libcudart.so.%s" % cudart,
               "rpath": list(rpath or ())}
    if cuda:
        payload["cuda"] = str(cuda)     # provenance: the toolkit it was built with
    return payload


def wheel_project(dest, *, version, cudart, plat, requires_python):
    """Write the split project (owns ``tabpwa.cuda``, never the parent)."""
    os.makedirs(dest, exist_ok=True)
    with open(os.path.join(dest, "pyproject.toml"), "w") as fh:
        fh.write(f'''[build-system]
requires = ["setuptools>=61"]
build-backend = "setuptools.build_meta"

[project]
name = "{PROJECT_NAME % int(cudart)}"
version = "{version}"
requires-python = "{requires_python}"
dependencies = ["tabpwa=={version}"]

[tool.setuptools]
# the wheel owns tabpwa.cuda and NOT the parent tabpwa/__init__.py
package-dir = {{"tabpwa.cuda" = "src/tabpwa/cuda"}}
packages = ["tabpwa.cuda"]

[tool.setuptools.package-data]
"tabpwa.cuda" = ["*.so", MANIFEST, "libcudart.so.*"]
'''.replace("MANIFEST", f'"{MANIFEST}"'))
    with open(os.path.join(dest, "setup.cfg"), "w") as fh:
        fh.write(f"[bdist_wheel]\nplat_name = {plat}\n")


_RPATH = re.compile(r"\((?:RPATH|RUNPATH)\)\s+Library (?:run)?[Rr]?path: "
                   r"\[([^\]]*)\]")


def rpath_entries(path):
    """The RPATH/RUNPATH entries of *path* (an empty list when it has none).

    EMPTY fields are kept on purpose: ``"$ORIGIN:"`` searches the current
    working directory, which is exactly what the caller must be able to see.
    """
    env = dict(os.environ, LC_ALL="C")      # the wording is localised otherwise
    try:
        r = subprocess.run(["readelf", "-d", path], capture_output=True,
                           text=True, env=env)
    except FileNotFoundError:
        raise RuntimeError("readelf not found — install binutils; the "
                           "RPATH invariant cannot be verified") from None
    if r.returncode != 0:
        # a probe that did not answer is NOT "no RPATH" (same rule the GPU
        # probe applies to nvidia-smi)
        raise RuntimeError(f"readelf -d {path} failed: "
                           f"{(r.stderr or r.stdout).strip()[:200]}")
    entries = []
    for line in r.stdout.splitlines():       # DT_RPATH and DT_RUNPATH, if both
        m = _RPATH.search(line)
        if m:
            entries.extend(m.group(1).split(":"))
    return entries


def rpath_offenders(paths, allow=()):
    """``(path, entry)`` for every RPATH/RUNPATH entry not in *allow*.

    A path-bearing entry is always an offender (conda's
    ``/home/.../envs/x/lib``, measured): the wheel resolves its runtime with
    ``$ORIGIN``, so any other entry either breaks on another machine or points
    somewhere the artifact does not own.
    """
    return [(p, entry) for p in paths
            for entry in rpath_entries(p) if entry not in allow]


def _sources_digest(sources):
    """The digest ``tabpwa.cuda.build._sources_digest`` computes at run time."""
    h = hashlib.sha256()
    for name in sorted(sources):
        h.update(name.encode())
        h.update(hashlib.sha256(open(sources[name], "rb").read())
                 .hexdigest().encode())
    return h.hexdigest()


# ── the build ──────────────────────────────────────────────────────
def build(args):
    # the build directory is resolved WHEN tabpwa.cuda.build is imported, so the
    # stage must be in the environment BEFORE the import — and it is the ROOT:
    # the family subdirectory (`cuda`) is appended to it.
    proj = safe_out(args.out)
    stage = os.path.join(proj, "src", "tabpwa", "cuda")
    if os.path.isdir(proj) and not args.keep:
        shutil.rmtree(proj)
    os.makedirs(stage, exist_ok=True)
    os.environ["TABPWA_BUILD_DIR"] = os.path.join(proj, "src", "tabpwa")
    os.environ["TABPWA_CUDA_PTX"] = "1"
    # a developer's A/B knob (TABPWA_NVCC_FLAGS / _SM120, per AGENTS) must not
    # silently become part of a published wheel
    for name in [k for k in os.environ
                 if k == "TABPWA_NVCC_FLAGS"
                 or k.startswith("TABPWA_NVCC_FLAGS_")]:
        del os.environ[name]
    # The kernels end up with exactly ONE RPATH entry, `$ORIGIN` (set with
    # patchelf after the build), so the loader finds the bundled libcudart
    # beside them.  The host compiler still matters: a conda gcc injects its own
    # absolute -rpath, which patchelf then REPLACES.
    flags = ""
    if args.ccbin:
        flags = f"-ccbin {args.ccbin} {flags}"
    os.environ["TABPWA_NVCC_FLAGS"] = " ".join(flags.split())
    if args.ccbin:
        # any detect_gcc_compat fallback must use the SAME clean compiler
        os.environ.setdefault("TABPWA_CC", args.ccbin)

    import tabpwa
    from tabpwa.cuda import build as B

    assert os.path.abspath(B.BUILD_DIR) == os.path.abspath(stage), (
        B.BUILD_DIR, stage)
    # the wheel must package THIS checkout's kernels, not an installed one
    if not os.path.samefile(B.SCRIPT_DIR,
                            os.path.join(REPO, "src", "tabpwa", "cuda")):
        raise SystemExit(f"tabpwa imports from {B.SCRIPT_DIR}, not this "
                         f"checkout — install with -e or set PYTHONPATH")

    nvcc = B.find_nvcc()
    if nvcc is None:
        raise SystemExit("no nvcc found — set TABPWA_NVCC or CUDA_HOME")
    major, full = toolkit_version(nvcc)
    if str(args.cudart) != major:
        raise SystemExit(
            f"the toolkit at {nvcc} is CUDA {full}, not CUDA {args.cudart}: "
            f"point CUDA_HOME/TABPWA_NVCC at a CUDA {args.cudart} toolkit")
    supported = supported_archs(nvcc)
    archs = (default_archs(major, supported) if args.archs == "auto"
             else [a.strip() for a in args.archs.split(",") if a.strip()])
    if not archs:
        raise SystemExit(f"no requested arch is in {nvcc}'s list: "
                         f"{', '.join(supported)}")
    check_archs(archs, supported, nvcc)
    B.set_arch(",".join(archs))
    B.set_tag("")
    if not B.build(force=True):
        raise SystemExit("kernel build failed")

    # the sources travel with the binaries (the digest is computed over them)
    sources = {}
    for src, _lib in B.variants():
        shutil.copyfile(os.path.join(B.SCRIPT_DIR, src),
                        os.path.join(stage, src))
        sources[src] = os.path.join(stage, src)

    # the EXPECTED set (what the sources build), not whatever the stage holds:
    # a --keep leftover from a renamed/deleted kernel must not ship
    libs = sorted(B.lib_file_name(lib) for _src, lib in B.variants())
    missing = [n for n in libs if not os.path.isfile(os.path.join(stage, n))]
    if missing:
        raise SystemExit(f"build did not produce: {missing}")
    for name in os.listdir(stage):
        path = os.path.join(stage, name)
        if name.endswith((".hash", ".tmp")):
            os.remove(path)                             # build bookkeeping
        elif (name.startswith(("libcuda_", "tmp")) and name.endswith(".so")
              and name not in libs):
            os.remove(path)                             # a --keep leftover
        elif (name.startswith("kernels_") and name.endswith(".cu")
              and name not in sources):
            os.remove(path)     # a stale source changes _sources_digest()

    cudart_so = f"libcudart.so.{major}"
    found = None
    for cand in (os.path.join(os.path.dirname(os.path.realpath(nvcc)), "..",
                              "lib64", cudart_so),
                 os.path.join(os.path.dirname(os.path.realpath(nvcc)), "..",
                              "lib", cudart_so)):
        if os.path.exists(cand):
            found = cand
            break
    if found is None:
        raise SystemExit(f"{cudart_so} not found beside {nvcc} — the wheel must "
                         f"carry it (dynamic cudart)")
    for name in os.listdir(stage):
        if (name.startswith("libcudart.so.") and name != cudart_so):
            os.remove(os.path.join(stage, name))        # a --keep leftover
    shutil.copyfile(os.path.realpath(found), os.path.join(stage, cudart_so))

    # EVERY binary the wheel will ship — including the vendored runtime, whose
    # own $ORIGIN is how NVIDIA ships it (and is relocatable)
    every = [os.path.join(stage, n) for n in os.listdir(stage)
             if n.endswith(".so") or n.startswith("libcudart.so.")]
    kernels = [p for p in every if os.path.basename(p).startswith("libcuda_")]
    # the kernels locate the bundled runtime with RPATH $ORIGIN — "next to me",
    # resolved at LOAD time from the object's own path, never a build path.
    # patchelf REPLACES whatever the host compiler injected (a conda gcc adds
    # its own absolute -rpath), so both toolchains end up identical.
    if shutil.which("patchelf") is None:
        raise SystemExit("patchelf is required to set RPATH $ORIGIN "
                         "(conda install patchelf)")
    for path in kernels:
        subprocess.run(["patchelf", "--set-rpath", "$ORIGIN", path], check=True)
    wrong = []
    for path in kernels:                # one readelf per kernel
        # rpath_entries keeps EMPTY fields: "$ORIGIN:" makes the loader search
        # the CURRENT WORKING DIRECTORY, so it must fail this check too
        entries = rpath_entries(path)
        if entries != ["$ORIGIN"]:
            wrong.append((path, entries))
    for path in [p for p in every if p not in kernels]:
        extra = [e for e in rpath_entries(path) if e != "$ORIGIN"]
        if extra:
            wrong.append((path, extra))
    if wrong:
        raise SystemExit(
            "RPATH is wrong (a kernel must carry exactly $ORIGIN, the vendored "
            "runtime at most $ORIGIN): "
            + "; ".join(f"{os.path.basename(p)} -> {r}" for p, r in wrong[:3]))
    # readelf cannot see a binary patchelf damaged while rewriting .dynamic, so
    # LOAD each kernel: $ORIGIN finds the runtime, and neither needs a driver
    # (cudart opens libcuda lazily, measured)
    for path in kernels:
        try:
            ctypes.CDLL(path)
        except OSError as exc:
            raise SystemExit(f"{os.path.basename(path)} does not load after "
                             f"patchelf: {exc}") from None

    files = {}
    for name in libs + [cudart_so]:
        blob = open(os.path.join(stage, name), "rb").read()
        files[name] = {"sha256": hashlib.sha256(blob).hexdigest(),
                       "size": len(blob)}
    payload = manifest_payload(
        cudart=major, sass=archs, ptx=archs,   # code=[sm, compute_sm] per arch
        cuda=full, sources=_sources_digest(sources), libs=libs, files=files,
        runtime=cudart_so, rpath=["$ORIGIN"])
    import json
    with open(os.path.join(stage, MANIFEST), "w") as fh:
        json.dump(payload, fh, indent=1, sort_keys=True)

    wheel_project(proj, version=tabpwa.__version__, cudart=major,
                  plat=args.plat, requires_python=core_requires_python())
    # setuptools reuses <proj>/build/lib and copies it without pruning: a stale
    # .so/.hash from an earlier run (with --keep) would ship in the new wheel
    shutil.rmtree(os.path.join(proj, "build"), ignore_errors=True)
    out = os.path.abspath(args.wheel_dir)
    os.makedirs(out, exist_ok=True)
    r = subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps",
                        "--no-build-isolation", "-w", out, proj])
    if r.returncode != 0:
        raise SystemExit("pip wheel failed")
    made = sorted(f for f in os.listdir(out) if f.endswith(".whl")
                  and f.startswith("tabpwa_cuda_cu"))
    print(f"\n{os.path.join(out, made[-1])}"
          if made else "\n(pip wheel produced no artifact?)")
    print(f"  cuda {full} | sass {','.join(archs)} | ptx {','.join(archs)} | "
          f"{len(libs)} libs | cudart {cudart_so}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cudart", default="13", choices=("12", "13"),
                    help="the CUDA major this wheel serves (must match the toolkit)")
    ap.add_argument("--archs", default="auto",
                    help="comma list, or 'auto' (widest the toolkit can emit)")
    ap.add_argument("--plat", default="linux_x86_64",
                    help="wheel platform tag (manylinux_2_28_x86_64 to publish)")
    ap.add_argument("--ccbin", default="/usr/bin/g++",
                    help="host compiler for nvcc (empty keeps its default); "
                         "patchelf normalises the RPATH either way")
    ap.add_argument("--out", default="build/cuda_wheel",
                    help="staging project directory")
    ap.add_argument("--wheel-dir", default="dist", help="where the .whl lands")
    ap.add_argument("--keep", action="store_true",
                    help="reuse the staging dir instead of clearing it")
    args = ap.parse_args(argv)
    build(args)


if __name__ == "__main__":
    main()