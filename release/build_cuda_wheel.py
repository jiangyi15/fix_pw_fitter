#!/usr/bin/env python3
"""Build the platform wheel that SHIPS prebuilt CUDA kernels.

    python release/build_cuda_wheel.py --cudart 13 --plat linux_x86_64

What it does (see AGENTS, "Packaging: sources by default, binaries only in a
PLATFORM wheel"):

1. checks the toolkit really is the requested CUDA major and can emit every
   requested arch (cu13 cannot emit ``sm_70``; cu12 before 12.8 cannot emit
   ``sm_120``), and picks the default arch set from what it finds;
2. compiles every kernel into ``<proj>/src/tabpwa/cuda`` with PTX enabled and a
   CLEAN host compiler (``-ccbin``), then refuses to continue if any binary
   still carries an absolute RPATH — a conda gcc injects
   ``RPATH /home/<user>/miniconda3/envs/.../lib``, measured;
3. copies the toolkit's ``libcudart.so.<major>`` beside the kernels (dynamic
   cudart: a cu12 binary NEEDs ``libcudart.so.12``, which the driver does not
   provide; ``ensure`` PRELOADS it, so the binaries carry no RPATH) and writes
   ``.tabpwa_built.json`` (source digest, cudart major, SASS archs, PTX, libs);
4. writes a pyproject whose wheel owns **``tabpwa.cuda`` only** — NOT the
   parent ``tabpwa/__init__.py`` (a second copy is overwritten on install and
   its uninstall deletes ``import tabpwa``, measured) — and runs ``pip wheel``.

Nothing here is imported by the package; the manifest is what ``ensure`` reads.
"""
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys

PREFERRED = ("sm_70", "sm_75", "sm_86", "sm_89", "sm_120", "sm_121")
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
def manifest_payload(*, cudart, sass, ptx, sources, libs):
    """``ptx`` is the list of VIRTUAL archs (``compute_X``) the binaries carry:
    a ``compute_120`` image only JITs on CC >= 12.0, so the consumer must be
    able to check it (see ``tabpwa.cuda.build._ptx_covers``)."""
    return {"schema": 1, "cudart": str(cudart), "sass": list(sass),
            "ptx": sorted(ptx or ()), "sources": sources, "libs": sorted(libs)}


def wheel_project(dest, *, version, cudart, plat):
    """Write the split project (owns ``tabpwa.cuda``, never the parent)."""
    os.makedirs(dest, exist_ok=True)
    with open(os.path.join(dest, "pyproject.toml"), "w") as fh:
        fh.write(f'''[build-system]
requires = ["setuptools>=61"]
build-backend = "setuptools.build_meta"

[project]
name = "{PROJECT_NAME % int(cudart)}"
version = "{version}"
requires-python = ">=3.9"
dependencies = ["tabpwa=={version}"]

[tool.setuptools]
# the wheel owns tabpwa.cuda and NOT the parent tabpwa/__init__.py
package-dir = {{"tabpwa.cuda" = "src/tabpwa/cuda"}}
packages = ["tabpwa.cuda"]

[tool.setuptools.package-data]
"tabpwa.cuda" = ["*.cu", "*.so", MANIFEST, "libcudart.so.*"]
'''.replace("MANIFEST", f'"{MANIFEST}"'))
    with open(os.path.join(dest, "setup.cfg"), "w") as fh:
        fh.write(f"[bdist_wheel]\nplat_name = {plat}\n")


_RPATH = re.compile(r"\((?:RPATH|RUNPATH)\)\s+Library (?:run)?[Rr]?path: "
                   r"\[([^\]]*)\]")


def rpath_offenders(paths):
    """``(path, rpath)`` for every binary with ANY RPATH/RUNPATH.

    The artifact carries none: an RPATH holds the BUILDER's paths, so it either
    breaks on another machine (conda's ``/home/.../envs/x/lib``, measured) or
    pins the install location (``$ORIGIN`` is relocatable but still a decision
    the LOADER should not have to make — the bundled runtime is preloaded).
    """
    bad = []
    for p in paths:
        r = subprocess.run(["readelf", "-d", p], capture_output=True, text=True)
        for line in r.stdout.splitlines():
            m = _RPATH.search(line)
            if m:
                bad.append((p, m.group(1)))
    return bad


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
    proj = os.path.abspath(args.out)
    stage = os.path.join(proj, "src", "tabpwa", "cuda")
    if os.path.isdir(proj) and not args.keep:
        shutil.rmtree(proj)
    os.makedirs(stage, exist_ok=True)
    os.environ["TABPWA_BUILD_DIR"] = os.path.join(proj, "src", "tabpwa")
    os.environ["TABPWA_CUDA_PTX"] = "1"
    # NO RPATH of any kind: an RPATH holds the builder's paths, and the
    # bundled libcudart is PRELOADED by `ensure` instead (see
    # `tabpwa.cuda.build._preload_cudart`).  The clean host compiler matters
    # because a conda gcc injects its own absolute -rpath.
    flags = os.environ.get("TABPWA_NVCC_FLAGS", "")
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

    libs = sorted(n for n in os.listdir(stage) if n.startswith("libcuda_")
                  and n.endswith(".so"))
    if not libs:
        raise SystemExit("no libcuda_*.so was produced")
    for name in os.listdir(stage):                       # drop build bookkeeping
        if name.endswith(".hash"):
            os.remove(os.path.join(stage, name))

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
    shutil.copyfile(os.path.realpath(found), os.path.join(stage, cudart_so))

    bad = rpath_offenders([os.path.join(stage, n) for n in libs])
    if bad:
        raise SystemExit(
            "RPATH in the build (the wheel ships none): "
            + "; ".join(f"{os.path.basename(p)} -> {r}" for p, r in bad[:3])
            + " — a conda gcc adds its own; build with --ccbin /usr/bin/g++, "
              "or strip it with patchelf --remove-rpath")

    payload = manifest_payload(
        cudart=major, sass=archs, ptx=archs,   # code=[sm, compute_sm] per arch
        sources=_sources_digest(sources), libs=libs)
    import json
    with open(os.path.join(stage, MANIFEST), "w") as fh:
        json.dump(payload, fh, indent=1, sort_keys=True)

    wheel_project(proj, version=tabpwa.__version__, cudart=major,
                  plat=args.plat)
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
    print(f"  cuda {full} | archs {','.join(archs)} | ptx | "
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
                    help="host compiler for nvcc; /usr/bin/g++ avoids conda's "
                         "absolute RPATH (empty keeps the default)")
    ap.add_argument("--out", default="build/cuda_wheel",
                    help="staging project directory")
    ap.add_argument("--wheel-dir", default="dist", help="where the .whl lands")
    ap.add_argument("--keep", action="store_true",
                    help="reuse the staging dir instead of clearing it")
    args = ap.parse_args(argv)
    build(args)


if __name__ == "__main__":
    main()