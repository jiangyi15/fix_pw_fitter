#!/usr/bin/env python3
"""Build the CPU shared libraries for tabpwa.

Usage:
    python -m tabpwa.cpu.build            # build what is stale
    python -m tabpwa.cpu.build --force    # rebuild every kernel
    python -m tabpwa.cpu.build --list     # what exists / what is stale

    from tabpwa.cpu.build import ensure
    ensure("kernels_cpu_v3.c")            # auto-update on import

Compiles ``kernels_<name>.c`` → ``libcpu_kernels_<name>.so`` via gcc
(-march=native — binaries are machine-specific!).  The library name comes from
ONE function (:func:`lib_name_for`), used by :data:`VARIANTS` and by every
backend loader, so a source cannot be built under a name nobody loads.  It was:
the v3 loader asked for ``libcpu_kernels_v3.so`` while this module built
``libcpu_kernels_cpu_v3.so``, and because the hash file is keyed by the SOURCE
the two artifacts shared it — so building the one nobody loads wrote the hash
that then certified the OTHER, unchanged binary as current (measured: after
``python -m tabpwa.cpu.build`` the loader returned a library older than the
source).

Variation-tag aware: the tag comes from ONE source — the ``TABPWA_LIB_TAG``
environment variable (or :func:`set_tag`); unset means the empty tag and the
plain library name.  Each tag gets its own library and hash file, and the hash
covers source + tag + compiler + flags + the resolved `-march=native` target,
so a shared disk never runs another machine's binary.
"""
import os, hashlib, platform, subprocess, sys, glob, tempfile

from tabpwa._builddirs import build_dir

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Binaries and their companions in ONE directory: an env pin of the build
# ROOT (``TABPWA_BUILD_DIR`` -> ``<root>/cpu``), else the package dir when it
# is writable, else a per-install cache laid out like the package
# (``<cache>/<install>/cpu``).  A wheel under site-packages is usually
# read-only.  See :mod:`tabpwa._builddirs`.  ``shipped`` stays False: a CPU
# binary is ``-march=native``, so there is nothing portable to ship.
BUILD_DIR = build_dir(SCRIPT_DIR)

#: The gcc flags every CPU kernel is built with.  ``-fno-tree-vectorize`` is
#: EXPLICIT, not probed: the probe that used to choose it could never succeed
#: (it passed the source and ``-o`` twice, so every probe was a duplicate-
#: symbol link error) and the fallback was what always ran.  Making it plain
#: text says what the shipped binaries were built with.  Dropping it is
#: measured BIT-IDENTICAL on the flat family (``Q``/``P``/``dck``/``dcoeff``/
#: ``dnorm`` exactly equal at rsize 1 and 17, two fixtures) and 4-14 % faster
#: there, but the other kernels' agreement floors are pinned to the scalar
#: build, so enabling auto-vectorization is a decision to measure per kernel
#: and take deliberately — never a side effect of a broken probe.  It is part
#: of the build key, so changing it rebuilds.
COMPILE_FLAGS = ('-shared', '-fPIC', '-O3', '-march=native', '-fopenmp',
                 '-fno-tree-vectorize')


def lib_name_for(src_name):
    """The ONE library a kernel source builds.

    ``kernels_cpu_v3.c`` → ``libcpu_kernels_cpu_v3.so``.  Loaders must not
    name their own file: two names for one source share one hash file, and
    the second name then binds whatever the first one built.
    """
    return "libcpu_" + os.path.splitext(src_name)[0] + ".so"


# Auto-discover all kernel source files: kernels_*.c → libcpu_kernels_*.so
VARIANTS = [(os.path.basename(c_path), lib_name_for(os.path.basename(c_path)))
            for c_path in sorted(glob.glob(os.path.join(SCRIPT_DIR,
                                                        "kernels_*.c")))]


def _hash_path(src_name, tag):
    """The hash companion of a source's (one) artifact."""
    return os.path.join(BUILD_DIR, src_name + (f".{tag}" if tag else "")
                        + ".hash")


_machine = None


def _machine_signature():
    """What ``-march=native`` RESOLVES TO here (part of the build key).

    The binaries are machine-specific and the cache may live on a SHARED home
    (a read-only install on a cluster), so a key over the source and the
    compiler alone would accept node A's binary on node B.  ``gcc -march=native
    -Q --help=target`` prints the resolved target options — the decision this
    cache stands for — and is stable for a given CPU + gcc (measured: 6 ms,
    byte-identical across runs), unlike the raw CPUID flag list, which churns
    with any kernel/microcode bit.
    """
    global _machine
    if _machine is None:
        gcc = detect_gcc()
        resolved = ""
        if gcc:
            r = subprocess.run([gcc, "-march=native", "-Q", "--help=target"],
                               capture_output=True, text=True)
            if r.returncode == 0:
                resolved = hashlib.sha256(r.stdout.encode()).hexdigest()
        _machine = "|".join([platform.machine() or "?", resolved])
    return _machine


def _build_key(src_name, tag, gcc_version):
    """Source + tag + compiler + FLAGS + MACHINE (``-native`` binaries)."""
    return hashlib.sha256(
        open(os.path.join(SCRIPT_DIR, src_name), 'rb').read()
        + (tag or "").encode() + gcc_version.encode()
        + " ".join(COMPILE_FLAGS).encode()
        + _machine_signature().encode()).hexdigest()


_override_tag = None


def set_tag(tag):
    """Override the variation tag (any string; ``""`` = plain names)."""
    global _override_tag
    _override_tag = tag


def resolve_tag():
    """The variation tag: ``set_tag()`` > ``TABPWA_LIB_TAG`` env > ``""``."""
    if _override_tag is not None:
        return _override_tag
    return os.environ.get("TABPWA_LIB_TAG", "")


def lib_file_name(lib_name, tag=None):
    """Library file name for the tag (``""`` keeps the plain name)."""
    if tag is None:
        tag = resolve_tag()
    stem, ext = os.path.splitext(lib_name)
    return f"{stem}.{tag}{ext}" if tag else lib_name


def detect_gcc():
    import shutil
    for ver in ['-14', '-13', '-12', '-11']:
        p = shutil.which(f'gcc{ver}')
        if p:
            return p
    p = shutil.which('gcc')
    return p


_umask_value = None


def _umask():
    """The process umask, read ONCE.

    ``os.umask(0)`` followed by a restore leaves a window in which a FORKED
    child (``shard``/``mpi_service``/``monitor`` all spawn one) inherits umask
    0 and keeps it for life, so the read is memoised instead of repeated — and
    there is nothing to gain from re-reading it: the build path never changes
    the umask.
    """
    global _umask_value
    if _umask_value is None:
        _umask_value = os.umask(0)
        os.umask(_umask_value)
    return _umask_value


def _build_one(src_name, lib_name):
    """Compile a single .c → .so, atomically.  Returns True on success.

    The compile writes a PRIVATE temporary name and ``os.replace``s it into
    place on success: a failed or KILLED build must never leave a truncated
    file where ``ensure`` will find it and call it current (the hash describes
    the source, not the bytes on disk).  The temporary file is chmodded to
    ``0777 & ~umask`` — the mode a direct gcc build gives — because ``mkstemp``
    creates 0600 and this directory may be a shared cache.

    The source is passed as a RELATIVE NAME with the package as cwd, exactly as
    the CUDA driver does — that is where a ``__FILE__`` would pick the checkout
    path up, and the build key covers no path.  MEASURED: the CPU kernels
    reference no ``__FILE__``, so neither spelling embeds the path and both give
    the same bytes today (``kernels_cpu_v3.c``: ``24763cfe…`` either way).  The
    rule is parity and a guard for the kernel that adds one, not a fix for a
    defect visible now.
    """
    gcc = detect_gcc()
    if not gcc:
        return False

    out_file = os.path.join(BUILD_DIR, lib_name)
    os.makedirs(BUILD_DIR, exist_ok=True)

    fd, tmp = tempfile.mkstemp(dir=BUILD_DIR, prefix="tmp", suffix=".tmp")
    os.close(fd)                        # gcc writes the path itself
    try:
        cmd = [gcc, *COMPILE_FLAGS, '-o', tmp, src_name, '-lm']
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=SCRIPT_DIR)
        if r.returncode != 0:
            print(f"CPU build FAILED for {lib_name}:", file=sys.stderr)
            print(r.stderr, file=sys.stderr)
            return False
        os.chmod(tmp, 0o777 & ~_umask())
        os.replace(tmp, out_file)
        return True
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _write_hash(hash_path, value):
    """Replace the hash file atomically (a torn write would read as stale)."""
    os.makedirs(BUILD_DIR, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=BUILD_DIR, prefix="tmp", suffix=".hash")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(value)
        os.chmod(tmp, 0o666 & ~_umask())    # mkstemp is 0600; shared cache
        os.replace(tmp, hash_path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _current_key(src_name, tag):
    gcc = detect_gcc()
    ver = (subprocess.run([gcc, '--version'], capture_output=True,
                          text=True).stdout if gcc else "nogcc")
    return _build_key(src_name, tag, ver)


def _state(src_name, tag):
    """``(lib_path, hash_path, key, state)`` — state per the hash on disk."""
    lib_path = os.path.join(BUILD_DIR, lib_file_name(lib_name_for(src_name), tag))
    hash_path = _hash_path(src_name, tag)
    key = _current_key(src_name, tag)
    if not os.path.exists(lib_path):
        return lib_path, hash_path, key, "absent"
    if os.path.exists(hash_path):
        try:
            stored = open(hash_path).read().strip()
        except OSError:                 # another user's / a root-owned cache
            stored = None
        if stored == key:
            return lib_path, hash_path, key, "current"
    return lib_path, hash_path, key, "stale"


def ensure(src_name, force=False):
    """Rebuild *src_name*'s library if its build key changed.

    The key covers the source, the tag, the compiler, the flags and the
    resolved `-march=native` target; ``force`` rebuilds anyway.  Returns the
    full path of the ready shared library, or None on failure.
    """
    tag = resolve_tag()
    lib_path, hash_path, current, state = _state(src_name, tag)
    if state == "current" and not force:
        return lib_path

    print(f"tabpwa CPU: rebuilding {os.path.basename(lib_path)} "
          f"({'not built yet' if state == 'absent' else 'build key changed'})")
    if not _build_one(src_name, os.path.basename(lib_path)):
        return None
    _write_hash(hash_path, current)
    return lib_path


def status():
    """``[(src_name, lib_path, state)]``, state in absent/stale/current."""
    tag = resolve_tag()
    rows = []
    for src_name, _lib in VARIANTS:
        lib_path, _hash_path_, _key, state = _state(src_name, tag)
        rows.append((src_name, lib_path, state))
    return rows


def build(force=False):
    """Build every discovered kernel.  Returns True if all succeeded."""
    all_ok = True
    tag = resolve_tag()
    for src_name, _lib in VARIANTS:
        lib_path, _hash, _key, state = _state(src_name, tag)
        name = os.path.basename(lib_path)
        if state == "current" and not force:
            print(f"  {name} ... up to date")
            continue
        print(f"  Building {name} ...", end=' ')
        sys.stdout.flush()
        ok = ensure(src_name, force=force)
        print("✓" if ok else "FAILED")
        all_ok = all_ok and bool(ok)
    return all_ok


def main(argv=None):
    """The CLI: stale by default, ``--force`` rebuilds, ``--list`` reports."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if '-h' in argv or '--help' in argv:
        print(__doc__.split("Usage:")[1].split("Compiles")[0].rstrip())
        return True
    flags = set(argv)
    unknown = flags - {'--force', '--list'}
    if unknown:
        print(f"tabpwa CPU build: unknown argument(s) {sorted(unknown)}; "
              f"known: --force, --list", file=sys.stderr)
        return False
    if '--list' in flags:
        rows = status()
        width = max((len(os.path.basename(p)) for _s, p, _st in rows), default=0)
        for src, lib_path, state in rows:
            print(f"  {os.path.basename(lib_path):<{width}}  {state:<7}  {src}")
        return True
    print(f"tabpwa CPU: {'rebuilding all' if '--force' in flags else 'updating'} "
          f"in {BUILD_DIR}")
    return build(force='--force' in flags)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
