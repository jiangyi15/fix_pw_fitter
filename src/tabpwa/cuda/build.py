#!/usr/bin/env python3
"""Build the CUDA shared libraries for tabpwa.

Usage:
    python -m tabpwa.cuda.build                # build what is STALE only
    python -m tabpwa.cuda.build --force        # rebuild all
    python -m tabpwa.cuda.build pwa_gen        # only matching kernels
    python -m tabpwa.cuda.build 'v5_*' --force # glob, forced
    python -m tabpwa.cuda.build --list         # show what is discovered
    python -m tabpwa.cuda.build --tag sm86     # build one variation
    python -m tabpwa.cuda.build --arch sm_70,sm_86   # fat binary

Auto-detects nvcc and required compiler flags.  Auto-discovers all
``kernels_*.cu`` files and builds each into a shared library named by
the machine's **variation tag**:

    tag "" (default)   -> lib<base>.so          (plain, backward compatible)
    tag "sm86"         -> lib<base>.sm86.so
    tag "sm70_sm86"    -> lib<base>.sm70_sm86.so

so one disk can carry binaries for several variations/machines side by
side; set TABPWA_LIB_TAG per machine (or --tag) to pick a variation,
leave it unset for the plain names.

The default is **incremental**, and there are THREE ways a kernel can be ready:
a LOCAL build whose build key matches (source, target arch, tag, nvcc version,
flags, schema) — native, so it wins; a binary SHIPPED beside the sources by a
platform wheel, used when this box can run it (source digest + per-file sha256,
the bundled runtime present, SASS for the device or a ``ptx`` arch <= it, and
``RPATH $ORIGIN`` finding that runtime next to the kernel); otherwise a
compile.  Nothing
changed and nothing shipped still costs milliseconds; ``--force`` rebuilds
unconditionally.  A package that carries a manifest is never built into in
place — the cache is used, so a wheel's own files are not overwritten.

The tag comes from ONE source: the ``TABPWA_LIB_TAG`` environment
variable (or ``--tag`` / :func:`set_tag`); unset means the empty tag
and plain library names.  The compile itself always targets the local
GPU (auto-detected arch flags), and each binary's companion hash file
covers source + tag + nvcc version + schema, so a different
toolchain under the same tag simply rebuilds.
"""
import os, re, fnmatch, hashlib, json, subprocess, sys, glob, tempfile

from tabpwa._builddirs import build_dir

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
KEY_SCHEMA = "tabpwa-kernel-v2"        # bump to invalidate every cache

#: The manifest a platform wheel ships beside its binaries.  Schema 3 requires
#: ``rpath ["$ORIGIN"]`` and the runtime's own record; 2 added the PTX arch list
#: and a sha256+size per library; 1 had a boolean and no integrity data.
#: Nothing was published under 1 or 2, so the bump rejects only our own builds.
MANIFEST_NAME = ".tabpwa_built.json"
MANIFEST_SCHEMA = 3

# Where the binaries AND their ``.hash`` companions go — one directory.
# ``TABPWA_BUILD_DIR`` is the ROOT (``<root>/cuda``); otherwise the PACKAGE
# directory when it is writable (a checkout: unchanged), else a per-install
# cache root laid out like the package (``<cache>/<install>/cuda``) — a
# wheel under site-packages is usually read-only, and a split family
# (``pip install tabpwa-cuda``) always is.  Not shared across machines: the
# key covers the nvcc identity, so a hash is cheap to lose and expensive to
# get wrong.  See ``tabpwa._builddirs``.
# a wheel install is NEVER built into in place: its own .so files would be
# overwritten (and a failed compile would truncate them under the manifest)
BUILD_DIR = build_dir(
    SCRIPT_DIR, shipped=os.path.exists(os.path.join(SCRIPT_DIR, MANIFEST_NAME)))


def _discover():
    """All kernel source files, by glob: ``kernels_*.cu`` -> ``lib<base>.so``.

    Re-run on demand (:func:`variants`) rather than frozen at import, so a
    newly added kernel is picked up without a process restart.
    """
    out = []
    for cu_path in sorted(glob.glob(os.path.join(SCRIPT_DIR, "kernels_*.cu"))):
        src_name = os.path.basename(cu_path)
        out.append((src_name,
                    "libcuda_" + os.path.splitext(src_name)[0] + ".so"))
    return out


#: Snapshot of the discovered kernels (kept for backward compatibility;
#: :func:`variants` is the live view).
VARIANTS = _discover()

def _normalise_arch(arch):
    """``compute_86`` and ``sm_86`` are ONE target (and one build key)."""
    if not arch:
        return ""
    out = []
    for part in str(arch).split(","):
        part = part.strip()
        if part.startswith("compute_"):
            part = "sm_" + part.split("_", 1)[1]
        elif part.isdigit():
            part = "sm_" + part          # "86" means sm_86 too
        if part:
            out.append(part)
    return ",".join(out)


_override_arch = _normalise_arch(os.environ.get("TABPWA_ARCH") or "") or None   # set via set_arch() or --arch
_override_tag = None    # set via set_tag() or --tag
_tag_cache = {}
_flags_cache = None     # compiler flag prefix, probed once (see _compiler_flags)
_flags_key = None       # (nvcc, arch) that prefix belongs to


def variants():
    """The kernels currently present on disk (``[(src_name, lib_name)]``)."""
    global VARIANTS
    VARIANTS = _discover()
    return VARIANTS


def select(patterns=(), all_variants=None):
    """Kernels matching any of *patterns* (fnmatch globs on the source name).

    An empty selection means **everything**, so ``select()`` and
    ``select([])`` are the same as no filter at all.  A pattern that matches
    nothing is an error rather than a silent no-op — a typo in
    ``python -m tabpwa.cuda.build pwa_genn`` should not look like success.

    Patterns are matched against the source name with and without the
    ``.cu`` suffix and against the library's base name, so ``pwa_gen``,
    ``kernels_v5_pwa_gen*`` and ``libcuda_kernels_v5_pwa_gen*`` all work.
    """
    items = list(all_variants if all_variants is not None else variants())
    pats = [p for p in patterns if p]
    if not pats:
        return items

    def _cands(src, lib):
        stem = os.path.splitext(src)[0]
        return (src, stem, lib, os.path.splitext(lib)[0])

    def _match(pat, cands):
        # A bare word is a SUBSTRING match, so ``pwa_gen`` finds
        # ``kernels_v5_pwa_gen_bw.cu`` without the caller having to know the
        # full name or type wildcards; anything with glob metacharacters is
        # used as given, which keeps ``v5_*`` / ``kernels_v3`` precise.
        if any(c in pat for c in "*?["):
            return any(fnmatch.fnmatchcase(c, pat) for c in cands)
        return any(pat in c for c in cands)

    chosen, unmatched = [], list(pats)
    for item in items:
        cands = _cands(*item)
        hit = [p for p in pats if _match(p, cands)]
        if hit:
            chosen.append(item)
            for p in hit:
                if p in unmatched:
                    unmatched.remove(p)
    if unmatched:
        raise ValueError(
            f"no kernel matches {unmatched}; available: "
            f"{sorted(s for s, _l in items)}")
    return chosen


# ── helpers ─────────────────────────────────────────────────────

def _cu_hash(src_name):
    """SHA-256 hex digest of a .cu source file."""
    path = os.path.join(SCRIPT_DIR, src_name)
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def _nvcc_candidates():
    """Every nvcc this machine can plausibly use, best guess first.

    Order matters: an explicit ``TABPWA_NVCC`` / ``CUDA_HOME`` outranks
    whatever happens to be on ``PATH``, because a project that pins a toolkit
    (e.g. CUDA 12 for ``sm_70`` support) must not be overridden by a newer
    one earlier in the environment.
    """
    import shutil
    out = []
    explicit = os.environ.get("TABPWA_NVCC")
    if explicit:
        out.append(explicit)
    for var in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(var)
        if root:
            out.append(os.path.join(root, "bin", "nvcc"))
    on_path = shutil.which("nvcc")
    if on_path:
        out.append(on_path)
    for root in ("/usr/local/cuda", "/usr/local/cuda-13.2",
                 "/usr/local/cuda-12.9", "/usr/local/cuda-12.0",
                 "/usr/local/cuda-11.8", "/opt/cuda"):
        out.append(os.path.join(root, "bin", "nvcc"))
    seen, uniq = set(), []
    for p in out:
        if p and p not in seen and os.path.exists(p):
            seen.add(p)
            uniq.append(p)
    return uniq


def find_nvcc():
    """The nvcc to compile with.

    ``TABPWA_NVCC`` > ``CUDA_HOME``/``CUDA_PATH`` > ``PATH`` > well-known
    prefixes.  If an explicit ``--arch`` was requested and the preferred
    toolchain cannot target it, the next candidate that CAN is used — a
    dropped architecture (CUDA 13 removed ``compute_70``) should select the
    toolkit that still supports it rather than fail.
    """
    cands = _nvcc_candidates()
    if not cands:
        return None
    if _override_arch:
        wanted = {"compute_" + s.strip().replace("sm_", "").replace(
            "compute_", "") for s in _override_arch.split(",") if s.strip()}
        for nvcc in cands:
            supported = _supported_sms(nvcc)
            if not supported or wanted <= supported:
                return nvcc
        # none can: return the preferred one and let validate_arch() explain
    return cands[0]


def detect_gcc():
    """A host compiler nvcc can actually use.

    Preference order: ``TABPWA_CC`` / ``CC`` env, then versioned system gccs
    (oldest first — CUDA rejects FUTURE gcc majors, so ``gcc-13`` is often the
    only usable one when the default is 15), then the conda-forge triple
    compiler (``x86_64-conda-linux-gnu-g++``, which is how a cu12 env ships a
    supported host compiler), then plain ``gcc``.
    """
    import shutil
    for var in ("TABPWA_CC", "CC"):
        p = os.environ.get(var)
        if p and os.path.exists(p):
            return p
    for ver in ['-14', '-13', '-12', '-11']:
        p = shutil.which(f'gcc{ver}')
        if p:
            return p
    for triple in ("x86_64-conda-linux-gnu", "x86_64-conda_cos6-linux-gnu"):
        p = shutil.which(f"{triple}-g++")
        if p:
            return p
    p = shutil.which('gcc')
    return p


def _supported_sms(nvcc):
    """The SM targets this nvcc can emit, best effort."""
    r = subprocess.run([nvcc, '--list-gpu-arch'], capture_output=True,
                       text=True)
    if r.returncode != 0:
        return set()
    return {ln.strip() for ln in r.stdout.split()
            if ln.strip().startswith("compute_")}


def validate_arch(nvcc=None):
    """Raise with a clear message when an explicit arch is not supported.

    A toolchain that dropped an architecture (CUDA 13 dropped ``compute_70``)
    used to surface as every kernel quietly printing ``FAILED``; the packaging
    script then shipped whatever binaries happened to be on disk.  This makes
    the mismatch a hard error at the point the arch is chosen.
    """
    if not _override_arch:
        return
    nvcc = nvcc or find_nvcc()
    if not nvcc:
        return
    supported = _supported_sms(nvcc)
    if not supported:
        return                      # older nvcc: cannot check, do not guess
    asked = ["compute_" + s.strip().replace("sm_", "").replace("compute_", "")
             for s in _override_arch.split(",") if s.strip()]
    missing = [a for a in asked if a not in supported]
    if missing:
        avail = ", ".join(sorted(supported, key=lambda s: int(s.split("_")[1])))
        raise ValueError(
            f"arch {', '.join(missing)} not supported by {nvcc} "
            f"(supported: {avail})")


def set_arch(arch):
    """Override GPU architecture for compilation.

    *arch* can be a single SM like ``"sm_86"`` or a comma-separated
    list like ``"sm_70,sm_86"``.  Each entry becomes a separate
    ``-gencode`` flag, producing a fat binary.

    Raises ``ValueError`` if the nvcc in use cannot target one of the
    requested architectures (see :func:`validate_arch`).
    """
    global _override_arch, _flags_cache, _flags_key
    _override_arch = _normalise_arch(arch) or None
    _flags_cache = None       # the arch flags are part of the prefix
    _flags_key = None
    _tag_cache.clear()
    validate_arch()


def set_tag(tag):
    """Override the variation tag (any string; ``""`` = plain names)."""
    global _override_tag
    _override_tag = tag
    _tag_cache.clear()


def cuda_hidden():
    """Whether ``CUDA_VISIBLE_DEVICES`` explicitly hides every device.

    Empty (or the legacy ``-1``) means the CUDA runtime sees no device, so a
    caller who asked for CPU-only must not be told the box has a GPU.
    """
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    return vis is not None and vis.strip() in ("", "-1")


def gpu_device_present():
    """Whether a device node says a GPU is here, whatever a probe reports.

    This is the discriminator between "no GPU" and "a probe that failed": the
    probe is not the fact, the device node is.  Shared with
    ``backends.auto_backend.cuda_state`` so the two probes never disagree —
    including an EXPLICIT hide, which answers "no device" before anything is
    probed.
    """
    import glob
    if cuda_hidden():
        return False
    return bool(glob.glob("/dev/nvidia[0-9]*"))


def _gpu_compute_caps():
    """``nvidia-smi``'s compute capabilities, or ``None`` when there is no GPU.

    NO deadline of its own: a probe that did not answer must not be read as
    "no GPU", because that silently builds for nvcc's default archs — and in
    :func:`_arch_signature` it would let a native binary look interchangeable
    with a fat one.  A MISSING ``nvidia-smi`` (or a failed query) with device
    nodes present RAISES, naming ``--arch``; with no device nodes it is a fact
    about the box (CPU-only) and ``None`` is the right answer.

    One entry per device, in ``nvidia-smi`` order; the FIRST is the device the
    build targets (and the one the key records).
    """
    try:
        r = subprocess.run(
            ['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'],
            capture_output=True, text=True)
    except FileNotFoundError as exc:
        if gpu_device_present():
            raise RuntimeError(
                "nvidia-smi is missing but /dev/nvidia* exists: cannot tell "
                "which SM to build for; pass --arch (or set TABPWA_ARCH)")
        return None
    except Exception as exc:
        if gpu_device_present():
            raise RuntimeError(
                f"the GPU arch probe failed ({type(exc).__name__}: {exc}); "
                f"pass --arch (or set TABPWA_ARCH) instead of guessing") from exc
        return None
    caps = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    if r.returncode != 0 or not caps:
        if gpu_device_present():
            raise RuntimeError(
                f"`nvidia-smi --query-gpu=compute_cap` returned "
                f"{r.returncode} with no usable output; pass --arch (or set "
                f"TABPWA_ARCH) instead of guessing")
        return None
    return caps


def _arch_flags(nvcc):
    """Auto-detect GPU compute capability from nvidia-smi.

    Falls back to sm_86 (Ampere+) with optional sm_70 (Volta) for
    CUDA < 13, when nvidia-smi is not available.
    """
    if _override_arch:
        sms = _override_arch.replace('compute_', 'sm_').split(',')
        flags = []
        for sm in sms:
            sm = sm.strip()
            flags.extend(['-gencode', f'arch=compute_{sm[3:]},{_code(sm)}'])
        return flags
    caps = _gpu_compute_caps()
    if caps:
        sm = 'sm_' + caps[0].replace('.', '')
        if _ptx_enabled():
            return [f'-gencode', f'arch=compute_{sm[3:]},{_code(sm)}']
        return [f'-arch={sm}']
    r = subprocess.run([nvcc, '--version'], capture_output=True, text=True)
    m = re.search(r'release (\d+\.\d+)', r.stdout)
    cuda_ver = float(m.group(1)) if m else 0
    flags = ['-gencode', f'arch=compute_86,{_code("sm_86")}']  # Ampere+
    if cuda_ver < 13:
        flags = ['-gencode', f'arch=compute_70,{_code("sm_70")}'] + flags
    return flags


def resolve_tag():
    """The variation tag (opaque string; ``""`` = plain library names).

    Purely label-based — NO device detection: ``set_tag()``/``--tag``
    wins, else the ``TABPWA_LIB_TAG`` environment variable, else
    ``""``.  (The compile flags still auto-target the local GPU; the
    tag only namespaces the produced files.)
    """
    key = (_override_tag, os.environ.get("TABPWA_LIB_TAG"))
    if key not in _tag_cache:
        if _override_tag is not None:
            _tag_cache[key] = _override_tag
        else:
            _tag_cache[key] = os.environ.get("TABPWA_LIB_TAG", "")
    return _tag_cache[key]


def lib_file_name(lib_name, tag=None):
    """Shared-library file name for a variation tag.

    ``tag=""`` keeps the plain name (backward compatible); a non-empty
    tag is inserted before the extension.
    """
    if tag is None:
        tag = resolve_tag()
    stem, ext = os.path.splitext(lib_name)
    return f"{stem}.{tag}{ext}" if tag else lib_name


def _hash_path(src_name, tag=None):
    if tag is None:
        tag = resolve_tag()
    if tag:
        return os.path.join(BUILD_DIR, f"{src_name}.{tag}.hash")
    return os.path.join(BUILD_DIR, src_name + ".hash")


def _target_sms():
    """The SM list this build targets, e.g. ``["sm_120"]`` or ``["sm_70","sm_86"]``."""
    sig = _arch_signature()
    if sig.startswith("arch:"):
        raw = sig[len("arch:"):]
    elif sig.startswith("auto:"):
        # auto:12.0 -> sm_120 (the signature stores the compute_cap string)
        raw = "sm_" + sig[len("auto:"):].replace(".", "")
    else:
        return []
    out = []
    for part in raw.replace(",", " ").split():
        part = part.strip()
        if part.startswith("compute_"):
            part = "sm_" + part[len("compute_"):]
        if part.startswith("sm_") and part[3:].isdigit():
            out.append(part)
    return out


def _env_flag_tokens(name):
    raw = os.environ.get(name, "")
    return [tok for tok in raw.split() if tok]


def _extra_flags(sms=None):
    """Environment-provided extra nvcc flags — the per-arch tuning hook.

    ``TABPWA_NVCC_FLAGS``      appended to EVERY kernel build;
    ``TABPWA_NVCC_FLAGS_<SM>`` appended only when that SM is targeted, so one
    tree can carry e.g. a V100 recipe and a consumer recipe::

        TABPWA_NVCC_FLAGS_SM70="-Xptxas -O3 -maxrregcount=48"
        TABPWA_NVCC_FLAGS_SM120="-Xptxas -O3"

    Both are part of the build key, so changing a flag rebuilds instead of
    silently reusing a binary built with the old ones.  There is no
    "magic" arch flag: the useful ones are register budgeting
    (``-maxrregcount`` / ``__launch_bounds__``) and ``-Xptxas -O3`` (the
    default) — pick them from a profile, not from taste.
    """
    if sms is None:
        sms = _target_sms()
    out = _env_flag_tokens("TABPWA_NVCC_FLAGS")
    for sm in sms:
        # both spellings, so TABPWA_NVCC_FLAGS_SM120 and _SM_120 work
        for name in (f"TABPWA_NVCC_FLAGS_{sm.upper()}",
                     f"TABPWA_NVCC_FLAGS_SM{sm[3:]}"):
            out.extend(_env_flag_tokens(name))
    return out


def _ptx_enabled():
    """``TABPWA_CUDA_PTX=1`` embeds PTX beside the SASS of every arch.

    Then one binary survives an SM bump by JIT (e.g. an ``sm_70`` build runs
    on an ``sm_120`` card), at the cost of JIT time on first use.  Off by
    default: a native build is what the fitter wants.
    """
    return os.environ.get("TABPWA_CUDA_PTX", "").strip().lower() in (
        "1", "true", "yes", "on")


def _code(sm):
    """The ``code=`` half of a ``-gencode`` pair (SASS, plus PTX when asked)."""
    return f"code=[{sm},compute_{sm[3:]}]" if _ptx_enabled() else f"code={sm}"


def _arch_signature():
    """The architecture the compile targets, as a stable string.

    Part of the build key: an `sm_120`-only binary is NOT interchangeable
    with a fat `sm_70,sm_75,sm_86` one, so a packaging run with
    ``set_arch(...)`` must not accept a previously built native binary (and
    vice versa).  Without this the AppImage build silently shipped
    locally-only cubins.
    """
    if _override_arch:
        return "arch:" + ",".join(
            s.strip() for s in _override_arch.split(",") if s.strip())
    # the SAME probe (and the same failure policy) the flags use: a key that
    # says "unknown" for a device the flags DID target would accept a binary
    # built for another SM
    caps = _gpu_compute_caps()
    if caps:
        return "auto:" + caps[0]
    return "auto:unknown"


_nvcc_versions = {}


def _nvcc_version(nvcc):
    """The toolkit version from ``nvcc --version``, cached per executable AND its
    mtime (a repointed ``/usr/local/cuda`` must not keep the old identity).

    ``--version`` costs ~20 ms and the build key needs it per kernel.
    """
    try:
        stamp = os.path.getmtime(nvcc)
    except OSError:
        stamp = 0
    key = (nvcc, stamp)
    if key not in _nvcc_versions:
        r = subprocess.run([nvcc, '--version'], capture_output=True, text=True)
        m = re.search(r"release (\d+\.\d+)", r.stdout or "")
        _nvcc_versions[key] = m.group(1) if m else "unknown"
    return _nvcc_versions[key]


def _build_key(src_name, tag, nvcc):
    """Digest of everything the binary depends on."""
    h = hashlib.sha256()
    h.update(open(os.path.join(SCRIPT_DIR, src_name), 'rb').read())
    h.update((tag or "").encode())
    h.update(KEY_SCHEMA.encode())
    # the target arch changes the cubin even for identical source
    flag_arch = None
    try:
        flag_arch = _arch_signature()
    except Exception:
        pass
    h.update((flag_arch or "").encode())
    # ... and so do the extra flags and the PTX choice (env-driven).  Mixed in
    # ONLY when set, so the default build keeps the historical key and an
    # existing binary is not invalidated by this hook merely existing.
    try:
        extra = " ".join(_extra_flags())
    except Exception:
        extra = ""
    if extra:
        h.update(("extra:" + extra).encode())
    if _ptx_enabled():
        h.update(b"ptx:1")
    if nvcc:
        h.update(_nvcc_version(nvcc).encode())
        h.update(nvcc.encode())
    return h.hexdigest()


def detect_gcc_compat(base, probe_file, probe_src):
    """Probe-compile; returns the extra flags needed (compiler fallbacks)."""
    extra = []
    r = subprocess.run(base + extra + ['-o', probe_file, probe_src],
                       capture_output=True, text=True)
    if r.returncode != 0:
        if 'unsupported' in r.stderr:
            extra.append('-allow-unsupported-compiler')
        gcc = detect_gcc()
        if gcc:
            extra.extend(['-ccbin', gcc])
    return extra


def _compiler_flags():
    """The nvcc flag prefix, with the compiler-compat probe done ONCE.

    ``detect_gcc_compat`` compiles a throwaway object to find out whether the
    system gcc needs ``-allow-unsupported-compiler`` / ``-ccbin``.  That is a
    property of the toolchain, not of the kernel, so it is probed once per
    process and cached; doing it per kernel cost two extra nvcc invocations
    (one of them compiling a whole unrelated kernel) on every rebuild.

    The cache key is the resolved nvcc plus the requested arch, so changing
    ``TABPWA_NVCC``/``CUDA_HOME`` or ``--arch`` mid-process cannot reuse
    flags that belong to another toolkit.
    """
    global _flags_cache, _flags_key
    nvcc = find_nvcc()
    if not nvcc:
        raise RuntimeError(
            "no nvcc found — set TABPWA_NVCC, CUDA_HOME or put nvcc on PATH")
    key = (nvcc, _override_arch or "", _arch_signature(),
           tuple(_extra_flags()), _ptx_enabled())
    if _flags_cache is not None and _flags_key == key:
        return _flags_cache
    base = [nvcc, '-shared', '-Xcompiler', '-fPIC', '-lcudart', '-lm', '-O2']
    base.extend(_arch_flags(nvcc))
    base.extend(_extra_flags())
    os.makedirs(BUILD_DIR, exist_ok=True)
    # any real source works as a probe; which one is irrelevant, the flags
    # are a property of the toolchain.  Resolve it BEFORE creating the
    # temp file, so an install with no .cu leaves nothing behind.
    probe_src = os.path.join(SCRIPT_DIR, VARIANTS[0][0])
    fd, probe_file = tempfile.mkstemp(dir=BUILD_DIR, suffix='_probe.so')
    os.close(fd)                    # nvcc writes the path itself
    try:
        _flags_cache = base + detect_gcc_compat(base, probe_file, probe_src)
        _flags_key = key
    finally:
        if os.path.exists(probe_file):
            os.remove(probe_file)
    return _flags_cache


# ── build one variant ───────────────────────────────────────────

_umask_value = None


def _umask():
    """The process umask, read ONCE (a set/restore races with a fork)."""
    global _umask_value
    if _umask_value is None:
        _umask_value = os.umask(0)
        os.umask(_umask_value)
    return _umask_value


def _build_one(src_name, out_file):
    """Compile a single .cu -> the (already tag-suffixed) out_file.

    The source is passed as a RELATIVE name and compiled with the package as
    cwd, so the ``__FILE__`` in every kernel's ``CUDA_CHECK`` message is
    ``kernels_x.cu`` — an absolute path would embed the builder's checkout in
    the shipped binary (measured: a conda/``nvcc`` build carried
    ``/home/<user>/github/.../kernels_x.cu`` in ``.rodata``).
    """
    if not find_nvcc():
        return False
    # compile to a PRIVATE temp name and rename on success: a failed or
    # interrupted build must never leave a truncated file where `ensure` (or a
    # wheel's manifest) will find and load it, and two processes building the
    # same kernel must not write the same path
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(out_file) or ".",
                               prefix="tmp", suffix=".tmp")
    os.close(fd)                        # nvcc writes the path itself
    try:
        cmd = _compiler_flags() + ['-o', tmp, src_name]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=SCRIPT_DIR)
        if r.returncode != 0:
            print(f"\n  nvcc failed on {src_name}:\n{r.stderr[-2000:]}",
                  file=sys.stderr)
            return False
        # mkstemp is 0600 and the compiler's output keeps it, which leaves a
        # built kernel unreadable (so unloadable) to a co-user of a shared
        # BUILD_DIR/cache; give it the mode a direct compile would.
        os.chmod(tmp, 0o777 & ~_umask())
        os.replace(tmp, out_file)
        return True
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# ── public API ──────────────────────────────────────────────────

def ensure(src_name, lib_name, force=False):
    """Rebuild the tagged *lib_name* if the build key changed.

    The key covers the .cu source, the target architecture, and the variation
    identity (tag + nvcc version + schema), so a shared disk never accepts
    another machine's binary.  ``lib_name`` is the BASE name; the actual file
    is :func:`lib_file_name` of it (plain name for the default tag).

    Resolution is THREE steps: a LOCAL build whose key matches (a native
    binary), then a binary SHIPPED beside the sources that this box can run
    (:func:`shipped_lib` — a platform wheel needs no nvcc), then a build.
    ``force=True`` skips both checks and always recompiles.

    Returns the full path of the ready shared library, or None on failure.
    """
    nvcc = find_nvcc()
    tag = resolve_tag()
    lib_path = os.path.join(BUILD_DIR, lib_file_name(lib_name, tag))
    hash_path = _hash_path(src_name, tag)

    if not force:
        if os.path.exists(lib_path) and os.path.exists(hash_path):
            try:
                stored = open(hash_path).read().strip()
            except OSError:
                stored = None
            # a LOCAL build wins: it was compiled for this machine's SM
            if (stored is not None
                    and stored == _build_key(src_name, tag, nvcc)):
                return lib_path
        shipped = shipped_lib(lib_file_name(lib_name, tag))
        if shipped is not None:
            return shipped

    if nvcc is None:
        print(f"tabpwa CUDA: {lib_file_name(lib_name, tag)} has no usable "
              f"built or shipped binary here, and no nvcc was found — install "
              f"the matching tabpwa-cuda wheel (cu12/cu13), or a CUDA toolkit",
              file=sys.stderr)
        return None

    print(f"tabpwa CUDA: rebuilding {os.path.basename(lib_path)} "
          f"(no matching build)")
    os.makedirs(BUILD_DIR, exist_ok=True)   # a cache dir may not exist yet
    if _build_one(src_name, lib_path):
        open(hash_path, 'w').write(_build_key(src_name, tag, nvcc))
        return lib_path
    return None


# ── prebuilt binaries shipped with the package ─────────────────────
#
# A PLATFORM wheel (`tabpwa-cuda-cu12` / `-cu13`) carries the compiled `.so`
# files, the matching `libcudart.so.<major>` and a manifest beside them.  The
# BUILD KEY cannot validate those (it names the BUILDER's nvcc), so the manifest
# is its own provenance record: the sources it was built from, the CUDA major it
# needs, and the SASS archs (plus PTX) it contains.  `ensure` prefers a LOCAL
# build whose key matches (a native binary), then a shipped one, then a build.

def _sources_digest():
    """``sha256`` over every kernel source, so a shipped binary cannot outlive
    the sources it was built from (a core upgrade, or an edit, changes it).

    Recomputed every call (measured: 2.5 ms over the 40 sources) — caching it
    froze the very digest that is supposed to track the sources.
    """
    h = hashlib.sha256()
    for src_name, _lib in variants():
        h.update(src_name.encode())
        h.update(_cu_hash(src_name).encode())
    return h.hexdigest()


_digest_ok = {}


def _blob_ok(path, rec):
    """Does *path* match its recorded size + sha256?  False when it cannot be
    read or the manifest does not vouch for it (a 4-byte magic cannot tell a
    truncated copy from a whole one, measured).  A 40-kernel ``--list`` would
    otherwise re-hash ~20 MB; the key covers a replaced file."""
    if not rec.get("sha256"):
        return False
    try:
        st = os.stat(path)
    except OSError:
        return False
    if st.st_size != rec.get("size"):
        return False
    key = (path, st.st_mtime_ns, st.st_size, rec["sha256"])
    if key not in _digest_ok:
        try:
            with open(path, "rb") as fh:
                blob = fh.read()
        except OSError:
            return False
        _digest_ok[key] = hashlib.sha256(blob).hexdigest() == rec["sha256"]
    return _digest_ok[key]


_runtime_ok = {}


def _runtime_loads(path):
    """Can the runtime actually be LOADED here?  It NEEDs the system
    libstdc++/libgcc, so "present" is not "usable" — refuse the set and let the
    source build (or its message) take over instead of an opaque cffi error per
    kernel.  Memoised per process."""
    if path not in _runtime_ok:
        try:
            import ctypes
            ctypes.CDLL(path)
            _runtime_ok[path] = True
        except OSError:
            _runtime_ok[path] = False
    return _runtime_ok[path]


def shipped_manifest():
    """The manifest beside the sources, parsed — or None."""
    try:
        with open(os.path.join(SCRIPT_DIR, MANIFEST_NAME), "r") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("schema") != MANIFEST_SCHEMA:
        return None
    return data


def _sm_name(cap):
    """``"12.0"`` -> ``"sm_120"`` (the ``-gencode`` spelling)."""
    major, _, minor = str(cap).partition(".")
    return "sm_%s%s" % (major, minor or "0")


def _arch_num(sm):
    """``"sm_120"`` / ``"compute_75"`` -> 120 / 75; ``None`` when it is neither
    (a corrupt manifest entry must be refused, not raise)."""
    try:
        return int(str(sm).rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return None


def _ptx_covers(ptx, sm):
    """Can the manifest's PTX run on *sm*?

    A ``compute_X`` image JITs only on a device with CC >= X, so ``ptx`` records
    the VIRTUAL archs the wheel carries, not a boolean: a wheel built for
    ``sm_120`` alone must NOT be accepted on an ``sm_86`` box.  ``True`` is a
    wheel from before the list form and is trusted (its lowest PTX was 7.5).
    """
    if not isinstance(ptx, (list, tuple)) or not ptx:
        return False
    target = _arch_num(sm)
    if target is None:
        return False
    for arch in ptx:
        num = _arch_num(arch)
        if num is not None and num <= target:
            return True
    return False


def shipped_lib(lib_name, manifest=None):
    """The shipped binary for *lib_name* IF it can run on this box, else None.

    Refused when: the manifest does not list it, the file does not match its
    recorded size/sha256, the manifest does not declare ``rpath ["$ORIGIN"]``,
    the runtime it names is absent/unusable (also digest-checked), the sources
    have moved on, an explicit ``--arch`` is not in the SASS set, or the device's
    SM has no SASS and no ``ptx`` arch <= it.  A shipped kernel finds its
    runtime through ``$ORIGIN`` — no preload, no search path.
    """
    m = shipped_manifest() if manifest is None else manifest
    if not m or lib_name not in (m.get("libs") or ()):
        return None
    path = os.path.join(SCRIPT_DIR, lib_name)
    if not _blob_ok(path, (m.get("files") or {}).get(lib_name) or {}):
        return None                     # absent, or not the file it vouches for
    if m.get("sources") != _sources_digest():
        return None                     # built from other sources
    if list(m.get("rpath") or ()) != ["$ORIGIN"]:
        return None                     # built without the $ORIGIN step
    expected = "libcudart.so.%s" % m.get("cudart")
    runtime_name = m.get("runtime") or expected
    if runtime_name != expected:
        return None                     # the manifest disagrees with itself
    rt_rec = (m.get("files") or {}).get(runtime_name) or {}
    ptx = m.get("ptx")
    sass = m.get("sass") or ()
    requested = _override_arch
    if requested:
        # an explicit --arch is a BUILD TARGET: the binary must CONTAIN that
        # SASS — an sm_120-only cubin is not interchangeable with sm_86 (the
        # invariant _arch_signature exists for), and PTX is not a substitute
        need = []
        for part in requested.split(","):
            part = part.strip()
            if part.startswith("compute_"):
                part = "sm_" + part.split("_", 1)[1]
            if part:
                need.append(part)
        if not all(sm in sass for sm in need):
            return None
    else:
        caps = _gpu_compute_caps() or ()
        if caps:
            sm = _sm_name(caps[0])
            if sm not in sass and not _ptx_covers(ptx, sm):
                return None
        elif not ptx:
            return None                 # cannot verify the arch, no fallback
    # `$ORIGIN` expands from the name GIVEN to dlopen, so pick a spelling whose
    # OWN directory holds the runtime and vouch for THAT file: the plain name
    # (the package directory), else the realpath (a symlink farm whose runtime
    # sits beside the real file).  A runtime reachable through neither is a
    # refusal, not a guess.
    for cand in (path, os.path.realpath(path)):
        runtime = os.path.join(os.path.dirname(cand), runtime_name)
        if _blob_ok(runtime, rt_rec) and _runtime_loads(runtime):
            return cand
    return None


def is_current(src_name, lib_name=None):
    """True when the tagged library is ready to load.

    A LOCAL build whose key matches comes first (it is native, exactly as
    :func:`ensure` resolves), then a binary shipped beside the sources that this
    box can run (:func:`shipped_lib`, which PROBE-LOADS the bundled runtime once
    per process — safe without a driver, but a side effect of asking).  The
    check :func:`build` uses to skip a kernel without compiling it.
    """
    if lib_name is None:
        lib_name = "libcuda_" + os.path.splitext(src_name)[0] + ".so"
    tag = resolve_tag()
    lib_path = os.path.join(BUILD_DIR, lib_file_name(lib_name, tag))
    hash_path = _hash_path(src_name, tag)
    if os.path.exists(lib_path) and os.path.exists(hash_path):
        try:
            stored = open(hash_path).read().strip()
        except OSError:
            stored = None
        if (stored is not None
                and stored == _build_key(src_name, tag, find_nvcc())):
            return True
    return shipped_lib(lib_file_name(lib_name, tag)) is not None


def build(patterns=(), force=False, quiet=False):
    """Build the kernels matching *patterns* (default: every discovered one).

    Incremental by default: a kernel whose build key is unchanged is skipped,
    so the common case compiles nothing.  ``force=True`` rebuilds the whole
    selection.  An empty selection means all kernels; a pattern that matches
    nothing raises rather than silently building the wrong set.

    Returns ``True`` when every selected kernel is ready.
    """
    items = select(patterns)
    if not items:
        raise ValueError(
            f"no kernels found in {SCRIPT_DIR} (expected kernels_*.cu)")
    all_ok = True
    for src_name, lib_name in items:
        label = lib_file_name(lib_name)
        if not force and is_current(src_name, lib_name):
            if not quiet:
                print(f"  {label}: up to date")
            continue
        if not quiet:
            print(f"  Building {label}...", end=' ')
            sys.stdout.flush()
        ok = ensure(src_name, lib_name, force=force)
        all_ok = all_ok and bool(ok)
        if not quiet:
            print("✓" if ok else "FAILED")
    return all_ok


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(
        description="Build CUDA kernels for tabpwa (incremental by default)")
    ap.add_argument("patterns", nargs="*", metavar="PATTERN",
                    help="kernel name globs to build (e.g. pwa_gen, 'v5_*'); "
                         "default: every kernels_*.cu")
    ap.add_argument("--force", action="store_true",
                    help="rebuild the selection even when up to date")
    ap.add_argument("--list", action="store_true",
                    help="list the discovered kernels and exit")
    ap.add_argument("--arch", default=None,
                    help="Override GPU arch (e.g. 'sm_86' or 'sm_70,sm_86')")
    ap.add_argument("--tag", default=None,
                    help="Override the variation tag (labels the .so)")
    args = ap.parse_args()

    if args.arch:
        set_arch(args.arch)
    if args.tag:
        set_tag(args.tag)

    try:
        chosen = select(args.patterns)
    except ValueError as exc:
        sys.exit(f"tabpwa CUDA: {exc}")

    if args.list:
        for src_name, lib_name in chosen:
            mark = "up to date" if is_current(src_name, lib_name) else "stale"
            print(f"  {src_name:38s} -> {lib_file_name(lib_name):46s} {mark}")
        sys.exit(0)

    print(f"tabpwa CUDA: building {len(chosen)} kernel(s)"
          + (" (forced)" if args.force else " (incremental)"))
    ok = build(args.patterns, force=args.force)
    print("Done." if ok else "FAILED")
    sys.exit(0 if ok else 1)
