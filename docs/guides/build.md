# Building and packaging — implementation

CUDA/CPU kernel builds, the build key, arch/compiler selection, the split
wheels and the AppImage contract.

## CUDA Build

**Packaging: sources by default, binaries only in a PLATFORM wheel.**  The
`tabpwa` wheel and the sdist carry `cuda/*.cu` / `cpu/*.c` and no `.so` and no
`.hash` (the tag is `py3-none-any`, which cannot legally hold an arch-specific
library; `tests/test_packaging.py` pins that).  A split `tabpwa-cuda-cu12` /
`tabpwa-cuda-cu13` wheel is a PLATFORM wheel and ships the compiled `.so`
files, the matching `libcudart.so.<major>` (dynamic cudart, the user's choice)
and a manifest beside them::

    {"schema": 3, "cudart": "12", "cuda": "12.9", "sass": ["sm_70", ...],
     "ptx": ["sm_70", ...], "sources": "<sha256 over kernels_*.cu>",
     "libs": ["libcuda_*.so", ...],
     "files": {"libcuda_x.so": {"sha256": "…", "size": 123456},
               "libcudart.so.12": {"sha256": "…", "size": 758321}},
     "runtime": "libcudart.so.12", "rpath": ["$ORIGIN"]}

The BUILD KEY cannot validate a shipped binary (it names the BUILDER's nvcc),
so the manifest is its own provenance record and `ensure` resolves in THREE
steps: a local build whose key matches (a native binary, so it wins), then a
shipped binary this box can run, then a build.  "Can run" means the source
digest matches (a shipped binary cannot outlive its sources), the runtime the
manifest names is present beside it, and the device's SM is in `sass`
or a `ptx` VIRTUAL ARCH is <= it (JIT is forward-only: a `compute_120` image
must be refused on `sm_86`, which a boolean could not express — that is what a
per-SM wheel would need).  `is_current` checks the LOCAL build first
and then the shipped set (the same order `ensure` resolves), so `--list` is
truthful on a wheel install (`--list` therefore loads the bundled runtime once
per process — no driver needed, measured); with neither a shipped binary nor `nvcc`, `ensure`
says so on stderr before returning None.  Four more rules, each the fix of a
measured failure:

* a package carrying a manifest is **never built into in place** — the cache is
  used, because a rebuild would overwrite the wheel's own `.so` and a FAILED one
  would truncate it while the manifest still pointed at the file (the compile
  itself is atomic: a private temp name, `os.replace` on success).  An explicit
  `TABPWA_BUILD_DIR` aimed back at the package falls back to the cache too;
* an explicit `--arch` is a BUILD TARGET: the shipped set must contain that
  **SASS** (PTX is not a substitute), or the binary is refused — the same
  invariant `_arch_signature` protects for local builds;
* a manifest entry is accepted only if the file matches its recorded **size and
  sha256** (a 4-byte magic cannot tell a truncated copy from a whole one —
  measured), the manifest declares `rpath ["$ORIGIN"]` (a DECLARATION the consumer trusts — a prior `CDLL` of the
runtime satisfies a kernel that lacks the tag, so the release script is what
verifies it), and the runtime it names
  is present, digest-correct and PROBE-LOADED once per process (it NEEDs the
  system libstdc++/libgcc, so "present" is not "usable"; an unusable one is
  refused instead of an opaque cffi error per kernel).
* the source digest is recomputed per call (2.5 ms over the 40 sources), so an
  edited kernel invalidates a shipped set instead of being frozen at import.

The release build is `release/build_cuda_wheel.py` (cu12 and cu13 are two
wheels): it checks the toolkit really is the requested major, stages
`tabpwa/cuda/`, compiles the `PREFERRED` set it can emit — V100 `sm_70`
(cu12 only), T4 `sm_75`, A100 `sm_80`, RTX `sm_86/89`, H100 `sm_90`, B100
`sm_100`, Blackwell `sm_120/121`; cu13 cannot emit `sm_70`, and 12.8 is the
first with `sm_120` — with `TABPWA_CUDA_PTX=1`, and
gives every kernel one **`$ORIGIN`** entry with `patchelf` (which REPLACES
whatever the compiler injected — a conda gcc adds its own absolute `-rpath`,
measured).  It is a DT_RUNPATH, so a user-set `LD_LIBRARY_PATH` still takes
precedence over the bundled copy — the conventional order, and the reason the
checker accepts a single `$ORIGIN` entry rather than demanding `--force-rpath`.  `$ORIGIN` is not a path: the loader expands it
from the kernel's own location at LOAD time, so the bundled `libcudart` is found
next to the kernel at any cwd and on any machine; a system copy is reached only
through `LD_LIBRARY_PATH` (which outranks a RUNPATH) or when the wheel's own file
is absent (which `shipped_lib` refuses up front).  `RPATH=""` / `"$ORIGIN:"` is
NOT that — an EMPTY ENTRY means the CURRENT WORKING DIRECTORY (measured with
`RPATH [:/nonexistent]`: the kernel fails from `/tmp` while its runtime sits
beside it, and loads once a runtime is IN `/tmp`), which is non-deterministic and
a known hijack vector; an ABSENT tag simply cannot find the bundled runtime at
all.  It builds with `-ccbin
/usr/bin/g++` where the toolkit supports it; when it cannot (CUDA 12.9 rejects
gcc 15, and `-allow-unsupported-compiler` then fails on libstdc++ 15 headers)
the conda gcc 14.3 is used and patchelf normalises both toolchains to the same
one entry.  No search path, no preload, no `TABPWA_CUDART` — a library cannot set
`LD_LIBRARY_PATH` for itself, which is exactly what the RPATH is for.
Then it writes the manifest and runs `pip wheel`
on a project that owns `tabpwa.cuda` only — the binaries, the runtime and the
manifest, NOT the `.cu` sources (the core ships them: two owners of one path
means uninstalling the split deletes them and leaves `tabpwa` naming CUDA
backends it can no longer build, measured).  `_build_one` passes the source by
NAME with the package as cwd, because `__FILE__` (every kernel's
`CUDA_CHECK` message) would otherwise embed the builder's checkout in
`.rodata` — measured, and `strip` cannot remove it (it is a real string, not
debug info).  No binary is committed here: the manifest is produced by that
script, and the AppImage keeps fat-building its own (`appimag/build.sh`).

Kernels auto-build on import — `.so` is rebuilt automatically when its build
key changes (source, **target arch**, tag, nvcc version, schema — SHA-256).
`tabpwa.cuda.build` is imported **lazily** by the PACKAGE code that needs it — the
`_*.py` wrappers import `ensure` inside `_load_lib()`, and `auto_backend` imports
`find_nvcc`/`cuda_hidden`/`gpu_device_present` inside `cuda_state()`.  A
module-level import in either place loads the module while `tabpwa/__init__`
imports the backend registry, and `python -m tabpwa.cuda.build` then re-executes
it under `__main__` — runpy warns about the duplicate module.  Two gates pin it
(`tests/test_cuda_build.py`): `import tabpwa` leaves it unloaded, and the CLI
emits no such warning.

The CLI is **incremental by default** and takes name globs:

```bash
python -m tabpwa.cuda.build                        # build what is stale (all)
python -m tabpwa.cuda.build --list                 # what exists / what is stale
python -m tabpwa.cuda.build pwa_gen                # substring: only pwa_gen kernels
python -m tabpwa.cuda.build 'v5_*'                 # glob on the source name
python -m tabpwa.cuda.build pwa_gen --force        # rebuild that subset
python -m tabpwa.cuda.build --arch sm_86           # single arch
python -m tabpwa.cuda.build --arch sm_75,sm_86     # fat binary (multi-arch)
```

Selection is `fnmatch` on the source name, the stem and both library names; a
**bare word is a substring match** (`pwa_gen` → `kernels_v5_pwa_gen_bw.cu` …
four kernels), so no wildcards are needed for the common case.  An empty
selection means *everything*, and a pattern that matches nothing is a **hard
error** with the available list — a typo must not look like a successful
no-op.  **Where a build writes** is resolved once (`tabpwa/_builddirs.py`)
into ONE directory holding both the `.so` and its `.hash`, laid out like the
package: `TABPWA_BUILD_DIR` is the ROOT (`<root>/cuda`, `<root>/cpu`) and one
variable moves everything (there is no separate hash dir); otherwise the
PACKAGE directory when it is writable (a checkout — unchanged behaviour),
otherwise `$XDG_CACHE_HOME/tabpwa/<install-key>/{cuda,cpu}` (`~/.cache`; the
key is a digest of the package path, so two checkouts never collide).
Writability is probed by CREATING a temporary file, not `os.access` (which
lies under root and on some network filesystems), and the compiler probes
use unique names so two processes in one root cannot fail each other's.
One root is ONE tree: two installs pointed at the same `TABPWA_BUILD_DIR`
write the same file names, so the key protects the binary/hash PAIR, not
the path.  This is what lets a wheel under site-packages — always read-only
in the split `tabpwa-cuda` case — build its kernels on first use;
`TABPWA_HASH_DIR` is gone, since the cache fallback makes it unnecessary.
The CPU key also covers the MACHINE (`-march=native`, and the cache may be
a shared home).

Auto-detection priority:
1. `nvidia-smi` → exact `-arch=sm_XY` for the installed GPU
2. `nvcc --version` → fat binary: `sm_70+sm_86` (CUDA < 13) or `sm_86` only (CUDA ≥ 13)

The probe has **no deadline**, and a failure is not read as "no GPU": with a
device node present (`/dev/nvidia*`) an unusable `nvidia-smi` RAISES naming
`--arch`, because falling through to the default archs would build for an SM
the box may not have — and `_arch_signature` (part of the build key) calls the
SAME probe, so a native binary cannot be accepted under `auto:unknown`. A
missing binary with no device node is a CPU-only box: the default stands. Of
several devices the FIRST is targeted (a newline from a multi-device query used
to land inside the `-arch` flag).

`--arch` is **validated** against `nvcc --list-gpu-arch`: CUDA 13 dropped
`compute_70`, and asking for it raises instead of failing every kernel
quietly.  The arch is part of the build key, so a native `sm_120` binary is
never mistaken for a fat `sm_70,sm_86` one.

**Toolkit selection** — `TABPWA_NVCC` > `CUDA_HOME`/`CUDA_PATH` > `PATH` >
well-known prefixes.  When `--arch` names an SM the preferred toolkit cannot
emit, the builder picks the next one that can, so `sm_70` on a CUDA-13 host
resolves to the CUDA 12 toolkit instead of failing::

    CUDA_HOME=/path/to/cuda-12.9 python -m tabpwa.cuda.build --arch sm_70,sm_86

That is how the AppImage (which bundles CUDA 12.8) gets `sm_70`; on a CUDA 13
toolkit without a cu12 fallback, `set_arch('sm_70')` raises with the supported
list.  The host compiler follows the same idea: `TABPWA_CC`/`CC`, then
`gcc-14`…`gcc-11` (CUDA rejects *future* gcc majors, so gcc-13 often beats the
default gcc 15), then the conda-forge `x86_64-conda-linux-gnu-g++`.

**Per-arch extra flags (env, arch-keyed).**  `TABPWA_NVCC_FLAGS` is appended to every kernel build; `TABPWA_NVCC_FLAGS_SM120` (or `_SM_120`) only when that SM is targeted, so one tree can carry a V100 recipe beside a consumer one WITHOUT invalidating the other's binaries (a non-targeted arch var does not change the build key).  `TABPWA_CUDA_PTX=1` emits `code=[sm_X,compute_X]` instead of SASS only, so one binary survives an SM bump by JIT.  All of it is mixed into the build key ONLY when set, so changing a flag REBUILDS while the default build keeps the historical key and no existing binary is invalidated.  There is no magic flag: the useful ones are register budgeting (`-maxrregcount` / `__launch_bounds__`) and `-Xptxas -O3` (the default) — pick them from a profile.  Measured on the s0e tile: the 2-chain ILP split took it 48 → 56 registers and 80 → 63 % occupancy (2–4 % slower); `__launch_bounds__(GPS02_BLOCK, GPS02_MIN_BLOCKS)` restored 48 and parity.  That second argument is a MACRO (`-DGPS02_MIN_BLOCKS=N`, or an `#if __CUDA_ARCH__` block when one fat binary must differ per cubin) because the register budget is per arch: measured on sm_120 with 0 spills, N = 4/5/6 → 64/48/40 registers → 32/40/48 warps per SM (67/83/100 %).  Combine it with the arch-keyed env hook, e.g. `TABPWA_NVCC_FLAGS_SM120=-DGPS02_MIN_BLOCKS=6`, to A/B a build.  A V100 (`sm_70`) needs a CUDA 12 toolkit — CUDA 13 lists only `compute_75+` — and compiles every kernel in this tree when given one.

**Reading the register/occupancy numbers at RUNTIME.**  CUDA exposes the compiled resource usage per FUNCTION — no device-code intrinsic exists, but `cudaFuncGetAttributes` gives `numRegs`, `localSizeBytes` (non-zero ⇒ the kernel SPILLS, which is exactly how an over-tight `__launch_bounds__` fails) and `maxThreadsPerBlock`, and `cudaOccupancyMaxActiveBlocksPerMultiprocessor` gives blocks/SM for the real block size and dynamic shared memory; `-Xptxas -v` / `cuobjdump -res-usage` are the build-time equivalents.  `kernel_stats()` on the s0e2/s0e3 wrappers wraps all of it, and `tests/benchmark_s0e_variants.py` prints it for every variant it builds (`regs`, `local B`, `blocks/SM`, `warps/SM`, `SPILLS`), so the A/B needs no profiler to explain a difference.  Measured this way: s0e2 tile 48 regs / 0 local / 5 blocks / 40 warps, s0e3 the same; the per-arch spill table in `kernels_flat_pwa_gen_s0e2.cu` (N=4 clean everywhere, N=5 only on sm_75/sm_120) was produced with `-Xptxas -v`.

**s0e optimisation experiments (measured, IDLE GPU).**  Production shape (`config_kn4_plot.yml`: n_wave 26, n_basis 64, n_proj 2, 130 CSR non-zeros = 5/wave `{1:5, 3:11, 9:8, 10:2}`, te 8), ne 50 k, rsize 17, interleaved min-of-5 in one process, ns/event: **s0e** 25.70 (norm None) / 27.91 (norm 1.3); **`s0e2`** (packed 64-bit CSR load, 2-chain fp64 dot, arch-aware `__launch_bounds__`) **25.20 / 27.45 = ~2 %, the only non-regression**; **`s0e3`** (fp32 seed + 2 fp64 Newton steps for `1/|D|²`, numerically ≤8.3e-16 vs s0e) 26.17 / 28.44 = ~2 % slower; **`s0e4`** (host-gathered `cw` in CSR order + rows longer than `split_nnz` split across two threads, phase A → A2) 26.96 / 29.33 = ~5 % slower, because `8 events x 36 segments = 288 > 256` threads keeps the critical path at 10 non-zeros while every `(e,k)` pays an extra shared atomic + the A2 pass (the threshold sweep T6 ≈ T9 confirms the segment count was not the cost).  CONCLUSION: the tile is fp64-throughput bound (~80 % occupancy, fp64 = 57 % of pipe cycles) and none of the three structural levers moves it beyond noise; all four are registered as case-1 alternatives and NONE is a default.  All four tile kernels compile for `sm_70` (cu12) with 0 spills — 128 / 64 / 128 / 128 registers — so the V100 path is open.  Harness: `tests/benchmark_s0e_variants.py` (it also prints `kernel_stats()` per variant).

**`s0e5`** (case-1 copy of `s0e2`: explicit FMA, `|ck|²` hoisted to n_wave scalars per iteration, ONE `1/(a²+b²)` shared by the forward and backward path, and the **DENOMINATOR DEDUP** — waves keyed by `(gamma pattern, mass columns)`: **26 → 18 keys**, 130 → 74 non-zero pairs/event on the production config) is **NEUTRAL**: 232.9 ms / 37.55 Mev/s vs `s0e2`'s 232.0 / 37.70 (data pass), `get_nll` 256.9 / 39.83 vs 257.2 / 39.80.  Not a default; kept because the dedup is EXACT (a key's dot is the same fp64 sequence) and pays on wave-heavy configs where the key count is a small fraction.  MEASURED reason it does not pay here: the tile is NOT fp64-instruction-count bound — the FMA rewrite cut fp64 instructions 4.4 % and removed 56 of 130 FMAs/event with no wall-time change.  What dominates is the **barrier (straggler) wait**: 50.8 % of the 74–78 cycles between issues (52.1 % in s0e5), and dropping one of the six `__syncthreads()` (the `s0e6` experiment, 242.2 ms / 36.11 Mev/s, +4 %, not kept) moved it only to 51.3 % — the wait is spread over the per-chunk pipeline (`te` 8, 256 threads, 26 waves).  `DADD` is 79–85 % of the fp64 thread instructions (the 32-lane shuffle reductions), which no fusion removes; 18–19 of 32 lanes are active.  A `one warp per wave` phase C was measured and REJECTED (449.8 ms / 19.44 Mev/s, 1.94× worse) — 8 of 32 lanes own an event at `te = 8`.

One `ensure()` costs **two** nvcc invocations: a shared compiler-compat probe (cached per process, invalidated by `set_arch`) and the kernel itself.

## CPU Build (`tabpwa/cpu/build.py`)

`python -m tabpwa.cpu.build` builds what is STALE, `--force` rebuilds every kernel, `--list` prints `absent`/`stale`/`current` per source, and an unknown
flag is an error (a typo must not look like a successful no-op); the exit code
is the build's.  The rule behind it is ONE library per source:
`lib_name_for("kernels_cpu_v3.c")` → `libcpu_kernels_cpu_v3.so`, and
`ensure(source)` takes the SOURCE only, so a loader cannot name its own file.
It did: the `cpu_v3`/`cpu64_v3` loader asked for `libcpu_kernels_v3.so` while
this module built `libcpu_kernels_cpu_v3.so`, and because the hash file is keyed
by the source the two shared it — `python -m tabpwa.cpu.build` then wrote the
hash that certified the OTHER, untouched binary as current (measured: after a
forced build the loader returned a library older than the source).  The build
key is source + tag + compiler version + `COMPILE_FLAGS` + the resolved
`-march=native` target, so the recipe is part of it, and the compile writes a
private temporary name and `os.replace`s it (chmod `0777 & ~umask`, because
`mkstemp` creates 0600 and the directory may be a shared cache; the umask is
read ONCE, since a set/restore window is inherited by a forked child) — a failed
or killed build cannot truncate the loaded binary while its hash still matches.
The source is passed by NAME with the package as cwd (the CUDA driver's rule —
where a `__FILE__` would pick the checkout path up; measured, no CPU kernel
references one, so both spellings give the same bytes today), and an UNREADABLE
hash (another user's or a root-owned cache) is STALE, never an exception.
The CUDA `_build_one` got the same chmod: its `mkstemp` output was mode 0711,
unreadable — so unloadable — to a co-user of a shared directory.
`-fno-tree-vectorize` is EXPLICIT: the probe that used to choose it could never
succeed (it passed the source and `-o` twice, so every probe was a
duplicate-symbol link error) and was in fact the fallback.  Fixing that changed
no code — the rebuilt libraries are byte-identical (measured, three sources) —
and removing the flag is measured bit-identical on the flat family (`Q`/`P`/
`dck`/`dcoeff`/`dnorm` exactly equal, rsize 1 and 17, two fixtures) and 4-14 %
faster there, but the other kernels' floors are pinned to the scalar build, so
it stays a deliberate per-kernel decision.  The variation tag
(`TABPWA_LIB_TAG` / `set_tag`) is unchanged and is part of both the name and the
key.  There are no prebuilt CPU binaries and none can be: the build is
`-march=native`, so `build_dir(..., shipped=False)` is the correct call and a
wheel ships the `.c` sources.  Gates: `tests/test_cpu_build.py` (one name per
source and every loader asking by source; a failed build preserving the previous
artifact; incremental vs `--force`, tagged; `status`; the CLI's typo refusal).

## AppImage (`appimag/build.sh`)

A DEPENDENCY bundle and nothing else: Python 3.10, the Python deps, and the CUDA
runtime + toolkit (nvcc) from `TABPWA_CUDA_ROOT` (default: the active conda env,
else this box's `envs/code` = CUDA 13.4, else `envs/cu12` = 12.9).  The major is
taken FROM the toolkit, its `libcudart.so.<major>` must agree with `nvcc`, and
it names the image (`…-cuda13.AppImage` / `…-cuda12.AppImage`).  It carries NO
tabpwa and NO kernels — use a checkout with `PYTHONPATH=<checkout>/src <image>
…`, and the kernels build on FIRST USE with the bundled nvcc into the checkout
when it is writable, else
`$XDG_CACHE_HOME/tabpwa/<install>/{cuda,cpu}` (measured: ~3-4 s per kernel in one
process, i.e. ~2-3 min for the set; the FIRST call also pays a one-off compiler
probe — 28 s measured for one kernel in a fresh directory).  The image ships no
C/C++ compiler, and it cannot usefully: nvcc's host stage and tabpwa's
`detect_gcc()` need the HOST's `gcc`/`g++`, so a source build needs one on PATH.
Prebuilt kernels cannot be shipped: the build key covers the target arch, the
nvcc identity and the SOURCE digest, so a kernel built inside the image is stale
for whatever checkout the user brings —
and shipping the sources it was built from would mean shipping tabpwa.  `AppRun`
exports `PATH`/`LD_LIBRARY_PATH`/`CUDA_HOME`/`CUDA_PATH` and
`PYTHONNOUSERSITE=1` (the image's pinned deps win over a user's `~/.local`;
`PYTHONPATH` is the supported route for the package) and nothing else.  The old
pre-compile step wrote `usr/lib/tabpwa/cuda/*.so` that no code could see — the
loader only looks in its own build directory, the copied files had no `.hash`
companion, and the `TABPWA_CUDA_DIR` that both scripts set or exported has never
been read (it never existed in `src/`) — so both are gone.  `build.sh` now
refuses early (missing base AppImage / no `nvcc` under `TABPWA_CUDA_ROOT`)
instead of producing an image with an empty CUDA directory, and `test.sh` proves
the contract: `import tabpwa` fails without `PYTHONPATH`, no `TABPWA_CUDA_DIR`,
a kernel builds into a temporary `TABPWA_BUILD_DIR` and links the IMAGE's
`libcudart`, and an NLL matches the reference backend.  A FINISHED artifact is
required on both sides: `build.sh` writes `.tabpwa-complete` as its last AppDir
action and packages NEXT TO the output under a dot-name the `…cuda*.AppImage`
glob cannot match (so the final `mv` is a rename, not a copy that could leave a
partial image), renaming only a non-empty file (a truncated squashfs from a full tmpfs must not
become the newest `*.AppImage`, and the staging name must not either), and
`test.sh`
accepts an AppDir only with that marker and an image only when it is a non-empty
executable — then prints which target the numbers came from.  Gates:
`tests/test_appimag_scripts.py` — `bash -n`, the residue the series removed, the
packaging block run against stub `appimagetool`s (a failing tool must leave
nothing the image glob would pick, the staging name must not match it, a
directory `OUTPUT` is refused), and `test.sh`'s selection of only a finished
artifact.  `test.sh`'s Python
bodies were run against a system Python here (steps 4-6: import, one kernel into
a temporary `TABPWA_BUILD_DIR`, the NLL pair agreeing to 8e-7) and `build.sh`'s
input guards were run and the toolkit discovery/copy path resolves on both conda
envs here; the image itself cannot be built in this tree — the base AppImage is
absent — so the bundled interpreter is the one untested part.
