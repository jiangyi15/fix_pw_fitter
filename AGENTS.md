# AGENTS.md — tabpwa

Amplitude analysis fitting framework.  NumPy / CUDA / ONNX backends, Wirtinger gradients, BFGS fit with constraints.

## Quick Start

```bash
pip install -e .
python tutorials/generate_data.py                 # writes the gitignored tutorials/*.npz
./fit.sh                                          # full pipeline
python run_fit.py --config tutorials/config.yml --fit --maxiter 1000 --backend auto
```

## Commit hygiene

Never chain a commit with the test/check commands.  Run the tests as a
separate step, verify green, then commit as a **single standalone git
command**.  A red or incomplete verification must never be committed,
and a commit must never ride on the tail of a test pipeline.

**Never commit unfinished work.**  A commit is a self-contained unit that
must stand on its own: the feature it names is implemented, tested and
verified *in that commit*, not "will be fixed in the next one".  Concretely,
do not commit when any of these is true:

- a test for the change is written but failing (or not written yet);
- a guard/validation the change obviously needs is missing, or a known
  defect in the new code path is still open;
- the change only makes sense together with an uncommitted edit elsewhere
  (a half-migrated API, a doc that contradicts the code);
- the verification had to be narrowed (skipped tests, a smaller suite, an
  environment workaround) and the reason is not part of the commit message.

If the work is in that state, keep it in the working tree (or stage it),
say what is missing, and wait — do not "checkpoint" it as a commit.  A
follow-up fix commit is for problems *discovered later*, never for work
the author already knew was incomplete at commit time.

**Every commit is reviewed by a subagent first.**  Before staging, give the
pending diff and its stated scope to a review subagent; fix what it finds and
send the revised tree back until a pass reports NO NEW ISSUES.  A summary is a
claim, not evidence: the reviewer must inspect the diff, and the tests must be
re-run on the tree that is actually committed (a fix after the green run makes
that run stale).  Docs-only commits still need the review; the test re-run
applies whenever code changed.

## Versioning & changelog

The version has ONE source: `src/tabpwa/_version.py` (`__version__`).
`pyproject.toml` reads it (`[tool.setuptools.dynamic]`), and
`tabpwa.__version__` / `python -m tabpwa --version` /
`python run_fit.py --version` report it.  Do not state the current number
anywhere else, docs included — the changelog's dated `## [X.Y.Z]` headings are
the historical record, not a source.  `tests/test_version.py` fails if a surface
drifts or if the `[project]` table grows a second copy.

`CHANGELOG.md` (Keep a Changelog; SemVer, and at 0.x a minor bump may break the
API) is where a change is announced:

- a user-visible change — behaviour, API, CLI, a numerical result, a file
  format — adds a bullet under `## [Unreleased]` in the SAME commit;
- a release moves that block under `## [X.Y.Z] - YYYY-MM-DD`, bumps
  `_version.py` and tags `vX.Y.Z`, all in one commit;
- build it from a CLEAN tree (`rm -rf build src/*.egg-info`): setuptools reuses
  `build/lib`, so a package-data glob removed from `pyproject.toml` still ships
  files an earlier build copied there (measured: 42 stale `.hash` files in the
  wheel until `build/` was removed);
- internal refactors and test-only changes need no entry, but a doc that names
  a version does (it is a surface).

`tests/test_version.py` also requires a dated heading for the current version,
so a bump without a release note fails the suite.

Dependency declarations are audited by `tests/test_packaging.py`: every
third-party top-level import in `src/tabpwa` must be declared in
`pyproject.toml` (base or an extra), `onnx`/`onnxruntime` must stay in the
`onnx` extra, and `import tabpwa` must work with those extras absent.  A new
import therefore needs a declaration, not just a working environment.

## Documentation

`docs/README.md` indexes every document as a **design** (what should exist and
why — normative, may describe something unbuilt) or an **implementation** (what
the tree does: files, API, measurements, gates, limits).  Keep them SEPARATE:
a design change goes in the design first; the implementation file records what
was built and any deviation.  If the two disagree, the design is the intent and
the implementation file is the bug — fix the code or the design, not the prose.

**This file is the RULEBOOK.**  Policies, invariants, the compact catalog and
the doc map live here; per-subsystem detail — backend measurements, build and
packaging, forward-mode duals, models, parameter transforms, architecture and
data flow, toy samples, the monitor — lives in `docs/` (see `docs/README.md`).
A rule that matters stays short enough to find; the measurements keep their
owner.


## Architecture

```
Fitter (orchestrator) — owns constraints + numpy data (_data_np, _phsp_np)
  │  set_data / set_phsp → backend.load_data() → handle
  │  get_nll(x) → build_params → _compute_norm_batched → get_nll_raw → _flat_gradient
  ├── Backend — interface, batching, norm pre-computation (Gram or full pass)
  └── Kernel  — raw math; no constraints, no norm
```

- `Fitter` is the only layer holding numpy arrays.  `load_data` returns a
  PER-LOAD handle, never the context: the data and phase-space handles both
  stay alive for the whole fit.
- `get_nll_raw` computes the norm through the backend and hands it to the data
  NLL; gradients chain through `BuildKernelParams.backward`.
- a fresh `Fitter` whose config declares `data`/`phsp` loads the missing
  dataset lazily on the first `get_nll`/`plot`; `autoload=False` opts out.
- event data, the tree fill, `compute()`, the CK layout and sizing:
  [`docs/guides/architecture.md`](docs/guides/architecture.md).

## Backend selection

- a backend is registered per amplitude-model NAME; `Fitter` asks
  `backends_for_model(model.name)` and resolves that model's `"default"`.
- capability TAGS are DECLARED at registration and are what tests and `auto`
  select by — never guessed from a name (the vocabulary is a fact of the code,
  not a rule: see `docs/guides/backends.md`).
- the platform families (`tabpwa.cuda`, `tabpwa.cpu`) are OPTIONAL imports;
  core still runs on the NumPy references.
- `auto` is a real per-model backend; each model's class owns its rule
  (availability only — no memory or sample-size guess at build time).
- a working kernel is IMMUTABLE (see Kernel policy).
- the generated catalog and selection rules: [`docs/guides/backends.md`](docs/guides/backends.md);
  the measured per-backend notes and kernel history:
  [`docs/guides/backends_notes.md`](docs/guides/backends_notes.md).

## Amplitude models

`amp_model` (top level, or legacy `data.amp_model`) selects a registered
`AmplitudeModel` — `pwa` (default) or `flavour_tag_mix` (TD) — via
`build_amplitude_model`; add one with `@register_amplitude_model("name")`.
Physics lives on the model; `Fitter` is the composition root and asks the
model for policy and kernel config (no model-specific knowledge in the
Fitter).  Object roles, plugins and the model options:
[`docs/guides/amplitude_models.md`](docs/guides/amplitude_models.md); joint fits:
[`docs/guides/joint_fit.md`](docs/guides/joint_fit.md); the dispersive base is a design
([`docs/design/dispersive_design.md`](docs/design/dispersive_design.md), not implemented).

## Class policy

**A feature belongs in the subclass that needs it.  Do not modify a working
parent class to support one subclass.**

A base class is shared by every subclass, so a branch, flag or `Optional` hook
added for one of them is read by all of them, makes the base's own behaviour
invisible from its code, and becomes permanent — removing it later breaks the
subclass that relied on it.  This is the kernel policy below, applied one level
up to the Python side of the same hierarchy.

1. **Override, don't flag.**  `PWAGen` needs a different transform list, so it
   writes its own `particle_transforms()`; the base keeps `pwa`'s.
2. **A hook is a contract, not a placeholder.**  `extra_transforms()` /
   `constant_weight_values()` live on `PWAGen`, beside the method that calls
   them.
3. **The parent changes only** for (a) a defect affecting every subclass, or
   (b) a refactor that leaves every subclass's behaviour identical —
   *verified*, not asserted: same free set / inputs / outputs and `dQ = 0` on
   every fixture before it lands.
4. **No `isinstance`/name test on your own subclasses** in a shared path.  If a
   shared caller must know which kind it has, the distinction belongs in the
   interface (e.g. `BasisModel.make_basis_transform() -> None`), not in the
   caller.  Asking which of two SEPARATE interfaces an object implements
   (`isinstance(mdl, ParticleBaseModel)`) is not this case.
5. **No model-specific knowledge in the `Fitter`.**  `"one"`, the m² constant,
   is `pwa_gen`'s constant and lives in `PWAGen` together with the transform
   that produces it.

## Kernel policy

**Never modify a working kernel.**  A kernel that works (tests green, in
use) is immutable: no edits, no signature changes, no "small" tweaks.
The only allowed actions are:

1. **New copy** — implement a new standalone kernel: add a new C source
   (`.cu`) by copying the existing kernel's source into it and
   **adapting** the content to the new variant; mirror the Python wrapper
   module (`_<name>.py`) the same way.
   What must be NEW is the artefact's IDENTITY: its own source path,
   its own `.so` name in `ensure(...)` (a shared name would overwrite the
   original binary), its own module/class/registry name, and its own build
   entry.  **A copy is made WITHOUT RENAMING**: the new `.cu` is the
   parent's source verbatim apart from the behavioural change, keeping every
   identifier (`gp2_*`, `GP_*`, `GPLayout`, and the exported C API names).
   That is what keeps the copy reviewable — its diff is the algorithm and
   nothing else.  No rename is needed for it: the kernels are loaded with
   `cffi.ffi.dlopen` (`RTLD_NOW | RTLD_LOCAL`) and each is its own `.so`, so
   an identical `gp2_*` / `cuda_*_flat_pwa_gen2` name in a second library
   cannot be interposed.  The distinct prefixes the existing kernels carry
   (`gp2_`, `gps0_`, …) are history, not a convention — do not imitate them
   in a copy (a kernel written from scratch is free to name its identifiers
   however it likes; the rule is about COPIES).  If two kernels ever had to
   live in ONE object or be loaded `RTLD_GLOBAL` (neither happens today; an
   explicit flag, `LD_PRELOAD` or a plugin would be the cause), fix THAT —
   separate the object, drop the global load — never rename.
   The copy links beside the old kernel — every existing kernel file
   and its tests stay byte-identical.  **A copy is STANDALONE: it must not
   import another backend's module.**  The build-time helpers it needs
   (`uslot_map`, `amp_slot_map`, `index_runs`) travel with it as verbatim
   copies (extracted with `ast`, pinned by an `np.array_equal` test against
   the originals).  `cuda_flat_pwa_gen_s0c` predates this rule and still
   imports them from `s0e`/`1bw` — flagged, untouched; fixing it is a case-1
   replacement's job, never an edit.
2. **Fix a broken kernel** — a kernel whose tests fail / that does not
   work may be repaired in place.
3. **Replace a working kernel** — take a green case-1 copy and make it
   **replace** the old kernel: **relink** the copied symbols to the old
   kernel's names and swap the files in wholesale (same API), so the
   new implementation takes over.  The old kernel is superseded, never
   edited incrementally, and its previous copy stays available for
   rollback.

If a task seems to require touching a working kernel, the design is
wrong — state that instead of editing.

**Device errors on the compute path are PRINTED, not raised.**  `CUDA_CHECK`
prints a failed runtime call and continues; the per-call compute entries gain no
error codes and no status exports.  (The pre-existing exception is the ampcache
`compute_gram`, whose `int` status its wrapper turns into a `RuntimeError`.)
The `launch_compute_all*` sequences therefore end with
`CUDA_CHECK(cudaGetLastError())` — a bare `cudaGetLastError()` there CLEARS a
pending launch error without printing it, and the launches themselves have no
check of their own, so that flush was the one place a launch failure vanished
silently.

A comment inside a pinned kernel is not an exception, and some of them now name
a test module the suite reorganisation deleted (a `.cu` header citing its old
per-kernel fixture), or claim the copy is made "under its own new symbol names"
(the wording this policy used before it was corrected to "a copy is made WITHOUT
RENAMING").  Editing such a comment would change the source digest the case-1
table pins, i.e. it would break the very guard that proves the kernel was not
touched, so the stale text stays: read it as provenance, not as a rule.
Every file that carried it has now been corrected as its digest moved anyway
(`s0c`/`s0c2` with the zero-weight repair, `s0f`/`cache`/`gen2`/`1bw`/`fslot`
with the group-weight mask, including `kernels_flat_pwa_gen.cu`, the parent
rather than a copy).  No stale text is left in a frozen kernel;
`kernels_v5_pwa_s0cw.cu` is edited for the same repair and its contract is gated
numerically by `tests/test_pwa_v5_s0cw.py`.  Every kernel source the package
BUILDS OR REGISTERS — these two included — is also pinned by digest in
`tests/test_kernel_pins.py` (`cuda/*.cu` + `cpu/*.c`; the repo-root
`archive/` copies are neither built nor registered).


## Subsystem documents

- MPI / remote: [`docs/guides/mpi_backend.md`](docs/guides/mpi_backend.md),
  [`docs/guides/mpi_service.md`](docs/guides/mpi_service.md),
  [`docs/design/remote_protocol_design.md`](docs/design/remote_protocol_design.md).
- forward-mode duals: [`docs/guides/fwd.md`](docs/guides/fwd.md).
- building / packaging: [`docs/guides/build.md`](docs/guides/build.md).
- the preprocessor seam: [`docs/guides/preprocess.md`](docs/guides/preprocess.md).
- parameter transforms: [`docs/guides/parameter_transforms.md`](docs/guides/parameter_transforms.md).
- system monitor: [`docs/guides/monitor.md`](docs/guides/monitor.md).

## Long-running commands

Start a long test/benchmark with the agent's BACKGROUND execution mode, never
with `nohup`, a detached `&`, or `setsid`.  A detached process is invisible to
the harness: its exit status and completion are not reported, it can outlive
the session, and checking it forces polling.  The background mode keeps the
log, the exit status and a completion notice, and a timeout stops it.

## Testing

Test data is **self-contained under `tests/`**: the test configs
(`config_angle.yml`, `config_amp.yml`, `config_pwa.yml`, …) live in
`tests/`, and `tests/conftest.py` (`pytest_configure`) generates
`tests/lineshapes/` — deterministic synthetic gamma/partial-width tables
in the exact formats the models load (`width_linear_npy` (N,3)
`[m, Im Π, Re Π]`; `ck_matrix_v2` gamma grid + `(N, n_ck, n_ck)` complex
partial matrix + channel-order JSON) — whenever missing.  Tests never
reference files outside `tests/`; generated data is never committed.
Example configs remain at the repo root as copies of the `tests/`
versions (examples only — the suite never reads them).

```bash
pytest tests/ -v                        # the full suite
pytest tests/test_fitter_constraints.py  # constraint pipeline
pytest tests/test_new_apis.py            # LinearTransform, fmt_meas, get_defaults, …
tests/validate_gradients.py              # 3-point gradient validation (all 6 backends)
```

**The flat family's suite is grouped by CONTRACT; there are no kernel-named test
files.**  Eight files, each the owner of one contract (no other file may hold a
gate on the same backend/sample/config — a duplicate is deleted rather than kept
in two copies that can drift):

| file | owns |
|---|---|
| `tests/_flat_compute.py` | the unmasked `load_data`/`compute` contract, over every leaf — **axis A**: a kc STRUCTURE x every leaf — `_flat_models.CONFIGS` declares each fixture's `needs` (the capability tag it must tolerate) and the mechanism it covers; a leaf is swept on every fixture whose `needs` its tags do not refuse (`REFUSES`), minus the multi-BW pair whose anchor `test_flat_dedup.py` owns, so `FLOORS` is the measured RECORD and no longer the selector |
| `tests/test_flat_models.py` (`tests/_flat_models.py`) | **axis B**: every registered particle MODEL as a UNIT OF A CONFIG — its declaration (row names, heads, `ck` count, `wave_expansion`) with no backend, then its numbers and its FD gradient on `pwa_gen`'s own default (the `numpy_flat` PATH is `isinstance`-pinned, no absolute value is pinned per model — a self-consistent wrong forward passes, a wrong VJP does not); no per-leaf matrix and no fixture — each entry renders into `_flat_models.TEMPLATE`, a minimal in-memory config, pinned key-by-key against `config_pwa_gen.yml` for the default basis.  `MODELS`/`EXCLUDED` (reason + owner) and `OWNED_ELSEWHERE` (a model-only fixture's owner) are live gates |
| `tests/_flat_masked.py` | the fixed-coefficient contract (`fixed_coeff`), incl. the split's per-context scratch gate |
| `tests/_flat_pinned.py` | the pinned-coefficient contract (`coeff_pinned`) |
| `tests/test_flat_tile.py` | the s0e family's config contract (five kernels as parameters) |
| `tests/test_flat_dedup.py` | the dedup/index family, incl. the deduped-layout bit parity |
| `tests/test_flat_ampcache.py` | the two cache variants' dtype and Gram claims |
| `tests/test_flat_isolation.py` | THE case-1 isolation table (each copy's parent, own module/`.so`, its own source digest; the C symbols are NOT renamed) — the global digest pin for EVERY kernel is `tests/test_kernel_pins.py`, which cross-checks this table |

Selection is by CAPABILITY TAG, never by name: each contract derives its backend
list from `backends_for_model("pwa_gen", tag=…)` (`reference` / `delegate` /
`n_res1` / `fixed_coeff` / `coeff_pinned` / `probe`), so a backend registered
later is covered without editing any file.  The selection is LIVE: `probe` is a
declared tag (test stubs were model-less and landed in every model), the rule is
a pure `_select(registry, tags_of)`, and `_missing_from_suite` reports a backend
registered after import instead of ignoring it.  `CONFIG_OWNER` (in
`tests/_flat_compute.py`) maps every flat leaf to the file that owns its config contract and each owner
asserts the mapping, so a new leaf fails at import rather than going silently
unswept.  `pytest tests/<file>.py` collects from the repo root without
`PYTHONPATH` (`tests/conftest.py` adds the directory).

**A test is `(config, params, sample) → numbers`, plus a refusal, plus the guard
on a pinned value.  An assertion about HOW a kernel works is not a test**: no
`te` ladders, no shared-memory formulas, no launch counters, no CSR internals, no
symbol lists, no register/spill counts (~160 such assertions were removed
deliberately).  Those levers are BENCHMARK-only — `split_fixed`, `fused`,
`bwd_mode` are A/B knobs for `tests/benchmark_s0f.py` / `benchmark_s0g.py`, and
`te`/spills are printed by `tests/benchmark_ampcache*.py` — and one measured
consequence is recorded: `[s0e4-split_nnz]` on the production shape sweeps
`norm=1.3` only, because at `norm=None` its `dcoeff` measures 1.1e-14 against a
1e-14 bound (true in the deleted per-kernel file too).


Benchmarks:
```bash
python tests/benchmark_backends.py       # cross-backend (8 backends)
python tests/benchmark_cuda_v2_vs_v3.py  # v2 linear vs v3 Catmull-Rom
python tests/benchmark_integrated.py     # Integrated vs CUDA via Fitter.get_nll()
python tests/benchmark_pwa_kernels.py    # pure-PWA family on a synthetic kernel config:
                                         # raw compute (P / NLL+grad) + full NLL
                                         # (integrated_pwa base=cuda_v4_pwa_cache)
                                         # --n-comp N --n-proj 2 --preset large -> 10^5-10^6
python tests/benchmark_cost_model.py      # the flat tile's cost model vs measured Mev/s
```
