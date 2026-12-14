# The preprocessor seam — implementation

The momentum -> kernel-row stage: registered stages and pipelines.

## The preprocessor seam (`tabpwa/preprocess.py`)

The momentum → kernel-row stage is a REGISTERED component, selected like a
backend: `Fitter(preprocessor=…)` > `data.preprocessor` > `"default"` (a
REGISTERED alias of the reference stage, not a string special-case: an absent
spec resolves to it, and it maps to `numpy`), where a spec is a name,
`{"name": …, **kwargs}`, or a LIST — a **pipeline**.  Each
stage is an IMPLEMENTATION of the rows and is built from the DECAY TREE plus the
model's COLUMN DECLARATIONS — never from the model and never from a kernel
config (the angle layout and the per-topology phi-sum column are tree facts, so
`KinematicsPlan.build` and the `numpy` fill both derive them).  `numpy` (tag
`reference`) is the generic tree fill, `kernel` its compiled sibling and `legacy`
(TD only, and it refuses a tree that is not the 4pi shape) the fixed-order
24-row `momenta_to_data` fill — three STAGES, each chosen by the spec, none of
them branching on a model or a structure;
`model.build_event_data` is a COMPATIBILITY shim that delegates to the `numpy`
stage — every consumer (the loader, both toy engines, `scripts/mass_bin_*` and
the `benchmarks/` converters) asks `Fitter.preprocessor`, and a new call site
that reaches for the model is the back-channel this seam exists to close.  A
list is a PIPELINE and nothing more:
**one dict in, one dict out** — every stage is `data -> data`, so the pipeline is
a reduce and **no stage declares a role**.  The input dict carries `momenta`
`(n, n_finals, 4)` plus the per-event COLUMNS (`weight`, `bkg`, and any declared
extra such as `time`); the output is exactly what a kernel's `load_data` takes.
A stage that cannot accept what it is given fails on the CALL, not at
construction — for a DATA dict; a stage whose TREE is outside its domain
(`legacy` on a non-4pi tree) refuses at construction.  An unknown NAME still
fails at construction with the registered list.
A stage is built from the DECAY TREE (a model is the convenient form: it
supplies the tree and the declared columns) — no kernel config, resolved
eagerly or otherwise; build-time work belongs in `__init__` and `__call__` is
the per-sample path only.  Call sites:
`load_momenta_conf`, `generate_phsp`, `toy_pwa` (accept–reject and the background
loop) and `toy_generator` (the TD engine) — all of them used to call
`model.build_event_data`/`momenta_to_data` directly, so a registered
preprocessor would have changed only the fit; a precomputed `{prefix}_arr` sample
BYPASSES it (those arrays are already rows).  Two fixture values that named a
phantom stage are corrected: `config_amp.yml`'s duplicated `preprocessor:
p4_directly` (an amplitude-MODEL alias) is gone, and `config_angle.yml`'s
`[default, strip]` is `numpy` — `strip` never existed, and a list is now a
pipeline rather than "first entry wins".  Fixture `tests/test_preprocessor.py`.

**The compiled row kernel is the `kernel` registration** (`cpu/kernels_cpu_kin.c`
+ `cpu/_kin.py`), for `pwa`, `pwa_gen` and `flavour_tag_mix`:
`KinematicsPlan.build(tree)` turns the DECAY TREE into INDICES (leaf order, node
children, subtree members, block permutations, angle columns, the per-topology
phi-sum column) and the C kernel evaluates `mass`/`q`/`angle` for a batch — the
mass/q from the tree, the angles by the same triad/boost walk as
`decay_angles_vectorized` — with OpenMP over events.  `KinematicsPlan.build` reads
NO kernel config: `canonical_variables`/`phi_mix_for_chain` are tree facts.
The numpy stage is the REFERENCE: gated as a per-quantity MAX diff (mass/q at
1e-14, angles `< 1e-9` at the fp64 flow floor) on the fixture shapes, plus a
FIVE-final config (three levels, `n_res=2`), the pwa five-final path and a
`J=1/2` final.  It refuses only what the numpy fill would
SHAPE differently: the ALIGNMENT case — any SPINFUL final, single active
topology included (`kinematics.needs_alignment_columns` = `n_spinful > 0`, the
same predicate as `pwa_event_data_tree`'s `need_align = bool(spinful_names)`).
The compiled row kernel emits no alignment columns, so it cannot build such a
model at all.  The class branches on no model and no
structure: the model's DECLARED per-event columns (`extra_columns`, i.e.
`frac`/`time`) arrive as CONSTRUCTOR arguments, pass through, and a missing one
is filled with its declared default (`extra_defaults`, the TD `frac` 0.5 /
`time` 0.0) — a column the model declares nothing about is refused by name, so
a declared extra is never dropped silently and a `momenta`-only file loads.
The TD 4π geometry needs no branch: its tree-layout rows coincide with the
legacy 24-row fill (measured mass/q at 1e-14, angles at the fp64 flow floor, the
same `(n,48)/(n,72)/(n,24,3)` shapes).  `momenta_to_data` is now only that
function's own conversion; the model no longer routes to it, so the old
`dat_order`→`finals` order defect cannot recur there.  The TD toy engine
(`toy_generator`) applies that mapping itself before handing its momenta to the
preprocessor, which `tests/test_gen_toy.py` pins against
`momenta_to_data(ev["momenta"])`.
Measured on the five-final
config at 5·10⁵ events, same process, min-of-5: numpy 0.55 Mev/s (it is
single-threaded); kernel **6.5× per core** (3.55 Mev/s at `OMP_NUM_THREADS=1`)
and **80× at 16 threads** (44 Mev/s) — the ratio is threading plus the compiled
arithmetic, so quote it WITH the thread count (a loaded box reads lower).
The CM boost is its OWN port
(`pwa_build._boost_vec`, `beta = −P/E`); the angles' boost
(`momenta_to_angles._boost4_vec`) has the OPPOSITE sign — porting the wrong one
gave a 5.7 rad angle error, which is how the gate caught it.
