# Documentation

`tabpwa` is an amplitude-analysis fitting framework; this directory is its
documentation.  Two kinds of document are kept apart on purpose:

* **design** — what should exist and why.  Normative, and allowed to describe
  something that is not built yet.  It carries no measurements of the tree.
* **implementation** — what the tree actually does: files, API, measured
  behaviour, gates, limits.  It records deviations from the design.

A design and its implementation are SEPARATE files.  If they disagree, the
design is the intent and the implementation file is the bug.  Write a change in
the design first; then update the implementation file with what was built.
The landing pages (`index.md`, `README.md`) and the getting-started guide are
navigation; every topic document below is one of the two kinds.

`AGENTS.md` in the repository root is the agent RULEBOOK: policies, invariants,
the compact catalogs and this map.  Detail — measurements, build recipes, model
internals, the data flow — lives here, one topic per file.

## Start here

| file | kind | what it gives you |
|---|---|---|
| [`getting_started.md`](getting_started.md) | getting started | install, first fit, backend choice, tests |
| [`architecture.md`](guides/architecture.md) | implementation | the three layers, event data, data flow, CK layout, sizing |

## Guides (implementation — what the tree does)

| file | subject |
|---|---|
| [`amplitude_models.md`](guides/amplitude_models.md) | polarised, basis (`pwa_gen`), `resolution_size`, spline, barriers |
| [`backends.md`](guides/backends.md) | the generated backend catalog and the selection rules |
| [`backends_notes.md`](guides/backends_notes.md) | measured per-backend notes and kernel history |
| [`decay_model.md`](guides/decay_model.md) | decay models, the `H` coupling basis: files, behaviour, limits, gates |
| [`parameter_transforms.md`](guides/parameter_transforms.md) | `tabpwa/param/`: pipeline, bounds, priors, `CKProduct` |
| [`preprocess.md`](guides/preprocess.md) | the momentum → row stage and its pipeline |
| [`fwd.md`](guides/fwd.md) | forward-mode duals (`tabpwa.fwd`) |
| [`joint_fit.md`](guides/joint_fit.md) | `JointFitter`, broadcast, stacked plots |
| [`likelihood_notes.md`](guides/likelihood_notes.md) | likelihood layer: current-tree deviations and the measured cost baseline |
| [`toy.md`](guides/toy.md) | toy samples: law, ceiling, cache, background column |
| [`monitor.md`](guides/monitor.md) | subprocess sampling and the `free_bytes` probe |
| [`path_map.md`](guides/path_map.md) | path remapping: one config, local and remote |
| [`mpi_backend.md`](guides/mpi_backend.md) | the MPI backend in the tree: measurements + gates |
| [`mpi_service.md`](guides/mpi_service.md) | the MPI service backend: driver + subprocess workers |
| [`slurm.md`](guides/slurm.md) | running the `mpi` backend under Slurm |
| [`build.md`](guides/build.md) | CUDA/CPU builds, packaging, split wheels, AppImage |

## Design (what should exist)

| file | status |
|---|---|
| [`decay_model_design.md`](design/decay_model_design.md) | implemented v1 (registry + `H` basis; CP stays refused) |
| [`mpi_backend_design.md`](design/mpi_backend_design.md) | implemented (v1) |
| [`mpi_service_design.md`](design/mpi_service_design.md) | implemented (v1) — driver + subprocess MPI workers |
| [`remote_protocol_design.md`](design/remote_protocol_design.md) | **not implemented** (draft standard; open questions in §14) |
| [`likelihood_layer.md`](design/likelihood_layer.md) | **not implemented** |
| [`dispersive_design.md`](design/dispersive_design.md) | **not implemented** |
| [`tfpwa_api_design.md`](design/tfpwa_api_design.md) | **not implemented** |

## Reference (generated)

| page | source |
|---|---|
| [`generated/models_index.md`](generated/models_index.md) | `ALL_MODELS`, `AMPLITUDE_MODELS`, `ALL_DECAY_MODELS` — one page per registered model; the particle/basis pages carry their illustrative plot and the script that draws it |
| [`generated/backends_index.md`](generated/backends_index.md) | `UNIVERSAL_BACKENDS` + `MODEL_BACKENDS`, with each backend's declared tags |

Both are rebuilt from the registries on every documentation build
(`docs/_ext/model_index.py`), so they cannot drift from the code.  They are
git-ignored, so the links above resolve in the built site (not in a plain
checkout).

## Building these docs

```bash
pip install -e ".[docs]"
sphinx-build -b html -W docs docs/_build     # or: make -C docs html
```
