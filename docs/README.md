# Documentation

Two kinds, kept apart on purpose:

* **design** — what should exist and why.  Normative, and allowed to describe
  something that is not built yet.  It carries no measurements of the tree.
* **implementation** — what the tree actually does: files, API, measured
  behaviour, gates, limits.  It records deviations from the design.

A design and its implementation are SEPARATE files.  If they disagree, the
design is the intent and the implementation file is the bug.  Write a change in
the design first; then update the implementation file with what was built.

| file | kind | status |
|---|---|---|
| [`mpi_backend_design.md`](mpi_backend_design.md) | design | implemented (v1) |
| [`mpi_backend.md`](mpi_backend.md) | implementation | in the tree; measurements + gates |
| [`slurm.md`](slurm.md) | implementation / deployment | guidance for Slurm jobs |
| [`mpi_service_design.md`](mpi_service_design.md) | design | implemented (v1) — driver + subprocess MPI workers |
| [`mpi_service.md`](mpi_service.md) | implementation | in the tree; measurements + gates |
| [`remote_protocol_design.md`](remote_protocol_design.md) | design (draft standard) | **not implemented** (prototype stashed; open questions in §14) |
| [`likelihood_layer.md`](likelihood_layer.md) | design | **not implemented** |
| [`decay_model_design.md`](decay_model_design.md) | design | implemented v1 (registry + `H` basis; CP stays refused) |
| [`decay_model.md`](decay_model.md) | implementation | v1 in the tree; files, behaviour, limits, gates |
| [`path_map.md`](path_map.md) | implementation / usage | in the tree |
| [`backends.md`](backends.md) | implementation | the generated backend catalog + selection rules; measured notes in `backends_notes.md` |
| [`backends_notes.md`](backends_notes.md) | implementation | the measured per-backend notes and kernel history |
| [`build.md`](build.md) | implementation | CUDA/CPU builds, packaging, split wheels, AppImage |
| [`preprocess.md`](preprocess.md) | implementation | the momentum → row stage and its pipeline |
| [`fwd.md`](fwd.md) | implementation | forward-mode duals (`tabpwa.fwd`) |
| [`amplitude_models.md`](amplitude_models.md) | implementation | polarised, basis (`pwa_gen`), `resolution_size`, spline, barriers |
| [`joint_fit.md`](joint_fit.md) | implementation | `JointFitter`, broadcast, stacked plots |
| [`dispersive_design.md`](dispersive_design.md) | design | **not implemented** |
| [`parameter_transforms.md`](parameter_transforms.md) | implementation | `tabpwa/param/`: pipeline, bounds, priors, `CKProduct` |
| [`architecture.md`](architecture.md) | implementation | three layers, event data, data flow, CK layout, sizing |
| [`toy.md`](toy.md) | implementation | toy samples: law, ceiling, cache, background column |
| [`monitor.md`](monitor.md) | implementation | subprocess sampling and the `free_bytes` probe |

`AGENTS.md` is the agent RULEBOOK: policies, invariants, the compact backend
catalog and this map.  Detail — the measurements, build recipes, model
internals, the data flow — lives in this directory, one topic per file.
