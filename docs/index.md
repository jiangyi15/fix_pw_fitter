# tabpwa documentation

The **map** is [`README`](README.md): every document is either a **design**
(what should exist and why; normative, allowed to describe something not yet
built) or an **implementation** (what the tree actually does — files, API,
measurements, gates, limits).  If a design and its implementation disagree,
the design is the intent and the implementation file is the bug.

`AGENTS.md` (repository root) is the rulebook; this site is the detail.

```{toctree}
:maxdepth: 1

generated/models_index
generated/backends_index
README
amplitude_models
architecture
backends
backends_notes
build
decay_model
decay_model_design
dispersive_design
fwd
joint_fit
likelihood_layer
monitor
mpi_backend
mpi_backend_design
mpi_service
mpi_service_design
parameter_transforms
path_map
preprocess
remote_protocol_design
slurm
toy
```
