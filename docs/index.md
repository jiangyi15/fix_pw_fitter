# tabpwa

An amplitude-analysis fitting framework: NumPy / CUDA / ONNX backends,
Wirtinger gradients, and a BFGS fit with constraints over partial-wave
amplitudes and decay chains.

```{toctree}
:maxdepth: 1
:caption: Start here

getting_started
guides/architecture
README
```

```{toctree}
:maxdepth: 1
:caption: Guides

guides/amplitude_models
guides/backends
guides/backends_notes
guides/decay_model
guides/parameter_transforms
guides/preprocess
guides/fwd
guides/joint_fit
guides/likelihood_notes
guides/toy
guides/monitor
guides/path_map
guides/mpi_backend
guides/mpi_service
guides/slurm
guides/build
```

```{toctree}
:maxdepth: 1
:caption: Design

design/decay_model_design
design/dispersive_design
design/likelihood_layer
design/mpi_backend_design
design/mpi_service_design
design/remote_protocol_design
design/tfpwa_api_design
```

```{toctree}
:maxdepth: 1
:caption: Reference

generated/models_index
generated/backends_index
```

Every document is either a **design** (what should exist and why; normative,
may describe something not built) or an **implementation** (what the tree
does: files, API, measurements, gates, limits).  [`README`](README.md) is the
catalogue of which is which; `AGENTS.md` in the repository root is the
rulebook (policies, invariants, the compact catalog).
