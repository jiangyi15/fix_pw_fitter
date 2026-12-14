# Getting started

## Install

```bash
pip install -e .                 # NumPy reference backend (the CUDA kernels
                                 # need nvcc at build time, not a pip extra)
pip install -e ".[mpi]"          # + mpi4py for the MPI backends
pip install -e ".[onnx]"         # + onnx / onnxruntime
pip install -e ".[dev]"          # + pytest
```

The platform families (`tabpwa.cuda`, `tabpwa.cpu`) are optional imports; the
NumPy references run everything on their own.  `python -m tabpwa --version`
reports the single source of the version (`src/tabpwa/_version.py`).

## A first fit

The tutorials generate their own deterministic toy data:

```bash
python tutorials/generate_data.py          # writes the gitignored tutorials/*.npz
./fit.sh                                   # full pipeline
python run_fit.py --config tutorials/config.yml --fit --maxiter 1000 \
                  --backend auto      # NumPy references; integrated_pwa's nested
                                      # base is the CUDA kernel, once built
```

A config names the inputs, the decay chain and one entry per particle under
`particle:` — each with its `J`, `P`, `mass` and `model:`:

```yaml
data:
  data: ./data.npy
  phsp: ./phsp.npy
  dat_order: [pip, pim, eta]

decay:
  jpsi: [[res, eta]]
  res: [[pip, pim]]

particle:
  $top: jpsi
  $finals: [pip, pim, eta]
  jpsi: {J: 1, P: -1, mass: 3.0968}
  pip:  {J: 0, P: -1, mass: 0.13957}
  pim:  {J: 0, P: -1, mass: 0.13957}
  eta:  {J: 0, P: -1, mass: 0.5479}
  res:  {J: 1, P: -1, mass: 0.775, width: 0.149, model: GS_rho}
```

One `dat_order` entry per final-state momentum, with **distinct** names (the
Fitter maps each final to its column by name).

The `model:` key selects a registered particle model (the auto-generated
[model index](generated/models_index.md) lists them all, with each class's
documentation, its illustrative plot and the script that reproduces it); the
other keys are that model's own (knots, mass lists, tabulated files, …).  The
data/phsp files are yours; the tutorial writes its own.

## Choosing a backend

A backend is registered per amplitude-model name; the `Fitter` asks
`backends_for_model(model.name)` and resolves that model's `"default"`.
`--backend auto` follows each model's availability rule.  Capability tags are
declared at registration and are what tests and `auto` select by — see
[`guides/backends.md`](guides/backends.md).

## Where to go next

- how the three layers fit together: [`guides/architecture.md`](guides/architecture.md);
- the amplitude models and their bases: [`guides/amplitude_models.md`](guides/amplitude_models.md);
- parameter transforms, bounds and priors: [`guides/parameter_transforms.md`](guides/parameter_transforms.md);
- the preprocessor seam: [`guides/preprocess.md`](guides/preprocess.md);
- joint fits: [`guides/joint_fit.md`](guides/joint_fit.md);
- MPI / Slurm / remote: [`guides/mpi_backend.md`](guides/mpi_backend.md),
  [`guides/mpi_service.md`](guides/mpi_service.md),
  [`guides/slurm.md`](guides/slurm.md);
- building and packaging: [`guides/build.md`](guides/build.md).

## Building these docs

```bash
pip install -e ".[docs]"
sphinx-build -b html -W docs docs/_build     # or: make -C docs html
```

`docs/generated/` is written by the build (models, backends and their figures);
it is git-ignored.

## Tests and benchmarks

```bash
pytest tests/ -v                         # the full suite
pytest tests/test_plotting.py            # the model plot helper
python tests/validate_gradients.py       # 3-point gradient validation (a script)
python tests/benchmark_backends.py       # cross-backend benchmark
```

Test data is self-contained under `tests/`: the configs live there and
`tests/conftest.py` generates the deterministic lineshape tables in the exact
formats the models load.
