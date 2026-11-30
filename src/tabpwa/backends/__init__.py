"""
Compute backends for tabpwa Fitter.

Each backend wraps a kernel implementation with a uniform interface.
Backends are registered with ``@register_backend(name, model=...)`` (a
single name per decorator; stack it for aliases) and instantiated via
:func:`create_backend`.  ``model`` is the amplitude-model *name* (a string)
or ``None`` for a model-independent backend; each model derives its valid
backend set from :func:`backends_for_model`.

:func:`create_backend` accepts a plain name or a dict::

    create_backend("cuda_v3", kc)
    create_backend({"name": "integrated", "base": "cuda_v3"}, kc)

Kwargs are passed through to the constructor unchanged; composers such as
``integrated`` / ``shard`` receive their nested ``base`` / ``backends``
specs unchanged and resolve them with :func:`create_backend` themselves.

Concrete implementations live with their platform: the CUDA family in
:mod:`tabpwa.cuda` (``cuda.backends`` for the v2/v3/v4/v5/polarised classes,
one ``flat_*_backend`` module per flat kernel) and the CPU family in
:mod:`tabpwa.cpu` (``cpu.backends`` imports them).  Both are OPTIONAL imports
(see :data:`LOADED_FAMILIES`): a family that is not installed registers
nothing, so an install may ship core alone or carry a family in its own
distribution.  This package keeps the
interface/registry, the composers and transports (``integrated*``, ``auto``,
``_fixed_coeff``, ``shard``, ``mpi*``) and the NumPy/ONNX references.
"""
from .core import ALL_BACKENDS, UNIVERSAL_BACKENDS, MODEL_BACKENDS, \
    register_backend, backends_for_model, backend_class, \
    backend_tags, \
    resolve_backend_spec, create_backend, DataHandle, ComputeBackend, \
    PlainHandle

from . import numpy_backend        # noqa: F401 — register NumpyBackend

# The PLATFORM families are optional; `_families` owns the
# "absent vs broken" rule and the record of what loaded.
from ._families import LOADED_FAMILIES, load_family

load_family("cuda", "tabpwa.cuda.backends")
load_family("cpu", "tabpwa.cpu.backends")

from . import onnx_backend         # noqa: F401 — register ONNXBackend
from . import integrated_backend   # noqa: F401 — register IntegratedBackend
from . import shard_backend        # noqa: F401 — register ShardBackend
from . import mpi_backend        # noqa: F401 — register MPIBackend
from . import mpi_service_backend  # noqa: F401 — register MPIServiceBackend
from . import _fixed_coeff  # noqa: F401 — register fixed_coeff
from . import numpy_pwa_backend    # noqa: F401 — register NumpyPWABackend
from . import numpy_flat_backend  # noqa: F401 — register NumpyFlatBackend
from . import polarised_backend    # noqa: F401 — register PolarisedBackend
from . import integrated_pwa_backend  # noqa: F401 — register IntegratedPWABackend
from . import integrated_pwa_gen_backend  # noqa: F401 — register IntegratedPWAFlatBackend
from . import auto_backend  # noqa: F401 — register auto
from . import streaming  # noqa: F401 — register streaming (chunked delegate)

__all__ = [
    "ALL_BACKENDS", "UNIVERSAL_BACKENDS", "MODEL_BACKENDS",
    "register_backend", "backends_for_model", "backend_class",
    "backend_tags",
    "resolve_backend_spec", "create_backend", "DataHandle", "ComputeBackend",
    "LOADED_FAMILIES",
]
