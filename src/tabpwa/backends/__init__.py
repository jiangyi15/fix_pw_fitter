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

#: The PLATFORM families are optional: each is imported only for the
#: registrations its modules perform, and an install may ship core alone (or
#: carry the family in its own distribution).  A family that is not installed
#: is simply absent from the registry, so ``auto`` must only name leaves it can
#: see — which it does.
#:
#: Only ``ModuleNotFoundError`` about the FAMILY ITSELF means "not installed".
#: A missing DEPENDENCY of a family (``cffi``, a broken install) is a real
#: problem and is re-raised rather than silently read as "no CUDA on this box",
#: the same rule the GPU probe follows.
LOADED_FAMILIES = []


def _is_absent(exc, module):
    """Does *exc* mean "*module* is not installed" (rather than it is broken)?

    True when the missing name IS the candidate or a PARENT of it (``tabpwa.cuda``
    missing makes ``tabpwa.cuda.backends`` absent, not broken), and — for a
    module inside the package — when the miss is anywhere under ``tabpwa.``
    (a family whose own submodule is absent is not installed either, while its
    missing DEPENDENCY is).  Anything else (``cffi``, ``onnxruntime``) is a
    broken install and must surface.
    """
    name = exc.name or ""
    if not name:
        return False
    if name == module or module.startswith(name + "."):
        return True
    return module.startswith("tabpwa.") and name.startswith("tabpwa.")


def _load_family(label, *candidates):
    """Import the first *candidate* that is installed; record *label*.

    A family is a SUBPACKAGE, and a split distribution keeps that path: its
    wheel owns ``tabpwa/cuda/`` (and must NOT carry the parent
    ``tabpwa/__init__.py``, which belongs to the core install — a second copy
    overwrites it and its uninstall deletes it, measured).  So
    ``tabpwa.cuda.backends`` is the SAME import whether the family is bundled
    or installed separately, and its ``@register_backend`` calls run here
    either way.  More than one candidate remains supported for a family
    shipped under a different module name; the first installed one wins.
    Installing such a package means its code runs at ``import tabpwa`` — the
    trust an installed distribution already carries.
    """
    import importlib

    for module in candidates:
        try:
            importlib.import_module(module)
        except ModuleNotFoundError as exc:
            if not _is_absent(exc, module):
                raise
            continue
        LOADED_FAMILIES.append(label)
        return True
    return False


_load_family("cuda", "tabpwa.cuda.backends")
_load_family("cpu", "tabpwa.cpu.backends")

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
]
