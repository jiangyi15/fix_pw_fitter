"""
tabpwa — Amplitude analysis fitting framework.

Provides a complete pipeline for partial wave amplitude analysis:
  - Config loading (particle models, decay chains)
  - NumPy and CUDA compute kernels with exact gradients
  - Parameter constraint management (fixed, same, scale)
  - Global Fitter class for optimizer-ready NLL computation
"""

from ._version import __version__

from .config_loader import Config
from .numpy_kernel import NumpyKernel
from .param import (
    CKProduct, Boundary, BoundTransform,
    VariableRegistry, ConstraintManager,
    Transform, SympyTransform,
    transform_from_dict,
    Prior, GaussianPrior,
    prior_from_dict,
)
from .param_plugins import BWParamsTransform

try:                       # public alias for the CUDA v3 kernel
    from .cuda._v3 import CUDAKernelV3 as CUDAKernel
except Exception:
    CUDAKernel = None

from .fitter import Fitter, load_fit
from .fit_result import FitResult
from . import backends
from . import constrain_plugins  # noqa: F401 — register constraint handlers
from .bw_form_factor import (
    BarrierFactor,
    barrier_names,
    build_barrier,
    form_factor,
    register_barrier,
)
from . import build_defaults
from .particle_model.plotting import (DEFAULT_CONFIG, ModelPlot, model_curve,
                                      plot_argand, plot_intensity, plot_model)

__all__ = [
    "__version__",
    "Config",
    "NumpyKernel",
    "CUDAKernel",
    "CKProduct",
    "Boundary",
    "BoundTransform",
    "VariableRegistry",
    "ConstraintManager",
    "Transform",
    "BWParamsTransform",
    "SympyTransform",
    "transform_from_dict",
    "Prior",
    "GaussianPrior",
    "prior_from_dict",
    "Fitter",
    "load_fit",
    "FitResult",
    "backends",
    "bw_form_factor",      # the MODULE (see the packaging gate)
    "form_factor",         # the function, under a name that cannot shadow it
    "BarrierFactor",
    "register_barrier",
    "build_barrier",
    "barrier_names",
    "build_defaults",
    "DEFAULT_CONFIG",
    "ModelPlot",
    "model_curve",
    "plot_argand",
    "plot_intensity",
    "plot_model",
]
