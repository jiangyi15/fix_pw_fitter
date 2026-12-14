"""
Particle model definitions for the amplitude analysis framework.

Each resonance lineshape is defined as a ``BaseModel`` subclass
registered via ``@register_model(name)``.  Models are instantiated
with ``build_particle(name, model="BW", **kwargs)``.

To add a custom model, create a new file in this directory that
imports from ``.base`` and uses ``@register_model``, then import it
in this ``__init__.py``::

    # particle_model/my_model.py
    import numpy as np
    from .base import BaseModel, register_model

    @register_model("MyCustom")
    class MyCustomModel(BaseModel):
        def gamma(self, m):
            return [np.exp(-m**2) + 0j]

    # particle_model/__init__.py
    from . import my_model   # noqa: F401
"""

from .base import (BaseModel, BasisModel, ALL_MODELS, register_model,
                   build_particle)
from . import models_builtin   # noqa: F401 — register built-in models
from . import bugg_model       # noqa: F401 — register Bugg model
from . import gs_rho_model     # noqa: F401 — register GS_rho model
from . import flatte_model     # noqa: F401 — FlatteC/FlatteGen
from . import bwr_model        # noqa: F401 — register BWR model
from . import ck_matrix_v2     # noqa: F401 — register ck_matrix_v2 model
from . import rho_omega_model  # noqa: F401 — register RhoOmega model
from . import rho_omega2_model  # noqa: F401 — register RhoOmega2 model
from . import rho_omega_bwr_model  # noqa: F401 — register RhoOmegaBWR model
from . import rho_omega_gs_model  # noqa: F401 — register RhoOmegaGS model
from . import interp_k_model    # noqa: F401 — InterpKModel base class
from . import exp_model         # noqa: F401 — register Exp model
from . import spline_k_model    # noqa: F401 — SplineKModel + ExpSpline
from . import svd_spline_k_model  # noqa: F401 — SVD-reduced spline-k models
from . import svd_2d_spline_k_model  # noqa: F401 — 2-parameter SVD spline-k
from . import ck_matrix_disp_v2 # noqa: F401 — register ck_matrix_disp_v2
from . import spline_gamma_model  # noqa: F401 — register BSpline model
from . import kmatrix_model       # noqa: F401 — register pipi_swave model
from . import kmatrix_n_model      # noqa: F401 — register kmatrix_n model
from . import kmatrix_n_ieps_model  # noqa: F401 — register the ieps variants
from . import exp_cheb_model      # noqa: F401 — register ExpCheb
from . import spline_c_idx_model  # noqa: F401 — register spline_c_idx
from .plotting import (DEFAULT_CONFIG, ModelPlot, model_curve, plot_argand,
                       plot_intensity, plot_model)
__all__ = [
    "BaseModel", "BasisModel", "ALL_MODELS", "register_model", "build_particle",
    "DEFAULT_CONFIG", "ModelPlot", "model_curve", "plot_argand", "plot_intensity",
    "plot_model",
]
