"""The parameter-transform layer.

A **LEAF**: it imports only the standard library and numpy (sympy is imported
lazily by :class:`SympyTransform`), never another ``tabpwa`` module.  The rest
of the tree imports *it*; it is the part that can be extracted as a standalone
distribution.  Model-specific transforms stay outside — the particle-model
transforms beside their models, and ``tabpwa.param_plugins`` for the one
that reads the particle registry.
"""
from .boundary import Boundary, BoundTransform, START_GRAD
from .naming import (DEFAULT_COMPLEX_TAIL, complex_tail, phase_name,
                     set_complex_tail, reset_complex_tail)
from .complex_ops import polar_to_reim, reim_vjp
from .constraint import (CKProduct, VariableRegistry, NameResolution, Transform,
                         SympyTransform, LinearTransform, ScaleTransform,
                         FixedValueTransform, UnBlindTransform, Prior,
                         GaussianPrior, prior_from_dict, FixedOverride,
                         ConstraintManager, ParameterizedObjective,
                         transform_from_dict,
                         _register_transform as register_transform,
                         _register_prior as register_prior)

__all__ = [
    "Boundary", "BoundTransform", "START_GRAD",
    "DEFAULT_COMPLEX_TAIL", "complex_tail", "phase_name",
    "set_complex_tail", "reset_complex_tail",
    "polar_to_reim", "reim_vjp",
    "CKProduct", "VariableRegistry", "NameResolution", "Transform",
    "SympyTransform", "LinearTransform", "ScaleTransform",
    "FixedValueTransform", "UnBlindTransform", "Prior", "GaussianPrior",
    "prior_from_dict", "FixedOverride", "ConstraintManager",
    "ParameterizedObjective", "transform_from_dict",
    "register_transform", "register_prior",
]
