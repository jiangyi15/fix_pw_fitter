"""The complex parameter's polar chart and its VJP, on plain numbers.

A complex parameter is stored as two real slots, ``r`` and ``θ``:

    z = r · e^{i·θ}          x = r·cos θ          y = r·sin θ

``r`` is a **signed** radius (the fitter draws both slots from ``U(-π, π)``),
so the map is 2:1 — ``(r, θ)`` and ``(-r, θ+π)`` are the same ``z`` — and its
Jacobian is

    J = [[ cos θ,  -r·sin θ ],
         [ sin θ,   r·cos θ ]]           det J = r

The forward value is smooth everywhere and the VJP is finite at ``r = 0``
(``g_θ`` is zero there: the phase is not identifiable when the radius
vanishes).  The INVERSE is singular at the origin and is deliberately not
provided; a consumer that is defined on ``(re, im)`` takes the two numbers
from here and hands the cotangents back through :func:`reim_vjp`.

These are plain-array helpers for the reverse pipeline (the fitter).  For a
quantity built in forward mode (``tabpwa.fwd``), ``fwd.reim`` already carries
the same map as duals; a consumer that only wants the values can call
:func:`polar_to_reim` on the duals' ``.value`` and ``fwd`` for the tangents.
"""
import numpy as np

__all__ = ["polar_to_reim", "reim_vjp"]


def polar_to_reim(r, theta):
    """Forward map ``(x, y) = (r·cos θ, r·sin θ)``.

    Elementwise, no ``|r|``: a negative radius stays negative (the chart is a
    signed polar one, not a magnitude).  At ``r = 0`` both components are 0 for
    every phase.
    """
    return r * np.cos(theta), r * np.sin(theta)


def reim_vjp(gx, gy, r, theta):
    """``Jᵀ·(gx, gy)``: cotangents on ``(x, y)`` to cotangents on ``(r, θ)``.

    ``(g_r, g_θ) = (cos θ·gx + sin θ·gy,  r·(-sin θ·gx + cos θ·gy))``.

    ``gx``/``gy`` are ``∂L/∂x`` / ``∂L/∂y`` for a real ``L``; the result is
    ``(∂L/∂r, ∂L/∂θ)``.  Finite at ``r = 0``, where ``g_θ = 0``.
    """
    c, s = np.cos(theta), np.sin(theta)
    return c * gx + s * gy, r * (-s * gx + c * gy)