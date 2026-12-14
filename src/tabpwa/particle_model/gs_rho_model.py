"""Gounaris-Sakurai parametrisation for the rho(770) resonance.

Based on the TFPWA reference implementation (``breit_wigner.py``).
The propagator denominator is::

    GS(m) = 1 / (m0² - m² + fs(m²) - i·m0·Γ(m))

where Γ(m) is the running width and fs(m²) is the GS mass-shift term.
The numerator is a constant (handled by the framework).

YAML usage::

    particle:
      rho(770):
        mass: 0.775
        width: 0.149
        model: GS_rho
        L: 1                       # orbital angular momentum
        daug2Mass: 0.13957039      # π⁺ mass
        daug3Mass: 0.1349768       # π⁰ mass
"""

import numpy as np
from .base import BaseModel, register_model

# ── Helper functions (NumPy translation of TF reference) ────────


def _two_body_cm_mom(m, m1, m2, sheet=1):
    """Relative momentum for a two-body decay at mass *m*.

    ``p = ±sqrt((m² - (m1+m2)²)(m² - (m1-m2)²)) / (2m)``: ``sheet`` is the
    SIGN OF THE SQUARE ROOT (int ``1`` principal, ``−1`` the other branch) —
    the whole of a Riemann sheet here, so a multi-channel model can put each
    channel on its own branch.  Clamped to 0 below threshold on the real axis;
    a COMPLEX *m* takes the analytic continuation (no clamp), which is what
    the K-matrix pole search evaluates.
    """
    s = m ** 2
    m12s = (m1 + m2) ** 2
    m12d = (m1 - m2) ** 2
    p2 = (s - m12s) * (s - m12d)
    if np.iscomplexobj(p2):
        return sheet * np.sqrt(p2) / (2 * m)
    # Clamp to 0 below threshold, divide by (2m)² then sqrt
    p = sheet * np.sqrt(np.where(p2 > 0, p2, 0)) / (2 * m)
    return p



def _h_fun(s, m1, m2, sheet=1):
    """GS h(s) function.

    TFPWA reference::

        k = cal_monentum(m, m1, m2)   # standard q_cm (NO *m factor)
        return 2/pi * k/sqrt(s) * log((sqrt(s) + 2*k) / sm)

    ``sheet`` is the sign of ``k``'s square root (see
    :func:`_two_body_cm_mom`); ``sqrt(s)`` itself keeps its principal branch,
    so the log argument carries the flipped ``k``.
    """
    pi = np.pi
    sm = m1 + m2
    sqrt_s = np.sqrt(s)
    k = _two_body_cm_mom(sqrt_s, m1, m2, sheet)  # standard q_cm, NO *m
    return (2.0 / pi) * (k / sqrt_s) * np.log((sqrt_s + 2.0 * k) / sm)


def _dh_ds_fun(s, m1, m2, sheet=1):
    """Derivative dh/ds at *s*."""
    pi = np.pi
    sqrt_s = np.sqrt(s)
    k = _two_body_cm_mom(sqrt_s, m1, m2, sheet)
    ret = _h_fun(s, m1, m2, sheet) * (1.0 / (8.0 * k ** 2) - 1.0 / (2.0 * s))
    ret = ret + 1.0 / (2.0 * pi * s)
    return ret


def _d_fun(s, m1, m2):
    """GS D(s) function (used for normalisation).

    TFPWA reference::

        k = cal_monentum(m, m1, m2)   # standard q_cm (NO *m factor)
        sm24 = (sm*sm)/4
        ret = 3/pi * sm24/k² * log((m+2k)/sm) + m/(2*pi*k) - sm24*m/(pi*k³)
    """
    pi = np.pi
    sm = m1 + m2
    m = np.sqrt(s)
    k = _two_body_cm_mom(m, m1, m2)  # standard q_cm, NO *m
    sm24 = (sm * sm) / 4.0
    ret = (3.0 / pi) * sm24 / k ** 2 * np.log((m + 2.0 * k) / sm)
    ret = ret + m / (2.0 * pi * k)
    ret = ret - sm24 * m / (pi * k ** 3)
    return ret


def _fs_fun(s, m2, gam, m1, m2m, sheet=1):
    """GS mass-shift function fs(s).

    TFPWA reference::

        k_s  = cal_monentum(sqrt(s), m1, m2m)    # standard q_cm, NO *m
        k_m2 = cal_monentum(sqrt(m2), m1, m2m)   # standard q_cm, NO *m
        f = gam * m2 / k_m2**3 * [k_s**2*(h(s)-h(m2)) + (m2-s)*k_m2**2*dh_ds(m2)]
    """
    k_s = _two_body_cm_mom(np.sqrt(s), m1, m2m, sheet)   # standard q_cm
    k_m2 = _two_body_cm_mom(np.sqrt(m2), m1, m2m)  # reference: principal
    f = gam * m2 / k_m2 ** 3
    f *= k_s ** 2 * (_h_fun(s, m1, m2m, sheet) - _h_fun(m2, m1, m2m)) \
         + (m2 - s) * k_m2 ** 2 * _dh_ds_fun(m2, m1, m2m)
    return f


def _bprime_poly(L, z):
    """Blatt-Weisskopf barrier polynomial at order *L*."""
    coeff = {
        0: [1.0],
        1: [1.0, 1.0],
        2: [1.0, 3.0, 9.0],
        3: [1.0, 6.0, 45.0, 225.0],
        4: [1.0, 10.0, 135.0, 1575.0, 11025.0],
        5: [1.0, 15.0, 315.0, 6300.0, 99225.0, 893025.0],
    }
    c = coeff.get(L, [1.0])
    # Horner's method for polyval
    val = np.zeros_like(z)
    for ci in c:
        val = val * z + ci
    return val


def _bprime(L, q, q0, d):
    """Blatt-Weisskopf barrier factor B'_L(q, q0, d)."""
    z = (q * d) ** 2
    z0 = (q0 * d) ** 2
    num = np.sqrt(_bprime_poly(L, z0))
    den = np.sqrt(_bprime_poly(L, z))
    return num / den


# ── GS-family shape-parameter preparation ───────────────────────
# The reference scale (M_ref, q0/k0) and daughter masses are resolved
# ONCE — on the first gamma/fixed_shape call — from the model config and
# the decay tree (when attached by then), then cached on the model.
# The shape functions never read the config at call time.

def gs_unit(m, M, L=1, d=3.0, d2=None, d3=None, sheet=1):
    """The GS complex unit ``Γ(m)/g0 + i·fs(m²)/M``.

    ``D_GS(s) = M² − s − i·M·g0·gs_unit(m) = M² − s + g0·fs − i·M·Γ``.
    Complex and DIMENSIONLESS in the width: the coupling supplies ``g0``.
    Shared by ``GS_rho``'s ``gamma()`` and by the K-matrix GS variants, whose
    phase space IS this unit (one pole ⇒ GS exactly, ``bf² = M·Γ0``).

    A complex ``m`` is the analytic continuation (principal branches, no
    below-threshold clamp) — the K-matrix pole search evaluates this at a
    complex mass.  A real ``m`` keeps the exact previous path.
    """
    d2 = 0.13957039 if d2 is None else float(d2)
    d3 = 0.1349768 if d3 is None else float(d3)
    m_arr = np.asarray(m)
    if not np.iscomplexobj(m_arr):
        m_arr = m_arr.astype(float)
    q = _two_body_cm_mom(m_arr, d2, d3, sheet)
    q0 = _two_body_cm_mom(float(M), d2, d3)      # reference: principal
    gamma_run = _gamma_run(m_arr, 1.0, q, q0, int(L), float(M), float(d))
    fs_val = _fs_fun(m_arr ** 2, float(M) ** 2, 1.0, d2, d3, sheet)
    return gamma_run + 1j * fs_val / float(M)


class GSModelBase(BaseModel):
    """Shared GS-family base: one-time shape-parameter preparation.

    Mixin for the GS-family models (``GS_rho``, ``RhoOmega``,
    ``RhoOmegaBWR``, ``RhoOmegaGS``).  On the first shape call, the
    reference scale and daughter masses are resolved from the model
    config and the decay tree (when attached by then), cached on the
    instance, and reused afterwards — the shape functions never read the
    config at call time.  Subclasses may override the ``_DEF_*`` /
    ``_def_*`` class attributes for their defaults.
    """

    _DEF_MASS = 0.775
    _DEF_WIDTH = 0.149
    _def_m2 = 0.13957039
    _def_m3 = 0.1349768

    def _ensure_shape_params(self):
        """Resolve the shape parameters once (idempotent); later calls are no-ops.

        Reads the model config and the decay-tree daughter masses (when
        the tree is attached at the time of the first call) and stores
        the result as instance attributes (``_M_ref``, ``_g0``, ``_L``,
        ``_bw_d``, ``_dm2``, ``_dm3``, ``_m_om``, ``_w_om``).
        """
        if getattr(self, "_gs_ready", False):
            return
        kwargs = self.kwargs
        self._M_ref = float(kwargs.get("M", kwargs.get("mass",
                                                       self._DEF_MASS)))
        self._g0 = float(kwargs.get("width", self._DEF_WIDTH))
        self._L = int(kwargs.get("L", 1))
        self._bw_d = float(kwargs.get("d", 3.0))
        self._dm2 = float(kwargs.get("daug2Mass", self._def_m2))
        self._dm3 = float(kwargs.get("daug3Mass", self._def_m3))
        self._m_om = float(kwargs.get("omega_mass",
                                      kwargs.get("mass2", 0.78266)))
        self._w_om = float(kwargs.get("omega_width",
                                      kwargs.get("width2", 0.00868)))
        parent = getattr(self, "_parent", None)
        if parent is not None and getattr(parent, "_decays", None):
            self._dm2 = float(parent._decays[0].outs[0].mass)
            self._dm3 = float(parent._decays[0].outs[1].mass)
        self._gs_ready = True


def _gamma_run(m, g0, q, q0, L, m0, d):
    """Running width Γ(m) for the relativistic BW."""
    qq0 = (q / q0) ** (2 * L + 1)
    mm0 = m0 / m
    bp = _bprime(L, q, q0, d) ** 2
    return g0 * qq0 * mm0 * bp


# ── Model class ─────────────────────────────────────────────────


@register_model("GS_rho")
class GSRhoModel(GSModelBase):
    """Gounaris-Sakurai lineshape for the rho(770) resonance.

    The ``gamma(m)`` return value encodes both the running width
    and the GS mass-shift term such that::

        bw_dom = m0² - m² - i·m0·g0·gamma(m)
               = m0² - m² + fs(m²) - i·m0·Γ(m)

    which matches the GS denominator.

    Parameters from YAML config:
        mass          — pole mass m0
        width         — nominal width g0
        L             — orbital angular momentum (default 1)
        d             — impact parameter in GeV⁻¹ (default 3.0)
        daug2Mass     — first daughter mass (default π⁺, 0.13957039)
        daug3Mass     — second daughter mass (default π⁰, 0.1349768)


    .. plot-script::

        import matplotlib.pyplot as plt
        import tabpwa

        # the model-specific part of `particle.res`
        particle = {'model': 'GS_rho', 'mass': 0.775, 'width': 0.1}

        ax = tabpwa.plot_model(
            "GS_rho",
            config=particle,
            label='width = 0.1',
        )
        tabpwa.plot_model(
            "GS_rho",
            ax=ax,
            config={**particle, 'width': 0.05},
            label='width = 0.05',
        )
        tabpwa.plot_model(
            "GS_rho",
            ax=ax,
            config={**particle, 'width': 0.2},
            label='width = 0.2',
        )

        plt.show()

    """

    def get_defaults(self):
        return {f"{self.name}_mass": float(self.kwargs.get("mass", 0.775)),
                f"{self.name}_width": float(self.kwargs.get("width", 0.149))}

    def gamma(self, m):
        self._ensure_shape_params()
        M  = self._M_ref
        L  = self._L
        d  = self._bw_d
        m2 = self._dm2
        m3 = self._dm3

        return [gs_unit(m, M, L, d, m2, m3)]
