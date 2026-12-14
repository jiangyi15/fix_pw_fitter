"""Built-in particle model implementations.

Each model registers itself via the ``@register_model`` decorator
and is available through ``build_particle(model=...)``.
"""

import math

import numpy as np
from .base import BaseModel, BasisModel, register_model
from tabpwa.param import Transform


# ── Standard Breit-Wigner ────────────────────────────────────────

@register_model("BW")
class BWModel(BaseModel):
    """Standard relativisitic Breit-Wigner lineshape.

    ``gamma(m) = 1``  (constant width).


    .. plot-script::

        import matplotlib.pyplot as plt
        import tabpwa

        # the model-specific part of `particle.res`
        particle = {'model': 'BW', 'mass': 0.775, 'width': 0.1}

        ax = tabpwa.plot_model(
            "BW",
            config=particle,
            label='width = 0.1 (default)',
        )
        tabpwa.plot_model(
            "BW",
            ax=ax,
            config={**particle, 'width': 0.05},
            label='width = 0.05',
        )
        tabpwa.plot_model(
            "BW",
            ax=ax,
            config={**particle, 'width': 0.2},
            label='width = 0.2',
        )

        plt.show()

    """


# ── Fix mass/width transform (auto-fixes mass & width params) ────

class _FixMassWidthTransform(Transform):
    """Pass-through transform that auto-fixes mass and width parameters.

    ``input_names = []``, ``output_names = [mass_name, width_name]``.
    The transform carries the default values so the constraint manager
    can set them as fixed overrides instead of hardcoded 0.0.
    """

    _has_inverse = True

    def __init__(self, mass_name, width_name, mass_default=0.775, width_default=0.1):
        self.input_names = []
        self.output_names = [mass_name, width_name]
        self._fixed = {mass_name: float(mass_default), width_name: float(width_default)}

    def forward(self, d):
        """Override mass and width with their fixed config values."""
        return {**d, **self._fixed}

    def backward(self, grad_out, d_in=None):
        return {}

    def inverse(self, d):
        return d


# ── Fixed-shape base ────────────────────────────────────────────

class FixedShapeModel(BaseModel):
    """Base for pre-computed fixed-shape models.

    Subclasses override ``fixed_shape(m)`` to return the **complex
    amplitude** :math:`A(m)` (i.e. the full lineshape value, typically
    the product of propagators).

    The base class converts this to ``gamma(m)`` automatically::

        gamma(m) = (m₀² − m² − 1/A(m)) / (i·m₀·g₀)

    so the kernel reproduces the desired shape.

    Mass and width are auto-fixed via Transform (not fitted).
    All shape parameters come from the YAML config.

    Example::

        @register_model("MyProduct")
        class MyProduct(FixedShapeModel):
            def fixed_shape(self, m):
                m0 = float(self.kwargs["mass"])
                g0 = float(self.kwargs.get("width", 0.1))
                # Amplitude = BW₁ · BW₂
                bw1 = 1 / (m0**2 - m**2 - 1j*m0*g0)
                bw2 = 1 / (1.2**2 - m**2 - 1j*1.2*0.05)
                return bw1 * bw2
    """

    def fixed_shape(self, m):
        """Return the complex amplitude A(m).

        Subclasses MUST override this.  Read parameters from
        ``self.kwargs`` (set from YAML config).
        """
        raise NotImplementedError

    def gamma(self, m):
        m0 = float(self.kwargs.get("mass", 0.775))
        g0 = float(self.kwargs.get("width", 0.1))
        A = self.fixed_shape(m)
        # Convert amplitude → gamma(m) for the kernel BW denominator
        #   A = 1/(m₀² − m² − i·m₀·g₀·γ)  →  γ = (m₀² − m² − 1/A) / (i·m₀·g₀)
        gamma_m = (m0**2 - m**2 - 1.0/A) / (1j * m0 * g0)
        return [gamma_m]

    def get_defaults(self):
        return {}  # no free params — all fixed via Transform

    def make_mass_width_transform(self):
        return _FixMassWidthTransform(
            f"{self.name}_mass", f"{self.name}_width",
            mass_default=float(self.kwargs.get("mass", 0.775)),
            width_default=float(self.kwargs.get("width", 0.1)),
        )


# ── Linear amplitude: A(m) = k·(m − m₀) ──────────────────────────

@register_model("linear")
class LinearShapeModel(FixedShapeModel):
    """Linear amplitude ``A(m) = k·(m − m₀)`` (fixed shape).

    A fixed-shape model whose amplitude is a linear function of the
    mass offset.  :class:`FixedShapeModel` converts it to the gamma row
    so the kernel's BW denominator reproduces the shape.  All
    parameters (mass, k) are fixed from the YAML config — nothing is
    fitted.

    YAML example::

        particle:
          my_res:
            mass: 1.0
            k: 0.3
            model: linear


    .. plot-script::

        import matplotlib.pyplot as plt
        import tabpwa

        # the model-specific part of `particle.res`
        particle = {'model': 'linear', 'mass': 0.775, 'width': 0.1}

        ax = tabpwa.plot_model(
            "linear",
            config=particle,
        )

        plt.show()

    """

    def fixed_shape(self, m):
        m0 = float(self.kwargs.get("mass", 0.775))
        k = float(self.kwargs.get("k", 1.0))
        A = k * (np.asarray(m, dtype=float) - m0)
        # safe clip: the linear function crosses zero at m = m₀, where
        # 1/A would diverge in the gamma conversion — keep |A| ≥ a_min
        a_min = float(self.kwargs.get("a_min", 1e-6))
        return np.where(np.abs(A) < a_min, np.copysign(a_min, A), A)


# ── One / constant ───────────────────────────────────────────────

@register_model("one")
class OneModel(BaseModel):
    """Constant amplitude, described to BOTH kernel families.

    The amplitude is exactly ``1`` — a ``K``-matrix-like reference channel
    with no mass dependence.  A model describes its lineshape through two
    **parallel** interfaces, and the two backends read different ones:

    * ``gamma()`` / ``get_gamma_name()`` — the legacy running-width form,
      read by the plain ``pwa`` family (``build_single_index`` →
      ``g0_index`` / ``g0_mass_index`` / ``gamma_table``).  Its denominator
      format is ``m0² − m² − i·m0·g0·γ(m)`` with the ``m²`` coefficient
      fixed at ``−1``, so a constant denominator is only expressible by
      choosing ``γ(m) = i(1 − m0² + m²)/(m0·g0)`` to cancel the other two
      terms.
    * ``den_basis()`` / ``get_den_name()`` — the basis form, read by
      ``pwa_gen``.  Here a constant is stated directly as ONE row::

          den_basis = [ 1 ]          weight = "one" = +1

      so ``A = n / D = 1 / (1·1) = 1`` in a single term, with no
      cancellation and no divide.

    Neither interface replaces the other: they are two descriptions of the
    same lineshape for two consumers, and both are required.  ``gamma``
    cannot be dropped (the ``pwa`` path allocates one gamma row per
    resonance and ``np.stack`` raises on a wave with none — ten waves of
    ``tests/config_pwa.yml`` use this model), and ``den_basis`` cannot be
    left at the inherited default (that would give ``D = m0² − m²``, i.e. a
    Breit-Wigner instead of a constant).

    Mass and width are fixed by ``_FixMassWidthTransform`` so a config that
    names them keeps working; they only enter via ``gamma``.

    .. plot-script::

        import matplotlib.pyplot as plt
        import tabpwa

        # the model-specific part of `particle.res`
        particle = {'model': 'one', 'mass': 0.775, 'width': 0.1}

        ax = tabpwa.plot_model(
            "one",
            config=particle,
        )

        plt.show()

    """

    def get_defaults(self):
        return {}

    # -- the basis -------------------------------------------------

    def den_basis(self, m):
        """The single constant row ``[1]`` — the ``pwa_gen`` description.

        The inherited default would compose ``[1, −m², −i·γ…]`` from
        :meth:`gamma`, giving ``D = m0² − m²`` (a Breit-Wigner).  A constant
        needs no rows beyond ``1``, so it is stated directly.

        ``"one"`` is the shared, fixed (+1) weight — the same literal every
        other model uses for its constant row, so the builder folds this row
        into the SAME coefficient slot rather than creating one per
        resonance.
        """
        m_arr = np.asarray(m, dtype=float)
        return [np.ones_like(m_arr, dtype=complex)]

    def get_den_name(self):
        """One weight, the shared ``"one"``."""
        return ["one"]

    def gamma(self, m):
        """The running-width row for the **plain ``pwa``** path.

        ``gamma(m) = i·(1 − m0² + m²)/(m0·g0)``, the row that makes that
        format's denominator ``m0² − m² − i·m0·g0·γ`` equal exactly 1.

        The plain-``pwa`` kernel format fixes the ``m²`` coefficient at
        ``−1``, so a constant amplitude is reachable ONLY through a gamma row
        that cancels the ``m0² − m²`` part; there is no "no running width"
        spelling (the path allocates one gamma row per resonance and
        ``np.stack`` raises on a wave with none).  This is a parallel
        description to :meth:`den_basis`, not a leftover: ``pwa_gen`` reads
        the basis and ignores this, ``pwa`` reads this and never calls
        ``den_basis``.

        ``get_bw_params()`` reports a meaningless peak for this model because
        the denominator has no zero on the real axis — a property of the
        model, not of either interface.
        """
        m0 = self.kwargs["mass"]
        g0 = self.kwargs.get("width", 1.0)
        return [1j * (1 - m0**2 + m**2) / m0 / g0]

    def make_mass_width_transform(self):
        return _FixMassWidthTransform(
            f"{self.name}_mass", f"{self.name}_width",
            mass_default=self.kwargs.get("mass", 0.775),
            width_default=self.kwargs.get("width", 1.0),
        )

    # ``make_basis_transform`` is NOT overridden.  The inherited
    # ``PlainBasisWeightsTransform`` derives its outputs from
    # ``get_den_name()`` minus ``"one"`` — which is empty here — so it already
    # declares this model to have no free basis weights.  ``pwa_gen``'s
    # combined transform supplies the constant ``"one"`` itself, so nothing is
    # missing.  (Returning ``None`` would instead OPT THE MODEL OUT.)


@register_model("skip")
class SkipModel(BasisModel):
    """A factor that is literally ``1`` — and is therefore SKIPPED.

    ``model: skip`` is the name that says what happens to it: it is elided
    from the BW axis.

    This is the way a config STATES that a factor is 1: an ordinary model with
    the denominator basis ``[1]`` (one weight, the shared ``"one"``), no
    numerator head and ``amp_raw ≡ 1``.  It carries NO flag and no special
    attribute — the flat config decides at build time, by looking at the
    ARRAYS, that a factor selecting only the constant row can be dropped
    (:func:`tabpwa.pwa_gen_config.drop_unit_factors`).  A chain
    ``A -> (B -> E F) C D`` with ``B: model: skip`` therefore presents
    ``n_res == 1`` to the ``1bw`` / ``s0e`` / ``s0c`` kernels.

    On the plain ``pwa`` path this model has no running width, so the existing
    "declares no running width" guard refuses it — ``model: skip`` is
    ``pwa_gen`` only.


    .. plot-script::

        import matplotlib.pyplot as plt
        import tabpwa

        # the model-specific part of `particle.res`
        particle = {'model': 'skip', 'mass': 0.775, 'width': 0.1}

        ax = tabpwa.plot_model(
            "skip",
            config=particle,
        )

        plt.show()

    """


    def get_defaults(self):
        return {}

    def den_basis(self, m):
        return [np.ones_like(np.asarray(m, dtype=float), dtype=complex)]

    def get_den_name(self):
        return ["one"]

    def amp_raw(self, m, params=None):
        return np.ones_like(np.asarray(m, dtype=float), dtype=complex)


@register_model("delta")
class DeltaModel(SkipModel):
    """A factor whose invariant mass is a POINT — the narrow-width declaration.

    ``model: delta`` states BOTH halves at once, because they must agree:

    * the phase-space GENERATOR nests this node as
      ``(mass_gen, [daughters])`` and flattens every other intermediate, so the
      sample carries that mass exactly and the remaining mass columns stay
      phase-space variables (``tabpwa.pwa_build._pinned_mass_tree`` reads
      ``pins_mass``);
    * the AMPLITUDE is the constant 1, exactly like ``skip`` (the flat config
      drops the factor), so the model is non-zero only where the sample lives.

    Those two belong together: a constant amplitude over the FULL mass range
    needs the flat sample, and a pinned sample needs an amplitude that vanishes
    away from the pin — a zero-width factor.  Declaring it once removes the
    chance of pairing the wrong sample with the wrong amplitude.

    TWO masses, two jobs (``mass`` is required):

    * ``mass`` — the MODEL's mass: the ``q0`` reference of the running width /
      barrier factors, and the value a parent's ``q0`` reads.  This is the
      number the amplitude's conventions are written against.
    * ``mass_gen`` — the GENERATOR's pin, i.e. the invariant mass the sample
      carries.  Defaults to ``mass``; set it only when the sample must be
      generated at a different point than the model's reference (e.g. a
      width defined at one mass and events produced at another).  It is
      validated against the daughters by the phase-space compiler.

    Neither is a fit parameter: moving either would move the sample, so both
    are BUILD-TIME constants.  A ``width`` in the config is IGNORED — a point
    has none — so a config written for a BW can switch models without editing
    two lines.

    .. plot-script::

        import matplotlib.pyplot as plt
        import tabpwa

        # the model-specific part of `particle.res`
        particle = {'model': 'delta', 'mass': 0.775, 'width': 0.1}

        ax = tabpwa.plot_model(
            "delta",
            config=particle,
        )

        plt.show()

    """
    pins_mass = True

    def __init__(self, name, **kwargs):
        super().__init__(name, **kwargs)
        if "mass" not in self.kwargs:
            raise ValueError(
                f"model: delta needs `mass` — the fixed invariant mass of "
                f"{name!r} (a point has no width to derive one from)")
        vals = {"mass": self.kwargs["mass"]}
        if "mass_gen" in self.kwargs:
            vals["mass_gen"] = self.kwargs["mass_gen"]
        for key, raw in vals.items():
            try:
                val = float(raw)
            except (TypeError, ValueError):
                raise ValueError(
                    f"model: delta `{key}` must be a number, got {raw!r}"
                ) from None
            if not (math.isfinite(val) and val > 0):
                raise ValueError(
                    f"model: delta `{key}` must be finite and > 0, got {raw!r}")
            vals[key] = val
        self._mass_gen = vals.get("mass_gen", vals["mass"])

    @property
    def pinned_mass(self):
        """The invariant mass the GENERATOR pins (``mass_gen``, else ``mass``)."""
        return self._mass_gen


# ── Coupled-channel Flatté ───────────────────────────────────────

@register_model("FlatteC")
class FlatteCModel(BaseModel):
    """Flatté-like parametrisation (see ``flatte_model.py`` for full impl)."""

    def get_defaults(self):
        mass = float(self.kwargs.get("mass", 0.775))
        gammas = {f"{self.name}_g{i}": float(self.kwargs.get(f"g_{i}", 0.1))
                  for i in range(self.get_gamma_count())}
        return {f"{self.name}_mass": mass, **gammas}

    def get_gamma_count(self):
        return len(self.kwargs["mass_list"])

    def get_gamma_name(self):
        return [f"{self.name}_g{i}" for i in range(self.get_gamma_count())]

    def gamma(self, m):
        return [np.ones_like(m) + 0j] * self.get_gamma_count()


# ── Gounaris-Sakurai (rho-like) ──────────────────────────────────

@register_model("GS_rho")
class GSRhoModel(BaseModel):
    """Gounaris-Sakurai lineshape (see ``gs_rho_model.py`` for full impl)."""

    def get_defaults(self):
        return {f"{self.name}_mass": float(self.kwargs.get("mass", 0.775)),
                f"{self.name}_width": float(self.kwargs.get("width", 0.149))}

    def gamma(self, m):
        return [np.ones_like(m) + 0j] * self.get_gamma_count()


# ── Bugg lineshape ──────────────────────────────────────────────

@register_model("Bugg")
class BuggModel(BaseModel):
    """Bugg parametrisation (placeholder — see ``bugg_model.py`` for real impl)."""

    def gamma(self, m):
        return [np.ones_like(m) + 0j] * self.get_gamma_count()


# ── Width from external numpy file (linear interpolation) ────────

@register_model("width_linear_npy")
class WidthLinearNPYModel(BaseModel):
    """Energy-dependent width from a ``.npy`` file via linear interpolation.

    Based on the TFPWA ``WidthInterpLinearNpy`` model (``amp/interpolation.py``).

    The file must have columns ``[mass, Re(Pi), Im(Pi)]`` where Pi(m) is the
    complex self-energy.  The ``gamma(m)`` return value encodes::

        gamma(m) = Im(Pi(m)) + i · (Re(Pi(m₀)) − Re(Pi(m)))

    so that the framework computes::

        bw_dom = m₀² − m² − i·m₀·g₀·gamma(m)
               = m₀² − m² − m₀·g₀·(Re(Pi(m))−Re(Pi(m₀))) − i·m₀·g₀·Im(Pi(m))

    which matches the TFPWA ``convert_to_amp`` formula.

    YAML example::

        particle:
          f0(500):
            mass: 0.5
            width: 0.5
            model: width_linear_npy
            file: /path/to/width_table.npy
            width_scale: True   # optional: normalise Im(Pi(m₀)) to 1

    .. plot-script::

        import numpy as np
        import matplotlib.pyplot as plt
        import tabpwa

        # a p-wave running width, written where the particle entry looks for it
        m = np.linspace(0.3, 1.6, 240)
        q = np.sqrt(np.clip(m ** 2 - 4 * 0.1396 ** 2, 0.0, None))
        phase = (q / m) ** 3
        phase = phase / np.interp(0.775, m, phase)
        np.save("width_linear.npy",
                np.stack([m, np.zeros_like(m), phase], axis=1))

        particle = {'model': 'width_linear_npy', 'mass': 0.775,
                    'width': 0.1, 'file': 'width_linear.npy'}
        ax = tabpwa.plot_model("width_linear_npy", config=particle,
                               label='width = 0.1 (default)')
        tabpwa.plot_model("width_linear_npy", ax=ax,
                          config={**particle, 'width': 0.05},
                          label='width = 0.05')
        tabpwa.plot_model("width_linear_npy", ax=ax,
                          config={**particle, 'width': 0.2},
                          label='width = 0.2')

        plt.show()

    """

    def gamma(self, m):
        data = np.load(self.kwargs["file"])
        mi = data[:, 0]
        fi = data[:, 1] + 1j * data[:, 2]          # complex Pi(m)

        fm  = np.interp(m, mi, fi)                 # Pi(m)
        fm0 = np.interp(self.kwargs["mass"], mi, fi)  # Pi(m₀)

        # gamma = Im(Pi(m)) + i · (Re(Pi(m₀)) − Re(Pi(m)))
        g = np.imag(fm) + 1j * (np.real(fm0) - np.real(fm))

        if self.kwargs.get("width_scale", False) and np.imag(fm0) != 0:
            g = g / np.imag(fm0)

        return [g]


@register_model("GaussianBasis")
class GaussianBasisModel(FixedShapeModel):
    """Gaussian basis function for amplitude expansion.

    Amplitude is a Gaussian centered at *mu* with width *sigma*::

        A(m) = exp(-(m - μ)² / (2·σ²))

    YAML::

        particle:
          gauss_0:
            mu: 0.5
            sigma: 0.2
            model: GaussianBasis


    .. plot-script::

        import matplotlib.pyplot as plt
        import tabpwa

        # the model-specific part of `particle.res`
        particle = {'model': 'GaussianBasis', 'mass': 0.775, 'width': 0.1}

        ax = tabpwa.plot_model(
            "GaussianBasis",
            config=particle,
        )

        plt.show()

    """

    def fixed_shape(self, m):
        mu = float(self.kwargs.get("mu", 0.775))
        sigma = float(self.kwargs.get("sigma", 0.1))
        return np.exp(-((np.asarray(m) - mu) ** 2) / (2.0 * sigma ** 2))


@register_model("BSplineBasis")
class BSplineBasisModel(FixedShapeModel):
    """B-spline basis function for amplitude expansion.

    Amplitude is a single B-spline basis function centered at *mu*
    with compact support proportional to *sigma* and *order*::

        A(m) ≈ B_k(m)   (k-th B-spline basis, centred at mu, peak = 1)

    Outside the support range, the amplitude is zero.
    *order* controls the smoothness (3 = cubic).

    YAML::

        particle:
          bspl_0:
            mu: 0.5
            sigma: 0.3
            order: 3
            model: BSplineBasis


    .. plot-script::

        import matplotlib.pyplot as plt
        import tabpwa

        # the model-specific part of `particle.res`
        particle = {'model': 'BSplineBasis', 'mass': 0.775, 'width': 0.1}

        ax = tabpwa.plot_model(
            "BSplineBasis",
            config=particle,
        )

        plt.show()

    """

    def fixed_shape(self, m):
        mu = float(self.kwargs.get("mu", 0.775))
        sigma = float(self.kwargs.get("sigma", 0.1))
        order = int(self.kwargs.get("order", 3))

        # Knots: order+1 intervals on each side of mu, spacing sigma
        half = (order + 1) / 2.0
        knots = np.linspace(mu - half * sigma, mu + half * sigma, order + 2)

        # Clamped B-spline extended knot vector
        t0 = np.full(order + 1, knots[0])
        t1 = np.full(order + 1, knots[-1])
        ext = np.concatenate([t0, knots[1:-1], t1])
        n_all = len(ext) - order - 1  # = 2*order + 1
        k = n_all // 2  # center basis function index

        # Cox-de Boor for a single basis function B_{k,order}
        # Only need order-0 functions B_{k} through B_{k+order}
        B = np.zeros((order + 1, len(np.asarray(m))))
        # Order 0
        for i in range(order + 1):
            mask = (np.asarray(m) >= ext[k + i]) & (np.asarray(m) < ext[k + i + 1])
            B[i, mask] = 1.0
        # Recursion
        for p in range(1, order + 1):
            for i in range(order + 1 - p):
                denom_l = ext[k + i + p] - ext[k + i]
                if denom_l > 0:
                    left = (np.asarray(m) - ext[k + i]) / denom_l * B[i]
                else:
                    left = 0.0
                denom_r = ext[k + i + p + 1] - ext[k + i + 1]
                if denom_r > 0:
                    right = (ext[k + i + p + 1] - np.asarray(m)) / denom_r * B[i + 1]
                else:
                    right = 0.0
                B[i] = left + right

        return np.clip(B[0], 1e-15, None).astype(complex)
