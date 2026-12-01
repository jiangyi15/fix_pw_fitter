"""
Global Fitter class: single entry point for amplitude analysis.

Usage:
    fitter = Fitter("config_angle.yml")
    
    # Set parameter constraints (optional)
    fitter.set_fixed(fixed_params)
    fitter.set_same(same_params)  
    fitter.set_scale(scale_params)
    
    # Set datasets (optional when the config declares them: the first
    # get_nll()/fit()/plot() loads data/phsp through load_dataset()
    # unless a dataset was set here, and autoload=False / load_fit(
    # load_data=False) opts out)
    fitter.set_data(data_dict)
    fitter.set_phsp(phsp_dict)
    # Override defaults via cm directly (was set_default_params)
    d = dict(fitter.cm.defaults)
    for name, val in zip(fitter.model.m0_phys_name, m0_arr):
        d[name] = float(val)
    for name, val in zip(fitter.model.g0_phys_name, g0_arr):
        d[name] = float(val)
    for name, val in fitter.param_defaults().items():
        d.setdefault(name, float(val))
    fitter.cm.set_defaults(d)
    
    # Compute NLL (for optimizer)
    x = fitter.initial_values()          # initial guess in free variable space
    nll, grad_x = fitter.get_nll(x)      # returns (scalar, 2*n_vars array)
    
    # Or compute NLL from raw params (no constraint transformation)
    nll, grads = fitter.get_nll_raw(params_dict)
"""

import time
import warnings

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .fit_result import FitResult
from .fwd import batch_sum, data_split as _data_split   # no cycle

def _as_real_observable(out, where):
    """A real 1-D observable array (a complex one is an error, not a cast)."""
    arr = np.asarray(out)
    if np.iscomplexobj(arr):
        raise ValueError(
            f"{where}: the observable is complex — return a real one "
            "(Re, Im, |y|^2, ...); Fwd is real-valued")
    return np.atleast_1d(arr.astype(float))


_NO_CHUNK = object()


def _chain_first(first, rest):
    """Yield *first*, then everything in *rest* (an iterator)."""
    yield first
    yield from rest


def _cov_return(G, hess_inv, values, return_cov):
    """``(values, cov)`` or ``(values, errors)`` from ``G @ C @ G.T``."""
    cov = G @ hess_inv @ G.T
    if return_cov:
        return values, cov
    return values, np.sqrt(np.maximum(np.diag(cov), 0.0))


@dataclass(frozen=True)
class PhspStats:
    """What one ``generate_phsp`` call produced — the norm sample's provenance.

    Returned beside the buffer so the two generators read the same way
    (``data, toy = f.generate_toy(...)``, ``phsp, norm = f.generate_phsp(...)``);
    ``top_p`` is the frame the sample was generated in (``None`` = rest frame).
    """

    n_events: int
    n_finals: int
    seed: Optional[int] = None
    top_p: Optional[object] = None


def _event_column(data, key, n, default, where):
    """One per-event column: a scalar expands, an array must be ``(n,)``.

    ``set_data``/``set_phsp`` pass ``weight``/``bkg`` straight to the kernels,
    which read ``n`` doubles — a scalar is NOT broadcast by the CUDA upload
    path (it would over-read a 1-element buffer) and a short array silently
    changes ``sum(w)`` on the CPU.  One normalisation, one named error.
    """
    value = data.get(key, default)
    arr = np.array(value, dtype=np.float64)          # owned copy
    if arr.ndim == 0:
        return np.full(n, float(arr), dtype=np.float64)
    if arr.shape != (n,):
        raise ValueError(
            f"{where}: '{key}' has shape {arr.shape}, expected ({n},) — one "
            f"value per event")
    return arr


class Fitter:
    """Global fitter: config → objects → compute with norm constraint."""

    # Default constraints — merged with config's ``constrains:`` section.
    # Override by putting the same key in the config's constrains section.
    default_constrains = {"ck_redundancy": {}, "cp_symmetry": {}, "cp_symmetry_mass": {},
                          "mass_width_bounds": {}}

    def __init__(self, config_file="config_angle.yml", backend=None, cm=None,
                 autoload=True, preprocessor=None):
        """Load config, create kernel and parameter constraint.

        Args:
            config_file: path to YAML config.
            backend: a :class:`ComputeBackend` instance, a ``str``, or
                     a ``dict``.  Strings are resolved via
                     :func:`create_backend`.  Dicts use::

                         {"name": "integrated", "base": "cuda_v3_cache"}

                     where ``"base"`` is itself a recursive backend spec.
            cm: optional shared
                     :class:`~tabpwa.param.ConstraintManager`
                     (used by :class:`~tabpwa.joint_fit.JointFitter`).
                     When given, this model's parameter names are
                     registered into the shared registry and the fitter
                     uses it instead of building a private one — same-name
                     parameters across configs then share one x-slot.
            autoload: load the config's ``data``/``phsp`` on the first
                     ``get_nll``/``plot`` when a dataset was not supplied
                     (default True).  ``False`` keeps the manual contract.
        """
        from tabpwa.config_loader import RawConfig
        from tabpwa.amp_model import build_amplitude_model
        from tabpwa.param import ConstraintManager
        from tabpwa.backends import (create_backend, resolve_backend_spec,
                                     backends_for_model)

        self.config = RawConfig(config_file)

        # Config-declared plugins FIRST: they may register the amplitude model,
        # particle models or backends this config names (see tabpwa.plugins).
        from tabpwa.plugins import load_plugins
        declared = self.config.dic.get("plugin", self.config.dic.get("plugins"))
        if declared is not None:
            load_plugins(declared,
                         where=f"config {getattr(self.config, '_config_path', None) or '<dict>'}")

        # Fitter is the composition root: it owns the amplitude model.
        self.model = build_amplitude_model(self.config)

        # Normalise + validate the spec first (fail fast, before the
        # expensive kernel-config build); create_backend also accepts an
        # already-built backend instance.
        spec = resolve_backend_spec(
            backend, config_spec=getattr(self.config, "backend_spec", None),
            allowed=backends_for_model(self.model.name))
        self.kernel_config = self.model.build_kernel_config()
        self.backend = create_backend(spec, self.kernel_config,
                                      model=self.model.name)

        # Event-row builder (momenta -> kernel arrays).  The model owns the
        # LAYOUT; this is the seam that lets a compiled implementation replace
        # the numpy one.  Precedence: the kwarg > `data.preprocessor`.
        from tabpwa.preprocess import create_preprocessor
        self.preprocessor = create_preprocessor(
            preprocessor, model=self.model,
            kernel_config=self.kernel_config,
            config_spec=(self.config.dic.get("data") or {}).get("preprocessor"))

        # ck_map (list of param name tuples, one per partial wave).
        # For single-block configs get_ck_map() already returns the same
        # N tuples (no flavour/CP expansion) — all_comb is unchanged.  The
        # '_total_0' normalization and coupling (r, θ) starts are handled by
        # the parameter-constraint layer (apply_constrains / starting
        # values), exactly as in the legacy flow.
        self.all_comb = self.model.get_ck_map()
        self.n_wave = len(self.all_comb)

        # Physical parameter dimensions
        self.n_m0 = len(self.model.m0_phys_name)
        self.n_g0 = len(self.model.g0_phys_name)

        # Kernel parameter transform — produced by the amplitude model; it
        # owns the FULL parameter surface (ck/m0/g0 and, for legacy models,
        # the scalars), so the fitter treats every parameter generically.
        self._kernel_builder = self.model.build_params_transform()

        # Constraint manager — flat name list, no type distinction.
        # An externally-owned (shared) cm is injected by JointFitter for
        # simultaneous multi-config fits: the model's names are registered
        # into it, so same-name params from different configs share a slot
        # (a no-op for the private cm created here).
        self.cm = cm if cm is not None else ConstraintManager(
            self._kernel_builder.param_names())
        self.cm.register_names(self._kernel_builder.param_names())
        # Auto-register mass/width transforms from particle models
        self.setup_mass_width_transforms()

        # Prior penalties (additive NLL contributions)
        self.priors = []

        # Data holders (created by set_data / set_phsp)
        self._data_holder = None
        self._phsp_holder = None

        # Raw numpy data (needed for norm gradient computation)
        self._data_np = None
        self._phsp_np = None

        # first-use loading of the config's `data:` section (see
        # _ensure_datasets); `autoload=False` / `load_fit(load_data=False)`
        # turns it off
        self._autoload = bool(autoload)
        self._autoload_tried = set()     # dataset names probed (see below)

        self._phsp_scratch = None
        self._phsp_n = 0

        # Build default physical parameters and sync to cm
        self._build_defaults()

        # Background / purity parameters (computed during set_phsp/set_data)
        self._purity = None           # purity fraction from config
        self._N_b = None              # sum(phsp_weight * bkg) / sum(phsp_weight)
        self._log_purity_const = 0.0  # -log(purity) * sum(data_weight)
        self._sumw = 0.0              # sum(data_weight), for the scale identity

        # Last evaluated x vector (stored by get_nll for interrupt checkpoint)
        self._last_xk = None

    # ------------------------------------------------------------------
    # Constraint setup — all delegated to ConstraintManager
    # ------------------------------------------------------------------
    def set_fixed(self, fixed_slots, reset=False):
        """Fix parameter slot(s) to a constant value.  *Additive* — call multiple times.

        Delegates to :attr:`cm` (marks only variable-registry dirty).
        """
        self.cm.set_fixed(fixed_slots, reset=reset)

    def set_same(self, same_params, reset=False):
        """Share a value across parameter names.  *Additive*.

        Delegates to :attr:`cm` (marks PC + variable-registry dirty).
        """
        self.cm.set_same(same_params, reset=reset)

    def set_scale(self, scale_params, reset=False):
        """Multiply a parameter by a real scale factor.  *Additive*.

        Delegates to :attr:`cm` (marks only PC dirty).
        """
        self.cm.set_scale(scale_params, reset=reset)

    def set_blind(self, names, seed, scale=1.0, reset=False):
        """Blind parameter(s) with a deterministic, seed-derived offset.

        *Additive* — each call adds another blind group; pass
        ``reset=True`` to replace all previous ones.

        The transform sits **between the range and fixed** in the
        constraint pipeline: the value after the bounds stage is shifted by a
        **standalone** seed-derived offset of magnitude ``scale``
        (``offset = U(-1, 1) * scale``; a ``{name: scale}`` dict sets
        per-parameter magnitudes) — independent of the parameter bounds.

        **The program always works with the real physics.**  The shift is an
        internal bookkeeping offset, not a change to the model: the fit, the
        kernel, the likelihood and every observable are evaluated at the
        *model frame* (``build_params(x)[1]``), which is the true physical
        point.  Only what is **shown/saved** (``report_params``,
        ``get_uncertainties``, ``save_params``, ``plot_*``) carries the bias:

            report frame = model frame - offset   (the blinded display)

        So the reported value is *not* the real physics — it is the real value
        plus an unknown, seed-derived bias, which is the point of blinding.
        The offset is deterministic from ``seed`` plus the parameter name but
        opaque: seeing the seed only tells you *a* shift was applied, not its
        size.  Unblind with ``cm.unblind_result`` to recover the real values.
        Errors are unaffected (a constant shift), which is why uncertainty
        propagation must run at the **model** frame — evaluating at the report
        frame would propagate around a point the fit never fitted.

        Delegates to :attr:`cm`.
        """
        self.cm.set_blind(names, seed, scale=scale, reset=reset)

    def setup_mass_width_transforms(self):
        """Collect mass/width transforms from all particle models and register them.

        The AMPLITUDE MODEL decides which transforms exist and in what order
        (``AmplitudeModel.particle_transforms``): the particle models' own
        mass/width transforms, then the amplitude model's extras such as
        ``pwa_gen``'s physical-parameters → basis-weights mapping.  The fitter
        only registers the list — it must not walk the decay tree or know a
        particle model's interface.
        """
        transforms = list(self.model.particle_transforms())
        # Never reset: on a SHARED cm a reset would wipe the other configs'
        # mass/width transforms; on the private cm there is nothing to wipe
        # on this single call.  Same-name collisions are handled per name
        # inside set_mass_width_transforms (latest wins); the returned list
        # names the replaced parameters (JointFitter turns it into a strict
        # same-topo error).
        return self.cm.set_mass_width_transforms(transforms, reset=False)

    def add_prior(self, prior):
        """Add an NLL prior (penalty) to the fit.

        Args:
            prior: A :class:`~tabpwa.param.Prior` instance.
                   Its ``fun(resolved)`` and ``gradients(resolved)``
                   are called during each ``get_nll()`` evaluation.
        """
        self.priors.append(prior)

    def apply_constrains(self):
        """Apply constraints: ``default_constrains`` merged with config's.

        Applies :attr:`default_constrains` first, then overlays any
        ``constrains`` section from the YAML config.  This means
        config entries override defaults with the same key.
        """
        from tabpwa.constrain_plugins import apply_constrains
        constrains = dict(self.default_constrains)
        config_section = self.config.dic.get("constrains", {})
        if config_section:
            constrains.update(config_section)
        apply_constrains(self, constrains)

    def set_free(self, name):
        """Unfix a previously fixed parameter so it becomes free again.

        Delegates to :attr:`cm`.
        """
        self.cm.set_free(name)

    def set_range(self, name, lo, hi=None):
        """Bound a parameter (see `boundary`).  *Additive*.

        ``(lo, hi)`` → the two-sided sine; ``hi=None`` → a one-sided LOWER bound
        (``sqrt(x²+1) − 1``, unit-scaled); ``lo=None`` → the upper mirror.
        Delegates to :attr:`cm` (no dirty flags touched).
        """
        self.cm.set_range(name, lo, hi)

    def unset_range(self, name):
        """Remove the bound on *name*.

        Delegates to :attr:`cm`.
        """
        self.cm.unset_range(name)

    # ------------------------------------------------------------------
    # Backward-compat property aliases → cm
    # ------------------------------------------------------------------
    @property
    def pc(self):
        """The :class:`~tabpwa.param.CKProduct` for CK combinatorics."""
        return self._kernel_builder.pc

    @property
    def _fixed_slots(self):
        return self.cm.fixed_slots

    @property
    def _same_params(self):
        return self.cm.same_params

    @property
    def _scale_params(self):
        return self.cm.scale_params

    # ------------------------------------------------------------------
    # Data loading and setup
    # ------------------------------------------------------------------

    @staticmethod
    def load_npz(npz_path, max_events=None, n_angle_comp=3):
        """Load ``.npz`` data and format for the kernel.

        Args:
            npz_path: path to ``.npz`` file with ``mass``, ``q``,
                      ``angle``/``angles``, ``time``, ``frac``,
                      ``bkg_raw``, ``weight`` arrays.
            max_events: if given, subsample to this many events
                        (deterministic seed 0).
            n_angle_comp: per-row angle columns (kernel ``angle_k`` last
                          dim) — 3 for the legacy B→4π layout, any other
                          count for pure-PWA canonical layouts.
        Returns:
            ``(data_dict, n_events)``.
        """
        import numpy as np
        data = np.load(npz_path)
        if "angles" in data and "angle" not in data:
            data = dict(data)
            data["angle"] = data.pop("angles")

        n_events = data["mass"].shape[0]
        if max_events is not None and max_events < n_events:
            # take the FIRST rows, keeping the row order — resolution-group
            # datasets rely on contiguous event-major/copy-minor blocks
            n_events = max_events
            idx = slice(0, max_events)
        else:
            idx = slice(None)

        out = {
            "mass": data["mass"][idx].reshape(n_events, -1),
            "q": data["q"][idx].reshape(n_events, -1),
            "angle": data["angle"][idx].reshape(n_events, -1, n_angle_comp),
        }
        # time/frac/bkg_raw are legacy-mixing inputs — keep them only when
        # the npz actually provides them (pure-PWA files may omit them).
        for key, cast in (("time", np.float64), ("frac", np.float64)):
            if key in data:
                out[key] = data[key][idx].astype(cast)
        if "bkg_raw" in data:
            out["bkg"] = data["bkg_raw"][idx].astype(np.float64)
        else:
            out["bkg"] = np.ones(n_events)     # default bkg contribution = 1
        out["weight"] = data["weight"][idx].astype(np.float64)
        assert not np.any(np.isnan(out["mass"])), "NaN in mass"
        return out, n_events

    def load_all_data(self):
        """Load data and phsp through the ONE generic loader
        (:meth:`load_dataset`) and call set_phsp()/set_data().

        ``load_dataset`` handles every prefix the same way, supporting both
        source forms:
        * ``{prefix}_arr`` — a precomputed kernel-ready ``.npz``, or
        * ``{prefix}`` — a 4-momentum prefix (``(N, n_finals, 4)`` .npy)
          with optional ``{prefix}_weight`` and ``{prefix}_bg_value``,
          converted on the fly to kernel arrays.

        Strict, unlike the first-use path: BOTH datasets must be configured
        (``_ensure_datasets`` loads whichever is missing, on demand).

        Returns:
            ``(data_np, phsp_np)`` — the loaded numpy dicts.
        """
        data_np = self.load_dataset("data")
        phsp_np = self.load_dataset("phsp")
        if data_np is None or phsp_np is None:
            raise ValueError(
                "Config 'data' must provide data/phsp (+ optional "
                "data_arr/phsp_arr) for the generic loader")
        self.set_phsp(phsp_np)
        self.set_data(data_np)
        return data_np, phsp_np

    def _resolve_data_key(self, key):
        """Resolve one ``data:`` section entry to a local path (or None).

        The value may be a list/tuple (first entry wins).  Resolution goes
        through :meth:`RawConfig.resolve` → :func:`tabpwa.paths.resolve_path`
        (config directory + the global path map).  A resolved path that
        does not exist raises :class:`FileNotFoundError` naming the ORIGINAL
        config value, the mapped path and the effective map — the usual
        remote→local mistake.
        """
        import os
        from tabpwa.paths import current_path_map
        val = (self.config.dic.get("data") or {}).get(key)
        if isinstance(val, (list, tuple)):
            val = val[0] if val else None
        if not val:
            return None
        resolved = self.config.resolve(val)
        # Accept an extension-less config value when the real file carries
        # .npy/.npz; hand back the path that actually exists so the caller's
        # np.load()/load_npz() branch sees the right suffix.
        candidates = (resolved, resolved + ".npy", resolved + ".npz")
        for cand in candidates:
            if os.path.isfile(cand):
                return cand
        raise FileNotFoundError(
            f"data.{key}: config path {val!r} not found (resolved to "
            f"{resolved!r}; path_map={current_path_map() or {}})")

    def load_dataset(self, prefix, path=None, max_events=None):
        """One generic loader for any dataset prefix.

        ``prefix`` is looked up in the config ``data`` section and may be
        ``data`` / ``phsp`` as well as e.g. ``data_rec`` / ``phsp_rec``:

        * ``{prefix}_arr``  — precomputed kernel-ready ``.npz`` arrays;
        * ``{prefix}`` whose value ends in ``.npz`` — same, loaded by
          :meth:`load_npz`;
        * otherwise ``{prefix}`` is a 4-momentum prefix handled by
          :meth:`load_momenta_conf` (optional ``{prefix}_weight`` and
          ``{prefix}_bg_value``, ``dat_order`` reordering, on-the-fly
          conversion to kernel arrays).

        This is the config-aware entry point: the angle layout comes from
        ``kernel_config["angle_k"]``, so a pure-PWA config (4 components)
        loads correctly without the caller passing ``n_angle_comp``.

        Args:
            prefix: the config ``data:`` prefix (``"phsp"``, ``"data"``, …).
            path: an **explicit file** overriding the config value — a
                kernel-ready ``.npz`` or a ``(N, n_finals, 4)`` momenta
                ``.npy``.  The ``{prefix}_weight`` / ``{prefix}_bg_value``
                sidecars still come from the config when it declares them.
            max_events: keep only the first N events.

        Returns the kernel-array dict, or ``None`` if the prefix is not
        configured (and no *path* was given).
        """
        n_comp = int(self.kernel_config["angle_k"].shape[1])
        if path is None:
            arr = self._resolve_data_key(f"{prefix}_arr")
            if arr:
                return self.load_npz(arr, max_events=max_events,
                                     n_angle_comp=n_comp)[0]
            src = self._resolve_data_key(prefix)
            if src is None:
                return None
        else:
            import os
            if not str(path).endswith((".npz", ".npy")):
                raise ValueError(
                    f"load_dataset({prefix!r}, path={path!r}): expected a "
                    ".npz (kernel arrays) or .npy (momenta) file")
            if not os.path.isfile(str(path)):
                raise FileNotFoundError(f"{prefix}: {path} not found")
            src = str(path)
        if src.endswith(".npz"):
            return self.load_npz(src, max_events=max_events,
                                 n_angle_comp=n_comp)[0]
        return self.load_momenta_conf(prefix, path=src, max_events=max_events)

    def load_momenta_conf(self, prefix, path=None, max_events=None):
        """Generic prefix loader: ``{prefix}`` (+ optional ``{prefix}_weight``
        and ``{prefix}_bg_value`` keys under the config ``data`` section)
        -> kernel-ready arrays, or None if the prefix is not configured.

        The exact same routine serves ``data`` / ``phsp`` and any other
        prefix (e.g. ``data_rec`` / ``phsp_rec``).  *path* overrides the
        configured momenta file; *max_events* keeps the first N rows
        (sidecars are sliced with them).
        """
        mom_path = str(path) if path is not None else self._resolve_data_key(prefix)
        if not mom_path:
            return None
        momenta = np.load(mom_path, mmap_mode="r")
        if momenta.ndim != 3 or momenta.shape[-1] != 4:
            raise ValueError(f"{prefix}: expected (n, n_finals, 4), got "
                             f"{momenta.shape}")
        if max_events is not None and max_events < momenta.shape[0]:
            momenta = momenta[:max_events]
        w_path = self._resolve_data_key(f"{prefix}_weight")
        weight = np.load(w_path) if w_path else np.ones(momenta.shape[0])
        if w_path and len(weight) != momenta.shape[0]:
            # a *longer* sidecar is a superset of the sample (sliced, matching
            # max_events); a *shorter* one cannot cover it — say so here
            # instead of letting it surface as a numpy broadcast error deep
            # inside set_phsp
            if len(weight) > momenta.shape[0]:
                warnings.warn(
                    f"{prefix}_weight has {len(weight)} entries but the sample "
                    f"has {momenta.shape[0]} — using the first "
                    f"{momenta.shape[0]}", RuntimeWarning, stacklevel=2)
                weight = weight[:momenta.shape[0]]
            else:
                raise ValueError(
                    f"{prefix}_weight: {len(weight)} entries but "
                    f"{momenta.shape[0]} events")

        # Optional per-event background contribution {prefix}_bg_value
        bg_path = self._resolve_data_key(f"{prefix}_bg_value")
        bg = None
        if bg_path:
            bg = np.load(bg_path).astype(np.float64).ravel()
            if len(bg) > momenta.shape[0]:
                bg = bg[:momenta.shape[0]]
            if len(bg) != momenta.shape[0]:
                raise ValueError(
                    f"{prefix}_bg_value: {len(bg)} entries but {momenta.shape[0]} "
                    "events")

        # reorder columns from data.dat_order into cfg.finals order
        order = ((self.config.dic.get("data") or {}).get("dat_order")
                 or list(self.model.finals))
        if len(order) != momenta.shape[1]:
            raise ValueError(
                f"{prefix}: {momenta.shape[1]} columns but dat_order has "
                f"{len(order)} entries")
        perm = [list(order).index(f) for f in self.model.finals]
        momenta = momenta[:, perm]

        # The preprocessor builds the arrays for this model's layout:
        # PWA -> generic tree fill with identical/CP block expansion;
        # flavour_tag_mix -> the legacy 24-row layout with frac/time.  The
        # `numpy` one delegates to the model, so this is the seam a compiled
        # implementation replaces (see tabpwa.preprocess).
        return self.preprocessor({"momenta": momenta, "weight": weight,
                                  "bkg": bg})

    _load_momenta_conf = load_momenta_conf   # backward-compatible alias

    def config_purity(self):
        """The purity ``set_data`` uses: top-level, then ``data.purity``/``bg_frac``.

        ONE reader for both ``set_data`` and ``generate_toy_bg``, so a toy is
        generated at the purity the fit will assume.  A configured ``0.0`` stays
        0: a pure-background SAMPLE can be generated, but ``set_data`` divides by
        the purity (``(1-p)/p``), so such a sample cannot be fitted — use
        ``p > 0`` for a study.
        """
        dic = self.config.dic or {}
        purity = dic.get("purity")
        if purity is None:
            data = dic.get("data") or {}
            purity = data.get("purity", data.get("bg_frac", 1.0))
        return 1.0 if purity is None else float(purity)

    def _compute_bkg_scale(self):
        """The kernel's background factor ``s``, resolved at compute time.

        The data column is loaded RAW (``p < 1``), and the objective is

            log(P/norm + s·b) = log(P/(norm·s) + b) + log(s),
            s = (1-p)/(p·N_b)

        so ``s`` only has to exist when the likelihood is evaluated, not when
        the data is loaded — which is what makes ``set_data`` and ``set_phsp``
        order-independent.  ``p == 1`` returns 1 (the column is zeroed at load
        and ``s·b`` is 0; ``log 1 = 0``).

        ``N_b`` still comes from the phase space (weights normalised to 1):
        ``N_b = Σ w_phsp·b_phsp``.  A phsp with no positive background has no
        finite scale and says so here, at the first evaluation.
        """
        p = self._purity if self._purity is not None else 1.0
        if p == 1.0:
            return 1.0
        if self._N_b is None or not (self._N_b > 0):
            raise RuntimeError(
                f"the background normalisation is unknown (N_b = "
                f"{self._N_b!r}); the scale is (1-p)/p/N_b, so the phase "
                f"space needs a positive 'bkg' column (set_phsp()).")
        return (1.0 - p) / p / self._N_b

    def set_data(self, data):
        """Set data (real events) for negative log-likelihood.

        Reads purity from the config.  At ``purity < 1`` the ``bkg`` column is
        kept RAW and the factor ``(1-p)/p/N_b`` is applied to the normalisation
        at compute time (see :meth:`_compute_bkg_scale`), so this call does NOT
        require :meth:`set_phsp` — ``N_b`` still comes from the phase-space
        sample, but only when the likelihood is evaluated.  At ``purity == 1``
        the background term is exactly zero, so the column is zeroed here
        (needing no ``N_b`` at all).

        Also stores ``-log(purity)·Σw`` as the constant NLL offset.

        Args:
            data: dict with keys 'mass', 'q', 'angle', 'frac', 'time',
                  'weight', 'bkg' (optional).
        """
        p = self.config_purity()
        if not (0.0 < p <= 1.0):
            raise ValueError(
                f"set_data(): purity must be in (0, 1], got {p!r}; the "
                f"background scale is (1-p)/p/N_b.")
        data = dict(data)
        n_data = data["mass"].shape[0]
        weight = _event_column(data, "weight", n_data, 1.0, "set_data")
        bkg = _event_column(data, "bkg", n_data, 1.0, "set_data")

        # p < 1: RAW, the factor is applied to the norm at compute time.
        # p == 1: the background term is zero, so zero the column now.
        if p == 1.0:
            bkg = np.zeros_like(bkg)
        data["weight"] = weight
        data["bkg"] = bkg

        # Transactional: release the previous handle, load the new one, and
        # only then publish.  A failed upload leaves NO dataset loaded (never
        # a stale `_np` with no handle), so the first-use loader can retry;
        # a successful replacement does not leak the old device buffer.
        self._release_handle(self._data_holder)
        self._data_holder = None
        self._data_np = None
        holder = self.backend.load_data(data)        # may raise

        self._data_np = data
        self._data_holder = holder
        self._purity = p
        self._sumw = float(np.sum(weight))
        self._log_purity_const = -np.log(p) * self._sumw

    def generate_toy(self, x0, n_events, *, seed=None, top_p=None, maxp=None,
                     fbg=None, stats=False, **kw):
        """A toy dataset distributed like ``|A|²`` at the parameter point ``x0``.

        Returns ``data`` (the event buffer :meth:`set_data` takes), or
        ``(data, stats)`` with ``stats=True`` — a
        :class:`tabpwa.toy_pwa.ToyStats` carrying the truth, the ceiling and the
        run's counts.  Feed the ceiling back as ``maxp=stats.maxp`` for the next
        toy at the SAME point, which skips the first-batch estimate::

            x0 = f.initial_values(seed=1)
            data, stats = f.generate_toy(x0, 4000, seed=7, stats=True)
            f.set_phsp(phsp)          # from generate_pwa_phsp, or the config
            f.set_data(data)
            more = f.generate_toy(x0, 4000, seed=8, maxp=stats.maxp)

        No norm sample is produced here: the accept-reject needs only ``P`` and
        its ceiling, so the normalisation integral is a separate call
        (:func:`tabpwa.pwa_build.generate_pwa_phsp` → ``set_phsp``).

        The density is this fitter's own parameter layer and backend, so
        constraints and defaults apply exactly as in a fit, and the flat
        proposal comes from the config's masses (any topology).  ``top_p`` is
        the top's momentum for the generator (e.g. ``phasespace.fix_beam``).

        WHICH generator is the MODEL's choice (``model.toy_generator()``): the
        default is the generic accept-reject of
        :func:`tabpwa.toy_pwa.toy_pwa_generate`, and a model needing extra
        per-event inputs supplies its own — the time-dependent model does, for
        ``frac``/``time``, and refuses ``top_p``/``maxp`` because it builds its
        own phase space.

        ``fbg`` is the background SHAPE ``fbg(event_buffer) -> values``: the
        returned ``bkg`` column becomes ``fbg(events)``, UNIFORM (ones) when it is
        ``None`` — the same quantity :meth:`generate_phsp` takes as ``bkg`` and
        :meth:`generate_toy_bg` as ``bg``, so a toy and its norm sample can be
        given the same function.  A strict signal-only column is
        ``fbg=lambda x: np.zeros(x["mass"].shape[0])``; the default is the flat
        shape a data file uses; the background amount is ``(1-p)/(p·N_b)``,
        applied to the normalisation at evaluation, so it contributes nothing
        at purity 1.

        Extra keyword arguments go to the generator that runs: ``batch_size``,
        ``maxp_scale``/``p_max_margin``, ``max_loops``, ``stall_loops``,
        ``progress``, ``cache_dir`` — and, for a model with its own generator,
        that one's (``compute_batch``).  ``progress=True`` prints throttled live lines
        while generating; ``None`` (default) means AUTO, on only for a terminal,
        so a long run shows it is working instead of looking like a hang.
        ``cache_dir`` checkpoints each accepted batch there and RESUMES from it
        (an explicit seed is required), so a wall-clock kill does not throw the
        generated events away.
        """
        if n_events < 1:
            raise ValueError(
                f"generate_toy: n_events must be >= 1, got {n_events!r}")
        if maxp is not None and not (np.isfinite(maxp) and maxp > 0):
            raise ValueError(
                f"generate_toy: maxp must be a positive finite ceiling, got {maxp!r}")
        generate = self.model.toy_generator()
        if generate is not None:
            data, st = generate(self, n_events, seed=seed, x0=x0, top_p=top_p,
                                maxp=maxp, **kw)
        else:
            from tabpwa.toy_pwa import toy_pwa_generate
            data, st = toy_pwa_generate(
                self, n_events, seed=seed, x0=x0, top_p=top_p, maxp=maxp, **kw)
        # The background SHAPE is the caller's (fbg), not a builder's habit: one
        # evaluation here covers both the generic engine and a model's own
        # generator, and ``fbg=None`` is the uniform column ``N_b`` expects.
        from tabpwa.toy_pwa import bkg_values
        data = dict(data)
        data["bkg"] = bkg_values(data, fbg)
        return (data, st) if stats else data

    def generate_toy_bg(self, x0, n_data, *, purity=None, bg=None, seed=None,
                        top_p=None, maxp=None, stats=False, **kw):
        """Toy data from the MIXTURE ``p·P/norm + (1-p)·b(x)/N_b`` (Poisson counts).

        ``n_sig ~ Poisson(n_data·p)`` from the model and
        ``n_bg ~ Poisson(n_data·(1-p))`` from ``bg`` over flat phase space;
        ``purity`` defaults to :meth:`config_purity` — the very value
        ``set_data`` will use (top-level, then ``data.purity``/``bg_frac``) — and
        ``bg=None`` means a UNIFORM background.  If you pass an explicit
        ``purity`` that differs from that, the FIT is still run at the config's
        value, so set it there too.

        The ``bkg`` column is additive at EVERY event in this likelihood, so it is
        set to ``b(x)`` on signal events too; the norm sample is a separate call
        that must carry the same column::

            data, st = f.generate_toy_bg(x0, 4000, purity=0.8, bg=b, stats=True)
            f.set_phsp(f.generate_phsp(40_000, seed=8, bkg=b))   # same column
            f.set_data(data)

        ``generate_toy(fbg=…)`` takes the SAME shape function for a signal-only
        sample; in both cases the background AMOUNT is the config purity, applied
        by :meth:`set_data`.

        See :func:`tabpwa.toy_pwa.generate_toy_bg`.
        """
        if purity is None:
            purity = self.config_purity()
        from tabpwa.toy_pwa import generate_toy_bg
        return generate_toy_bg(self, x0, n_data, purity=purity, bg=bg,
                               seed=seed, top_p=top_p, maxp=maxp,
                               stats=stats, **kw)

    def generate_phsp(self, n_events, *, seed=None, top_p=None, bkg=None,
                      momenta=False, stats=False):
        """Flat phase space for this fitter's topology — ready for ``set_phsp``.

        ``f.set_phsp(f.generate_phsp(40_000, seed=8))`` is the whole norm setup:

            data, toy = f.generate_toy(x0, 4000, seed=7)   # the toy: P + ceiling
            phsp, norm = f.generate_phsp(40_000, seed=8)   # the norm: separate
            f.set_phsp(phsp)
            f.set_data(data)

        The MEASURE is topology-independent — flat phase space depends only on
        the final masses, and every chain of one decay carries the same finals —
        so one chain is the representative.  What is NOT topology-independent
        is a pinned mass: ``model: delta`` changes the measure, so
        :meth:`~tabpwa.amp_model.AmplitudeModel.phsp_chain` refuses chains that
        disagree about which nodes are pinned (they would share one sample that
        can only normalise one of them).

        Returns the sample (the event buffer :meth:`set_phsp` takes, or with
        ``momenta=True`` the raw ``(n_events, n_finals, 4)`` array in the model's
        final order), or ``(sample, stats)`` with ``stats=True`` — a
        :class:`PhspStats` with the size, the seed and the frame, mirroring
        :meth:`generate_toy`.

        ``top_p`` is the top's momentum (e.g. ``phasespace.fix_beam``); use the
        one the data were generated with when you want the two in one frame
        (the norm integral is Lorentz invariant, but ``N_b`` and the rows are
        per-event quantities, so matching the frame is the safe choice).

        ``bkg`` is the background SHAPE ``b(event_buffer) -> values``; the
        sample's ``bkg`` column becomes ``b(x)`` (UNIFORM, i.e. ones, when it is
        ``None``), which is what makes ``N_b`` its phase-space mean.  Pass the SAME
        function the toy used — ``generate_toy(fbg=…)`` for a signal-only sample,
        ``generate_toy_bg(bg=…)`` for a mixture — otherwise the fit is
        mis-normalised.  The column is set here rather than left to the model's
        builder because a signal-MC builder writes ``bkg = 0`` there, which would
        leave ``N_b = 0``.
        """
        from tabpwa.pwa_build import generate_pwa_phsp

        if bkg is not None and momenta:
            raise ValueError(
                "generate_phsp: bkg= describes the EVENT BUFFER, so it cannot "
                "be combined with momenta=True")
        chain = self.model.phsp_chain()
        mom = generate_pwa_phsp(self.model, chain, n_events, seed=seed,
                                top_p=top_p)
        st = PhspStats(n_events=int(n_events), n_finals=int(mom.shape[1]),
                       seed=None if seed is None else int(seed), top_p=top_p)
        if momenta:
            sample = mom
        else:
            # the SAME per-event law as the toy ({} for every model without
            # extra columns): a TD norm evaluated at the builder's defaults
            # (frac 0.5, time 0) is a 4.7 %-wrong integral
            rng = np.random.RandomState(0 if seed is None else int(seed) + 1)
            sample = self.preprocessor(
                {"momenta": mom,
                 **self.model.mixing_inputs(int(n_events), rng)})
        # The norm sample's ``bkg`` column is the background SHAPE: `N_b` is its
        # phase-space mean, so it must be the same function the data carry —
        # UNIFORM by default.  (A signal-MC builder may fill 0 there, which would
        # make N_b = 0 and `set_data` refuse.)
        if not momenta:                     # the buffer is a dict, not an array
            from tabpwa.toy_pwa import bkg_values
            sample = dict(sample)
            sample["bkg"] = bkg_values(sample, bkg)      # None -> uniform ones
        return (sample, st) if stats else sample

    def set_phsp(self, phsp):
        """Set phase-space data for normalization integral.

        Normalizes phsp weights to sum to 1 and computes N_b = mean bkg
        (weighted average of phsp bkg).  ``N_b`` is read at COMPUTE time by
        the background scale ``(1-p)/p/N_b``; ``set_data`` keeps the data's
        ``bkg`` column raw, so the two setters may be called in either order.

        Auto-batches if phsp is too large for GPU memory (CUDA backend).
        All input data stays on GPU permanently across get_nll calls.

        Args:
            phsp: dict with same structure as data.
        """
        # Normalize phsp weights to sum to 1.0 (matches reference TFPWA convention)
        phsp = dict(phsp)
        n = phsp["mass"].shape[0]
        w = _event_column(phsp, "weight", n, 1.0, "set_phsp")
        w_sum = np.sum(w)
        if w_sum > 0:
            w = w / w_sum
        phsp["weight"] = w
        b = _event_column(phsp, "bkg", n, 1.0, "set_phsp")
        phsp["bkg"] = b

        # Compute N_b = weighted average of bkg over phsp
        # (weights sum to 1, so sum(weight*bkg) is the weighted mean).
        # CURRENT derivation (design debt): N_b belongs to the background
        # model and should be an explicit input, not a property of whichever
        # sample is loaded — see docs/likelihood_layer.md §7.4.  It no longer
        # couples the SETTERS: set_data keeps the column raw and the scale is
        # resolved at compute time (`_compute_bkg_scale`).
        N_b = float(np.sum(w * b)) if w_sum > 0 else 0.0

        # Transactional, same shape as set_data: release, clear, load, commit.
        self._release_handle(self._phsp_holder)
        self._phsp_holder = None
        self._phsp_scratch = None
        self._phsp_np = None
        self._phsp_n = 0
        self._N_b = None
        import gc; gc.collect()
        holder = self.backend.load_data(phsp)        # may raise

        self._phsp_np = phsp
        self._phsp_n = n
        self._N_b = N_b
        self._phsp_holder = holder
        self._phsp_scratch = holder

    # -- parameter surface (model-provided, type-agnostic) --------------
    def param_names(self):
        """All resolved parameter names of the amplitude model."""
        return self._kernel_builder.param_names()

    def param_defaults(self):
        """Default values declared by the model (e.g. legacy scalars)."""
        return self._kernel_builder.param_defaults()

    def initial_values(self, seed=None, use_default=True):
        """Starting guess for all free variables.

        Parameters with a physical default start at that default (via the
        bounds inverse); the rest (ck, ...) are random ``U(-π, π)``, rescaled
        onto the transform's branch for a bounded slot.
        ``use_default`` is an optional knob (default True) for an all-random
        start when set to False.

        Returns:
            array of shape (n_flat,) matching free_param_names() length.
        """
        return self.cm.initial_values(seed=seed, use_default=use_default)

    def reinitial(self, seed=None, use_default=True):
        """Alias for initial_values()."""
        return self.cm.initial_values(seed=seed, use_default=use_default)

    def values_from_dict(self, data):
        """Build the flat x vector from a save_params JSON dict.

        Reads physical values from the 'value' section, **unblinds**
        them (the saved values are in the blinded report frame), then
        reverses constraints via ``cm.inverse()`` and inverts bound
        transforms to get optimizer-space x.

        The full saved dict is passed through the inverse chain
        unfiltered — the transforms may need inputs beyond the flat
        registry (e.g. fixed or derived parameters), and the float
        cast happens only at the x assignment.

        Args:
            data: dict from save_params() JSON (keys 'value', 'error', ...).

        Returns:
            flat vector x suitable for get_nll() or fit().
        """
        names = self.cm.var_registry.flat_names
        values = data.get("value", data) if isinstance(data, dict) else data
        # Start from deterministic defaults, then override with JSON
        x = self.reinitial()

        if values:
            # full dict, unfiltered/uncast: the inverse chain reads by
            # name — the transforms may need inputs beyond the flat
            # registry
            raw = self.cm.inverse(self.cm.unblind_result(dict(values)))
            for i, name in enumerate(names):
                if name in raw:
                    x[i] = float(raw[name])

        return x

    def load_fixed_from_dict(self, data):
        """Set fixed param values from a JSON dict, inverting constraints.

        Uses ``cm.inverse(values, stop_before='fixed')`` (with the
        values unblinded first — the JSON stores the report frame) to
        get the state with fixed values intact, then updates
        ``fixed_tr.values`` so fixed params match the source fit.

        Args:
            data: dict with ``'value'`` key (or flat dict) of physical values.
        """
        values = data.get("value", data) if isinstance(data, dict) else data
        if not values:
            return
        before_fixed = self.cm.inverse(
            self.cm.unblind_result(values), stop_before='fixed')
        changed = False
        for name in list(self.cm.fixed_slots):
            if name in before_fixed:
                self.cm.fixed_tr.values[name] = float(before_fixed[name])
                changed = True
        if changed:
            self.cm._rebuild()

    def load_params(self, source):
        """Load a saved parameter point: free values into x, fixed into cm.

        *source* is a path to a ``save_params()`` JSON file or the
        already-parsed dict.  Both halves of the state are restored: the
        free parameters become the returned flat x vector (via
        :meth:`values_from_dict`), and the fixed parameters are taken
        from the same dict into the constraint layer (via
        :meth:`load_fixed_from_dict` — names not currently fixed are
        ignored), so the loaded point reproduces the source fit exactly
        when both share the parameter layer.

        Returns:
            flat x vector for get_nll()/fit().
        """
        import json, os
        if isinstance(source, (str, os.PathLike)):
            with open(source) as f:
                data = json.load(f)
        else:
            data = source
        x = self.values_from_dict(data)
        self.load_fixed_from_dict(data)
        return x

    @property
    def var_registry(self):
        """Lazily-built VariableRegistry (built by _rebuild_pc)."""
        return self.cm.var_registry

    @property
    def defaults(self):
        """Physical default values for all params (read from cm)."""
        return self.cm.defaults

    def free_param_names(self):
        """Slot-level names of all free variables. Length matches x0.
        
        Complex vars: '{name}r', '{name}i'
        Real vars:    '{name}'
        
        Example: ['B->...total_0r', 'B->...total_0i', 'gamma', ...]
        """
        return self.cm.free_param_names()

    # -- interpreted-physics accessors (delegate to the model) -----------
    @property
    def full_decay(self):
        """Resonance-resolved decay chains (a ``DecayGroup``).

        The interpreted physics lives on the amplitude model; this is the
        Fitter-level handle, so callers do not reach into ``fitter.config``.
        Equivalent to ``fitter.model.full_decay``.
        """
        return self.model.full_decay

    @property
    def decay_tree(self):
        """The interpreted :class:`~tabpwa.decay_tree.DecayTree`.

        Exposes ``.full`` (chains), ``.topo_index``, ``.partial_waves()``,
        ``.topo_index_from_name()`` etc. without touching ``fitter.config``.
        """
        return self.model.decay_tree

    def _build_defaults(self):
        """Build default physical params from particle models and sync to cm."""
        # The amplitude model owns the particle-model sweep (see
        # ``AmplitudeModel.particle_defaults``): the fitter must not walk the
        # decay tree or depend on a particle model's interface.
        d = dict(self.model.particle_defaults())
        # Model-declared parameter defaults (generic; e.g. legacy scalars).
        for name, val in self._kernel_builder.param_defaults().items():
            d.setdefault(name, float(val))
        # Merge (not replace) so a SHARED cm keeps the other configs'
        # defaults; same name → latest wins, which is a no-op for the
        # private-cm single-config flow.
        merged = dict(self.cm.defaults)
        merged.update(d)
        self.cm.set_defaults(merged)

    @staticmethod
    def _release_handle(handle):
        """Free a backend handle if it owns one (``None`` is legal)."""
        if handle is not None and hasattr(handle, "free"):
            handle.free()

    def _ensure_datasets(self, need=("data", "phsp")):
        """Load the config's datasets on FIRST use, one probe per dataset.

        A fresh ``Fitter`` needs no manual ``set_data``/``set_phsp`` when the
        config declares the datasets (``data_arr``/``phsp_arr`` or the
        momenta prefixes): the first consumer loads them through
        :meth:`load_dataset` and the ordinary setters.  A dataset the caller
        already provided is never replaced (the ``_np`` copies are the
        "already set" marker, and ``free()`` keeps them), a config with no
        data keys is a no-op, and ``need=`` lets a phase-space-only consumer
        (``sum_stream``, amplitude fractions) avoid touching the data file.

        A name is remembered only after a probe that SUCCEEDED (found nothing,
        or loaded); a failure — including a failed backend upload — leaves it
        unremembered, so the next call retries.  ``free()`` does not clear the
        memory, so it does not reload.

        ``Fitter(..., autoload=False)`` / ``load_fit(..., load_data=False)``
        disable it, so a caller who asked for a lazy/manual session still gets
        one.
        """
        if not self._autoload:
            return
        if ("data" in need and self._data_np is None
                and "data" not in self._autoload_tried):
            data = self.load_dataset("data")
            if data is None:
                self._autoload_tried.add("data")
            else:
                self.set_data(data)
                self._autoload_tried.add("data")
        if ("phsp" in need and self._phsp_np is None
                and "phsp" not in self._autoload_tried):
            phsp = self.load_dataset("phsp")
            if phsp is None:
                self._autoload_tried.add("phsp")
            else:
                self.set_phsp(phsp)
                self._autoload_tried.add("phsp")

    def _check_data_loaded(self):
        """Raise if data or phsp not set (naming the remedy after ``free()``)."""
        self._ensure_datasets()
        if self._data_holder is None:
            if self._data_np is not None:      # free() keeps the host copy
                raise RuntimeError(
                    "Data not set (released by free()).  The arrays are still "
                    "in `_data_np` — call set_data(f._data_np) or set_data() "
                    "again.")
            raise RuntimeError("Data not set. Call set_data() first.")
        # the HANDLE the norm will use, not a count that can outlive it
        if self._phsp_scratch is None:
            if self._phsp_np is not None:
                raise RuntimeError(
                    "Phase space not set (released by free()).  The arrays are "
                    "still in `_phsp_np` — call set_phsp(f._phsp_np) or "
                    "set_phsp() again.")
            raise RuntimeError("Phase space not set. Call set_phsp() first.")
        if self._phsp_n <= 0:
            raise RuntimeError(
                "The phase-space sample is empty (0 events).")

    # ------------------------------------------------------------------
    # Compute
    # ------------------------------------------------------------------
    def _compute_norm_batched(self, params):
        """Compute norm over ALL phsp events."""
        norm, grads, _ = self.backend.compute(params, self._phsp_scratch,
                                              norm=None, return_p=False)
        return float(norm), grads

    def get_nll_raw(self, params):
        """Compute NLL from full params dict (no constraint transformation).

        Args:
            params: dict with keys 'ck', 'm0', 'g0', 'scalar'.

        Returns:
            (nll, grads) where grads is a dict with the same keys containing
            the total gradient including the norm contribution.
        """
        self._check_data_loaded()

        # 1. Norm from phase space (batched if needed)
        norm, norm_grads = self._compute_norm_batched(params)
        # Weights sum to 1 from set_phsp(), so kernel Q = sum(P*w) = mean(P*w) = norm.
        # Kernel's norm_grad is already d(norm)/dparam — no scaling needed.
        norm = float(norm)
        for key in norm_grads:
            if norm_grads[key] is not None:
                norm_grads[key] = np.asarray(norm_grads[key])

        # 2. NLL from data.  The data column is RAW and the background
        # factor s = (1-p)/p/N_b is carried by the NORMALISATION:
        #   log(P/norm + s*b) = log(P/(norm*s) + b) + log(s)
        # so the kernel's own objective (and its dnorm) is offset by
        # -log(s)*Σw, and dQ/dnorm = s * dQ/d(norm*s).  The backend returns
        # d(NLL)/d(norm_eff) for ITS objective as ``grads["norm"]``.
        s = self._compute_bkg_scale()
        nll, grads, _ = self.backend.compute(
            params, self._data_holder, norm=norm * s, return_p=False)

        # 3. dNLL/dnorm comes through the returned gradient dict
        dNLL_dnorm = grads.pop("norm", None)
        if dNLL_dnorm is None:
            raise RuntimeError(
                f"backend {type(self.backend).__name__} did not return "
                f"grads['norm'] for a normed compute")
        dNLL_dnorm = dNLL_dnorm * s          # back to the physical norm

        # 4. Constants: the identity's -log(s)·Σw, then the purity offset.
        # Together they are the mixture NLL
        #   -Σ w·log(p·P/norm + (1-p)·b/N_b).
        nll = nll - np.log(s) * self._sumw + self._log_purity_const

        # 5. Combine gradients: total = direct + norm_chain, **keyed by what
        # the backend and the norm actually provide** — no hard-coded list of
        # parameter blocks.  Any block present in both dicts gets the
        # dNLL/dnorm chain (ck, m0, g0, scalar, coeff, and anything added
        # later), and a block that only enters the normalisation still
        # contributes its chain term.
        total_grads = {}
        for key, g in grads.items():
            ng = norm_grads.get(key)
            if ng is None:
                total_grads[key] = g
            else:
                total_grads[key] = np.asarray(g) + dNLL_dnorm * np.asarray(ng)
        for key, ng in norm_grads.items():
            if key in total_grads or ng is None:
                continue
            total_grads[key] = dNLL_dnorm * np.asarray(ng)

        return nll, total_grads

    # ── unified pipeline (forward + backward) ─────────────────────

    def build_params(self, x, start_after=None):
        """Full forward pipeline: flat ``x`` → kernel params dict.

        Returns ``(params, resolved)`` where *resolved* is the **model
        frame**: the real physics.  This is the point the kernel, the
        likelihood and every observable are evaluated at, and therefore the
        only frame a derivative may be taken around.

        The blind machinery keeps its seed-derived offset in this pipeline
        (between bounds and fixed) purely so that :meth:`report_params` can
        subtract it; it does not make this frame unphysical.  What the analyst
        prints, saves and reads is :meth:`report_params` — the real values
        shifted by the unknown offset.

        The result is cached for one ``x`` (~1.5 ms for a 365-name model, and
        the likelihood calls this once per iteration, a streamed ``fractions``
        once per chunk).  The cache is a pure function of ``(x, constraint
        state)``, so it is **cleared by the constraint manager** when the
        pipeline changes — that is a property of the source, not something a
        caller has to remember to compare.

        The returned dicts are the cached objects — treat them as read-only
        (``dict(params)`` before mutating, as ``lineshape_common`` does).
        """
        x = np.asarray(x, dtype=float).ravel()
        cm = self.cm
        if not getattr(self, "_params_cache_wired", False):
            cm.add_invalidator(self._drop_params_cache)
            self._params_cache_wired = True

        if start_after == "bounds":
            # the input IS the bounded value: it must lie inside its range, or
            # the pipeline would carry an out-of-range physical value
            for i, name in enumerate(cm.var_registry.flat_names):
                if name in cm.bounds:
                    bt = cm.bounds[name]
                    if not (bt.a <= x[i] <= bt.b):
                        raise ValueError(
                            f"build_params(start_after='bounds'): {name}={x[i]!r} "
                            f"is outside its range [{bt.a!r}, {bt.b!r}] — the "
                            f"bounded frame is stored as a physical value and "
                            f"cannot be extrapolated past the wall")
        cache = getattr(self, "_params_cache", None)
        if cache is not None and cache[3] == start_after \
                and cache[0].shape == x.shape and np.array_equal(cache[0], x):
            return cache[1], cache[2]

        resolved = cm.flat_resolve(x, start_after=start_after)
        params = self._kernel_builder.forward(resolved)
        self._params_cache = (x.copy(), params, resolved, start_after)
        return params, resolved

    def _drop_params_cache(self):
        """Forget the cached ``build_params`` result (constraints changed)."""
        self._params_cache = None

    def report_params(self, x):
        """The **blinded display** frame: what the analyst is shown.

        ``build_params(x)[1]`` is the real physics (the model frame the kernel
        and the fit use).  This method subtracts the seed-derived blind offset
        from it, so a reported number is the true value **plus an unknown
        bias** — that is the whole point of blinding, and it means a reported
        value is *not* a physical value.

        Use this frame for printing, saving and plots.  Do **not** use it to
        evaluate the model or to propagate uncertainties: the fit optimises
        the model frame, so a derivative taken around the report frame
        describes a parameter point that was never fitted.
        ``cm.unblind_result(reported)`` recovers the real values.
        """
        return self.cm.blind_result(
            self.build_params(np.asarray(x, dtype=float).ravel())[1])

    def _flat_gradient(self, grad_dict, resolved, x, start_after=None):
        """Full backward pipeline: per-name grads → flat gradient.

        Args:
            grad_dict: per-resolved-name gradient dict.
            resolved: resolved param dict (for constraint backprop).
            x: flat variable vector.

        Returns:
            Flat gradient array with the same shape as *x*.
        """
        grad_flat = self.cm.full_gradient(grad_dict, resolved, x,
                                          start_after=start_after)

        # Zero fixed slots
        for slot_name in self._fixed_slots:
            if slot_name in self.cm.var_registry.flat_names:
                idx = self.cm.var_registry.flat_names.index(slot_name)
                grad_flat[idx] = 0.0
        return grad_flat

    def jacobian(self, x, resolved_names):
        """Jacobian of selected resolved variables w.r.t. flat x.

        For each name in *resolved_names*, sets its backward seed to 1 and
        runs the constraint pipeline backward to get d(name)/d(x_flat).

        Returns
        -------
        J : ndarray, shape (len(resolved_names), len(x))
            J[i, j] = d(resolved_names[i]) / d(x[j])
        names : list of str
            The subset of *resolved_names* that were found in the resolved dict.
        """

        # Forward pass
        _, resolved = self.build_params(x)
        n_cols = len(x)

        rows = []
        kept_names = []
        for name in resolved_names:
            if name not in resolved:
                continue
            kept_names.append(name)
            grad_flat = self.cm.full_gradient(
                {name: 1.0}, resolved, x)
            rows.append(grad_flat)

        if not rows:
            return np.zeros((0, n_cols)), []

        return np.stack(rows), kept_names

    def get_nll(self, x, m0=None, g0=None, start_after=None):
        """Compute NLL and gradient w.r.t. the flat variable vector.

        Pipeline::

            x → build_params → kernel → _flat_gradient → (nll, grad)

        If :attr:`priors` is non-empty, each prior's ``fun(resolved)``
        is added to the NLL and its ``gradients(resolved)`` are merged
        into the gradient chain.

        Args:
            x: flat variable vector (length = ``free_param_names()``).
            start_after: ``None`` (an ``x`` vector, the optimizer frame) or
                ``'bounds'`` (the input is the BOUNDED value ``y`` of each free
                slot, and the returned gradient is ``dNLL/dy``).  See
                :meth:`ConstraintManager.resolve`; used by
                :meth:`compute_numerical_hessian(space='bounded')`.

        Returns:
            ``(nll, grad)`` where ``grad`` has the same shape as ``x`` and is
            ``dNLL/dx`` (``start_after=None``) or ``dNLL/dy`` (``'bounds'``).
        """
        if start_after is None:
            # the interrupt checkpoint stores an x vector; a bounded one must
            # never land there
            self._last_xk = x.copy()
        params, resolved = self.build_params(x, start_after=start_after)
        nll, total_grads = self.get_nll_raw(params)
        grad_dict = self._kernel_builder.backward(total_grads, resolved)

        # Priors: additive NLL penalties + per-parameter gradients
        for prior in self.priors:
            nll += prior.fun(resolved)
            for name, g in prior.gradients(resolved).items():
                grad_dict[name] = grad_dict.get(name, 0.0) + g

        grad_flat = self._flat_gradient(grad_dict, resolved, x,
                                        start_after=start_after)
        return nll, grad_flat

    # ------------------------------------------------------------------
    # Optimization
    # ------------------------------------------------------------------
    def _profile_setup(self, result, param, kw):
        """Common prolog for profile()/profile_scan(): result →
        (x0, h_inv, idx), popping h_inv / h_inv_fd out of *kw*."""
        from .fit_result import FitResult, as_matrix
        if isinstance(result, np.ndarray):
            result = FitResult.from_x(result)      # a flat vector, not a result
        elif not isinstance(result, FitResult):
            result = FitResult.from_result(result)
        x0 = np.asarray(result.x, float)
        h_inv = kw.pop("h_inv", None)
        if h_inv is not None:
            h_inv = as_matrix(h_inv)
        elif result.hess_inv is not None:
            h_inv = as_matrix(result.hess_inv)
        elif not kw.get("h_inv_fd", False):
            raise ValueError(
                "profile needs hess_inv — run fit() with the BFGS method "
                "(the default) so result.hess_inv is populated, pass "
                "h_inv=... explicitly, or set h_inv_fd=True")
        names = self.cm.var_registry.flat_names
        idx = names.index(param) if isinstance(param, str) else int(param)
        return x0, h_inv, idx

    def _profile(self, result, param, delta_q, edges, kw):
        x0, h_inv, idx = self._profile_setup(result, param, kw)
        from .profile import profile_scan
        return profile_scan(self, x0, h_inv, idx, delta_q=delta_q,
                            edges=edges, **kw)

    def profile(self, result, param, delta_q=0.5, **kw):
        """Profile-likelihood scan in the flat parameter space.

        Minos-style predictor-corrector: the quadratic model (the BFGS
        ``hess_inv``) predicts the profile path; each scan point is
        corrected with Newton steps in the nuisance subspace so the path
        tracks the true profile.  1-3 NLL+grad evaluations per scan
        point instead of a full re-minimization.  Each direction stops
        at ΔQ (0.5 by default); use :meth:`profile_scan` to scan to
        explicit left/right edges instead.

        Args:
            result: a :class:`FitResult` (needs ``x`` and ``hess_inv``)
                    or a flat parameter vector (``hess_inv`` required).
            param: the flat parameter name or index to scan.
            delta_q: the target ΔQ (0.5 → the 1σ Minos interval:
                    ΔNLL = ½·χ²₁(68.3%)).
            **kw: passed to :func:`tabpwa.profile.profile_scan`
                  (max_points, max_corr, grow); ``h_inv=...`` overrides
                  the curvature (a 2D array, e.g. from
                  :func:`tabpwa.profile.fd_hessian`) and ``h_inv_fd=True``
                  recomputes it by finite differences.

        Returns:
            A :class:`tabpwa.profile.ProfileResult` — the profile path;
            ``interval(level)`` gives the (lo, hi) values where the
            scaled NLL crosses the level (default 0.5).
        """
        return self._profile(result, param, delta_q, None, kw)

    def profile_scan(self, result, param, lo, hi, step=None, **kw):
        """Profile-likelihood scan from the minimum to left/right edges.

        The on-profile walk (the same predictor-corrector as
        :meth:`profile`) from the fitted value out to explicit edges —
        the usable entry for 1D likelihood plots.  Named
        ``profile_scan`` (not ``scan``): a bare scan usually means a
        plain NLL scan, not the Minos walk.

        Args:
            result: a :class:`FitResult` or flat parameter vector (the
                minimum; as in :meth:`profile`).
            param: the flat parameter name or index to scan.
            lo, hi: the ABSOLUTE flat parameter values of the left and
                right edges (lo < fit value < hi; a None side is
                skipped).
            step: the uniform scan-point spacing (parameter units) —
                the interval resolution; each side ends exactly on its
                edge.  None keeps the adaptive d0/grow scheme.
            **kw: as in :meth:`profile` (max_points, max_corr, grow,
                h_inv, h_inv_fd).

        Returns:
            A :class:`tabpwa.profile.ProfileResult` — ``x_vals``/``dq``
            are the plot-ready (x, scaled-NLL) arrays with the minimum
            anchor at (x̂, 0).  No ΔQ crossings here — for a Minos
            interval use :meth:`profile`.
        """
        x0, h_inv, idx = self._profile_setup(result, param, kw)
        from .profile import profile_scan
        offs = (None if lo is None else float(lo) - x0[idx],
                None if hi is None else float(hi) - x0[idx])
        return profile_scan(self, x0, h_inv, idx, edges=offs, step=step,
                            **kw)

    # ------------------------------------------------------------------
    # Angular moment method (one-chain models)
    # ------------------------------------------------------------------
    def angular_moments(self):
        """The :class:`tabpwa.angular_metric.AngularMoments` analyzer
        for this model, built from the kernel config (one-chain
        models).  Provides the analytic angular integrals and the
        moment-method solve — see :meth:`solve_ckck`."""
        from .angular_metric import AngularMoments
        kc = self.kernel_config
        kinds = [kind for _, kind in kc.get("variables", [])]
        if not kinds and kc["angle_k"].shape[1] > 0:
            why = kc.get("variables_unavailable")
            raise RuntimeError(
                "angular_moments: the model provided no canonical-variable "
                "metadata (one 'phi'/'theta' kind per angle column)"
                + (f" — {why}" if why else "")
                + "; the moment method cannot integrate without it")
        return AngularMoments(kc["matrix_angle"],
                              int(kc.get("n_proj_base", 1)),
                              kc["angle_k"], kc["angle_b"], kinds)

    def solve_ckck(self, data_angles, weights=None):
        """Wave-pair coefficients ``ck ck'*`` from toy data — the
        moment method (no likelihood fit, no normalization step).

        Solves the linear moment system through the analytic angular
        metric; with the direct-sum data moments the normalization is
        inherent (``sum kappa Int w == sum_data W == N_data``).  For
        data distributed as ``eps(x) . P(x)`` pass
        ``weights = 1/eps(x)`` per event — the efficiency cancels.

        Args:
            data_angles: (n_data, n_comp) canonical angle columns of
                the data events.
            weights: optional (n_data,) per-event weights.

        Returns:
            ``(kappa, waves)`` — the (N, N) complex Hermitian
            ``ck ck'*`` matrix and the wave-name list labeling its
            rows/columns (the base-wave order of ``ck``).
        """
        am = self.angular_moments()
        kappa = am.solve(data_angles, weights=weights)
        waves = []
        for entry in self.kernel_config["ck_map"]:
            # the third element is the decay-chain label
            # (e.g. ``MI1m->pip.pim_g_ls_0``) — the wave name is its
            # prefix; fall back to the full ck parameter base name
            label = entry[2] if len(entry) > 2 else entry[0]
            waves.append(label.split("->")[0])
        return kappa, waves

    def fit(self, x0=None, maxiter=1000, ftol=1e-5, gtol=1e-3, callback=None,
            method='BFGS', disp=True, options=None, **kwargs):
        """Minimize NLL using BFGS (default) or any scipy optimizer.

        BFGS provides the full Hessian inverse (result.hess_inv) for
        computing parameter uncertainties:
          errors = sqrt(diag(result.hess_inv))

        Bound transforms (set via set_range) are applied automatically
        inside get_nll(), so the optimizer sees unbounded values.
        To get uncertainties in the after-bounds space use
        :meth:`get_uncertainties` with ``space='bounded'`` (the physical
        curvature), not ``BoundTransform.trans_err`` alone.

        For constrained fits (f(x) = 0), use :meth:`fit_constrained`.

        Args:
            x0: starting point. If None, uses initial_values().
            maxiter: maximum number of iterations.
            ftol: convergence tolerance on function value value change.
            gtol: convergence tolerance on gradient norm.
            callback: optional callback function(xk) called after each step.
            method: scipy.optimize.minimize method (default 'BFGS').
            disp: print convergence messages.
            **kwargs: passed to scipy.optimize.minimize.

        Returns:
            :class:`tabpwa.fit_result.FitResult` wrapping the scipy
            ``OptimizeResult`` (all optimizer fields preserved).
            For BFGS: result.hess_inv contains the inverse Hessian.
        """
        from scipy.optimize import minimize

        if x0 is None:
            x0 = self.initial_values()

        # Cache the last evaluation — the callback reads from here
        # instead of re-running the expensive GPU forward+backward pass.
        _last = {'nll': None, 'grad': None}

        def nll_and_grad(x):
            nll, grad = self.get_nll(x)
            _last['nll'] = nll
            _last['grad'] = grad
            return nll, grad.astype(np.float64)

        # Default callback: print NLL + timing at each iteration
        class IterTracker:
            def __init__(self):
                self.n = 0
                self.t_start = time.time()
                self.t_last = time.time()
            def __call__(self, xk):
                self.n += 1
                t_now = time.time()
                dt = t_now - self.t_last
                t_elapsed = t_now - self.t_start
                self.t_last = t_now
                gn = np.linalg.norm(_last['grad'])
                print(f"  iter {self.n:4d}: NLL = {_last['nll']:.11f}, |grad| = {gn:.4e}, +{dt:.2f}s [{t_elapsed:.1f}s]")
                return False

        tracker = IterTracker()
        user_cb = callback
        if user_cb is None:
            combined_cb = tracker
        else:
            def combined_cb(xk):
                tracker(xk)
                user_cb(xk)

        # Build options dict, skipping None-valued keys (e.g. gtol=None
        # from fit_constrained which uses SLSQP without gradient tolerance).
        opts = {'maxiter': maxiter, 'gtol': gtol, 'disp': disp}
        opts = {k: v for k, v in opts.items() if v is not None}
        if method in ('L-BFGS-B', 'L-BFGS-B'):
            opts['ftol'] = ftol
        if options:
            opts.update(options)
        result = minimize(
            nll_and_grad, x0, jac=True,
            method=method,
            options=opts,
            callback=combined_cb,
            **kwargs
        )
        res = FitResult.from_result(result)
        self._warn_at_boundary(self.boundary_report(res), "fit")
        return res

    def fit_constrained(self, x0=None, maxiter=1000, ftol=1e-5, callback=None,
                        disp=True, constraints=None, **kwargs):
        """Minimize NLL subject to equality/inequality constraints.

        Uses scipy's SLSQP method, which supports constraints of the
        form ``f(x) = 0`` (equality) or ``f(x) >= 0`` (inequality).

        Unlike :meth:`fit`, SLSQP does **not** return ``hess_inv``, so
        parameter uncertainties are not available from this method.

        Args:
            x0: starting point. If None, uses initial_values().
            maxiter: maximum number of iterations.
            ftol: convergence tolerance on function value change.
            callback: optional callback function(xk) called after each step.
            disp: print convergence messages.
            constraints: list of scipy-style constraints, e.g.:

                .. code-block:: python

                    [{'type': 'eq',
                      'fun': lambda x: x[0] + x[1] - 1.0,
                      'jac': lambda x: [1.0, 1.0] + [0.0]*(len(x)-2)}]

                Each constraint must provide ``'fun'`` and ``'jac'``
                (Jacobian of the constraint function).
            **kwargs: passed to ``scipy.optimize.minimize``.

        Returns:
            ``OptimizeResult`` from ``scipy.optimize.minimize`` with
            ``method='SLSQP'``.  No ``hess_inv``.
        """
        return self.fit(x0=x0, maxiter=maxiter, ftol=ftol, gtol=None,
                        callback=callback, disp=disp, method='SLSQP',
                        constraints=constraints, **kwargs)

    def _params_from_fit(self, fit_result, return_bounded=True, hess_inv=None,
                         error_propagation=True):
        """Build dicts of parameter values and errors from a fit result.

        When *hess_inv* is not available (e.g. constrained SLSQP fit),
        errors will be empty.

        Args:
            fit_result: OptimizeResult from fit() method.
            return_bounded: if True, transform values back through
                            bounds to physical space.
                            if False, return raw unbounded optimizer values.
            hess_inv: optional inverse Hessian. If None, tries
                      ``fit_result.hess_inv``.
            error_propagation: if True (default) the errors go through the
                      BOUND Jacobian (they are x-space sigmas); False keeps them
                      as given, for a matrix that is ALREADY in the after-bounds
                      frame (:meth:`compute_numerical_hessian` ``space='bounded'``).

        Note:
            with ``return_bounded=True`` the *values* go through the bound
            transform only (not through scale / blind / mass-width / custom
            transforms), and the *errors* are propagated through the bounds
            stage alone, evaluated at the unbounded value.  See
            :meth:`save_params`: the returned values are written to the
            ``value_bounded`` section, the frame its ``error`` entries
            belong to.

        Returns:
            (values_dict, errors_dict) where each maps slot_name -> float.
            values_dict: best-fit parameter values.
            errors_dict: 1-sigma uncertainties from Hessian diagonal
                         (empty dict if hess_inv unavailable).
        """

        from tabpwa.fit_result import as_matrix

        x_best = fit_result.x
        if hess_inv is None:
            hess_inv = getattr(fit_result, 'hess_inv', None)
        hess_inv = as_matrix(hess_inv)
        if hess_inv is None:
            names = self.cm.var_registry.flat_names
            values = {name: float(x_best[i]) for i, name in enumerate(names)}
            return values, {}
        names = self.cm.var_registry.flat_names
        diag = np.diag(hess_inv)
        if np.any(diag < 0.0):
            # a curvature matrix that is not positive definite cannot give a
            # sigma: report |.| and say so instead of a silent NaN
            import warnings
            bad = [nm for nm, d in zip(names, diag) if d < 0.0]
            warnings.warn(
                f"uncertainties: the curvature matrix is not positive definite "
                f"({len(bad)} negative diagonal entries, e.g. {bad[0]!r}); the "
                f"sigmas are sqrt(|diag|) and must not be quoted as errors",
                RuntimeWarning, stacklevel=3)
        raw_errors = np.sqrt(np.abs(diag))

        values = {}
        errors = {}

        for i, name in enumerate(names):
            values[name] = x_best[i]
            errors[name] = raw_errors[i]

        if return_bounded:
            if error_propagation:
                self.cm.apply_bound_dict(values, errors)
            else:
                self.cm.apply_bound_dict(values)     # values only: dy/dx is
                                                     # already in the errors
        return values, errors

    def get_uncertainties(self, fit_result, return_bounded=True, use_cached=True,
                          return_hess_inv=False, space="x"):
        """Compute parameter uncertainties from a fit result.

        Uses the inverse Hessian from the fit, or computes a numerical
        Hessian via finite-difference gradients when *use_cached* is
        ``False``.

        Bound transforms are automatically propagated for parameters set via
        ``set_range()`` -- and **only** those: scale / blind / mass-width /
        custom transforms are not propagated, so a parameter behind one of
        them reports the sigma of its pre-transform value (see the note in
        :meth:`save_params`).

        For constrained fits (SLSQP) no Hessian is returned by the optimizer, so
        the cached route reports zeros; ``use_cached=False`` computes the
        numerical one and does report sigmas (an x-space curvature, valid where
        the constraints do not bite).

        Args:
            fit_result: OptimizeResult from ``fit()`` method.
            return_bounded: if True (default), returns values and errors
                            in the physical (bounded) space.
                            if False, returns raw unbounded optimizer values.
            use_cached: if True (default), use the STORED matrix of the chosen
                        frame — ``fit_result.hess_inv`` (x) or
                        ``fit_result.hess_inv_bounded`` (after bounds, restored
                        by :meth:`load_results` from
                        ``*_error_matrix_bounded.npy``); a bounded request with
                        nothing stored raises and says how to get one.  If
                        False, ALWAYS compute the numerical Hessian from
                        ``fit_result.x`` (via :meth:`compute_numerical_hessian`)
                        — including for a result that carries no Hessian at all,
                        which used to fall back to the cached route and report
                        zeros.
            return_hess_inv: also return the matrix that was USED, as a
                        ``(uncertainties, hess_inv)`` pair — the frame follows
                        *space*, and so must the ATTRIBUTE it is stored in:

                        ``space='x'`` → the ``(N, N)`` inverse Hessian in the
                        unbounded ``x`` space (where ``fit_result.x``,
                        ``fwd``/``cal_uncertainties_multi`` and ``hess_inv`` all
                        live), so a result that has none — an SLSQP fit, a JSON
                        saved without its error matrix — can be given one::

                            unc, res.hess_inv = fitter.get_uncertainties(
                                res, use_cached=False, return_hess_inv=True)

                        ``space='bounded'`` → the after-bounds COVARIANCE, which
                        belongs in ``res.hess_inv_bounded`` (the attribute
                        :meth:`load_results` fills from
                        ``*_error_matrix_bounded.npy``, so the pair round-trips
                        and ``space='bounded'`` reuses it)::

                            unc, res.hess_inv_bounded = fitter.get_uncertainties(
                                res, use_cached=False, space='bounded',
                                return_hess_inv=True)

                        Assigning it to ``res.hess_inv`` would be wrong — that
                        object is chained through ``dx`` by ``fwd``/``profile``
                        and is a different matrix.

                        ``None`` when no matrix exists (x route, none stored).
            space: which frame the CURVATURE is taken in.
                        ``'x'`` (default) — the optimizer frame: the fit's
                        ``hess_inv`` or its numerical equivalent, with the
                        ``dy/dx`` bound scaling applied to the errors.
                        ``'bounded'`` — the after-bounds value of each free slot
                        (what ``return_bounded=True`` reports), differenced
                        directly: the physical curvature, no delta-method scaling.
                        Use it for a parameter sitting near or at its range edge,
                        where ``dy/dx -> 0`` makes the x route both mis-scaled
                        and singular (MEASURED 154x at a converged optimum
                        0.025 % inside the range).  It reads
                        ``fit_result.hess_inv_bounded`` when one is stored (a
                        ``save_params(..., bounded_errors=True)`` round-trip) and
                        otherwise needs ``use_cached=False``.  With
                        ``return_hess_inv`` it returns that covariance, which
                        belongs in ``res.hess_inv_bounded`` — never in
                        ``res.hess_inv``, which ``fwd``/``cal_uncertainties``
                        chain through ``dx``.

        Returns:
            dict of {slot_name: (value, error)} for every free parameter —
            ``(dict, hess_inv)`` when *return_hess_inv* is set.  Errors are 0.0
            if no Hessian is available.
        """
        import numpy as np

        from tabpwa.fit_result import as_matrix
        self._warn_at_boundary(self.boundary_report(fit_result),
                              "get_uncertainties")
        if space not in ("x", "bounded"):
            raise ValueError(
                f"get_uncertainties: space={space!r} — use 'x' (the optimizer "
                f"frame, the fit's own hess_inv) or 'bounded' (the after-bounds "
                f"values, differenced directly)")
        if space == "bounded":
            if use_cached:
                hess_inv = as_matrix(
                    getattr(fit_result, 'hess_inv_bounded', None))
                if hess_inv is None:
                    raise ValueError(
                        "get_uncertainties: space='bounded' has no STORED "
                        "matrix on this result — save one with "
                        "save_params(..., bounded_errors=True) and "
                        "load_results, or pass use_cached=False "
                        f"({2 * len(fit_result.x)} gradient evaluations)")
            else:
                hess_inv = np.linalg.inv(
                    self.compute_numerical_hessian(fit_result.x,
                                                   space="bounded"))
            values, errors = self._params_from_fit(
                fit_result, return_bounded, hess_inv=hess_inv,
                error_propagation=False)       # dy/dx is already in the errors
            out = {name: (values[name], errors.get(name, 0.0))
                   for name in values}
            return (out, hess_inv) if return_hess_inv else out

        if use_cached:
            hess_inv = as_matrix(getattr(fit_result, 'hess_inv', None))
        else:
            hess_inv = np.linalg.inv(self.compute_numerical_hessian(fit_result.x))
        values, errors = self._params_from_fit(fit_result, return_bounded,
                                               hess_inv=hess_inv)
        # Report frame: _params_from_fit returns the after-bounds values,
        # which (with a blind transform between bounds and fixed) are the
        # blinded report values — no extra shift needed.  Errors are
        # unaffected (constant shift).
        out = {name: (values[name], errors.get(name, 0.0)) for name in values}
        return (out, hess_inv) if return_hess_inv else out

    # ── a soft range that BINDS ──────────────────────────────────────
    #: share of a range width that counts as "on the wall": the delta-method
    #: sigma is already ~7x wrong at 1e-3 of the span (measured 0.15x the
    #: bounded one), so the report and the bounded-Hessian refusal share it
    WALL_TOL = 1e-3

    #: ...and the tighter, purely GEOMETRIC share below which a bounded Hessian
    #: has no room for a centred step at all (1e-6 of the width)
    _HESS_WALL_TOL = 1e-6

    def boundary_report(self, result, tol=None):
        """Free slots sitting ON a range edge — the soft range is binding.

        The sine transform maps a value past the edge to EXACTLY the edge (no
        ``tan(pi/2)/c`` precision problem), so "at the boundary" is an equality,
        not a large number: a fit whose data pull a parameter outside its range
        lands on the wall, where ``dNLL/dx = 0`` by construction.  That is not a
        stationary point of the model: the reported sigma does not exist there
        (the transform's limit, not the model's) — the location and every OTHER
        parameter are still correct.

        Args:
            result: a fit result (``.x``) or a flat vector.
            tol: share of the range width counted as "on the edge"
                (default :attr:`WALL_TOL`).

        Returns:
            ``[(name, value, low, high), …]``, one entry per bound slot whose
            bounded value is within ``tol·(high−low)`` of an edge (an open side
            is ``±inf`` and never triggers it).
        """
        tol = self.WALL_TOL if tol is None else float(tol)
        x = np.asarray(getattr(result, "x", result), dtype=float).ravel()
        raw = self.cm.from_flat(x)
        out = []
        for name in self.cm.var_registry.flat_names:
            if name not in self.cm.bounds:
                continue
            bt = self.cm.bounds[name]
            val = float(bt(raw[name]))
            span = bt.b - bt.a
            eps = tol * span if np.isfinite(span) else tol * max(1.0, abs(val))
            if val <= bt.a + eps or val >= bt.b - eps:
                out.append((name, val, bt.a, bt.b))
        return out

    @staticmethod
    def _warn_at_boundary(blocked, where):
        """One ``RuntimeWarning`` naming every parameter pinned to a range edge."""
        if not blocked:
            return
        import warnings
        parts = ", ".join(
            f"{n}={v:.6g} at {'low' if v - lo <= hi - v else 'high'}"
            f" ({lo:g}..{hi:g})" if np.isfinite(hi - lo) else f"{n}={v:.6g}"
            for n, v, lo, hi in blocked)
        warnings.warn(
            f"{where}: {len(blocked)} parameter(s) sit ON a range edge "
            f"[{parts}] — the range BINDS, so no sigma is defined for them: "
            f"the transform's limit, not the model's (dy/dx = 0 at the edge, so "
            f"the delta sigma collapses and H_xx there is set by the pull).  "
            f"Widen/remove that range and refit, or read a one-sided interval "
            f"from the profile likelihood.",
            RuntimeWarning, stacklevel=3)

    # ── frames for a numerical curvature ─────────────────────────────
    def _bounded_coords(self, x):
        """The AFTER-BOUNDS value of every free slot, and ``dx/dy`` per slot.

        The optimizer variable ``x`` is unbounded; ``y = bound(x)`` is the
        physical value the report frame carries (``flat_resolve(stop_after=
        'bounds')``).  Unbounded slots have ``y = x`` and ``dy/dx = 1``.
        """
        import numpy as np

        names = self.cm.var_registry.flat_names
        raw = self.cm.from_flat(np.asarray(x, float))
        y = np.empty(len(names))
        dxdy = np.ones(len(names))
        for i, name in enumerate(names):
            bt = self.cm.bounds[name] if name in self.cm.bounds else None
            if bt is None:
                y[i] = raw[name]
            else:
                y[i] = bt.forward(raw[name])
                dxdy[i] = 1.0 / bt.grad(raw[name])
        return y, dxdy

    def compute_numerical_hessian(self, x, eps=1e-5, space="x"):
        """Numerical Hessian via 2-point gradient difference.

        For each parameter *j*, perturbs ``x[j] ± eps``, evaluates the
        gradient, and approximates::

            H[i, j] = (grad_i(x+eps·eⱼ) - grad_i(x-eps·eⱼ)) / (2·eps)

        This requires ``2·N`` gradient evaluations (N = free params).
        Shares the engine with :func:`tabpwa.numerics.fd_hess` (the
        profile scan's ``h_inv_fd`` path uses the same matrix).

        The result can replace ``fit_result.hess_inv``::

            import numpy as np
            H = fitter.compute_numerical_hessian(result.x)
            result.hess_inv = np.linalg.inv(H)

        ``space='bounded'`` differences the AFTER-BOUNDS value ``y = bound(x)``
        of every free slot instead (``y`` is what
        ``get_uncertainties(return_bounded=True)`` reports).  That matrix is the
        PHYSICAL curvature: ``inv(H)`` is the covariance of the after-bounds
        values directly, and no ``dy/dx`` scaling is applied afterwards.  It is
        the ORDINARY engine on another variable — ``fd_hess`` over
        ``get_nll(y, start_after='bounds')``, whose pipeline skips the bounds
        stage so the flat vector IS ``y`` and its gradient is ``dNLL/dy`` — not
        a matrix transformed from the x-space one.  It matters because the chain
        from ``y`` to ``x`` is not linear: ``dy/dx → 0`` at a range edge, so the
        x-space route is both mis-scaled and numerically singular there.  MEASURED on a parameter pinned 0.025 % inside its range at a
        converged optimum: ``cond(H_x) = 1.1e11``, the delta method gives
        ``σ_y = 0.044`` while the bounded Hessian gives ``6.81`` — a factor 154,
        and the x-space number moves with the distance to the edge while the
        physical one does not.  Each column here differences
        ``dNLL/dy = (dNLL/dx)·(dx/dy)``, so the ``d²x/dy²`` term is included,
        and the step is taken in ``y`` units (clipped to a quarter of the way to
        each edge — a parameter sitting exactly ON a bound has no finite step and
        raises; a one-sided interval is the profile likelihood's job).

        Args:
            x: flat parameter vector at the minimum (``result.x``).
            eps: finite-difference step (default 1e-5; in ``x`` units for
                 ``space='x'``, in ``y`` units for ``space='bounded'``).
            space: ``'x'`` (the optimizer frame, the default) or ``'bounded'``
                 (each free slot's after-bounds value).

        Returns:
            ``(N, N)`` ndarray — the symmetric Hessian d²(NLL)/dx²
            (``space='x'``) or d²(NLL)/dy² (``space='bounded'``).
        """
        import numpy as np

        from .numerics import fd_hess
        if space == "x":
            return fd_hess(lambda z: self.get_nll(z)[1], x, eps=eps)
        if space != "bounded":
            raise ValueError(
                f"compute_numerical_hessian: space={space!r} — use 'x' (the "
                f"optimizer frame) or 'bounded' (after-bounds values)")

        y0, _dxdy = self._bounded_coords(np.asarray(x, float))
        names = self.cm.var_registry.flat_names
        steps = np.empty(len(y0))
        for k, name in enumerate(names):
            h0 = eps * max(abs(y0[k]), 1.0)
            h = h0
            if name in self.cm.bounds:
                bt = self.cm.bounds[name]
                span = bt.b - bt.a
                # GEOMETRY first: within _HESS_WALL_TOL of an edge there is no
                # trustworthy curvature (the delta sigma is ~7x off at 1e-3 of
                # the span, and the centred step may not fit at all)
                if np.isfinite(span) and (
                        y0[k] - bt.a <= self._HESS_WALL_TOL * span
                        or bt.b - y0[k] <= self._HESS_WALL_TOL * span):
                    raise ValueError(
                        f"compute_numerical_hessian: {name}={y0[k]:.17g} sits "
                        f"ON its bound (within {self._HESS_WALL_TOL:g} of the range "
                        f"width of [{bt.a:g}, {bt.b:g}]) — no sigma is defined "
                        f"there; widen the range, free the parameter, or read a "
                        f"one-sided interval from the profile likelihood")
                h = min(h, 0.25 * (y0[k] - bt.a), 0.25 * (bt.b - y0[k]))
                if not h > 1e-3 * h0:          # second line of defence
                    raise ValueError(
                        f"compute_numerical_hessian: {name} has no room for a "
                        f"step at {y0[k]:.17g} in [{bt.a:g}, {bt.b:g}]")
            steps[k] = h
        # ONE engine, another variable: the pipeline with the bounds stage
        # skipped turns y into the flat vector, so its gradient is dNLL/dy
        return fd_hess(lambda y: self.get_nll(y, start_after="bounds")[1],
                       y0, eps=steps)

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------
    def plot(self, result=None, x=None, params=None, prefix="plots/",
             n_bins=50, cols=4, figsize=(15, 10), show=False, format=None):
        """Plot data vs phsp distributions, saving figures to a directory.
        
        For each variable, shows two histograms:
          - Data (weighted by data weight)
          - Phsp weighted by P × phsp_weight (the model prediction)
        
        Only 1/8 of total variables are plotted (first 6 mass + 9 angle).
        Angle[..., 0] mapped to [-π, π]; angle[..., 1,2] use cos transform.
        
        Figures are saved as:
          {prefix}mass.png      — first 6 mass columns
          {prefix}angles.png    — first 9 angle components (3 pos × 3 comp)
          {prefix}time.png      — time distribution
        
        Args:
            result: OptimizeResult from Fitter.fit(), or a flat array x.
            x: flat variable vector (alternative to result).
            params: full params dict (instead of result/x).
            prefix: directory path for output figures (default "plots/").
                    Created automatically if it doesn't exist.
            n_bins: number of histogram bins.
            cols: number of columns in the subplot grid.
            figsize: figure width; height is auto-scaled per figure.
            show: if True, call plt.show() in addition to saving.
        """
        import matplotlib.pyplot as plt
        import os

        # Resolve the flat x vector
        if params is not None:
            pass  # use params directly
        elif result is not None:
            if isinstance(result, np.ndarray):
                x = result
            elif hasattr(result, 'x'):
                x = result.x
            else:
                x = result
        if x is None and params is None:
            raise ValueError("Provide result, x, or params.")
        if x is not None:
            params, _ = self.build_params(x)

        # first-use loading + the named "not set" errors (never before an
        # argument error, and never a TypeError on a None handle)
        self._check_data_loaded()

        # Compute norm and probabilities (handles batched phsp)
        norm, _ = self._compute_norm_batched(params)
        norm = float(norm)
        _, _, P_data = self.backend.compute(
            params, self._data_holder, norm=norm * self._compute_bkg_scale())

        # Compute P_phsp (backend handles batching internally)
        phsp_h = self._phsp_holder
        if phsp_h is None:
            raise RuntimeError("No phsp data loaded; call set_phsp() first")
        _, _, P_phsp = self.backend.compute(params, phsp_h, norm=None)

        data_np = self._data_np
        phsp_np = self._phsp_np
        dw = data_np["weight"]
        ne_d, ne_p = len(P_data), len(P_phsp)

        # Signal and background weights for phsp model histograms
        purity = self._purity if self._purity is not None else 1.0
        data_total = float(np.sum(dw))

        pw_sig = phsp_np["weight"] * P_phsp                  # unnormalized signal
        pw_bkg = phsp_np["weight"] * phsp_np.get("bkg", np.ones(ne_p))

        sig_norm = float(np.sum(pw_sig))                     # = ∫P·w  (norm)
        bkg_norm = float(np.sum(pw_bkg))                     # = ∫bkg·w (N_b)

        sig_scale = data_total * purity / sig_norm if sig_norm > 0 else 0.0
        bkg_scale = data_total * (1.0 - purity) / bkg_norm if bkg_norm > 0 else 0.0

        # Ensure output directory
        os.makedirs(prefix, exist_ok=True)

        def _make_hist(ax, label, d, p, bins_range=None, n_bins_override=None):
            if bins_range is not None:
                lo, hi = bins_range
            else:
                lo = min(d.min(), p.min())
                hi = max(d.max(), p.max())
            if hi - lo < 1e-12:
                hi = lo + 1.0
            nb = n_bins_override if n_bins_override is not None else n_bins
            bins = np.linspace(lo, hi, nb + 1)
            bin_w = bins[1] - bins[0]
            bin_c = (bins[:-1] + bins[1:]) / 2

            # Data: weighted counts with sqrt(sum(w²)) error bars
            data_y, _ = np.histogram(d, bins=bins, weights=dw)
            data_w2, _ = np.histogram(d, bins=bins, weights=dw ** 2)
            data_err = np.sqrt(data_w2)

            # Model components (histogram over phsp)
            sig_y, _ = np.histogram(p, bins=bins, weights=pw_sig * sig_scale)
            bkg_y, _ = np.histogram(p, bins=bins, weights=pw_bkg * bkg_scale)

            # Stacked histogram: background at bottom, signal on top
            ax.bar(bin_c, bkg_y, width=bin_w, alpha=0.5,
                   color='C3', label='bkg', align='center')
            ax.bar(bin_c, sig_y, width=bin_w, alpha=0.5,
                   color='C1', label='signal', align='center', bottom=bkg_y)

            # Data points on top
            ax.errorbar(bin_c, data_y, yerr=data_err, fmt='o',
                        color='C0', label='data', markersize=3, capsize=2)

            ax.set_xlabel(label, fontsize=7)
            ax.tick_params(labelsize=6)

        def _save_figure(fig, name):
            path = os.path.join(prefix, name)
            fig.savefig(path, dpi=150, bbox_inches='tight', format=format)
            plt.close(fig)
            print(f"  saved {path}")

        # ---- Mass (ALL columns; legacy B→4π kept its 48/8 layout) ----
        n_mass_total = data_np["mass"].shape[1]
        grid_cols = 3 if n_mass_total > 4 else 2
        grid_rows = int(np.ceil(n_mass_total / grid_cols))
        fig, axes = plt.subplots(grid_rows, grid_cols,
            figsize=(figsize[0] * 0.5 * (grid_cols / 2.0),
                     2.2 * grid_rows), squeeze=False)
        for i in range(n_mass_total):
            ax = axes.ravel()[i]
            _make_hist(ax, f"mass[{i}]",
                       data_np["mass"][:, i], phsp_np["mass"][:, i])
        for j in range(n_mass_total, grid_rows * grid_cols):
            axes.ravel()[j].axis("off")
        plt.tight_layout()
        _save_figure(fig, "mass.png")

        # ---- Angles (ALL rows × components; legacy keeps its transforms) ----
        d_angle = data_np["angle"].reshape(ne_d, -1, data_np["angle"].shape[-1])
        p_angle = phsp_np["angle"].reshape(ne_p, -1, phsp_np["angle"].shape[-1])
        n_pos = d_angle.shape[1]
        n_comp = d_angle.shape[2]

        grid_rows = n_pos
        fig, axes = plt.subplots(grid_rows, n_comp,
            figsize=(figsize[0] * 0.6 * (n_comp / 3.0),
                     2.2 * grid_rows), squeeze=False)
        for pos in range(n_pos):
            for comp in range(n_comp):
                d = d_angle[:, pos, comp]
                p = p_angle[:, pos, comp]
                if n_comp == 3 and comp == 0:          # legacy: azimuth
                    d = (d + np.pi) % (2 * np.pi) - np.pi
                    p = (p + np.pi) % (2 * np.pi) - np.pi
                elif n_comp == 3 and comp in (1, 2):   # legacy: polar cos
                    d = np.cos(d)
                    p = np.cos(p)
                _make_hist(axes[pos, comp],
                           f"angle[{pos},{comp}]", d, p)
        plt.tight_layout()
        _save_figure(fig, "angles.png")

        # ---- Time (only when the datasets carry time, e.g. legacy mixing) ----
        if "time" in data_np and "time" in phsp_np:
            fig, ax = plt.subplots(1, 1, figsize=(figsize[0], 3))
            _make_hist(ax, "time", data_np["time"], phsp_np["time"])
            ax.legend(fontsize=8)
            plt.tight_layout()
            _save_figure(fig, "time.png")

        if show:
            plt.show()

    # ------------------------------------------------------------------
    # JSON export (matching archive/w_pw_cfit5_td6_fix29.py format)
    # ------------------------------------------------------------------
    def save_params(self, fit_result, filepath, grad_scale=1.0,
                    bounded_errors=False):
        """Save fit results to JSON file matching archive pw_cfit5_td6_fix29.py format.

        *fit_result* can be:
          - an ``OptimizeResult`` from :meth:`fit()` — saves values + errors + status
          - a flat numpy array ``x`` — saves values only (no errors/status)

        The JSON structure — note **``error`` belongs to ``value_bounded``,
        not to ``value``**::

            value:         {name: float}   resolved frame, blinded (what the
                                           analyst reads; includes scale /
                                           blind / mass-width transforms)
            value_bounded: {name: float}   after-bounds frame, before those
                                           transforms — the frame ``error``
                                           was computed in
            error:         {name: float}   sigma paired with ``value_bounded``
            status:        {NLL, Ndf, jac, success, message, rhorho}

        So to quote a value with its uncertainty, use
        ``value_bounded ± error``.  Pairing ``error`` with ``value`` is wrong
        whenever a scale / blind / mass-width / custom transform is present:
        with ``set_scale({"a": 2.0})`` the reported sigma comes out a factor 2
        too small (0.2837 printed against ``value`` 0.8300, when the matching
        pair is ``value_bounded`` 0.4150 ± 0.2837).

        To convert: ``error`` is a sigma in the **after-bounds** frame, so the
        resolved-frame sigma is ``|dRes/dB| * error`` — *not*
        ``|dRes/d x| * error`` (those differ by ``|dB/dx|``, 0.011 on the
        ``config_amp`` fixture, i.e. two orders of magnitude).  Both factors are
        available from ``cm.full_gradient``; ``_params_from_fit`` is where the
        bounded pairing is produced.

        Two error matrices, two FRAMES, two files.  ``*_error_matrix.npy`` is
        the x-space ``hess_inv`` (what ``fwd``/``profile``/``cal_uncertainties``
        chain through); ``bounded_errors=True`` additionally writes
        ``*_error_matrix_bounded.npy``, the after-bounds covariance
        (:meth:`compute_numerical_hessian` ``space='bounded'``, ``2·N`` gradient
        evaluations), which is the one that stays right for a parameter near a
        range edge.  The JSON says which is which: ``error_frame`` (the ``error``
        dict, ``"value_bounded"``), ``hess_inv_frame`` (``"x"``) and, when the
        second file exists, ``hess_inv_bounded_frame``.  ``load_results``
        restores both (``res.hess_inv`` / ``res.hess_inv_bounded``) and
        ``get_uncertainties(space='bounded')`` reuses the stored one instead of
        recomputing.

        Handles bound transforms, fixed params, same-param aliases,
        scale params, and time parameter defaults automatically.

        Error frame (why ``value_bounded`` exists):
            the ``error`` values are propagated through the **bound** transform
            only and are keyed by the flat (raw) names, so they live in the
            after-bounds frame.  ``value`` is the fully resolved, blinded frame.
            Those differ for any parameter behind a scale / blind / mass-width
            / custom transform, which is exactly why each ``error`` is written
            beside the ``value_bounded`` it belongs to — the file stays
            self-consistent and no error is silently paired with a value from
            another transform stage.  Propagating to the resolved frame instead
            would need the full ``ConstraintManager`` Jacobian
            (``cm.full_gradient``), not just ``BoundTransform.trans_err``.

        Args:
            fit_result: OptimizeResult from fit() method.
            filepath: output JSON file path.
            grad_scale: gradient scaling factor (default 1.0).
                        Matches archive's grad_sacle if used.
        """
        # Normalize: flat x -> empty-status result; any attribute object
        # (scipy OptimizeResult, FitResult, ...) -> FitResult.  From here
        # on every field is a plain attribute (None = unknown).
        import json, os
        if isinstance(fit_result, np.ndarray):
            res = FitResult.from_x(fit_result)
        else:
            res = FitResult.from_result(fit_result)
        x = res.x
        hess_inv = res.hess_inv
        fun = float(res.fun) if res.fun is not None else float('nan')
        jac = res.jac
        success = bool(res.success or False)
        message = str(res.message)

        flat_names = self.cm.var_registry.flat_names
        # Resolved physical values (post-constraints), converted to the
        # blinded report frame — the after-bounds values that the analyst
        # sees.  build_params returns the model frame (shifted), so the
        # offsets are subtracted here.
        _, resolved = self.build_params(x)
        resolved = self.cm.blind_result(resolved)

        # Errors from Hessian.  These are propagated through the BOUND
        # transform only (see the note above), so they live in the
        # after-bounds frame -- record the matching values beside them so the
        # file is self-consistent (an error is never paired with a value
        # from a different transform stage).
        if hess_inv is not None:
            bounded_values, errors = self._params_from_fit(fit_result,
                                                           return_bounded=True)
        else:
            bounded_values, errors = {}, {}

        out = {"value": {}, "error": {}, "value_bounded": {},
               # which frame each block is in; the two matrices are SEPARATE
               # files and must never be read as each other
               "error_frame": "value_bounded", "hess_inv_frame": "x"}
        # Store physical values for all resolved keys (canon + alias)
        for name, val in resolved.items():
            out["value"][name] = float(val)
        # The frame the "error" entries belong to: after the bound transform,
        # before scale / blind / mass-width / custom.
        for name, val in bounded_values.items():
            out["value_bounded"][name] = float(val)
        # Errors only for free params (matches reference JSON convention)
        free_names = set(self.free_param_names())
        for name in free_names:
            if name in errors:
                out["error"][name] = float(errors[name])

        # Add all defaults to value (including fixed params not in flat_names)
        for name, val in self.cm.defaults.items():
            if name not in out["value"]:
                out["value"][name] = float(val)

        # Add fixed ck parameters (from _fixed_slots or old _fixed_params)
        all_param_names = set()
        for comb in self.all_comb:
            for p in comb:
                if isinstance(p, str):
                    all_param_names.add(p)
        for p in sorted(all_param_names):
            r_name = p + self._kernel_builder.tail[0]
            i_name = p + self._kernel_builder.tail[1]
            if r_name in self._fixed_slots and i_name in self._fixed_slots:
                if r_name not in out["value"]:
                    out["value"][r_name] = float(self._fixed_slots[r_name])
                if i_name not in out["value"]:
                    out["value"][i_name] = float(self._fixed_slots[i_name])

        # Model-declared parameter defaults (generic).
        for name, val in self._kernel_builder.param_defaults().items():
            if name not in out["value"]:
                out["value"][name] = float(val)
                out["error"][name] = 0.0

        # Status
        n_params = len(x)
        out["status"] = {
            "NLL": fun,
            "Ndf": n_params,
            "jac": jac.tolist() if hasattr(jac, 'tolist') else (list(jac) if jac is not None else []),
            "success": success,
            "message": message,
        }

        # Correlation matrix for B->rhoA.rhoB params (like archive)
        if hess_inv is not None:
            corr_items = [[i, n] for i, n in enumerate(flat_names) if "B->rhoA.rhoB" in n]
            if corr_items:
                corr_idx = np.array([i for i, n in corr_items])
                corr_order = [n for i, n in corr_items]
                corr_mat = hess_inv[np.ix_(corr_idx, corr_idx)] * grad_scale
                out["status"]["rhorho"] = [corr_order, corr_mat.tolist()]

        # Blind marker: records the seed so the result is known to be
        # blinded (the offsets themselves are not listed — they are
        # re-derived deterministically from seed + names).
        if self.cm.blind_transforms:
            out["blind"] = [tr.to_dict() for tr in self.cm.blind_transforms]

        with open(filepath, 'w') as f:
            json.dump(out, f, indent=2)
        print(f"✓ Saved fit results to {filepath}")

        # Save error matrix (inverse Hessian) alongside the JSON
        if hasattr(fit_result, 'hess_inv') and fit_result.hess_inv is not None:
            err_path = os.path.splitext(filepath)[0] + "_error_matrix.npy"
            np.save(err_path, fit_result.hess_inv)
            print(f"✓ Saved error matrix to {err_path}")

        # ... and, opt-in, the AFTER-BOUNDS covariance as its OWN file: it is a
        # different frame, so it can never overwrite or be mistaken for the one
        # above (a file name is the tag a reader actually sees)
        b_path = (os.path.splitext(filepath)[0]
                  + "_error_matrix_bounded.npy")
        cov = None
        if bounded_errors:
            import warnings
            x_best = np.asarray(res.x, float)
            try:
                H = self.compute_numerical_hessian(x_best, space="bounded")
            except ValueError as exc:
                # a fit parked ON a soft range edge has no interior curvature to
                # difference: keep the result file and say so instead of failing
                warnings.warn(f"save_params: no bounded error matrix — {exc}",
                              RuntimeWarning, stacklevel=2)
                H = None
            if H is not None:
                try:
                    cov = np.linalg.inv(H)
                except np.linalg.LinAlgError:
                    warnings.warn(
                        "save_params: the bounded Hessian is singular — no "
                        "bounded error matrix written", RuntimeWarning,
                        stacklevel=2)
        if cov is not None:
            np.save(b_path, cov)
            out["hess_inv_bounded_frame"] = "value_bounded"
            with open(filepath, 'w') as f:
                json.dump(out, f, indent=2)
            print(f"✓ Saved bounded error matrix to {b_path}")
        elif os.path.exists(b_path):
            # this JSON carries no tag for it, so a file left by an earlier save
            # is STALE: remove it rather than let load_results find it by name
            os.remove(b_path)

        return out

    # ------------------------------------------------------------------
    # Convenience / utility
    def save_hessian(self, fit_result, filepath, space="x"):
        """Save the inverse Hessian to a ``.npy`` file.

        Args:
            fit_result: OptimizeResult from ``fit()`` (must have
                        ``.hess_inv``).
            filepath: output path (convention: ``*.npy``).
            space: ``'x'`` (default) saves ``fit_result.hess_inv``;
                   ``'bounded'`` saves the after-bounds covariance instead,
                   computed from ``fit_result.x`` (``2·N`` gradient
                   evaluations — a different frame, so use a different file).
        """
        import numpy as np
        from tabpwa.fit_result import as_matrix
        if space == "bounded":
            H = self.compute_numerical_hessian(fit_result.x, space="bounded")
            np.save(filepath, np.linalg.inv(H))
            return
        if space != "x":
            raise ValueError(
                f"save_hessian: space={space!r} — use 'x' or 'bounded'")
        hess_inv = as_matrix(getattr(fit_result, 'hess_inv', None))
        if hess_inv is None:
            raise ValueError("fit_result has no hess_inv")
        np.save(filepath, hess_inv)

    def load_results(self, json_path, hessian_path=None):
        """Load fit results from a JSON file and optionally the error matrix.

        The JSON file should have been saved by :meth:`save_params`.
        The full parameter state is reconstructed via
        :meth:`load_params`: ``x`` from the ``"value"`` dict **and** the
        fixed-parameter values from the same dict (names not currently
        fixed are ignored).

        If *hessian_path* is not given, the method looks for
        ``{json_stem}_error_matrix.npy`` alongside the JSON and loads
        it automatically if present.

        Args:
            json_path: path to the JSON file from :meth:`save_params`.
            hessian_path: optional path to a ``.npy`` file.  If ``None``
                          (default), auto-detects ``_error_matrix.npy``.

        Returns:
            :class:`tabpwa.fit_result.FitResult` with ``.x`` (and
            ``.hess_inv`` if the error matrix was found).
        """
        import json, numpy as np, os
        from tabpwa.fit_result import FitResult
        with open(json_path) as f:
            data = json.load(f)
        res = FitResult.from_x(self.load_params(data))
        if hessian_path is None:
            auto_path = os.path.splitext(json_path)[0] + "_error_matrix.npy"
            if os.path.exists(auto_path):
                hessian_path = auto_path
        n_slots = len(res.x)
        def _checked(path, tag):
            """Load a matrix only if the JSON SAYS it belongs to this result."""
            if tag not in data:
                return None
            m = np.load(path)
            if m.shape != (n_slots, n_slots):
                raise ValueError(
                    f"load_results: {os.path.basename(path)} is "
                    f"{m.shape} for {n_slots} free parameters — it belongs to "
                    f"another run (the JSON says {tag!r} but the shape disagrees)")
            return m

        if hessian_path:
            res.hess_inv = _checked(hessian_path, "hess_inv_frame")
        # the after-bounds covariance is a SEPARATE file, restored separately
        # (its own attribute: it must never be read as the x-space matrix).  The
        # JSON tag is the proof it belongs to THIS result: a stale file from an
        # earlier save with the same stem is not one.
        auto_bounded = (os.path.splitext(json_path)[0]
                        + "_error_matrix_bounded.npy")
        if os.path.exists(auto_bounded):
            m = _checked(auto_bounded, "hess_inv_bounded_frame")
            if m is not None:
                res.hess_inv_bounded = m
        return res

    def save_constraints(self, filepath):
        """Save all constraints (fixed, same, scale, bounds, transforms, priors) to JSON.

        Args:
            filepath: output JSON path.
        """
        import json
        out = self.cm.to_dict()
        out["priors"] = [p.to_dict() for p in self.priors]
        out["custom_transforms"] = [tr.to_dict() for tr in self.cm.custom_transforms]
        with open(filepath, "w") as f:
            json.dump(out, f, indent=2)
        print(f"✓ Saved constraints to {filepath}")

    def load_constraints(self, filepath):
        """Load constraints from a JSON file saved by :meth:`save_constraints`.

        Resets and re-applies all fixed/same/scale/bound settings, custom
        transforms, and priors.  Also normalises old-format bare keys
        (without ``r``/``i`` suffix) to full slot names for backward compat.
        """
        import json
        from tabpwa.param import prior_from_dict, transform_from_dict
        with open(filepath) as f:
            data = json.load(f)

        self.set_fixed(data.get("fixed", {}), reset=True)
        self.set_same(data.get("same", []), reset=True)

        # Backward compat: normalise old bare scale keys (without ``r`` suffix)
        # before calling set_scale (scale_params is now a snapshot dict)
        scale_data = dict(data.get("scale", {}))
        names = set(self.var_registry.flat_names)
        for key in list(scale_data):
            if key not in names and key + self._kernel_builder.tail[0] in names:
                scale_data[key + self._kernel_builder.tail[0]] = scale_data.pop(key)
        self.set_scale(scale_data, reset=True)

        # Re-apply bounds (before blind — offsets scale with the ranges)
        for name, spec in data.get("bounds", {}).items():
            self.set_range(name, spec["low"], spec["high"])

        # Re-apply blind transforms (deterministic from seed + names)
        self.cm.blind_transforms.clear()
        for bd in data.get("blind", []):
            self.cm.set_blind(bd["names"], bd["seed"],
                              scale=bd.get("scale", 1.0))

        # Re-apply custom transforms
        self.cm.custom_transforms.clear()
        for td in data.get("custom_transforms", []):
            self.cm.add_transform(
                transform_from_dict(td, fitter=self)
            )

        # Re-apply priors
        self.priors.clear()
        for pd in data.get("priors", []):
            self.add_prior(prior_from_dict(pd))

        print(f"✓ Loaded constraints from {filepath}")

    # ------------------------------------------------------------------
    def _grad_flat(self, fun, param_names, resolved, x0, jac=False):
        """Compute optimizer-space gradient of *fun* w.r.t. *param_names*.

        When *jac* is ``True``, ``fun(phys_dict)`` must return
        ``(value, {name: gradient, ...})``.
        Otherwise a 3-point finite difference is computed.
        """
        import numpy as np

        names = [n for n in param_names if n in resolved]
        if not names:
            return None

        if jac:
            _, grad_dict = fun({n: float(resolved[n]) for n in names})
        else:
            grad_dict = {}
            for name in names:
                base = float(resolved[name])
                eps = 1e-5 * max(1.0, abs(base))
                rp = dict(resolved); rp[name] = base + eps
                vp = fun({n: float(rp[n]) for n in names})
                rm = dict(resolved); rm[name] = base - eps
                vm = fun({n: float(rm[n]) for n in names})
                grad_dict[name] = (vp - vm) / (2 * eps)

        if not grad_dict:
            return None
        return self.cm.full_gradient(
            grad_dict, resolved, x0)

    def cal_uncertainties(self, fun, param_names, fit_result, jac=False):
        """Propagate fit uncertainties to a function of physical parameters.

        When ``jac=False`` (default), a 3‑point finite difference is
        used for the gradient.  When ``jac=True``, ``fun`` must return
        ``(value, {name: gradient, ...})`` — an analytical gradient
        dict mapping each parameter name to its partial derivative.

        Args:
            fun: callable ``fun(phys_dict) → float``, where *phys_dict*
                 maps parameter names to their best-fit values.  With
                 ``jac=True`` returns ``(float, dict)`` instead.
            param_names: list of physical parameter names that *fun*
                         depends on (e.g. ``["a1(1260)p_mass"]``).
            fit_result: OptimizeResult from ``fit()`` (has ``.x`` and
                        ``.hess_inv``).
            jac: if ``True``, *fun* returns an analytical gradient dict.

        Returns:
            (value, uncertainty) where *value* is ``fun(best_fit_phys)``
            and *uncertainty* is the 1σ error propagated from the fit.
        """
        x0 = fit_result.x
        from tabpwa.fit_result import as_matrix
        hess_inv = as_matrix(getattr(fit_result, 'hess_inv', None))
        resolved = self.build_params(x0)[1]      # model frame, see below

        names = [n for n in param_names if n in resolved]
        if not names:
            raise ValueError(f"None of {param_names} found in resolved parameters")

        fit_dict = {n: float(resolved[n]) for n in names}
        if jac:
            value, _ = fun(fit_dict)
        else:
            value = fun(fit_dict)

        if hess_inv is None:
            return value, 0.0

        gf = self._grad_flat(fun, param_names, resolved, x0, jac=jac)
        if gf is None:
            return value, 0.0
        std = float(np.sqrt(max(gf @ hess_inv @ gf, 0.0)))
        return value, std

    # -- forward-mode duals -----------------------------------------
    def fwd_names(self):
        """The fixed parameter space for :class:`tabpwa.fwd.Fwd`.

        The free parameters in ``x``-slot order (``free_param_names()``), so
        every ``Fwd`` built by this fitter shares one gradient layout.
        """
        return list(self.free_param_names())

    def fwd_parameter(self, name, value=0.0):
        """``Fwd`` for one parameter: unit tangent at *name*'s slot.

        The seed is a delta at the parameter's index in :meth:`fwd_names`,
        so ``fwd_parameter("rho_mass") * 2.0`` is the dual of the quantity
        ``2*rho_mass``.
        """
        from .fwd import Fwd

        names = self.fwd_names()
        try:
            i = names.index(name)
        except ValueError:
            raise KeyError(
                f"{name!r} is not a free parameter; available: {names}") from None
        grad = np.zeros(len(names), dtype=float)
        grad[i] = 1.0
        return Fwd(value, grad)

    def fwd_backward(self, kernel_grads, resolved):
        """Chain kernel gradient blocks (``ck``/``m0``/``g0``) to names.

        The companion of :meth:`fwd_of`: a ``compute()`` returns
        ``{"ck": ..., "m0": ...}``; this maps it onto the physical parameters
        so the result can be fed to ``fwd_of`` / :meth:`sum_stream`.
        """
        return self._kernel_builder.backward(kernel_grads, resolved)

    def sum_stream(self, fn, resolved=None, data=None, batch=None, norm=None,
                   x=None):
        """Sum a **chunked** contribution over a sample.

        *fn* receives a backend handle and returns whatever you want summed —
        a number, a :class:`tabpwa.fwd.Fwd`, or any pytree of those (dict /
        list / tuple) — and the chunks are added up leaf by leaf.  ``+`` is
        the only operation, so a plain number and a dual are both supported:
        the leaf type decides whether a gradient comes along.

        Chunks are **outer**: one ``load_data`` per chunk, every output reads
        that same handle, so per-handle caches are built once per chunk.

        Args:
            fn: ``fn(handle) -> value | pytree``; or a kernel-param dict /
                list of dicts, in which case the helper computes each of them
                on the handle and turns the result into a dual with
                *resolved* (so the variable loop lives here).
            resolved: physical-parameter dict for the param-dict form.
            x: the flat parameter vector the param-dict form chains its
                gradient at.  Required by that form (a dual's gradient is
                meaningless without the point it was taken at); ignored by
                the callable form, whose *fn* builds its own duals.
            data: numpy dict of the sample; ``None`` = the fitter's phsp.
            batch: events per chunk; ``None`` = one pass over the whole
                sample (the fitter's existing handle, nothing freed).
            norm: forwarded to ``backend.compute`` (``None`` = unnormalised).

        Returns:
            The summed contribution, in the shape *fn* returned.
        """
        param_form = not callable(fn)
        if param_form:
            if resolved is None:
                raise ValueError(
                    "sum_stream: the param-dict form needs `resolved` (the "
                    "physical dict, e.g. build_params(x)[1])")
            if x is None:
                raise ValueError(
                    "sum_stream: the param-dict form needs `x` (the flat "
                    "vector those params were built from) — the dual chain "
                    "resolved -> free depends on it")
            params = [fn] if isinstance(fn, dict) else list(fn)
        else:
            params = None

        if data is None:
            self._ensure_datasets(need=("phsp",))    # first-use loading, once
        if data is None and batch is None:
            if self._phsp_holder is None:
                raise RuntimeError(
                    "sum_stream: the phase space is not loaded — call "
                    "set_phsp() (or set_data/set_phsp, or use a config whose "
                    "data: section declares them)")
            chunks = [self._phsp_holder]
            own_handle = False
        else:
            if batch is not None and int(batch) <= 0:
                raise ValueError(f"sum_stream: batch must be > 0, got {batch}")
            arrays = self._phsp_np if data is None else data
            if arrays is None:
                raise RuntimeError(
                    "sum_stream: the phase space is not loaded — call "
                    "set_phsp() (or set_data/set_phsp)")
            if not isinstance(arrays, dict):
                raise TypeError(
                    "sum_stream: pass the numpy arrays (a handle cannot be "
                    "sliced); use data=None for the fitter's phsp")
            chunks = _data_split(arrays, batch)
            own_handle = True

        def contributions():
            """One contribution per chunk, the handle freed before the next."""
            for chunk in chunks:
                handle = self.backend.load_data(chunk) if own_handle else chunk
                try:
                    if param_form:
                        out = [self.fwd_of(
                            *self._compute_and_chain(prm, handle, resolved,
                                                     norm), x=x)
                            for prm in params]
                        yield out[0] if len(params) == 1 else out
                    else:
                        yield fn(handle)
                finally:
                    if own_handle and hasattr(handle, "free"):
                        handle.free()

        # ``batch_sum`` is exactly this fold (first seeds, later ones add) and
        # keeps one accumulated tree alive instead of one per chunk.  The
        # empty case is checked here, *before* the fold: wrapping it in
        # ``except ValueError`` would also swallow a callback's own
        # ``ValueError`` and misreport it as an empty sample.
        it = iter(contributions())
        first = next(it, _NO_CHUNK)
        if first is _NO_CHUNK:
            raise ValueError(
                "sum_stream: the sample is empty — nothing to sum over")
        return batch_sum(lambda out: out, _chain_first(first, it))

    def _compute_and_chain(self, params, handle, resolved, norm=None):
        """``(value, chained gradient dict)`` of one kernel-param dict."""
        Q, grads, _ = self.backend.compute(params, handle, norm=norm)
        return Q, self.fwd_backward(grads, resolved)

    def fd_jacobian(self, fn, args=(), kwargs=None, *, fit_result=None,
                    x=None, rel=1e-5, names=None):
        """Central-difference Jacobian of ``fn``, in ``x`` space.

        *fn* is called as ``fn(phys, *args, **kwargs)`` (resolved dict in, a
        real scalar or 1-D array out).  ``args``/``kwargs`` are passed
        explicitly — never collected variadically — so the fitter's own
        keywords cannot be swallowed by the callable's ``**kwargs``.

        Returns ``(values, J)`` with ``J[i, j] = d values[i] / d x[j]``:
        exactly what :func:`tabpwa.fwd.rows` and ``Fwd.sigma`` consume.

        Two sweeps give that same matrix, differing only in cost:

        * ``names=None`` (default) steps the flat slots and re-resolves
          (``build_params(x ± h e_j)[1]`` — the MODEL frame) — ``2·len(x)``
          evaluations.  Aliases
          move together and the bounds Jacobian is included by construction,
          so it cannot be wrong; use it when the observable depends on many
          parameters (a fit fraction depends on all of them).
        * ``names=[...]`` steps those resolved *values* and chains the result
          analytically (``cm.full_gradient``, no model evaluation) —
          ``2·len(names)`` evaluations.  Cheaper for a small set (a
          Breit-Wigner mass/width), but the set must be **complete**: aliased
          names share one ``x`` slot, so omitting one under-counts it.

        The observable must be **real** — a complex return raises rather than
        being silently truncated.

        Args:
            fn: ``fn(phys_dict, *args, **kwargs) -> float | array`` (real).
            args / kwargs: forwarded to *fn* after the phys dict.
            fit_result / x: the point (``fit_result.x`` wins).
            rel: relative step (``h = rel * max(1, |value|)``).
            names: perturb these resolved names instead of the flat slots.

        Returns:
            ``(values, J)`` — ``J.shape == (values.size, len(x))``.
        """
        if fit_result is not None:
            x = fit_result.x
        if x is None:
            raise ValueError("fd_jacobian needs fit_result or x")
        x = np.asarray(x, dtype=float).ravel()
        # The MODEL frame (``build_params``), not the blinded *report* frame:
        # a blind shift is part of the model the fit optimises (the fit
        # re-optimises against it), so the physical point at x is the model
        # one.  ``report_params`` only removes the offset for display, and
        # evaluating the model there answers a different question.
        resolved = self.build_params(x)[1]

        extra_kw = dict(kwargs or {})

        def call(phys):
            return _as_real_observable(fn(phys, *args, **extra_kw),
                                       "fd_jacobian")

        if names is None:
            # flat slots: aliases move together, bounds Jacobian included
            values = call(resolved)
            J = np.zeros((values.size, x.size))
            for j in range(x.size):
                h = rel * max(1.0, abs(float(x[j])))
                up, dn = x.copy(), x.copy()
                up[j] += h
                dn[j] -= h
                J[:, j] = (call(self.build_params(up)[1])
                           - call(self.build_params(dn)[1])) / (2.0 * h)
            return values, J

        # named resolved values, chained to x afterwards
        keys = [n for n in names if n in resolved]
        dropped = [n for n in names if n not in resolved]
        if not keys:
            raise ValueError(
                "fd_jacobian: none of the requested names are resolved")
        if dropped:
            # silence here is the under-count failure mode: a caller who
            # believes it swept N parameters gets N-1 columns
            warnings.warn(
                f"fd_jacobian: {len(dropped)} requested name(s) are not "
                f"resolved and were skipped: {dropped[:4]}",
                RuntimeWarning, stacklevel=2)
        # only the perturbed names need a float: a config may carry a
        # non-float (complex) resolved entry that is not being differentiated
        base = dict(resolved)
        values = call(base)
        J = np.zeros((values.size, len(keys)))
        for j, name in enumerate(keys):
            v = float(base[name])
            h = rel * max(1.0, abs(v))
            up, dn = dict(base), dict(base)
            up[name] = v + h
            dn[name] = v - h
            J[:, j] = (call(up) - call(dn)) / (2.0 * h)

        # phys -> x: analytic chain, one row per perturbed name
        chain = np.array([self.cm.full_gradient({n: 1.0}, resolved, x)
                          for n in keys])
        return values, J @ chain

    def fwd_of(self, value, grad_dict, x):
        """``Fwd`` for one summed quantity: ``value`` + gradient over ``x``.

        ``value`` is a scalar the kernel returned for a sample
        (``compute(..., norm=None)`` gives ``Q = sum_e w_e.P(e)``) and
        *grad_dict* must be the **chained-by-name** gradient of that same
        scalar — the result of ``_kernel_builder.backward(grads, resolved)``,
        i.e. ``{physical_name: dvalue/dname}``.  Raw kernel blocks
        (``{"ck": ..., "m0": ..., "g0": ...}``) are rejected: they carry
        kernel slots, not parameter names.

        The returned gradient spans the **free parameters in ``x`` order**
        (:meth:`fwd_names`) — the space a fit covariance (``hess_inv``) lives
        in.  The resolved dict is *not* that space: it holds aliases
        (``rhoB_width`` is ``rhoA_width``), derived values
        (``resolved = bounds(x)``, so ``d resolved/dx`` is not 1) and unpacked
        names.  The chain therefore goes through
        ``cm.full_gradient(grad_dict, resolved, x)``, so a name that reaches a
        free slot only through an alias/transform/bounds still carries its
        contribution instead of being dropped.  Skipping it makes
        ``R.sigma(hess_inv)`` wrong (measured on ``config_amp``: 0.00759
        instead of the finite-difference 0.003813).

        **``x`` is the only point parameter, and ``resolved`` is derived from
        it** — never passed alongside.  Two separate arguments would let a
        caller chain a gradient taken at one point through the transforms of
        another, which is meaningless (and locally undetectable: the value
        would still look right).  Every quantity that is to be combined — a
        ratio, a difference, a covariance — must come from the same ``x``;
        that is the contract this signature enforces.  For another point,
        build another ``AmplitudeFractions`` / use another ``x``.

        Args:
            value: the scalar (a plain number from ``compute``).
            grad_dict: ``{resolved name: d value / d name}`` — the result of
                ``_kernel_builder.backward(grads, build_params(x)[1])``, i.e.
                the kernel backward **at this same x**.
            x: the flat free-parameter vector the value and gradient belong to.
        """
        from .fwd import Fwd

        if any(k in grad_dict for k in ("ck", "m0", "g0", "scalar",
                                        "coeff", "norm")):
            raise ValueError(
                "fwd_of expects physical-name gradients (e.g. "
                "_kernel_builder.backward(grads, resolved)), not raw kernel "
                f"blocks: got keys {sorted(grad_dict)[:6]}")

        x = np.asarray(x, dtype=float).ravel()
        resolved = self.build_params(x)[1]         # the model frame at this x
        grad = self.cm.full_gradient(grad_dict, resolved, x)
        return Fwd(value, np.asarray(grad, dtype=float))

    def cal_uncertainties_multi(self, fun, param_names, fit_result, jac=False,
                                return_cov=True):
        """Covariance between multiple observables (direct method).

        Calls ``chain_gradient`` per observable.  More efficient than
        :meth:`cal_uncertainties_multi_vec` when the number of observables
        is much smaller than the number of free parameters.

        See :meth:`cal_uncertainties_multi_vec` for argument and return
        value documentation.
        """
        import numpy as np

        from tabpwa.fit_result import as_matrix

        x0 = fit_result.x
        hess_inv = as_matrix(getattr(fit_result, 'hess_inv', None))
        # model frame: the point the kernel computes at (see fd_jacobian)
        resolved = self.build_params(x0)[1]
        names = [n for n in param_names if n in resolved]

        # The callback sees exactly the names that will be differentiated, in
        # both branches: a `fun` reading a name outside `param_names` must fail
        # loudly (``KeyError``, as before) rather than be silently
        # under-counted by a sweep that never perturbs it.
        fit_dict = {n: float(resolved[n]) for n in names}
        if jac:
            values, grad_dicts = fun(fit_dict)
        else:
            values, grad_dicts = fun(fit_dict), None
        values = list(values)
        n_obs = len(values)

        # no covariance (or nothing to differentiate): zero errors, no sweep
        if hess_inv is None or not names:
            return ((values, np.zeros((n_obs, n_obs))) if return_cov
                    else (values, np.zeros(n_obs)))

        if not jac:
            # the named sweep returns the x-space matrix directly
            values, G = self.fd_jacobian(fun, x=x0, names=names)
            return _cov_return(G, hess_inv, list(values), return_cov)

        G = np.zeros((n_obs, len(x0)))
        for i in range(n_obs):
            if grad_dicts[i]:
                G[i] = self.cm.full_gradient(grad_dicts[i], resolved, x0)
        return _cov_return(G, hess_inv, values, return_cov)

    def cal_uncertainties_multi_vec(self, fun, param_names, fit_result, jac=False,
                                    return_cov=True):
        """Covariance between multiple observables via Jacobian.

        Computes the Jacobian of physical parameters w.r.t. flat x once, then
        reuses it for all observables — avoids repeated
        ``chain_gradient``/``flat_gradient``/``apply_bound_grads`` calls.
        Most efficient when the number of observables is much larger than
        the number of free parameters.

        Args:
            fun: callable ``fun(phys_dict) → list[float]`` (or
                 ``(list[float], list[dict])`` when ``jac=True``).
            param_names: list of physical parameter names.
            fit_result: OptimizeResult from ``fit()``.
            jac: if ``True``, *fun* returns analytical gradients.
            return_cov: if True (default), returns ``(values, cov)``
                        with *cov* = ``(n_obs × n_obs)``; if False,
                        returns ``(values, errors)`` with per-observable
                        1σ uncertainties.

        Returns:
            If *return_cov* is True: ``(values, cov)``.
            If *return_cov* is False: ``(values, errors)``.
        """
        import numpy as np

        from tabpwa.fit_result import as_matrix

        x0 = fit_result.x
        hess_inv = as_matrix(getattr(fit_result, 'hess_inv', None))
        # model frame (see cal_uncertainties_multi)
        resolved = self.build_params(x0)[1]
        names = [n for n in param_names if n in resolved]

        # same contract as ``cal_uncertainties_multi``: the callback sees only
        # the differentiable names
        fit_dict = {n: float(resolved[n]) for n in names}
        if jac:
            values, grad_dicts = fun(fit_dict)
        else:
            values, grad_dicts = fun(fit_dict), None
        values = list(values)
        n_obs = len(values)

        if hess_inv is None or not names:
            return ((values, np.zeros((n_obs, n_obs))) if return_cov
                    else (values, np.zeros(n_obs)))

        if not jac:
            values, G = self.fd_jacobian(fun, x=x0, names=names)
            return _cov_return(G, hess_inv, list(values), return_cov)

        # the resolved -> x Jacobian once, reused for every observable
        J, _ = self.jacobian(x0, names)
        G = np.zeros((n_obs, len(x0)))
        for i in range(n_obs):
            for name, g in grad_dicts[i].items():
                G[i] += g * J[names.index(name)]
        return _cov_return(G, hess_inv, values, return_cov)

    def get_particle_model(self, particle_name):
        """Find a particle model by resonance name.

        Args:
            particle_name: resonance name from config, e.g. ``"a1(1260)p"``.

        Returns:
            The particle model instance.

        Raises:
            ValueError: if *particle_name* is not found.
        """
        return self.model.particle_model(particle_name)

    def get_bw_params(self, particle_name, fit_result):
        """BW peak mass and width for a single resonance from fit result.

        The AMPLITUDE MODEL supplies both halves — which parameters the pole
        depends on and the pole itself (``particle_bw_params``) — so this
        method holds no particle protocol.  Computes 1σ uncertainties via
        :meth:`cal_uncertainties`.

        Args:
            particle_name: resonance name from config, e.g. ``"a1(1260)p"``.
            fit_result: OptimizeResult from ``fit()`` method (has ``.x``
                        and ``.hess_inv``).

        Returns:
            dict with keys ``"mass_bw"``, ``"width_bw"``,
            ``"mass_bw_err"``, ``"width_bw_err"``.
        """
        import numpy as np

        # --- 1. The AMPLITUDE MODEL owns the particle protocol ---
        _, resolved = self.build_params(fit_result.x)
        bw_fun, param_names = self.model.particle_bw_params(
            particle_name, resolved)
        if not param_names:
            raise ValueError(f"No fitted parameters found for '{particle_name}'")

        # --- 2. BW params and covariance via cal_uncertainties_multi ---
        vals, cov = self.cal_uncertainties_multi(bw_fun, param_names, fit_result)

        return {"mass_bw": vals[0], "width_bw": vals[1],
                "mass_bw_err": float(np.sqrt(max(cov[0, 0], 0.0))),
                "width_bw_err": float(np.sqrt(max(cov[1, 1], 0.0))),
                "mass_width_cov": float(cov[0, 1])}

    # -- display labels: decay/particle from the tree, params from the model
    def name_display_map(self):
        """Particle-name -> LaTeX label (see :meth:`DecayTree.name_display_map`)."""
        return self.decay_tree.name_display_map()

    def display_decay(self, decay):
        """LaTeX label for a decay (see :meth:`DecayTree.display_decay`)."""
        return self.decay_tree.display_decay(decay)

    def display_chain(self, chain):
        """LaTeX label for a decay chain (see :meth:`DecayTree.display_chain`)."""
        return self.decay_tree.display_chain(chain)

    def display_g_ls(self, decay):
        """Labels for g_ls partial waves (see :meth:`BaseModel.display_g_ls`)."""
        return self.model.display_g_ls(decay)

    def display_g_lsbar(self, decay):
        """Labels for g_lsbar waves (see :meth:`BaseModel.display_g_lsbar`)."""
        return self.model.display_g_lsbar(decay)

    def display_a_total(self, chain):
        """Label for the total amplitude (see :meth:`BaseModel.display_a_total`)."""
        return self.model.display_a_total(chain)

    def param_display(self, name):
        """Parameter-name -> LaTeX label (see :meth:`BaseModel.param_display`)."""
        return self.model.param_display(name)

    def free(self):
        """Free all memory held by the backend.

        The NUMPY arrays are kept: ``_data_np`` / ``_phsp_np`` are host copies
        that ``plot_pw_groups`` and ``AmplitudeFractions`` still read after a
        free, so only the backend-side handles are released.
        """
        if self._data_holder is not None and hasattr(self._data_holder, 'free'):
            self._data_holder.free()
        if self._phsp_holder is not None and hasattr(self._phsp_holder, 'free'):
            self._phsp_holder.free()
        self.backend.free()
        self._data_holder = None
        self._phsp_holder = None
        # `_phsp_scratch` is a SECOND reference to the phsp handle and is what
        # the norm actually computes on (`_compute_norm_batched`).  Leaving it
        # set — with `_phsp_n > 0` — let `free(); set_data(...); get_nll()` run
        # the norm on FREED memory: a segfault on `cuda_v4_pwa` (no ptr guard)
        # and `Q = 0` on kernels that early-return on a null handle.
        self._phsp_scratch = None
        self._phsp_n = 0


# ====================================================================
# Example usage
# ====================================================================
if __name__ == "__main__":
    import numpy as np

    print("=" * 70)
    print("Fitter example")
    print("=" * 70)

    # Create fitter from config
    fitter = Fitter("config_angle.yml")
    print(f"n_wave = {fitter.n_wave}")

    # ---- Set constraints (like pw_cfit5_td6_fix29.py) ----
    all_params = set()
    for comb in fitter.all_comb:
        for p in comb:
            if isinstance(p, str):
                all_params.add(p)

    fixed_params = {}
    for p in sorted(all_params):
        if p.endswith("g_ls_0"):
            fixed_params[p] = 1.0 + 0.0j
    fitter.set_fixed(fixed_params)

    print(f"Free params: {fitter.pc.n_free_vars}")
    print(f"Free param names ({len(fitter.free_param_names())}):")
    for n in fitter.free_param_names():
        print(f"  {n}")

    # ---- Generate random test data ----
    n_events_data = 200
    n_events_phsp = 500

    data = {
        "mass": np.random.random((n_events_data, 48)),
        "q": np.random.random((n_events_data, 72)),
        "angle": np.random.random((n_events_data, 24, 3)),
        "frac": np.random.random((n_events_data,)),
        "time": np.random.random((n_events_data,)),
        "bkg": np.random.random((n_events_data,)) * 0.01,
        "weight": np.ones((n_events_data,)),
    }
    phsp = {
        "mass": np.random.random((n_events_phsp, 48)),
        "q": np.random.random((n_events_phsp, 72)),
        "angle": np.random.random((n_events_phsp, 24, 3)),
        "frac": np.random.random((n_events_phsp,)),
        "time": np.random.random((n_events_phsp,)),
        "bkg": np.zeros((n_events_phsp,)),
        "weight": np.ones((n_events_phsp,)),
    }

    fitter.set_data(data)
    fitter.set_phsp(phsp)
    fitter.set_default_params(
        m0=np.random.random(fitter.n_m0) + 2,
        g0=np.random.random(fitter.n_g0) + 0.1,
        scalar=[0.6, 0.01, 0.506, 0.01, 0.9, 0.2],
    )

    # ---- Test get_nll with constraint variables ----
    x0 = fitter.initial_values(seed=42)
    print(f"\nx0 shape: {x0.shape}")
    import time
    t0 = time.time()
    nll, grad_x = fitter.get_nll(x0)
    t = (time.time() - t0) * 1000
    print(f"NLL = {nll:.6f}, time = {t:.1f} ms")
    print(f"grad_x range: [{grad_x.min():.4f}, {grad_x.max():.4f}]")

    # ---- Verify gradient numerically ----
    from .numerics import fd_grad
    k5 = min(5, len(x0))
    num = fd_grad(lambda z: fitter.get_nll(z)[0], x0, eps=1e-5, idx=range(k5))
    errs = np.abs(np.asarray(grad_x[:k5]) - num) / (np.abs(num) + 1e-10)
    for k in range(k5):
        print(f"  x[{k:2d}]: ana={grad_x[k]:+.6e} num={num[k]:+.6e} "
              f"rel_err={errs[k]:.2e}")

    print(f"\nMax relative error (first 5): {errs.max():.2e}")
    print("✓ Fitter works!" if errs.max() < 0.05
          else "⚠ Check gradient accuracy")

    fitter.free()


def load_fit(source, backend=None, load_data=True, cm=None, strict=True):
    """Auto-load a fit session from *source* (config path or dict).

    The config form decides the class:

    * a template carrying ``broadcast:`` → a
      :class:`~tabpwa.joint_fit.SameTopoJointFitter` over its variants
      (one shared model/cm);
    * anything else → a plain :class:`Fitter`, with
      ``apply_constrains()`` called and (``load_data=True``) the config's
      datasets loaded.

    File paths come from the global path map (:mod:`tabpwa.paths`) —
    ``bind_paths`` / ``path_scope`` / ``TABPWA_PATH_MAP``.

    ``Fitter`` itself ignores a stray ``broadcast:`` key; this is the
    entry point that honours it.
    """
    from tabpwa.config_broadcast import ConfigBroadcast

    if ConfigBroadcast.has_broadcast(source):
        from tabpwa.joint_fit import SameTopoJointFitter
        return SameTopoJointFitter(source, backend=backend,
                                   load_data=load_data, cm=cm, strict=strict)

    fitter = Fitter(source, backend=backend, cm=cm, autoload=bool(load_data))
    fitter.apply_constrains()
    if load_data:
        fitter.load_all_data()
    return fitter
