"""tabpwa-specific parameter transforms.

These read a particle MODEL (or the particle registry), which is why they live
outside :mod:`tabpwa.param`: that layer must stay a leaf that imports no other
``tabpwa`` module.  Importing this module registers the classes into the
package's transform registry.
"""
from tabpwa.param import Transform, register_transform


# ================================================================
# BWParamsTransform — get_bw_params as a Transform
# ================================================================

@register_transform
class BWParamsTransform(Transform):
    """Transform: model parameters → Breit-Wigner mass and width.

    ``forward`` reads the model's physical parameters (mass + gamma
    couplings) from the resolved dict and writes
    ``"{model.name}_mass_bw"`` and ``"{model.name}_width_bw"``.

    ``backward`` propagates gradients from the BW names back to the
    input parameters via centered finite differences through
    ``model.get_bw_params()``.

    ``has_inverse`` is ``False``.

    Parameters
    ----------
    model : object
        Particle model with ``get_bw_params(dict)``,
        ``get_gamma_name()``, and a ``name`` attribute.
    """

    _has_inverse = False

    def __init__(self, model):
        self.model = model
        in_names = [f"{model.name}_mass"] + list(model.get_gamma_name())
        out_names = [f"{model.name}_mass_bw", f"{model.name}_width_bw"]
        self.input_names = in_names
        self.output_names = out_names

    def forward(self, d):
        bw = self.model.get_bw_params(d)
        return {self.output_names[0]: bw["mass_bw"],
                self.output_names[1]: bw["width_bw"]}

    def backward(self, grad_out, d_in=None):
        resolved = dict(d_in) if d_in else {}
        d_mass = grad_out.get(self.output_names[0], 0.0)
        d_width = grad_out.get(self.output_names[1], 0.0)
        if d_mass == 0.0 and d_width == 0.0:
            return {name: 0.0 for name in self.input_names}

        eps = 1e-6
        bw0 = self.model.get_bw_params(resolved)
        grads = {}
        for name in self.input_names:
            rp = dict(resolved)
            rp[name] = resolved[name] + eps
            bw_p = self.model.get_bw_params(rp)

            rm = dict(resolved)
            rm[name] = resolved[name] - eps
            bw_m = self.model.get_bw_params(rm)

            dm_dx = (bw_p["mass_bw"] - bw_m["mass_bw"]) / (2 * eps)
            dw_dx = (bw_p["width_bw"] - bw_m["width_bw"]) / (2 * eps)
            grads[name] = d_mass * dm_dx + d_width * dw_dx
        return grads

    def to_dict(self):
        """Serialize to a JSON-compatible dict.

        The serialised form includes ``particle_name``, ``model_type``
        (registered name), and ``model_kwargs`` (constructor kwargs)
        so the model can be reconstructed standalone via
        ``build_particle()``.
        """
        from tabpwa.particle_model.base import ALL_MODELS
        # Find the registered name for this model class
        model_type = next((n for n, c in ALL_MODELS.items()
                          if isinstance(self.model, c)),
                         type(self.model).__name__)
        # Only serialise JSON-safe kwargs (exclude numpy arrays etc.)
        safe_kwargs = {k: v for k, v in self.model.kwargs.items()
                       if isinstance(v, (str, int, float, bool, list, dict))}
        return {"type": "BWParamsTransform",
                "particle_name": self.model.name,
                "model_type": model_type,
                "model_kwargs": safe_kwargs}

    @classmethod
    def from_dict(cls, d, **kwargs):
        """Reconstruct from *to_dict()* output.

        Resolution order (first wins):
        1. ``model`` keyword argument — direct model instance.
        2. ``fitter`` keyword argument — calls ``fitter.get_particle_model()``.
        3. Standalone — uses ``build_particle()`` from saved
           ``model_type`` and ``model_kwargs``.

        Args:
            d: dict from ``to_dict()``.
            **kwargs: may include ``model`` (instance) or ``fitter``.

        Returns:
            A new :class:`BWParamsTransform` instance.
        """
        model = kwargs.get("model")
        if model is None and "fitter" in kwargs:
            model = kwargs["fitter"].get_particle_model(d["particle_name"])
        if model is None:
            from tabpwa.particle_model.base import build_particle
            model = build_particle(d["particle_name"],
                                   model=d["model_type"],
                                   **d.get("model_kwargs", {}))
        return cls(model)


