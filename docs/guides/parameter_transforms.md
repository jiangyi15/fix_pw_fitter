# Parameter transforms — implementation

`tabpwa/param/`: the transform pipeline, bounds, priors, `CKProduct` and
`ConstraintManager`.

## Parameter transforms (`tabpwa.param`)

`src/tabpwa/param/` is the parameter-transform layer, and it is a **LEAF**:
it imports only the standard library and numpy (`sympy` only lazily, inside
`SympyTransform`), never another `tabpwa` module.  The rest of the tree imports
it — that direction is what lets it become a standalone distribution.

* `constraint.py` — `Transform` (`forward`/`backward`/`to_dict`), the pipeline
  stages (`NameResolution`, `FixedValueTransform`, `UnBlindTransform`,
  `LinearTransform`, priors), `CKProduct` and `ConstraintManager`.
* `boundary.py` — the sine bound maps (`Boundary`, `BoundTransform`,
  `START_GRAD`), the one-sided/two-sided range shapes.
* `naming.py` — the `(magnitude, phase)` slot-suffix policy `complex_tail()`,
  owned here as a context variable.  `build_defaults.scope(complex_tail=…)`
  MIRRORS its value here, because `build_defaults` may import the layer but not
  the reverse.
* `complex_ops.py` — `polar_to_reim(r, θ)` / `reim_vjp(gx, gy, r, θ)`: the
  plain-number polar chart (`z = r·e^{iθ}`, SIGNED `r`, `det J = r`; the VJP is
  finite at `r = 0`, only the inverse is singular there).  A transform that
  consumes `re`/`im` calls these from its own `forward`/`backward`; it is not a
  pipeline stage and is not registered.  `fwd.reim` stays the dual-number
  (forward-mode) version, and the inverse map is deliberately absent.
* `tabpwa/param_plugins.py` — the transforms that read the particle registry
  (`BWParamsTransform`); the ~16 particle-model transforms stay beside their
  models and import `tabpwa.param`.  Importing `tabpwa` registers the plugin
  classes.  The old deep paths `tabpwa.param_constraint` / `tabpwa.boundary` are
  gone; the names `tabpwa` re-exports are unchanged.

`tests/test_packaging.py` gates the boundary (no `tabpwa`/escaping-relative
import inside the subpackage) and the re-exports.  The transform/prior
decorators are exported as `register_transform` / `register_prior` (the plugin
class needs the first).  The intended standalone
distribution name is `partransform` (free on PyPI; `parspace` / `paramspace`
are taken), with `ConstraintManager` exported as `TransformPipeline`; the
subpackage is the seam, the packaging move is not done yet.
