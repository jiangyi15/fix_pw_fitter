"""cuda_flat_pwa_gen_s0e2 backend — the s0e fused tile on the flat ``pwa_gen``
config, with the packed-CSR step and the two-chain sparse dot.

Thin registration shim; the kernel lives in
:mod:`tabpwa.cuda._flat_pwa_gen_s0e2`.  A multi-BW chain (``n_res != 1``) is
rejected at construction with a ``ValueError`` naming ``cuda_flat_pwa_gen2``.
"""
from tabpwa.backends.core import register_backend
from tabpwa.cuda import _flat_pwa_gen_s0e2 as _k
from tabpwa.cuda.cost_flat_pwa_gen import s0e_tile


@register_backend("cuda_flat_pwa_gen_s0e2", model="pwa_gen", tags=('n_res1', "fp32_cache"))
class CUDAFlatPwaGenS0E2Backend(_k.CUDAFlatPwaGenS0E2Backend):
    """Registered alias of the wrapper in ``tabpwa.cuda._flat_pwa_gen_s0e2``."""

    #: the model default: the per-event cost of one compute
    cost_model = staticmethod(s0e_tile)
