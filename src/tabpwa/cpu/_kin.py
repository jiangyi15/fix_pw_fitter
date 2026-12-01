"""cffi wrapper for ``kernels_cpu_kin.c`` — the compiled momenta → row stage.

A NEW standalone kernel (its own source, its own ``.so`` via
``tabpwa.cpu.build.ensure``, its own wrapper): the numpy path
(``pwa_event_data_tree`` + ``decay_angles_vectorized``) stays the reference it
is gated against.  The input is a :class:`tabpwa.kinematics.KinematicsPlan`
(indices only), so no particle name crosses the boundary.
"""
import numpy as np
from cffi import FFI

ffi = FFI()
ffi.cdef("""
typedef struct {
    int n_finals, n_topo, n_decay, n_res, n_comp, n_blocks, cm_boost;
    const int *leaf, *node_first, *node_count, *ch0, *ch1;
    const int *sub_first, *sub_len, *sub_slot;
    const int *var_vertex, *var_kind, *phi_mix;
    const int *blk_order, *blk_cp;
} kin_plan;

void kin_rows(const kin_plan *plan, long n, const double *momenta,
              double *mass, double *q, double *angle);
""")

_lib = None


def _load_lib():
    """Build/load ``libcpu_kernels_cpu_kin.so`` (the shared CPU driver)."""
    global _lib
    if _lib is None:
        from tabpwa.cpu.build import ensure
        path = ensure("kernels_cpu_kin.c")
        if not path:
            raise RuntimeError(
                "cpu_kin: the row kernel could not be built "
                "(kernels_cpu_kin.c); build with "
                "`python -m tabpwa.cpu.build --force`")
        _lib = ffi.dlopen(path)
    return _lib


class KinematicsKernel:
    """``rows(momenta) -> {mass, q, angle}`` for one plan."""

    def __init__(self, plan):
        from tabpwa.kinematics import MAX_FINALS, MAX_NODES

        if plan.n_finals > MAX_FINALS or \
                int(plan.node_count.max(initial=0)) > MAX_NODES:
            raise ValueError("cpu_kin: the plan exceeds the kernel's scratch")
        self.plan = plan
        self._lib = _load_lib()

        def iarr(a):
            a = np.ascontiguousarray(np.asarray(a, np.int32).ravel())
            if a.size == 0:
                return ffi.NULL
            return ffi.cast("int *", int(a.ctypes.data))

        # keep EVERY array alive: a cast only borrows the buffer
        self._keep = [
            np.ascontiguousarray(np.asarray(a, np.int32).ravel())
            for a in (plan.leaf, plan.node_first, plan.node_count, plan.ch0,
                      plan.ch1, plan.sub_first, plan.sub_len, plan.sub_slot,
                      plan.var_vertex, plan.var_kind, plan.phi_mix,
                      plan.blk_order, plan.blk_cp)]
        p = ffi.new("kin_plan *")
        (p.n_finals, p.n_topo, p.n_decay, p.n_res, p.n_comp, p.n_blocks) = (
            plan.n_finals, plan.n_topo, plan.n_decay, plan.n_res,
            plan.n_comp, plan.n_blocks)
        p.cm_boost = 1 if plan.cm_boost else 0
        (p.leaf, p.node_first, p.node_count, p.ch0, p.ch1, p.sub_first,
         p.sub_len, p.sub_slot, p.var_vertex, p.var_kind, p.phi_mix,
         p.blk_order, p.blk_cp) = [iarr(a) for a in self._keep]
        self._plan_c = p

    def rows(self, momenta):
        """(n, n_finals, 4) momenta in the config's final order → the row dict."""
        plan = self.plan
        mom = np.ascontiguousarray(np.asarray(momenta, np.float64))
        if mom.ndim != 3 or mom.shape[1] != plan.n_finals or mom.shape[2] != 4:
            raise ValueError(
                f"cpu_kin: expected (n, {plan.n_finals}, 4), got {mom.shape}")
        n = mom.shape[0]
        mass = np.empty((n, plan.n_mass), np.float64)
        q = np.empty((n, plan.n_q), np.float64)
        angle = np.empty((n, plan.n_angle_rows, plan.n_comp), np.float64)
        if n:
            self._lib.kin_rows(
                self._plan_c, n,
                ffi.cast("double *", int(mom.ctypes.data)),
                ffi.cast("double *", int(mass.ctypes.data)),
                ffi.cast("double *", int(q.ctypes.data)),
                ffi.cast("double *", int(angle.ctypes.data)))
        return {"mass": mass, "q": q, "angle": angle}
