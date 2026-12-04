"""
CUDA kernel v3 ampcache — sparse Catmull-Rom + cached angular amplitudes.

Copy of the v3 sparse kernel extended with a per-handle cache of the
minimal-set angular amplitudes Amp_s = fa·fl (272 unique values per event
for the current configs), so the per-event per-wave amplitude is

    a_w = ck_w · Amp_slot_of_wave[w](q, angles) / bw_p_w(m)

i.e. the angular factor Amp is pure per-event kinematics and the BW
propagator 1/bw_p is recomputed every iteration from the floating m0/g0.
The angular cache is filled at load_data (fp64 compute, float2 storage —
constant over the fit, so the fp32 rounding is a fixed per-event factor that
does not move the minimum) and reused for every compute() call with no build
check in the hot path.  momentum/angle are uploaded only transiently for the
fill and are NOT kept on the device (mass is kept for the per-iteration BW
recompute).  Unlike cuda_v3_cache this keeps m0/g0 fitted (their gradients
still flow).
"""

import os
import numpy as np
from cffi import FFI

_ffi = FFI()
_ffi.cdef("""
void* cuda_create_context_v3(
    const int* m0_i,int n1, const int* g0_i,int n2,
    const int* g0_m,int n3, const int* mass_i,int n4,
    const int* fl_t,int n5, const int* fl_q,int n6,
    const int* bw_o,int n7, const int* fl_o,int n8,
    const int* ang_i,int n9,
    const double* ak,int n10, const double* ab,int n11,
    const double* mar,int n12, const double* mai,int n13,
    const double* gtr,int n14, const double* gti,int n15,
    double gmin,double gdel,int gbins,
    const double* mg,int n16,
    const int* gci,int ngci,
    const double* ft,int n17, double flmin,double fldel,int fbins,
    int nw,int nr,int nd,int nub,int ngr,
    int nm,int nmom,int nak_,int nat,int nac,
    int n_m0p,int n_g0p,
    int batch_size,
    const int* slot_of_wave,int n_slot,
    const int* rep_of_slot,int n_rep,
    int n_uniq);
void cuda_free_context_v3(void*);
void* cuda_load_data_v3(void*,const double*,int,const double*,int,
    const double*,int,const double*,const double*,const double*,
    const double*,int);
void cuda_free_data_v3(void*);
void cuda_compute_v3(void*,void*,
    const double*,const double*,const double*,const double*,
    double,double,double,double,double,double,double,int,
    double*,double*,double*,double*,double*,double*,double*,double*);
void cuda_gram_matrix_v3(void*,void*,
    const double*,const double*,
    double*,double*,double*,double*,double*,double*);
int cuda_get_device_count();
int cuda_get_device_name(char*,int);
void cuda_get_profile_v3(void*,double*,int*);
void cuda_enable_profile_v3(void*,int);
""")


def _load_lib():
    from tabpwa.cuda.build import ensure
    lib_path = ensure("kernels_v3_ampcache.cu", "libcuda_kernels_v3_ampcache.so")
    if not lib_path:
        raise RuntimeError(
            f"v3 ampcache CUDA library not found at {lib_path}.")
    return _ffi.dlopen(lib_path)


class DataHandle:
    def __init__(self, ptr, lib, ne):
        self.ptr = ptr
        self._lib = lib
        self.ne = ne
        self._keep = []

    def free(self):
        if self.ptr is not None:
            self._lib.cuda_free_data_v3(self.ptr)
            self.ptr = None
            self._keep.clear()

    def __del__(self):
        self.free()


class CUDAKernelV3AmpCache:
    def __init__(self, config, batch_size=50000, lib_path=None):
        self._ctx = None
        self._lib = None
        self._ka = []
        self._lib = _load_lib()
        n_dev = self._lib.cuda_get_device_count()
        if n_dev > 0:
            name_buf = _ffi.new("char[256]")
            self._lib.cuda_get_device_name(name_buf, 256)
            print(f"v3 ampcache GPU: {_ffi.string(name_buf).decode()}")
        else:
            raise RuntimeError("No CUDA devices found")

        from ..wave_order import tile_wave_orders

        c = tile_wave_orders(config)
        self.config = c
        self.n_wave = c["matrix_angle"].shape[1]
        self.n_res = c["bw_order"].size // self.n_wave
        self.n_decay = c["fl_order"].size // self.n_wave
        self.n_unique_bw = len(c["m0_index"])
        self.n_gamma_rows = c["matrix_gamma"].shape[0]
        self.n_mass = int(np.max(c["mass_index"])) + 1
        self.n_momentum = int(np.max(c["fl_q_index"])) + 1
        self.n_angle_k = c["angle_k"].shape[0]
        self.n_angle_total = (int(np.max(c["angle_index"])) + 1
                              if len(c["angle_index"]) > 0 else 0)
        self.n_angle_comp = c["angle_k"].shape[-1]
        self.n_m0_params = int(np.max(c["m0_index"])) + 1
        self.n_g0_params = int(np.max(c["g0_index"])) + 1

        # cuda_v3_ampcache: minimal-set angular-cache layout
        from tabpwa.amp_cache import build_amp_cache_layout
        self.n_uniq, self.slot_of_wave, self.rep_of_slot = \
            build_amp_cache_layout(c)
        self._ka = []
        self._last_dnorm = None

        def _db(a):
            arr = np.ascontiguousarray(a, np.float64)
            buf = _ffi.from_buffer(arr)
            self._ka.append(buf)
            return _ffi.cast("double*", buf)

        def _ib(a):
            arr = np.ascontiguousarray(a, np.int32)
            buf = _ffi.from_buffer(arr)
            self._ka.append(buf)
            return _ffi.cast("int*", buf)

        ma = c["matrix_angle"]
        gt = c["gamma_table"]
        mg = c["matrix_gamma"]
        gamma_col_idx = np.argmax(mg, axis=1).astype(np.int32)

        self._ctx = self._lib.cuda_create_context_v3(
            _ib(c["m0_index"]), len(c["m0_index"]),
            _ib(c["g0_index"]), len(c["g0_index"]),
            _ib(c["g0_mass_index"]), len(c["g0_mass_index"]),
            _ib(c["mass_index"]), len(c["mass_index"]),
            _ib(c["fl_type"]), len(c["fl_type"]),
            _ib(c["fl_q_index"]), len(c["fl_q_index"]),
            _ib(c["bw_order"]), len(c["bw_order"]),
            _ib(c["fl_order"]), len(c["fl_order"]),
            _ib(c["angle_index"]), len(c["angle_index"]),
            _db(c["angle_k"].flatten()), c["angle_k"].size,
            _db(c["angle_b"].flatten()), c["angle_b"].size,
            _db(np.real(ma).flatten()), ma.size,
            _db(np.imag(ma).flatten()), ma.size,
            _db(np.real(gt).flatten()), gt.size,
            _db(np.imag(gt).flatten()), gt.size,
            float(c["gamma_min"]), float(c["gamma_delta"]), gt.shape[-1],
            _db(mg.flatten()), mg.size,
            _ib(gamma_col_idx), len(gamma_col_idx),
            _db(c["fl_table"].flatten()), c["fl_table"].size,
            float(c["fl_min"]), float(c["fl_delta"]), c["fl_table"].shape[-1],
            self.n_wave, self.n_res, self.n_decay,
            self.n_unique_bw, self.n_gamma_rows,
            self.n_mass, self.n_momentum,
            self.n_angle_k, self.n_angle_total, self.n_angle_comp,
            self.n_m0_params, self.n_g0_params, batch_size,
            _ib(self.slot_of_wave), len(self.slot_of_wave),
            _ib(self.rep_of_slot), len(self.rep_of_slot),
            self.n_uniq)

    def load_data(self, data):
        ka = []
        def _db(a):
            arr = np.ascontiguousarray(a, np.float64)
            buf = _ffi.from_buffer(arr)
            ka.append(buf)
            return _ffi.cast("double*", buf)

        ne = data["mass"].shape[0]
        mass = data["mass"].reshape(ne, -1)[:, :self.n_mass]
        mom = data["q"].reshape(ne, -1)[:, :self.n_momentum]
        ang = data["angle"].reshape(ne, -1)[:, :self.n_angle_total
                                            * self.n_angle_comp]
        nang = self.n_angle_total
        bkg_key = "bkg_raw" if "bkg_raw" in data else "bkg"

        dh = DataHandle(self._lib.cuda_load_data_v3(
            self._ctx, _db(mass), mass.shape[1],
            _db(mom), mom.shape[1], _db(ang), nang,
            _db(data["frac"]), _db(data["time"]),
            _db(data["weight"]), _db(data[bkg_key]), ne), self._lib, ne)
        dh._keep = ka
        return dh

    def compute(self, params, data_handle, norm=None, return_p=True):
        ck = params["ck"]
        nw = self.n_wave
        nu_ = self.n_unique_bw      # gradient buffer size
        nm_ = self.n_m0_params      # m0 parameter array size
        ng_ = self.n_gamma_rows      # gradient buffer size
        gg_ = self.n_g0_params       # g0 parameter array size
        use_norm = 0 if norm is None else 1
        norm_val = norm if norm is not None else 0.0

        ck_r = np.real(ck).astype(np.float64)
        ck_i = np.imag(ck).astype(np.float64)
        m0 = np.zeros(nm_, np.float64)
        m0[:len(params["m0"])] = np.asarray(params["m0"])
        g0 = np.zeros(gg_, np.float64)
        g0[:len(params["g0"])] = np.asarray(params["g0"])
        G, DG, DM, Ap_, pr_, pp_ = params["scalar"]

        oQ = _ffi.new("double*")
        oDn = _ffi.new("double*")
        oP = (np.zeros(data_handle.ne, np.float64)
              if return_p else None)
        ogck_r = np.zeros(nw, np.float64)
        ogck_i = np.zeros(nw, np.float64)
        ogm0 = np.zeros(nu_, np.float64)
        ogg0 = np.zeros(ng_, np.float64)
        ogsc = np.zeros(6, np.float64)

        ka = []
        def _db(a):
            arr = np.ascontiguousarray(a, np.float64)
            buf = _ffi.from_buffer(arr)
            ka.append(buf)
            return _ffi.cast("double*", buf)

        self._lib.cuda_compute_v3(
            self._ctx, data_handle.ptr,
            _db(ck_r), _db(ck_i), _db(m0), _db(g0),
            G, DG, DM, Ap_, pr_, pp_, norm_val, use_norm,
            oQ, (_db(oP) if oP is not None else _ffi.NULL), oDn, _db(ogck_r), _db(ogck_i),
            _db(ogm0), _db(ogg0), _db(ogsc))

        self._last_dnorm = float(oDn[0]) if use_norm else None

        m0_idx = self.config["m0_index"]
        g0_idx = self.config["g0_index"]
        grad_m0 = np.zeros(self.n_m0_params, np.float64)
        grad_g0 = np.zeros(self.n_g0_params, np.float64)
        for i, idx in enumerate(m0_idx):
            grad_m0[idx] += ogm0[i]
        for i, idx in enumerate(g0_idx):
            grad_g0[idx] += ogg0[i]

        grads = {"ck": ogck_r + 1j * ogck_i,
                 "m0": grad_m0, "g0": grad_g0,
                 "scalar": ogsc.copy()}
        return oQ[0], grads, (oP if return_p else None)

    def compute_gram(self, phsp_handle, m0, g0):
        ng2 = self.n_wave // 8
        sz = ng2 * ng2
        oMpp_r = np.zeros(sz, np.float64)
        oMpp_i = np.zeros(sz, np.float64)
        oMmm_r = np.zeros(sz, np.float64)
        oMmm_i = np.zeros(sz, np.float64)
        oMpm_r = np.zeros(sz, np.float64)
        oMpm_i = np.zeros(sz, np.float64)
        m0_arr = np.zeros(self.n_unique_bw, np.float64)
        m0_arr[:len(m0)] = np.asarray(m0)
        g0_arr = np.zeros(self.n_gamma_rows, np.float64)
        g0_arr[:len(g0)] = np.asarray(g0)
        ka = []
        def _db(a):
            arr = np.ascontiguousarray(a, np.float64)
            buf = _ffi.from_buffer(arr)
            ka.append(buf)
            return _ffi.cast("double*", buf)
        self._lib.cuda_gram_matrix_v3(
            self._ctx, phsp_handle.ptr,
            _db(m0_arr), _db(g0_arr),
            _db(oMpp_r), _db(oMpp_i),
            _db(oMmm_r), _db(oMmm_i),
            _db(oMpm_r), _db(oMpm_i))
        return (oMpp_r.reshape(ng2, ng2) + 1j * oMpp_i.reshape(ng2, ng2),
                oMmm_r.reshape(ng2, ng2) + 1j * oMmm_i.reshape(ng2, ng2),
                oMpm_r.reshape(ng2, ng2) + 1j * oMpm_i.reshape(ng2, ng2))

    def get_profile(self):
        out_t = _ffi.new("double[10]")
        out_n = _ffi.new("int*")
        self._lib.cuda_get_profile_v3(self._ctx, out_t, out_n)
        names = ["g_bw", "amp_cache_amp", "amp_reduce_time",
                 "grad_ck", "grad_bw_dom", "grad_g0", "grad_scalar"]
        return [(names[i] if i < len(names) else f"k{i}", out_t[i])
                for i in range(min(out_n[0], 10))]

    def enable_profile(self, enable=True):
        self._lib.cuda_enable_profile_v3(self._ctx, 1 if enable else 0)

    def free(self):
        if self._ctx is not None:
            self._lib.cuda_free_context_v3(self._ctx)
            self._ctx = None
        self._ka.clear()

    def __del__(self):
        self.free()
