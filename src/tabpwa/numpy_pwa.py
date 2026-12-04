"""
numpy_pwa — pure-PWA NumPy kernel: P(e) = Σ_p |A_p(e)|², shared ck.

Derived from the original ``tabpwa.numpy_kernel.NumpyKernel`` amplitude
chain (running width g0·γ(m), per-resonance BW denominators, per-decay
Blatt-Weisskopf form factors, matrix_angle angular basis) with the time /
D0-D0bar-mixing / scalar parts removed, and replaced by a generic sum over
``n_proj`` incoherent projections.

Layout (the config is PER-WAVE, see :mod:`tabpwa.wave_order`):

    n_wave   = len(ck)                     # one coupling per (block, wave)
    cols     = n_proj · n_wave             # matrix_angle.shape[1], [p][b][w]
    A_p(e)   = Σ_k  ck_k · a_{p,k}(e)      # all projections SHARE ck
    P(e)     = Σ_p |A_p(e)|²

``NumpyPWAKernel`` consumes the builder's per-wave ``bw_order``/``fl_order``
directly (no ``tile_wave_orders``) and derives
``n_proj = matrix_angle.shape[1] // n_wave`` from the shape.  The CP /
identical-particle blocks are already column groups of ``matrix_angle``
(there is no projection-count doubling and no ``cp_block`` flag in the
computation; the constructor keeps the argument only for API compatibility).

Gradients keep the original kernel's Wirtinger convention:
``∂Q/∂Re(ck) = 2·Re(grad_ck)``, ``∂Q/∂Im(ck) = −2·Im(grad_ck)`` and for
real m0/g0 ``dQ/dx = 2·Re(∂Q/∂z · ∂z/∂x)``.
"""

import numpy as np

from .numpy_kernel import NumpyKernel


def _require_3d_angle(angle):
    """The kernels index ``angle`` along axis -2 (the topology axis); a 2-D
    ``(n_events, n_topo*n_angles)`` array would be indexed along the EVENT
    axis and silently broadcast wrongly.  Fail loudly instead."""
    angle = np.asarray(angle)
    if angle.ndim != 3:
        raise ValueError(
            "numpy_pwa: data['angle'] must be 3-D (n_events, n_topo, "
            f"n_angles), matching the preprocessor output; got shape "
            f"{angle.shape}.  A 2-D (n_events, n_topo*n_angles) array is "
            "indexed along the event axis and silently broadcasts wrongly.")
    return angle


class NumpyPWAKernel(NumpyKernel):
    """PWA kernel: BW/FF are per (block, wave) and broadcast over projections.

    Owns the PWA forward/backward; NO ``tile_wave_orders`` — ``bw_order`` /
    ``fl_order`` are the per-wave arrays and the projection count is just
    ``matrix_angle.shape[1] // n_wave``.  The TD ``NumpyKernel._compute`` is
    untouched (it is a different kernel).
    """

    def __init__(self, config):
        if config.get("_wave_orders_tiled"):
            raise ValueError(
                "numpy_pwa: the per-wave kernel takes the RAW (per-wave) "
                "config; this one was already tiled by "
                "wave_order.tile_wave_orders — pass the builder's config, "
                "not a backend's tiled copy")
        super().__init__(config, tile=False)
        self.n_wave_base = int(config["n_wave"])
        self.n_proj = self.matrix_angle.shape[1] // self.n_wave_base

    def compute(self, params, data, norm=None, return_p=True):
        P = self.n_proj
        N = self.n_wave_base
        ck = np.asarray(params["ck"], dtype=complex)
        if len(ck) != N:
            raise ValueError(f"numpy_pwa: ck len {len(ck)} != n_wave {N}")
        m0 = np.asarray(params["m0"])
        g0 = np.asarray(params["g0"])
        mass = data["mass"]
        ne = mass.shape[0]
        _require_3d_angle(data["angle"])

        g0_all = np.take(g0, self.g0_index)
        g0_m = np.take(mass, self.g0_mass_index, axis=-1)
        g_interp = self.interp_catmull_rom(self.gamma_table, self.g0_index,
                                           g0_m, self.gamma_min, self.gamma_delta)
        g_bw = (g0_all * g_interp) @ self.matrix_gamma
        m0_all = np.take(m0, self.m0_index)
        m0_m = np.take(mass, self.mass_index, axis=-1)
        bw_dom = m0_all ** 2 - m0_m ** 2 - 1j * m0_all * g_bw
        bw_dom_all = np.take(bw_dom, self.bw_order, axis=-1)
        bw_p = np.prod(bw_dom_all.reshape(ne, N, self.n_res), axis=-1)   # (ne,N)

        fl_q = np.take(data["q"], self.fl_q_index, axis=-1)
        fl = self.interp_catmull_rom(self.fl_table, self.fl_type, fl_q,
                                      self.fl_min, self.fl_delta)
        fl_all = np.take(fl, self.fl_order, axis=-1)
        fl_p = np.prod(fl_all.reshape(ne, N, self.n_decay), axis=-1)     # (ne,N)

        ang = np.take(data["angle"], self.angle_index, axis=-2)
        ka = np.prod(np.cos(ang * self.angle_k + self.angle_b), axis=-1)
        fa3 = (ka @ self.matrix_angle).reshape(ne, P, N)                 # (ne,P,N)
        common = (fa3 * fl_p[:, None, :]) / bw_p[:, None, :]             # (ne,P,N)
        A = (common.reshape(ne * P, N) @ ck).reshape(ne, P)
        P_e = np.sum(A.real ** 2 + A.imag ** 2, axis=-1)

        weight = data.get("weight", np.ones(ne))
        bkg = data.get("bkg", 1.0)
        if norm is None:
            Q = float(np.sum(weight * P_e))
            dQ_dP = weight
        else:
            Q = float(-np.sum(weight * np.log(P_e / norm + bkg)))
            dQ_dP = -weight / (P_e + bkg * norm)

        dQ_dA = dQ_dP[:, None] * np.conj(A)                              # (ne,P)
        S_ek = np.einsum("ep,epk->ek", dQ_dA, common)                    # (ne,N)
        grad_ck = S_ek.sum(axis=0)
        V = -ck[None, :] * S_ek                                         # (ne,N)
        boN = self.bw_order.reshape(N, self.n_res)
        bw_dom_t = np.take(bw_dom, boN, axis=-1)                         # (ne,N,n_res)
        dQ_dbw_dom = ((V[:, :, None] / bw_dom_t).reshape(ne, N * self.n_res)
                      @ self._bw_scatter[:N * self.n_res])
        dbw_dom_dm0 = 2 * m0_all - 1j * g_bw
        grad_m0 = np.sum(2 * np.real(dQ_dbw_dom * dbw_dom_dm0),
                         axis=0) @ self._m0_scatter
        dQ_dg_bw = dQ_dbw_dom * (-1j * m0_all)
        dQ_dg = dQ_dg_bw @ self.matrix_gamma.T
        grad_g0 = np.sum(2 * np.real(dQ_dg * g_interp), axis=0) @ self._g0_scatter

        if norm is not None:
            b = bkg if not np.isscalar(bkg) else np.full(ne, float(bkg))
            self._last_dnorm = float(np.sum(
                weight * P_e / (norm * (P_e + b * norm))))
        else:
            self._last_dnorm = None
        return Q, {"ck": grad_ck, "m0": grad_m0, "g0": grad_g0}, \
            (P_e if return_p else None)


class NumpyPWA:
    """PWA (projection-sum, shared-ck) variant of the original NumPy kernel.

    API mirrors ``NumpyKernel``/``cuda_v4_pwa.CUDAKernelV4PWA``:

    * ``load_data(data) -> handle``  (CPU: no cache, data stored as handle)
    * ``compute(params, handle, norm=None, return_p=True)
        -> (Q, grads, P)``
      with ``params = {"ck", "m0", "g0"}`` (ck length N = n_wave/n_proj_eff)
      and ``grads = {"ck", "m0", "g0"}``.
    """

    def __init__(self, config, cp_block=False):
        self.config = config
        self.cp_block = bool(cp_block)
        self._nk = NumpyPWAKernel(config)
        self._kernel = self._nk
        self.n_wave_base = self._nk.n_wave_base
        self.n_proj = self._nk.n_proj
        self.n_wave = self._nk.matrix_angle.shape[1]
        self.n_proj_base = int(config.get("n_proj", 1) or 1)

    # -- data -------------------------------------------------------------
    def load_data(self, data):
        """No one-time cache on the CPU path — store data as the handle."""
        return {"data": data}

    def free(self):
        pass

    def __del__(self):
        self.free()

    # -- forward + gradients ----------------------------------------------
    def compute(self, params, data_handle, norm=None, return_p=True):
        # thin wrapper: the PWA kernel owns the forward+backward.
        out = self._nk.compute(params, data_handle["data"], norm, return_p)
        self._last_dnorm = self._nk._last_dnorm
        return out


class NumpyPolarisedPWA(NumpyPWA):
    """numpy_pwa + a fitted spin-density matrix (the polarised model).

    Params add a real ``scalar`` vector (the polarisation coefficients,
    see :mod:`tabpwa.spin_density`); the intensity is

        P(e) = sum_{j,j'} rho[j,j'] * A_j(e) * conj(A_j'(e))

    with ``rho = I + sum_l p_l * G_l`` (see
    :func:`tabpwa.spin_density.rho_matrix`).  With all-zero ``scalar``
    params this is exactly the plain projection sum
    (``sum_j |A_j(e)|^2``).

    Gradients: ``dQ/dA`` follows the rho contraction
    (``dQ_dP * conj(A) @ rho.T``), and ``grads["scalar"]`` carries the
    finished per-parameter gradients: the raw ``dQ/drho`` (``sum_e
    dQ/dP * A_j * conj(A_l)``) contracted with the generators ``G_l``.
    """

    def __init__(self, config, cp_block=False):
        self.config = config
        self.cp_block = bool(cp_block)
        # The polarised compute below is the legacy per-column form; use the
        # flat (tiled) kernel as its data holder (the per-wave PWA kernel is
        # used by the plain NumpyPWA).
        self._nk = NumpyKernel(config)
        self._kernel = self._nk
        self.n_wave = self._nk.n_wave
        self.n_proj_base = int(config.get("n_proj", 1) or 1)
        self.n_proj = self.n_wave // int(config.get("n_wave", self.n_wave))
        self.n_wave_base = self.n_wave // self.n_proj

    def compute(self, params, data_handle, norm=None, return_p=True):
        from tabpwa.spin_density import generators, rho_matrix

        k = self._nk
        n_wave = self.n_wave
        P = self.n_proj
        N = self.n_wave_base

        ck = np.asarray(params["ck"], dtype=complex)
        if len(ck) != N:
            raise ValueError(
                f"numpy_polarised: ck length {len(ck)} != n_wave = {N}")
        m0 = np.asarray(params["m0"])
        g0 = np.asarray(params["g0"])
        spin = np.asarray(params["scalar"], dtype=float)
        rho = rho_matrix(spin, P)

        data = data_handle["data"]
        mass = data["mass"]
        ne = mass.shape[0]
        _require_3d_angle(data["angle"])

        # ── forward amplitude chain (identical to the original kernel) ────
        g0_all = np.take(g0, k.g0_index)
        g0_m = np.take(mass, k.g0_mass_index, axis=-1)
        g_interp = k.interp_catmull_rom(
            k.gamma_table, k.g0_index, g0_m, k.gamma_min, k.gamma_delta)
        g_bw = (g0_all * g_interp) @ k.matrix_gamma

        m0_all = np.take(m0, k.m0_index)
        m0_m = np.take(mass, k.mass_index, axis=-1)
        bw_dom = m0_all ** 2 - m0_m ** 2 - 1j * m0_all * g_bw
        bw_dom_all = np.take(bw_dom, k.bw_order, axis=-1)
        bw_dom_r = bw_dom_all.reshape(ne, n_wave, k.n_res)
        bw_p = np.prod(bw_dom_r, axis=-1)

        fl_q = np.take(data["q"], k.fl_q_index, axis=-1)
        fl = k.interp_catmull_rom(k.fl_table, k.fl_type, fl_q,
                                  k.fl_min, k.fl_delta)
        fl_all = np.take(fl, k.fl_order, axis=-1)
        fl_p = np.prod(fl_all.reshape(ne, n_wave, k.n_decay), axis=-1)

        ang = np.take(data["angle"], k.angle_index, axis=-2)
        ka = np.prod(np.cos(ang * k.angle_k + k.angle_b), axis=-1)
        fa = ka @ k.matrix_angle

        one_over_bw = 1.0 / bw_p
        common = one_over_bw * (fa * fl_p)               # (ne, n_wave) p-major

        cm = common.reshape(ne, P, N)
        # A_p = Σ_k ck_k·cm[e,p,k]: stacked BLAS gemv over (ne·P, N) rows is
        # ~10x faster than materialising ck per entry (numpy: (ne,P,N)@ck
        # loops per event, this does one contiguous matvec).
        A = (cm.reshape(ne * P, N) @ ck).reshape(ne, P)  # (ne, P) = A_p

        # ── spin-density contraction ─────────────────────────────────────
        # P(e) = sum_{j,j'} rho[j,j'] * A_j * conj(A_j')  (Hermitian => real)
        P_e = np.real(np.einsum("jl,ejl->e", rho,
                                A[..., None] * np.conj(A)[..., None, :]))

        weight = data.get("weight", np.ones(ne))
        bkg = data.get("bkg", 1.0)
        if norm is None:
            Q = float(np.sum(weight * P_e))
            dQ_dP = weight
        else:
            Q = float(-np.sum(weight * np.log(P_e / norm + bkg)))
            dQ_dP = -weight / (P_e + bkg * norm)

        # ── back-prop ─────────────────────────────────────────────────────
        # ∂Q/∂A_p = dQ/dP · sum_{j'} rho[p,j'] * conj(A_j')
        dQ_dA = dQ_dP[:, None] * (np.conj(A) @ rho.T)    # (ne, P)

        # ∂Q/∂ck_k = Σ_p dQ_dA_p·a_{p,k}(e) — project P away up front
        # (the BW propagators (and fl_q/mass) are identical across
        # projections (p-major duplication), so only the angular part
        # differs and every m0/g0 gradient contribution is linear in this
        # p-reduced sum).
        S_ek = np.einsum("ep,epk->ek", dQ_dA, cm)       # (ne, N)
        grad_ck = S_ek.sum(axis=0)

        # BW chain gradient, reduced to the N base waves:
        #   dQ/dbw_dom[e,bw] = Σ_{k,r→bw} −ck_k·S[e,k] / bw_dom[e,bw]
        V = -ck[None, :] * S_ek                          # (ne, N)
        boN = k.bw_order.reshape(n_wave, k.n_res)[:N]
        bw_dom_t = np.take(bw_dom, boN, axis=-1)         # (ne, N, n_res)
        dQ_dbw_dom = ((V[:, :, None] / bw_dom_t)
                      .reshape(ne, N * k.n_res)
                      @ k._bw_scatter[:N * k.n_res])     # (ne, n_unique_bw)

        dbw_dom_dm0 = 2 * m0_all - 1j * g_bw
        grad_m0 = np.sum(2 * np.real(dQ_dbw_dom * dbw_dom_dm0),
                         axis=0) @ k._m0_scatter

        dQ_dg_bw = dQ_dbw_dom * (-1j * m0_all)
        dQ_dg = dQ_dg_bw @ k.matrix_gamma.T
        grad_g0 = np.sum(2 * np.real(dQ_dg * g_interp),
                         axis=0) @ k._g0_scatter

        if norm is not None:
            b = bkg if not np.isscalar(bkg) else np.full(ne, float(bkg))
            self._last_dnorm = float(np.sum(
                weight * P_e / (norm * (P_e + b * norm))))
        else:
            self._last_dnorm = None

        # spin-density parameter gradients: dQ/drho[j,l] = sum_e dQ/dP *
        # A_j * conj(A_l)  (the intensity is linear in rho), contracted
        # with the generators G_l:  rho = I + sum_l p_l*G_l
        # =>  dQ/dp_l = Re sum_{j,l'} G_l[j,l'] * dQ/drho[j,l']
        grads = {"ck": grad_ck, "m0": grad_m0, "g0": grad_g0}
        drho = np.einsum("e,ejl->jl", dQ_dP,
                         A[:, :, None] * np.conj(A)[..., None, :])
        grads["scalar"] = np.array(
            [float(np.real(np.sum(g * drho))) for g in generators(P)])
        return Q, grads, (P_e if return_p else None)
