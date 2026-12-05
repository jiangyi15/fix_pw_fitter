"""Identical-particle / CP block expansion for tree event data."""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

CONFIG = os.path.join(ROOT, "tests", "config_pwa.yml")


def _cfg(ident=None, cp=None):
    from tabpwa.config_loader import Config, load_config

    dic = load_config(CONFIG)
    dic["data"] = dict(dic.get("data") or {})
    if ident:
        dic["data"]["identical_particles"] = ident
    if cp:
        dic["data"]["cp_particles"] = cp
    return Config(dic)


def _mom(n, seed=3):
    """Physical pion/eta 4-momenta (E from mass), like test_loader_utils."""
    rs = np.random.RandomState(seed)
    p3 = rs.uniform(-0.4, 0.4, size=(n, 3, 3))
    m = {"pip": 0.13957, "pim": 0.13957, "eta": 0.54786}
    out = np.empty((n, 3, 4))
    for j, nm in enumerate(["pip", "pim", "eta"]):
        E = np.sqrt(m[nm] ** 2 + (p3[:, j] ** 2).sum(-1))
        out[:, j] = np.concatenate([E[:, None], p3[:, j]], axis=-1)
    return out


def _byt(tree):
    return {tree.topo_index[ch.topo_id()]: ch for _, ch in tree.partial_waves()}


def test_block_orders_counts():
    from tabpwa.pwa_build import block_orders

    f = ["pip", "pim", "eta"]
    assert block_orders(f, {}) == [((0, 1, 2), False)]

    b = block_orders(f, {"identical_particles": [["pip", "pim"]]})
    assert len(b) == 2 and all(not is_cp for _, is_cp in b)

    b = block_orders(f, {"cp_particles": [["pip", "pim"]]})
    assert len(b) == 2 and sorted(is_cp for _, is_cp in b) == [False, True]

    b = block_orders(f, {"identical_particles": [["pip", "pim"]],
                         "cp_particles": [["pip", "pim"]]})
    assert len(b) == 4 and sum(is_cp for _, is_cp in b) == 2


def test_build_tree_event_data_single_block_is_unchanged():
    from tabpwa.pwa_build import build_tree_event_data, pwa_event_data_tree

    cfg = _cfg()
    tree = cfg.decay_tree
    byt = _byt(tree)
    mom = _mom(5, 0)
    a = build_tree_event_data(tree, None, byt, mom)
    b = pwa_event_data_tree(tree, None, byt, mom)
    for k in ("mass", "q", "angle"):
        assert np.allclose(a[k], b[k])


def test_build_tree_event_data_blocks_shapes_and_composition():
    from tabpwa.pwa_build import (block_orders, build_tree_event_data,
                                  pwa_event_data_tree)

    cfg = _cfg(ident=[["pip", "pim"]], cp=[["pip", "pim"]])
    tree = cfg.decay_tree
    byt = _byt(tree)
    mom = _mom(5, 1)
    blocks = block_orders(tree.finals, cfg.dic["data"])
    assert len(blocks) == 4

    d = build_tree_event_data(tree, None, byt, mom, blocks=blocks)
    n_topo, n_res, n_decay, n_base = tree.n_topo, tree.n_res, tree.n_decay, 4
    assert d["mass"].shape == (5, 4 * n_topo * n_res)
    assert d["q"].shape == (5, 4 * n_topo * n_decay)
    assert d["angle"].shape == (5, 4 * n_topo, n_base)

    # each block equals a direct per-block tree walk on its momentum order
    for b, (order, _) in enumerate(blocks):
        direct = pwa_event_data_tree(tree, None, byt, mom[:, list(order)])
        sl = slice(b * n_topo, (b + 1) * n_topo)
        assert np.allclose(d["mass"][:, b * n_topo * n_res:(b + 1) * n_topo * n_res],
                           direct["mass"])


def test_cp_block_reverses_three_momentum():
    from tabpwa.pwa_build import (block_orders, build_tree_event_data,
                                  pwa_event_data_tree)

    cfg = _cfg(cp=[["pip", "pim"]])
    tree = cfg.decay_tree
    byt = _byt(tree)
    mom = _mom(5, 2)
    blocks = block_orders(tree.finals, cfg.dic["data"])
    d = build_tree_event_data(tree, None, byt, mom, blocks=blocks)

    from tabpwa.pwa_build import _boost_to_cm

    cp_b = [i for i, (_, is_cp) in enumerate(blocks) if is_cp][0]
    order = list(blocks[cp_b][0])
    mom_cm = _boost_to_cm(mom)
    mom_cp = mom_cm[:, order].copy()
    mom_cp[:, :, 1:] *= -1.0                       # CP: reverse 3-momentum (CM)
    direct = pwa_event_data_tree(tree, None, byt, mom_cp, cm_boost=False)
    lo, hi = cp_b * tree.n_topo, (cp_b + 1) * tree.n_topo
    assert np.allclose(d["angle"][:, lo:hi, :], direct["angle"])
    nres, ndec = tree.n_res, tree.n_decay
    assert np.allclose(d["mass"][:, cp_b * tree.n_topo * nres:(cp_b + 1) * tree.n_topo * nres],
                       direct["mass"])


def _cp_fixture(cp, spinful_final):
    """In-memory CP fixture: ``B -> rho X, rho -> pip pim`` (X gamma or eta)."""
    part = {
        "$top": "B", "B": {"J": 1, "P": -1, "mass": 5.279},
        "rho": {"J": 1, "P": -1, "mass": 0.77, "width": 0.15,
                "model": "BWR"},
        "pip": {"J": 0, "P": -1, "mass": 0.1396},
        "pim": {"J": 0, "P": -1, "mass": 0.1396},
    }
    if spinful_final:
        part["gamma"] = {"J": 1, "P": -1, "mass": 0.0, "spins": [-1, 1]}
        part["$finals"] = ["pip", "pim", "gamma"]
        decay = {"B": [["rho", "gamma", {"p_break": True}]],
                 "rho": ["pip", "pim", {"p_break": True}]}
        order = ["pip", "pim", "gamma"]
    else:
        part["eta"] = {"J": 0, "P": 1, "mass": 0.548}
        part["$finals"] = ["pip", "pim", "eta"]
        decay = {"B": [["rho", "eta", {"p_break": True}]],
                 "rho": ["pip", "pim", {"p_break": True}]}
        order = ["pip", "pim", "eta"]
    data = {"dat_order": order}
    if cp:
        data["cp_particles"] = [["pip", "pim"]]
    return {"amp_model": "pwa", "data": data, "decay": decay,
            "particle": part}


def _block_cols(M, b, n_blocks, n_proj, n_wave):
    """Row/column slice of row-block *b* in the ``[p][b][w]`` layout.

    Rows stay block-major; columns are projection-major with the block axis
    next (the flat kernel dots a projection's whole ``C·W`` columns with the
    block-major ck), so block *b*'s ``(P, W)`` columns are gathered per
    projection.
    """
    nr = M.shape[0] // n_blocks
    idx = [p * (n_blocks * n_wave) + b * n_wave + w
           for p in range(n_proj) for w in range(n_wave)]
    return M[b * nr:(b + 1) * nr][:, idx]


def _ka(fit, mom):
    k = fit.kernel_config
    d = fit.preprocessor({"momenta": mom})
    ang = np.take(d["angle"], k["angle_index"], axis=-2)
    return np.prod(np.cos(ang * k["angle_k"] + k["angle_b"]), axis=-1)


def test_cp_block_relabels_leaf_projection():
    """CP block == base ``matrix_angle`` with every LEAF helicity negated.

    Non-tautological: with only the CP block active (``ck = [0, g]``) its
    per-projection amplitude equals the BASE block's with the CP-sign
    couplings ``s_CP*g`` (``s_CP = (-1)^(L+1)``), and the CP block differs from
    the base, so the relabel is really applied.  The top helicity is NOT
    flipped (it is an external index; flipping it breaks the identity).
    """
    from tabpwa import Fitter

    f_cp = Fitter(_cp_fixture(True, spinful_final=True),
                  backend="numpy_pwa", autoload=False)
    f0 = Fitter(_cp_fixture(False, spinful_final=True),
                backend="numpy_pwa", autoload=False)
    base = f0.model.build_single_index()
    Nw, Pp = base["n_wave_base"], base["n_proj_base"]
    Mb = base["matrix_angle"]
    M = f_cp.kernel_config["matrix_angle"]
    C = int(f_cp.kernel_config["n_blocks"])

    assert f_cp.model._cp_leaf_projection_perm() == [1, 0, 3, 2, 5, 4]
    # independent recompute of the leaf relabel from the state list
    st = f_cp.model._helicity_external_states()
    idx = {s: i for i, s in enumerate(st)}
    sig = [idx[(lt, tuple(-x for x in leaf))] for (lt, leaf) in st]
    perm = np.array([sig[p] * Nw + k for p in range(Pp) for k in range(Nw)])

    Mcp = _block_cols(M, 1, C, Pp, Nw)
    Mbase = _block_cols(M, 0, C, Pp, Nw)
    assert np.allclose(Mcp, Mb[:, perm])   # CP block
    assert np.allclose(Mbase, Mb)          # base untouched
    assert not np.allclose(Mcp, Mb)        # relabel applied

    L = [int(l) for l, _ in
         f0.model.decay_tree.full.chains[0].decays[0].get_ls_list()]
    s_cp = np.array([(-1) ** (l + 1) for l in L], complex)
    assert len(s_cp) == Nw
    rng = np.random.default_rng(4)
    g = rng.normal(size=Nw) + 1j * rng.normal(size=Nw)
    mom = np.asarray(f0.generate_phsp(40, seed=1, momenta=True))
    cp_mom = mom[:, [1, 0, 2]].copy()
    cp_mom[:, :, 1:] *= -1.0
    A_cp = ((_ka(f0, cp_mom) @ Mcp)
            .reshape(len(mom), Pp, Nw).reshape(-1, Nw) @ g
            ).reshape(len(mom), Pp)
    A_b = ((_ka(f0, mom) @ Mb)
           .reshape(len(mom), Pp, Nw).reshape(-1, Nw) @ (s_cp * g)
           ).reshape(len(mom), Pp)
    assert np.allclose(A_cp, A_b)

    # `s_CP` is a PER-WAVE phase, not a constant: this fixture mixes odd and
    # even L, so a uniform sign would be wrong.  Wave by wave the CP block is
    # `s_CP[w]` times the base block (a wrong sign would be 2*scale off).
    assert set(np.sign(s_cp.real).astype(int)) == {-1, 1}
    Ac = (_ka(f0, cp_mom) @ Mcp).reshape(len(mom), Pp, Nw)
    Ab = (_ka(f0, mom) @ Mb).reshape(len(mom), Pp, Nw)
    for w in range(Nw):
        scale = np.max(np.abs(Ab[:, :, w]))
        assert np.allclose(Ac[:, :, w], s_cp[w] * Ab[:, :, w],
                           rtol=0.0, atol=1e-4 * scale), f"wave {w}"


def test_cp_block_is_identity_for_spinless_finals():
    """With spin-0 finals the leaf tuple is all-zero, so sigma is the identity."""
    from tabpwa import Fitter

    f_cp = Fitter(_cp_fixture(True, spinful_final=False),
                  backend="numpy_pwa", autoload=False)
    f0 = Fitter(_cp_fixture(False, spinful_final=False),
                backend="numpy_pwa", autoload=False)
    base = f0.model.build_single_index()
    Pp = base["n_proj_base"]
    Nw = base["n_wave_base"]
    Mb = base["matrix_angle"]
    M = f_cp.kernel_config["matrix_angle"]
    C = int(f_cp.kernel_config["n_blocks"])
    assert f_cp.model._cp_leaf_projection_perm() == list(range(Pp))
    assert np.allclose(_block_cols(M, 1, C, Pp, Nw), Mb)
    assert np.allclose(_block_cols(M, 0, C, Pp, Nw), Mb)


def test_matrix_angle_without_cp_is_the_base_block():
    from tabpwa import Fitter

    f0 = Fitter(_cp_fixture(False, spinful_final=True),
                backend="numpy_pwa", autoload=False)
    base = f0.model.build_single_index()
    assert np.array_equal(f0.kernel_config["matrix_angle"],
                          base["matrix_angle"])


def test_cp_block_massive_final_uses_rotation_reference():
    """A massive spinful final gives a fixed CP map under alignment.

    Regression for the aligned reference: the massive rest-frame boost
    ``inv(r)·Bp·r`` is not parity-covariant, so the CP leaf relabel broke
    (residual ~0.9).  The rotation-only reference restores a fixed map to the
    numerical floor (~1e-8).  Spinful finals always take the aligned path.
    """
    from tabpwa import Fitter

    def cfg(cp):
        part = {
            "$top": "B", "B": {"J": 1, "P": -1, "mass": 5.279},
            "R": {"J": 1, "P": -1, "mass": 1.0, "width": 0.15,
                  "model": "BWR"},
            "X": {"J": 1, "P": -1, "mass": 1.0, "spins": [-1, 0, 1]},
            "pip": {"J": 0, "P": -1, "mass": 0.1396},
            "pim": {"J": 0, "P": -1, "mass": 0.1396},
        }
        data = {"dat_order": ["pip", "pim", "X"]}
        if cp:
            data["cp_particles"] = [["pip", "pim"]]
        return {
            "amp_model": "pwa", "data": data,
            "decay": {"B": [["R", "X", {"p_break": True}]],
                      "R": ["pip", "pim", {"p_break": True}]},
            "particle": {**part, "$finals": ["pip", "pim", "X"]},
        }

    f_cp = Fitter(cfg(True), backend="numpy_pwa", autoload=False)
    f0 = Fitter(cfg(False), backend="numpy_pwa", autoload=False)
    base = f0.model.build_single_index()
    Nw, Pp = base["n_wave_base"], base["n_proj_base"]
    Mb = base["matrix_angle"]
    M = f_cp.kernel_config["matrix_angle"]
    C = int(f_cp.kernel_config["n_blocks"])
    st = f_cp.model._helicity_external_states()
    idx = {s: i for i, s in enumerate(st)}
    sig = [idx[(lt, tuple(-x for x in leaf))] for (lt, leaf) in st]
    perm = np.array([sig[p] * Nw + k for p in range(Pp) for k in range(Nw)])
    Mcp = _block_cols(M, 1, C, Pp, Nw)
    assert np.allclose(Mcp, Mb[:, perm])

    mom = np.asarray(f0.generate_phsp(60, seed=1, momenta=True))
    cp_mom = mom[:, [1, 0, 2]].copy()
    cp_mom[:, :, 1:] *= -1.0
    Fp = (_ka(f0, mom) @ Mb).reshape(-1, Nw)
    Fcp = (_ka(f0, cp_mom) @ Mcp).reshape(-1, Nw)
    R, _, _, _ = np.linalg.lstsq(Fp, Fcp, rcond=None)
    res = np.linalg.norm(Fp @ R - Fcp) / np.linalg.norm(Fcp)
    assert res < 1e-6        # ~0.94 with inv(r)·Bp·r, ~1e-8 with r


def test_multiblock_per_wave_config_matches_flat_gram():
    """blocks > 1 AND n_proj > 1: the per-wave ``NumpyPWA`` equals the flat
    Gram reference.

    Guards the ``[p][b][w]`` column order shared by ``matrix_angle`` and the
    tiled ``bw_order``/``fl_order``: the flat kernel reshapes
    ``(ne, n_proj, n_wave)`` and dots each projection's ``n_wave = C·W``
    columns with the block-major ``ck``.  A ``[b][p][w]`` layout scrambles
    those groups (a silent ~9 % intensity error), and only this
    blocks-and-projections combination exposes it.
    """
    import pytest

    from tabpwa import Fitter
    from tabpwa.integrated_pwa import IntegratedPWA
    from tabpwa.numpy_pwa import NumpyPWA
    from tabpwa.wave_order import tile_wave_orders

    f = Fitter(_cp_fixture(True, spinful_final=False), backend="numpy_pwa",
               autoload=False)
    kc = f.kernel_config
    C = int(kc["n_blocks"])
    P = int(kc["n_proj"])
    n_wave = int(kc["n_wave"])
    assert C == 2 and P > 1
    assert kc["matrix_angle"].shape[1] == P * n_wave

    # INDEPENDENT layout gate (neither consumer is used): the config columns
    # must be the block-diagonal base interleaved [b][p][w] -> [p][b][w].
    base = f.model.build_single_index()
    Mb = np.asarray(base["matrix_angle"])
    W = int(base["n_wave_base"])
    assert W * C == n_wave and Mb.shape[1] == P * W
    nr, nc = Mb.shape
    M_bpw = np.zeros((C * nr, C * nc), dtype=complex)
    for b in range(C):
        M_bpw[b * nr:(b + 1) * nr, b * nc:(b + 1) * nc] = Mb
    cols = [b * P * W + p * W + w
            for p in range(P) for b in range(C) for w in range(W)]
    assert np.array_equal(kc["matrix_angle"], M_bpw[:, cols])

    # and each tiled column pairs with its own (block, wave) BW row
    tiled = tile_wave_orders(kc)
    pw = np.asarray(kc["bw_order"])
    for p in range(P):
        for b in range(C):
            for w in range(W):
                j = p * (C * W) + b * W + w
                assert tiled["bw_order"][j] == pw[b * W + w]

    rs = np.random.RandomState(0)
    ne = 200
    n_at = int(np.max(kc["angle_index"])) + 1
    nac = int(np.asarray(kc["angle_k"]).shape[-1])
    n_mass = int(np.max(kc["mass_index"])) + 1
    n_q = int(np.max(kc["fl_q_index"])) + 1
    gmin = float(kc["gamma_min"])
    gspan = (float(kc["gamma_delta"])
             * np.asarray(kc["gamma_table"]).shape[-1])
    data = {
        "mass": (gmin + 0.05) + (0.9 * gspan - 0.1) * rs.rand(ne, n_mass),
        "q": np.abs(rs.randn(ne, n_q)) + 0.3,
        "angle": rs.uniform(-np.pi, np.pi, (ne, n_at, nac)),
        "weight": np.ones(ne),
        "bkg": np.ones(ne),
    }
    rng = np.random.RandomState(2)
    ck = rng.normal(size=n_wave) + 1j * rng.normal(size=n_wave)
    m0 = rng.uniform(0.7, 1.5, int(np.max(kc["m0_index"])) + 1)
    g0 = rng.uniform(0.05, 0.5, int(np.max(kc["g0_index"])) + 1)
    params = {"ck": ck, "m0": m0, "g0": g0}

    npw = NumpyPWA(kc)
    _Q, grads, P = npw.compute(params, npw.load_data(data))
    ip = IntegratedPWA(kc)
    D = ip.gram(data, m0, g0)
    assert ip.norm(ck, D) == pytest.approx(float(np.asarray(P).sum()),
                                           rel=1e-10)

    # backward: dQ/dRe(ck_k) = 2 Re(grad_ck) — probes the block-reduced
    # BW/FL chain that the forward comparison above does not exercise
    eps = 1e-6
    for k in (0, 1, n_wave - 1):
        cp = ck.copy()
        cp[k] += eps
        qp = npw.compute({"ck": cp, "m0": m0, "g0": g0},
                         npw.load_data(data))[0]
        cm = ck.copy()
        cm[k] -= eps
        qm = npw.compute({"ck": cm, "m0": m0, "g0": g0},
                         npw.load_data(data))[0]
        assert (qp - qm) / (2 * eps) == pytest.approx(
            2 * np.asarray(grads["ck"]).real[k], rel=1e-6)


def _ppbar_fixture(cp=True):
    """CP pair: ``B -> R eta, R -> p pbar`` (p/pbar are a cp_particles pair)."""
    part = {
        "$top": "B", "$finals": ["p", "pbar", "eta"],
        "B": {"J": 1, "P": -1, "mass": 5.279},
        "R": {"J": 1, "P": -1, "mass": 2.2, "width": 0.1, "model": "BWR"},
        "p": {"J": 0.5, "P": 1, "mass": 0.938, "spins": [-0.5, 0.5]},
        "pbar": {"J": 0.5, "P": -1, "mass": 0.938,
                 "spins": [-0.5, 0.5]},
        "eta": {"J": 0, "P": 1, "mass": 0.548},
    }
    data = {"dat_order": ["p", "pbar", "eta"]}
    if cp:
        data["cp_particles"] = [["p", "pbar"]]
    return {"amp_model": "pwa", "data": data,
            "decay": {"B": [["R", "eta"]], "R": ["p", "pbar"]},
            "particle": part}


def test_cp_pair_exchanges_and_negates():
    """A ``cp_particles`` PAIR relabels ``lambda_i -> -lambda_{CP(i)}``.

    The momentum columns are swapped (``block_column_orders``), so the
    helicity slots must be swapped too: negating in place (the self-
    conjugate map) leaves a ~0.9 residual on a p/pbar pair.  The fill also
    derives the CP block's alignment columns from the base block's SU(2)
    image, so the coherent block sum is exact for the CP-conserving choice
    `g_lsbar = s_CP*g_ls`, with the PER-WAVE `s_CP = (-1)^(L+1)`; it is `-1`
    for every wave here only because every L is even.
    """
    from tabpwa import Fitter

    f_cp = Fitter(_ppbar_fixture(True), backend="numpy_pwa", autoload=False)
    f0 = Fitter(_ppbar_fixture(False), backend="numpy_pwa", autoload=False)
    base = f0.model.build_single_index()
    W = int(base["n_wave_base"])
    P = int(base["n_proj_base"])
    Mb = np.asarray(base["matrix_angle"])
    kc = f_cp.kernel_config
    C = int(kc["n_blocks"])

    st = f_cp.model._helicity_external_states()
    idx = {s: i for i, s in enumerate(st)}
    n = len(st[0][1])                               # finals in the leaf tuple
    partner = [1, 0] + list(range(2, n))            # p <-> pbar
    exneg = np.array([idx[(lt, tuple(-leaf[partner[i]] for i in range(n)))]
                      for (lt, leaf) in st])
    assert np.array_equal(exneg[exneg], np.arange(P))       # involution
    assert np.array_equal(np.array(f_cp.model._cp_leaf_projection_perm()),
                          exneg)

    Mcp = _block_cols(kc["matrix_angle"], 1, C, P, W)
    perm = np.array([exneg[p] * W + k for p in range(P) for k in range(W)])
    assert np.allclose(Mcp, Mb[:, perm])

    mom = np.asarray(f0.generate_phsp(120, seed=3, momenta=True))
    cp_mom = mom[:, [1, 0, 2]].copy()
    cp_mom[:, :, 1:] *= -1.0
    rng = np.random.default_rng(7)
    g = rng.normal(size=W) + 1j * rng.normal(size=W)
    Ab = ((_ka(f0, mom) @ Mb).reshape(-1, P, W) @ g)
    Ax = ((_ka(f0, cp_mom) @ Mcp).reshape(-1, P, W) @ g)
    assert np.allclose(np.abs(Ax) ** 2, np.abs(Ab) ** 2,
                       rtol=1e-10, atol=0.0)

    # end-to-end through the BLOCK-EXPANDED fill (the CP alignment is the
    # SU(2) image of the base block, not a recompute): the CP block alone
    # reproduces the base P, and the coherent CP-conserving choice gives 4x.
    # The choice is `g_lsbar = s_CP*g_ls` with `s_CP = (-1)^(L+1)` PER WAVE.
    # Every (L,S) entry of EVERY vertex is even here (both `B->R eta` and
    # `R->p pbar` are L=0,2), so the whole Cartesian product is even and
    # `s_CP = -1` for every wave — the only reason the single `-g` below
    # works.  A mixed-L channel needs the per-wave sign (see
    # `test_cp_block_relabels_leaf_projection`).
    Ls = [int(l) for ch in f0.model.decay_tree.full.chains
          for d in ch.decays for l, _s in d.get_ls_list()]
    assert Ls and all(l % 2 == 0 for l in Ls)
    from tabpwa.numpy_pwa import NumpyPWA
    from tabpwa.pwa_build import build_tree_event_data, spinful_finals

    tree = f_cp.model.decay_tree
    chains = {int(tree.topo_index[ch.topo_id()]): ch
              for _ls, ch in tree.full.get_partial_waves()}
    full = build_tree_event_data(tree, kc, chains, mom,
                                 spinful_names=spinful_finals(tree))
    rows = f0.preprocessor({"momenta": mom,
                            "weight": np.ones(len(mom)),
                            "bkg": np.ones(len(mom))})
    m0 = np.ones(int(np.max(kc["m0_index"])) + 1)
    g0 = np.ones(int(np.max(kc["g0_index"])) + 1)
    z = np.zeros(W, complex)
    P_cp = NumpyPWA(kc).compute(
        {"ck": np.concatenate([z, g]), "m0": m0, "g0": g0},
        {"data": full})[2]
    P_b = NumpyPWA(f0.kernel_config).compute(
        {"ck": g, "m0": m0, "g0": g0}, {"data": rows})[2]
    assert np.allclose(P_cp, P_b, rtol=1e-10, atol=0.0)
    P_both = NumpyPWA(kc).compute(
        {"ck": np.concatenate([g, -g]), "m0": m0, "g0": g0},
        {"data": full})[2]
    assert np.allclose(P_both, 4.0 * P_b, rtol=1e-10, atol=0.0)


def test_cp_plus_identical_spinful_pair_is_conjugate():
    """A spinful CP PAIR moved by an identical permutation is supported:
    the helicity slots are swapped by the SAME permutation as the momenta
    and negated for the CP momentum, so each CP block is the base's
    conjugate (`[g_i, -g_i] = 4P`, the per-wave `s_CP = -1` of this all-even-L
    fixture) — this exercises the composed alignment `p != id`."""
    from tabpwa import Fitter

    cfg = _ppbar_fixture(True)
    cfg["data"]["identical_particles"] = [["p", "pbar"]]
    f = Fitter(cfg, backend="numpy_pwa", autoload=False)
    kc = f.kernel_config
    nb, nw = int(kc["n_blocks"]), int(kc["n_wave"])
    W = nw // nb
    mom = np.asarray(f.generate_phsp(100, seed=3, momenta=True))
    d = f.preprocessor({"momenta": mom, "weight": np.ones(len(mom)),
                        "bkg": np.ones(len(mom))})
    h = f.backend.load_data(d)
    m0 = np.ones(int(np.max(kc["m0_index"])) + 1)
    g0 = np.ones(int(np.max(kc["g0_index"])) + 1)
    rng = np.random.RandomState(5)
    g = rng.normal(size=W) + 1j * rng.normal(size=W)

    def P(blocks):
        ck = np.zeros(nw, complex)
        for b, val in blocks:
            ck[b * W:(b + 1) * W] = val
        return np.asarray(f.backend.compute(
            {"ck": ck, "m0": m0, "g0": g0}, h)[2])

    for i in range(nb // 2):
        Pb = P([(i, g)])
        Pc = P([(nb // 2 + i, g)])
        assert np.allclose(Pc, Pb, rtol=1e-10, atol=0.0)
        assert np.allclose(P([(i, g), (nb // 2 + i, -g)]), 4.0 * Pb,
                           rtol=1e-10, atol=0.0)

def test_cp_particles_group_must_be_a_pair():
    import pytest

    from tabpwa.decay_tree import symmetry_factors

    with pytest.raises(ValueError, match="must be a PAIR"):
        symmetry_factors({"cp_particles": [["a", "b", "c"]]})


def test_cp_selfconjugate_alignment_through_the_fill():
    """The ``shift = 0`` branch (self-conjugate spinful final) through the
    block-expanded fill: the CP block alone reproduces the base intensity.

    The pair case is covered above; this gates the `conj` alignment for a
    spinful final that is its own CP partner (the photon).
    """
    from tabpwa import Fitter
    from tabpwa.numpy_pwa import NumpyPWA
    from tabpwa.pwa_build import build_tree_event_data, spinful_finals

    f = Fitter(_cp_fixture(True, spinful_final=True), backend="numpy_pwa",
               autoload=False)
    f0 = Fitter(_cp_fixture(False, spinful_final=True), backend="numpy_pwa",
                autoload=False)
    kc = f.kernel_config
    kb = f0.kernel_config
    W = int(kc["n_wave"]) // int(kc["n_blocks"])
    mom = np.asarray(f.generate_phsp(100, seed=2, momenta=True))
    tree = f.model.decay_tree
    chains = {int(tree.topo_index[ch.topo_id()]): ch
              for _ls, ch in tree.full.get_partial_waves()}
    full = build_tree_event_data(tree, kc, chains, mom,
                                 spinful_names=spinful_finals(tree))
    rows = f0.preprocessor({"momenta": mom,
                            "weight": np.ones(len(mom)),
                            "bkg": np.ones(len(mom))})
    m0 = np.ones(int(np.max(kc["m0_index"])) + 1)
    g0 = np.ones(int(np.max(kc["g0_index"])) + 1)
    rng = np.random.default_rng(3)
    g = rng.normal(size=W) + 1j * rng.normal(size=W)
    P_cp = NumpyPWA(kc).compute(
        {"ck": np.concatenate([np.zeros(W, complex), g]), "m0": m0, "g0": g0},
        {"data": full})[2]
    P_b = NumpyPWA(kb).compute({"ck": g, "m0": m0, "g0": g0},
                               {"data": rows})[2]
    # the massless photon's aligned-frame floor is ~1e-8 (not the massive
    # 1e-15); the CP map itself is exact at the intensity level
    assert np.allclose(P_cp, P_b, rtol=1e-6, atol=0.0)


def test_identical_fermion_pair_carries_the_exchange_sign():
    """A spin-1/2 identical pair: block ``p`` has the exchange sign
    ``(-1)^(2s*parity)`` and the base matrix relabelled by ``p^-1``.

    Every shipped identical-particle fixture is spin-0 (sign +1, identity
    map); this is the gate for the half-integer case.
    """
    from tabpwa import Fitter

    cfg = {
        "amp_model": "pwa",
        "data": {"dat_order": ["a", "b", "eta"],
                 "identical_particles": [["a", "b"]]},
        "decay": {"J": [["R", "eta"]], "R": ["a", "b"]},
        "particle": {
            "$top": "J", "$finals": ["a", "b", "eta"],
            "J": {"J": 1, "P": -1, "mass": 5.0},
            "R": {"J": 1, "P": -1, "mass": 2.0, "width": 0.2,
                  "model": "BWR"},
            "a": {"J": 0.5, "P": 1, "mass": 0.5, "spins": [-0.5, 0.5]},
            "b": {"J": 0.5, "P": 1, "mass": 0.5, "spins": [-0.5, 0.5]},
            "eta": {"J": 0, "P": 1, "mass": 0.548}}}
    f = Fitter(cfg, backend="numpy_pwa", autoload=False)
    kc = f.kernel_config
    trans = f.model.decay_tree.block_transformations()
    assert [t[3] for t in trans] == [1, -1]          # identity, swap

    # `sig` is recomputed INDEPENDENTLY from the state list (not from the
    # tree map that built the matrix): a,b are finals 0,1, swap them.
    st = f.model._helicity_external_states()
    idx = {s_: i for i, s_ in enumerate(st)}
    sig_ref = np.array([idx[(lt, (leaf[1], leaf[0], leaf[2]))]
                        for (lt, leaf) in st])
    assert np.array_equal(trans[1][2], sig_ref)

    W = int(kc["n_wave"]) // 2
    P = int(kc["n_proj"])
    M = kc["matrix_angle"]
    sig = sig_ref
    perm = np.array([sig[p] * W + k for p in range(P) for k in range(W)])
    base = _block_cols(M, 0, 2, P, W)
    swapped = _block_cols(M, 1, 2, P, W)
    assert np.allclose(swapped, -base[:, perm])
