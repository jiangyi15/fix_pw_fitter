#!/usr/bin/env python3
"""Tests for the pure-PWA kernel-config builder (pwa_build).

Covers the J/ψ → π⁺π⁻η model (config_pwa.yml): a top spin J=1 with two
spin projections (n_proj=2) sharing one ck, single flavour block
(no identical particles, no CP partner).
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import math

import numpy as np
import pytest

from tabpwa.config_loader import Config
from tabpwa.pwa_build import pwa_event_data_tree, pwa_duplication_factors
from tabpwa.amp_model import build_amplitude_model
from tabpwa.numpy_pwa import NumpyPWA
from tabpwa.helicity_angle import (decay_chain_to_tree, tree_vertices,
                                   amplitude)


@pytest.fixture(scope="module")
def cfg():
    return Config("tests/config_pwa.yml")


@pytest.fixture(scope="module")
def kc(cfg):
    return build_amplitude_model(cfg).build_kernel_config()


@pytest.fixture(scope="module")
def data(kc):
    cfg = Config("tests/config_pwa.yml")
    mom = np.load("data/phsp.npy")[:100]
    byt = {cfg.topo_index[ch.topo_id()]: ch
           for _, ch in cfg.full_decay.get_partial_waves()}
    return pwa_event_data_tree(cfg, kc, byt, mom)


def test_duplication_factors(cfg):
    assert pwa_duplication_factors(cfg)[:2] == (1, 1)


def test_builder_shapes(kc):
    assert kc["n_proj"] == 2                 # top jpsi helicity ±1
    assert kc["n_identical"] == 1 and kc["n_cp"] == 1
    N = kc["matrix_angle"].shape[1] // kc["n_proj"]
    assert len(kc["wave_names"]) == N
    # per-wave row arrays p-major duplicated (kernel contract):
    # entries = n_wave rows, each with n_res BW / n_decay FL entries
    n_wave = kc["matrix_angle"].shape[1]
    assert len(kc["bw_order"]) == n_wave          # n_res == 1 for jpsi
    assert len(kc["fl_order"]) == 2 * n_wave      # n_decay == 2


def test_matrix_matches_engine(kc):
    """p-major matrix_angle columns == numeric helicity amplitude."""
    cfg = Config("tests/config_pwa.yml")
    vars_ = kc["variables"]
    rng = np.random.RandomState(7)
    waves = cfg.full_decay.get_partial_waves()
    N = len(waves)
    worst = 0.0
    for kk, (ls, ch) in enumerate(waves):
        tree = decay_chain_to_tree(ch)
        nv = len(tree_vertices(tree))
        for _ in range(20):
            angdict = {v: (rng.uniform(0, 2 * math.pi),
                           math.acos(rng.uniform(-1, 1))) for v in range(nv)}
            x = [angdict[v][0] if kind == 'phi' else angdict[v][1]
                 for (v, kind) in vars_]
            for p, lam in enumerate(kc["top_states"]):
                col = p * N + kk
                val = 0j
                for b in range(len(kc["angle_index"])):
                    fac = 1.0
                    for j in range(kc["angle_k"].shape[1]):
                        fac *= math.cos(kc["angle_k"][b, j] * x[j]
                                        + kc["angle_b"][b, j])
                    val += fac * kc["matrix_angle"][b, col]
                eng = amplitude(tree, tuple(ls), angdict, lam, (0, 0, 0))
                worst = max(worst, abs(val - eng))
    assert worst < 1e-12


def test_forward_positive_and_gradients(kc, data):
    npw = NumpyPWA(kc)
    n_m0 = int(np.max(kc["m0_index"])) + 1
    n_g0 = int(np.max(kc["g0_index"])) + 1
    rng = np.random.RandomState(0)
    ck = rng.normal(size=npw.n_wave_base) + 1j * rng.normal(size=npw.n_wave_base)
    m0 = rng.uniform(0.7, 1.5, n_m0)
    g0 = rng.uniform(0.05, 0.5, n_g0)
    Q, grads, P = npw.compute({"ck": ck, "m0": m0, "g0": g0},
                              npw.load_data(data))
    assert P is not None and np.all(P > 0)
    assert np.isfinite(Q) and Q > 0

    eps = 1e-7

    def qf(c, m, g):
        return npw.compute({"ck": c, "m0": m, "g0": g}, npw.load_data(data))[0]

    c = ck.copy()
    c[0] += eps
    qp = qf(c, m0, g0)
    c[0] = ck[0] - eps
    qm = qf(c, m0, g0)
    assert (qp - qm) / (2 * eps) == pytest.approx(
        2 * grads["ck"][0].real, rel=1e-3)

    m = m0.copy()
    m[0] += eps
    qp = qf(ck, m, g0)
    m[0] = m0[0] - eps
    qm = qf(ck, m, g0)
    assert (qp - qm) / (2 * eps) == pytest.approx(
        grads["m0"][0], rel=1e-3)

    g = g0.copy()
    g[0] += eps
    qp = qf(ck, m0, g)
    g[0] = g0[0] - eps
    qm = qf(ck, m0, g)
    assert (qp - qm) / (2 * eps) == pytest.approx(
        grads["g0"][0], rel=1e-3)


def test_declaration_driven_row_blocks(cfg):
    """Row-block factors come from identical/cp declarations in the config."""
    from tabpwa.config_loader import row_block_factors

    assert row_block_factors(cfg.dic) == (1, 1, 1)     # config_pwa: none

    angle = Config("tests/config_angle.yml")                 # legacy B->4pi
    assert row_block_factors(angle.dic) == (4, 2, 8)
    kc = angle.build_all_index()
    assert kc["n_blocks"] == 8 and kc["n_perm"] == 4 and kc["n_cp"] == 2
    assert kc["matrix_angle"].shape[1] == 448
    cm = angle.get_ck_map()
    assert len(cm) == 448
    n_ls = sum(1 for t in cm if "g_lsbar" in t[1])
    assert n_ls == 224                     # CP partner half carries g_lsbar


def test_build_all_index_routes_pure_pwa(cfg):
    """A single generic build_all_index emits the pure-PWA arrays (C==1)."""
    from tabpwa.config_loader import row_block_factors

    assert row_block_factors(cfg.dic) == (1, 1, 1)
    c2 = Config("tests/config_pwa.yml")
    kc = c2.build_all_index()                      # single generic entry point
    kc_ref = build_amplitude_model(
        Config("tests/config_pwa.yml")).build_kernel_config()
    for key in ("matrix_angle", "bw_order", "fl_order", "m0_index",
                "mass_index", "g0_index", "g0_mass_index", "fl_type",
                "fl_q_index", "angle_index", "angle_k", "angle_b",
                "matrix_gamma", "gamma_table", "fl_table"):
        assert np.allclose(kc[key], kc_ref[key], atol=1e-14)
    # Fitter-facing attributes synced for defaults/constraints
    assert c2.m0_phys_name == kc_ref["m0_names"]
    assert c2.g0_phys_name == kc_ref["g0_names"]
    assert len(kc["ck_map"]) == kc["matrix_angle"].shape[1] // kc["n_proj"]


def test_generate_pwa_phsp_conserves_four_momentum(cfg):
    """Flat phsp via two-body products + inverse boost chain: on shell."""
    from tabpwa.pwa_build import generate_pwa_phsp

    chain = cfg.full_decay.get_partial_waves()[0][1]
    mom = generate_pwa_phsp(cfg, chain, 2000, seed=3)
    tot = mom.sum(axis=1)
    E = tot[:, 0]
    p3 = np.linalg.norm(tot[:, 1:], axis=1)
    M = cfg.dic["particle"][cfg.top]["mass"]
    assert np.abs(E - M).max() < 1e-6
    assert p3.max() < 1e-6
    mass_ok = [np.sqrt(np.clip(mom[:, i] ** 2 @ np.array([1, -1, -1, -1.]),
                               0, None)) for i in range(3)]
    for i, f in enumerate(cfg.finals):
        assert np.allclose(mass_ok[i], cfg.dic["particle"][f]["mass"],
                           atol=1e-6)


def test_load_all_data_prefix_momenta(tmp_path):
    """load_all_data converts data/phsp 4-momentum files (tree-based fill)."""
    import yaml
    from tabpwa import Fitter
    from tabpwa.pwa_build import generate_pwa_phsp

    cfg0 = Config("tests/config_pwa.yml")
    chain = cfg0.full_decay.get_partial_waves()[0][1]
    mom = generate_pwa_phsp(cfg0, chain, 300, seed=7)

    d = yaml.safe_load(open("tests/config_pwa.yml"))
    for pref in ("data", "phsp"):
        d["data"][pref] = f"{pref}.npy"
        d["data"][f"{pref}_weight"] = f"{pref}_w.npy"
    cfgp = tmp_path / "cfg.yml"
    cfgp.write_text(yaml.safe_dump(d))
    np.save(tmp_path / "data.npy", mom[:100])
    np.save(tmp_path / "data_w.npy", np.ones(100))
    np.save(tmp_path / "phsp.npy", mom)
    np.save(tmp_path / "phsp_w.npy", np.ones(300))

    f = Fitter(str(cfgp), backend="numpy_pwa")
    dn, pn = f.load_all_data()
    # tree-based fill: full cfg topology rows (inactive rows stay zero)
    assert dn["mass"].shape == (100, 3)
    assert pn["mass"].shape == (300, 3)
    assert dn["angle"].shape == (100, 3, 4)     # canonical, any n_comps
    assert dn["q"].shape == (100, 6)
    # all declared topology rows carry real values (pairings without a
    # resonance are filled from their pure-geometry tree)
    assert not np.allclose(dn["mass"], 0)
    assert not np.allclose(dn["angle"], 0)
    # single-block ck uses the legacy ck-index construction; normalization
    # and coupling (r, theta) starts come from the constraint layer, exactly
    # as in the legacy flow (apply_constrains + starting values)
    f.apply_constrains()
    start = {}
    for comb in f.all_comb:
        for p in comb:
            if not isinstance(p, str):
                continue
            if "_total_0" in p:
                start[p] = 1.0
            else:
                start.setdefault(p + "r", 1.0)
                start.setdefault(p + "i", 0.0)
    x0 = f.values_from_dict(start)
    params, _ = f.build_params(x0)
    assert not np.allclose(params["ck"], 0)
    nll, grad = f.get_nll(x0)
    assert np.isfinite(nll)
    assert np.all(np.isfinite(np.asarray(grad)))


def test_topo_index_from_decay_struct(cfg):
    """Topology axis enumerates ALL structural pairings (incl. without
    resonances) so adding a resonance later does not renumber anything."""
    from tabpwa.config_loader import Config as _C

    c2 = _C("tests/config_pwa.yml")
    # three declared pairings, even though only the pipi pairing has waves
    assert c2.n_topo == 3
    keys = set(c2.topo_index)
    assert (("pim", "pip"),) in keys          # pipi pairing (has waves)
    assert (("eta", "pip"),) in keys          # pipeta pairing (no waves yet)
    assert (("eta", "pim"),) in keys          # pimeta pairing
    # the active partial-wave chain sits on the first structural slot
    ch = cfg.full_decay.get_partial_waves()[0][1]
    assert c2.topo_index[ch.topo_id()] == 0

    # legacy models unchanged (identical key ordering to chain-derived)
    a = _C("tests/config_angle.yml")
    assert a.n_topo == 3


def test_topo_index_from_name(cfg):
    """Structural decay-section name -> stable topology slot."""
    from tabpwa.config_loader import Config as _C
    c2 = _C("tests/config_pwa.yml")
    assert c2.topo_index_from_name("pipi") == 0
    assert c2.topo_index_from_name("pipeta") == 1
    assert c2.topo_index_from_name("pimeta") == 2


def test_topo_index_from_name_list(cfg):
    """List of internal decay cores selects multi-decay topologies."""
    from tabpwa.config_loader import Config as _C
    a = _C("tests/config_angle.yml")
    assert a.topo_index_from_name(["pipi1", "pipi2"]) == 0      # rho-rho-like
    assert a.topo_index_from_name(["pipi1", "pipipi"]) == 1     # chain
    assert a.topo_index_from_name(["pipi1", "pipipi2"]) == 2    # mirror


LC_CONFIG = """
# Lambda_c+ -> Lambda pi eta : spinful TOP (1/2) and spinful FINAL Lambda (1/2).
data:
    dat_order: [Lambda, pip, eta]
    data: /tmp/does-not-exist.npy
    phsp: /tmp/does-not-exist.npy

decay:
    Lc:
    - [Sigmapi, eta]
    - [pieta, Lambda]
    Sigmapi: [Lambda, pip]
    pieta: [pip, eta]

particle:
    $top: Lc
    $finals: [Lambda, pip, eta]
    Sigmapi: [ Sig1385p ]
    pieta: [ a098 ]
    Lc:
        J: 0.5
        P: +1
        spins: [-0.5, 0.5]
        mass: 2.28646
    Lambda:
        J: 0.5
        P: +1
        spins: [-0.5, 0.5]
        mass: 1.11568
    pip:
        J: 0
        P: -1
        mass: 0.13957
    eta:
        J: 0
        P: -1
        mass: 0.54786
    Sig1385p:
        J: 1.5
        P: +1
        mass: 1.3828
        width: 0.037
        model: BW
    a098:
        J: 0
        P: +1
        mass: 0.98
        width: 0.075
        model: BW
"""


def test_spinful_final_states_build(tmp_path):
    """Half-integer spinful finals are supported via the generalized
    (top x finals) external-helicity projections.

    Lambda_c(1/2) -> Lambda(1/2) + pi + eta must build with
        P = 2 (top) x 2 (Lambda) = 4   and   n_wave = P * N  (N = 2 waves),
    and produce a non-empty angular basis (regression for the former
    'helicity mode: spinful final states not supported' guard).
    """
    cfg = tmp_path / "lc.yml"
    cfg.write_text(LC_CONFIG)
    c = Config(str(cfg))

    states = c._helicity_external_states()
    assert len(states) == 4               # top(2) x Lambda(2) x pi(1) x eta(1)

    kc = c.build_all_index()
    nproj = int(kc.get("n_proj", 1))
    n_wave = kc["matrix_angle"].shape[1]
    assert nproj == 4
    assert n_wave == 8 and n_wave % nproj == 0
    N = n_wave // nproj
    assert N == 2                          # Sig1385p + a098 waves
    assert len(kc["angle_k"]) > 0          # non-empty angular basis
    assert kc["angle_k"].shape[1] == 7     # 4 vertex angles + 3 alignment (Lambda)
    assert kc["matrix_angle"].shape[0] == len(kc["angle_k"])
    assert np.all(np.isfinite(kc["matrix_angle"]))


def test_spinless_finals_projection_unchanged(tmp_path):
    """Spin-0 finals must reproduce the old top-only projection count and
    ordering exactly (config_pwa.yml: J=1 top -> n_proj=2, identical build).
    """
    c = Config("tests/config_pwa.yml")
    states = c._helicity_external_states()
    tops = c._helicity_top_states()
    assert len(states) == len(tops) == 2
    # each projection is (top_lambda, zero leaf lambdas)
    assert all(t == 0 for _, leaves in states for t in leaves)
    kc = c.build_all_index()
    assert int(kc.get("n_proj", 1)) == 2


JPSI_LAMBDA_CASCADE = """
# J/psi -> Lambda Lambdabar -> (p pi-)(pbar pi+): two decaying daughters
# (B->rho rho style cascade) with spinful final nucleons.
data:
    dat_order: [p, pim, pbar, pip]
    data: /tmp/does-not-exist.npy
    phsp: /tmp/does-not-exist.npy

decay:
    Jpsi:
    - [Lambda, Lb]
    Lambda: [p, pim]
    Lb: [pbar, pip]

particle:
    $top: Jpsi
    $finals: [p, pim, pbar, pip]
    Jpsi:
        J: 1
        P: -1
        spins: [-1, 0, 1]
        mass: 3.0969
    Lambda:
        J: 0.5
        P: +1
        spins: [-0.5, 0.5]
        mass: 1.11568
        width: 2.5e-9
        model: BW
    Lb:
        J: 0.5
        P: -1
        spins: [-0.5, 0.5]
        mass: 1.11568
        width: 2.5e-9
        model: BW
    p:
        J: 0.5
        P: +1
        spins: [-0.5, 0.5]
        mass: 0.93827
    pim:
        J: 0
        P: -1
        mass: 0.13957
    pbar:
        J: 0.5
        P: -1
        spins: [-0.5, 0.5]
        mass: 0.93827
    pip:
        J: 0
        P: -1
        mass: 0.13957
"""


def test_cascade_two_decaying_daughters_spinful_finals(tmp_path):
    """B->rho rho style cascade: both top daughters decay; spinful final
    nucleons enter the projections.

    J/psi(1) -> Lambda(1/2) + Lambdabar(1/2), each -> p(1/2) + pi.
    Expect: 2 waves (Lambdabar S,D), P = 3 (top) x 2 (p) x 2 (pbar) = 12,
    n_wave = 24.
    """
    cfg = tmp_path / "cascade.yml"
    cfg.write_text(JPSI_LAMBDA_CASCADE)
    c = Config(str(cfg))
    assert len(c._helicity_external_states()) == 12
    kc = c.build_all_index()
    nproj = int(kc.get("n_proj", 1))
    n_wave = kc["matrix_angle"].shape[1]
    assert nproj == 12 and n_wave == 24 and n_wave % nproj == 0
    assert n_wave // nproj == 2            # Lambda-Lambdabar S,D waves
    assert len(kc["angle_k"]) > 0
    # single active topology -> NO alignment angles: only the 6 vertex angles
    assert kc["angle_k"].shape[1] == 6


def _circ(d):
    """Worst circular distance: a 2π offset is the same angle."""
    d = np.abs(d) % (2 * np.pi)
    return float(np.minimum(d, 2 * np.pi - d).max())


def test_the_4pi_tree_fill_matches_the_time_dependent_layout():
    """The tree fill must supply exactly the columns the legacy 24-row TD
    layout does (that layout IS the production convention, and it is what the
    angular monomial gauge — drop ``phi_1`` — expresses).

    ``config_angle`` mixes a SIBLING topology with two NESTED ones, and the
    frame-dependent azimuth differs between them: the LAYOUT is shared, while
    ``phi_mix`` names the ONE phi column that carries ``phi_sibling + phi_1``
    per topology (``-1`` = none).
    """
    from tabpwa.pwa_build import build_tree_event_data
    model = build_amplitude_model("tests/config_angle.yml")
    kc = model.build_kernel_config()
    nf = len(model.finals)
    rs = np.random.RandomState(3)
    mom = rs.uniform(-1, 1, size=(25, nf, 4))
    mom[:, :, 0] = np.sum(np.abs(mom[:, :, 1:]), axis=-1) + 0.4

    chains = {int(model.topo_index[ch.topo_id()]): ch
              for _, ch in model.full_decay.get_partial_waves()}
    tree = np.asarray(build_tree_event_data(model, kc, chains, mom)["angle"])

    # both take momenta in `finals` order — the model builder reorders into the
    # legacy fill's own column order internally
    legacy = np.asarray(model.build_event_data(
        mom, kc, frac=np.full(25, 0.5), time=np.zeros(25))["angle"])
    assert tree.shape == legacy.shape == (25, 24, 3)
    # the fp64 angle flow floor (a near-forward `acos` loses ~1e-11 on some
    # draws); the two layouts are the SAME computation otherwise
    assert _circ(tree - legacy) < 1e-9

    # the column list is topology-independent; the SUM column is per topology
    assert kc["variables"] == [(2, "phi"), (1, "theta"), (2, "theta")]
    assert kc["phi_mix"] == [0, -1, -1]
    # a spinning top has no gauge freedom: no phi-sum column at all
    kc_j1 = build_amplitude_model("tests/config_pwa.yml").build_kernel_config()
    assert "phi_mix" not in kc_j1
    assert kc_j1["variables"] == [(0, "phi"), (1, "phi"),
                                  (0, "theta"), (1, "theta")]


# A spin-0 SIBLING chain with FOUR vertices: the top splits into R1 and R2,
# and R1 -> R3.  The redundancy that ``nv == 3`` cannot expose is that the
# dropped ``phi_1`` belongs to the SIBLING, which here is NOT the first kept
# phi column (vertex 3 owns column 1, vertex 2 owns column 0).
def _sibling_nv4(top_j=0, amp_model="pwa"):
    return {
        "amp_model": amp_model,
        "data": {"dat_order": ["a", "b", "c", "d", "x"]},
        "decay": {"B": ["R1", "R2"], "R1": ["R3", "x"],
                  "R3": ["a", "b"], "R2": ["c", "d"]},
        "particle": {
            "$top": "B", "$finals": ["a", "b", "c", "d", "x"],
            "R1": ["r1"], "R2": ["r2"], "R3": ["r3"],
            "B": {"J": top_j, "P": -1, "mass": 5.28},
            "a": {"J": 0, "P": -1, "mass": 0.13957},
            "b": {"J": 0, "P": -1, "mass": 0.13957},
            "c": {"J": 0, "P": -1, "mass": 0.49368},
            "d": {"J": 0, "P": -1, "mass": 0.49368},
            "x": {"J": 0, "P": -1, "mass": 0.54786},
            "r1": {"J": 2, "P": -1, "mass": 1.5, "width": 0.1,
                   "model": "BWR"},
            "r2": {"J": 1, "P": -1, "mass": 1.2, "width": 0.1,
                   "model": "BWR"},
            "r3": {"J": 1, "P": -1, "mass": 0.8, "width": 0.1,
                   "model": "BWR"},
        },
    }


@pytest.mark.parametrize("amp_model", ["pwa", "pwa_gen"])
def test_the_sibling_phi_sum_lands_on_the_right_column(amp_model):
    """``matrix_angle`` evaluated at the fill's columns must equal the numeric
    helicity amplitude — for nv=3 AND nv=4.

    This is the gate the rotation test cannot be: a phi-sum written into the
    WRONG column is still rotation-invariant.  Measured on the nv=4 shape, the
    old "sum first" layout is off by 0.38 while the sibling's own column reads
    3e-15.
    """
    import math

    from tabpwa.helicity_angle import amplitude, decay_chain_to_tree, \
        tree_vertices

    worst = 0.0
    # the fixture finals are all spin-0 and the top is J=0, so every leaf
    # helicity is 0 and `top_states` is `[0]` (P=1)
    for source in ("tests/config_angle.yml",
                   _sibling_nv4(amp_model=amp_model)):
        model = build_amplitude_model(source)
        kc = model.build_kernel_config()
        mix = kc.get("phi_mix") or [-1] * int(model.n_topo)
        waves = model.full_decay.get_partial_waves()
        n_leaf = len(model.finals)
        rng = np.random.RandomState(7)
        for kk, (ls, ch) in enumerate(waves):
            tree = decay_chain_to_tree(ch)
            nv = len(tree_vertices(tree))
            tid = int(model.topo_index[ch.topo_id()])
            for _ in range(20):
                ang = {v: (rng.uniform(0, 2 * math.pi),
                           math.acos(rng.uniform(-1, 1)))
                       for v in range(nv)}
                x = [ang[v][0] if kind == "phi" else ang[v][1]
                     for (v, kind) in kc["variables"]]
                if mix[tid] >= 0:                 # the fill's own convention
                    acc = ang[mix[tid] + 2][0] + ang[1][0]
                    x[mix[tid]] = (acc + math.pi) % (2 * math.pi) - math.pi
                for p, lam in enumerate(kc.get("top_states") or [0]):
                    col = p * len(waves) + kk
                    val = 0j
                    for b in range(len(kc["angle_index"])):
                        fac = 1.0
                        for j in range(kc["angle_k"].shape[1]):
                            fac *= math.cos(kc["angle_k"][b, j] * x[j]
                                            + kc["angle_b"][b, j])
                        val += fac * kc["matrix_angle"][b, col]
                    eng = amplitude(tree, tuple(ls), ang, lam, (0,) * n_leaf)
                    worst = max(worst, abs(val - eng))
    assert worst < 1e-12, worst


def test_the_kc_free_fill_derives_the_same_phi_mix():
    """A caller with no kernel config (`scripts/convert_pwa_data_npz.py`) must
    fill the same columns as one with it — including the per-topology phi sum,
    which the kc-free branch derives from each chain."""
    from tabpwa.pwa_build import build_tree_event_data
    model = build_amplitude_model("tests/config_angle.yml")
    kc = model.build_kernel_config()
    nf = len(model.finals)
    rs = np.random.RandomState(1)
    mom = rs.uniform(-1, 1, size=(12, nf, 4))
    mom[:, :, 0] = np.sum(np.abs(mom[:, :, 1:]), axis=-1) + 0.4
    chains = {int(model.topo_index[ch.topo_id()]): ch
              for _, ch in model.full_decay.get_partial_waves()}
    with_kc = np.asarray(build_tree_event_data(model, kc, chains, mom)["angle"])
    without = np.asarray(build_tree_event_data(model, None, chains, mom)["angle"])
    assert _circ(with_kc - without) < 1e-12
