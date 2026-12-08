"""The boost-order-independent D-matrix angle derivation vs the engine fill."""

import math

import numpy as np
import pytest

from tabpwa.dmat_angles import (chain_vertex_angles, composed_angles, euler,
                                fold, production_angles, trans_angles)


def _ppbar_chain():
    from tabpwa import Fitter
    import test_pwa_blocks as T

    f = Fitter(T._ppbar_fixture(False), backend="numpy_pwa", autoload=False)
    return f, f.model.decay_tree.full.chains[0], list(f.model.decay_tree.finals)


def test_composed_rotation_gives_the_engine_vertex_angles():
    """``(alpha, beta)`` of ``M = R_A^{-1} T R_i`` are the engine's (phi,theta).

    The engine fills the per-vertex angles with the sequential-boost walk;
    this pins the direct-momentum composition to the SAME angles (the third
    Euler angle is the alignment part, not a per-vertex column).
    """
    from tabpwa.momenta_to_angles import decay_angles_from_momenta

    f, chain, finals = _ppbar_chain()
    mom = np.asarray(f.generate_phsp(6, seed=3, momenta=True))
    for ev in range(len(mom)):
        e = {nm: mom[ev, j] for j, nm in enumerate(finals)}
        eng = decay_angles_from_momenta(chain, e)          # (phi, theta) pairs
        parent = production_angles(e["p"] + e["pbar"], e["eta"])
        daughter = production_angles(e["p"], e["pbar"])
        # top vertex: the production angles themselves (mod 2 pi)
        dphi = (eng[0][0] - parent[1] + math.pi) % (2 * math.pi) - math.pi
        assert dphi == pytest.approx(0.0, abs=1e-10)
        assert eng[0][1] == pytest.approx(parent[0], abs=1e-10)
        # sub vertex: the first two Euler angles of the composed rotation
        a, b, _g = composed_angles(parent, daughter)
        assert a % (2 * math.pi) == pytest.approx(eng[1][0] % (2 * math.pi),
                                                  abs=1e-10)
        assert b == pytest.approx(eng[1][1], abs=1e-10)


def test_transverse_rotation_is_identity_for_a_two_body_vertex():
    """In the parent rest frame the daughters are back-to-back -> T = 1."""
    from tabpwa import Fitter
    import test_pwa_blocks as T

    from tabpwa.momenta_to_angles import _boost_4vector

    f = Fitter(T._ppbar_fixture(False), backend="numpy_pwa", autoload=False)
    mom = np.asarray(f.generate_phsp(4, seed=3, momenta=True))
    finals = list(f.model.decay_tree.finals)
    for ev in range(len(mom)):
        e = {nm: mom[ev, j] for j, nm in enumerate(finals)}
        parent = e["p"] + e["pbar"]
        # boost the daughters into the parent rest frame
        E = float(parent[0])
        beta = parent[1:] / E if E > 0 else np.zeros(3)
        p_rest = _boost_4vector(e["p"], beta)
        pb_rest = _boost_4vector(e["pbar"], beta)
        # parent AT REST: the daughters are back-to-back, the cross product
        # (and therefore the transverse rotation) vanishes
        parent_rest = np.array([float(parent[0]), 0.0, 0.0, 0.0])
        assert trans_angles(parent_rest, p_rest) is None
        # sanity: the daughter rest directions are opposite
        assert np.allclose(p_rest[1:], -pb_rest[1:])


def test_azimuth_fold_is_the_d_product():
    """``D(a0,b0,g0) D(a1,b1,g1) = D(a0,b0,0) D(a1+g0,b1,g1)``.

    Contraction over the shared helicity index (matrix product), half-integer
    spins included.
    """
    from tabpwa.helicity_angle import wigner_d

    def D(j, m, mp, a, b, g=0.0):
        return (np.exp(-1j * m * a) * wigner_d(j, m, mp, b)
                * np.exp(-1j * mp * g))

    rng = np.random.default_rng(0)
    for j in (0.5, 1.0, 1.5, 2.0):
        ms = [j - k for k in range(int(2 * j) + 1)]
        err = 0.0
        for _ in range(4):
            a0, b0, g0, a1, b1, g1 = [rng.uniform(-math.pi, math.pi)
                                      for _ in range(6)]
            L = np.array([[D(j, m, mp, a0, b0, g0) for mp in ms]
                          for m in ms])
            M = np.array([[D(j, m, mp, a1, b1, g1) for mp in ms]
                          for m in ms])
            A = np.array([[D(j, m, mp, a0, b0, 0.0) for mp in ms]
                          for m in ms])
            f2 = fold(g0, a1, b1, g1)
            B = np.array([[D(j, m, mp, *f2) for mp in ms] for m in ms])
            err = max(err, float(np.max(np.abs(L @ M - A @ B))))
        assert err < 1e-13, (j, err)


def _three_level_chain():
    from tabpwa import Fitter

    cfg = {
        "amp_model": "pwa",
        "data": {"dat_order": ["p", "pbar", "pi", "eta"]},
        "decay": {"B": [["R1", "eta"]], "R1": [["R2", "pi"]],
                  "R2": ["p", "pbar"]},
        "particle": {
            "$top": "B", "$finals": ["p", "pbar", "pi", "eta"],
            "B": {"J": 1, "P": -1, "mass": 5.279},
            "R1": {"J": 1, "P": -1, "mass": 2.7, "width": 0.15,
                   "model": "BWR"},
            "R2": {"J": 1, "P": -1, "mass": 2.0, "width": 0.10,
                   "model": "BWR"},
            "p": {"J": 0.5, "P": 1, "mass": 0.938, "spins": [-0.5, 0.5]},
            "pbar": {"J": 0.5, "P": -1, "mass": 0.938,
                     "spins": [-0.5, 0.5]},
            "pi": {"J": 0, "P": -1, "mass": 0.1396},
            "eta": {"J": 0, "P": 1, "mass": 0.548}}}
    f = Fitter(cfg, backend="numpy_pwa", autoload=False)
    return f, f.model.decay_tree.full.chains[0], list(f.model.decay_tree.finals)


def test_chain_vertex_angles_three_levels():
    """The recursion with the current-vertex rotation and the inner T.

    ``M_v = R_{A_p}^{-1} T_v R_{A_v}`` (``T_v = MassiveTransAngle(p, v)``)
    with the carried ``gamma`` reproduces the engine's per-vertex angles at
    EVERY level of a three-vertex chain -- the pure ``R_A0^{-1}R_A2`` /
    ``R_A1^{-1}R_A2`` products do not (the inner transverse rotation and the
    fold are both required).
    """
    from tabpwa.momenta_to_angles import decay_angles_from_momenta

    f, chain, finals = _three_level_chain()
    mom = np.asarray(f.generate_phsp(8, seed=11, momenta=True))
    assert len(chain.decays) == 3
    for ev in range(len(mom)):
        e = {nm: mom[ev, j] for j, nm in enumerate(finals)}
        eng = decay_angles_from_momenta(chain, e)
        got = chain_vertex_angles(chain, e)
        assert len(got) == 3
        for (phi, theta), (gphi, gtheta) in zip(eng, got):
            dphi = (gphi - phi + math.pi) % (2 * math.pi) - math.pi
            assert dphi == pytest.approx(0.0, abs=1e-10)
            assert gtheta == pytest.approx(theta, abs=1e-10)


def _sq(m, P=-1):
    return {"J": 0, "P": P, "mass": m}


def _topology_cfg(decay, part, finals):
    return {"amp_model": "pwa", "data": {"dat_order": finals},
            "decay": decay, "particle": part}


def _worst_per_vertex(cfg, n=4):
    from tabpwa import Fitter
    from tabpwa.momenta_to_angles import decay_angles_from_momenta

    f = Fitter(cfg, backend="numpy_pwa", autoload=False)
    tree = f.model.decay_tree
    mom = np.asarray(f.generate_phsp(n, seed=5, momenta=True))
    out = []
    for chain in tree.full.chains:
        w = [0.0] * len(chain.decays)
        for ev in range(len(mom)):
            e = {nm: mom[ev, j] for j, nm in enumerate(tree.finals)}
            eng = decay_angles_from_momenta(chain, e)
            got = chain_vertex_angles(chain, e)
            for i, (a, b) in enumerate(zip(eng, got)):
                dphi = (b[0] - a[0] + math.pi) % (2 * math.pi) - math.pi
                w[i] = max(w[i], abs(dphi), abs(b[1] - a[1]))
        out.append(w)
    return out


def test_two_branch_topology_uses_the_opposite_rotation():
    """The second daughter's branch uses ``R(phi+pi, pi-theta, 0)``.

    ``B -> R1 X1`` with both daughters decaying: the X1 branch must be built
    from the *opposite* production direction, not the first daughter's.
    """
    part = {"$top": "B", "$finals": ["a", "b", "c", "d"],
            "B": {"J": 1, "P": -1, "mass": 5.279},
            "R1": {"J": 1, "P": -1, "mass": 2.2, "width": 0.1,
                   "model": "BWR"},
            "X1": {"J": 1, "P": -1, "mass": 1.8, "width": 0.1,
                   "model": "BWR"},
            "a": _sq(0.938), "b": _sq(0.493), "c": _sq(0.493),
            "d": _sq(0.139)}
    cfg = _topology_cfg({"B": [["R1", "X1"]], "R1": ["a", "b"],
                         "X1": ["c", "d"]}, part, ["a", "b", "c", "d"])
    worst = _worst_per_vertex(cfg)
    assert len(worst) == 1 and len(worst[0]) == 3          # B, R1, X1
    assert max(worst[0]) < 1e-10


def test_four_vertex_linear_and_asymmetric_topologies():
    """Deeper chains: 3-level linear and an asymmetric 3+2 tree."""
    lin = {"$top": "B", "$finals": ["p", "pbar", "K", "pi", "eta"],
           "B": {"J": 1, "P": -1, "mass": 5.279},
           "R1": {"J": 1, "P": -1, "mass": 3.0, "width": 0.1,
                  "model": "BWR"},
           "R2": {"J": 1, "P": -1, "mass": 2.6, "width": 0.1,
                  "model": "BWR"},
           "R3": {"J": 1, "P": -1, "mass": 2.0, "width": 0.1,
                  "model": "BWR"},
           "p": _sq(0.938), "pbar": _sq(0.938), "K": _sq(0.493),
           "pi": _sq(0.139), "eta": {"J": 0, "P": 1, "mass": 0.548}}
    w = _worst_per_vertex(_topology_cfg(
        {"B": [["R1", "eta"]], "R1": [["R2", "pi"]],
         "R2": [["R3", "K"]], "R3": ["p", "pbar"]},
        lin, ["p", "pbar", "K", "pi", "eta"]))
    assert len(w[0]) == 4
    assert max(w[0]) < 1e-10

    asym = {"$top": "B", "$finals": ["b", "c", "a", "d", "e"],
            "B": {"J": 1, "P": -1, "mass": 5.279},
            "R1": {"J": 1, "P": -1, "mass": 2.4, "width": 0.1,
                   "model": "BWR"},
            "R2": {"J": 1, "P": -1, "mass": 1.6, "width": 0.1,
                   "model": "BWR"},
            "X1": {"J": 1, "P": -1, "mass": 1.4, "width": 0.1,
                   "model": "BWR"},
            "a": _sq(0.139), "b": _sq(0.938), "c": _sq(0.493),
            "d": _sq(0.139), "e": _sq(0.139)}
    w = _worst_per_vertex(_topology_cfg(
        {"B": [["R1", "X1"]], "R1": [["R2", "a"]], "R2": ["b", "c"],
         "X1": ["d", "e"]}, asym, ["b", "c", "a", "d", "e"]))
    assert len(w[0]) == 4
    assert max(w[0]) < 1e-10


def test_spinful_finals_probability_is_unchanged():
    """Replacing the per-vertex angle columns does not move the intensity.

    Spinful finals (p/pbar) keep their alignment columns; only the canonical
    ``(phi,theta)`` columns are re-derived.  The backend ``P`` is identical.
    """
    import test_pwa_blocks as T
    from tabpwa import Fitter
    from tabpwa.helicity_angle import canonical_variables, to_spin

    f = Fitter(T._ppbar_fixture(False), backend="numpy_pwa", autoload=False)
    tree = f.model.decay_tree
    finals = list(tree.finals)
    n = 6
    mom = np.asarray(f.generate_phsp(n, seed=5, momenta=True))
    base = f.preprocessor({"momenta": mom})
    ang = base["angle"].copy()
    kc = f.kernel_config
    chain = tree.full.chains[0]
    top_j0 = to_spin(chain.decays[0].core.J) == 0
    vars_ = canonical_variables(len(chain.decays), top_j0=top_j0)
    for ev in range(n):
        e = {nm: mom[ev, j] for j, nm in enumerate(finals)}
        my = chain_vertex_angles(chain, e)
        for j, (v, kind) in enumerate(vars_):
            ang[ev, 0, j] = my[v][0] if kind == "phi" else my[v][1]
    mod = dict(base)
    mod["angle"] = ang
    m0 = np.ones(int(np.max(kc["m0_index"])) + 1)
    g0 = np.ones(int(np.max(kc["g0_index"])) + 1)
    rng = np.random.default_rng(3)
    ck = (rng.normal(size=int(kc["n_wave"]))
          + 1j * rng.normal(size=int(kc["n_wave"])))
    P0 = np.asarray(f.backend.compute({"ck": ck, "m0": m0, "g0": g0},
                                      f.backend.load_data(base))[2])
    P1 = np.asarray(f.backend.compute({"ck": ck, "m0": m0, "g0": g0},
                                      f.backend.load_data(mod))[2])
    assert np.max(np.abs(P1 - P0)) <= 1e-13 * np.max(np.abs(P0))
    assert P0.sum() == pytest.approx(P1.sum(), rel=1e-13)


def test_massless_transverse_is_a_finite_angle_triple():
    """A massless daughter returns ``(phi, theta, -psi_x)``, not ``None``.

    Same object as the massive branch: one Euler triple.  In the parent rest
    frame ``psi_x = 0`` and the triple is the vertex production ``(phi,theta)``
    with a zero third angle (the reference's ``D(phi,theta,-psi)``; it is NOT
    the identity).
    """
    import test_pwa_blocks as T
    from tabpwa import Fitter
    from tabpwa.momenta_to_angles import _boost_4vector

    f = Fitter(T._cp_fixture(False, True), backend="numpy_pwa", autoload=False)
    tree = f.model.decay_tree
    finals = list(tree.finals)
    mom = np.asarray(f.generate_phsp(4, seed=3, momenta=True))
    for ev in range(len(mom)):
        e = {nm: mom[ev, j] for j, nm in enumerate(finals)}
        assert tree.particle_spec["gamma"]["mass"] == 0.0
        parent = e["pip"] + e["pim"]
        t = trans_angles(parent, e["gamma"])
        assert t is not None, "massless gamma must be a triple, not None"
        assert all(np.isfinite(x) for x in t)
        # parent rest frame: psi = 0, triple = (phi, theta, 0)
        E = float(parent[0])
        beta = parent[1:] / E if E > 0 else np.zeros(3)
        g_rest = _boost_4vector(e["gamma"], beta)
        p_rest = np.array([float(parent[0]), 0.0, 0.0, 0.0])
        a, b, c = trans_angles(p_rest, g_rest)
        th, ph = production_angles(p_rest, g_rest)
        assert c == pytest.approx(0.0, abs=1e-12)
        assert ((a - ph + math.pi) % (2 * math.pi) - math.pi) \
            == pytest.approx(0.0, abs=1e-12)
        assert b == pytest.approx(th, abs=1e-12)

def test_second_branch_deep_topology():
    """The opposite rotation must also carry into a DEEPER second branch.

    ``B -> R1 X1; R1 -> a b; X1 -> X2 c; X2 -> d e``: X2's parent is X1 (the
    second branch), so both the opposite branch rotation and the carried
    ``gamma`` of X1 are exercised at once.
    """
    part = {"$top": "B", "$finals": ["a", "b", "d", "e", "c"],
            "B": {"J": 1, "P": -1, "mass": 5.279},
            "R1": {"J": 1, "P": -1, "mass": 2.0, "width": 0.1,
                   "model": "BWR"},
            "X1": {"J": 1, "P": -1, "mass": 2.2, "width": 0.1,
                   "model": "BWR"},
            "X2": {"J": 1, "P": -1, "mass": 1.3, "width": 0.1,
                   "model": "BWR"},
            "a": _sq(0.938), "b": _sq(0.493), "c": _sq(0.139),
            "d": _sq(0.139), "e": _sq(0.139)}
    w = _worst_per_vertex(_topology_cfg(
        {"B": [["R1", "X1"]], "R1": ["a", "b"], "X1": [["X2", "c"]],
         "X2": ["d", "e"]}, part, ["a", "b", "d", "e", "c"]))
    assert len(w[0]) == 4
    assert max(w[0]) < 1e-10

def test_euler_keeps_the_su2_lift():
    """``euler`` returns alpha,gamma in (-2 pi, 2 pi], not (-pi,pi].

    The z-y-z reconstruction is exact for half-integer elements too; reducing
    the angles to the principal branch would change ``D^j`` by -1 for
    half-integer ``j``.
    """
    from tabpwa.su2 import Rotation_y, Rotation_z, _mul

    rng = np.random.default_rng(1)
    beyond = False
    for _ in range(6):
        a, b, g = [rng.uniform(-2 * math.pi, 2 * math.pi) for _ in range(3)]
        U = _mul(_mul(Rotation_z(a), Rotation_y(b)), Rotation_z(g))
        ea, eb, eg = euler(U)
        assert -2 * math.pi - 1e-12 <= ea <= 2 * math.pi + 1e-12
        assert -2 * math.pi - 1e-12 <= eg <= 2 * math.pi + 1e-12
        U2 = _mul(_mul(Rotation_z(ea), Rotation_y(eb)), Rotation_z(eg))
        assert np.max(np.abs(U2 - U)) < 1e-12
        beyond = beyond or abs(ea) > math.pi or abs(eg) > math.pi
    assert beyond, "the draws must exercise the lift beyond (-pi,pi]"


def test_half_integer_chain_keeps_the_4pi_branch():
    """``wrap=False`` keeps the 2 pi multiple that ``wrap=True`` drops.

    Half-integer top and intermediate: the lifted azimuth can differ from the
    engine's principal one by 2 pi (observed); the difference is always an
    integer multiple of 2 pi, and the wrapped values are the engine's.
    """
    from tabpwa import Fitter
    from tabpwa.momenta_to_angles import decay_angles_from_momenta

    cfg = {
        "amp_model": "pwa", "data": {"dat_order": ["p", "a", "X"]},
        "decay": {"B": [["R", "X"]], "R": ["p", "a"]},
        "particle": {
            "$top": "B", "$finals": ["p", "a", "X"],
            "B": {"J": 0.5, "P": 1, "mass": 5.279},
            "R": {"J": 0.5, "P": 1, "mass": 2.0, "width": 0.15,
                  "model": "BWR"},
            "p": {"J": 0.5, "P": 1, "mass": 0.938, "spins": [-0.5, 0.5]},
            "a": {"J": 0, "P": 1, "mass": 0.139},
            "X": {"J": 0, "P": 1, "mass": 0.548}}}
    f = Fitter(cfg, backend="numpy_pwa", autoload=False)
    chain = f.model.decay_tree.full.chains[0]
    finals = list(f.model.decay_tree.finals)
    mom = np.asarray(f.generate_phsp(10, seed=5, momenta=True))
    nonzero = False
    for ev in range(len(mom)):
        e = {nm: mom[ev, j] for j, nm in enumerate(finals)}
        got = chain_vertex_angles(chain, e, wrap=True)
        lift = chain_vertex_angles(chain, e, wrap=False)
        eng = decay_angles_from_momenta(chain, e)
        # the TOP must not be reduced either: wrap=False is the raw n_s azimuth
        from tabpwa.momenta_to_angles import build_node_momenta

        nodes = build_node_momenta(chain, e)
        d0 = chain.decays[0]
        raw_top = production_angles(nodes[d0.outs[0].name],
                                    nodes[d0.outs[1].name])
        assert lift[0][0] == pytest.approx(raw_top[1], abs=1e-12)
        for (gw, gt), (gl, lt), (ef, et) in zip(got, lift, eng):
            k = (gl - gw) / (2 * math.pi)
            assert abs(k - round(k)) < 1e-9            # integer 2 pi multiple
            nonzero = nonzero or round(k) != 0
            # the wrapped azimuth is the engine's principal one
            dphi = (gw - ef + math.pi) % (2 * math.pi) - math.pi
            assert dphi == pytest.approx(0.0, abs=1e-10)
            assert gt == pytest.approx(et, abs=1e-10)
    assert nonzero, "the draws must exercise a non-zero 2 pi branch"

def test_massless_psi_matches_the_reference_value():
    """Golden value for the reference ``MasslessTransAngle`` phase.

    The pair is a moving massive parent and a massless daughter; the value was
    computed with the reference C++ implementation (the Python transcription
    agrees with it to 1.4e-15), so this pins the non-trivial psi branch, not
    just the parent-rest-frame ``psi = 0`` limit.
    """
    from tabpwa.dmat_angles import _massless_psi

    parent = np.array([3.0, 0.7, -0.5, 0.9])
    daughter = np.array([1.0, 0.6, 0.8, 0.0])
    assert _massless_psi(parent, daughter) == pytest.approx(
        -0.047554424760839493, abs=1e-14)
    assert trans_angles(parent, daughter) == pytest.approx(
        (4.331095454999615, 1.305901402528388,
         0.047554424760839493), abs=1e-13)
