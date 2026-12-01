"""Tests for the numeric helicity-angle engine (tabpwa.helicity_angle).

Covers:
  * Clebsch–Gordan against closed-form values and orthonormality
  * Wigner small-d unitarity
  * exact monomial expansion == numeric amplitude for integer and
    half-integer decay chains
"""
import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

from tabpwa.helicity_angle import (cg, wigner_d, amplitude,
                                   amplitude_monomials, tree_info,
                                   wave_ls_lists)


def _eval_mono(var_order, mono, angles):
    tot = 0j
    for key, coef in mono.items():
        val = 1.0
        for (var_id, v, which), (kind, f) in zip(var_order, key):
            x = angles[v][1] if which == 'theta' else angles[v][0]
            val *= math.cos(f * x) if kind == 'c' else math.sin(f * x)
        tot += coef * val
    return tot


def test_cg_closed_forms():
    assert cg(2.5, 0.5, 0, 0, 2.5, 0.5) == pytest.approx(1.0)
    assert cg(0, 0, 1, 0, 1, 0) == pytest.approx(1.0)
    assert cg(0.5, 0.5, 0.5, -0.5, 1, 0) == pytest.approx(1 / math.sqrt(2))
    assert cg(1, 1, 1, 0, 2, 1) == pytest.approx(math.sqrt(0.5))
    assert cg(1, 1, 1, -1, 2, 0) == pytest.approx(math.sqrt(1 / 6))
    assert cg(1, 0, 1, 0, 2, 0) == pytest.approx(math.sqrt(2 / 3))
    # forbidden by m1+m2 != M or by triangle rule
    assert cg(0.5, 0.5, 0.5, 0.5, 0, 0) == 0.0
    assert cg(0.5, 0.5, 1, 0, 0, 0) == 0.0
    # physically invalid projections (integer spin with half-integer m)
    assert cg(0, 0, 2, -1.5, 2, -1.5) == 0.0
    assert cg(2.5, 1, 0, 0, 2.5, 1) == 0.0


def test_cg_orthonormality():
    rng = np.random.default_rng(3)
    for j1v, j2v in [(0.5, 1.0), (1.0, 1.5), (2.0, 1.0)]:
        j1, j2 = Fraction(j1v), Fraction(j2v)

        def pick(j):
            vals = [Fraction(k, 2) for k in range(-int(2 * j), int(2 * j) + 1, 2)]
            return vals[rng.integers(0, len(vals))]

        m1, m2 = pick(j1), pick(j2)
        tot = 0.0
        for J2 in range(abs(int(2 * j1) - int(2 * j2)),
                       int(2 * j1) + int(2 * j2) + 1, 2):
            J = Fraction(J2, 2)
            for m3 in [Fraction(k, 2) for k in range(-J2, J2 + 1, 2)]:
                c = cg(j1, m1, j2, m2, J, m3)
                tot += c * c
        assert tot == pytest.approx(1.0, abs=1e-9)


def test_wigner_d_reference_values():
    # Reference values at θ = 0.8 from sympy's wigner_d (our convention).
    th = 0.8
    refs = [
        (0.5, 0.5, 0.5, 0.9210609940028851),
        (0.5, -0.5, 0.5, -0.3894183423086505),
        (1.0, 1.0, -1.0, 0.1516466453264173),
        (1.0, 1.0, 0.0, 0.5072473564005260),
        (1.0, 0.0, 0.0, 0.6967067093471655),
        (1.5, 1.5, -1.5, 0.0590539852396813),
        (1.5, 0.5, -0.5, 0.6016747288982572),
        (2.0, 2.0, 0.0, 0.3151267091442942),
        (2.0, 0.0, 0.0, 0.2281003582740334),
        (2.5, 1.5, -1.5, 0.1914392471849580),
    ]
    for J, m, mp, expected in refs:
        assert wigner_d(J, m, mp, th) == pytest.approx(expected, abs=1e-11)


def _check_wave(node, wave, lamtop, lamleaves, n=60, tol=1e-9):
    _, mono = amplitude_monomials(node, wave, lamtop, lamleaves)
    var_order = [(2 * v, v, 'phi') for v in range(len(tree_info(node)[0]))]
    var_order += [(2 * v + 1, v, 'theta') for v in range(len(tree_info(node)[0]))]
    var_order.sort()
    rng = np.random.default_rng(5)
    worst = 0.0
    nv = len(tree_info(node)[0])
    for _ in range(n):
        ang = {v: (rng.uniform(0, 2 * math.pi), rng.uniform(0, math.pi))
               for v in range(nv)}
        a = amplitude(node, wave, ang, lamtop, lamleaves)
        b = _eval_mono(var_order, mono, ang)
        worst = max(worst, abs(a - b))
    assert worst < tol, (node, wave, worst)


def test_monomial_matches_numeric_integer_cascade():
    node = (0, [(1, [0, 0]), (1, [0, 0])])
    lsets = wave_ls_lists(node)
    for wave in itertools.product(*lsets):
        _check_wave(node, wave, 0, (0, 0, 0, 0))


def test_monomial_matches_numeric_half_integer():
    node = (0.5, [0.5, 0])
    lsets = wave_ls_lists(node)
    for wave in itertools.product(*lsets):
        for lamtop, lamleaf in [(0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]:
            _check_wave(node, wave, lamtop, (lamleaf, 0), n=40)


def test_monomial_small_sparse():
    # jpsi-like: (1, [(Jres,[0,0]), 0]) — few nonzero monomials per wave.
    for Jres in (1, 2):
        node = (1, [(Jres, [0, 0]), 0])
        lsets = wave_ls_lists(node)
        for wave in itertools.product(*lsets):
            _, mono = amplitude_monomials(node, wave, 1, (0, 0, 0))
            assert 0 < len(mono) <= 16


def test_reproduces_predefined_B_to_4pi_formulas():
    """The generator reproduces the predefined angular_formula.cache_formula
    entries (B→ρρ→4π-like, sub-decays with s=0) up to a permutation of the
    angle variables (per-cache-entry variable order differs only by ordering).

    Representative entry: ls ((0,0),(1,0),(1,0)) —
      √3/3·(cos(Φ) sinθ1 sinθ2 − cosθ1 cosθ2),   Φ = φ1 + φ2.
    """
    from tabpwa.angular_formula import cache_formula
    key = (('pim1', 'pip1'), ('pim2', 'pip2')), ((0, 0), (1, 0), (1, 0))
    entry = cache_formula[key]

    def eval_cache(x):
        s = 0j
        for t in entry:
            f = 1.0
            for kk, bb, xx in zip(t['k'], t['b'], x):
                f *= math.cos(kk * xx) if bb == 'cos' else math.sin(kk * xx)
            s += complex(t['coeffs']) * f
        return s

    tree = (0, [(1, [0, 0]), (1, [0, 0])])
    wave = ((0, 0), (1, 0), (1, 0))
    rng = np.random.default_rng(7)
    worst = 0.0
    for _ in range(40):
        th1 = rng.uniform(0.2, math.pi - 0.2)
        th2 = rng.uniform(0.2, math.pi - 0.2)
        Phi = rng.uniform(0, 2 * math.pi)
        # cache variables (from the scan) are x = (Φ, θ1, θ2); the entry's
        # ordering differs from our per-vertex (φ_v, θ_v) storage, which is
        # exactly the "only the order of the angles differs" statement.
        c = eval_cache((Phi, th1, th2))
        phi1 = float(rng.uniform(0, 2 * math.pi))
        angles = {0: (0.0, 0.0), 1: (phi1, th1), 2: (Phi - phi1, th2)}
        a = amplitude(tree, wave, angles, 0, (0, 0, 0, 0))
        worst = max(worst, abs(a - c))
    assert worst < 1e-10


def test_gauge_top0_matches_cache_phi_theta_layout():
    """Top J=0 gauge rule: drop the first three per-vertex angles
    (φ0, θ0, φ1); the remaining layout is [φ2?, θ1, θ2] which matches the
    old cache's (Φ, θ1, θ2) ordering with the surviving azimuth as Φ."""
    from tabpwa.angular_formula import cache_formula
    from tabpwa.helicity_angle import gauge_fix_top0

    tree = (0, [(1, [0, 0]), (1, [0, 0])])
    topo = (('pim1', 'pip1'), ('pim2', 'pip2'))

    def eval_mono(red, mono, angles):
        tot = 0j
        for key, coef in mono.items():
            val = 1.0
            for (vtx, kind), (k, f) in zip(red, key):
                x = angles[vtx][0] if kind == 'phi' else angles[vtx][1]
                val *= math.cos(f * x) if k == 'c' else math.sin(f * x)
            tot += coef * val
        return tot

    def eval_cache(entry, x):
        s = 0j
        for t in entry:
            f = 1.0
            for kk, bb, xx in zip(t['k'], t['b'], x):
                f *= math.cos(kk * xx) if bb == 'cos' else math.sin(kk * xx)
            s += complex(t['coeffs']) * f
        return s

    rng = np.random.default_rng(53)
    worst = 0.0
    for ls in [((0, 0), (1, 0), (1, 0)),
               ((1, 1), (1, 0), (1, 0)),
               ((2, 2), (1, 0), (1, 0))]:
        entry = cache_formula[(topo, ls)]
        _, mono = amplitude_monomials(tree, ls, 0, (0, 0, 0, 0))
        red, mono_g = gauge_fix_top0(mono, 3)
        assert red == [(2, 'phi'), (1, 'theta'), (2, 'theta')]
        for _ in range(40):
            th1 = rng.uniform(0.2, math.pi - 0.2)
            th2 = rng.uniform(0.2, math.pi - 0.2)
            ph2 = rng.uniform(0, 2 * math.pi)
            angles = {0: (0.0, 0.0), 1: (0.0, th1), 2: (ph2, th2)}
            c = eval_cache(entry, (ph2, th1, th2))
            o = amplitude(tree, ls, angles, 0, (0, 0, 0, 0))
            g = eval_mono(red, mono_g, angles)
            worst = max(worst, abs(o - c), abs(o - g))
    assert worst < 1e-12


def test_chain_angular_table_reproduces_cache():
    """DecayChain → canonical angular table; the gauge-fixed [φ,θ,θ] table
    reproduces the predefined B→ρρ cache rows numerically."""
    from tabpwa.config_loader import Config
    from tabpwa.helicity_angle import (chain_angular_table, evaluate_table)
    from tabpwa.angular_formula import cache_formula

    cfg = Config('tests/config_amp.yml')
    ch = [cc for cc in cfg.full_decay.chains if 'rhoA' in str(cc)][0]
    tbl = chain_angular_table(ch)
    assert tbl['variables'] == [(2, 'phi'), (1, 'theta'), (2, 'theta')]
    assert tbl['n_projections'] == 1
    assert tbl['n_waves'] == 3

    topo = (('pim1', 'pip1'), ('pim2', 'pip2'))

    def eval_cache(entry, x):
        s = 0j
        for t in entry:
            f = 1.0
            for kk, bb, xx in zip(t['k'], t['b'], x):
                f *= math.cos(kk * xx) if bb == 'cos' else math.sin(kk * xx)
            s += complex(t['coeffs']) * f
        return s

    rng = np.random.default_rng(17)
    worst = 0.0
    for wi, row in enumerate(tbl['waves']):
        ls = tuple(row['ls'])
        if (topo, ls) not in cache_formula:
            continue
        entry = cache_formula[(topo, ls)]
        for _ in range(30):
            th1 = rng.uniform(0.2, math.pi - 0.2)
            th2 = rng.uniform(0.2, math.pi - 0.2)
            ph2 = rng.uniform(0, 2 * math.pi)
            vals = [ph2, th1, th2]
            Amat = evaluate_table(tbl, vals)[wi]
            c = eval_cache(entry, (ph2, th1, th2))
            worst = max(worst, abs(Amat - c))
    assert worst < 1e-12


def test_chain_angular_table_self_consistent():
    from tabpwa.config_loader import Config
    from tabpwa.helicity_angle import (chain_angular_table, evaluate_table,
                                       decay_chain_to_tree, amplitude)

    cfg = Config('tests/config_amp.yml')
    ch = [cc for cc in cfg.full_decay.chains if 'rhoA' in str(cc)][0]
    tbl = chain_angular_table(ch)
    tree = decay_chain_to_tree(ch)
    rng = np.random.default_rng(7)
    worst = 0.0
    for wi, row in enumerate(tbl['waves']):
        lt, lls = row['proj']
        for _ in range(15):
            ang = {v: (0.0, 0.0) for v in range(tbl['n_vertices'])}
            ph2 = rng.uniform(0, 2 * math.pi)
            ang[1] = (0.0, rng.uniform(0.2, math.pi - 0.2))
            ang[2] = (ph2, rng.uniform(0.2, math.pi - 0.2))
            A = amplitude(tree, row['ls'], ang, lt, lls)
            vals = [(ang[v][0] if k == 'phi' else ang[v][1])
                    for (v, k) in tbl['variables']]
            Amat = evaluate_table(tbl, vals)[wi]
            worst = max(worst, abs(A - Amat))
    assert worst < 1e-12


def test_angular_model_combines_all_chains():
    """config_amp: all chains merge into one phi-first gauge layout with a
    global basis; every entry reproduces amplitude() numerically."""
    from tabpwa.config_loader import Config
    from tabpwa.helicity_angle import (angular_model, evaluate_model,
                                       decay_chain_to_tree, amplitude)

    cfg = Config('tests/config_amp.yml')
    chains = list(cfg.full_decay.chains)
    models = angular_model(chains)
    assert len(models) == 1
    key = next(iter(models))
    model = models[key]
    assert model['variables'] == [(2, 'phi'), (1, 'theta'), (2, 'theta')]
    assert model['n_chains'] == len(chains)
    assert len(model['entries']) == 62
    assert len(model['basis']) == 19

    rng = np.random.default_rng(71)
    worst = 0.0
    for _ in range(40):
        e = model['entries'][int(rng.integers(len(model['entries'])))]
        ch = chains[e['chain']]
        tree = decay_chain_to_tree(ch)
        ang = {0: (0.0, 0.0), 1: (0.0, 0.0), 2: (0.0, 0.0)}
        th1 = rng.uniform(0.2, math.pi - 0.2)
        th2 = rng.uniform(0.2, math.pi - 0.2)
        ph2 = rng.uniform(0, 2 * math.pi)
        ang[1] = (0.0, th1)
        ang[2] = (ph2, th2)
        A = amplitude(tree, e['ls'], ang, e['proj'][0], e['proj'][1])
        vals = [(ang[v][0] if k == 'phi' else ang[v][1])
                for (v, k) in model['variables']]
        idx = model['entries'].index(e)
        Amat = evaluate_model(model, vals)[idx]
        worst = max(worst, abs(A - Amat))
    assert worst < 1e-12


def test_angle_formula_mode_option():
    """Config option angle_formula: 'helicity' (default) / 'cache'."""
    import copy
    import yaml
    from tabpwa.config_loader import Config, load_config

    base = yaml.safe_load(open('tests/config_amp.yml'))
    assert Config(copy.deepcopy(base)).angle_formula_mode == 'helicity'
    d = copy.deepcopy(base)
    d['angle_formula'] = 'cache'
    assert Config(d).angle_formula_mode == 'cache'
    d = copy.deepcopy(base)
    d['angle_formula'] = 'nope'
    with pytest.raises(ValueError):
        Config(d)


def test_compare_to_cache_all_matched():
    from tabpwa.config_loader import Config
    from tabpwa.helicity_angle import compare_to_cache

    cfg = Config('tests/config_amp.yml')
    rows, summary = compare_to_cache(list(cfg.full_decay.chains),
                                     verbose=False)
    assert summary['rows_found'] == 62
    assert summary['unmatched'] == 0


def test_build_single_index_modes_equivalent_config_amp():
    """config_amp (B→4π): helicity-mode build_single_index reproduces the
    predefined cache-mode index arrays (matrix/angle basis identical)."""
    import copy
    from tabpwa.config_loader import Config

    base = {'angle_formula': 'cache'}
    d = {'angle_formula': 'cache'}
    # reload with explicit cache & helicity
    c_h = Config(copy.deepcopy(Config('tests/config_amp.yml').dic) | {'angle_formula': 'helicity'})
    c_c = Config(copy.deepcopy(Config('tests/config_amp.yml').dic) | {'angle_formula': 'cache'})
    rh = c_h.build_single_index()
    rc = c_c.build_single_index()
    assert rh['matrix_angle'].shape == rc['matrix_angle'].shape
    assert np.allclose(rh['matrix_angle'], rc['matrix_angle'], atol=1e-10)
    assert np.array_equal(rh['angle_k'], rc['angle_k'])
    assert np.allclose(rh['angle_b'], rc['angle_b'])
    assert np.array_equal(rh['angle_index'], rc['angle_index'])
    assert np.array_equal(rh['bw_order'], rc['bw_order'])
    assert np.array_equal(rh['fl_order'], rc['fl_order'])


def test_amplitude_vectorized_matches_scalar():
    """numpy amplitude_vectorized equals the scalar amplitude (config_pwa
    J/ψ→MI→ππη chains, both top helicities)."""
    from tabpwa.config_loader import Config
    from tabpwa.helicity_angle import (amplitude_vectorized, tree_vertices,
                                       decay_chain_to_tree,
                                       decay_chain_ls_sets)

    cfg = Config('tests/config_pwa.yml')
    rng = np.random.default_rng(7)
    nv0 = None
    for ch in cfg.full_decay.chains:
        waves = list(itertools.product(*decay_chain_ls_sets(ch)))
        if not waves:
            continue
        tree = decay_chain_to_tree(ch)
        nv = len(tree_vertices(tree))
        nv0 = nv if nv0 is None else nv0
        for wave in waves:
            for lam in (1, -1):
                N = 60
                th = rng.uniform(0.2, math.pi - 0.2, size=(N, nv))
                ph = rng.uniform(-math.pi, math.pi, size=(N, nv))
                V = amplitude_vectorized(tree, wave, lam, (0, 0, 0), ph, th)
                worst = 0.0
                for i in range(N):
                    ang = {v: (float(ph[i, v]), float(th[i, v]))
                           for v in range(nv)}
                    a = amplitude(tree, wave, ang, lam, (0, 0, 0))
                    worst = max(worst, abs(a - V[i]))
                assert worst < 1e-12


def test_cg_treats_an_out_of_range_projection_as_zero():
    """`|m| > j` is ZERO, not a `None`.

    The parity filter alone let an out-of-range projection through — `J3 - M3`
    is even there too — and `_lf(J3 - M3) = _lf(-2)` returned None, which
    surfaced as `TypeError: unsupported operand type(s) for +: 'NoneType' and
    'float'`.  The first two calls are the two shapes a `(l=1, s=0)` wave
    actually makes (phi -> mu+ mu- with both muons declared `P: -1`: `cg1` at
    the phi vertex, `cg2` at the top), and both CRASHED on the previous code.
    """
    assert cg(Fraction(1, 2), Fraction(1, 2), Fraction(1, 2),
              Fraction(1, 2), 0, 1) == 0.0
    assert cg(1, 0, 0, -1, 1, -1) == 0.0
    assert cg(1, 1, 1, 0, 0, 1) == 0.0
    assert cg(1, 2, 1, 0, 1, 2) == 0.0


def test_canonical_variables_follow_the_topology():
    """A spinless top has no external frame anchor: the global azimuth is
    gauged away, and the ONE column that changes is the sibling's.

    Measured by rotating events globally: ``theta_v`` is invariant for ``v>=1``;
    a vertex whose PARENT is the top has a FRAME-DEPENDENT phi, a deeper one an
    INVARIANT phi.  Dropping ``phi_1`` (the gauge) therefore adds it to its
    SIBLING's phi, and nothing else: ``B -> R1 R2`` has one such column,
    ``B -> R1 a, R1 -> R2 b`` has none.  A spinning top is anchored by the beam:
    every phi is physical and kept raw.
    """
    from types import SimpleNamespace

    from tabpwa.helicity_angle import (canonical_variables, phi_mix_for_chain,
                                       vertex_parents)
    from tabpwa.config_loader import Config

    def chain(seq):
        return SimpleNamespace(
            top=seq[0][0],
            decays=[SimpleNamespace(core=SimpleNamespace(name=c),
                                    outs=[SimpleNamespace(name=o) for o in outs])
                    for c, outs in seq])

    # the LAYOUT is topology-independent
    assert canonical_variables(3, top_j0=True) == \
        [(2, 'phi'), (1, 'theta'), (2, 'theta')]
    assert canonical_variables(4, top_j0=True) == \
        [(2, 'phi'), (3, 'phi'), (1, 'theta'), (2, 'theta'), (3, 'theta')]
    assert canonical_variables(2, top_j0=True) == [(1, 'theta')]
    # a spinning top keeps every vertex's angles, phi block first
    assert canonical_variables(3, top_j0=False) == \
        [(0, 'phi'), (1, 'phi'), (2, 'phi'),
         (0, 'theta'), (1, 'theta'), (2, 'theta')]

    # the phi-sum COLUMN, per topology
    sib3 = chain([('B', ['R1', 'R2']), ('R1', ['a', 'b']), ('R2', ['c', 'd'])])
    assert vertex_parents(sib3) == [-1, 0, 0]
    assert phi_mix_for_chain(sib3, True) == 0        # phi_1 + phi_2
    nest3 = chain([('B', ['R1', 'a']), ('R1', ['R2', 'b']), ('R2', ['c', 'd'])])
    assert vertex_parents(nest3) == [-1, 0, 1]
    assert phi_mix_for_chain(nest3, True) == -1      # deeper phi alone
    one = chain([('B', ['R1', 'a']), ('R1', ['b', 'c'])])
    assert phi_mix_for_chain(one, True) == -1        # one first-level vertex
    # nv=4: the top splits into R1 AND R2, R1 -> R3; the SUM lands on vertex 3's
    # column (index 1), NOT on the first phi column
    sib4 = chain([('B', ['R1', 'R2']), ('R1', ['R3', 'x']),
                  ('R3', ['a', 'b']), ('R2', ['c', 'd'])])
    assert vertex_parents(sib4) == [-1, 0, 1, 0]
    assert phi_mix_for_chain(sib4, True) == 1        # phi_1 + phi_3
    assert phi_mix_for_chain(sib4, False) == -1      # spinning top: raw

    # a repeated core NAME is consumed from a per-name queue, like
    # decay_chain_to_tree — the last index is NOT the parent
    rep = chain([('B', ['rho', 'rho']), ('rho', ['a', 'b']),
                 ('rho', ['c', 'd'])])
    assert vertex_parents(rep) == [-1, 0, 0]

    # the shipped 4pi fixture: one sibling topology beside two nested ones
    cfg = Config("tests/config_angle.yml")
    chains = {int(cfg.topo_index[ch.topo_id()]): ch
              for _, ch in cfg.full_decay.get_partial_waves()}
    mixes = {t: phi_mix_for_chain(ch, True) for t, ch in chains.items()}
    assert mixes[0] == 0 and mixes[1] == -1 and mixes[2] == -1
