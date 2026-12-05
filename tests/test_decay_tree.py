"""DecayTree: standalone decay-tree value object + Config composition."""

import inspect
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

CONFIG = os.path.join(ROOT, "tests", "config_pwa.yml")


def test_config_composes_a_decay_tree():
    from tabpwa.config_loader import Config
    from tabpwa.decay_tree import DecayTree

    c = Config(CONFIG)
    assert isinstance(c.decay_tree, DecayTree)
    # legacy attribute names are aliases of the tree's data
    assert c.full_decay is c.decay_tree.full
    assert c.decay_struct is c.decay_tree.struct
    assert c.topo_index is c.decay_tree.topo_index
    assert c.n_topo == c.decay_tree.n_topo
    assert c.n_decay == c.decay_tree.n_decay
    assert c.n_res == c.decay_tree.n_res
    assert c.finals == c.decay_tree.finals


def test_decay_tree_builds_from_declarations_only():
    from tabpwa.config_loader import Config, load_config
    from tabpwa.decay_tree import DecayTree

    dic = load_config(CONFIG)
    tree = DecayTree(dic["decay"], dic["particle"])
    c = Config(CONFIG)
    assert tree.topo_index == c.topo_index
    assert len(tree.partial_waves()) == len(c.full_decay.get_partial_waves())
    assert tree.topo_index_from_name("pipi") == c.topo_index_from_name("pipi")


def test_decay_classes_reexported_for_compat():
    from tabpwa.config_loader import Particle, Decay, DecayChain, DecayGroup
    from tabpwa import decay_tree

    assert Particle is decay_tree.Particle
    assert Decay is decay_tree.Decay
    assert DecayChain is decay_tree.DecayChain
    assert DecayGroup is decay_tree.DecayGroup


def test_decay_tree_module_is_leaf():
    """decay_tree must not import config_loader (layering stays acyclic)."""
    import ast

    from tabpwa import decay_tree

    mods = []
    for node in ast.walk(ast.parse(inspect.getsource(decay_tree))):
        if isinstance(node, ast.ImportFrom) and node.module:
            mods.append(node.module)
        elif isinstance(node, ast.Import):
            mods += [a.name for a in node.names]
    assert not any("config_loader" in m for m in mods), mods


def test_decay_tree_display_helpers_are_model_free():
    """Particle / decay-chain labels live on the tree, not on a model."""
    from tabpwa.config_loader import load_config
    from tabpwa.decay_tree import DecayTree

    dic = load_config(CONFIG)
    tree = DecayTree(dic["decay"], dic["particle"])
    names = tree.name_display_map()
    assert names["pip"]                      # non-empty LaTeX label
    chain = tree.full.chains[0]
    assert r"\to" in tree.display_decay(chain.decays[0])
    assert tree.display_chain(chain)


def test_decay_tree_owns_symmetry_declarations():
    """identical/cp declarations are decay information on the tree."""
    from tabpwa.config_loader import load_config
    from tabpwa.decay_tree import DecayTree

    dic = load_config(CONFIG)
    dic["data"] = dict(dic.get("data") or {})
    dic["data"]["identical_particles"] = [["pip", "pim"]]
    dic["data"]["cp_particles"] = [["pip", "pim"]]
    tree = DecayTree(dic["decay"], dic["particle"], dic["data"])

    assert tree.n_perm == 2 and tree.n_cp == 2 and tree.n_blocks == 4
    assert tree.identical_groups == [["pip", "pim"]]
    orders = tree.block_orders()
    assert len(orders) == 4 and sum(is_cp for _, is_cp in orders) == 2


def test_unresolvable_chain_raises_instead_of_hanging():
    """A decay output that is neither a final nor produced by a sub-decay.

    ``get_topo_map`` fills bottom-up; its ``while`` had no progress check, so
    this input (a resonance put in the ``decay:`` section instead of the
    final state) spun forever instead of failing.  The test's real gate is
    that it returns at all.
    """
    from tabpwa.config_loader import load_config
    from tabpwa.decay_tree import DecayTree

    dic = load_config(os.path.join(ROOT, "tests", "config_pwa_gen.yml"))
    dic["decay"]["pipi"] = ["k2"]          # k2 does not decay, eta unreachable

    with pytest.raises(ValueError, match="no resolvable topology"):
        DecayTree(dic["decay"], dic["particle"])


def test_valid_chains_still_resolve():
    """The progress guard must not disturb a well-formed tree."""
    from tabpwa.config_loader import load_config
    from tabpwa.decay_tree import DecayTree

    dic = load_config(os.path.join(ROOT, "tests", "config_pwa_gen.yml"))
    tree = DecayTree(dic["decay"], dic["particle"])
    for chain in tree.full.chains:
        topo = chain.get_topo_map()
        assert chain.top in topo
        assert sorted(topo[chain.top]) == sorted(chain.finals)


def test_permutation_helpers_inverse_and_compose_direction():
    """`inverted_permutation`/`compose_perm` direction on a 3-cycle.

    A 2-cycle is self-inverse, so the pair fixtures cannot distinguish `p`
    from `p^-1`; this pins the convention (destination -> source).
    """
    from tabpwa.decay_tree import compose_perm, inverted_permutation

    p = (1, 2, 0)                       # 0<-1, 1<-2, 2<-0
    inv = inverted_permutation(p)
    assert inv == (2, 0, 1)
    assert compose_perm(p, inv) == (0, 1, 2)
    assert compose_perm(inv, p) == (0, 1, 2)


def _four_body_cfg(identical, cp, photons=False):
    part = {
        "$top": "J", "$finals": ["a", "b", "c", "d"],
        "J": {"J": 1, "P": -1, "mass": 5.0},
        "R1": {"J": 1, "P": -1, "mass": 2.0, "width": 0.2,
               "model": "BWR"},
        "R2": {"J": 1, "P": -1, "mass": 2.0, "width": 0.2,
               "model": "BWR"},
        "a": {"J": 1 if photons else 0.5, "P": 1, "mass": 0.5,
              **({"spins": [-1, 1]} if photons else {"spins": [-0.5, 0.5]})},
        "b": {"J": 1 if photons else 0.5, "P": 1, "mass": 0.5,
              **({"spins": [-1, 1]} if photons else {"spins": [-0.5, 0.5]})},
        "c": {"J": 0.5, "P": -1, "mass": 0.5, "spins": [-0.5, 0.5]},
        "d": {"J": 0.5, "P": -1, "mass": 0.5, "spins": [-0.5, 0.5]},
    }
    return {"amp_model": "pwa",
            "data": {"dat_order": ["a", "b", "c", "d"],
                     **({"identical_particles": identical} if identical else {}),
                     **({"cp_particles": cp} if cp else {})},
            "decay": {"J": [["R1", "R2"]], "R1": ["a", "b"],
                      "R2": ["c", "d"]},
            "particle": part}


def test_composed_block_projection_is_the_same_swap():
    """Every block's helicity slot map is the SAME permutation as its
    momentum order (`p` base, `c∘p` CP), leaf negated for CP.

    Recomputed independently from `external_states()` on a non-commuting
    spinful declaration (identical within groups, CP across them).
    """
    from tabpwa.amp_model import build_amplitude_model

    cfg = _four_body_cfg([["a", "b"], ["c", "d"]],
                         [["a", "c"], ["b", "d"]])
    tree = build_amplitude_model(cfg).decay_tree
    states = tree.external_states()
    idx = {st: i for i, st in enumerate(states)}
    trans = tree.block_transformations()
    assert len(trans) == 8
    for order, is_cp, sig, _sign in trans:
        for i, (lt, leaf) in enumerate(states):
            tgt = tuple((-leaf[order[k]] if is_cp else leaf[order[k]])
                        for k in range(len(leaf)))
            assert sig[i] == idx[(lt, tgt)], (order, is_cp, i)


def test_moved_self_conjugate_spinful_is_refused():
    """A moved SELF-CONJUGATE spinful final (two identical photons under a
    separate CP pair) is still only intensity-conjugate; refuse it."""
    import pytest

    from tabpwa.amp_model import build_amplitude_model

    cfg = _four_body_cfg([["a", "b"]], [["c", "d"]], photons=True)
    with pytest.raises(ValueError, match="SELF-CONJUGATE"):
        build_amplitude_model(cfg).decay_tree.block_transformations()
