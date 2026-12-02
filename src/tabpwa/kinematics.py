"""Index-only description of the momenta → (mass, q, angle) stage.

The compiled row kernel (`cpu._kin`) consumes THIS, not the model: particle
names, decay objects and the spin algebra stay in Python, and what crosses the
boundary is a handful of int arrays — the same shape the C prototype used.

    plan = KinematicsPlan.build(tree)           # from the decay tree only
    rows = KinematicsKernel(plan).rows(momenta) # mass / q / angle

What the plan carries per topology (`tid`, the kernel's block slot):

* ``leaf``   — the chain's final particles, as columns of ``momenta``;
* ``ch0``/``ch1`` — each node's children: ``>= 0`` a LOCAL leaf slot, else
  ``-1 - local_node``;
* ``sub_*``  — each node's subtree members (local slots) to boost entering it,
  also the leaves whose 4-momenta sum to the node's;
* plus the block permutations (identical particles / CP), the angle columns
  (``variables``: vertex + phi/theta) and the output widths.

The plan REFUSES what the kernel does not implement yet, instead of producing a
differently-shaped row: a final with spin (the numpy path appends alignment
Euler columns) and a chain whose decay count differs from the model's.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: the C kernel's fixed scratch (kernels_cpu_kin.c)
MAX_FINALS = 24
MAX_NODES = 24


def needs_alignment_columns(n_active_topo, n_spinful):
    """Does the numpy fill append alignment Euler columns?

    ``pwa_event_data_tree`` sets ``need_align = len(active) > 1 and
    bool(spinful_names)`` and then adds ``3`` columns per spinful final.  A
    single ACTIVE topology never gets them, so a spinful final alone is not a
    reason to refuse — only a spinful final SHARED by several active topologies.
    """
    return bool(n_active_topo > 1 and n_spinful > 0)


@dataclass
class KinematicsPlan:
    n_finals: int
    n_topo: int
    n_decay: int
    n_res: int
    n_comp: int
    n_blocks: int
    cm_boost: bool
    leaf: np.ndarray
    node_first: np.ndarray
    node_count: np.ndarray
    ch0: np.ndarray
    ch1: np.ndarray
    sub_first: np.ndarray
    sub_len: np.ndarray
    sub_slot: np.ndarray
    var_vertex: np.ndarray      # (n_comp,): the vertex a column reads
    var_kind: np.ndarray        # (n_comp,): 0 phi, 1 theta
    phi_mix: np.ndarray         # (n_topo,): phi column reading phi_sibling+phi_1, or -1
    blk_order: np.ndarray
    blk_cp: np.ndarray

    # ── output shapes (the kernel's row layout) ──────────────────────────
    @property
    def n_mass(self):
        return self.n_blocks * self.n_topo * self.n_res

    @property
    def n_q(self):
        return self.n_blocks * self.n_topo * self.n_decay

    @property
    def n_angle_rows(self):
        return self.n_blocks * self.n_topo

    @property
    def n_rows(self):
        return self.n_blocks * self.n_topo

    @classmethod
    def build(cls, model, *, cm_boost=True):
        """Derive the plan from the DECAY TREE (a model is accepted for it).

        Nothing here reads a kernel config: the angle layout is
        ``canonical_variables`` on the tree's vertex count, and the per-topology
        phi-sum column is ``phi_mix_for_chain`` — both tree facts.
        """
        from tabpwa.helicity_angle import (canonical_variables,
                                           decay_chain_leaves,
                                           phi_mix_for_chain, to_spin)
        from tabpwa.momenta_to_angles import _subtree_sets
        from tabpwa.pwa_build import _duck_chain_from_struct, spinful_finals

        tree = getattr(model, "decay_tree", model)
        finals = [str(f) for f in tree.finals]
        nf = len(finals)
        spinful = spinful_finals(tree)
        chains = {}
        for _, chain in tree.full.get_partial_waves():
            chains[tree.topo_index[chain.topo_id()]] = chain
        if needs_alignment_columns(len(chains), len(spinful)):
            raise ValueError(
                "cpu_kin: the row kernel does not produce the alignment Euler "
                f"columns (3 per spinful final) that the numpy fill adds when "
                f"spinful finals {spinful} are shared by "
                f"{len(chains)} active topologies; keep the numpy preprocessor "
                "for this model")
        n_topo = int(tree.n_topo)
        n_res = int(tree.n_res)
        n_decay = int(tree.n_decay)

        leaf, ch0, ch1, sub_first, sub_len, sub_slot = [], [], [], [], [], []
        node_first, node_count = [], []
        for tid in range(n_topo):
            chain = chains.get(tid)
            if chain is None:                     # a declared pairing with no
                chain = _duck_chain_from_struct(tree, tid)    # partial waves
            decays = list(chain.decays)
            if len(decays) != n_decay:
                raise ValueError(
                    f"cpu_kin: topology {tid} has {len(decays)} decays, the "
                    f"model declares n_decay={n_decay}")
            if len(decays) > MAX_NODES or nf > MAX_FINALS:
                raise ValueError(
                    f"cpu_kin: {len(decays)} nodes / {nf} finals exceed the "
                    f"kernel's scratch ({MAX_NODES}/{MAX_FINALS})")
            leaves = [str(o.name) for o in decay_chain_leaves(chain)]
            try:
                leaf_idx = [finals.index(nm) for nm in leaves]
            except ValueError as exc:
                raise ValueError(
                    f"cpu_kin: topology {tid}: chain leaf {exc} is not a "
                    f"final-state column of the config ({finals})") from None
            vmap = {d.core.name: i for i, d in enumerate(decays)}
            if len(leaf_idx) != nf:
                raise ValueError(
                    f"cpu_kin: topology {tid} has {len(leaf_idx)} leaves but "
                    f"the sample has {nf} columns")
            leaf.extend(leaf_idx)
            node_first.append(len(ch0))
            node_count.append(len(decays))
            subtree = _subtree_sets(decays)
            for i, d in enumerate(decays):
                def code(name):
                    if name in vmap:
                        return -1 - vmap[name]
                    return leaves.index(name)
                ch0.append(code(d.outs[0].name))
                ch1.append(code(d.outs[1].name))
                members = []
                # SORTED: `_subtree_sets` returns a SET, whose iteration order
                # moves with PYTHONHASHSEED — the sums would then differ in the
                # last bits between processes (and never match the reference's
                # bit pattern).  A fixed order makes the kernel reproducible.
                for nm in sorted(subtree[d.core.name]):
                    if nm in leaves:
                        members.append(leaves.index(nm))
                    elif nm in vmap:
                        members.append(nf + vmap[nm])
                sub_first.append(len(sub_slot))
                sub_len.append(len(members))
                sub_slot.extend(members)

        # ONE column layout for every topology (a binary tree's vertex count
        # is fixed by its final count); only the phi-sum COLUMN varies.  Both
        # are TREE facts, so no kernel config is involved.
        # the same field the tree used to size `n_angles` (J == 0 -> 2n-3)
        top_j0 = to_spin((tree.particle_spec.get(tree.top) or {})
                         .get("J", 0)) == 0
        variables = canonical_variables(int(n_decay), top_j0=top_j0)
        n_comp = int(len(variables))
        var_vertex = np.asarray([int(v) for v, _k in variables], np.int32)
        var_kind = np.asarray([0 if str(k) == "phi" else 1
                               for _v, k in variables], np.int32)
        # `phi_mix[tid]` is the phi column that reads `phi_sibling + phi_1`
        # (a spinless sibling topology), or -1
        mix = []
        for tid in range(n_topo):
            ch = chains.get(tid) or _duck_chain_from_struct(tree, tid)
            mix.append(phi_mix_for_chain(ch, top_j0=top_j0))
        phi_mix = np.asarray(mix, np.int32)
        if var_vertex.max(initial=-1) >= n_decay:
            raise ValueError("cpu_kin: an angle column names a vertex the "
                             "chains do not have")
        for tid, m in enumerate(phi_mix):
            if m >= n_comp:
                raise ValueError(
                    f"cpu_kin: phi_mix[{tid}] = {m} is outside the {n_comp} "
                    "canonical angle columns")
            if m >= 0 and int(var_kind[m]) != 0:
                raise ValueError(
                    f"cpu_kin: phi_mix[{tid}] = {m} is not a phi column")

        blocks = list(tree.block_orders())
        blk_order = np.asarray([list(o) for o, _cp in blocks], np.int32)
        blk_cp = np.asarray([bool(cp) for _o, cp in blocks], np.int32)

        return cls(
            n_finals=nf, n_topo=n_topo, n_decay=n_decay, n_res=n_res,
            n_comp=n_comp, n_blocks=len(blocks), cm_boost=bool(cm_boost),
            leaf=np.asarray(leaf, np.int32),
            node_first=np.asarray(node_first, np.int32),
            node_count=np.asarray(node_count, np.int32),
            ch0=np.asarray(ch0, np.int32), ch1=np.asarray(ch1, np.int32),
            sub_first=np.asarray(sub_first, np.int32),
            sub_len=np.asarray(sub_len, np.int32),
            sub_slot=np.asarray(sub_slot, np.int32),
            var_vertex=var_vertex, var_kind=var_kind, phi_mix=phi_mix,
            blk_order=blk_order, blk_cp=blk_cp)
