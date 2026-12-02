"""Decay-tree interpretation.

Turns the raw ``decay:`` / ``particle:`` declarations into an object: the
decay structure, the resonance-resolved chains, and the stable topology
index.

:class:`DecayTree` is a pure value object built from the declarations only —
it depends on neither the kernel config, nor the parameter surface, nor any
backend.  :class:`~tabpwa.config_loader.Config` composes it and keeps the
legacy attribute names (``full_decay``, ``decay_struct``, ``topo_index``, …)
as aliases for backward compatibility.
"""
import itertools
import math

from .particle_model import build_particle

__all__ = [
    "Particle", "Decay", "DecayChain", "DecayGroup",
    "DecayTree", "build_decay_struct", "get_decay_chains",
    "build_decay_chains", "get_topo_index", "replace_chain",
    "ls_selector_qr",
]


class Particle:
    def __init__(self, name, **kwargs):
        self.name = name
        self._decays = []
        for k, v in kwargs.items():
            setattr(self, k, v)
        if not hasattr(self, 'display'):
            from tabpwa.utils import fmt_particle
            self.display = fmt_particle(name, full=True)

    def add_decay(self, decay):
        """Register a Decay in this particle if no identical decay exists."""
        out_names = tuple(o.name for o in decay.outs)
        for d in self._decays:
            if tuple(o.name for o in d.outs) == out_names:
                return  # already registered
        self._decays.append(decay)

    def __str__(self):
        return self.name


class Decay:
    def __init__(self, core, outs, **kwargs):
        self.core = core
        self.outs = outs
        core.add_decay(self)
        for k, v in kwargs.items():
            setattr(self, k, v)

    def get_ls_list(self):
        """``[(l, s)]`` for this vertex — ``s`` may be half-integral.

        The spins are read through :func:`~tabpwa.helicity_angle.to_spin`, so
        ``J: "1/2"`` works: ``s`` steps by 1 from ``|jb-jc|`` (a half-integer
        when the daughters' spins differ by an odd number of halves) and the
        ORBITAL ``l`` is an integer in ``[ceil|ja-s|, floor(ja+s)]``.  For
        integer spins every bound is integral and the list is exactly the old
        ``range(int|ja-s|, int(ja+s)+1)``.

        ``ls_selector: qr`` (the decay kwarg, i.e. the dict inside the decay
        entry) keeps only an INDEPENDENT LS basis — see
        :func:`ls_selector_qr` — which removes the ``g_ls`` directions that are
        flat in the helicity amplitudes.
        """
        # `p_break` and `ls_selector` are CONSTRUCTION-time kwargs (`Decay` is
        # built from the config and never mutated), so one cache per object is
        # enough; a selected list costs a small QR to build.
        cached = getattr(self, "_ls_list_cache", None)
        if cached is not None:
            return cached
        from tabpwa.helicity_angle import to_spin

        ja = to_spin(self.core.J)
        jb = to_spin(self.outs[0].J)
        jc = to_spin(self.outs[1].J)
        pa = getattr(self.core, "P", None)
        pb = getattr(self.outs[0], "P", None)
        pc = getattr(self.outs[1], "P", None)
        ls_list = []
        s = abs(jb - jc)
        while s <= jb + jc:
            lo = math.ceil(float(abs(ja - s)))
            hi = math.floor(float(ja + s))
            for l in range(lo, hi + 1):
                if not getattr(self, "p_break", False):
                    if (pa is not None and pb is not None and pc is not None):
                        if l % 2 == (1 if pa * pb * pc == 1 else 0):
                            continue
                # keep INTEGRAL s as an int: the wave names are built from
                # these tuples and a shipped config's metadata must not move
                ls_list.append((l, int(s) if s.denominator == 1 else s))
            s += 1
        selector = getattr(self, "ls_selector", None)
        if selector is not None:
            name = str(selector).strip().lower()
            if name != "qr":
                raise ValueError(
                    f"ls_selector {selector!r}: only 'qr' is supported (the "
                    "QR pivot columns of the LS -> helicity matrix)")
            ls_list = ls_selector_qr(self, ls_list)
        self._ls_list_cache = ls_list
        return ls_list

    def get_ls_names(self):
        prefix = str(self).replace("+", ".")
        ret = []
        for i in range(len(self.get_ls_list())):
            ret.append(f"{prefix}_g_ls_{i}")
        return ret

    def __str__(self):
        return f"{self.core}->" + "+".join([str(i) for i in self.outs])


def ls_selector_qr(decay, ls_list):
    """An INDEPENDENT ``(l, s)`` basis for *decay* (TFPWA's ``ls_selector: qr``).

    The LS -> helicity matrix is

        M[(l,s),(λb,λc)] = sqrt((2l+1)/(2Ja+1))
                           * <Jb λb; Jc -λc | s δ> * <l 0; s δ | Ja δ>,

    ``δ = λb - λc`` (the pre-factor of ``g_ls`` in the amplitude).  Its RANK is
    the number of independent helicity amplitudes, so an LS pair beyond it is a
    FLAT direction in ``g_ls`` — a fit parameter that cannot be measured.  The
    QR's pivot columns (the first nonzero of each row of R, TFPWA's selection)
    are such a basis; they are returned in the ORIGINAL (ascending) LS order,
    so the kept ``g_ls_i`` names are a stable subsequence.

    The helicity list is the daughters' combinations with ``|λb-λc| <= Ja``
    (one of ``±(λb,λc)`` unless ``p_break``), exactly the set the amplitude
    sums over.  A daughter's ``spins`` (an EXTERNAL-state declaration) narrows
    it only for a LEAF daughter, matching the amplitude; an all-zero matrix (a
    coupling forbidden outright) returns an EMPTY list, so the decay is refused
    instead of carrying a dead parameter.
    """
    import math

    import numpy as np

    from tabpwa.helicity_angle import cg, helicity_values, to_spin

    ja = to_spin(decay.core.J)
    jb = to_spin(decay.outs[0].J)
    jc = to_spin(decay.outs[1].J)

    def _spins(p):
        # `spins` is an EXTERNAL-state declaration: the amplitude honours it for
        # a LEAF daughter (and the top), not for an internal one, so the row set
        # here must match that reachable space
        return (getattr(p, "spins", None)
                if not getattr(p, "_decays", None) else None)

    hel = []
    for lb in helicity_values(jb, _spins(decay.outs[0])):
        for lc in helicity_values(jc, _spins(decay.outs[1])):
            if abs(lb - lc) > ja:
                continue
            if not getattr(decay, "p_break", False) and (-lb, -lc) in hel:
                continue
            hel.append((lb, lc))
    if not hel:
        return []                      # a coupling forbidden outright
    if not ls_list:
        return []
    m = np.zeros((len(hel), len(ls_list)), dtype=float)
    for i, (lb, lc) in enumerate(hel):
        delta = lb - lc
        for j, (l, s) in enumerate(ls_list):
            m[i, j] = (math.sqrt((2 * l + 1) / (2 * ja + 1))
                       * cg(jb, lb, jc, -lc, s, delta)
                       * cg(l, 0, s, delta, ja, delta))
    # TFPWA's selection: the pivot column of each row of R (the first nonzero),
    # i.e. the FIRST independent columns in the LS order.  A full-rank basis
    # (the usual case) keeps every pair; only m < n (or a rank-deficient CG
    # matrix, e.g. a photon's restricted helicities) drops the tail.
    _q, r = np.linalg.qr(m)
    scale = float(np.abs(r).max()) if r.size else 1.0
    tol = max(m.shape) * np.finfo(float).eps * max(scale, 1.0)
    keep = []
    for i in range(r.shape[0]):
        nz = np.flatnonzero(np.abs(r[i]) > tol)
        if nz.size:
            keep.append(int(nz[0]))
    return [ls_list[i] for i in sorted(set(keep))]


class DecayChain:
    def __init__(self, decays):
        self.decays = decays
        decay_particles = [i.core.name for i in self.decays]
        out_particles = []
        for i in self.decays:
            for j in i.outs:
                out_particles.append(j.name)
        self.finals = [i for i in out_particles if i not in decay_particles]
        self.top = [i for i in decay_particles if i not in out_particles][0]
        self.inner = [i for i in out_particles if i in decay_particles]

    def get_ls_combination(self):
        ls_lists = [i.get_ls_list() for i in self.decays]
        return list(itertools.product(*ls_lists))

    def get_gls_combination(self):
        ls_lists = [i.get_ls_names() for i in self.decays]
        total = str(self).replace("+", ".") + "_total_0"
        ret = list(itertools.product([total], *ls_lists))
        return ret

    def get_topo_map(self):
        """``{particle name: [final states underneath]}``, filled bottom-up.

        A chain that cannot be resolved raises instead of hanging: the map
        grows only from decays whose outputs are already known, so one decay
        whose output is neither a declared final nor produced by a
        sub-decay leaves every pass adding nothing — that used to spin
        forever in this ``while``.
        """
        topo_map = {k: [k] for k in self.finals}
        while self.top not in topo_map:
            added = False
            for j in self.decays:
                if j.core.name in topo_map:
                    continue
                if all([k.name in topo_map for k in j.outs]):
                    tmp = []
                    for k in j.outs:
                        tmp += topo_map[k.name]
                    topo_map[j.core.name] = tmp
                    added = True
            if not added:
                stuck = []
                for j in self.decays:
                    if j.core.name in topo_map:
                        continue
                    missing = [k.name for k in j.outs if k.name not in topo_map]
                    stuck.append("%s -> %s (unresolved: %s)" % (
                        j.core.name, "+".join(k.name for k in j.outs),
                        ", ".join(missing) or "-"))
                raise ValueError(
                    "decay chain has no resolvable topology: "
                    + "; ".join(stuck)
                    + ".  Finals are %s; every decay output must be a "
                      "declared final or produced by a sub-decay (a decay "
                      "whose output is neither can never be resolved)"
                      % list(self.finals))
        return topo_map

    def topo_id(self):
        topo_map = self.get_topo_map()
        topo_id = tuple(sorted([tuple(sorted(topo_map[i])) for i in self.inner]))
        return topo_id

    def __str__(self):
        names = [str(i) for i in self.decays]
        return "".join(names)


class DecayGroup:
    def __init__(self, chains):
        self.chains = chains

    def __iter__(self):
        return iter(self.chains)

    def get_partial_waves(self):
        """``[((ls, ...), chain), ...]`` for every admissible wave.

        A SINGLE chain may admit none — a declared vertex can violate angular
        momentum (a spin-1/2 core decaying to two scalars needs ``l = 1/2``),
        and the declaration-only tree still builds, which
        ``tests/test_decay_tree.py`` pins.  A config where NO chain admits a
        wave is unusable, and that used to surface as
        ``ValueError: need at least one array to stack`` from
        ``build_from_groups``: it is refused HERE, naming the vertex.
        """
        ret = []
        dead = []
        for i in self.chains:
            combos = i.get_ls_combination()
            if not combos:
                for d in i.decays:
                    if not d.get_ls_list():
                        dead.append(str(d))
                        break
            for j in combos:
                ret.append((j, i))
        if not ret and dead:
            raise ValueError(
                f"no admissible partial wave: decay {dead[0]} has no allowed "
                f"(l, s) combination — check the spins and parities of the "
                f"vertex (a HALF-INTEGER core decaying to two spin-0 daughters "
                f"has s=0 and needs l=1/2, which does not exist)")
        return ret

    def get_partial_waves_params(self):
        ret = []
        for i in self.chains:
            for j in i.get_gls_combination():
                ret.append(j)
        return ret


def replace_chain(chain, res, res2):
    ret = []
    for decay in chain:
        core = res2 if decay[0] == res else decay[0]
        outs = [res2 if i == res else i for i in decay[1]]
        ret.append((core, outs, *decay[2:]))
    return ret


def build_decay_struct(decay, top, finals):
    # loop to find the chains that top -> a + b, a-> ..., b -> ...
    # filter with finals
    def get_sub_decays(dic, top):
        if top not in dic:
            return [[]]
        res_decay = dic[top]
        if not isinstance(res_decay[0], list):
            res_decay = [res_decay]

        ret = []
        for i in res_decay:
            outs = [j for j in i if isinstance(j, str)]
            kwargs_list = [k for k in i if isinstance(k, dict)]
            kwargs = {}
            for kw in kwargs_list:
                kwargs.update(kw)
            outdecay = [get_sub_decays(dic, outi) for outi in outs]
            for prod in itertools.product(*outdecay):
                table = [(top, outs, kwargs)]
                for i in prod:
                    table += i
                ret.append(table)

        return ret

    return get_sub_decays(decay, top)


def get_decay_chains(decay_struct, res_map):
    ret = []
    for decay_chain in decay_struct:
        used_res = []
        for i in decay_chain:
            if i[0] not in used_res:
                used_res.append(i[0])
            for j in i[1]:
                if j not in used_res:
                    used_res.append(j)
        combinations = []
        replace_res = []
        for j in used_res:
            if isinstance(res_map[j], list):
                combinations.append(res_map[j])
                replace_res.append(j)

        for c in itertools.product(*combinations):
            tmp = decay_chain
            for ci, ji in zip(c, replace_res):
                tmp = replace_chain(tmp, ji, ci)
            ret.append(tmp)
    return ret


def build_decay_chains(lst, dic):
    all_particles = []
    for i in lst:
        for j in i:
            if j[0] not in all_particles:
                all_particles.append(j[0])
            for k in j[1]:
                if k not in all_particles:
                    all_particles.append(k)
    particles = {}
    for k in all_particles:
        particles[k] = Particle(k, **dic[k])
        particles[k]._model = build_particle(k, **dic[k])
        particles[k]._model.register_parent(particles[k])
    ret = []
    for i in lst:
        tmp = []
        for j in i:
            tmp.append(Decay(particles[j[0]], [particles[k] for k in j[1]], **j[2]))
        chain = DecayChain(tmp)
        ret.append(chain)
    return DecayGroup(ret)


def get_topo_index(decay):
    topo_id = {}
    for i in decay.chains:
        tmp = i.topo_id()
        if tmp not in topo_id:
            topo_id[tmp] = len(topo_id)
    return topo_id


def symmetry_factors(data_spec):
    """``(n_perm, n_cp, n_blocks, identical_groups, cp_groups)`` from the
    config ``data`` section.  Each identical group of size ``g`` contributes
    ``g!`` permutations; a declared CP map contributes a second (conjugate)
    copy -> ``n_blocks = n_perm * n_cp``.
    """
    data = data_spec or {}
    id_groups = [list(g) for g in (data.get("identical_particles") or [])]
    cp_groups = [list(g) for g in (data.get("cp_particles") or [])]
    n_perm = 1
    for g in id_groups:
        n_perm *= math.factorial(len(g))
    n_cp = 2 if cp_groups else 1
    return n_perm, n_cp, n_perm * n_cp, id_groups, cp_groups


def block_column_orders(finals, id_groups=(), cp_groups=()):
    """Column orders for the identical permutations x CP blocks.

    Returns ``[(order, is_cp), ...]``: ``momenta[:, order]`` gives that
    block's configuration; ``is_cp`` marks a CP block (conjugate columns +
    reversed 3-momentum).  Order is arbitrary (all blocks share one ``ck``).
    """
    idx = {f: j for j, f in enumerate(finals)}
    n = len(finals)
    group_cols = [[idx[g] for g in grp] for grp in (id_groups or [])]
    if group_cols:
        perms = []
        for combo in itertools.product(*[list(itertools.permutations(c))
                                         for c in group_cols]):
            order = list(range(n))
            for cols, perm in zip(group_cols, combo):
                for dst, src in zip(cols, perm):
                    order[dst] = src
            perms.append(tuple(order))
    else:
        perms = [tuple(range(n))]

    cp_col = None
    if cp_groups:
        cp_col = list(range(n))
        for pair in cp_groups:
            ia, ib = idx[pair[0]], idx[pair[1]]
            cp_col[ia], cp_col[ib] = ib, ia

    blocks = [(p, False) for p in perms]
    if cp_col is not None:
        for p in perms:
            blocks.append((tuple(cp_col[p[i]] for i in range(n)), True))
    return blocks


class DecayTree:
    """The decay/particle declarations as a pure value object.

    Built from the raw ``decay`` spec and ``particle`` spec only; it holds the
    structural view (``struct``), the resolved chains (``full``) and the
    stable topology index.
    """

    def __init__(self, decay_spec, particle_spec, data_spec=None):
        self.decay_spec = decay_spec
        self.particle_spec = particle_spec
        self.data = dict(data_spec or {})
        self.top = particle_spec["$top"]
        self.finals = list(particle_spec["$finals"])

        self.struct = build_decay_struct(decay_spec, self.top, self.finals)
        # intermediate structural chain specs are not kept on the object:
        # `struct` is the structural view, `full` the resolved chains.
        struct_chains = get_decay_chains(self.struct, particle_spec)
        self.full = build_decay_chains(struct_chains, particle_spec)

        self.n_decay = len(self.struct[0])
        self.n_res = self.n_decay - 1
        self.n_angles = 2 * self.n_decay
        if particle_spec[self.top]["J"] == 0:
            self.n_angles = self.n_angles - 3  # 3d rotation is not needed
        self.topo_index = self._build_topo_from_struct()
        self.n_topo = len(self.topo_index)

        # name -> topo nodes: leaf grouping of every structural decay
        # name (build-time only; `topo_name_from_index` inverts this).
        self.topo_nodes = {
            name: tuple(sorted(set(self._node_leaves(name))))
            for name in self.decay_spec
            if name not in self.finals and name != self.top}

        # decay-symmetry declarations (data section): identical-particle
        # permutations x CP duplicate the event rows.
        (self.n_perm, self.n_cp, self.n_blocks,
         self.identical_groups, self.cp_groups) = symmetry_factors(self.data)

    # -- queries ---------------------------------------------------------
    def partial_waves(self):
        """``(ls, chain)`` pairs over every resonance-resolved chain."""
        return self.full.get_partial_waves()

    def block_orders(self):
        """``[(column order, is_cp), ...]`` for the declared blocks."""
        return block_column_orders(self.finals, self.identical_groups,
                                   self.cp_groups)

    # -- display (particle / decay-chain labels) -------------------------
    def name_display_map(self):
        """Map particle config names to display names.

        Covers every particle appearing in a chain (as a decay core or an
        out).  Values with the same display merge naturally (e.g. ``rhoA``
        and ``rhoB`` both map to the same label).
        """
        seen = {}
        for chain in self.full.chains:
            for decay in chain.decays:
                p = decay.core
                if p.name not in seen:
                    seen[p.name] = p.display
                for out in decay.outs:
                    if out.name not in seen:
                        seen[out.name] = out.display
        return seen

    def display_decay(self, decay):
        """LaTeX display string for a decay: ``parent -> child1 child2``."""
        parent = decay.core.display
        children = [o.display for o in decay.outs]
        return rf"{parent} \to {children[0]}\,{children[1]}"

    def display_chain(self, chain):
        """LaTeX display string for an entire decay chain."""
        parts = [self.display_decay(d) for d in chain.decays]
        return r" \quad ".join(parts)

    def _build_topo_from_struct(self):
        """Stable topology index over ``struct`` structural paths.

        The topology axis is enumerated from the DECAY STRUCTURE (all final
        pairings declared in ``decay:`` — including pairings that currently
        have no resonance candidates), not from the resonance-resolved
        chains.  Every structure path gets a fixed slot, so later adding a
        resonance to another pairing does not renumber the existing
        topologies and does not break the built data/kernel indices.

        A path is keyed by the canonical final-partition of its inner cores
        (identical to ``DecayChain.topo_id()``).  As a safety net, if a
        chain topology is not covered by the structural enumeration the
        previous chain-derived map is returned unchanged.
        """
        struct_keys = []
        for path in self.struct:
            outs_all = {}
            for p, outs, _kw in path:
                outs_all[p] = list(outs)

            def _leaves(n):
                if n not in outs_all:
                    return [n]
                out = []
                for o in outs_all[n]:
                    out += _leaves(o)
                return out

            cores = [p for p in outs_all if p != self.top]
            key = tuple(sorted(tuple(sorted(_leaves(c))) for c in cores))
            if key not in struct_keys:
                struct_keys.append(key)
        struct_map = {k: i for i, k in enumerate(struct_keys)}

        # all chain topologies must be covered by the structural paths
        chain_keys = {ch.topo_id() for ch in self.full.chains}
        if not chain_keys.issubset(struct_map):
            return get_topo_index(self.full)
        return struct_map

    def _node_leaves(self, name):
        """Final-state leaves of one declared decay node / pairing label.

        Shared walker behind :meth:`topo_index_from_name` /
        :meth:`topo_name_from_index`; *name* is a key of ``decay_spec``
        (a final name is its own single leaf).
        """
        d = self.decay_spec
        finals = set(self.finals)

        def _outs_of(n):
            entry = d.get(n)
            if entry is None:
                return []
            if not isinstance(entry, list):
                entry = [entry]
            outs = []
            for item in entry:
                if isinstance(item, str):
                    outs.append(item)
                elif isinstance(item, (list, tuple)):
                    outs += [k for k in item if isinstance(k, str)]
            return outs

        def _leaves(n):
            if n in finals:
                return [n]
            out = []
            for o in _outs_of(n):
                out += _leaves(o)
            return out

        return _leaves(name)

    def topo_index_from_name(self, name):
        """Topology slot of structural decay-section name(s).

        *name* may be a single intermediate pairing label (e.g. ``'pipeta'``)
        or a *list* of the internal core labels of a chain (for models with
        any number of decays, e.g. B→4π ``['rhoA', 'rhoB']``).  The slot is
        found by combining the nodes (``topo_nodes``, name → leaf grouping)
        of those names and matching against ``self.topo_index``.  Raises
        KeyError if nothing matches.
        """
        names = [name] if isinstance(name, str) else list(name)
        try:
            key = tuple(sorted(self.topo_nodes[nm] for nm in names))
        except KeyError as exc:
            raise KeyError(
                f"unknown decay name {exc} in {names!r}; known: "
                f"{sorted(self.topo_nodes)}") from None
        if key in self.topo_index:
            return self.topo_index[key]
        raise KeyError(
            f"no topology for decay names {names!r} (key {key}); "
            f"available: {self.topo_index}")

    def topo_name_from_index(self, index):
        """Structural name(s) of a topology slot — inverts
        :meth:`topo_index_from_name` by reversing ``topo_nodes``
        (name → nodes) into nodes → name.

        Returns the single intermediate pairing label (``'pipeta'``) when
        the topology groups one core, else the list of core labels
        (``['rhoA', 'rhoB']``).  Raises KeyError for an unknown slot or
        when a node grouping matches no declared decay name.
        """
        inv = {slot: key for key, slot in self.topo_index.items()}
        if index not in inv:
            raise KeyError(f"no topology slot {index!r}; available: "
                           f"{sorted(inv)}")
        nodes_to_names = {}
        for name, nodes in self.topo_nodes.items():
            nodes_to_names.setdefault(nodes, []).append(name)
        labels, used = [], set()
        for group in inv[index]:
            for nm in nodes_to_names.get(group, ()):
                if nm not in used:
                    labels.append(nm)
                    used.add(nm)
                    break
        if len(labels) != len(inv[index]):
            missing = [g for g in inv[index]
                       if not nodes_to_names.get(g)]
            raise KeyError(
                f"topology slot {index!r}: node grouping(s) {missing} "
                f"match no declared decay name")
        return labels[0] if len(labels) == 1 else labels
