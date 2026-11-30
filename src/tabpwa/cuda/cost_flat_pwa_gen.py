"""Building blocks for a flat ``pwa_gen`` kernel's per-event cost.

There is no general model here and none is possible: the binding resource is a
property of the kernel (and, for some, of the shape), so each kernel declares its
own ``cost_model`` next to itself.  What IS shared is the arithmetic those
declarations are built from — the warp quantisation, the cache footprint, the
sector count, the couple of calibrated constants — and that is all this module
provides.  A new kernel's cost model composes them::

    from tabpwa.backends.cost_model import CostModel
    from tabpwa.cuda.cost_flat_pwa_gen import (
        B_EVENT_TAIL_INST, FP64_DIVIDE_WARP_INST, FP64_SHUFFLE_REDUCE,
        PER_EVENT_IO, flat_dims, warps_packed, warps_per_event)

    def my_kernel_tile(kernel_config):   # e.g. what an s0c/1bw row would use
        n_wave, n_proj = flat_dims(kernel_config)
        ...                            # the kernel's own per-phase counts
        return CostModel(inst, (n_uslot, n_uniq * n_proj) + PER_EVENT_IO,
                         fixed=context_allocs(kernel_config))

THE UNIT.  On a 1:64 part one fp64 warp instruction occupies the pipe for
``32 / fp64_lanes`` cycles whatever fraction of its lanes is active, so a phase
that handles fewer than 32 items still pays a whole warp.  That quantisation is
the entire shape dependence — ``km`` (2 waves, 10 non-zeros) and ``ident``
(4 waves, 20 non-zeros) cost the SAME 79.125 instructions/event and measure
12.78 / 12.81 ns — and it is why a "size" scalar could not rank the leaves.

SCOPE OF THE HELPERS.  Only part of this module is generic.  ``warps_packed``,
``warps_per_event``, ``flat_dims``, ``PER_EVENT_IO``, ``pick_cap`` and the
``CostModel`` class
(which lives in ``tabpwa/backends/cost_model.py``, the shared layer) are true for
any flat kernel; the dedup maps are NOT — ``n_uslot`` / ``n_uniq`` are the
``s0e`` family's (also ``s0c``/``s0f``/``s0g``), while ``gen2``/``1bw``/``fslot``
cache ``bas_cache[ne, n_basis]`` + ``fa_cache[ne, n_wave, n_proj]`` instead, and
the pinned-coefficient cache caches ``Afix[ne, n_wave, n_proj]`` and never reads
the other two per iteration.  So ``s0e_us_walk_sectors`` and the
``(n_uslot, n_uniq*P)`` allocation pair live in the s0e section, and a kernel
with a different decomposition lists its own arrays
(``(n_basis, n_wave * n_proj)`` for a ``bas_cache`` kernel).

MEASURED (ncu ``sm__inst_executed_pipe_fp64.sum``, one 50 k-event launch, cc 12.0)::

    s0e tile    shape (n_wave, n_proj, nnz, uslot, uniq)   fp64 w-i/ev   ns/ev
      prod        26  2  130  48  19                        157.78       23.71
      km           2  3   10   5   2                         79.13       12.78
      ident        4  3   20  10   4                         79.13       12.81
      cp           8  3   40  20   8                         95.08       14.87
      delta_2      4  1   12   3   4                         36.88        7.08
      (``s0e``'s own tile: 162.1 at prod, i.e. +2.7 % on the same body)

    ampcache    shape (n_wave, n_proj)                      fp64 w-i/ev   ns/ev
      prod        26  2                                      28.13        5.84
      cp           8  3                                      13.00        3.18
      km           2  3                                       5.44        2.32

The ampcache is the one leaf whose arithmetic and bytes are the SAME quantity
(one linear contraction per iteration, both ∝ ``n_wave·n_proj``), so its
intensity is shape-invariant at ~15 B/instruction and whether it is
bandwidth-bound is decided by the device's balance point alone.
"""
from math import ceil

import numpy as np

#: the family's dedup maps.  Byte-identical copies live in every ``s0e`` wrapper
#: (the case-1 rule keeps a copy standalone); this module imports the default
#: backend's, and ``tests/test_cost_model.py`` pins the derived shape against
#: four fixtures.
from tabpwa.backends.cost_model import CostModel
from tabpwa.cuda._flat_pwa_gen_s0e2 import amp_slot_map, index_runs, uslot_map

# ── one fp64 divide ──────────────────────────────────────────────────────
#: A 1:64 part implements ``1/x`` as a software sequence (a reciprocal estimate
#: plus Newton steps), not as one instruction.  Fitted on the five tile shapes;
#: it is the single largest scalar term in phase A and the reason the s0e tile
#: costs what it does on an irreducible kernel.
FP64_DIVIDE_WARP_INST = 52

#: A width-32 two-value reduction: 5 shuffle levels times 2 accumulators.  Every
#: ``s0e`` phase that folds ``k`` pays this once per (event, projection).
FP64_SHUFFLE_REDUCE = 10

#: The per-event scalar work in the tile's B phase (``P_e``, the group summand,
#: the weight load) that is not part of the ``k`` loop.  Fitted.
B_EVENT_TAIL_INST = 4.4

#: The three per-event doubles every load allocates beside the caches: the API's
#: weight and bkg, and the P it returns.  Spelled as counts so a cost model lists
#: EVERY device array and nothing is hidden in a constant.
PER_EVENT_IO = (1, 1, 1)

#: L1 sectors are 32 B and a ``us``/``Afix`` element is 8 B, so a scattered read
#: spends a whole sector on one element.  Measured 301 sectors/event at the
#: production shape against 262 from the formula below.
SECTOR_BYTES = 32


def warps_packed(items, nt=256):
    """Warps a phase issues when it packs ``items`` over the block's threads.

    ``ceil(items/32)`` capped at ``nt/32`` — the loop
    ``for (idx = tid; idx < items; idx += nt)`` runs one round and every warp
    either enters or does not.  This is the quantisation that makes two shapes
    of different size cost the same.
    """
    return min(max(1, ceil(items / 32)), max(1, nt // 32))


def warps_per_event(events, nt=256):
    """Warps a "one warp per event" phase issues: ``min(events, nt/32)``.

    Different packing from :func:`warps_packed` on purpose — phase B assigns a
    warp to an event and never shares one between two events.
    """
    return min(max(1, events), max(1, nt // 32))


#: ``GPS02_MAX_CAP`` / ``GPS0F_MAX_CAP`` — the ceiling on the chunk length.
MAX_CAP = 1 << 20


def pick_cap(batch_size=50_000, rsize=1):
    """The chunk length the C side will use — ``gps02_chunk`` / ``gps0f_chunk``.

    A MIRROR, because a cost model is built BEFORE a backend exists and cannot
    ask ``cuda_cap_*`` (the wrapper's own rule is "ask, never re-derive" — it
    always has a context).  ``tests/test_cost_model.py`` pins this against
    ``kernel.cap`` on a built backend, so the two cannot drift:

        cap = batch_size (50 000 if <= 0), clamped to 1 << 20, then floored to a
        whole number of groups when ``rsize > 1`` (never 0: ``rsize`` if the
        batch is smaller than a group)

    The result does NOT depend on ``ne`` — it is a ``create``-time decision.
    """
    cap = int(batch_size) if int(batch_size) > 0 else 50_000
    if cap > MAX_CAP:
        cap = MAX_CAP
    rsize = max(1, int(rsize))
    if rsize > 1:
        a = (cap // rsize) * rsize
        cap = a if a > 0 else rsize
    return cap


def flat_dims(kernel_config):
    """``(n_wave, n_proj)``, the two expressions every flat wrapper uses.

    ``n_wave = fl_table.shape[0]``, ``n_proj = matrix_angle.shape[1] // n_wave``
    — the same two lines as ``_flat_pwa_gen_s0e{,2}.py`` (whose ``fl_table`` has
    one row per wave).
    """
    fl = np.asarray(kernel_config["fl_table"])
    ma = np.asarray(kernel_config["matrix_angle"])
    n_wave = int(fl.shape[0])
    return n_wave, max(1, int(ma.shape[1]) // n_wave)


def transient_allocs(kernel_config):
    """Per-EVENT byte sizes of the arrays ``load_data`` copies and FREES again.

    The kinematics are consumed only by the fill, so a load uploads them as
    temporary device copies and releases them — the reference's/``gen2``'s
    pattern.  They are a PEAK term during ``load_data``, never part of the
    resident footprint.
    """
    c = kernel_config
    n_mass = int(np.max(np.asarray(c["num_m_index"]))) + 1
    n_mom = int(np.max(np.asarray(c["fl_q_index"]))) + 1
    n_ang = int(np.max(np.asarray(c["angle_index"]))) + 1
    n_comp = int(np.asarray(c["angle_k"]).shape[1])
    return (8 * n_mass, 8 * n_mom, 8 * n_ang * n_comp)


def context_allocs(kernel_config):
    """Byte size of every array a CONTEXT allocates — the ``ne``-independent tier.

    Mirrors the ``s0e`` family's ``create``: the uploaded tables and indices
    (``fl_table``, ``num_*``, ``bas_*``, the CSR, ``gamma``, the angle tables),
    the parameter/gradient vectors (``p_*``/``g_*``) and ``acc``.  Returned
    PER ARRAY so the allocator's rounding can be applied to each, and so a size
    that the C side changes shows up here as a mismatch in the harness.
    """
    c = kernel_config
    n_wave, n_proj = flat_dims(c)
    fl = np.asarray(c["fl_table"])
    num = np.asarray(c["num_table"])
    bas = np.asarray(c["basis_table"])
    gam = np.asarray(c["gamma_matrix"])
    ang_k = np.asarray(c["angle_k"])
    ang_b = np.asarray(c["angle_b"])
    am = np.asarray(c["matrix_angle"])
    a_idx = np.asarray(c["angle_index"])
    urow, ucol, _sof = uslot_map(bas, c["basis_m_index"])
    _sw, rep = amp_slot_map(am, fl, c["fl_q_index"], num,
                            c["num_m_index"], n_wave, n_proj)
    _lo, _hi, _k, nz = index_runs(gam, int(bas.shape[0]))
    n_nz, n_basis = int(nz.size), int(bas.shape[0])
    d = [fl.size, num.size, num.size, bas.size, bas.size, gam.size,
         ang_k.size, ang_b.size, am.size, am.size,
         n_wave, n_wave, n_basis, n_wave, n_wave, n_basis, 2]
    i = [np.asarray(c["fl_q_index"]).size, np.asarray(c["num_m_index"]).size,
         np.asarray(c["basis_m_index"]).size, urow.size, ucol.size,
         n_wave, rep.size, n_nz, n_nz, n_nz, n_wave, n_wave, a_idx.size]
    return tuple([8 * int(n) for n in d] + [4 * int(n) for n in i]
                 + [8 * n_nz])                      # nz_pair: long long


# ── the kernels' models, built from the helpers above ────────────────────
def s0e_us_walk_sectors(n_nz, n_proj):
    """L1 sectors one event requests — S0E FAMILY ONLY: this tile walks ``us``.

    Once per CSR entry (phase A builds ``common``) and once per
    ``(non-zero, event)`` (phase D back-propagates), plus one ``amp`` read per
    projection.  ``2*n_nz + n_proj`` sectors x 32 B — the request count, not the
    resident footprint.  A kernel that reads each cached element once does not
    use this.
    """
    return 2 * int(n_nz) + int(n_proj)


def s0e_tile_cost(n_wave, n_proj, n_nz, n_uslot, n_uniq, te=8, nt=256,
                  fixed=(), transient=(), batch_size=50_000, rsize=1):
    """CostModel of one ``gps02_tile_kernel`` launch (path A, one chunk).

    A  ``warps_packed(te*N)``   x  [4*ceil(row/2) + one divide + 8P]
    B  ``warps_per_event(te)``  x  [P*(4*ceil(N/32) + shuffle) + 3P + tail]
    C  ``warps_packed(te*N)``   x  [8P + 16]
    D  ``warps_packed(nnz)``    x  [4*te]
    G/B2                        ~10 warp instructions per tile
    """
    N, P, A = int(n_wave), int(n_proj), int(n_nz)
    if N < 1 or P < 1 or A < 1:
        raise ValueError(f"s0e_tile_cost: empty shape N={N} P={P} nnz={A}")
    warps = nt // 32
    row = A / N
    wA = warps_packed(te * N, nt)
    wD = warps_packed(A, nt)
    bodyA = 4.0 * ceil(row / 2) + FP64_DIVIDE_WARP_INST + 8.0 * P
    bodyB = (P * (4.0 * ceil(N / 32) + FP64_SHUFFLE_REDUCE) + 3.0 * P
             + B_EVENT_TAIL_INST)
    bodyC = 8.0 * P + 16.0
    bodyD = 4.0 * te
    inst = (wA * bodyA + warps_per_event(te, nt) * bodyB + wA * bodyC
            + wD * bodyD + 10.0) / te
    return CostModel(inst,
                     (n_uslot, n_uniq * P) + PER_EVENT_IO,   # us, amp, w, bkg, P
                     shape=(N, P, A, int(n_uslot), int(n_uniq)),
                     warps={"A": wA, "B": warps_per_event(te, nt),
                            "C": wA, "D": wD},
                     bodies={"A": bodyA, "B": bodyB, "C": bodyC, "D": bodyD},
                     sectors=s0e_us_walk_sectors(A, P),
                     fixed=fixed, transient=transient,
                     chunk_cap=pick_cap(batch_size, rsize))


def s0e_tile(kernel_config, te=8, nt=256, batch_size=50_000, rsize=1):
    """``s0e_tile_cost`` for a config, through the wrapper's own dedup helpers.

    Adds the CONTEXT tier (``context_allocs``) and the load-time PEAK tier; the
    tile allocates no ``cap``-sized device buffer (its working set is shared
    memory), so ``cap_allocs`` stays empty.
    """
    c = kernel_config
    n_wave, n_proj = flat_dims(c)
    basis = np.asarray(c["basis_table"], np.complex128)
    urow, _ucol, _sof = uslot_map(basis, c["basis_m_index"])
    _sw, rep = amp_slot_map(np.asarray(c["matrix_angle"]),
                            np.asarray(c["fl_table"]), c["fl_q_index"],
                            c["num_table"], c["num_m_index"], n_wave, n_proj)
    _lo, _hi, _k, nz_m = index_runs(np.asarray(c["gamma_matrix"], np.float64),
                                    int(basis.shape[0]))
    return s0e_tile_cost(n_wave, n_proj, int(nz_m.size), int(urow.size),
                         int(rep.size), te=te, nt=nt,
                         fixed=context_allocs(c),
                         transient=transient_allocs(c),
                         batch_size=batch_size, rsize=rsize)


def ampcache_tile_cost(n_wave, n_proj, n_uslot, n_uniq, fixed=(),
                       batch_size=50_000, rsize=1):
    """CostModel of one ``gps0a_tile_kernel`` launch.

    One thread per ``(e, p)``: ``A = Σ_k ck·Afix`` and ``dck_k = Σ dA·Afix``, so
    the count is ``0.5·N·P + 1.9`` (calibrated on ``MEASURED_AMPCACHE``) and the
    STREAM is ``8·N·P`` — while the FOOTPRINT is larger, because the load also
    fills the s0e ``us``/``amp`` caches and keeps them (never re-read).  Its own
    ``t0`` (1.45 ns): no interpolation to stage, but ``A``/``dA`` pass through
    shared.
    """
    N, P = int(n_wave), int(n_proj)
    if N < 1 or P < 1:
        raise ValueError(f"ampcache_tile_cost: empty shape N={N} P={P}")
    #: MEASURED 1140 B/ev at the production shape (652 MiB / 600 k events).
    return CostModel(0.5 * N * P + 1.9,
                     (int(n_uslot), int(n_uniq) * P, N * P) + PER_EVENT_IO,
                     stream_bytes=8 * N * P, t0_ns=1.45,
                     shape=(N, P, int(n_uslot), int(n_uniq)), fixed=fixed,
                     chunk_cap=pick_cap(batch_size, rsize))


def ampcache(kernel_config, batch_size=50_000, rsize=1):
    """``ampcache_tile_cost`` for a config — the dedup counts are needed for the
    FOOTPRINT (the load fills ``us``/``amp``), not for the stream."""
    c = kernel_config
    n_wave, n_proj = flat_dims(c)
    basis = np.asarray(c["basis_table"], np.complex128)
    urow, _ucol, _sof = uslot_map(basis, c["basis_m_index"])
    _sw, rep = amp_slot_map(np.asarray(c["matrix_angle"]),
                            np.asarray(c["fl_table"]), c["fl_q_index"],
                            c["num_table"], c["num_m_index"], n_wave, n_proj)
    #: the same context as the tile, plus ``d_gram`` (2*n_wave^2 doubles) when
    #: the device Gram is built.  ``d_gram_w`` is ne-sized and only allocated by
    #: ``compute_gram``, so it is NOT in the load-time footprint.
    return ampcache_tile_cost(n_wave, n_proj, int(urow.size), int(rep.size),
                              fixed=context_allocs(c) + (2 * n_wave * n_wave * 8,),
                              batch_size=batch_size, rsize=rsize)


# ── the calibration records (ncu counts + the wall-clock rate) ───────────
MEASURED_S0E = {
    "prod": dict(shape=(26, 2, 130, 48, 19), fp64=157.78, mev_s=42.2),
    "km": dict(shape=(2, 3, 10, 5, 2), fp64=79.13, mev_s=78.2),
    "ident": dict(shape=(4, 3, 20, 10, 4), fp64=79.13, mev_s=78.1),
    "cp": dict(shape=(8, 3, 40, 20, 8), fp64=95.08, mev_s=67.2),
    "delta_2": dict(shape=(4, 1, 12, 3, 4), fp64=36.88, mev_s=141.2),
}
MEASURED_AMPCACHE = {
    "prod": dict(shape=(26, 2, 48, 19), fp64=28.13, ns=5.84),
    "cp": dict(shape=(8, 3, 20, 8), fp64=13.00, ns=3.18),
    "km": dict(shape=(2, 3, 5, 2), fp64=5.44, ns=2.32),
}

#: ``free_bytes`` delta at ``load_data`` for the production shape — the total the
#: formula must reproduce, allocator rounding included.  (MiB, measured.)
MEASURED_LOAD_MIB = {
    ("s0e", 200_000): 138.0, ("s0e", 600_000): 412.0,
    ("ampcache", 200_000): 218.0, ("ampcache", 600_000): 652.0,
}