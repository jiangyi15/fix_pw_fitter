"""Device side of the flat-tile cost model, and its discovery.

WHAT IS WHERE.  ``CostModel`` (below) is the shared shape of a model: the
per-event work, the three memory tiers, and the device-independent arithmetic
over them.  The per-event work of a tile is a property of the KERNEL, so the
FORMULA and the two factories live beside the kernels, in
``tabpwa/cuda/cost_flat_pwa_gen.py`` (cached kernels would live under
``tabpwa/cpu``), and each priced backend DECLARES its factory at registration::

    @register_backend("cuda_flat_pwa_gen_s0e2", model="pwa_gen", tags=...)
    class CUDAFlatPwaGenS0E2Backend(_k.CUDAFlatPwaGenS0E2Backend):
        cost_model = staticmethod(cost_flat_pwa_gen.s0e_tile)

Besides the class this module holds what every kernel shares — the fp64 lane
table by compute capability, the sustained-clock assumption, ``device_state`` and
the balance point — and finds a backend's ``cost_model`` through the registry.
It never enumerates leaves: a name list here would be the shared dispatcher the
class policy forbids, and a backend registered later would be missing from it
silently.

THE RATE.  A tile is fp64-pipe bound on consumer parts, so::

    inst/ev   = the kernel's own per-phase count (warp instructions)
    t_ns(ev)  = t0 + inst * (32 / fp64_lanes) / (n_sm * clock_ghz)
    Mev/s     = 1e3 / t_ns(ev)
    rate      = min(fp64 roof, DRAM / resident_bytes)     # ``rate_breakdown``

``inst`` is a FLOP count in the pipe's own unit — ``inst * 32`` lane-ops over the
device's fp64 lane rate — and it is counted per WARP because a 1:64 part spends
``32 / lanes`` cycles on an instruction whatever fraction of its lanes is active.

WHAT THE TWO ROOFS SAY.  At the production flat shape (26 waves, 64 basis, 2
projections) the resident cache is 712 B/event and the instruction count 157.8:
the fp64 roof is ~42 Mev/s and the bytes roof 944 Mev/s, so the pipe binds by
22x — measured 86 % of the fp64 pipe against 2.6 % of DRAM.  On a V100 (80 SM,
1.53 GHz, 32 lanes) the same tile is predicted at 386 Mev/s with a 275 GB/s
resident stream, 31 % of its DRAM: the memory roof closes but does not take over.
The one leaf where it does is the pinned-coefficient cache, whose arithmetic and
bytes are the same quantity (``cost_flat_pwa_gen.ampcache_tile_cost``).

Not modelled, deliberately: ``gen2`` and ``s0c`` switch binding pipe with the
shape (measured 3.74e9 fp64 inst/s at the production shape for gen2 against
1.9-2.3e9 at the small ones, 347 lsu/ev and 1670 sectors/ev at prod against
56/20 at km), so they declare no ``cost_model`` and ``estimate`` returns None
rather than a guess.
"""
#: fp64 lanes per SM by compute capability.  Consumer parts run fp64 at 1/64 of
#: the fp32 rate (2 lanes on a 128-lane SM); datacenter parts at 1/2 (32 lanes
#: on a 64-lane SM).  A cc that is not listed gets NO rate rather than a guess.
FP64_LANES_BY_CC = {
    (7, 0): 32,   # V100
    (7, 5): 4,    # T4
    (8, 0): 32,   # A100
    (8, 6): 2,    # GA102 (1:64 consumer)
    (8, 7): 2,    # Orin
    (8, 9): 2,    # Ada (1:64 consumer)
    (9, 0): 32,   # H100
    (12, 0): 2,   # Blackwell consumer
}

#: The per-event path that is not on the fp64 pipe (LSU, staging, launch tail),
#: fitted on the five ``s0e`` shapes.  In ns.  A kernel whose path differs
#: declares its own ``t0_ns``.
T0_NS = 1.3

#: Fraction of ``clocks.max.sm`` a tile actually sustains.  Measured here
#: (RTX 5070 Ti Laptop, max 3.09 GHz): the tile holds 2.32 GHz, i.e. 0.75 — a
#: part with a locked clock (V100: 1.53 GHz max, ~1.4 GHz sustained) is nearer
#: 0.9.  The ABSOLUTE rate carries this uncertainty; the ORDERING between
#: backends on one device does not (they share the clock).
SUSTAINED_FRACTION = 0.75


class CostModel:
    """One kernel's per-event work and its memory tiers — the thing a backend
    declares.

    It is an OBJECT, not a dict, on purpose: every field is required and
    validated here, so a model that forgot an allocation fails at construction
    instead of silently reporting 0 B (which is what ``dict.get(key, ())`` does).
    The device never appears in it — ``mev_s(device)`` takes the facts.

    Fields, all per EVENT unless marked:

    ``fp64_warp_inst``   the cost unit (one 32-lane instruction)
    ``allocs``           element counts of every array the LOAD allocates:
                         the resident footprint (``resident_bytes = 8*sum``)
    ``stream_bytes``     what one iteration READS (defaults to the footprint)
    ``fixed_allocs``     byte sizes of the context's tables/vectors (``create``)
    ``cap_allocs``       per-ELEMENT byte sizes of the ``cap``-sized scratch,
                         allocated once in ``create``; ``chunk_cap`` is that
                         length (``pick_cap(batch_size, rsize)``, stored as
                         ``self.cap`` so ``chunk_bytes()`` needs no argument)
    ``transient_allocs`` per-event byte sizes of arrays the load FREES again (a
                         peak term, not resident)
    ``t0_ns``            the per-event path that is not on the fp64 pipe
                         (``None`` = the shared ``T0_NS``)
    ``shape``            the kernel's own shape numbers, for cross-checking
    """
    __slots__ = ("fp64_warp_inst", "allocs", "stream_bytes", "fixed_allocs",
                 "cap_allocs", "transient_allocs", "t0_ns", "shape",
                 "warps", "bodies", "sectors", "cap")

    def __init__(self, fp64_warp_inst, allocs, stream_bytes=None, fixed=(),
                 cap_allocs=(), transient=(), t0_ns=None, shape=None,
                 warps=None, bodies=None, sectors=None, chunk_cap=None):
        inst = float(fp64_warp_inst)
        if not inst > 0.0:
            raise ValueError(f"CostModel: fp64_warp_inst must be > 0, got {inst}")
        allocs = tuple(int(a) for a in allocs)
        if not allocs or min(allocs) < 0:
            raise ValueError(f"CostModel: allocs must be non-empty and >= 0, "
                             f"got {allocs}")
        self.fp64_warp_inst = inst
        self.allocs = allocs
        self.stream_bytes = int(8 * sum(allocs) if stream_bytes is None
                                else stream_bytes)
        if self.stream_bytes <= 0:
            raise ValueError("CostModel: stream_bytes must be > 0 (one iteration "
                             "reads at least one cached element)")
        if self.stream_bytes > 8 * sum(allocs):
            raise ValueError("CostModel: stream_bytes cannot exceed the footprint "
                             f"({self.stream_bytes} > {8 * sum(allocs)})")
        self.fixed_allocs = tuple(int(b) for b in fixed)
        self.cap_allocs = tuple(int(b) for b in cap_allocs)
        self.transient_allocs = tuple(int(b) for b in transient)
        if min(self.fixed_allocs + self.cap_allocs + self.transient_allocs,
               default=0) < 0:
            raise ValueError("CostModel: tier sizes must be >= 0")
        #: the chunk length this model was built for (``create`` time, from
        #: ``batch_size``/``rsize``).  Stored as a NUMBER so ``chunk_bytes()``
        #: needs no argument; an explicit ``cap=`` still wins.
        if chunk_cap is not None and int(chunk_cap) < 1:
            raise ValueError(f"CostModel: chunk_cap must be >= 1, got {chunk_cap}")
        self.cap = None if chunk_cap is None else int(chunk_cap)
        self.t0_ns = None if t0_ns is None else float(t0_ns)
        self.shape = shape
        self.warps = warps or {}
        self.bodies = bodies or {}
        #: L1 sectors REQUESTED per event — traffic, not footprint (diagnostic)
        self.sectors = sectors

    # ── memory, the three tiers ─────────────────────────────────────────
    @property
    def resident_bytes(self):
        """Per event, every array the load holds (``8 * sum(allocs)``)."""
        return 8 * sum(self.allocs)

    @property
    def fixed_bytes(self):
        """The context's array sum (before the pool's page rounding)."""
        return sum(self.fixed_allocs)

    def sample_bytes(self, n_events, granularity=2 * 1024 * 1024):
        """Tier 1: per-event arrays x ``ne``, each rounded to the driver's page.

        MEASURED ``free_bytes`` deltas at ``load_data``, production shape: 138 MiB
        at 200 k and 412 MiB at 600 k for the s0e tile, 218 / 652 for the pinned
        cache — reproduced exactly.
        """
        g = max(1, int(granularity))
        total = 0
        for a in self.allocs:
            need = 8 * a * int(n_events)
            if need:
                total += -(-need // g) * g
        return total

    def chunk_bytes(self, cap=None, granularity=2 * 1024 * 1024):
        """Tier 2: the ``cap``-sized scratch, allocated ONCE in ``create``.

        ``cap = gps02_chunk(batch_size, rsize)`` — ``batch_size`` (default
        50 000) clamped to ``1 << 20`` and floored to a multiple of ``rsize``,
        never a function of ``ne`` — so this tier does not grow with the sample
        and the model STORES it (``self.cap``, from the constructor's
        ``batch_size``/``rsize``), so no caller has to remember to pass it.
        The tier is ONE block — ``ceil(sum(bytes_per_element * cap) / g) * g`` —
        because these are create-time, small allocations that share the pool with
        the context tier (2.80 MB at 50 k / P 2, i.e. one extra page), not one
        page per array.  It is also CONDITIONAL per variant: the ``s0f``/``s0g``
        split allocates its scratch only when a fixed mask is declared
        (``split_fixed && n_fix > 0`` and not the all-fixed fused path), so an
        unmasked build has none and ``free_bytes`` shows a create delta that is
        cap-INDEPENDENT (measured 6 MiB at cap 20 k … 1 M on the production
        shape, which is the tables plus driver quantisation).  A kernel that has
        one must be asked WITH a cap (no guessing).
        """
        if not self.cap_allocs:
            return 0
        cap = self.cap if cap is None else cap
        if cap is None:
            raise ValueError("chunk_bytes: this kernel allocates cap-sized "
                             "scratch and the model was built without "
                             "batch_size/rsize; pass cap = gps02_chunk(batch_size, "
                             "rsize)")
        g = max(1, int(granularity))
        # create-time and small, so it shares the pool block with the context
        # tier: one block, not one page per array
        return -(-(sum(self.cap_allocs) * int(cap)) // g) * g

    def context_bytes(self, granularity=2 * 1024 * 1024):
        """Tier 3: the tables/vectors, suballocated from ONE pool block."""
        g = max(1, int(granularity))
        return (-(-self.fixed_bytes // g) * g) if self.fixed_bytes else 0

    def footprint_bytes(self, n_events, cap=None, granularity=2 * 1024 * 1024):
        """Resident GPU memory: sample + chunk + context."""
        return (self.sample_bytes(n_events, granularity)
                + self.chunk_bytes(cap, granularity)
                + self.context_bytes(granularity))

    def transient_bytes(self, n_events, granularity=2 * 1024 * 1024):
        """The arrays the load uploads and frees again — a PEAK term."""
        g = max(1, int(granularity))
        return sum(-(-(b * int(n_events)) // g) * g
                   for b in self.transient_allocs)

    def peak_bytes(self, n_events, cap=None, granularity=2 * 1024 * 1024):
        """The highest resident figure — during ``load_data``."""
        return (self.footprint_bytes(n_events, cap, granularity)
                + self.transient_bytes(n_events, granularity))

    # ── rate ────────────────────────────────────────────────────────────
    def ns_per_event(self, device):
        """``t0 + inst * (32/lanes) / (SM * clock)`` — the per-event path."""
        inst_rate = (device["sm"] * device["clock_ghz"]
                     * device["fp64_lanes"] / 32.0) * 1e9
        t0 = T0_NS if self.t0_ns is None else self.t0_ns
        return t0 + self.fp64_warp_inst / inst_rate * 1e9

    def mev_s(self, device):
        """Predicted Mev/s on ``device`` (a ``device_state()`` dict), or None."""
        if not (device.get("sm") and device.get("clock_ghz")
                and device.get("fp64_lanes")):
            return None
        return 1e3 / self.ns_per_event(device)

    def rate_breakdown(self, device):
        """Both roofs and which binds — ``min`` of them.

        The bytes roof divides by the STREAM (what one iteration reads), not by
        the footprint: the pinned cache holds 1128 B/ev but reads 416.
        """
        mev = self.mev_s(device)
        out = {"fp64_mev_s": mev, "bytes_mev_s": None, "binding": "fp64",
               "bytes_per_inst": self.stream_bytes / self.fp64_warp_inst,
               "footprint_bytes_per_event": self.resident_bytes,
               "stream_bytes_per_event": self.stream_bytes}
        if device.get("dram_gbps"):
            out["bytes_mev_s"] = (device["dram_gbps"] * 1e9
                                  / self.stream_bytes / 1e6)
            if mev and out["bytes_mev_s"] < mev:
                out["binding"] = "bytes"
        return out

    def as_dict(self):
        """The numbers, for printing or a JSON record (not the API)."""
        return {"fp64_warp_inst": self.fp64_warp_inst, "allocs": self.allocs,
                "stream_bytes": self.stream_bytes,
                "fixed_allocs": self.fixed_allocs, "cap_allocs": self.cap_allocs,
                "transient_allocs": self.transient_allocs,
                "t0_ns": self.t0_ns, "shape": self.shape, "sectors": self.sectors,
                "cap": self.cap,
                "resident_bytes": self.resident_bytes,
                "fixed_bytes": self.fixed_bytes}

    def __repr__(self):
        return (f"CostModel(inst={self.fp64_warp_inst:.2f}/ev, "
                f"resident={self.resident_bytes} B/ev, "
                f"stream={self.stream_bytes} B/ev, shape={self.shape})")


def balance_point_bytes_per_inst(n_sm, clock_ghz, fp64_lanes, dram_gbps):
    """``DRAM_BW / fp64_inst_rate`` — the intensity at which the two roofs meet.

    ~100 B/inst on a 1:64 consumer part, 7.4 on a 1:2 one: compare a kernel's
    ``CostModel.stream_bytes / fp64_warp_inst`` with it and the binding roof
    follows without measuring anything.
    """
    inst_rate = n_sm * clock_ghz * 1e9 * fp64_lanes / 32
    return dram_gbps * 1e9 / inst_rate


def device_state(device=0):
    """SM count, clock, fp64 lanes and DRAM peak for ``device``.

    ``cudaDeviceGetAttribute`` (no context, no struct layout to keep in sync);
    ``None`` fields when CUDA is not there.  ``fp64_lanes`` stays None for a cc
    the table does not know — the caller must not guess it.
    """
    import ctypes

    out = {"sm": None, "clock_max_ghz": None, "clock_ghz": None,
           "fp64_lanes": None, "dram_gbps": None, "cc": None}
    try:
        lib = ctypes.CDLL("libcudart.so")
    except OSError:
        return out

    def attr(a):
        v = ctypes.c_int(0)
        if lib.cudaDeviceGetAttribute(ctypes.byref(v), a, device) != 0:
            raise RuntimeError(f"cudaDeviceGetAttribute({a}) failed")
        return v.value

    try:
        cc_major, cc_minor = attr(75), attr(76)      # compute capability
        out["cc"] = (cc_major, cc_minor)
        out["sm"] = attr(16)                          # multiProcessorCount
        out["clock_max_ghz"] = attr(13) / 1e6         # clockRate, kHz (rated)
        out["fp64_lanes"] = FP64_LANES_BY_CC.get((cc_major, cc_minor))
        bus_bits = attr(37)                           # memoryBusWidth
        mem_khz = attr(36)                            # memoryClockRate
        if bus_bits and mem_khz:
            out["dram_gbps"] = mem_khz * 1e3 * bus_bits / 8 * 2 / 1e9
    except Exception:
        pass
    # the RATED clock cudaDevAttrClockRate reports is the idle/base one; the
    # boost ceiling comes from nvidia-smi, and the tile sustains a fraction of it
    try:
        import subprocess
        txt = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.max.sm",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        if txt:
            out["clock_max_ghz"] = float(txt[device or 0]) / 1e3
    except Exception:
        pass
    if out["clock_max_ghz"]:
        out["clock_ghz"] = out["clock_max_ghz"] * SUSTAINED_FRACTION
    return out


def cost_of(kernel_config, backend="cuda_flat_pwa_gen_s0e2", model="pwa_gen",
            batch_size=50_000, rsize=1):
    """The backend's own ``CostModel``, or ``None`` if it declares none.

    The declared factory's contract is ``cost_model(kernel_config, batch_size=,
    rsize=)`` — the two ``create``-time inputs — so the chunk tier is priced for
    the instance that will actually run, not for a default.
    """
    from tabpwa.backends.core import backend_class

    try:
        cls = backend_class(backend, model)
    except (KeyError, ValueError):       # not registered for this model
        return None
    fn = getattr(cls, "cost_model", None)
    if fn is None:
        return None
    return fn(kernel_config, batch_size=batch_size, rsize=rsize)


def estimate(kernel_config, backend="cuda_flat_pwa_gen_s0e2", model="pwa_gen",
             device=None, batch_size=50_000, rsize=1):
    """Predicted Mev/s for a backend that declares a ``cost_model``, else None."""
    cost = cost_of(kernel_config, backend, model, batch_size=batch_size,
                   rsize=rsize)
    if cost is None:
        return None
    return cost.mev_s(device_state() if device is None else device)
