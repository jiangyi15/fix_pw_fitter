"""``streaming`` — compute a sample one chunk at a time, holding none of it.

A ``delegate``: it owns no kernel and no data of its own.  ``load_data`` keeps
the HOST arrays and a chunk plan; ``compute`` slices, hands one chunk to a base
backend, adds the partial results, and frees that chunk's device memory before
starting the next.  Between calls the only device memory it holds is the base's
context (a few MiB of tables), so a sample that does not fit becomes a sample
that fits one chunk at a time.

    create_backend({"name": "streaming", "base": "auto",
                    "batch_size": 50_000},
                   kernel_config, model="pwa_gen")

``base`` is ANY registered backend (a leaf, on any device; the default ``auto``
resolves per model and falls back to ``numpy_flat``/``numpy_pwa`` without CUDA).
The delegate itself is device-agnostic: it holds host arrays, slices them and
adds the partial results, so a CPU base streams exactly like a CUDA one.

WHAT IT COSTS.  The base's ``load_data`` is not a memcpy for the flat family: it
runs the interpolation fills (``gps02_fill_us``/``gps02_fill_amp``), so a streamed
iteration pays the fill again for every chunk.  MEASURED on the production shape
(s0e2, 600 k events): fill 91.6 ns/event, compute 24.3, ``free`` 3.7, i.e.
**4.8x the resident path per iteration** — the resident caches exist to amortise
that fill over the fit.  Use this backend when the sample does not fit and the
fit is long, not for speed.

WHAT IT PRESERVES.  Q and every gradient block are sums over events, so the
chunk totals add; ``P`` is per event and is written into the output at the
chunk's offset (bit-identical to the base's, the same kernel runs on the same
events).  A grouped objective (``resolution_size > 1``) is additive ONLY when a
group never straddles a chunk, so the chunk length is floored to a whole number
of groups and the last chunk may be short — the base treats a short final group
the same way it would in one pass.
"""
import inspect

import numpy as np

from . import create_backend
from .core import ComputeBackend, backend_class, register_backend

#: The default base is ``auto``: it resolves PER MODEL and per box, so the
#: delegate works for any amplitude model and on a GPU-less machine (where
#: ``auto`` picks the NumPy reference) without naming a kernel.  ``base=`` takes
#: any registered backend — the delegate never touches a device itself.
DEFAULT_BASE = "auto"


def _accepted_kwargs(cls):
    """The keyword names ``cls.__init__`` accepts, or ``None`` for "anything".

    ``None`` is the permissive answer for a constructor that declares ``**kw``
    (``auto`` forwards to a leaf, ``integrated_pwa_gen`` declares its own plus
    ``**kw``): reading that as "accepts nothing" would refuse a grouped stream
    on bases that DO have a grouped objective, and drop the caller's
    ``batch_size``.
    """
    try:
        params = inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):
        return None
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return None
    return {n for n, p in params.items()
            if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                          inspect.Parameter.KEYWORD_ONLY)}


def _release(handle):
    """Free a base handle IF it has ``free``.

    Every in-tree handle now has one — the NumPy bases return ``PlainHandle``,
    a dict subclass with a no-op ``free`` — so this guard is for a base that
    predates that (a bare dict), not for the CPU paths themselves.
    """
    free = getattr(handle, "free", None)
    if callable(free):
        free()


@register_backend("streaming", model=None, tags=("delegate",))
class StreamingBackend(ComputeBackend):
    """Chunked delegate: ``load_data`` holds the host arrays, ``compute`` streams.

    ``batch_size`` goes to the BASE (its internal chunk plan); ``chunk_events``
    is this delegate's own upload unit — independent of it, floored to a whole
    number of ``resolution_size`` groups, and defaulting to the base's ``cap``.
    A bigger chunk trades device memory for fewer per-chunk fixed costs, and the
    whole sample is simply the resident path.
    """

    def __init__(self, kernel_config, base=DEFAULT_BASE, batch_size=50_000,
                 resolution_size=1, chunk_events=None, model=None, **kw):
        # argument checks FIRST: a bad one must not cost a CUDA context (and a
        # refusal that arrives after a failed build is not a refusal).
        rsize = int(resolution_size)
        if rsize < 1:
            raise ValueError(f"streaming: resolution_size={rsize} is invalid — "
                             f"a group has at least one event")
        if chunk_events is not None and int(chunk_events) < 1:
            raise ValueError(f"streaming: chunk_events={chunk_events} is "
                             f"invalid — a chunk has at least one event")
        self.batch_size = int(batch_size)
        self._base_takes_batch = True

        if isinstance(base, ComputeBackend):
            # A pre-built base is used as given — but its GROUPING is part of
            # "as given".  Validate BEFORE adopting it: a refused construction
            # must not free the caller's live instance through ``__del__``.
            built = int(getattr(base, "resolution_size", rsize))
            rsize = self._reconcile(rsize, built, base)
            self.base = base
            self._base_takes_batch = False     # its batch_size is not ours
        else:
            self.base = self._build_base(base, kernel_config, model, rsize,
                                         **kw)
            # the same check AFTER the build, for every spelling of a spec: a
            # base dict may carry its own ``resolution_size``, and a base that
            # silently ignores ours would desync the chunk alignment.
            built = int(getattr(self.base, "resolution_size", rsize))
            rsize = self._reconcile(rsize, built, base)
        self.resolution_size = rsize

        #: The STREAMING chunk — independent of the base's ``batch_size``, which
        #: only plans the tile inside ONE ``compute`` (``load_data`` uploads
        #: whatever ``ne`` it is handed).  Default: the base's own ``cap`` (its
        #: natural unit); larger chunks cost memory and fewer per-chunk fixed
        #: costs, and the whole sample is the resident path.
        if chunk_events is None:
            base_cap = getattr(getattr(self.base, "kernel", None), "cap", None)
            base_cap = int(base_cap) if base_cap else self.batch_size
        else:
            base_cap = int(chunk_events)
        #: a group never straddles a chunk, or the grouped objective stops
        #: being additive
        self.chunk_events = max(rsize, (base_cap // rsize) * rsize)

    @staticmethod
    def _reconcile(rsize, built, base):
        """Adopt the base's group size; a conflicting EXPLICIT one is an error.

        ``resolution_size=1`` is the "unset" default (a grouped base cannot
        stream per-event), so 1 always adopts.  The raise is safe in both
        branches: a base built here is freed by ``__del__``, and the caller's
        instance is never assigned to ``self.base`` before this returns.
        """
        if built == rsize:
            return rsize
        if rsize != 1:
            raise ValueError(
                f"streaming: base {base!r} runs resolution_size={built} but "
                f"streaming was asked for {rsize} — a chunk could not be "
                f"aligned to its groups; pass the same group size (or omit it "
                f"and {built} is adopted)")
        return built

    def _build_base(self, base, kernel_config, model, rsize, **kw):
        """Build the base, passing only the keywords its constructor accepts.

        A CUDA PWA backend takes neither ``resolution_size`` nor (some of them)
        ``batch_size``; a base that declares ``**kw`` takes anything (``auto``
        forwards to a leaf).  A grouped stream on a base with NO grouped
        objective is refused — its chunks could not be group-aligned, so the
        objective would silently differ.
        """
        cls = backend_class(base.get("name") if isinstance(base, dict)
                           else base, model)
        takes = _accepted_kwargs(cls)
        permissive = takes is None          # the constructor has **kw
        extra = {}
        self._base_takes_batch = permissive or "batch_size" in takes
        if self._base_takes_batch:
            extra["batch_size"] = self.batch_size
        if rsize > 1:
            if not (permissive or "resolution_size" in takes):
                raise ValueError(
                    f"streaming: base {base!r} has no grouped objective (its "
                    f"constructor takes no resolution_size), so a chunk cannot "
                    f"be aligned to resolution_size={rsize} — stream it at "
                    f"resolution_size=1 instead")
            extra["resolution_size"] = rsize
        # the caller's own base kwargs are forwarded: dropping them would
        # silently ignore a request (a tile hint, a device, …)
        return create_backend(base, kernel_config, model=model,
                              **{**extra, **kw})

    # ── per-load bundle: host arrays + the chunk plan (gotcha 15) ────────
    class _Bundle:
        def __init__(self, data_np, ne, plan):
            self.data = data_np              # load_data already copied it
            self.ne = ne
            self.plan = plan
            self.closed = False

        def free(self):
            # nothing device-side to release (that is the point); but a compute
            # after free must not fall through the "no chunks" branch and
            # return Q = 0 as if it had run.
            self.closed = True
            self.data = {}
            self.plan = []

    def load_data(self, data_np):
        data = dict(data_np)
        if not data:
            # An EMPTY SAMPLE is zero-length arrays (the base's identity path);
            # a dict with no columns has nothing to stream, and fabricating
            # Q = 0 would also break the grads["norm"] contract.
            raise ValueError("streaming: the sample has no columns — pass "
                             "zero-length arrays for an empty sample")
        shape0 = np.shape(next(iter(data.values())))
        if len(shape0) == 0:
            raise ValueError("streaming: every column is per event — got a "
                             f"scalar ({next(iter(data))!r})")
        ne = int(shape0[0])
        for k, v in data.items():
            if np.ndim(v) == 0:
                raise ValueError(f"streaming: column {k!r} is a scalar; every "
                                 f"column is per event")
            if np.shape(v)[0] != ne:
                raise ValueError(
                    f"streaming: column {k!r} has {np.shape(v)[0]} rows, the "
                    f"sample has {ne}")
        step = self.chunk_events
        plan = [(lo, min(lo + step, ne)) for lo in range(0, ne, step)]
        return self._Bundle(data, ne, plan)     # `data` is already a copy

    # ── the stream ───────────────────────────────────────────────────────
    def compute(self, params, data_handle, norm=None, return_p=True):
        h = data_handle
        if getattr(h, "closed", False):
            raise RuntimeError("streaming: this handle was freed; load_data "
                               "again (a freed bundle has no events to stream)")
        if h.ne == 0:                       # the base's own identity path
            sh = self.base.load_data(h.data)
            try:
                return self.base.compute(params, sh, norm=norm,
                                         return_p=return_p)
            finally:
                _release(sh)
        P = np.empty(h.ne, np.float64) if return_p else None
        Q = None
        grads = None
        for lo, hi in h.plan:
            sub = {k: v[lo:hi] for k, v in h.data.items()}
            sh = self.base.load_data(sub)
            try:
                q, g, p = self.base.compute(params, sh, norm=norm,
                                            return_p=return_p)
            finally:
                _release(sh)
            if return_p:
                if p is None:
                    raise RuntimeError(
                        "streaming: the base returned no P with return_p=True "
                        f"({type(self.base).__name__})")
                P[lo:hi] = p
            if Q is None:
                Q = q
                grads = {k: (None if v is None else np.array(v, copy=True))
                         for k, v in g.items()}
                seen = set(g)
            else:
                Q = Q + q
                if set(g) != seen:      # a block that appears/disappears would
                    raise RuntimeError( # leave a silently short gradient
                        "streaming: the base returned different gradient blocks "
                        f"per chunk ({sorted(seen ^ set(g))})")
                for k, v in g.items():
                    if v is None:           # a block this base never provides
                        continue
                    # None in an earlier chunk -> start from this value
                    grads[k] = (np.array(v, copy=True)
                                if grads.get(k) is None else grads[k] + v)
        return Q, grads, P       # Q is never None: the plan is non-empty here

    # ── lifecycle ────────────────────────────────────────────────────────
    def free(self):
        """Release the base; safe from ``__del__`` on a half-built instance."""
        base = self.__dict__.get("base")
        if base is not None:
            base.free()

    def __getattr__(self, name):
        """Forward the base's public surface (``kernel``, ``kernel_stats``,
        ``resolution_size``, …) — a delegate should not hide what it wraps.

        Only reached for attributes this class does not define, and never for
        ``base`` itself (that would recurse before ``__init__`` finished).
        """
        if name.startswith("_") or name == "base":
            raise AttributeError(name)
        return getattr(self.base, name)

    def __del__(self):
        """Teardown must never print: ``free()`` is strict for an explicit call,
        so the ``__del__`` path guards its own."""
        try:
            self.free()
        except Exception:
            pass

    def describe(self):
        bs = self.batch_size if self._base_takes_batch else "n/a"
        return (f"streaming -> {type(self.base).__name__} "
                f"(chunk_events {self.chunk_events}, base batch_size {bs}, "
                f"rsize {self.resolution_size})")