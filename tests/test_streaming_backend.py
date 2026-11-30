"""The ``streaming`` delegate against the resident path it wraps.

Three things must hold, and they fail differently:

  * NUMBERS — Q and every gradient block add over chunks (a summation-order
    difference only), and ``P`` is written at the chunk's offset, so it must be
    bit-identical.  A grouped objective (``resolution_size > 1``) is additive
    only when no group straddles a chunk, which is why the chunk length is
    floored to whole groups.
  * MEMORY — ``load_data`` must put NOTHING on the device, and a compute must
    not leave the chunk behind.  Measured with ``monitor.free_bytes`` (the
    sampler's MiB quantisation is too coarse for this).
  * CONTRACT — an empty sample takes the base's identity path, ``return_p=False``
    returns no ``P``, and a bad ``resolution_size`` is refused.
"""
import numpy as np
import pytest

from tabpwa.backends import PlainHandle, create_backend
from tabpwa.backends.core import ComputeBackend
from tabpwa.backends.streaming import _release
from tabpwa.monitor import free_bytes, sync

def _require_cuda():
    """Skip only when there is NO device — a broad ``except`` here once masked a
    real signature bug as a skip."""
    from tabpwa.backends.auto_backend import cuda_state

    if not cuda_state().get("has_cuda"):
        pytest.skip("no CUDA device")


def _sample(kc, ne, seed=3):
    """Events strictly inside both interpolation grids (the benchmark's rule)."""
    rng = np.random.default_rng(seed)
    n_bins = int(np.asarray(kc["basis_table"]).shape[1])
    n_fl = int(np.asarray(kc["fl_table"]).shape[-1])
    m_min, m_del = float(kc["m_min"]), float(kc["m_delta"])
    q_min, q_del = float(kc["q_min"]), float(kc["q_delta"])
    n_mass = int(np.max(kc["num_m_index"])) + 1
    n_q = int(np.max(kc["fl_q_index"])) + 1
    n_at = int(np.max(kc["angle_index"])) + 1
    nac = int(np.asarray(kc["angle_k"]).shape[1])
    return {
        "mass": m_min + rng.uniform(0.05, 0.95, (ne, n_mass)) * m_del * n_bins,
        "q": q_min + rng.uniform(0.05, 0.95, (ne, n_q)) * q_del * n_fl,
        "angle": rng.uniform(-np.pi, np.pi, (ne, n_at, nac)),
        "weight": np.ones(ne),
        "bkg": np.full(ne, 0.01),
    }


def _fixture(rel="tests/config_pwa_gen_km.yml"):
    import os

    from tabpwa import Fitter

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, rel)
    if not os.path.exists(path):
        pytest.skip(f"fixture missing: {rel}")
    f = Fitter(path, backend="numpy_flat")
    x = f.initial_values(seed=1)
    return f.kernel_config, f.build_params(x)[0]


def _cmp(a, b, rel, what):
    """Relative max error, COMPLEX-safe (the ck gradient is complex)."""
    a = np.asarray(a)
    b = np.asarray(b)
    scale = max(float(np.max(np.abs(b))), 1e-300)
    err = float(np.max(np.abs(a - b))) / scale
    assert err < rel, f"{what}: {err:.3e} > {rel:.0e}"


@pytest.mark.parametrize("rsize", [1, 17])
@pytest.mark.parametrize("norm", [None, 1.3])
def test_streaming_matches_the_resident_path(rsize, norm):
    """Chunk sums add: Q and every gradient block to 1e-12 relative, P exactly."""
    kc, params = _fixture()
    data = _sample(kc, 4000)
    _require_cuda()
    res = create_backend("cuda_flat_pwa_gen_s0e2", kc, model="pwa_gen",
                         batch_size=1000, resolution_size=rsize)
    stream = create_backend("streaming", kc, model="pwa_gen",
                            base="cuda_flat_pwa_gen_s0e2",
                            batch_size=1000, resolution_size=rsize)
    # the chunk plan is a whole number of groups, and the base's own cap wins
    assert stream.chunk_events % rsize == 0
    h_res = res.load_data(data)
    h_str = stream.load_data(data)
    try:
        q1, g1, p1 = res.compute(params, h_res, norm=norm)
        q2, g2, p2 = stream.compute(params, h_str, norm=norm)
        _cmp(q2, q1, 1e-12, f"Q (rsize {rsize}, norm {norm})")
        assert set(g1) == set(g2), (set(g1) ^ set(g2))
        for k in g1:
            _cmp(g2[k], g1[k], 1e-12, f"grads[{k!r}] (rsize {rsize})")
        assert np.array_equal(p2, p1), "P must be bit-identical (same events)"
    finally:
        h_res.free()
        h_str.free()
        res.free()
        stream.free()


@pytest.mark.parametrize("rsize", [1, 17])
def test_streaming_through_the_fitter(rsize):
    """END TO END: the norm pass (phsp, ``return_p=False``) and the data pass both
    go through ``Fitter.get_nll``, so this exercises the chunked norm integral,
    the chunked objective and the gradient reduction together.

    Compared against the RESIDENT backend that wraps the same kernel — not
    against ``numpy_flat``, which sits at the fp32-cache floor (~1e-8) and would
    hide a real defect in the summation."""
    import os

    from tabpwa import Fitter

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "tests/config_pwa_gen_km.yml")
    if not os.path.exists(path):
        pytest.skip("fixture missing")
    kc, _ = _fixture()
    data, phsp = _sample(kc, 3_000), _sample(kc, 2_000, seed=9)
    _require_cuda()
    f1 = Fitter(path, backend={"name": "cuda_flat_pwa_gen_s0e2",
                               "resolution_size": rsize})
    f2 = Fitter(path, backend={"name": "streaming",
                               "base": "cuda_flat_pwa_gen_s0e2",
                               "chunk_events": 1_000,
                               "resolution_size": rsize})
    for f in (f1, f2):
        f.set_data(data)
        f.set_phsp(phsp)
    x = f1.initial_values(seed=1)
    q1, g1 = f1.get_nll(x)
    q2, g2 = f2.get_nll(x)
    _cmp(q2, q1, 1e-12, f"get_nll Q (rsize {rsize})")
    _cmp(g2, g1, 1e-12, f"get_nll gradient (rsize {rsize})")


def test_streaming_over_a_cuda_pwa_base():
    """The pwa model on CUDA (the third backend named in the docs): a base that
    takes neither ``resolution_size`` nor a per-event flat layout."""
    import os

    from tabpwa import Fitter

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "tests/config_pwa.yml")
    if not os.path.exists(path):
        pytest.skip("fixture missing")
    _require_cuda()
    gen = Fitter(path, backend="numpy_pwa")
    x = gen.initial_values(seed=1)
    data, phsp = gen.generate_toy(x, 1_500, seed=5), gen.generate_phsp(1_500, seed=6)

    def build(spec):
        f = Fitter(path, backend=spec)
        f.set_data(data)
        f.set_phsp(phsp)
        return f

    ref = build("cuda_v4_pwa")
    stream = build({"name": "streaming", "base": "cuda_v4_pwa",
                    "chunk_events": 700})
    q1, g1 = ref.get_nll(x)
    q2, g2 = stream.get_nll(x)
    _cmp(q2, q1, 1e-12, "cuda_v4_pwa Q")
    _cmp(g2, g1, 1e-12, "cuda_v4_pwa gradient")


def test_a_prebuilt_base_keeps_its_group_size():
    """A base INSTANCE is used as given — including its grouping.  A chunk must
    be aligned to ITS ``resolution_size`` or the grouped objective silently
    stops being additive (measured 1e-2 off when the delegate kept rsize 1)."""
    kc, params = _fixture()
    data = _sample(kc, 1_200)
    _require_cuda()
    base = create_backend("cuda_flat_pwa_gen_s0e2", kc, model="pwa_gen",
                          resolution_size=17, batch_size=200)
    st = create_backend("streaming", kc, model="pwa_gen", base=base,
                        chunk_events=300)
    assert st.resolution_size == 17                  # adopted from the instance
    assert st.chunk_events == (300 // 17) * 17       # and the plan is aligned
    h1 = base.load_data(data)
    h2 = st.load_data(data)
    try:
        _cmp(st.compute(params, h2, norm=1.3)[0],
             base.compute(params, h1, norm=1.3)[0], 1e-12, "Q (prebuilt base)")
    finally:
        h1.free()
        h2.free()
        st.free()
        base.free()
    with pytest.raises(ValueError, match="resolution_size"):
        create_backend("streaming", kc, model="pwa_gen", base=base,
                       resolution_size=5)


def test_a_refused_construction_leaves_the_callers_base_alive():
    """A refused ``resolution_size`` must not free the instance the CALLER owns
    (``self.base`` was assigned before the raise, so ``__del__`` freed it)."""
    from tabpwa.backends.streaming import StreamingBackend

    kc, params = _fixture()
    _require_cuda()
    base = create_backend("cuda_flat_pwa_gen_s0e2", kc, model="pwa_gen",
                          resolution_size=17)
    with pytest.raises(ValueError, match="resolution_size"):
        StreamingBackend(kc, base=base, resolution_size=5)
    assert base.kernel is not None, "the refused construction freed the base"
    q = base.compute(params, base.load_data(_sample(kc, 200)), norm=1.3)[0]
    assert np.isfinite(q)
    base.free()


def test_a_base_spec_that_carries_a_group_size_is_reconciled():
    """The same grouping check must run for a DICT spec, which can carry its own
    ``resolution_size`` (a 3.3e-3 silent error before the reconciliation)."""
    kc, params = _fixture()
    data = _sample(kc, 500)
    _require_cuda()
    st = create_backend("streaming", kc, model="pwa_gen",
                        base={"name": "cuda_flat_pwa_gen_s0e2",
                              "resolution_size": 17},
                        chunk_events=100)
    assert st.resolution_size == st.base.resolution_size == 17
    assert st.chunk_events % 17 == 0
    h1 = st.base.load_data(data)
    h2 = st.load_data(data)
    try:
        _cmp(st.compute(params, h2, norm=1.3)[0],
             st.base.compute(params, h1, norm=1.3)[0], 1e-12,
             "Q (dict spec, rsize 17)")
    finally:
        h1.free()
        h2.free()
        st.free()


def test_the_chunk_defaults_to_the_bases_cap_and_floors_to_groups():
    """``chunk_events=None`` takes the base's own ``cap``; a chunk shorter than a
    group is raised to one group (never 0, never straddling a group)."""
    kc, _ = _fixture()
    _require_cuda()
    # batch_size == cap for any rsize==1 build, so 777 would pass even if the
    # default were the delegate's own value; 1e9 is CLAMPED by the C (2^20),
    # which only a real "take the base's cap" can reproduce.
    st = create_backend("streaming", kc, model="pwa_gen",
                        base="cuda_flat_pwa_gen_s0e2", batch_size=10 ** 9)
    assert st.base.kernel.cap == 1 << 20
    assert st.chunk_events == 1 << 20 != 10 ** 9
    st.free()
    st1 = create_backend("streaming", kc, model="pwa_gen",
                         base="cuda_flat_pwa_gen_s0e2", batch_size=777)
    assert st1.chunk_events == 777
    st1.free()
    st2 = create_backend("streaming", kc, model="pwa_gen",
                         base="cuda_flat_pwa_gen_s0e2", resolution_size=17,
                         chunk_events=5)
    assert st2.chunk_events == 17
    st2.free()


@pytest.mark.parametrize("chunk_events,base_batch", [(500, 50_000),
                                                     (4_000, 1_000)])
def test_the_streaming_chunk_is_independent_of_the_base_batch(chunk_events,
                                                             base_batch):
    """``batch_size`` plans the BASE's tile; ``chunk_events`` is what the
    delegate uploads.  Neither constrains the other, and both directions must
    give the resident numbers: a chunk SMALLER than the base's cap and one
    LARGER than it."""
    kc, params = _fixture()
    ne = 4_000
    data = _sample(kc, ne)
    _require_cuda()
    res = create_backend("cuda_flat_pwa_gen_s0e2", kc, model="pwa_gen",
                         batch_size=base_batch)
    stream = create_backend("streaming", kc, model="pwa_gen",
                            base="cuda_flat_pwa_gen_s0e2",
                            batch_size=base_batch,
                            chunk_events=chunk_events)
    assert stream.chunk_events == chunk_events          # rsize 1: no flooring
    h_res = res.load_data(data)
    h_str = stream.load_data(data)
    try:
        assert len(h_str.plan) == -(-ne // chunk_events)
        q1, g1, p1 = res.compute(params, h_res, norm=1.3)
        q2, g2, p2 = stream.compute(params, h_str, norm=1.3)
        _cmp(q2, q1, 1e-12, "Q")
        for k in g1:
            _cmp(g2[k], g1[k], 1e-12, f"grads[{k!r}]")
        assert np.array_equal(p2, p1)
    finally:
        h_res.free()
        h_str.free()
        res.free()
        stream.free()


def test_every_backend_handle_is_freeable():
    """The delegate frees each chunk's handle; the CPU handles ARE dicts, so the
    contract is a dict SUBCLASS with a no-op ``free`` (``PlainHandle``) rather
    than duck typing — that is why generic code needs no ``hasattr``."""
    kc, _ = _fixture()
    data = _sample(kc, 200)
    be = create_backend("numpy_flat", kc, model="pwa_gen")
    h = be.load_data(data)
    assert isinstance(h, PlainHandle) and isinstance(h, dict)
    assert h["data"] is data          # zero copy: the caller's own dict
    assert callable(h.free)
    h.free()
    h.free()                          # idempotent
    be.free()
    # ... and the other two NumPy bases (a different model, a different layout)
    import os

    from tabpwa import Fitter

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for rel, model_name, backend in (("tests/config_pwa.yml", "pwa", "numpy_pwa"),
                                     ("tests/config_angle.yml",
                                      "flavour_tag_mix", "numpy")):
        path = os.path.join(root, rel)
        if not os.path.exists(path):
            pytest.skip(f"fixture missing: {rel}")
        f = Fitter(path, backend=backend)
        # the HANDLE contract only: `numpy` (TD) needs a 24-row sample to
        # compute, but load_data itself is what changed here
        hp = create_backend(backend, f.kernel_config, model=model_name).load_data(
            {"mass": np.zeros((3, 1))})
        assert isinstance(hp, PlainHandle) and callable(hp.free)
        hp.free()


@pytest.mark.parametrize("rsize", [1, 17])
def test_the_delegate_is_not_cuda_specific(rsize):
    """``base`` is any registered backend: over ``numpy_flat`` the delegate must
    reproduce the reference exactly (no GPU needed at all), which is also the
    CPU-only coverage of the chunking/accumulation logic."""
    kc, params = _fixture()
    ne = 1_200
    data = _sample(kc, ne)
    ref = create_backend("numpy_flat", kc, model="pwa_gen", resolution_size=rsize)
    stream = create_backend("streaming", kc, model="pwa_gen", base="numpy_flat",
                            batch_size=200, chunk_events=500,
                            resolution_size=rsize)
    assert stream.chunk_events == (500 // rsize) * rsize
    h_ref = ref.load_data(data)
    h_str = stream.load_data(data)
    try:
        q1, g1, p1 = ref.compute(params, h_ref, norm=1.3)
        q2, g2, p2 = stream.compute(params, h_str, norm=1.3)
        _cmp(q2, q1, 1e-12, f"Q (rsize {rsize})")
        for k in g1:
            _cmp(g2[k], g1[k], 1e-12, f"grads[{k!r}] (rsize {rsize})")
        assert np.array_equal(p2, p1)
    finally:
        _release(h_ref)
        _release(h_str)
        ref.free()
        stream.free()


def test_the_delegate_streams_a_non_flat_model():
    """Not flat-specific either: the same delegate over ``numpy_pwa`` (the plain
    ``pwa`` model, CPU) must reproduce it exactly."""
    import os

    from tabpwa import Fitter

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "tests/config_pwa.yml")
    if not os.path.exists(path):
        pytest.skip("fixture missing")
    gen = Fitter(path, backend="numpy_pwa")
    x = gen.initial_values(seed=1)
    data = gen.generate_toy(x, 1_500, seed=5)
    phsp = gen.generate_phsp(1_500, seed=6)

    def build(spec):
        f = Fitter(path, backend=spec)
        f.set_data(data)
        f.set_phsp(phsp)
        return f

    ref = build("numpy_pwa")
    stream = build({"name": "streaming", "base": "numpy_pwa",
                    "chunk_events": 700})
    q1, g1 = ref.get_nll(x)
    q2, g2 = stream.get_nll(x)
    _cmp(q2, q1, 1e-12, "pwa Q")
    _cmp(g2, g1, 1e-12, "pwa gradient")


def test_a_grouped_stream_needs_a_base_with_groups():
    """A base without a grouped objective cannot have its chunks aligned to
    groups, so a grouped stream is refused instead of silently per-event.

    ``numpy_pwa`` belongs to the ``pwa`` model (not ``pwa_gen``) and takes no
    ``resolution_size`` — a pwa_gen base would have raised for the wrong reason.
    """
    import os

    from tabpwa import Fitter
    from tabpwa.backends import backend_class

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "tests/config_pwa.yml")
    if not os.path.exists(path):
        pytest.skip("fixture missing")
    kc = Fitter(path, backend="numpy_pwa").kernel_config
    assert "resolution_size" not in __import__("inspect").signature(
        backend_class("numpy_pwa", "pwa").__init__).parameters
    with pytest.raises(ValueError, match="grouped objective"):
        create_backend("streaming", kc, model="pwa", base="numpy_pwa",
                       resolution_size=17)


def test_the_default_base_resolves_to_a_leaf_of_this_model():
    """The default is ``auto``: it must resolve to a registered LEAF for the
    model (never to another delegate) and produce a usable chunk."""
    from tabpwa.backends import backend_tags

    kc, _ = _fixture()
    stream = create_backend("streaming", kc, model="pwa_gen")
    name = getattr(stream.base, "chosen", None) or getattr(stream.base, "name", None)
    assert name and name != "streaming", name
    assert "delegate" not in backend_tags(name, "pwa_gen"), name
    stream.free()


def test_no_sample_memory_is_held_on_the_device():
    """The whole point, measured: the streaming load puts nothing on the device
    and a compute does not leave its chunk behind, against a resident load of
    the same sample (a shape whose footprint is actually visible).

    What this does and does not prove: it is a STEADY-STATE gate.  A handle
    that is dropped but not freed is reclaimed by the wrapper's own
    ``__del__`` (verified by mutating the ``finally: sh.free()`` — the bound
    still passes), so the assertion cannot see that; what it catches is memory
    that SURVIVES the call, which is the failure that matters.  The ``finally``
    exists so the release is deterministic rather than refcount-timing, which
    is what keeps the peak at one chunk.
    """
    kc, params = _fixture("tests/config_pwa_gen_cp.yml")
    data = _sample(kc, 200_000)
    _require_cuda()
    res = create_backend("cuda_flat_pwa_gen_s0e2", kc, model="pwa_gen")
    stream = create_backend("streaming", kc, model="pwa_gen",
                            base="cuda_flat_pwa_gen_s0e2",
                            batch_size=100_000)
    free_bytes()                      # the probe's own context
    stream.compute(params, stream.load_data(data), norm=1.3)   # warm-up: the
    sync()                                                      # pool is populated
    base = free_bytes()
    h_res = res.load_data(data)
    sync()
    resident = base - free_bytes()
    h_res.free()
    del res
    sync()
    base = free_bytes()
    h_str = stream.load_data(data)
    sync()
    after_load = base - free_bytes()
    stream.compute(params, h_str, norm=1.3)
    sync()
    after_compute = base - free_bytes()
    h_str.free()
    stream.free()
    assert resident > 20 * 2 ** 20, (
        f"resident load was only {resident / 2**20:.1f} MiB — the fixture no "
        f"longer has a visible footprint")
    # The driver's page bookkeeping is ±4 MiB on this box (measured: a steady
    # state of 0 reads as 4.00 MiB), so the bound is 8 — the claim being gated
    # is 0 vs the resident ~78 MiB, and the failure mode (a retained chunk) is
    # ~38 MiB on this fixture (376 B/event x 100 000).
    assert after_load < 8 * 2 ** 20, (
        f"load held {after_load / 2**20:.2f} MiB on the device")
    assert after_compute < 8 * 2 ** 20, (
        f"a compute left {after_compute / 2**20:.2f} MiB behind")


def test_return_p_false_and_empty_sample():
    kc, params = _fixture()
    data = _sample(kc, 3000)
    _require_cuda()
    stream = create_backend("streaming", kc, model="pwa_gen",
                            base="cuda_flat_pwa_gen_s0e2", batch_size=1000)
    h = stream.load_data(data)
    q, g, p = stream.compute(params, h, norm=None, return_p=False)
    assert p is None and np.isfinite(q)
    h.free()
    # the empty-sample branch loads ONE base handle; it must not leave it behind
    seen = []
    real = stream.base.load_data

    def spy(arg):
        hh = real(arg)
        seen.append(hh)
        return hh

    stream.base.load_data = spy
    empty = stream.load_data({k: v[:0] for k, v in data.items()})
    q0 = stream.compute(params, empty, norm=None)[0]
    empty.free()
    stream.free()
    assert q0 == 0.0, f"an empty sample is the identity, got Q={q0}"
    assert len(seen) == 1 and seen[0].ptr is None, (
        "the empty-sample base handle was not freed")


def test_the_delegate_forwards_the_bases_surface():
    """``kernel`` / ``kernel_stats`` must not be hidden by the wrapper."""
    kc, _params = _fixture()
    _require_cuda()
    stream = create_backend("streaming", kc, model="pwa_gen",
                            base="cuda_flat_pwa_gen_s0e2")
    assert stream.kernel is stream.base.kernel          # forwarded
    assert stream.resolution_size == stream.base.resolution_size
    with pytest.raises(AttributeError):                 # and honestly refuses
        stream.no_such_attribute
    stream.free()


def test_a_freed_handle_refuses_instead_of_returning_zero():
    """``free`` releases nothing device-side, so a later compute must raise
    rather than fall through the "no chunks" branch with Q = 0."""
    kc, params = _fixture()
    data = _sample(kc, 2_000)
    _require_cuda()
    stream = create_backend("streaming", kc, model="pwa_gen",
                            base="cuda_flat_pwa_gen_s0e2", batch_size=1_000)
    h = stream.load_data(data)
    h.free()
    with pytest.raises(RuntimeError):
        stream.compute(params, h, norm=1.3)
    stream.free()


class _StubBase(ComputeBackend):
    """A base for the contract paths a real kernel never produces."""

    def __init__(self, keys_per_call, p_none=False):
        self.keys_per_call = list(keys_per_call)
        self.p_none = bool(p_none)
        self.calls = 0

    def load_data(self, data):
        return PlainHandle(dict(data))

    def compute(self, params, h, norm=None, return_p=True):
        keys = self.keys_per_call[min(self.calls, len(self.keys_per_call) - 1)]
        self.calls += 1
        n = len(h["mass"])
        g = {k: np.full(2, float(n)) for k in keys}
        return float(n), g, (None if self.p_none else np.zeros(n))


def _stub_stream(kc, base, chunk_events=2):
    from tabpwa.backends.streaming import StreamingBackend
    return StreamingBackend(kc, base=base, chunk_events=chunk_events)


def test_a_drifting_gradient_key_set_is_refused():
    """A block in one chunk and not the next would leave a silently short sum."""
    kc, params = _fixture()
    st = _stub_stream(kc, _StubBase([["a"], ["b"]]))
    h = st.load_data(_sample(kc, 4))
    with pytest.raises(RuntimeError, match="different gradient blocks"):
        st.compute(params, h, norm=None)
    h.free()
    st.free()


def test_a_base_that_ignores_return_p_is_refused():
    kc, params = _fixture()
    st = _stub_stream(kc, _StubBase([["a"]], p_none=True))
    h = st.load_data(_sample(kc, 4))
    with pytest.raises(RuntimeError, match="no P"):
        st.compute(params, h, norm=None, return_p=True)
    h.free()
    st.free()


def test_a_clean_stub_base_is_summed():
    """The same stub, well behaved: the delegate adds its per-chunk values."""
    kc, params = _fixture()
    st = _stub_stream(kc, _StubBase([["a"]]))
    h = st.load_data(_sample(kc, 5))
    q, g, p = st.compute(params, h, norm=None)
    assert q == pytest.approx(5.0) and g["a"][0] == pytest.approx(5.0)
    assert p.shape == (5,)
    h.free()
    st.free()


def test_load_refuses_a_malformed_sample():
    """No columns, a scalar column, or ragged rows are named errors, not an
    IndexError or a silently short sample."""
    kc, _ = _fixture()
    st = _stub_stream(kc, _StubBase([["a"]]))
    with pytest.raises(ValueError, match="no columns"):
        st.load_data({})
    with pytest.raises(ValueError, match="per event"):
        st.load_data({"mass": 1.0})
    with pytest.raises(ValueError, match="per event"):
        st.load_data({"mass": np.zeros((4, 1)), "weight": 2.0})
    with pytest.raises(ValueError, match="rows"):
        st.load_data({"mass": np.zeros((4, 1)), "weight": np.ones(3)})
    st.free()


def test_describe_and_the_private_name_refusal():
    kc, _ = _fixture()
    st = _stub_stream(kc, _StubBase([["a"]]))
    text = st.describe()
    assert "chunk_events 2" in text and "rsize 1" in text
    assert "batch_size n/a" in text          # a pre-built base's is not ours
    with pytest.raises(AttributeError):
        st._no_such_private
    st.free()


def test_teardown_of_a_half_built_instance_is_silent():
    """``free()`` reads ``base`` from ``__dict__`` (so a half-built instance is
    safe) and ``__del__`` guards it anyway; neither may raise or print."""
    from tabpwa.backends.streaming import StreamingBackend

    s = object.__new__(StreamingBackend)
    s.free()                                  # nothing yet: a no-op
    del s                                     # __del__ -> free() -> no-op


def test_a_bad_group_size_is_refused():
    from tabpwa.backends.streaming import StreamingBackend

    with pytest.raises(ValueError, match="resolution_size"):
        StreamingBackend({}, base="cuda_flat_pwa_gen_s0e2", resolution_size=0)
    with pytest.raises(ValueError, match="chunk_events"):
        StreamingBackend({}, base="cuda_flat_pwa_gen_s0e2", chunk_events=0)
    with pytest.raises(ValueError, match="resolution_size"):
        StreamingBackend({}, base="cuda_flat_pwa_gen_s0e2", resolution_size=0)