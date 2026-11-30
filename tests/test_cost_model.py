"""The flat-tile cost model: the kernels' ``CostModel`` against its calibration.

Two layers are gated separately, because they fail differently:

  * ``tabpwa/cuda/cost_flat_pwa_gen.py`` — the per-event WORK and the memory
    tiers of one kernel.  Device-independent, so the gates pin the instruction
    count and the byte totals against ncu counts and ``free_bytes``.
  * ``tabpwa/backends/cost_model.py`` — the DEVICE facts and the discovery.  Its
    rate needs the live clock, so it is only checked for shape; the harness
    ``tests/benchmark_cost_model.py`` measures it.

The interface group asserts the thing the object exists for: a backend declares
``cost_model`` at registration, the shared module finds it through the registry
(no name list), and an INCOMPLETE model fails at construction instead of
reporting 0 B — which is what a dict with ``.get(key, ())`` did.
"""
import pytest

from tabpwa.backends import cost_model as cm
from tabpwa.backends.core import backend_class
from tabpwa.cuda import cost_flat_pwa_gen as cf

DEV = {"sm": 46, "clock_ghz": 2.32, "fp64_lanes": 2, "dram_gbps": 672.0}


# ── the work ────────────────────────────────────────────────────────────
@pytest.mark.parametrize("name", sorted(cf.MEASURED_S0E))
def test_the_tile_formula_reproduces_the_measured_pipe_count(name):
    """ncu counted 157.78 / 79.13 / 79.13 / 95.08 / 36.88 fp64 warp instructions
    per event on these five shapes; the phase formula must land on them."""
    ref = cf.MEASURED_S0E[name]
    cost = cf.s0e_tile_cost(*ref["shape"])
    assert abs(cost.fp64_warp_inst / ref["fp64"] - 1.0) < 0.05, (
        f"{name}: model {cost.fp64_warp_inst:.2f} vs measured {ref['fp64']:.2f}")


def test_the_lane_quantisation_is_what_makes_two_shapes_cost_the_same():
    """km (2 waves, 10 nnz) and ident (4 waves, 20 nnz) measured the SAME
    79.125 fp64 instructions: both fit one warp in phases A/C and one in D."""
    km = cf.s0e_tile_cost(2, 3, 10, 5, 2)
    ident = cf.s0e_tile_cost(4, 3, 20, 10, 4)
    assert km.fp64_warp_inst == pytest.approx(ident.fp64_warp_inst)
    assert km.warps["A"] == ident.warps["A"] == 1
    assert km.warps["D"] == ident.warps["D"] == 1
    cp = cf.s0e_tile_cost(8, 3, 40, 20, 8)      # one more wave crosses a warp
    assert cp.warps["A"] == 2 and cp.warps["D"] == 2


def test_the_shared_helpers_are_the_quantisation_itself():
    """A phase packs ``ceil(items/32)`` warps and never exceeds the block's 8;
    a warp-per-event phase assigns one warp to an event and never shares one."""
    assert [cf.warps_packed(n) for n in (1, 32, 33, 208, 256, 10 ** 6)] == \
        [1, 1, 2, 7, 8, 8]
    assert [cf.warps_per_event(n) for n in (1, 8, 9, 64)] == [1, 8, 8, 8]
    assert cf.warps_packed(256) == cf.warps_per_event(8) == 8


@pytest.mark.parametrize("name", sorted(cf.MEASURED_AMPCACHE))
def test_ampcache_reproduces_the_measured_pipe_count(name):
    """The pinned-coefficient cache: 28.13 / 13.00 / 5.44 fp64 instructions per
    event were counted with ncu on prod / cp / km."""
    ref = cf.MEASURED_AMPCACHE[name]
    cost = cf.ampcache_tile_cost(*ref["shape"])
    assert abs(cost.fp64_warp_inst / ref["fp64"] - 1.0) < 0.12, (
        f"{name}: model {cost.fp64_warp_inst:.2f} vs measured {ref['fp64']:.2f}")


# ── the rate ────────────────────────────────────────────────────────────
def test_rate_is_linear_in_the_fp64_lanes():
    """The device enters once, as lanes/SM: a 1:2 part (32 lanes) must predict
    more than 8x the rate of a 1:64 part on the same instruction count (below
    16x because the per-event path is paid once)."""
    cost = cf.s0e_tile_cost(*cf.MEASURED_S0E["prod"]["shape"])
    slow = cost.mev_s(dict(DEV, fp64_lanes=2))
    fast = cost.mev_s(dict(DEV, fp64_lanes=32))
    assert 8.0 < fast / slow < 16.0


def test_the_bytes_roof_is_far_above_the_measured_rate():
    """Why the tile is modelled as fp64-bound: memory cannot bind on a 1:64
    part, and the measurement agrees (86 % pipe, 2.6 % DRAM)."""
    cost = cf.s0e_tile_cost(*cf.MEASURED_S0E["prod"]["shape"])
    roof = cost.rate_breakdown(DEV)
    assert roof["binding"] == "fp64"
    assert roof["bytes_mev_s"] > 10 * cf.MEASURED_S0E["prod"]["mev_s"]


def test_the_pinned_cache_reads_one_array_but_holds_three():
    """Footprint ≠ stream.  The contraction streams ``Afix`` only (8·N·P), but the
    load also allocates the s0e ``us``/``amp`` caches and keeps them, so the
    resident figure is 8·(n_uslot + n_uniq·P + N·P) + the I/O trio — measured
    1140 B/ev against 1128 modelled (the difference is cudaMalloc rounding)."""
    cost = cf.ampcache_tile_cost(26, 2, 48, 19)
    assert cost.resident_bytes == 8 * (48 + 2 * 19 + 26 * 2 + 3)
    assert cost.stream_bytes == 8 * 26 * 2
    assert cost.stream_bytes < cost.resident_bytes / 2
    roof = cost.rate_breakdown(DEV)
    assert roof["bytes_per_inst"] == pytest.approx(
        cost.stream_bytes / cost.fp64_warp_inst)


def test_ampcache_intensity_is_shape_invariant():
    """The STREAM per instruction does not move with the shape (~16 B/inst once
    N·P dominates; the tiny ``km`` shape is the one that deviates), so whether
    this leaf is bandwidth-bound is decided by the device, not the config."""
    big = [cf.ampcache_tile_cost(*cf.MEASURED_AMPCACHE[k]["shape"])
           for k in ("prod", "cp")]
    ratios = [c.stream_bytes / c.fp64_warp_inst for c in big]
    assert max(ratios) / min(ratios) < 1.15, ratios
    assert 13.0 < min(ratios) and max(ratios) < 16.5, ratios


# ── the memory tiers ────────────────────────────────────────────────────
@pytest.mark.parametrize("case", sorted({k[0] for k in cf.MEASURED_LOAD_MIB}))
@pytest.mark.parametrize("ne", sorted({k[1] for k in cf.MEASURED_LOAD_MIB}))
def test_the_sample_footprint_is_exact_not_bytes_per_event(case, ne):
    """``free_bytes`` at ``load_data``, production shape: every per-event array is
    its own ``cudaMalloc`` and the driver rounds each up to 2 MiB, so the total is
    ``sum(ceil(need/g)*g)`` — the measured 138 / 412 / 218 / 652 MiB, exactly."""
    cost = (cf.s0e_tile_cost(26, 2, 130, 48, 19) if case == "s0e"
            else cf.ampcache_tile_cost(26, 2, 48, 19))
    want = cf.MEASURED_LOAD_MIB[(case, ne)]
    got = cost.sample_bytes(ne) / 2 ** 20
    assert got == pytest.approx(want, abs=0.01), (case, ne, got, want)


@pytest.mark.parametrize("name", sorted(cf.MEASURED_S0E))
def test_resident_bytes_is_exact(name):
    """8 * (n_uslot + n_uniq*n_proj + 3) — the caches plus weight/bkg/P."""
    N, P, A, U, Q = cf.MEASURED_S0E[name]["shape"]
    assert cf.s0e_tile_cost(N, P, A, U, Q).resident_bytes == 8 * (U + Q * P + 3)


def test_the_cap_tier_is_allocated_once_at_init_not_per_load():
    """``cap = gps02_chunk(batch_size, rsize)``: the chunk scratch exists from
    ``create`` and does not grow with the sample, so it is counted once at
    ``cap`` elements — never ``x ne`` — and the model STORES the cap, so no
    caller has to pass it."""
    g = 2 * 1024 * 1024
    cost = cm.CostModel(10.0, (48, 38, 1, 1, 1), cap_allocs=(8 * 2, 8, 8),
                        chunk_cap=cf.pick_cap(50_000, 1))
    # 50k * 24 B = 1.2 MB, one pool block -> one page
    assert cost.cap == 50_000
    assert cost.chunk_bytes() == g                  # no argument needed
    assert cost.chunk_bytes(20_000) == g            # ... an override still wins
    for ne in (200_000, 8_700_000):
        assert (cost.footprint_bytes(ne)
                == cost.sample_bytes(ne) + g + cost.context_bytes())
    # a model built WITHOUT the create-time inputs cannot answer, and says so
    bare = cm.CostModel(10.0, (48, 38, 1, 1, 1), cap_allocs=(8 * 2, 8, 8))
    with pytest.raises(ValueError):
        bare.chunk_bytes()


@pytest.mark.parametrize("batch_size,rsize", [(50_000, 1), (50_000, 17),
                                              (10, 17)])
def test_pick_cap_mirrors_the_wrapper(batch_size, rsize):
    """The cost model's chunk length is a MIRROR of ``gps02_chunk`` (a predictor
    is built before a backend exists), so it is pinned against ``kernel.cap``."""
    pytest.importorskip("numpy")
    import os

    from tabpwa import Fitter
    from tabpwa.backends.core import create_backend

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "tests/config_pwa_gen_km.yml")
    if not os.path.exists(path):
        pytest.skip("fixture missing")
    kc = Fitter(path, backend="numpy_flat").kernel_config
    try:
        be = create_backend("cuda_flat_pwa_gen_s0e2", kc, model="pwa_gen",
                            batch_size=batch_size, resolution_size=rsize)
    except Exception as e:                      # no CUDA / no build
        pytest.skip(f"cannot build the kernel: {type(e).__name__}")
    try:
        assert cf.pick_cap(batch_size, rsize) == be.kernel.cap
    finally:
        be.free()


def test_the_three_memory_tiers_are_separate():
    """per event x ne  +  cap scratch (create)  +  fixed (one pool page)."""
    pytest.importorskip("numpy")
    import os

    from tabpwa import Fitter

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "tests/config_pwa_gen_km.yml")
    if not os.path.exists(path):
        pytest.skip("fixture missing")
    kc = Fitter(path, backend="numpy_flat").kernel_config
    cost = cf.s0e_tile(kc)
    g = 2 * 1024 * 1024
    assert len(cost.fixed_allocs) > 20
    total = sum(cost.fixed_allocs)
    assert cost.context_bytes() % g == 0
    assert total <= cost.context_bytes() < total + g
    assert cost.cap_allocs == ()
    assert cost.transient_allocs                       # the load's peak copies
    assert cost.peak_bytes(600_000) > cost.footprint_bytes(600_000)


# ── the interface, and what the object fixes ────────────────────────────
def test_an_incomplete_model_fails_instead_of_reporting_zero():
    """This is why a CostModel beats a dict: ``cost.get("allocs") or ()`` would
    silently say 0 B for a model that forgot its arrays."""
    with pytest.raises(ValueError):
        cm.CostModel(10.0, ())                          # no allocations
    with pytest.raises(ValueError):
        cm.CostModel(0.0, (1,))                         # no work
    with pytest.raises(ValueError):
        cm.CostModel(10.0, (1,), stream_bytes=99)       # stream > footprint
    with pytest.raises(ValueError):
        cm.CostModel(10.0, (1,), fixed=(-1,))           # negative tier


def test_a_registered_model_is_discovered_without_a_name_list():
    """The interface: ``cost_model`` is declared at registration and read off
    the class.  gen2/s0c declare none (they switch binding pipe with the
    shape), so the estimator answers None instead of guessing."""
    for name in ("cuda_flat_pwa_gen_s0e", "cuda_flat_pwa_gen_s0e2",
                 "cuda_flat_pwa_gen_ampcache"):
        cls = backend_class(name, "pwa_gen")
        # the SHIM must be the winning registration: a name registered twice
        # keeps the last import's class, and the shim is what declares the model
        assert cls.__module__.endswith("_backend"), (name, cls.__module__)
        assert callable(getattr(cls, "cost_model", None)), name
    for name in ("cuda_flat_pwa_gen2", "cuda_flat_pwa_gen_s0c"):
        assert getattr(backend_class(name, "pwa_gen"), "cost_model", None) is None
    assert cm.estimate({}, backend="cuda_flat_pwa_gen2", device=DEV) is None
    assert cm.estimate({}, backend="not_a_backend", device=DEV) is None


def test_estimate_is_the_declared_models_own_rate():
    """No second implementation in the shared module."""
    pytest.importorskip("numpy")
    import os

    from tabpwa import Fitter

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "tests/config_pwa_gen_km.yml")
    if not os.path.exists(path):
        pytest.skip("fixture missing")
    kc = Fitter(path, backend="numpy_flat").kernel_config
    for name, fn in (("cuda_flat_pwa_gen_s0e2", cf.s0e_tile),
                     ("cuda_flat_pwa_gen_ampcache", cf.ampcache)):
        assert cm.estimate(kc, backend=name, device=DEV) == pytest.approx(
            fn(kc).mev_s(DEV))


def test_the_formula_reads_the_same_shape_the_wrapper_derives():
    """The estimator calls the wrapper's own dedup helpers; a second copy is how
    the ``basis_kind`` key was silently wrong once."""
    pytest.importorskip("numpy")
    import os

    from tabpwa import Fitter

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cases = {
        "tests/config_pwa_gen_km.yml": (2, 3, 10, 5, 2),
        "tests/config_pwa_gen_ident.yml": (4, 3, 20, 10, 4),
        "tests/config_pwa_gen_cp.yml": (8, 3, 40, 20, 8),
        "tests/config_pwa_gen_delta_2.yml": (4, 1, 12, 3, 4),
    }
    for rel, want in cases.items():
        path = os.path.join(root, rel)
        if not os.path.exists(path):
            pytest.skip(f"fixture missing: {rel}")
        kc = Fitter(path, backend="numpy_flat").kernel_config
        assert cf.s0e_tile(kc).shape == want, rel