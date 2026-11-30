"""Model vs measurement for the flat ``pwa_gen`` tile cost model.

    python tests/benchmark_cost_model.py                     # the 5 fitted shapes
    python tests/benchmark_cost_model.py --config x.yml --ne 600000

Prints, per shape: the wrapper's own shape numbers and the ones the estimator
derives (they must be equal — the model's inputs cannot drift from the kernel's
dedup maps), the predicted Mev/s, the measured Mev/s, the error, and the two
memory figures (resident bytes per event and the bytes ceiling).

This is a HARNESS, not a gate: it needs a CUDA device, a built kernel and a
quiet GPU, and it prints rather than asserts — per the suite's rule that an
assertion about HOW a kernel runs is a benchmark.
"""
import argparse
import sys
import time

sys.path.insert(0, "tests")

#: the shapes the model was fitted on (see ``tabpwa.backends.cost_model``)
SHAPES = {
    "prod": ("/home/jiangy/github/project94/pwa_workspace/jpsi_eta_pi_pi/"
             "04_model_search/run_423_kmatrix_n_20261119_141110/"
             "config_kn4_plot.yml", 42.2),
    "km": ("tests/config_pwa_gen_km.yml", 78.2),
    "ident": ("tests/config_pwa_gen_ident.yml", 78.1),
    "cp": ("tests/config_pwa_gen_cp.yml", 67.2),
    "delta_2": ("tests/config_pwa_gen_delta_2.yml", 141.2),
}


ARGS = None


def args_ampcache():
    return bool(ARGS and ARGS.ampcache)


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--ne", type=int, default=200_000)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--inner", type=int, default=2)
    ap.add_argument("--ampcache", action="store_true",
                    help="also price the pinned-coefficient cache, whose bytes "
                         "and arithmetic are the same quantity (n_wave*n_proj)")
    args = ap.parse_args()
    ARGS = args

    from benchmark_s0e_variants import _events
    from tabpwa import Fitter
    from tabpwa.backends.core import create_backend
    from tabpwa.backends import cost_model as cm
    from tabpwa.cuda import cost_flat_pwa_gen as cf

    st = cm.device_state()
    print(f"device: {st['cc']} {st['sm']} SM, {st['clock_ghz']:.2f} GHz, "
          f"{st['fp64_lanes']} fp64 lanes/SM, DRAM {st['dram_gbps']:.0f} GB/s")

    shapes = SHAPES if args.config is None else {"cli": (args.config, None)}
    for tag, (cfg, measured_ref) in shapes.items():
        f = Fitter(cfg, backend="numpy_flat")
        kc = f.kernel_config
        params = f.build_params(f.initial_values(seed=1))[0]
        be = create_backend("cuda_flat_pwa_gen_s0e2", kc, model="pwa_gen",
                            batch_size=50_000)
        k = be.kernel
        own = (k.n_wave, k.n_proj, k.n_nz, k.n_uslot, k.n_uniq)
        cost = cf.s0e_tile(kc)
        est = cost.shape
        roof = cost.rate_breakdown(st)
        pred = roof["fp64_mev_s"]

        h = be.load_data(_events(kc, args.ne))
        be.compute(params, h, norm=None)
        t = 1e9
        for _ in range(args.repeat):
            t0 = time.perf_counter()
            for _ in range(args.inner):
                be.compute(params, h, norm=None)
            t = min(t, (time.perf_counter() - t0) / args.inner)
        meas = args.ne / (t * 1e6)
        h.free()
        be.free()

        print(f"{tag:8s} shape own {own} est {est} {'OK' if own == est else 'MISMATCH'}  "
              f"inst {cost.fp64_warp_inst:7.2f}/ev  "
              f"pred {pred:6.1f}  meas {meas:6.1f} Mev/s  "
              f"({(pred / meas - 1) * 100:+5.1f}%)  "
              f"resident {cost.resident_bytes:4d} B/ev  "
              f"sectors~{cost.sectors:4d}/ev  "
              f"roof fp64 {roof['fp64_mev_s']:6.1f} / bytes {roof['bytes_mev_s']:6.0f} "
              f"(binds: {roof['binding']})  "
              f"footprint {cost.footprint_bytes(args.ne) / 2**20:6.1f} MiB  "
              f"peak {cost.peak_bytes(args.ne) / 2**20:6.1f}"
              + (f"   [calibration ref {measured_ref}]" if measured_ref else ""))


def ampcache_rows(args):
    """Model vs measurement for ``ampcache`` — 1 thread per (e,p), one linear
    contraction per iteration, so its cost is ∝ n_wave*n_proj and its cache is
    the same ∝."""
    from benchmark_s0e_variants import _events
    from tabpwa import Fitter
    from tabpwa.backends.core import create_backend
    from tabpwa.backends import cost_model as cm
    from tabpwa.cuda import cost_flat_pwa_gen as cf

    st = cm.device_state()
    for tag, (cfg, _ref) in SHAPES.items():
        f = Fitter(cfg, backend="numpy_flat")
        kc = f.kernel_config
        params = f.build_params(f.initial_values(seed=1))[0]
        be = create_backend("cuda_flat_pwa_gen_ampcache", kc, model="pwa_gen",
                            batch_size=50_000)
        n_wave, n_proj = be.kernel.n_wave, be.kernel.n_proj
        cost = cf.ampcache_tile_cost(n_wave, n_proj,
                                     be.kernel.n_uslot, be.kernel.n_uniq)
        roof = cost.rate_breakdown(st)
        h = be.load_data(_events(kc, args.ne))
        be.compute(params, h, norm=None)          # fills Afix on the first call
        t = 1e9
        for _ in range(args.repeat):
            t0 = time.perf_counter()
            for _ in range(args.inner):
                be.compute(params, h, norm=None)
            t = min(t, (time.perf_counter() - t0) / args.inner)
        meas = args.ne / (t * 1e6)
        h.free()
        be.free()
        print(f"ampcache {tag:8s} N*P {n_wave * n_proj:4d}  "
              f"inst {cost.fp64_warp_inst:6.2f}/ev  "
              f"pred {roof['fp64_mev_s']:6.1f}  meas {meas:6.1f} Mev/s  "
              f"({(roof['fp64_mev_s'] / meas - 1) * 100:+5.1f}%)  "
              f"B/inst {roof['bytes_per_inst']:5.1f}  binds {roof['binding']}  "
              f"bytes roof {roof['bytes_mev_s']:5.0f}  "
              f"footprint {cost.footprint_bytes(args.ne) / 2**20:6.1f} MiB")


if __name__ == "__main__":
    main()
    if args_ampcache():
        ampcache_rows(ARGS)