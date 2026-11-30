"""Resident vs streaming: the real comparison, same shape, same params.

    python tests/benchmark_streaming.py                 # 200 k and 600 k, prod shape
    python tests/benchmark_streaming.py --ne 2_000_000 --rsize 17

Prints, per sample size: the device memory held at ``load_data``, the held
memory after a compute (the streaming path must be back to nothing), and the
per-compute wall time.  The ratio is the price of not keeping the sample: the
base's ``load_data`` runs the interpolation fills, so a streamed iteration pays
them again for every chunk.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEFAULT_CONFIG = ("/home/jiangy/github/project94/pwa_workspace/jpsi_eta_pi_pi/"
                  "04_model_search/run_423_kmatrix_n_20261119_141110/"
                  "config_kn4_plot.yml")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--ne", default="200000,600000")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--inner", type=int, default=1)
    ap.add_argument("--batch", type=int, default=50_000)
    ap.add_argument("--rsize", type=int, default=1)
    ap.add_argument("--chunks", default="",
                    help="comma list of stream chunk sizes; empty = the base's "
                         "cap.  A bigger chunk holds more device memory and "
                         "pays the per-chunk fixed costs fewer times.")
    ap.add_argument("--norm", type=float, default=1.3)
    args = ap.parse_args()

    import os

    from benchmark_s0e_variants import _events
    from tabpwa import Fitter
    from tabpwa.backends import create_backend
    from tabpwa.monitor import free_bytes, sync

    if not os.path.exists(args.config):
        sys.exit(f"config not found: {args.config}")
    f = Fitter(args.config, backend="numpy_flat")
    kc = f.kernel_config
    params = f.build_params(f.initial_values(seed=1))[0]
    print(f"shape n_wave={len(params['ck'])} n_basis={len(params['coeff'])} "
          f"rsize={args.rsize} batch={args.batch}  norm={args.norm}")

    specs = [("resident", "cuda_flat_pwa_gen_s0e2")]
    chunks = [int(x) for x in args.chunks.split(",") if x.strip()]
    if chunks:
        for c in chunks:
            specs.append((f"stream {c}", {"name": "streaming",
                                          "base": "cuda_flat_pwa_gen_s0e2",
                                          "batch_size": args.batch,
                                          "chunk_events": c}))
    else:
        specs.append(("streaming", {"name": "streaming",
                                    "base": "cuda_flat_pwa_gen_s0e2",
                                    "batch_size": args.batch}))

    for ne in [int(x) for x in args.ne.split(",")]:
        data = _events(kc, ne)
        print(f"── ne = {ne}")
        result = {}
        per_event = None
        for label, spec in specs:
            free_bytes()
            sync()
            be = create_backend(spec, kc, model="pwa_gen",
                                batch_size=args.batch,
                                resolution_size=args.rsize)
            base = free_bytes()
            h = be.load_data(data)
            sync()
            at_load = base - free_bytes()
            be.compute(params, h, norm=args.norm)
            sync()
            after = base - free_bytes()
            t = 1e9
            for _ in range(args.repeat):
                t0 = time.perf_counter()
                for _ in range(args.inner):
                    be.compute(params, h, norm=args.norm)
                t = min(t, (time.perf_counter() - t0) / args.inner)
            result[label] = t
            cap = getattr(be, "chunk_events", None)
            if label == "resident":
                # the slope, allocator rounding included: a streaming chunk's
                # PEAK is this times its chunk length (the row above measures
                # the STEADY state, i.e. after the chunk was freed)
                per_event = at_load / ne
            print(f"  {label:9s} load {at_load / 2**20:8.1f} MiB   "
                  f"held after compute {after / 2**20:7.1f} MiB   "
                  f"{t * 1e3:8.2f} ms  {ne / (t * 1e6):6.2f} Mev/s"
                  + (f"   chunk {cap}  peak ~{cap * per_event / 2**20:6.1f} MiB"
                     if cap else ""))
            h.free()
            be.free()
            del be
            sync()
        for label in result:
            if label != "resident":
                print(f"  => {label} is "
                      f"{result[label] / result['resident']:.2f}x the resident "
                      f"time per compute")
        del data


if __name__ == "__main__":
    main()