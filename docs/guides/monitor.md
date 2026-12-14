# System monitor — implementation

`tabpwa.monitor`: subprocess sampling and the `free_bytes` point probe.

## System monitor (`tabpwa.monitor`)

ONE sampling entry point, used by `benchmarks/ctpwa_kketa/mem.py` /
`mem_shard.py`, the device-memory leak gates and any harness that wants a peak
or a series:

```python
with create_monitor(what=("gpu_used", "gpu_total", "hwm"), interval=0.05) as mon:
    mon.mark("load"); ...; mon.mark("nll")
res = mon.close()                       # idempotent; get_results() works mid-run too
res.peak("gpu_used", phase="nll"); res.series("hwm"); res.summary()
```

**The sampling runs in a SUBPROCESS** — one `nvidia-smi --query-gpu=… -lms N` child
for the whole run, whose stdout a single parent thread only drains.  A sampling
THREAD would share the GIL and the CUDA context with the timed region and perturb
the numbers it reports, which is why it is not one.  The SAMPLER therefore
**creates no CUDA context** — it reads the driver — and cannot inflate the
memory it measures.  The separate `free_bytes()` point probe DOES initialise the primary
context on its first call — which is exactly why it is not part of the sampler
and is not used for a peak.  `nvidia-smi` reads the driver, so MiB is the
granularity — a gate that needs exact BYTES uses `monitor.free_bytes()` /
`monitor.sync()`, the `libcudart`-via-`ctypes` point probe (the single copy,
in `src/`; there is no test-side copy).

**`what=` selects the FIELDS and the MECHANISM.**  Any `gpu_*` field starts the
child and only those columns are requested; a host-only request (`rss`, `hwm`)
starts no child, no pipe and no thread, so a `cpu_*` benchmark is structurally
GPU-free and a GPU-less box behaves identically.  `what=()` is legal (timing
only).  An **unknown** field name raises, listing the valid ones; `peak`/`series`
of a field that was **not requested** raises with what this monitor does sample —
which is a different answer from a requested field the box cannot provide
(`None`).  Collapsing the two is the silent failure this API exists to avoid.

**A memory GATE is written on `free_bytes()` (bytes), never on the sampler.**
The sampler is MiB-granular by construction (`nvidia-smi`), and a phase peak can
also catch the neighbouring step's frees because a `mark()` is not a barrier.
MEASURED: the mask-change leak gate migrated onto `gpu_used` with its 2 MiB bound
produced a 4 MiB spread and failed inside the suite while passing in isolation —
a bound at the sampler's quantisation measures the box's quietness, not a leak.
The rule is: the sampler for a PEAK or a SERIES (a benchmark's resident memory),
`free_bytes()` for a before/after assertion (a leak gate).

`close()` is safe on the normal path, on an exception and twice over (`terminate`
→ `wait` → `kill`, plus an `atexit` reaper), because the recipe it replaces —
`nvidia-smi -lms 100 … & kill %1` — leaves an orphan sampler behind whenever the
run dies.
