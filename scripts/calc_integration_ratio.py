#!/usr/bin/env python3
"""
Compute the two-sample integration ratio for all waves or each resonance.

For a partial-wave subset ``i`` (``None`` = all waves) the reported quantity is::

    R_i = [ mean_{phsp_noeff}(|A_i|^2) / mean_{phsp_noeff}(|A|^2) ]
        * [ mean_{phsp}(|A|^2) / mean_{phsp_noeff}(|A|^2) ]

where ``|A_i|^2`` is the coherent intensity of the ck subset selected for the
resonance and ``|A|^2`` is the full amplitude.  Sample ``phsp`` and
``phsp_noeff`` are the config's ``data.phsp`` and ``data.phsp_noeff`` (loaded
through :meth:`Fitter.load_dataset`) or explicit ``--phsp`` /
``--phsp-noeff`` files.  For ``i = all`` the first factor is 1, so the value is
``mean_{phsp}(|A|^2) / mean_{phsp_noeff}(|A|^2)``.

Values and errors come from :class:`tabpwa.amp_frac.IntegrationRatio`: its
``mean(sample)`` returns :class:`~tabpwa.fwd.Fwd` duals in the fit's ``x``
space, so the formula above stays exact and its error is the delta-method
``sigma`` with ``fit_result.hess_inv`` (including the covariance between the
two samples' integrals).

Usage:
    python scripts/calc_integration_ratio.py fit_results.json
    python scripts/calc_integration_ratio.py fit_results.json -o ratios.csv
    python scripts/calc_integration_ratio.py fit_results.json --resonance rhoA
    python scripts/calc_integration_ratio.py fit_results.json --batch 50000
"""

import argparse
import csv
import os
import sys
from collections import OrderedDict

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def _default_path(name):
    return os.path.join(_ROOT, name)


def resonance_masks(f):
    """Flat ck masks for each resonance, respecting basis expansion and blocks.

    Returns ``[(name, [ck_index, ...]), ...]`` in first-seen chain order.  A
    resonance is an internal particle of a decay chain (``chain.inner``); every
    partial wave of a chain containing it contributes its flat ck slots.  A
    basis particle model expands one geometry wave into several contiguous ck
    slots (``model.wave_expansion()``), and identical-particle / CP blocks
    repeat the block stride.
    """
    from tabpwa.base_model import row_block_factors

    model = f.model
    waves = list(model.full_decay.get_partial_waves())
    spans = {b: (off, count) for b, off, count in model.wave_expansion()}
    n_flat = sum(count for _b, _off, count in model.wave_expansion())
    n_blocks = row_block_factors(f.config.dic)[2]

    masks = OrderedDict()
    for b, (_ls, chain) in enumerate(waves):
        off, count = spans[b]
        base_slots = list(range(off, off + count))
        slots = [blk * n_flat + s
                 for blk in range(n_blocks) for s in base_slots]
        for name in chain.inner:
            masks.setdefault(name, []).extend(slots)
    return [(name, sorted(set(slots))) for name, slots in masks.items()]


def ratio_duals(f, fit_result, phsp, phsp_noeff, masks_rows, batch=None):
    """Build the requested ratio as ``[(name, Fwd)]`` rows.

    ``masks_rows`` is the output of :func:`resonance_masks` (or any
    ``[(name, ck_indices)]``); an extra leading row ``("all", None)`` is
    always present.  ``phsp`` is ``IntegrationRatio``'s sample 1 and
    ``phsp_noeff`` its sample 2.
    """
    from tabpwa.amp_frac import IntegrationRatio

    ratio = IntegrationRatio.from_samples(
        f, fit_result, sample1=phsp, sample2=phsp_noeff)
    try:
        names = ["all"] + [name for name, _mask in masks_rows]
        all_masks = [None] + [mask for _name, mask in masks_rows]
        # mean 1 = phsp, mean 2 = phsp_noeff
        m_phsp = ratio.mean(1, masks=all_masks, batch=batch)
        m_noeff = ratio.mean(2, masks=all_masks, batch=batch)
        m_all_phsp = m_phsp[0]
        m_all_noeff = m_noeff[0]

        out = []
        for k, name in enumerate(names):
            # R_i = (mean_noeff(A_i)/mean_noeff(A))
            #     * (mean_phsp(A)/mean_noeff(A))
            d = (m_noeff[k] / m_all_noeff) * (m_all_phsp / m_all_noeff)
            out.append((name, d))
        return out
    finally:
        ratio.close()


def compute_ratios(f, fit_result, phsp, phsp_noeff, resonances=None,
                   batch=None):
    """Return ``(names, values, errors)`` for all + the requested resonances.

    ``resonances`` (iterable of names) restricts the per-resonance rows; by
    default every resonance found in the model is included.  Errors are the
    delta-method standard deviations from ``fit_result.hess_inv`` (zero when
    the result carries no covariance).
    """
    mask_rows = resonance_masks(f)
    available = [name for name, _ in mask_rows]
    if resonances is not None:
        wanted = list(resonances)
        bad = [r for r in wanted if r not in available]
        if bad:
            raise SystemExit(
                f"unknown resonance(s): {', '.join(bad)}; "
                f"available: {', '.join(available)}")
        mask_rows = [(n, m) for n, m in mask_rows if n in set(wanted)]

    rows = ratio_duals(f, fit_result, phsp, phsp_noeff, mask_rows,
                       batch=batch)
    hess_inv = getattr(fit_result, "hess_inv", None)
    names = [n for n, _ in rows]
    values = [d.value for _n, d in rows]
    errors = [0.0 if hess_inv is None else d.sigma(hess_inv)
              for _n, d in rows]
    return names, values, errors


def _setup(args):
    from tabpwa import Fitter

    f = Fitter(args.config, backend=args.backend)
    cp = os.path.splitext(args.fit_json)[0] + "_constraints.json"
    if os.path.exists(cp):
        f.load_constraints(cp)
        print(f"  Loaded constraints from {cp}")

    phsp = f.load_dataset("phsp", path=args.phsp,
                          max_events=args.max_events)
    if phsp is None:
        raise SystemExit("no phase space: data.phsp is not configured and "
                         "--phsp was not given")
    noeff = f.load_dataset("phsp_noeff", path=args.phsp_noeff,
                           max_events=args.max_events)
    if noeff is None:
        raise SystemExit("no efficiency-free phase space: data.phsp_noeff "
                         "is not configured and --phsp-noeff was not given")
    fit_result = f.load_results(args.fit_json)
    if fit_result.x is None or len(fit_result.x) == 0:
        raise SystemExit(f"could not reconstruct x from {args.fit_json}")
    return f, phsp, noeff, fit_result


def main():
    ap = argparse.ArgumentParser(
        description="Two-sample integration ratio for all waves or "
                    "single resonances",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fit_json", help="JSON from Fitter.save_params()")
    ap.add_argument("--config", default=_default_path("config_angle.yml"),
                    help="Config YAML")
    ap.add_argument("--phsp", default=None,
                    help="Override data.phsp (.npz kernel arrays or momentum "
                         ".npy)")
    ap.add_argument("--phsp-noeff", default=None,
                    help="Override data.phsp_noeff (.npz kernel arrays or "
                         "momentum .npy)")
    ap.add_argument("--max-events", type=int, default=None,
                    help="Limit events of each sample (faster testing)")
    ap.add_argument("--batch", type=int, default=None,
                    help="Events per chunk: stream each sample through "
                         "Fitter.sum_stream (peak memory is one chunk)")
    ap.add_argument("--backend", default=None,
                    help="Compute backend (default: config's config.backend)")
    ap.add_argument("--resonance", action="append", default=None,
                    help="Restrict per-resonance rows to this name (repeatable)")
    ap.add_argument("-o", "--output", default=None,
                    help="Output CSV path or prefix (.csv suffix added if "
                         "absent, e.g. /path/to/ratios or /path/to/ratios.csv)")
    args = ap.parse_args()

    f, phsp, noeff, fit_result = _setup(args)
    names, values, errors = compute_ratios(
        f, fit_result, phsp, noeff, resonances=args.resonance,
        batch=args.batch)

    print("\n" + "=" * 78)
    print("  Integration ratio:")
    print("  (mean_noeff(|Ai|^2)/mean_noeff(|A|^2)) * "
          "(mean_phsp(|A|^2)/mean_noeff(|A|^2))")
    print("=" * 78)
    print(f"  {'Resonance':36s}  {'Value':>16s}  {'Error':>16s}")
    print("  " + "-" * 72)
    rows = []
    for name, v, e in zip(names, values, errors):
        # print raw name for terminal, matching the other fraction scripts
        print(f"  {name:36s}  {v:16.8g}  {e:16.8g}")
        rows.append((name, v, e))

    if args.output:
        csv_path = (args.output if args.output.endswith(".csv")
                    else args.output + ".csv")
        with open(csv_path, "w", newline="") as fout:
            w = csv.writer(fout)
            w.writerow(["Resonance", "Value", "Error"])
            for row in rows:
                w.writerow(row)
        print(f"\nSaved CSV to {csv_path}")


if __name__ == "__main__":
    main()
