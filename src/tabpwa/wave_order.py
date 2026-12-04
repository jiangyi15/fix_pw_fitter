"""Bridge the per-wave kernel config to the per-column layout kernels index.

The kernel config carries the wave axis WITHOUT the projection axis:

    n_wave = config["n_wave"]     # ck size = sum of (block, wave) over all blocks
    n_res  = bw_order.size  // n_wave
    n_decay= fl_order.size  // n_wave
    n_proj = matrix_angle.shape[1] // n_wave     # (2 for cp_block, blocks, ... all by shape)

The existing kernels reshape ``(ne, n_proj, n_wave)`` and dot each
projection's ``n_wave`` columns with the BLOCK-MAJOR ck (``[b][w]``), so
``matrix_angle`` columns are ``[p][b][w]`` and each backend expands the
per-wave ``bw_order``/``fl_order`` to ``[p][b][w][factor]`` (repeat the whole
array over projections) before handing them to the unchanged kernel.  A
per-block repeat would give ``[b][p][w]`` and mispair the flat per-projection
groups whenever ``n_blocks > 1 and n_proj > 1``.
No ``cp_block``/``n_proj`` argument is needed: the projection count is just
``matrix_angle.shape[1] // n_wave``.
"""
import numpy as np

__all__ = ["tile_wave_orders"]

_MARK = "_wave_orders_tiled"


def tile_wave_orders(config):
    """Return a copy of *config* with ``bw_order``/``fl_order`` repeated over
    the projection axis (per-wave -> per-column).  Idempotent.  Also sets
    ``n_proj = matrix_angle.shape[1] // n_wave``.
    """
    if config.get(_MARK):
        return config
    M = np.asarray(config["matrix_angle"])
    out = dict(config)
    out[_MARK] = True
    if M.ndim == 3:
        n_basis, P, W = M.shape
        out["matrix_angle"] = np.ascontiguousarray(
            M.reshape(n_basis, P * W))
        nproj = int(P)
    elif M.ndim == 2:
        out["matrix_angle"] = M
        nw = config.get("n_wave")
        if nw:
            nw = int(nw)
            if M.shape[1] % nw:
                raise ValueError(
                    f"tile_wave_orders: matrix_angle has {M.shape[1]} columns, "
                    f"not a multiple of n_wave={nw}")
            nproj = M.shape[1] // nw
        else:
            nproj = int(config.get("n_proj", 1) or 1)
    else:
        return config
    out["n_proj"] = nproj
    for key in ("bw_order", "fl_order"):
        if key not in config:
            continue
        a = np.asarray(config[key])
        # The per-wave array is [b][w][fac] (block-major, ck order).  The
        # flat kernel groups `matrix_angle` columns per PROJECTION and dots
        # each group with the block-major ck, so the column order is
        # [p][b][w]: the whole array is repeated over projections.
        if a.ndim == 2:
            out[key] = np.tile(a, (nproj, 1)).reshape(-1)
        elif a.ndim == 1:
            out[key] = np.tile(a, nproj)
        else:
            out[key] = a
    return out
