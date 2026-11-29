"""The concrete CUDA/CPU backends live beside their kernels.

`tabpwa.backends` keeps the interface, the registry and the
composers/transports; a concrete backend is registered from `tabpwa.cuda` or
`tabpwa.cpu` and its class is defined there.  The old flat module paths are
gone (0.x: deep imports are not an API; the registry names are).
"""
import importlib.util

import pytest


@pytest.mark.parametrize("old", ['tabpwa.backends.cuda_backends', 'tabpwa.backends.cuda_flat_cache_backend', 'tabpwa.backends.cuda_flat_pwa_gen_backend', 'tabpwa.backends.cuda_flat_pwa_gen2_backend', 'tabpwa.backends.cuda_flat_pwa_gen_1bw_backend', 'tabpwa.backends.cuda_flat_pwa_gen_fslot_backend', 'tabpwa.backends.cuda_flat_pwa_gen_s0c_backend', 'tabpwa.backends.cuda_flat_pwa_gen_s0c2_backend', 'tabpwa.backends.cuda_flat_pwa_gen_s0e_backend', 'tabpwa.backends.cuda_flat_pwa_gen_s0e2_backend', 'tabpwa.backends.cuda_flat_pwa_gen_s0e3_backend', 'tabpwa.backends.cuda_flat_pwa_gen_s0e4_backend', 'tabpwa.backends.cuda_flat_pwa_gen_s0e5_backend', 'tabpwa.backends.cuda_flat_pwa_gen_s0f_backend', 'tabpwa.backends.cuda_flat_pwa_gen_s0g_backend', 'tabpwa.backends.cuda_flat_pwa_gen_ampcache_backend', 'tabpwa.backends.cuda_flat_pwa_gen_ampcache32_backend', 'tabpwa.backends.cpu_backend', 'tabpwa.backends.cpu_flat_pwa_gen_backend', 'tabpwa.backends.cpu_flat_pwa_gen_cached_backend', 'tabpwa.backends.cpu_flat_pwa_gen_cached2_backend', 'tabpwa.backends.cpu_pwa_gen_backend', 'tabpwa.backends.cpu_pwa_s0c_backend', 'tabpwa.backends.cpu_pwa_v5_backend'])
def test_the_old_flat_backend_modules_are_gone(old):
    assert importlib.util.find_spec(old) is None


@pytest.mark.parametrize("new", ['tabpwa.cuda.backends', 'tabpwa.cpu.backends', 'tabpwa.cuda.flat_pwa_gen_s0e2_backend', 'tabpwa.cpu.flat_pwa_gen_backend'])
def test_the_platform_modules_exist(new):
    assert importlib.util.find_spec(new) is not None


def test_the_platform_packages_hold_the_registrations():
    from tabpwa.backends import backend_class, backends_for_model
    from tabpwa.cuda import backends as cuda_backends
    from tabpwa.cpu import backends as cpu_backends

    assert cuda_backends.__name__ == "tabpwa.cuda.backends"
    assert cpu_backends.__name__ == "tabpwa.cpu.backends"
    for name, model, prefix in (
            ("cuda_v4_pwa", "pwa", "tabpwa.cuda."),
            ("cuda_flat_pwa_gen_s0e2", "pwa_gen", "tabpwa.cuda."),
            ("cpu_flat_pwa_gen", "pwa_gen", "tabpwa.cpu."),
            ("cpu_v3", "flavour_tag_mix", "tabpwa.cpu.")):
        assert name in backends_for_model(model), (name, model)
        cls = backend_class(name, model)
        assert cls.__module__.startswith(prefix), (name, cls.__module__)
