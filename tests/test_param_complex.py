"""The polar chart of a complex parameter: (r, θ) -> (re, im) and its VJP.

The chart is SIGNED polar (``r`` may be negative), so it is 2:1 and its
Jacobian is ``det = r``.  The forward map is smooth everywhere and the VJP is
finite at ``r = 0``; the inverse is deliberately not provided.
"""
import numpy as np
import pytest

from tabpwa.param import CKProduct, complex_tail, polar_to_reim, reim_vjp


# ── forward map ──────────────────────────────────────────────────

@pytest.mark.parametrize("r,theta,x,y", [
    (2.0, 0.0, 2.0, 0.0),
    (2.0, np.pi / 2, 0.0, 2.0),
    (-2.0, 0.0, -2.0, 0.0),
    (-2.0, np.pi / 2, 0.0, -2.0),
    (0.0, 1.234, 0.0, 0.0),
])
def test_polar_to_reim_known_points(r, theta, x, y):
    assert polar_to_reim(r, theta) == pytest.approx((x, y), abs=1e-15)


def test_polar_to_reim_is_a_signed_radius():
    """No ``|r|``: (r, θ) and (-r, θ) are opposite points, not the same one."""
    for r, theta in [(1.7, 0.4), (3.0, -2.2)]:
        xm, ym = polar_to_reim(-r, theta)
        xp, yp = polar_to_reim(r, theta)
        assert (xm, ym) == pytest.approx((-xp, -yp))
        assert xm * xm + ym * ym == pytest.approx(r * r)


# ── VJP ──────────────────────────────────────────────────────────

def test_reim_vjp_known_jacobians():
    # θ = 0: J = [[1, 0], [0, r]]  ->  (gx, r·gy)
    assert reim_vjp(2.0, 3.0, 2.5, 0.0) == pytest.approx((2.0, 7.5))
    # θ = π/2: J = [[0, -r], [1, 0]]  ->  (gy, -r·gx)
    assert reim_vjp(2.0, 3.0, 2.5, np.pi / 2) == pytest.approx((3.0, -5.0))
    # a negative radius keeps the SAME formula (det J = r)
    assert reim_vjp(2.0, 3.0, -2.5, 0.0) == pytest.approx((2.0, -7.5))


def test_reim_vjp_is_finite_and_phase_blind_at_zero_radius():
    """r = 0: g_r still follows the approach direction, g_θ is 0."""
    for theta in (0.3, 2.1, -1.0):
        gr, gt = reim_vjp(2.0, 3.0, 0.0, theta)
        assert gr == pytest.approx(2.0 * np.cos(theta) + 3.0 * np.sin(theta))
        assert gt == 0.0


@pytest.mark.parametrize("r,theta", [(1.3, 0.4), (-0.8, 2.6), (0.0, 1.1)])
def test_reim_vjp_is_the_derivative_of_the_forward_map(r, theta):
    """Central differences of L = gx·x + gy·y through the forward map."""
    gx, gy = 0.7, -1.9
    h = 1e-6

    def L(r_, t_):
        x, y = polar_to_reim(r_, t_)
        return gx * x + gy * y

    gr, gt = reim_vjp(gx, gy, r, theta)
    assert gr == pytest.approx(
        (L(r + h, theta) - L(r - h, theta)) / (2 * h), rel=1e-6, abs=1e-9)
    assert gt == pytest.approx(
        (L(r, theta + h) - L(r, theta - h)) / (2 * h), rel=1e-6, abs=1e-9)


# ── the same chart as CKProduct ──────────────────────────────────

@pytest.mark.parametrize("r,theta", [(1.4, -0.6), (-2.1, 2.3), (0.0, 0.9)])
def test_ckproduct_and_the_helper_agree(r, theta):
    tail = complex_tail()
    pc = CKProduct([["g"]], tail=tail)
    slots = {"g" + tail[0]: r, "g" + tail[1]: theta}

    x, y = polar_to_reim(r, theta)
    assert pc.build_ck(slots)[0] == pytest.approx(complex(x, y), abs=1e-15)

    # Q = Re(conj(v)·ck) = v_re·x + v_im·y, so the kernel's Wirtinger
    # cotangent is conj(v)/2 and the polar gradient must be reim_vjp(v).
    v = 0.7 - 1.3j
    grads = pc.backprop_grad(slots, np.array([0.5 * np.conj(v)]))
    assert (grads["g" + tail[0]], grads["g" + tail[1]]) == pytest.approx(
        reim_vjp(v.real, v.imag, r, theta), rel=1e-12, abs=1e-15)


# ── the reader that motivated the helper ─────────────────────────

def test_read_polar_honours_the_active_tail():
    from tabpwa.build_defaults import scope
    from tabpwa.rho_observables import read_polar

    expected = 2.0 * np.exp(0.3j)
    with scope(complex_tail=("rho", "phi")):
        assert read_polar({"xrho": 2.0, "xphi": 0.3}, "x") == pytest.approx(expected)
    assert read_polar({"xr": 2.0, "xi": 0.3}, "x") == pytest.approx(expected)

@pytest.mark.parametrize("r,theta", [(1.4, -0.6), (-2.1, 2.3), (0.0, 0.9)])
def test_ckproduct_product_derivative_agrees(r, theta):
    """Order 2 exercises ``_dck_dterm``'s product branch (not ``ck/r``)."""
    tail = complex_tail()
    pc = CKProduct([["g", "g"]], tail=tail)          # ck = g^2
    slots = {"g" + tail[0]: r, "g" + tail[1]: theta}
    x, y = polar_to_reim(r, theta)
    z = complex(x, y)
    assert pc.build_ck(slots)[0] == pytest.approx(z * z, abs=1e-15)

    v = 0.7 - 1.3j                                   # Q = Re(conj(v)·z^2)
    gx = 2.0 * (v.real * z.real + v.imag * z.imag)   # dQ/dx
    gy = 2.0 * (-v.real * z.imag + v.imag * z.real)  # dQ/dy
    grads = pc.backprop_grad(slots, np.array([0.5 * np.conj(v)]))
    assert (grads["g" + tail[0]], grads["g" + tail[1]]) == pytest.approx(
        reim_vjp(gx, gy, r, theta), rel=1e-12, abs=1e-15)


def test_the_dual_and_plain_forward_maps_agree():
    """``fwd.reim`` and ``polar_to_reim`` must stay the same chart."""
    from tabpwa.fwd import reim
    for r, theta in [(1.3, 0.4), (-0.8, 2.6), (0.0, 1.1)]:
        fx, fy = reim(r, theta)
        assert (fx.value, fy.value) == pytest.approx(
            polar_to_reim(r, theta), rel=1e-15, abs=1e-15)
