"""Boost-order-independent D-matrix angles from four-momenta.

The per-vertex angles the kernels consume are the first two Euler angles of
the composed rotation

    M = R_A^{-1} T R_i,          R_x = R(phi_x, theta_x, 0)

where

* ``R_A`` is the parent vertex's production rotation: the first daughter's
  direction in the parent rest frame, ``(theta_A, phi_A) = n_s``,
* ``R_i`` is the daughter's own production rotation (its decay products'
  direction in its rest frame),
* ``T`` is the transverse rotation, returned by :func:`trans_angles` as ONE
  Euler triple: massive ``D(phi_y,theta_y,psi_y) D(0,-theta_y,-phi_y)``
  (``MassiveTransAngle``; the identity for a two-body decay evaluated in the
  parent rest frame), massless ``D(phi,theta,-psi_x)``
  (``MasslessTransAngle``).  Same object, different angles,

and the third Euler angle ``gamma`` is carried into the alignment
(``D_ref`` combined with the final ``gamma``):

    D(a0,b0,g0) D(a1,b1,g1) = D(a0,b0,0) D(a1+g0, b1, g1)

(contraction over the shared helicity index).  Every angle comes from the
four-momenta alone through the closed-form rest-frame direction ``n_s`` (one
boost per vertex), so the result does not depend on the order in which
boosts are applied.

The angles are the SAME ones the sequential-boost fill emits
(``momenta_to_angles.decay_angles_from_momenta``); this module is an
alternative derivation, not a new layout.  The Euler extraction uses the
SU(2) lift (:func:`tabpwa.su2.get_euler_angle`) so half-integer spins keep
the exact double-cover sign.
"""

import math

import numpy as np

# ---------------------------------------------------------------------------
# four-momentum helpers (E, px, py, pz)
# ---------------------------------------------------------------------------

def _m2(p):
    p = np.asarray(p, dtype=float)
    return float(p[0] * p[0] - p[1:] @ p[1:])


def _mass(p):
    return math.sqrt(max(_m2(p), 0.0))


def _unit(v):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return None if n <= 1e-12 else v / n


def _xyz_to_angle(n):
    """``(theta, phi)`` of a unit vector; ``phi`` in ``[0, 2 pi)``."""
    n = np.asarray(n, dtype=float)
    theta = math.acos(max(-1.0, min(1.0, float(n[2]))))
    phi = math.atan2(float(n[1]), float(n[0])) % (2.0 * math.pi)
    return theta, phi


def rest_direction(p1, p2):
    """Unit direction of *p1* in the ``p1 + p2`` rest frame (global axes).

    The closed form of the reference PWFs implementation:
    ``n_s = (p1 - (p1+p2) lam) / q_s``, with the boost parameter ``lam`` and
    the rest-frame momentum ``q_s``.  No sequential boosts are involved.
    """
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    p0 = p1 + p2
    m = _mass(p0)
    m1, m2 = _mass(p1), _mass(p2)
    den = 2.0 * m * (m + float(p1[0]) + float(p2[0]))
    if den == 0.0:
        return None
    lam = (m * m + m1 * m1 - m2 * m2 + 2.0 * m * float(p1[0])) / den
    lam4 = (m ** 4 + (m1 * m1 - m2 * m2) ** 2
            - 2.0 * m * m * (m1 * m1 + m2 * m2))
    qs = math.sqrt(max(lam4, 0.0)) / (2.0 * m)
    if qs == 0.0:
        return None
    return _unit((p1[1:] - (p1[1:] + p2[1:]) * lam) / qs)


def production_angles(p1, p2):
    """``(theta, phi)`` of *p1* in the ``p1 + p2`` rest frame.

    ``None`` for a degenerate (collinear) configuration.
    """
    n = rest_direction(p1, p2)
    return None if n is None else _xyz_to_angle(n)


def trans_angles(parent, daughter):
    """The transverse rotation ``T`` as ONE Euler triple (or ``None`` = 1).

    The rotation is returned as its z-y-z angles, so the massive two-D product
    and the massless single D are the SAME kind of object:

    * massive daughter: ``T = D(phi_y, theta_y, psi_y) D(0, -theta_y, -phi_y)``,
      returned as ``euler(T)``; the parent rest frame (back-to-back daughters)
      degenerates to ``T = 1`` -> ``None``;
    * massless daughter: ``T = D(phi, theta, -psi_x)`` directly at the vertex
      production angles ``(theta, phi)`` and the ``MasslessTransAngle`` phase
      ``psi_x`` (in the parent rest frame that is ``D(phi, theta, 0)``, NOT 1).

    No massless/massive class, no branch in the consumer: both are ``(a,b,c)``.
    """
    from tabpwa.su2 import _mul

    p0 = np.asarray(parent, dtype=float)
    p1 = np.asarray(daughter, dtype=float)
    m1 = _mass(p1)
    massless = (m1 / max(abs(float(p1[0])), 1e-300)) < 1e-6
    if massless:
        th, ph = production_angles(p0, p1)
        if th is None:
            th, ph = 0.0, 0.0
        return (ph, th, -_massless_psi(p0, p1))
    # massive: the two-D product, returned as the equivalent single triple
    t = _massive_trans_angles(p0, p1)
    if t is None:
        return None
    ty, tx, tp = t
    T = _mul(_rotation(tx, ty, tp), _rotation(0.0, -ty, -tx))
    return euler(T)


def _massless_psi(parent, daughter, tol=1e-16):
    """The reference ``MasslessTransAngle`` little-group phase ``psi_x``.

    Transcription of the C++ (verified numerically against it).  Two guards
    are NOT in the C++ because it divides by zero there: ``beta`` is clamped
    to ``+- (1 - 1e-15)`` (a massless parent has ``beta = 1``) and ``n2`` falls
    back to ``(0,0,1)`` for ``q2 ~ 0``.  The massless criterion used by the
    caller is ``m/E < 1e-6`` (tabpwa's own ``_massless_mask``), not the C++'s
    absolute ``m <= 1e-16``.
    """
    p1 = np.asarray(parent, dtype=float)
    p2 = np.asarray(daughter, dtype=float)
    q1 = float(np.linalg.norm(p1[1:]))
    q2 = float(np.linalg.norm(p2[1:]))
    if q1 <= tol:
        return 0.0
    n1 = p1[1:] / (-q1)
    n2 = p2[1:] / q2 if q2 > tol else np.array([0.0, 0.0, 1.0])
    n1x, n1y, n1z = (float(x) for x in n1)
    n2x, n2y, n2z = (float(x) for x in n2)
    if 1.0 - n2z * n2z <= tol:
        if 1.0 - n1z * n1z <= tol:
            return 0.0
        a = math.acos(max(-1.0, min(1.0, n1x / math.sqrt(1.0 - n1z * n1z))))
        return a if n1y >= 0.0 else 2.0 * math.pi - a
    beta = q1 / float(p1[0]) if p1[0] != 0.0 else 0.0
    beta = max(-1.0 + 1e-15, min(1.0 - 1e-15, beta))
    gamma = 1.0 / math.sqrt(1.0 - beta * beta)
    c3 = float(n1 @ n2)
    d1 = n1z * (gamma - 1.0) + n2z * gamma * beta
    d2 = n2z + n1z * (c3 * (gamma - 1.0) + gamma * beta)
    delta = math.sqrt(max((1.0 - n2z * n2z)
                          * ((gamma + c3 * gamma * beta) ** 2 - d2 * d2), 0.0))
    if delta <= tol:
        return 0.0
    c4 = n1x * n2y - n2x * n1y
    re = ((n2z * c3 - n1z) * d1
          + (1.0 + c3 * beta) * gamma * (1.0 - n2z * n2z)) / delta
    im = d1 * c4 / delta
    return -math.atan2(im, re)


def _massive_trans_angles(parent, daughter):
    """``(theta_y, phi_y, psi_y)`` of ``MassiveTransAngle`` (massive branch)."""
    p0 = np.asarray(parent, dtype=float)
    p1 = np.asarray(daughter, dtype=float)
    a, b = p0[1:], p1[1:]
    q0, q1 = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    hat = np.cross(a, b)
    mh = float(np.linalg.norm(hat))
    if q0 * q1 * mh <= 1e-16:
        return None
    m0, m1 = _mass(p0), _mass(p1)
    if m0 <= 0.0 or m1 <= 0.0:
        return None
    g0, g1 = float(p0[0]) / m0, float(p1[0]) / m1
    c = max(-1.0, min(1.0, -float(a @ b) / (q0 * q1)))
    nhat = hat / (q0 * q1 * math.sqrt(1.0 - c * c))
    theta, phi = _xyz_to_angle(nhat)
    arg = 1.0 - ((1.0 - c * c) * (g0 - 1.0) * (g1 - 1.0)) / (
        1.0 + c * q0 * q1 / (m0 * m1) + g0 * g1)
    psi = math.acos(max(-1.0, min(1.0, arg)))
    return theta, phi, psi


def _rotation(alpha, beta, gamma=0.0):
    """SU(2) ``Rz(alpha) Ry(beta) Rz(gamma)``."""
    from tabpwa.su2 import Rotation_y, Rotation_z, _mul

    return _mul(_mul(Rotation_z(alpha), Rotation_y(beta)),
                Rotation_z(gamma))


def euler(U):
    """``(alpha, beta, gamma)`` of an SU(2) element with the exact lift."""
    from tabpwa.su2 import get_euler_angle

    a, b, g = get_euler_angle(np.asarray(U, dtype=complex))
    return float(np.asarray(a)), float(np.asarray(b)), float(np.asarray(g))


def _ab(theta_phi):
    """``(theta, phi)`` -> ``(alpha, beta)`` of ``R(phi, theta, 0)``."""
    if theta_phi is None:
        return None
    theta, phi = theta_phi
    return phi, theta


def composed_rotation(parent_prod, daughter_prod, transverse=None):
    """The SU(2) element ``M = R_A^{-1} T R_i``.

    ``parent_prod`` / ``daughter_prod`` are ``(theta, phi)`` pairs;
    ``transverse`` is the optional Euler triple of ``T`` from
    :func:`trans_angles` (``None`` = identity).
    """
    from tabpwa.su2 import _mul

    if parent_prod is None or daughter_prod is None:
        raise ValueError("composed_rotation: degenerate (None) production angles")
    pa, pb = _ab(parent_prod)
    da, db = _ab(daughter_prod)
    M = _rotation(0.0, -pb, -pa)              # R_A^{-1}
    if transverse is not None:
        M = _mul(M, _rotation(*transverse))
    return _mul(M, _rotation(da, db, 0.0))


def composed_angles(parent_prod, daughter_prod, transverse=None):
    """``(alpha, beta, gamma)`` of ``M``.

    The kernels' per-vertex ``(phi, theta)`` are ``(alpha, beta)``; the third
    angle ``gamma`` belongs to the alignment.
    """
    return euler(composed_rotation(parent_prod, daughter_prod, transverse))


def fold(prev_gamma, alpha, beta, gamma):
    """Angles of ``D(a,b,g_prev) D(alpha,beta,gamma)`` after the azimuth fold.

    ``D(a,b,g_prev) D(alpha,beta,gamma)
       = D(a,b,0) D(alpha+g_prev, beta, gamma)``
    (contraction over the shared index), so the second factor's first angle
    becomes ``alpha + prev_gamma``.
    """
    return (alpha + prev_gamma, beta, gamma)


# ---------------------------------------------------------------------------
# the chain recursion: vertices + the carried gamma
# ---------------------------------------------------------------------------

def chain_vertex_angles(chain, momenta, wrap=True):
    """Per-vertex ``(phi, theta)`` for one event, boost-order independent.

    ``chain`` is a tabpwa ``DecayChain``; ``momenta`` maps every final name to
    its ``(E, px, py, pz)`` four-momentum in the event (CM) frame.

    The recursion (the tex's ``(alpha0,beta0,0)`` / ``(gamma0+alpha1,beta1,0)``
    gauge): at each vertex ``v`` with parent ``p``,

        M_v = R_{A_p}^{-1} T_v R_{A_v},

    ``R_{A_p}`` the parent's own production rotation, ``R_{A_v}`` this
    vertex's production rotation, ``T_v`` from :func:`trans_angles` (the
    identity for a two-body vertex whose parent is at rest, massive or
    massless; kept for the moving-parent case).  The vertex's emitted angles are
    ``(gamma_p + alpha_v, beta_v)`` with ``gamma_p`` the parent's composed
    third Euler angle (0 at the top), and ``gamma_v`` is carried down.

    ``wrap=True`` reduces the emitted azimuth to ``(-pi, pi]`` -- the engine's
    principal ``atan2`` convention, which is what the per-vertex KERNEL columns
    hold.  ``wrap=False`` keeps the azimuth NOT reduced mod 2 pi (the SU(2)
    lift of ``alpha`` and ``gamma_p`` is each in ``(-2 pi, 2 pi]``; their sum
    may exceed that, and must not be reduced).  A 2 pi shift changes ``D^j`` by
    ``-1`` for half-integer ``j``, so use ``wrap=False`` for the alignment / a
    D-matrix amplitude and ``wrap=True`` for the drop-in kernel columns.

    The top triad is the default ``(x,z)`` lab triad (the engine's default); a
    non-default top triad is not exposed here.  The first two Euler angles are
    exactly the angles
    :func:`tabpwa.momenta_to_angles.decay_angles_from_momenta` emits, but the
    derivation never walks the boosts: each ``n_s`` and each ``T_v`` is a
    closed form on the four-momenta, and the composition is an SU(2) product
    (so the result is independent of the order the boosts are applied).
    """
    from tabpwa.momenta_to_angles import build_node_momenta

    mom = build_node_momenta(chain, momenta)
    decays = list(chain.decays)
    index = {d.core.name: i for i, d in enumerate(decays)}
    parent_of = {}
    for d in decays:
        for o in d.outs:
            if o.name in index:
                parent_of[o.name] = d.core.name

    out = {}
    prod = {}          # vertex name -> its (theta, phi) production angles
    gamma = {}         # vertex name -> carried composed gamma
    names = []
    for i, d in enumerate(decays):
        name = d.core.name
        c0, c1 = d.outs[0].name, d.outs[1].name
        a_v = production_angles(mom[c0], mom[c1])
        if a_v is None:                             # degenerate event
            a_v = (0.0, 0.0)
        prod[name] = a_v
        names.append(name)
        if i == 0:                                  # top: M = R_A
            alpha, beta = _ab(a_v)
            g = 0.0
            out[name] = ((_wrap(alpha) if wrap else alpha), beta)
            gamma[name] = g
            continue
        p = parent_of[name]
        # the parent's production rotation of THIS branch: the second
        # daughter sits at the opposite direction (R(phi+pi, pi-theta, 0))
        pd = next(d for d in decays if d.core.name == p)
        first = pd.outs[0].name == name
        a_parent = prod[p]
        if not first:
            a_parent = _opposite(a_parent)
        t = trans_angles(mom[p], mom[name])
        M = composed_rotation(a_parent, a_v, t)
        alpha, beta, g = euler(M)
        a_out, b_out, g_out = fold(gamma[p], alpha, beta, g)
        out[name] = ((_wrap(a_out) if wrap else a_out), b_out)
        gamma[name] = g_out
    return [out[name] for name in names]


def _opposite(theta_phi):
    """Production angles of the back-to-back second daughter."""
    theta, phi = theta_phi
    return (math.pi - theta, phi + math.pi)


def _wrap(angle):
    """Wrap an azimuth into ``(-pi, pi]`` (the engine's ``atan2`` convention)."""
    w = (angle + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if w == -math.pi else w
