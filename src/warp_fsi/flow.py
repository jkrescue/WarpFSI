"""MAC face velocities, grid spacing and density equal to one."""

import warp as wp

from ._projection import Projector

__all__ = [
    "predict",
    "predict_viscosity",
    "predict_inlet",
    "add",
    "divergence",
    "correct",
    "outlet_velocity",
    "Projector",
]

real = wp.float64
Field = wp.array3d(dtype=real)
Scalar = wp.array2d(dtype=real)


@wp.func
def _predict(
    u: Field,
    nu: real,
    dt: real,
    inlet: int,
    conservative: int,
    k: int,
    i: int,
    j: int,
    speed: real,
):
    """Explicit momentum update on a unit MAC grid."""
    nx, n = u.shape[1], u.shape[2]
    ip, im = (i + 1) % nx, (i + nx - 1) % nx
    jp, jm = (j + 1) % n, (j + n - 1) % n
    q = u[k, i, j]
    left, right = real(u[k, im, j]), real(u[k, ip, j])
    ux, uy = real(u[0, i, j]), real(u[1, i, j])
    if inlet == 1:
        # Fixed inlet u, antisymmetric v ghost and zero-gradient predictor at exit.
        if i == 0 and k == 0:
            return speed
        if i == 0:
            left = -q
        if i == nx - 1:
            right = real(q)
            ip = i
    if conservative == 1:
        # Shared face fluxes on the staggered momentum control volumes.
        # Recover the implicit outlet normal velocity by continuity.
        top, bottom = u[k, i, jp], u[k, i, jm]
        if k == 0:
            if inlet == 1 and i == nx - 1:
                right = q + uy - u[1, i, jp]
            fx = (q + right) * (q + right) - (left + q) * (left + q)
            fy = (q + top) * (u[1, im, jp] + u[1, i, jp]) - (bottom + q) * (
                u[1, im, j] + uy
            )
        else:
            east = ux + u[0, i, jm]
            if inlet == 1 and i == nx - 1:
                east = east + bottom - top
            else:
                east = u[0, ip, j] + u[0, ip, jm]
            fx = (q + right) * east - (left + q) * (ux + u[0, i, jm])
            fy = (q + top) * (q + top) - (bottom + q) * (bottom + q)
        lap_f = right + left + top + bottom - real(4.0) * q
        return q + dt * (nu * lap_f - real(0.25) * (fx + fy))
    if k == 0:
        uy = real(0.25) * (uy + u[1, im, j] + u[1, i, jp] + u[1, im, jp])
    else:
        ux = real(0.25) * (ux + u[0, ip, j] + u[0, i, jm] + u[0, ip, jm])
    lap = right + left + u[k, i, jp] + u[k, i, jm] - real(4.0) * q
    adv = ux * (right - left) + uy * (u[k, i, jp] - u[k, i, jm])
    return q + dt * (nu * lap - real(0.5) * adv)


@wp.kernel
def predict(u: Field, nu: real, dt: real, inlet: int, conservative: int, out: Field):
    k, i, j = wp.tid()
    out[k, i, j] = _predict(
        u, nu, dt, inlet, conservative, k, i, j, real(1.0) / real(10.0)
    )


@wp.kernel
def predict_viscosity(
    u: Field,
    nu: wp.array(dtype=real),
    dt: real,
    inlet: int,
    conservative: int,
    out: Field,
):
    """Same MAC step with a differentiable uniform viscosity in nu[0]."""
    k, i, j = wp.tid()
    out[k, i, j] = _predict(
        u, nu[0], dt, inlet, conservative, k, i, j, real(1.0) / real(10.0)
    )


@wp.kernel
def predict_inlet(
    u: Field,
    nu: wp.array(dtype=real),
    dt: real,
    speed: wp.array(dtype=real),
    conservative: int,
    out: Field,
):
    """Prescribe a differentiable uniform inlet normal velocity for this step."""
    k, i, j = wp.tid()
    out[k, i, j] = _predict(u, nu[0], dt, 1, conservative, k, i, j, speed[0])


@wp.kernel
def add(u: Field, delta: Field, out: Field):
    k, i, j = wp.tid()
    out[k, i, j] = u[k, i, j] + delta[k, i, j]


@wp.kernel
def divergence(u: Field, inlet: int, rhs: Scalar):
    """Cell divergence for the predictor, with a zero normal difference at exit."""
    i, j = wp.tid()
    nx, ny = u.shape[1], u.shape[2]
    dy = u[1, i, (j + 1) % ny] - u[1, i, j]
    if inlet == 1 and i == nx - 1:
        rhs[i, j] = dy
    else:
        rhs[i, j] = dy + (u[0, (i + 1) % nx, j] - u[0, i, j])


@wp.kernel
def correct(u: Field, phi: Scalar, inlet: int, out: Field):
    """Subtract the backward gradient of the pressure impulse; keep inlet u."""
    k, i, j = wp.tid()
    nx, ny = u.shape[1], u.shape[2]
    if k == 0:
        if inlet == 1 and i == 0:
            out[k, i, j] = u[k, i, j]
        else:
            out[k, i, j] = u[k, i, j] - (phi[i, j] - phi[(i + nx - 1) % nx, j])
    else:
        out[k, i, j] = u[k, i, j] - (phi[i, j] - phi[i, (j + ny - 1) % ny])


@wp.kernel
def outlet_velocity(u: Field, phi: Scalar, out: wp.array(dtype=real)):
    """Normal exit face velocity from the unprojected field and pressure impulse."""
    j = wp.tid()
    i = u.shape[1] - 1
    out[j] = u[0, i, j] + real(2.0) * phi[i, j]
