"""MAC face velocities, grid spacing and density equal to one."""

import warp as wp

real = wp.float64
Field = wp.array3d(dtype=real)
Body = wp.array(dtype=wp.vec2d)
Vector = wp.array(dtype=real)


@wp.kernel
def predict(u: Field, nu: real, dt: real, inlet: int, conservative: int, out: Field):
    k, i, j = wp.tid()
    n = u.shape[1]
    ip, im = (i + 1) % n, (i + n - 1) % n
    jp, jm = (j + 1) % n, (j + n - 1) % n
    q = u[k, i, j]
    left, right = real(u[k, im, j]), real(u[k, ip, j])
    ux, uy = real(u[0, i, j]), real(u[1, i, j])
    if inlet == 1:
        # Fixed inlet u, antisymmetric v ghost and zero-gradient predictor at exit.
        if i == 0 and k == 0:
            out[k, i, j] = real(1.0) / real(10.0)
            return
        if i == 0:
            left = -q
        if i == n - 1:
            right = real(q)
            ip = i
    if conservative == 1:
        # Shared face fluxes on the staggered momentum control volumes.
        # Recover the implicit outlet normal velocity by continuity.
        top, bottom = u[k, i, jp], u[k, i, jm]
        if k == 0:
            if inlet == 1 and i == n - 1:
                right = q + uy - u[1, i, jp]
            fx = (q + right) * (q + right) - (left + q) * (left + q)
            fy = (q + top) * (u[1, im, jp] + u[1, i, jp]) - (bottom + q) * (
                u[1, im, j] + uy
            )
        else:
            east = ux + u[0, i, jm]
            if inlet == 1 and i == n - 1:
                east = east + bottom - top
            else:
                east = u[0, ip, j] + u[0, ip, jm]
            fx = (q + right) * east - (left + q) * (ux + u[0, i, jm])
            fy = (q + top) * (q + top) - (bottom + q) * (bottom + q)
        lap_f = right + left + top + bottom - real(4.0) * q
        out[k, i, j] = q + dt * (nu * lap_f - real(0.25) * (fx + fy))
        return
    if k == 0:
        uy = real(0.25) * (uy + u[1, im, j] + u[1, i, jp] + u[1, im, jp])
    else:
        ux = real(0.25) * (ux + u[0, ip, j] + u[0, i, jm] + u[0, ip, jm])
    lap = right + left + u[k, i, jp] + u[k, i, jm] - real(4.0) * q
    adv = ux * (right - left) + uy * (u[k, i, jp] - u[k, i, jm])
    out[k, i, j] = q + dt * (nu * lap - real(0.5) * adv)


@wp.kernel
def boundary(
    u: Field,
    markers: wp.array2d(dtype=real),
    old: Body,
    q: Body,
    dt: real,
    gain: real,
    delta: Field,
    impulse: Vector,
    slip: wp.array2d(dtype=real),
):
    m, k = wp.tid()
    n = u.shape[1]
    # Freeze the predicted geometry across all constraint iterations.
    x = markers[m, 0] - real(k) * real(0.5)
    y = markers[m, 1] + old[0][0] + dt * old[0][1] - real(1 - k) * real(0.5)
    i, j = int(wp.floor(x)), int(wp.floor(y))
    error = -real(k) * q[0][1]
    for a in range(2):
        for b in range(2):
            w = (real(1.0) - wp.abs(x - real(i + a))) * (
                real(1.0) - wp.abs(y - real(j + b))
            )
            error += w * u[k, i + a, ((j + b) % n + n) % n]
    slip[m, k] = error
    change = -gain * error
    wp.atomic_add(impulse, k, -change)
    for a in range(2):
        for b in range(2):
            w = (real(1.0) - wp.abs(x - real(i + a))) * (
                real(1.0) - wp.abs(y - real(j + b))
            )
            wp.atomic_add(delta, k, i + a, ((j + b) % n + n) % n, w * change)


@wp.kernel
def add(u: Field, delta: Field, out: Field):
    k, i, j = wp.tid()
    out[k, i, j] = u[k, i, j] + delta[k, i, j]


@wp.kernel
def react(q: Body, impulse: Vector, denom: real, h: real, out: Body):
    dv = impulse[1] / denom
    out[0] = q[0] + wp.vec2d(h * dv, dv)


@wp.kernel
def move(q: Body, actions: Vector, index: int, dt: real, out: Body):
    v = actions[index]
    out[0] = wp.vec2d(q[0][0] + dt * v, v)


@wp.kernel
def _advance(
    q: wp.array(dtype=wp.vec2d),
    actions: wp.array(dtype=wp.float64),
    index: int,
    m: wp.float64,
    c: wp.float64,
    k: wp.float64,
    h: wp.float64,
    out: wp.array(dtype=wp.vec2d),
):
    # Implicit midpoint: solve directly for the velocity at the half step.
    y, v = q[0][0], q[0][1]
    mid = (m * v + h * (actions[index] - k * y)) / (m + h * c + h * h * k)
    out[0] = wp.vec2d(y + wp.float64(2.0) * h * mid, wp.float64(2.0) * mid - v)


@wp.kernel
def _objective(
    q: wp.array(dtype=wp.vec2d), dt: wp.float64, cost: wp.array(dtype=wp.float64)
):
    wp.atomic_add(cost, 0, dt * q[0][0] * q[0][0])


@wp.kernel
def feedback(q: Body, gains: Vector, i: int, force: Vector):
    """Smooth, unit-bounded damping force evaluated at the current state."""
    force[0] = -wp.tanh(gains[i] * q[0][1])
