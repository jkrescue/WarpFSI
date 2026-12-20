Building a custom immersed boundary law
=======================================

Suppose a thin screen resists flow across it but allows free sliding along it.
A componentwise correction toward zero velocity would also damp tangential
motion. Instead, sample both velocity components at each marker, compute one
normal impulse per marker, then spread its two components back to the grid.

Use the `research build <https://github.com/jkrescue/WarpFSI#build>`_ with CUDA.
Save the three Python blocks in order in ``screen.py`` and run ``python screen.py``
in the activated environment. This example checks one interface correction
before pressure projection.

1. Choose the transfer pair
----------------------------

On a 2D staggered grid, the two velocity components live on different faces.
Gather interpolates each component to the same physical marker position.
Spread adds marker values to faces using the transpose of that interpolation.
Select the pair once, outside the time loop.

.. code-block:: python

    import numpy as np

    import warp as wp
    import warp.ibm

    gather, spread = wp.ibm.get_transfer_kernels("peskin4")
    grid = wp.ibm.make_grid_2d()

Use ``linear`` for a compact two-point stencil per axis, ``catmull_rom`` for
four-point interpolation with signed weights, or ``peskin4`` for a nonnegative
four-point regularized delta. Changing this choice leaves the force law intact.
The stencil must fit in x for both face components. Indices wrap in y.

2. Write the marker law
------------------------

For unit normal **n** and sampled velocity **v**, the stationary screen gives
the fluid an impulse **I** = −g (**v** · **n**) **n**. The law is independent of
normal orientation because reversing **n** leaves **I** unchanged.
The gain g is nonnegative. For a moving screen, subtract the wall velocity
from **v** before taking the dot product.

.. code-block:: python

    @wp.kernel
    def normal_drag(
        velocity: wp.array2d[wp.float64],
        normal: wp.vec2d,
        gain: wp.array[wp.float64],
        impulse: wp.array2d[wp.float64],
    ):
        m = wp.tid()
        v = wp.vec2d(velocity[m, 0], velocity[m, 1])
        strength = -gain[0] * wp.dot(v, normal)
        impulse[m, 0] = strength * normal[0]
        impulse[m, 1] = strength * normal[1]

Launch this kernel over the marker count. A single thread reads both components.
For a curved surface, pass an array of unit normals and read one per marker.
Keep the same gather and spread calls.

3. Check the impulse and its derivative
----------------------------------------

Place 16 markers one cell apart along the tangent (−0.6, 0.8). A uniform
flow (1, 0) gives a normal speed of 0.8. Use unit face mass and unit marker
weights. The expected total normal impulse is −16 × 0.8 × g, and the tangential
impulse must vanish at every marker.

.. code-block:: python

    normal = np.array([0.8, 0.6])
    tangent = np.array([-0.6, 0.8])
    positions = 16.0 + (np.arange(16)[:, None] - 7.5) * tangent
    field = np.zeros((2, 32, 32))
    field[0] = 1.0

    with wp.ScopedDevice("cuda:0"):
        u = wp.array(field, dtype=wp.float64)
        x = wp.array(positions, dtype=wp.float64)
        v = wp.empty_like(x)
        valid = wp.empty(x.shape, dtype=wp.int32)
        gain = wp.array([0.25], dtype=wp.float64, requires_grad=True)
        impulse = wp.empty_like(x, requires_grad=True)
        delta = wp.zeros_like(u, requires_grad=True)

        wp.launch(gather, x.shape, [u, x, grid], [v])
        with wp.Tape() as tape:
            wp.launch(normal_drag, len(positions), [v, wp.vec2d(*normal), gain], [impulse])
            wp.launch(spread, x.shape, [x, impulse, grid], [delta, valid])

        if not valid.numpy().all():
            raise ValueError("Incomplete marker stencil")

        seed = np.broadcast_to(normal[:, None, None], field.shape).copy()
        tape.backward(grads={delta: wp.array(seed, dtype=wp.float64)})
        total = delta.numpy().sum(axis=(1, 2))
        np.testing.assert_allclose(impulse.numpy() @ tangent, 0.0, atol=1e-12)
        np.testing.assert_allclose(total, -3.2 * normal, rtol=1e-12)
        np.testing.assert_allclose(gain.grad.numpy(), [-12.8], rtol=1e-12)
        print("Normal impulse and derivative", total @ normal, gain.grad.numpy()[0])

The seed projects every face increment onto the normal and sums the result.
Expect approximately ``-3.2`` and ``-12.8``. Gather is outside the tape because
only g varies. For position derivatives, record gather too, enable gradients
on positions and sampled velocities, and check against central differences.

Using the law in a time step
-----------------------------

* Supply the predicted velocity in place of the uniform field. Clear the
  increment before each spread. Keep distinct intermediate buffers while
  recording a trajectory.
* For force per unit length, multiply by marker length and time step to obtain
  impulse. Divide the spread impulse by face mass to obtain a velocity change.
  Apply the opposite physical impulse to a dynamic structure before any mass
  scaling. Do not count factors already included in g twice.
* Add the velocity change with ``wp.ibm.add_velocity_increment`` and apply
  your incompressibility projection. Recheck normal slip after projection.
  A permeable screen allows residual slip. This check alone cannot establish
  no-slip accuracy or time-step stability.
* ``advance_coupled(basis=...)`` selects a transfer pair for its built-in
  correction. To use a custom law, assemble the launches above in your own
  time loop. The gain derivative here holds geometry and flow fixed.

For a nonlinear law and finite-difference checks, see
`Recipe 01 <https://github.com/jkrescue/WarpFSI/blob/main/recipes/01_marker_transfer_and_gain_gradient.ipynb>`_.
