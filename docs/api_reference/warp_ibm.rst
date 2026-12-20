warp.ibm
========

.. automodule:: warp.ibm
   :no-members:

See :doc:`Building a custom immersed boundary law <../domain_modules/ibm>`
for a runnable example with a user-defined marker kernel.

.. currentmodule:: warp.ibm

API
---

.. autosummary::
   :nosignatures:
   :toctree: _generated

   Grid2D
   PressureProjector
   accumulate_modal_moments_mac3d
   accumulate_rigid_reaction
   add_velocity_increment
   advance_coupled
   compute_coupling_gain
   compute_direct_forcing
   compute_marker_gains
   compute_slip_components
   gather_mac2d
   gather_mac2d_cubic
   get_transfer_kernels
   integrate_checkpointed
   mac_index
   make_grid_2d
   penalize_mac3d
   predict_velocity
   sample_cubic_periodic_y
   sample_ellipse_markers
   sample_linear_periodic_y
   scatter_add_mac2d
   scatter_add_mac2d_cubic
   solid_fraction
   spread_add_cubic_periodic_y
   spread_add_linear_periodic_y
   transform_rigid_markers
