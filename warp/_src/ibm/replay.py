# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded-length Warp tapes for differentiable time integration."""

import warp as wp


def integrate_checkpointed(step, initial, steps, *, interval, tape, parameters=()):
    """Record a trajectory between two 'with tape:' scopes.

    step(i, state, local_tape) returns a tuple of fresh Warp arrays. It must
    be deterministic, with immutable inputs and no external side effects.
    local_tape is None during the initial pass. On replay, outputs must have
    gradients. Include any running objective as another state component.
    List all differentiable closure inputs in parameters for tape.zero().
    Use the same device and stream through backward. First derivatives only.
    """
    if type(steps) is not int or type(interval) is not int or min(steps, interval) < 1:
        raise ValueError("steps and interval must be positive integers")
    if not isinstance(tape, wp.Tape):
        raise TypeError("Expected a Warp tape")
    initial = tuple(initial)
    parameters = tuple(parameters)
    if not initial or any(not isinstance(a, wp.array) or a.device != initial[0].device for a in initial + parameters):
        raise ValueError("Use Warp arrays on one device and a nonempty state")
    if len({a.ptr for a in initial}) != len(initial):
        raise ValueError("State arrays must be distinct")
    # Reject nested recording before launching the unrecorded forward pass.
    with tape:
        pass

    def advance(i, state, local):
        out = tuple(step(i, state, local))
        if len(out) != len(state):
            raise ValueError("State size changed")
        pointers = {a.ptr for a in state}
        for a, b in zip(state, out, strict=True):
            if (
                not isinstance(b, wp.array)
                or b.shape != a.shape
                or b.dtype != a.dtype
                or b.device != a.device
                or b.ptr in pointers
                or (local is not None and not b.requires_grad)
            ):
                raise ValueError("Return fresh matching arrays with gradients during replay")
            pointers.add(b.ptr)
        return out

    frames = []
    state = initial
    with wp.ScopedDevice(initial[0].device):
        for i in range(steps):
            if i % interval == 0:
                frames.append((i, state))
            state = advance(i, state, None)
        final = tuple(wp.clone(a, requires_grad=True) for a in state)

    def backward():
        seed = tuple(a.grad for a in final)
        with wp.ScopedDevice(initial[0].device):
            for start, frame in reversed(frames):
                inputs = frame if start == 0 else tuple(wp.clone(a, requires_grad=True) for a in frame)
                current = inputs
                with wp.Tape() as local:
                    for i in range(start, min(start + interval, steps)):
                        current = advance(i, current, local)
                local.backward(grads=dict(zip(current, seed, strict=True)))
                seed = tuple(a.grad for a in inputs)

    tape.record_func(backward, [a for a in initial + parameters + final if a.requires_grad])
    return final
