import warp as wp


def resolve(device):
    wp.init()
    if device == "auto":
        return wp.get_preferred_device()
    if device == "cpu" or device in {str(d) for d in wp.get_cuda_devices()}:
        return wp.get_device(device)
    raise ValueError(
        f"Unavailable device {device!r}. Use cpu, auto, or a visible cuda:N."
    )
