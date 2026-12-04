class Placeholder:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError('pytorch3d rendering is not available in the S2 shim; FoundationPose uses nvdiffrast')


def placeholder_function(*args, **kwargs):
    raise NotImplementedError('pytorch3d rendering is not available in the S2 shim')
