"""Enforce the project's GPU-only learned-model inference rule.

CPU decoding, hashing, geometry and control-plane work remain permitted. GPU
readiness alone is not evidence that the model's parameter arrays are on GPU.
"""


def reject_cpu_inference():
    raise RuntimeError(
        "CPU model inference is prohibited. Use a free remote GPU first, or "
        "the local GPU; if neither fits, report the GPU blocker without CPU fallback."
    )


def require_jax_gpu(jax, parameter_tree=None):
    devices = list(jax.devices())
    if not devices or any(device.platform != "gpu" for device in devices):
        reject_cpu_inference()
    count = None
    if parameter_tree is not None:
        arrays = [leaf for leaf in jax.tree_util.tree_leaves(parameter_tree)
                  if isinstance(leaf, jax.Array)]
        if not arrays or any(not array.devices() or any(device.platform != "gpu"
                           for device in array.devices()) for array in arrays):
            raise RuntimeError("Actual JAX model parameters are not exclusively on GPU")
        count = len(arrays)
    return {"policy": "GPU_ONLY_REMOTE_FIRST_LOCAL_SECOND", "framework": "jax",
            "devices": [str(device) for device in devices], "GPU_parameter_arrays": count,
            "CPU_inference_fallback_allowed": False}


def require_torch_gpu(torch, model=None, tensors=()):
    if not torch.cuda.is_available():
        reject_cpu_inference()
    parameters = list(model.parameters()) if model is not None else []
    if model is not None and (not parameters or any(not value.is_cuda for value in parameters)):
        raise RuntimeError("Actual Torch model parameters are not exclusively on GPU")
    if any(not value.is_cuda for value in tensors if torch.is_tensor(value)):
        raise RuntimeError("Actual Torch model input tensors are not exclusively on GPU")
    return {"policy": "GPU_ONLY_REMOTE_FIRST_LOCAL_SECOND", "framework": "torch",
            "GPU_parameter_arrays": len(parameters), "CPU_inference_fallback_allowed": False}
