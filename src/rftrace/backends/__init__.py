"""Backend-neutral ray-tracing interfaces and concrete backends."""

from rftrace.backends.base import (
    BackendCapabilities,
    BackendRayArrays,
    BuildStats,
    QueryStats,
    RayTracingBackend,
)
from rftrace.backends.cuda import CudaBackend
from rftrace.backends.embree import EmbreeBackend
from rftrace.backends.optix import OptiXBackend
from rftrace.backends.vulkan import VulkanBackend

__all__ = [
    "BackendCapabilities",
    "BackendRayArrays",
    "BuildStats",
    "CudaBackend",
    "EmbreeBackend",
    "OptiXBackend",
    "QueryStats",
    "RayTracingBackend",
    "VulkanBackend",
    "get_backend",
]


def get_backend(name: str, **kwargs) -> RayTracingBackend:
    """Instantiate a registered acceleration backend by name."""
    if name == "embree":
        return EmbreeBackend(**kwargs)
    if name == "optix":
        return OptiXBackend(**kwargs)
    if name == "cuda":
        return CudaBackend(**kwargs)
    if name == "vulkan":
        return VulkanBackend(**kwargs)
    raise ValueError(f"unknown backend {name!r}; available: 'embree', 'optix', 'cuda', 'vulkan'")
