"""RevRoute task geometry, clustering, and pooling plans: the reference backend.

Shared contract and pure computations: ``shared``; the memory-lean backend: ``compact``.
"""

from .clustering import sparse_task_pooling
from .geometry import build_task_geometry
from .plan import learn_task_pools

__all__ = ["build_task_geometry", "learn_task_pools", "sparse_task_pooling"]
