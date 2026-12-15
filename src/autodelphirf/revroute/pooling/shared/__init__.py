"""Shared core of RevRoute pooling: the algorithm contract both backends implement.

Dependency direction (no cycles)::

    shared  <-  reference backend (revroute.pooling: geometry, clustering, bv_pinball, plan)
    shared  <-  compact backend   (revroute.pooling.compact)

``shared`` imports neither backend, and the compact backend imports no reference module; the only
link between the two backends is the public entry ``revroute.pooling.plan.learn_task_pools``, which
dispatches to the compact backend when it is selected (``shared.plan.pool_backend``).

* ``geometry``: episode summaries and the robust statistics of the task geometry (process profile,
  revision curve, stage).
* ``clustering``: the sparse task geometry and its structural candidates (``N_0``), scale calibration,
  threshold, admissible-pair searches, and the complete-linkage engines and templates
  (``complete_linkage_pools``, ``admissible_bits``) that each backend calls with its own engines.
* ``bv_pinball``: quantile levels, revision targets and their rounding, pooled ``kappa``, exact pinball
  risks and merge changes (Delta).
* ``_merge_kernels``: the optional numba kernels (and the one numba probe) for merge scoring and
  linkage.
* ``plan``: the stage-3 orchestration (``learn_pools``) and the backend contract (``PoolingBackend``,
  ``OriginPools``).

Each backend keeps only what genuinely differs: its data structures (explicit ``N_0`` lists or the
implicit ``LagNeighbours``), memory management (chunked triangles, memory-mapped stage-2 states) and
execution strategy (search scheduling, sparse linkage bookkeeping, greedy-merge bookkeeping, pruning).
"""
