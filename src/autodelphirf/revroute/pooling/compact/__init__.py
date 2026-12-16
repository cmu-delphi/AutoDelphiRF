"""``compact_exact`` pooling backend: the same pools as the reference backend (``revroute.pooling``) from
less memory. Opt in with AUTODELPHIRF_POOL_BACKEND=compact_exact; the reference stays the default. Both
backends build on ``revroute.pooling.shared`` (the algorithm contract and its pure computations); this
package imports no reference module, and keeps only its own data structures, memory management and
execution strategy. Its pools are checked against the reference's bit for bit (tests/test_compact_*):

* implicit lag-group neighbourhoods (``clustering.LagNeighbours``) instead of explicit N_0 lists;
* task references built on demand from integer group counts (``ExactPinballRisk.task_reference``);
* stage-2 bookkeeping: per-lag candidate sets, shared initial states, retired pairs dropped from the cache;
* stage-1 calibration one component at a time, E_0 edges within T_NN only;
* stage-1 searches evaluating only requested distances (compiled, exact lower-bound pruning);
* compact admissible pairs and a compiled array complete linkage;
* optional location-chunked task summaries (``chunks.PreparedChunks``).

Stage-2 bound pruning (``bv_pinball.BoundScorer``: candidates with Delta >= 0 or dominated by an earlier
candidate's upper bound are not scored exactly) is opt-in (AUTODELPHIRF_STAGE2_PRUNE=1); its bounds use
a rounding margin verified empirically.
"""
from .plan import learn_task_pools

__all__ = ["learn_task_pools"]
