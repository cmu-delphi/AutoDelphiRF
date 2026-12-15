"""Primary RevRoute-pooling plus DelphiRF model strategy."""
from __future__ import annotations

from pathlib import Path
import pandas as pd

from ..revroute.pooling.plan import learn_task_pools

PRIMARY_METHODS = {"delphirf": "RevRoute DelphiRF"}

#: Stable identifier for RevRoute pooling followed by DelphiRF training.
PRIMARY_METHOD_ID = "revroute_delphirf"


def prepare_revroute_delphirf(prepared: pd.DataFrame, schedule: pd.DataFrame,
                              output: Path, *, preserve_existing: bool = False,
                              pool_workers: int = 1, pool_resolution: float = 0.0,
                              progress_total: int | None = None, episode_cache=None,
                              current_output: Path | None = None) -> Path:
    """Create the primary method's pools without applying DelphiRF lag bands.

    Returns the pool file DelphiRF trains on, the per-quantile ``revroute_pools_by_quantile.csv``.
    """
    return learn_task_pools(
        prepared, schedule, Path(output).with_name("revroute_pools.csv"),
        preserve_existing=preserve_existing,
        pool_workers=pool_workers, pool_resolution=pool_resolution,
        progress_total=progress_total, episode_cache=episode_cache,
        current_output=current_output)


__all__ = ["PRIMARY_METHODS", "PRIMARY_METHOD_ID",
           "prepare_revroute_delphirf"]
