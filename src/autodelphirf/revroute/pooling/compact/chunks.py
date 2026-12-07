"""Reading a prepared triangle a group of locations at a time (``compact_exact`` pooling backend)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ....core.io import read_csv, triangle_files


class PreparedChunks:
    """A prepared triangle read ``files_per_chunk`` location files at a time.

    RevRoute pooling reduces each location's rows to task summaries computed within that location, so
    it can consume a triangle chunk by chunk (``revroute.pooling.plan.learn_task_pools``) and never hold
    every location's rows at once. ``transform`` is applied to every chunk (the row-wise steps the run
    applies to the whole triangle: lag dtypes, dates, target maturity). CSV triangles only; location
    values are read as text, as ``load_prepared_triangles`` reads them.
    """

    def __init__(self, prepared_dir: Path, files_per_chunk: int = 100, transform=None):
        self.files = triangle_files(prepared_dir)
        if not self.files:
            raise FileNotFoundError(f"no prepared triangles found in {prepared_dir}")
        if self.files[0].suffix == ".parquet":
            raise ValueError("PreparedChunks reads CSV triangles")
        self.files_per_chunk = max(1, int(files_per_chunk))
        self.transform = transform

    @property
    def columns(self) -> list[str]:
        return list(read_csv(self.files[0], nrows=0).columns)

    def chunks(self):
        for start in range(0, len(self.files), self.files_per_chunk):
            frame = pd.concat([read_csv(path) for path in self.files[start:start + self.files_per_chunk]],
                              ignore_index=True)
            yield self.transform(frame) if self.transform is not None else frame


__all__ = ["PreparedChunks"]
