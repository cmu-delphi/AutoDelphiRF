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

    def __init__(self, prepared_dir: Path, files_per_chunk: int = 100, transform=None,
                 scale_releases: tuple | None = None):
        # (cutoff, path): every location's releases its adaptive scale at that cutoff is measured from
        # (core.log_scale.released_by), for a triangle that holds only part of each location's history.
        self.scale_releases = scale_releases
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

    def releases_at(self, cutoff):
        """The releases the scales at ``cutoff`` are measured from, or None to use each chunk's own."""
        if self.scale_releases is None:
            return None
        recorded, path = self.scale_releases
        if pd.Timestamp(recorded) != pd.Timestamp(cutoff):
            raise ValueError(f"scale releases are for {recorded}, not the cutoff {cutoff}")
        return read_csv(path)

    def __len__(self) -> int:
        """The number of chunks."""
        return -(-len(self.files) // self.files_per_chunk)

    def chunk(self, k: int) -> pd.DataFrame:
        """Chunk ``k`` (0-based): its files read and concatenated in order, then transformed."""
        start = int(k) * self.files_per_chunk
        frame = pd.concat([read_csv(path) for path in self.files[start:start + self.files_per_chunk]],
                          ignore_index=True)
        return self.transform(frame) if self.transform is not None else frame

    def chunks(self):
        for k in range(len(self)):
            yield self.chunk(k)


__all__ = ["PreparedChunks"]
