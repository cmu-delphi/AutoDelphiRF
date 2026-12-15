"""The quantile levels every distributional forecast is issued and scored at."""
from __future__ import annotations

import numpy as np

from .resources import load_resource

#: One definition, shared with the R driver: ``resources/fitting_settings.json``.
QUANTILE_TAUS = np.array(load_resource("fitting_settings.json")["taus"], dtype=float)
