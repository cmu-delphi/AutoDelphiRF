"""Per-case ordering of quantile predictions written by the DelphiRF training adapter."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from autodelphirf.models.fit_spec import TRAINING_R_FILES, training_r_source
from autodelphirf.core.resources import resource_path

pytestmark = pytest.mark.skipif(shutil.which("Rscript") is None, reason="needs Rscript")


def sort_in_r(rows):
    script = f"""
      source("{resource_path('prediction_quantiles.R')}")
      m <- matrix(c({",".join("NA" if v is None else repr(v) for row in rows for v in row)}),
                  nrow = {len(rows)}, byrow = TRUE)
      cat(jsonlite::toJSON(sort_case_quantiles(m), digits = NA, na = "null"))
    """
    out = subprocess.run(["Rscript", "-e", script], capture_output=True, text=True, check=True)
    return [[None if v is None else float(v) for v in row] for row in json.loads(out.stdout)]


def test_complete_rows_are_sorted_as_before():
    rows = [[3.0, 1.0, 2.0, 5.0], [0.5, 0.25, 0.75, 1.0], [1.0, 2.0, 3.0, 4.0]]
    assert sort_in_r(rows) == [sorted(row) for row in rows]


def test_a_row_missing_quantiles_sorts_the_ones_it_has():
    rows = [[3.0, 1.0, 2.0, None],   # failed top quantile
            [None, 4.0, 1.0, 2.0],   # failed bottom quantile
            [5.0, None, 1.0, None],  # two failed in the middle and top
            [None, 2.0, None, None],  # one quantile: nothing to order
            [None, None, None, None]]  # unforecast row stays empty
    assert sort_in_r(rows) == [[1.0, 2.0, 3.0, None], [None, 1.0, 2.0, 4.0],
                               [1.0, None, 5.0, None], [None, 2.0, None, None],
                               [None, None, None, None]]


def test_the_adapter_sorts_with_the_shared_helper():
    # train_delphirf.R and assemble_delphirf_parts.R (batched fits) assemble with the same helper.
    script = training_r_source()
    assert '"prediction_quantiles.R"' in resource_path("train_delphirf.R").read_text()
    assert "source(file.path(resource_dir, helper), local = TRUE)" in script
    assert "assemble_prediction_parts(parts, quantile_pools, all_taus)" in script
    assert "assemble_prediction_parts(" in resource_path("assemble_delphirf_parts.R").read_text()
    helpers = resource_path("prediction_quantiles.R").read_text()
    assert "sort_case_quantiles(result[, ..cols])" in helpers
    # No second, complete-rows-only sort left behind in the driver outside the shared helper.
    driver = "\n".join(resource_path(name).read_text() for name in TRAINING_R_FILES
                       if name != "prediction_quantiles.R")
    assert "complete.cases(m)" not in driver
