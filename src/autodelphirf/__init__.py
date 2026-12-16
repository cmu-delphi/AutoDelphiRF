"""AutoDelphiRF's command-line, Python, and web forecasting pipeline."""

#: Distribution version. Kept in step with ``pyproject.toml``.
__version__ = "0.1.1.dev0"

from .post_assessment.reliability import (add_interval_columns, calibrate, calibration_stratum,
                                          prospective_calibration)
from .core.config import DatasetConfig, load_dataset_config, write_resolved_config
from .pre_diagnosis.archive import diagnose_raw_archive, resolve_target_lag
from .core.io import load_prepared_triangles, triangle_files
from .pre_diagnosis.preparation import (PreparationError, PreparationSpec, build_spec,
                                        prepare_dataset)
from .core.resources import load_resource, resource_path
from .core.defaults import CALIBRATION_DEFAULTS, EVALUATION_DEFAULTS, VERSION
from .post_assessment.inference import bootstrap, primary_comparison_pairs
from .post_assessment.scoring import wis
from .core.quantiles import QUANTILE_TAUS
from .core.registry import PREDICTION_LAYERS, register_prediction_layer
from .core.context import attach_issued_context
from .revroute.pooling.plan import learn_task_pools
from .workflow.methods import train_requested_delphirf as train_delphirf
from .models.registry import DELPHIRF_METHODS, MODEL_METHODS
from .models.revroute_delphirf import PRIMARY_METHOD_ID
from .core.history import rolling_completed_training

__all__ = [
    "__version__",
    "DatasetConfig", "load_dataset_config", "write_resolved_config",
    "diagnose_raw_archive", "resolve_target_lag",
    "load_prepared_triangles", "triangle_files",
    "PreparationError", "PreparationSpec", "build_spec", "prepare_dataset",
    "load_resource", "resource_path",
    "PREDICTION_LAYERS", "register_prediction_layer",
    "VERSION", "learn_task_pools", "DELPHIRF_METHODS",
    "MODEL_METHODS", "PRIMARY_METHOD_ID", "train_delphirf",
    "CALIBRATION_DEFAULTS", "EVALUATION_DEFAULTS",
    "wis", "QUANTILE_TAUS",
    "attach_issued_context", "rolling_completed_training",
    "calibration_stratum", "calibrate", "prospective_calibration",
    "add_interval_columns",
    "bootstrap", "primary_comparison_pairs",
]
