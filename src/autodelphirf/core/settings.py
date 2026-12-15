"""The run settings: one definition of each setting's default, allowed values and validation.

Every place a setting enters or leaves the package reads this table: the raw dataset config and the CLI
(``app.cli``), the preparation spec and the dataset JSON it writes (``pre_diagnosis.preparation``), the
dataset config and the resolved config (``core.config``), the update path's frozen settings, and -- for
the DelphiRF fitting settings -- the R driver, through ``resources/fitting_settings.json``, which supplies
those defaults here as well.

Where a setting may appear:
  * ``raw``: the raw dataset config (and the arguments built from it);
  * ``dataset``: the dataset JSON / ``DatasetConfig`` and ``resolved_config.json``;
  * ``case_selection``: recorded in ``preparation.json`` and frozen by a deployment's first run.
"""
from __future__ import annotations

from dataclasses import dataclass

from .county_mode import COUNTY_MODE_CHOICES
from .defaults import DEFAULT_REVROUTE_POOL_RESOLUTION, check_pool_resolution
from .resources import load_resource

_FITTING = load_resource("fitting_settings.json")
EXTRAS_PENALTIES = tuple(_FITTING["naive_extras_penalty"]["choices"])


@dataclass(frozen=True)
class Setting:
    name: str
    default: object
    #: "bool", "choice", "positive_int" or "resolution".
    kind: str
    choices: tuple = ()
    raw: bool = False
    dataset: bool = False
    case_selection: bool = False
    #: The value a first run's preparation record that predates the setting ran with.
    legacy_default: object = None

    def check(self, value):
        """``value`` validated, or ValueError naming the setting."""
        if self.kind == "bool":
            if not isinstance(value, bool):
                raise ValueError(f"{self.name} must be true or false, got {value!r}")
        elif self.kind == "choice":
            if value not in self.choices:
                allowed = " or ".join(f'"{c}"' for c in self.choices)
                raise ValueError(f"{self.name} must be {allowed}, got {value!r}")
        elif self.kind == "positive_int":
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{self.name} must be a positive integer, got {value!r}")
        elif self.kind == "resolution":
            try:
                value = check_pool_resolution(value)
            except ValueError as error:
                raise ValueError(f"{self.name}: {error}") from None
        return value


#: In the order the dataset JSON and resolved_config.json write them.
SETTINGS = {setting.name: setting for setting in (
    Setting("genuine_training", True, "bool", raw=True, dataset=True, case_selection=True,
            legacy_default=True),
    Setting("genuine_testing", True, "bool", raw=True, dataset=True, case_selection=True,
            legacy_default=True),
    # Prospective interval calibration, quantile reliability and PIT of the distribution methods;
    # bootstrap comparisons are not affected.
    Setting("calibration_assessment", True, "bool", dataset=True),
    # Runtime only: processes, never results, so never frozen.
    Setting("revroute_pool_workers", 1, "positive_int", raw=True, dataset=True),
    Setting("revroute_fit_cores", 1, "positive_int", raw=True, dataset=True),
    # Changes pools, so a deployment keeps its first run's; a record without it pooled exactly.
    Setting("revroute_pool_resolution", DEFAULT_REVROUTE_POOL_RESOLUTION, "resolution", raw=True,
            dataset=True, case_selection=True, legacy_default=0.0),
    Setting("backtest_by_origin", False, "bool", raw=True, dataset=True),
    # DelphiRF fits the remaining revision with the provisional value as a fixed offset. A record
    # without it fitted the target.
    Setting("delphirf_revision_offset", _FITTING["revision_offset"]["default"], "bool", raw=True,
            dataset=True, case_selection=True, legacy_default=False),
    # The extras penalty of each DelphiRF method, independent of the offset.
    Setting("naive_delphirf_extras_penalty", _FITTING["naive_extras_penalty"]["default"], "choice",
            EXTRAS_PENALTIES, raw=True, dataset=True, case_selection=True, legacy_default="fixed"),
    Setting("revroute_delphirf_extras_penalty", _FITTING["revroute_extras_penalty"]["default"],
            "choice", EXTRAS_PENALTIES, raw=True, dataset=True, case_selection=True,
            legacy_default="fixed"),
    Setting("county_mode", "auto", "choice", COUNTY_MODE_CHOICES, dataset=True),
    Setting("chunked_backtest", True, "bool", dataset=True),
    Setting("prepare_workers", 1, "positive_int", raw=True),
)}

RAW_SETTINGS = tuple(name for name, s in SETTINGS.items() if s.raw)
DATASET_SETTINGS = tuple(name for name, s in SETTINGS.items() if s.dataset)
CASE_SELECTION_SETTINGS = tuple(name for name, s in SETTINGS.items() if s.case_selection)


def default(name: str):
    return SETTINGS[name].default


def check_setting(name: str, value):
    return SETTINGS[name].check(value)


def read_settings(record: dict, names, *, context: str = "", defaults: bool = True) -> dict:
    """The named settings of ``record`` (a parsed JSON object), validated. Absent settings take their
    default, or are left out with ``defaults=False`` (an update then inherits the first run's)."""
    values = {}
    for name in names:
        if name in record:
            try:
                values[name] = check_setting(name, record[name])
            except ValueError as error:
                raise ValueError(f"{context}{error}") from None
        elif defaults:
            values[name] = default(name)
    return values


#: Fields an earlier version recorded that this one still reads (the pool rule's compatibility check,
#: ``core.defaults.check_recorded_pool_rule``).
LEGACY_POOL_FIELDS = ("revroute_pool_rule", "revroute_min_pool_rows")


def check_known_fields(record: dict, known, what: str) -> None:
    """A record naming a field this version does not know was written by another version: an error,
    so a removed setting can never be dropped silently."""
    unknown = sorted(key for key in record if not str(key).startswith("_") and key not in known)
    if unknown:
        raise ValueError(f"{what} has fields this version does not know: {unknown}. They were "
                         "removed or renamed; prepare the dataset again with the current version.")


def frozen_value(selection: dict, name: str):
    """A case-selection setting as a deployment's first run recorded it (``preparation.json``); a
    record that predates the setting ran with its legacy default."""
    check_known_fields(selection, CASE_SELECTION_SETTINGS + LEGACY_POOL_FIELDS,
                       "the first run's case selection (preparation.json)")
    return selection.get(name, SETTINGS[name].legacy_default)


__all__ = ["CASE_SELECTION_SETTINGS", "DATASET_SETTINGS", "EXTRAS_PENALTIES", "LEGACY_POOL_FIELDS",
           "RAW_SETTINGS", "SETTINGS", "Setting", "check_known_fields", "check_setting", "default",
           "frozen_value", "read_settings"]
