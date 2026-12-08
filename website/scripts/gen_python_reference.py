"""Generate reference/python-api.qmd from the installed package's docstrings.

The reference covers every name in ``autodelphirf.__all__`` plus the few
module-level entry points the command line itself calls. Signatures come from
``inspect.signature`` and text from the docstrings, so the page cannot
describe an argument the code does not have. Runs as a Quarto pre-render step.
"""
from __future__ import annotations

import importlib
import inspect
import os
from pathlib import Path
import re

import autodelphirf

WEBSITE = Path(os.environ.get("QUARTO_PROJECT_DIR", Path(__file__).resolve().parents[1]))
OUTPUT = WEBSITE / "reference" / "python-api.qmd"

GROUPS = [
    ("Configuration", "Dataset configuration objects read by the workflow.",
     ["DatasetConfig", "load_dataset_config", "write_resolved_config"]),
    ("Diagnosis and preparation",
     "Raw-archive diagnosis, preprocessing specifications, and prepared-triangle input.",
     ["diagnose_raw_archive", "resolve_target_lag", "build_spec", "PreparationSpec",
      "prepare_dataset", "PreparationError", "load_prepared_triangles", "triangle_files"]),
    ("Model training and task pooling",
     "RevRoute task pooling and the bridge to the installed DelphiRF package.",
     ["learn_task_pools", "train_delphirf", "DELPHIRF_METHODS", "MODEL_METHODS",
      "PRIMARY_METHOD_ID", "PREDICTION_LAYERS", "register_prediction_layer",
      "rolling_completed_training", "attach_issued_context"]),
    ("Evaluation and calibration",
     "Scoring, prospective interval calibration, and bootstrap comparison.",
     ["wis", "calibration_stratum", "calibrate", "prospective_calibration",
      "add_interval_columns", "bootstrap", "primary_comparison_pairs"]),
    ("RED comparator", "The optional curve-routing comparator (`red` method).",
     ["replay", "ROUTED_TAUS", "weighted_quantiles", "weighted_median",
      "attach_revision_progress", "build_curve_routing", "compute_weights",
      "robust_mad_scale", "FEATURE"]),
    ("Package resources and constants", "Shipped JSON resources and fixed design constants.",
     ["load_resource", "resource_path", "VERSION", "ROUTING_DEFAULTS", "CALIBRATION_DEFAULTS",
      "EVALUATION_DEFAULTS", "__version__"]),
]

#: Entry points the CLI calls that are not re-exported at the package top level.
ENTRY_POINTS = [
    ("autodelphirf.pre_diagnosis.preparation", "diagnose_archive"),
    ("autodelphirf.workflow.run", "run_pipeline"),
    ("autodelphirf.post_assessment.run", "assess_results"),
    ("autodelphirf.post_assessment.reassessment", "reassess"),
]


def to_markdown(doc: str) -> str:
    """Convert the reStructuredText conventions used in the docstrings."""
    doc = re.sub(r":(?:func|class|meth|mod|data|attr):`~?([^`]+)`", r"`\1`", doc)
    doc = re.sub(r"``([^`]+)``", r"`\1`", doc)
    out, in_code = [], False
    for line in doc.splitlines():
        # Indented continuation lines would become Markdown code blocks;
        # keep literal blocks introduced by "::" as code, flatten the rest.
        if line.rstrip().endswith("::"):
            out.append(line.rstrip()[:-1])
            out.append("")
            out.append("```text")
            in_code = True
            continue
        if in_code:
            if line.strip() and not line.startswith((" ", "\t")):
                out.append("```")
                in_code = False
            else:
                out.append(line[4:] if line.startswith("    ") else line)
                continue
        out.append(line.strip() if line.startswith("    ") else line)
    if in_code:
        out.append("```")
    return "\n".join(out).strip()


def signature(name: str, obj) -> str:
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return name
    text = f"{name}{sig}"
    if len(text) <= 88:
        return text
    params = [str(p) for p in sig.parameters.values()]
    # Re-insert the keyword-only marker that str(param) omits.
    kinds = [p.kind for p in sig.parameters.values()]
    rendered, star_done = [], False
    for param, param_kind in zip(params, kinds):
        if param_kind is inspect.Parameter.KEYWORD_ONLY and not star_done:
            if not any(k is inspect.Parameter.VAR_POSITIONAL for k in kinds):
                rendered.append("*")
            star_done = True
        rendered.append(param)
    tail = f" -> {inspect.formatannotation(sig.return_annotation)}" \
        if sig.return_annotation is not inspect.Signature.empty else ""
    return f"{name}(\n    " + ",\n    ".join(rendered) + f"\n){tail}"


def kind(obj) -> str:
    if inspect.isclass(obj):
        if issubclass(obj, BaseException):
            return "exception"
        return "class"
    if callable(obj):
        return "function"
    return "constant"


def anchor(name: str) -> str:
    if name == "__version__":
        return "dunder-version"
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def entry(qualified: str, name: str, obj) -> list[str]:
    lines = [f"### `{name}` {{#{anchor(qualified)}}}", ""]
    module = getattr(obj, "__module__", None) if not isinstance(obj, (dict, tuple, str)) else None
    location = f"Defined in `{module}`." if module and module.startswith("autodelphirf") else ""
    lines += [f"*{kind(obj).capitalize()}.* {location}".strip(), ""]
    if kind(obj) == "constant":
        # Drop memory addresses (" at 0x7f...") so the page is the same on every build.
        value = re.sub(r" at 0x[0-9a-f]+", "", repr(obj))
        if len(value) > 600:
            value = value[:600] + " ..."
        lines += ["```python", f"{name} = {value}", "```", ""]
        return lines
    lines += ["```python", signature(name, obj), "```", ""]
    doc = inspect.getdoc(obj)
    if doc and not (inspect.isclass(obj) and doc.startswith(obj.__name__ + "(")):
        lines += [to_markdown(doc), ""]
    else:
        lines += ["*No docstring.*", ""]
    if inspect.isclass(obj) and hasattr(obj, "__dataclass_fields__"):
        lines += ["| Field | Type |", "|---|---|"]
        for field_name, field in obj.__dataclass_fields__.items():
            annotation = field.type if isinstance(field.type, str) else getattr(
                field.type, "__name__", str(field.type))
            lines.append(f"| `{field_name}` | `{annotation}` |")
        lines.append("")
    return lines


def main() -> None:
    exported = set(autodelphirf.__all__)
    grouped = {name for _, _, names in GROUPS for name in names}
    ungrouped = sorted(exported - grouped)
    lines = [
        "---",
        'title: "Python API"',
        'description: "Functions, classes, and constants exported by the autodelphirf package, '
        'generated from their signatures and docstrings."',
        "---",
        "",
        "<!-- Generated by website/scripts/gen_python_reference.py. Do not edit by hand. -->",
        "",
        "::: {.callout-warning}",
        "## Development-stage interface",
        f"These are the names exported by `autodelphirf.__all__` in version "
        f"{autodelphirf.__version__}. AutoDelphiRF is pre-release software and does not yet "
        "promise a stable Python API: names and signatures may change between development "
        "versions. The [command-line interface](cli.qmd) and the "
        "[configuration files](configuration.qmd) are the supported ways to run complete "
        "analyses; the functions below are documented for inspection, testing, and "
        "extension.",
        ":::",
        "",
        "Signatures and descriptions are taken from the installed package at website build "
        "time.",
        "",
    ]
    for title, description, names in GROUPS:
        lines += [f"## {title}", "", description, ""]
        for name in names:
            if name not in exported:
                raise SystemExit(f"{name} is listed in the reference but not exported")
            lines += entry(name, name, getattr(autodelphirf, name))
    if ungrouped:
        lines += ["## Other exports", ""]
        for name in ungrouped:
            lines += entry(name, name, getattr(autodelphirf, name))
    lines += [
        "## Workflow entry points",
        "",
        "These functions are not re-exported at the package top level. They are what the "
        "command line calls, and are listed so that a Python user can reproduce a CLI step.",
        "",
    ]
    for module_name, name in ENTRY_POINTS:
        module = importlib.import_module(module_name)
        lines += entry(f"{module_name}.{name}", f"{module_name}.{name}", getattr(module, name))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
