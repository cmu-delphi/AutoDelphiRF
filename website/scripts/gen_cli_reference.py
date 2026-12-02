"""Generate reference/cli.qmd from the installed ``autodelphirf`` parser.

Runs as a Quarto pre-render step, so the command reference is always the
argparse definition in ``autodelphirf.app.cli.build_parser`` and never a copy
maintained by hand. Requires AutoDelphiRF to be importable.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import textwrap

from autodelphirf import __version__
from autodelphirf.app.cli import build_parser

WEBSITE = Path(os.environ.get("QUARTO_PROJECT_DIR", Path(__file__).resolve().parents[1]))
OUTPUT = WEBSITE / "reference" / "cli.qmd"

#: One-paragraph explanations shown above each generated option table. They
#: describe how the subcommands fit together; every option detail below them
#: is generated.
COMMAND_NOTES = {
    "diagnose": "Pure Python: reads the archive, applies the shared cleaning contract, and "
                "prints the diagnosis. It writes nothing and does not need R.",
    "prepare": "Diagnoses the archive, then calls `prepare_triangle.R`, which runs "
               "`DelphiRF::data_preprocessing()` for each location. Writes the prepared "
               "triangle, `test_dates.csv`, `preparation.json`, and a dataset JSON. Needs R, "
               "DelphiRF, and (for the default Parquet format) the R `arrow` package.",
    "run": "With `--archive` or `--raw-config`, runs `prepare` first; with `--config`, reruns "
           "a dataset that `autodelphirf prepare` built, without rereading the raw archive. "
           "Fits every retraining origin, forecasts, scores, and writes the assessment "
           "tables described in [Output files](outputs.qmd).",
    "update": "For a deployment that already has a completed run in its working directory. "
              "Freezes the first run's preparation settings, rebuilds the prepared data from "
              "the new complete archive, reuses saved models between retraining origins, and "
              "appends only newly issued forecasts to the forecast ledger.",
    "assess": "Reruns post-forecast assessment from saved predictions into a new timestamped "
              "directory. Never invokes R or refits a model.",
    "init": "Writes the raw-archive configuration template documented in "
            "[Configuration](configuration.qmd#raw-archive-configuration).",
    "web": "Starts the local browser application described in the "
           "[Web Application guide](../tutorials/web-app.qmd).",
}


def option_label(action: argparse.Action) -> str:
    if not action.option_strings:
        return f"`{action.dest}`"
    labels = []
    for option in action.option_strings:
        if action.nargs == 0:
            labels.append(f"`{option}`")
        else:
            metavar = action.metavar or action.dest.upper()
            if isinstance(metavar, tuple):
                metavar = " ".join(metavar)
            labels.append(f"`{option} {metavar}`")
    return "<br>".join(labels)


def default_label(action: argparse.Action) -> str:
    if action.required:
        return "required"
    if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
        return "off" if action.default in (False, None) else "on"
    if action.default is None or action.default is argparse.SUPPRESS:
        return "—"
    value = action.default
    if isinstance(value, tuple):
        value = ",".join(map(str, value))
    return f"`{value}`"


def escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def sentence(text: str) -> str:
    text = text.strip()
    if text and text[-1] not in ".:;!?)":
        text += "."
    return text[:1].upper() + text[1:] if text else text


def describe(action: argparse.Action) -> str:
    text = sentence(escape(action.help or ""))
    if action.choices and not isinstance(action.choices, dict):
        text += " Choices: " + ", ".join(f"`{choice}`" for choice in action.choices) + "."
    return text


def subparsers(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    return {}


def command_section(name: str, parser: argparse.ArgumentParser) -> list[str]:
    lines = [f"## `autodelphirf {name}` {{#{name}}}", ""]
    if parser.description:
        lines += [textwrap.fill(parser.description, 100), ""]
    if name in COMMAND_NOTES:
        lines += [COMMAND_NOTES[name], ""]
    usage = parser.format_usage().replace("usage: ", "").strip()
    lines += ["```text", usage, "```", ""]
    exclusive = {id(action): group for group in parser._mutually_exclusive_groups
                 for action in group._group_actions}
    for group in parser._action_groups:
        actions = [action for action in group._group_actions
                   if not isinstance(action, argparse._HelpAction)
                   and action.help is not argparse.SUPPRESS]
        if not actions:
            continue
        title = group.title or "options"
        if title in ("options", "optional arguments"):
            title = "Command options"
        lines += [f"**{title[0].upper() + title[1:]}**", ""]
        if group.description:
            lines += [group.description, ""]
        lines += ["| Option | Default | Description |", "|---|---|---|"]
        for action in actions:
            note = ""
            if id(action) in exclusive:
                peers = [a.option_strings[0] for a in exclusive[id(action)]._group_actions
                         if a is not action and a.option_strings]
                note = f" Mutually exclusive with {', '.join(f'`{p}`' for p in peers)}."
                if exclusive[id(action)].required:
                    note += " One of the group is required."
            lines.append(f"| {option_label(action)} | {default_label(action)} | "
                         f"{describe(action)}{note} |")
        lines.append("")
    return lines


def main() -> None:
    parser = build_parser()
    commands = subparsers(parser)
    lines = [
        "---",
        'title: "Commands and options"',
        'description: "Every autodelphirf subcommand, option, and default, generated from the '
        'installed argument parser."',
        "---",
        "",
        "<!-- Generated by website/scripts/gen_cli_reference.py. Do not edit by hand. -->",
        "",
        "::: {.callout-note appearance=\"simple\"}",
        f"Generated from `autodelphirf.app.cli.build_parser()` of AutoDelphiRF "
        f"{__version__} at website build time. Run `autodelphirf <command> --help` for the "
        "same information in a terminal.",
        ":::",
        "",
        "The `autodelphirf` executable is installed with the Python package (entry point "
        "`autodelphirf.app.cli:main`; `python -m autodelphirf` is equivalent). Each "
        "subcommand reports a user error as one line on standard error and exits with status "
        "2; an unexpected internal error is shown as a full traceback.",
        "",
        "| Command | Purpose | Needs R |",
        "|---|---|---|",
    ]
    needs_r = {"diagnose": "No", "prepare": "Yes", "run": "Yes", "update": "Yes",
               "assess": "No", "init": "No", "web": "For preparation and runs"}
    for name, sub in commands.items():
        help_text = next((c.help for a in parser._actions
                          if isinstance(a, argparse._SubParsersAction)
                          for c in a._choices_actions if c.dest == name), "") or ""
        lines.append(f"| [`{name}`](#{name}) | {sentence(escape(help_text))} | {needs_r.get(name, '')} |")
    lines += [
        "",
        "## `--raw-config` and command-line options",
        "",
        "`--raw-config` is a complete description of an analysis. `diagnose`, `prepare`, and "
        "`run` refuse to combine it with any archive, column, preprocessing, calendar, or "
        "method option, so a configuration file is never silently overridden. The file "
        "format is documented in [Configuration](configuration.qmd).",
        "",
    ]
    for name, sub in commands.items():
        lines += command_section(name, sub)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
