"""Copy the existing static interface demonstration into the rendered site.

``docs/demo.html`` has been published at
https://cmu-delphi.github.io/AutoDelphiRF/demo.html. Copying it to
``_site/demo.html`` keeps that address valid once the documentation website
is deployed from the same repository. The source file is left unchanged.
Runs as a Quarto post-render step.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil

WEBSITE = Path(os.environ.get("QUARTO_PROJECT_DIR", Path(__file__).resolve().parents[1]))
SOURCE = WEBSITE.parent / "docs" / "demo.html"
SITE = WEBSITE / "_site"


def main() -> None:
    if not SOURCE.is_file():
        raise SystemExit(f"static demonstration not found: {SOURCE}")
    if not SITE.is_dir():
        # A single-page preview render has no site directory to copy into.
        return
    shutil.copy2(SOURCE, SITE / "demo.html")


if __name__ == "__main__":
    main()
