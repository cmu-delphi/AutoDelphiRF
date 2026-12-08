# AutoDelphiRF documentation website

Source of <https://cmu-delphi.github.io/AutoDelphiRF/>, built with [Quarto](https://quarto.org).

```bash
# from the repository root
python -m venv .venv-docs && source .venv-docs/bin/activate
python -m pip install -e . -r website/requirements.txt

quarto preview website                              # live preview
quarto render website                               # build into website/_site/
python website/scripts/check_links.py website/_site # internal links and anchors
```

- Pages: `index.qmd`, `get-started/`, `tutorials/`, `web-app/`, `reference/`,
  `about/changelog.qmd`, `developers/`. `research/` and `about/index.qmd` are kept but not published for now.
- `reference/cli.qmd` and `reference/python-api.qmd` are generated at every render from the
  installed package (`scripts/gen_cli_reference.py`, `scripts/gen_python_reference.py`) and are
  not committed.
- `reference/r-delphirf.qmd` is generated from DelphiRF's Rd files by
  `scripts/gen_r_reference.R` and committed (the build does not install R).
- `data/tutorial/` holds summary tables of the end-to-end tutorial run
  (`scripts/summarize_tutorial_run.py`).
- `docs/demo.html` (repository root) is copied to `_site/demo.html` after rendering.
- Deployment: `.github/workflows/website.yml`.

The full maintainer guide, including deployment settings and how to refresh generated content,
is the website's [developer guide](developers/index.qmd).
