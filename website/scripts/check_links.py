"""Check that every internal link and asset in the rendered site resolves.

Scans ``_site/**/*.html`` for ``href``/``src`` attributes, resolves relative
URLs and site-absolute URLs under the deployment prefix (``/AutoDelphiRF/``),
and fails if a target file or ``#fragment`` is missing. External URLs are not
fetched here; the GitHub workflow checks them separately and non-blockingly.

Usage: python website/scripts/check_links.py website/_site [--prefix /AutoDelphiRF/]
"""
from __future__ import annotations

import argparse
from html.parser import HTMLParser
from pathlib import Path
import sys
from urllib.parse import unquote, urlparse

SKIP_SCHEMES = {"http", "https", "mailto", "tel", "javascript", "data"}


class Collector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links: list[str] = []
        self.ids: set[str] = set()

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        for key in ("id", "name"):
            if attributes.get(key):
                self.ids.add(attributes[key])
        for key in ("href", "src"):
            value = attributes.get(key)
            if value and tag not in ("base",):
                # Quarto's search index and some scripts carry template hrefs.
                if tag == "link" and attributes.get("rel") in ("preconnect", "dns-prefetch"):
                    continue
                self.links.append(value)


def parse(path: Path) -> Collector:
    collector = Collector()
    collector.feed(path.read_text(encoding="utf-8", errors="replace"))
    return collector


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("site", type=Path)
    parser.add_argument("--prefix", default="/AutoDelphiRF/")
    arguments = parser.parse_args()
    site = arguments.site.resolve()
    pages = sorted(site.rglob("*.html"))
    parsed = {page: parse(page) for page in pages}
    failures = []
    checked = 0
    for page, collector in parsed.items():
        for link in collector.links:
            url = urlparse(link)
            if url.scheme in SKIP_SCHEMES or link.startswith("//"):
                continue
            if url.scheme:
                continue
            path_part = unquote(url.path)
            if not path_part:
                target = page
            elif path_part.startswith("/"):
                if not path_part.startswith(arguments.prefix):
                    failures.append((page, link, "absolute path outside the site prefix"))
                    continue
                target = site / path_part[len(arguments.prefix):]
            else:
                target = (page.parent / path_part).resolve()
            if target.is_dir():
                target = target / "index.html"
            checked += 1
            if not target.exists():
                failures.append((page, link, "missing file"))
                continue
            if url.fragment and target.suffix == ".html":
                ids = parsed[target].ids if target in parsed else parse(target).ids
                if url.fragment not in ids:
                    failures.append((page, link, f"missing anchor #{url.fragment}"))
    for page, link, reason in failures:
        print(f"{page.relative_to(site)}: {link} ({reason})")
    print(f"Checked {checked} internal links in {len(pages)} pages; {len(failures)} broken.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
