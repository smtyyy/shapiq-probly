"""Validate the static Sphinx site under its GitHub Pages project path before upload."""

from __future__ import annotations

import os
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

ROOT = Path("docs/build/html")
REPOSITORY = os.environ["GITHUB_REPOSITORY"]
PREFIX = f"/{REPOSITORY.split('/')[1]}/"
BASE = f"https://smtyyy.github.io{PREFIX}"
COMMIT = f"https://github.com/{REPOSITORY}/commit/{os.environ['GITHUB_SHA']}"


class Page(HTMLParser):
    """Collect navigation targets, static resources and indexing directives."""

    def __init__(self) -> None:
        """Start a new document with no policy or navigation targets."""
        super().__init__()
        self.links: set[str] = set()
        self.noindex = False
        self.redirect = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Include resources with query strings and Sphinx's generated redirect pages."""
        fields = dict(attrs)
        if tag == "meta":
            directives = (fields.get("content") or "").lower().replace(",", " ").split()
            if fields.get("name") == "robots" and "noindex" in directives:
                self.noindex = True
            if fields.get("http-equiv") == "refresh":
                self.redirect = True
                _, _, location = (fields.get("content") or "").partition("url=")
                if location:
                    self.links.add(location)
        for key in ("href", "src"):
            link = fields.get(key)
            if link and not link.startswith(("#", "data:")):
                self.links.add(link)


def site_files() -> set[str]:
    """Check packaging constraints and return the paths available on Pages."""
    files: set[str] = set()
    required = {
        "index.html",
        "search.html",
        "searchindex.js",
        "objects.inv",
        "auto_examples/basics/plot_probly_uncertainty.html",
        "demos/probly/index.html",
        "_static/demos/probly/cat.webp",
        "_static/demos/probly/dog.webp",
        "_static/demos/probly/data.js",
    }
    size = 0
    for path in ROOT.rglob("*"):
        if path.is_symlink():
            sys.exit(f"Unexpected symlink: {path}")
        if path.name in {".git", ".env", ".doctrees", "CNAME"}:
            sys.exit(f"Unexpected publishing input: {path}")
        if path.is_file():
            files.add(path.relative_to(ROOT).as_posix())
            size += path.stat().st_size
    if missing := required - files:
        sys.exit(f"Missing files: {sorted(missing)}")
    if size > 1_000_000_000:
        sys.exit("Site exceeds the GitHub Pages size limit.")

    return files


def check_site() -> None:
    """Verify local links and identify every page as part of this fork build."""
    files = site_files()
    broken: dict[str, str] = {}
    for name in sorted(files):
        if not name.endswith(".html"):
            continue
        page = Page()
        page.feed((ROOT / name).read_text(encoding="utf-8"))
        page.close()
        if not page.noindex or (not page.redirect and COMMIT not in page.links):
            sys.exit(f"Missing noindex or fork revision in {name}")
        for link in page.links:
            target = urlsplit(urljoin(BASE + name, link))
            if target.scheme == "file":
                sys.exit(f"Local file link in {name}: {link}")
            if target.netloc != "smtyyy.github.io":
                continue
            path = unquote(target.path)
            if path.endswith("/"):
                path += "index.html"
            if not path.startswith(PREFIX) or path.removeprefix(PREFIX) not in files:
                broken.setdefault(path, name)
    if broken:
        sys.exit(f"Unresolved project links (target: referring page): {broken}")


if __name__ == "__main__":
    check_site()
