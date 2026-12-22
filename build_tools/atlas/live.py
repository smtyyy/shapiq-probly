"""One loopback-only preview per checkout, with independent Atlas and Sphinx builds."""

from __future__ import annotations

import asyncio
import errno
import logging
import signal
import subprocess
import sys
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from aiohttp import web
from filelock import FileLock, Timeout
from watchfiles import awatch

from . import sphinx_preview
from .sources import EXCLUDED, FOLDERS, head

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

_LOGGER = logging.getLogger(__name__)
_ADDRESS = "127.0.0.1"
_NO_CACHE = {"Cache-Control": "no-store"}
_RELOAD = """<script>
(() => {
  const notice = document.createElement('aside');
  notice.setAttribute('role', 'status');
  notice.style.cssText = 'position:fixed;inset:auto 1rem 1rem auto;max-width:min(28rem,80vw);'
    + 'z-index:2147483647;padding:.7rem 1rem;background:#182636;color:white;'
    + 'border-radius:.5rem;font:15px/1.5 system-ui;overflow-wrap:anywhere;pointer-events:none';
  notice.hidden = true;
  document.body.append(notice);
  async function check() {
    try {
      const response = await fetch('/__preview', {cache: 'no-store'});
      const state = await response.json();
      if (state.site !== 'SITE') {
        notice.hidden = false;
        notice.textContent = 'This address now belongs to another preview. Check the terminal.';
        return;
      }
      if (state.revision !== 'REVISION') {
        window.dispatchEvent(new Event('atlas:reload'));
        location.reload();
        return;
      }
      notice.hidden = !state.message;
      notice.textContent = state.message;
    } catch {
      notice.hidden = false;
      notice.textContent = 'Preview offline. This page may be outdated.';
    }
    setTimeout(check, 1000);
  }
  check();
})();
</script>"""


@dataclass
class _Preview:
    name: str
    folder: Path
    build: Callable[[], Awaitable[Path]]
    pending: asyncio.Event = field(default_factory=asyncio.Event)
    revision: str = field(default_factory=lambda: uuid.uuid4().hex)
    modified: int | None = None
    message: str = "Preparing preview…"

    async def update(self) -> None:
        """Coalesce saves during a build into one subsequent update."""
        self.pending.set()
        while True:
            await self.pending.wait()
            self.pending.clear()
            self.message = f"Updating {self.name}…"
            sys.stdout.write(f"{self.message}\n")
            sys.stdout.flush()
            try:
                page = await self.build()
                modified = page.stat().st_mtime_ns
            except Exception as exc:
                self.message = f"{self.name} update failed. Page may be outdated. {exc}"
                _LOGGER.exception("%s", self.message)
            else:
                # An incremental build can change a subpage without touching index.html.
                if self.name != "Atlas" or self.modified != modified:
                    self.revision = uuid.uuid4().hex
                    self.modified = modified
                self.message = ""
                sys.stdout.write(f"{self.name} ready.\n")
                sys.stdout.flush()

    async def respond(self, request: web.Request) -> web.StreamResponse:
        """Serve the selected published site without listing files or following symlinks."""
        if request.host.partition(":")[0] not in {_ADDRESS, "localhost"}:
            raise web.HTTPForbidden
        site = uuid.uuid5(uuid.NAMESPACE_URL, self.folder.as_uri()).hex
        if request.path == "/__preview":
            return web.json_response(
                {"site": site, "revision": self.revision, "message": self.message},
                headers=_NO_CACHE,
            )
        path = request.path.lstrip("/") or "index.html"
        file = self.folder / path
        if (
            (self.name == "Atlas" and path != "index.html")
            or any(part.startswith(".") for part in Path(path).parts)
            or file.resolve() != file
            or not file.is_relative_to(self.folder)
        ):
            raise web.HTTPNotFound
        if file.is_file():
            if file.suffix != ".html":
                return web.FileResponse(file, headers=_NO_CACHE)
            content = file.read_text(encoding="utf-8")
            if self.name == "Atlas":
                content = content.replace(
                    "default-src 'none';", "default-src 'none'; connect-src 'self';", 1
                )
        elif self.message and file.suffix == ".html":
            content = (
                f"<!doctype html><title>{self.name}</title><body>Preparing {self.name}…</body>"
            )
        else:
            raise web.HTTPNotFound
        html, _, end = content.rpartition("</body>")
        script = _RELOAD.replace("REVISION", self.revision).replace("SITE", site)
        html = html + script + "</body>" + end if html else content + script
        return web.Response(text=html, content_type="text/html", headers=_NO_CACHE)


@asynccontextmanager
async def _listen(preview: _Preview, port: int) -> AsyncIterator[str]:
    app = web.Application()
    app.router.add_get("/{path:.*}", preview.respond)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    try:
        site = web.TCPSite(runner, _ADDRESS, port)
        try:
            await site.start()
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            site = web.TCPSite(runner, _ADDRESS, 0)
            await site.start()
        yield f"http://{_ADDRESS}:{site.port}/"
    finally:
        await runner.cleanup()


def _metadata(root: Path) -> tuple[str | None, dict[Path, int]]:
    """Also catch branch switches and changes to individual files in the worktree root."""
    names = ("pyproject.toml", "uv.lock", "LICENSE", ".gitignore")
    try:
        commit = head(root)
    except subprocess.CalledProcessError:
        # HEAD may briefly not resolve during a checkout. Retry on the next tick.
        commit = None
    stamps = {}
    for name in names:
        try:
            stamps[Path(name)] = (root / name).stat().st_mtime_ns
        except FileNotFoundError:
            continue
    return commit, stamps


def _watched(path: Path) -> bool:
    if path.parts[:2] == ("build_tools", "atlas"):
        return path.suffix in {".py", ".toml", ".html", ".js", ".css", ".txt"}
    if path.parts[:2] == ("docs", "source") and not sphinx_preview.source_file(path):
        return "compute" in path.parts and path.suffix in {".py", ".md", ".toml"}
    excluded = path.parts[0] != "src" and EXCLUDED.intersection(path.parts)
    return not excluded and not any(part.startswith(".") for part in path.parts)


async def _watch(root: Path, atlas: _Preview, docs: _Preview) -> None:
    folders = [root / name for name in (*FOLDERS, "build_tools/atlas") if (root / name).is_dir()]
    previous = await asyncio.to_thread(_metadata, root)
    async for events in awatch(
        *folders, step=250, debounce=1000, yield_on_timeout=True, rust_timeout=1500
    ):
        current = await asyncio.to_thread(_metadata, root)
        changed = {Path(path).relative_to(root) for _, path in events}
        changed.update(path for path, _ in current[1].items() ^ previous[1].items())
        if current != previous or any(map(_watched, changed)):
            atlas.pending.set()
        if any(map(sphinx_preview.source_file, changed)):
            docs.pending.set()
        previous = current


async def _run(root: Path, address_file: Path) -> None:
    from .snapshot import build_html, output_dir

    atlas = _Preview("Atlas", output_dir(root), lambda: asyncio.to_thread(build_html, root))
    docs = _Preview("Documentation", root / "docs/build/html", lambda: sphinx_preview.build(root))
    async with _listen(atlas, 8767) as atlas_url, _listen(docs, 8765) as docs_url:
        links = f"Atlas: {atlas_url}\nDocumentation: {docs_url}\n"
        await asyncio.to_thread(address_file.write_text, links, encoding="utf-8")
        sys.stdout.write(links)
        sys.stdout.flush()
        async with asyncio.TaskGroup() as group:
            group.create_task(_watch(root, atlas, docs))
            group.create_task(atlas.update())
            group.create_task(docs.update())


def serve(root: Path) -> None:
    """Start or reuse this checkout's live preview until stopped by the terminal or editor.

    Args:
        root: Trusted checkout whose documentation examples may run and download resources.
    """
    folder = root.resolve() / ".local-checks/atlas"
    folder.mkdir(parents=True, exist_ok=True)
    links = folder / "live.txt"
    lock = FileLock(folder / "live.lock")
    try:
        lock.acquire(blocking=False)
    except Timeout:
        if links.exists():
            sys.stdout.write(links.read_text(encoding="utf-8"))
        else:
            sys.stdout.write("Preview is starting in another window of this checkout.\n")
        return
    try:
        previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            asyncio.run(_run(root.resolve(), links))
        except KeyboardInterrupt:
            sys.stdout.write("Preview stopped.\n")
        finally:
            signal.signal(signal.SIGTERM, previous)
            links.unlink(missing_ok=True)
    finally:
        lock.release()
