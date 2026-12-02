"""The local editor: serve a report site with editing on, save text blocks, publish.

The page finds ``api/status`` here (and not on the live site), so it shows its editing bar: every text block
becomes editable, Save (or Ctrl+S) writes ``<site>/content/<id>.html`` and logs the change in
``<site>/.edits/log.jsonl``, and Publish saves, builds and rsyncs the site to its publish target. Only text
blocks named in report.json can be written, and the server listens on 127.0.0.1 only.

Publishing runs rsync over an ssh host alias with an open ControlMaster (on Windows, inside WSL). With
``"afs_token": true`` (the default) it first checks that the host still has an AFS token: a master can outlive
its Kerberos/AFS login (24 h), and writes to public_html then fail with "Permission denied" although ssh is up.
"""

from __future__ import annotations

import functools
import http.server
import json
import re
import shlex
import subprocess
import sys
import threading
import webbrowser
from datetime import datetime
from pathlib import Path

from .build import Site, build, load_site, text_ids

ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,80}$")
LOCK = threading.Lock()


def log_edit(root: Path, block: str, before: str, after: str) -> None:
    """Every save that changes a block, appended to <site>/.edits/log.jsonl (time, block, before, after): the
    history between commits. Local only: rsync skips dot paths, and .edits/ belongs in .gitignore."""
    folder = root / ".edits"
    folder.mkdir(exist_ok=True)
    entry = {"time": datetime.now().isoformat(timespec="seconds"), "block": block, "before": before, "after": after}
    with LOCK, (folder / "log.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def save_block(site: Site, block: str, html: str) -> Path:
    """Write one text block, logging the change. Raises ValueError for a block report.json does not name."""
    report = load_site(site.root).report  # re-read: report.json may have changed while serving
    if not ID.match(block) or block not in text_ids(report) or not isinstance(html, str):
        raise ValueError(f"unknown block {block!r}")
    target = site.root / "content" / f"{block}.html"
    target.parent.mkdir(exist_ok=True)
    before = target.read_text(encoding="utf-8") if target.exists() else ""
    after = html.strip() + "\n" if html.strip() else ""
    target.write_text(after, encoding="utf-8", newline="\n")
    if after != before:
        log_edit(site.root, block, before, after)
    return target


def _posix(path: Path) -> str:
    """The path as the shell that runs rsync sees it (WSL on Windows)."""
    path = path.resolve()
    if sys.platform != "win32":
        return path.as_posix()
    drive, rest = path.drive, path.as_posix().split(":", 1)[1]
    return f"/mnt/{drive[0].lower()}{rest}"


def publish(site: Site | Path | str, text: list[str] | None = None) -> tuple[bool, str]:
    """Build and rsync the site to its publish target. ``text`` given: everything but content/, plus only the
    named text blocks, for publishing page or data changes without putting the author's unpublished text live.
    Data files of "local" pages are never uploaded. Returns (ok, log)."""
    site = load_site(site.root if isinstance(site, Site) else site)
    target = site.publish
    if target is None:
        return False, f"== FAILED: {site.root} has no site.publish in report.json: it is local only"
    host, remote_dir, live = target["host"], target["dir"].rstrip("/"), target["live"]
    with LOCK:
        lines = ["== build"] + build(site)
        local_root = _posix(site.root)
        remote = f"{host}:{remote_dir}/"
        keep_local = "".join(f" --exclude {shlex.quote('/' + path)}" for path in site.local_data())
        if site.local_data():
            lines.append("local only: " + ", ".join(site.local_data()))
        base = f"rsync -rt --delete --itemize-changes --chmod=Da+rx,Fa+r --exclude '.*'{keep_local}"
        if text is None:
            sync = f"{base} {shlex.quote(local_root + '/')} {remote}"
        else:
            sync = f"{base} --exclude 'content/' {shlex.quote(local_root + '/')} {remote}"
            if text:
                for block in text:
                    if not ID.match(block):
                        return False, f"== FAILED: not a text block id: {block!r}"
                files = " ".join(shlex.quote(f"{local_root}/content/{block}.html") for block in text)
                sync += (f" && ssh {host} 'mkdir -p {remote_dir}/content' && "
                         f"rsync -t --itemize-changes --chmod=Fa+r {files} {remote}content/")
        checks = f"ssh -O check {host} 2>&1 || exit 10; "
        if target.get("afs_token", True):
            checks += f"ssh {host} 'tokens | grep -q \"tokens for\"' || exit 11; "
        script = f"{checks}ssh {host} 'mkdir -p {remote_dir}' && {sync}"
        command = ["wsl.exe", "-e", "bash", "-lc", script] if sys.platform == "win32" else ["bash", "-lc", script]
        result = subprocess.run(command, capture_output=True, text=True)
        lines += ["== rsync to " + remote, result.stdout.strip(), result.stderr.strip()]
        ok = result.returncode == 0
        shell = "in WSL, " if sys.platform == "win32" else ""
        why = {10: f"the {host} connection is not open: {shell}ssh -fN {host}",
               11: f"the {host} login has expired (no AFS token; tickets last 24 h): {shell}"
                   f"ssh -O exit {host}; ssh -fN {host} to log in again"}.get(result.returncode,
                                                                              "see the rsync output above")
        lines.append(f"== {'published to ' + live if ok else 'FAILED: ' + why}")
        return ok, "\n".join(line for line in lines if line)


class Handler(http.server.SimpleHTTPRequestHandler):
    site: Site

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, format, *args):
        # args[0] is the request line for an access log, but an HTTPStatus for send_error (a 404, say).
        if args and "/api/" in str(args[0]):
            super().log_message(format, *args)

    def reply(self, code: int, body: dict) -> None:
        data = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.split("?")[0] == "/api/status":
            target = load_site(self.site.root).publish
            return self.reply(200, {"editable": True, "publish": target is not None,
                                    "live": target["live"] if target else None})
        return super().do_GET()

    def do_POST(self):
        path = self.path.split("?")[0]
        if path == "/api/save":
            length = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except ValueError:
                return self.reply(400, {"error": "bad json"})
            try:
                target = save_block(self.site, str(body.get("id", "")), body.get("html", ""))
            except ValueError as err:
                return self.reply(400, {"error": str(err)})
            print(f"saved {target.name}", flush=True)
            return self.reply(200, {"ok": True})
        if path == "/api/publish":
            ok, log = publish(self.site)
            print(log, flush=True)
            return self.reply(200 if ok else 500, {"ok": ok, "log": log})
        return self.reply(404, {"error": "no such endpoint"})


def serve(root: Path | str, port: int | None = None, open_browser: bool = True) -> None:
    site = load_site(root)
    print("\n".join(build(site)), flush=True)
    handler = functools.partial(type("SiteHandler", (Handler,), {"site": site}), directory=str(site.root))
    port = port or site.port
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    url = f"http://127.0.0.1:{port}/"
    live = site.publish["live"] if site.publish else "none, local only"
    print(f"editing {site.root} at {url}  (live: {live})  Ctrl+C to stop", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
