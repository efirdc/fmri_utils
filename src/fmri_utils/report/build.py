"""Load a report site and build it: copy the page in and stamp build.json."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from importlib import resources
from pathlib import Path


def page_source() -> bytes:
    """The shared page (resources/report.html), as copied into every site as index.html."""
    return resources.files("fmri_utils.report").joinpath("resources", "report.html").read_bytes()


@dataclass
class Site:
    root: Path
    report: dict
    config: dict = field(default_factory=dict)

    @property
    def publish(self) -> dict | None:
        """{"host", "dir", "live"}, or None for a local-only site."""
        target = self.config.get("publish")
        if not target:
            return None
        missing = [k for k in ("host", "dir", "live") if not target.get(k)]
        if missing:
            raise ValueError(f"{self.root / 'report.json'}: site.publish needs {', '.join(missing)}")
        return target

    @property
    def port(self) -> int:
        return int(self.config.get("port", 8770))

    @property
    def review_tag(self) -> str:
        return self.config.get("review_tag", "report-review-base")

    def local_data(self) -> list[str]:
        """Data files of pages marked "local": shown on the local copy only, never uploaded."""
        return [path for page in self.report["pages"] if page.get("local") for path in page.get("data", [])]


def load_site(root: Path | str) -> Site:
    root = Path(root).resolve()
    path = root / "report.json"
    if not path.exists():
        raise FileNotFoundError(f"not a report site (no report.json): {root}")
    report = json.loads(path.read_text(encoding="utf-8"))
    return Site(root, report, report.get("site", {}))


def text_ids(report: dict) -> list[str]:
    """Every editable block: the report's title and kicker, page titles, texts (one per switch option when the
    text follows the page switch), directory intros, figure titles and captions."""
    ids = [report["title"], report["kicker"]]
    for page in report["pages"]:
        ids.append(page["title"])
        for block in page["blocks"]:
            if block["type"] == "text":
                ids += [block["id"], *block.get("by", {}).values()]
            elif block["type"] == "directory" and block.get("intro"):
                ids.append(block["intro"])
            elif block["type"] == "figure":
                ids += [block[k] for k in ("title", "caption") if block.get(k)]
    return ids


def _stamp(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()[:10]


def build(site: Site | Path | str) -> list[str]:
    """Copy the shared page to <site>/index.html and write <site>/build.json: a short content hash for every
    file under data/ and every script and style report.json names (the page asks for <file>?v=<hash>, so a
    replaced file is never served stale from a browser cache), and the build time. Returns log lines."""
    site = site if isinstance(site, Site) else load_site(site)
    root, report = site.root, site.report
    (root / "content").mkdir(exist_ok=True)
    page = page_source()
    index = root / "index.html"
    if not index.exists() or index.read_bytes() != page:
        index.write_bytes(page)
    ids = text_ids(report)
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"text ids used twice: {duplicates}")
    stamps = {}
    data = root / "data"
    for path in sorted(data.rglob("*")) if data.exists() else []:
        if path.is_file():
            stamps[path.relative_to(root).as_posix()] = _stamp(path)
    for name in [*report.get("scripts", []), *report.get("styles", [])]:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"report.json names {name}, which is not in {root}")
        stamps[name] = _stamp(path)
    missing = [i for i in ids if not (root / "content" / f"{i}.html").exists()]
    info = {"data": stamps, "built": datetime.now().strftime("%Y-%m-%d %H:%M")}
    (root / "build.json").write_text(json.dumps(info, indent=1), encoding="utf-8", newline="\n")
    log = [f"{len(stamps)} data files, {len(ids)} text blocks"]
    if missing:
        log.append(f"empty text blocks: {', '.join(missing)}")
    return log
