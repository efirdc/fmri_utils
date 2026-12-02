"""Show the report text changed since the last review, word by word.

Compares every text block (``<site>/content/<id>.html``, in page order) at a git ref (default: the site's
review tag, "report-review-base") with the working tree, so saved but uncommitted edits count. Writes
``<site>/.edits/review.html``: each changed block with removed words struck through in red and added words
underlined in green, and a note when only the formatting changed. ``mark`` moves the tag to HEAD after a
review (commit the edits first).
"""

from __future__ import annotations

import difflib
import html
import re
import subprocess
import webbrowser
from datetime import datetime
from pathlib import Path

from .build import Site, load_site, text_ids

BREAK = re.compile(r"</(p|li|h[1-6]|tr)>|<br\s*/?>", re.I)


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8", check=check)


def repo_of(root: Path) -> Path:
    result = _git(root, "rev-parse", "--show-toplevel", check=False)
    if result.returncode:
        raise SystemExit(f"the review compares with git history, and {root} is not in a git repository")
    return Path(result.stdout.strip())


def words(markup: str) -> list[str]:
    """The visible text as words, with a paragraph mark at each block boundary."""
    text = BREAK.sub(" ¶ ", markup)
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    return text.split()


def diff_html(old: str, new: str) -> tuple[str, int, int]:
    a, b = words(old), words(new)
    out, added, removed = [], 0, 0
    show = lambda ws: " ".join(html.escape(w) for w in ws).replace("¶", "<br><br>")  # noqa: E731
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            out.append(show(a[i1:i2]))
            continue
        if i2 > i1:
            out.append(f"<del>{show(a[i1:i2])}</del>")
            removed += sum(w != "¶" for w in a[i1:i2])
        if j2 > j1:
            out.append(f"<ins>{show(b[j1:j2])}</ins>")
            added += sum(w != "¶" for w in b[j1:j2])
    return " ".join(out).replace("<br><br> ", "<br><br>"), added, removed


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Report edits</title><style>
:root {{ --bg:#f6f5f1; --surface:#fff; --ink:#1d1d1b; --muted:#77766f; --line:#e2e0da; --del:#b3261e; --delbg:#fbe9e7; --ins:#1e6b34; --insbg:#e6f4ea; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#141517; --surface:#1c1e21; --ink:#ebeae6; --muted:#93928b; --line:#2f3238; --del:#f2b8b5; --delbg:#3b1f1d; --ins:#a8dab5; --insbg:#1c3324; }} }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:16px/1.6 -apple-system, "Segoe UI", Roboto, Arial, sans-serif; }}
main {{ max-width:860px; margin:0 auto; padding:24px 16px 60px; }}
h1 {{ font-size:24px; margin:0 0 4px; }} .meta {{ color:var(--muted); font-size:14px; margin:0 0 20px; }}
section {{ background:var(--surface); border:1px solid var(--line); border-radius:8px; padding:14px 18px; margin:0 0 14px; }}
h2 {{ font-size:15px; margin:0 0 8px; font-family:ui-monospace, Consolas, monospace; }} h2 span {{ color:var(--muted); font-weight:400; }}
del {{ color:var(--del); background:var(--delbg); }} ins {{ color:var(--ins); background:var(--insbg); text-decoration:underline; }}
</style></head><body><main><h1>Report edits</h1><p class="meta">{meta}</p>{sections}</main></body></html>
"""


def mark(root: Path | str) -> str:
    site = load_site(root)
    repo = repo_of(site.root)
    _git(repo, "tag", "-f", site.review_tag, "HEAD")
    return f"{site.review_tag} now at {_git(repo, 'rev-parse', '--short', 'HEAD').stdout.strip()}"


def review(root: Path | str, since: str | None = None, open_browser: bool = True) -> Path:
    """Write <site>/.edits/review.html and print a line per changed block. Returns the page's path."""
    site: Site = load_site(root)
    repo = repo_of(site.root)
    since = since or site.review_tag
    if _git(repo, "rev-parse", "--verify", "--quiet", since, check=False).returncode:
        raise SystemExit(f"no such ref: {since} (create the baseline with: fmri-report review {root} --mark)")
    content = site.root / "content"

    def at(block: str) -> str:
        path = (content / f"{block}.html").relative_to(repo).as_posix()
        result = _git(repo, "show", f"{since}:{path}", check=False)
        return result.stdout if result.returncode == 0 else ""

    def now(block: str) -> str:
        path = content / f"{block}.html"
        return path.read_text(encoding="utf-8") if path.exists() else ""

    sections, total_added, total_removed = [], 0, 0
    for block in dict.fromkeys(text_ids(site.report)):
        old, new = at(block), now(block)
        if old.strip() == new.strip():
            continue
        body, added, removed = diff_html(old, new)
        total_added += added
        total_removed += removed
        what = f"+{added} / −{removed} words" if added or removed else "formatting or markup only"
        sections.append(f"<section><h2>{block} <span>{what}</span></h2><div>{body}</div></section>")
        print(f"{block:32s} {what}")
    base = _git(repo, "log", "-1", "--format=%h %ad", "--date=format:%Y-%m-%d %H:%M", since).stdout.strip()
    meta = (f"{len(sections)} block{'s' if len(sections) != 1 else ''} changed since {html.escape(since)} "
            f"({html.escape(base)}): +{total_added} / −{total_removed} words. "
            f"Made {datetime.now():%Y-%m-%d %H:%M}.")
    out = site.root / ".edits" / "review.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(PAGE.format(meta=meta, sections="\n".join(sections) or "<p>No text has changed.</p>"),
                   encoding="utf-8", newline="\n")
    print(re.sub(r"<[^>]+>", "", meta))
    print(f"wrote {out}")
    if open_browser:
        webbrowser.open(out.as_uri())
    return out
