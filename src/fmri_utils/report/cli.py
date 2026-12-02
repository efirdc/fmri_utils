"""fmri-report: serve, publish, build and review editable report websites.

    fmri-report serve SITE [--port N] [--no-browser]      # local editor: http://127.0.0.1:<site.port>/
    fmri-report publish SITE [--only-text a,b]             # build, then rsync to site.publish
    fmri-report build SITE                                 # copy the page in, stamp build.json
    fmri-report review SITE [--since REF] [--no-browser]   # word diff of the text since the review tag
    fmri-report review SITE --mark                         # after a review: move the tag to HEAD

SITE is a folder with a report.json (see ``fmri_utils.report``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import review as review_mod
from . import server
from .build import build


def main(argv=None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # the Windows console defaults to cp1252
    parser = argparse.ArgumentParser(prog="fmri-report", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("serve", help="serve a site locally with editing on")
    p.add_argument("site", type=Path)
    p.add_argument("--port", type=int, default=None, help="default: report.json site.port")
    p.add_argument("--no-browser", action="store_true")
    p = sub.add_parser("publish", help="build and rsync a site to its publish target")
    p.add_argument("site", type=Path)
    p.add_argument("--only-text", default=None,
                   help="leave the live text as it is except these block ids (comma-separated; '' for none)")
    p = sub.add_parser("build", help="copy the page into a site and stamp build.json")
    p.add_argument("site", type=Path)
    p = sub.add_parser("review", help="word diff of a site's text since a git ref")
    p.add_argument("site", type=Path)
    p.add_argument("--since", default=None, help="git ref to compare with (default: the site's review tag)")
    p.add_argument("--mark", action="store_true", help="move the review tag to HEAD and exit")
    p.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "serve":
        server.serve(args.site, args.port, not args.no_browser)
    elif args.command == "publish":
        text = None if args.only_text is None else [t for t in args.only_text.split(",") if t]
        ok, log = server.publish(args.site, text)
        print(log)
        sys.exit(0 if ok else 1)
    elif args.command == "build":
        print("\n".join(build(args.site)))
    elif args.mark:
        print(review_mod.mark(args.site))
    else:
        review_mod.review(args.site, args.since, not args.no_browser)


if __name__ == "__main__":
    main()
