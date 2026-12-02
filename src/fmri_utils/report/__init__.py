"""fmri-report: editable results-report websites (text blocks, figures from JSON data, a local editor, publishing).

A report site is a folder::

    <site>/report.json       pages, blocks and site settings (below)
    <site>/content/<id>.html one file per editable text block (the author's text; never generated)
    <site>/data/*.json       figure data, written by the project's own export scripts
    <site>/references.json   optional: citations, {"references": [{id, cite, authors, year, title, venue, ...}]}
    <site>/figures.js        optional: the project's own figure kinds, page controls and start-up data
    <site>/site.css          optional: the project's colours (e.g. --s-<group> for dot-ci groups)
    <site>/index.html        the page, copied here from fmri_utils by ``fmri-report build`` (do not edit the copy)
    <site>/build.json        written by the build: content hashes of data/scripts/styles, the build time
    <site>/.edits/           local only: the editor's save log and the edit review

report.json::

    {"title": <text id>, "kicker": <text id>, "items": "reports", "list_title": "Reports",
     "scripts": ["figures.js"], "styles": ["site.css"],
     "directory": [{"title", "url", "note"}],
     "site": {"port": 8770, "links_root": "https://.../~user/",
              "publish": {"host": "srv", "dir": "public_html/x", "live": "https://.../~user/x/"},
              "review_tag": "report-review-base"},
     "pages": [{"id", "title": <text id>, "date", "group", "toc": true, "nav": false, "local": true,
                "data": [paths kept off the server when the page is local], "controls": <name>,
                "switch": {"key", "label", "options": [{"id", "label", "tip"}], "aliases": {old page id: option}},
                "blocks": [{"type": "text", "id", "by": {option id: text id}},
                           {"type": "figure", "kind", "data", "title": <text id>, "caption": <text id>},
                           {"type": "directory", "intro": <text id>}, {"type": "references", "heading"}]}]}

A site without "publish" is local only: the server refuses to publish it. Pages with "local": true show only
on the local copy, and their "data" files are never uploaded.

Usage::

    fmri-report serve <site> [--port N] [--no-browser]       # local editor (Save, Publish)
    fmri-report publish <site> [--only-text a,b]               # build and rsync to the publish target
    fmri-report build <site>                                   # copy the page in, stamp build.json
    fmri-report review <site> [--since REF | --mark]           # word diff of the text since a git tag
"""

from .build import build, load_site, text_ids  # noqa: F401
