# Report Websites

`fmri_utils.report` serves, edits, publishes and reviews results-report websites: pages of text blocks the
author writes in the browser, with figures drawn from JSON data files that the project's own scripts export.
Every site runs the same page (`src/fmri_utils/report/resources/report.html`), copied in as `index.html` by
the build. Edit the page there, never a site's copy.

```
fmri-report serve SITE [--port N] [--no-browser]      # local editor at http://127.0.0.1:<site.port>/
fmri-report publish SITE [--only-text a,b]             # build, then rsync to site.publish
fmri-report build SITE                                 # copy the page in, stamp build.json
fmri-report review SITE [--since REF] [--no-browser]   # word diff of the text since the review tag
fmri-report review SITE --mark                         # after a review: move the tag to HEAD
```

`python -m fmri_utils.report ...` works the same.

## A site

```
<site>/report.json       pages, blocks and site settings
<site>/content/<id>.html one file per editable text block (the author's text; never generated)
<site>/data/*.json       figure data
<site>/references.json   optional: citations {"references": [{id, cite, authors, year, title, venue, details, doi|url}]}
<site>/figures.js        optional: the project's own figure kinds, page controls and start-up data
<site>/site.css          optional: the project's colours (e.g. --s-<group> for dot-ci rows)
<site>/index.html        copied in by the build
<site>/build.json        written by the build: content hashes (cache busting) and the build time
<site>/.edits/           local only (keep it in .gitignore): the save log and the edit review
```

`report.json`:

```json
{"title": "report-title", "kicker": "report-kicker", "items": "reports", "list_title": "Reports",
 "scripts": ["figures.js"], "styles": ["site.css"],
 "directory": [{"title": "Map viewer", "url": "../viewer/", "note": "..."}],
 "site": {"port": 8770, "links_root": "https://example.org/~me/",
          "publish": {"host": "srv", "dir": "public_html/results", "live": "https://example.org/~me/results/"},
          "review_tag": "report-review-base"},
 "pages": [
  {"id": "home", "title": "home-title", "blocks": [{"type": "text", "id": "intro"}, {"type": "directory", "intro": "directory-intro"}]},
  {"id": "results", "title": "results-title", "date": "2026-12-02", "group": "Reports", "toc": true,
   "switch": {"key": "prompt", "label": "Prompt", "options": [{"id": "a", "label": "Prompt A"}, {"id": "b", "label": "Prompt B"}],
              "aliases": {"old-page-id": "b"}},
   "controls": "ratings",
   "blocks": [{"type": "text", "id": "results-methods", "by": {"b": "results-methods-b"}},
              {"type": "figure", "kind": "dot-ci", "data": "data/x.json", "title": "x-title", "caption": "x-caption"},
              {"type": "references"}]},
  {"id": "wip", "title": "wip-title", "local": true, "data": ["data/wip.json"], "blocks": [...]}]}
```

- **site.publish**: rsync over an ssh host alias with an open ControlMaster (inside WSL on Windows). Without it
  the site is local only and publishing is refused. `"afs_token": false` skips the AFS-token check (on by
  default: a master can outlive its 24 h Kerberos/AFS login, and writes then fail with "Permission denied").
- **site.links_root**: where `../x/` links point in the local copy (default: the folder above `publish.live`).
- **--only-text a,b**: publishes the page and data, but of the text only these blocks, so the author's
  unpublished edits stay off the live site.
- **"local": true**: the page shows on the local copy only, and its `data` files are never uploaded.
- **"toc": true**: a numbered contents sidebar from the text's h2, h3 and h4 headings (1, 1.1, 1.1.1).
- **"switch"**: one choice for the whole page, kept in the URL (`#/page?prompt=b`). A text block with `"by"`
  shows the chosen option's text; figures read the option with `Report.switchOption()`.

Generic figure kinds: `dot-ci`, `heatmap`, `matrix`, `scatter`, `table` and `switch` (controls that pick one of
several views of the other kinds). Their data formats are described next to each kind in `report.html`.

## The editor

`fmri-report serve` shows an editing bar on the local copy: every text block is editable, with headings
(Section, Sub, Sub-sub), lists, links and citations. Save (Ctrl+S) writes `content/<id>.html` and logs the change
in `.edits/log.jsonl`. Unsaved edits are also kept in the browser as you type: after a reload, a crash or a
closed tab, the editor offers them back (Restore / Discard). Publish saves, builds and uploads.

`fmri-report review` writes `.edits/review.html`: every block changed since the review tag, with removed words
struck through and added words underlined, counting saved but uncommitted edits.

## figures.js

A site's scripts run after `report.json` loads and before the first page renders:

```js
Report.onStart(function (state) {                 // start-up work; may return a promise
  return Report.loadData("data/ratings.json").then(function (d) { state.ratings = d; });
});
Report.controls("ratings", function (page, bar) {  // controls above pages with "controls": "ratings"
  return Report.util.el("div", { class: "ctl", text: "..." });
});
Report.figure("p-curve", function (body, width, o) { // o: {data, big, block, tools, state, redraw}
  var u = Report.util, s = u.frame(width, 200);
  // ... u.svg(...), u.linear(...), u.hover(...)
  body.appendChild(s);
}, { table: function (data) { return { columns: [...], rows: [...] }; } });  // optional Table view
```

Also: `Report.page()`, `Report.switchOption()`, `Report.query()`, `Report.setQuery({key: value})`,
`Report.render(keepScroll)`, `Report.redraw()`, `Report.loadData(path)`, `Report.dataUrl(path)`,
`Report.siteHref(url)`, `Report.state`, and `Report.util`: `el, svg, frame, linear, logScale, niceStep, domainOf,
tickLabel, xAxis, yAxis, path, mixColor, parseColor, rampColor, groupColor, cssVar, hover, tipShow, tipHide, esc,
fmtVal, pct, fmtP, fmtInt, asTable`.
