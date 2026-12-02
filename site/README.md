# Project page

Zero-build static page (`home/index.html`) with a build step that fills in the numbers.

* `scripts/gen_data.py` reads `results/main_table.json` (from `scripts/make_results.py`), `CITATION.cff` and `site.json`,
  and writes `dist/index.html`. Every number, the full table and the BibTeX entry are produced there; nothing is typed
  by hand. An unknown `{{token}}` fails the build.
* `scripts/check_site.py` checks that every local link and anchor resolves inside `dist/`, that no link is root-absolute
  (the page is served under `/REPO/`), and that no token is left.
* `build.sh` runs both. Preview: `python3 -m http.server -d site/dist 8000`.

`site.json` holds the repository and site URLs (`FlopWise/memwin`, `flopwise.github.io/memwin`). The site is served from the `pages.yml` workflow once the repository is public.

Not yet done: an Open Graph image (`home/brand/og.png`, 1200×630), a favicon, the method figure as a rendered image,
and a browser check at 375 px width.
