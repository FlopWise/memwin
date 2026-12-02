#!/usr/bin/env bash
# Copy the static files into dist/, fill the page from the repository data, check it.
# Output: site/dist/ (static). Requires only python3; no network.
set -euo pipefail
cd "$(dirname "$0")"
rm -rf dist && mkdir dist
cp -R home/. dist/
find dist \( -name '*.md' -o -name '*.py' -o -name '.DS_Store' \) -delete
python3 scripts/gen_data.py      # writes dist/index.html from home/index.html (the template)
python3 scripts/check_site.py dist
