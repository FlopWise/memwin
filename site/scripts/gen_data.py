#!/usr/bin/env python3
"""Fill the page from the repository's data. Standard library only.

Inputs : results/main_table.json (written by scripts/make_results.py), CITATION.cff, site/site.json (links).
Output : site/dist/index.html, with every {{token}} replaced. The table is written as HTML, so the page reads without JS.

Every number on the page comes from the first input; nothing is typed by hand. The build fails on an unknown token.
"""
import json
import re
import subprocess
import sys
from html import escape
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
ROOT = SITE.parent
DIST = SITE / "dist"
OFFICIAL = {"Anchor clip (official)", "Chunk-and-chain (official)"}   # the two official long-video modes
MODEL_NAME = {"UQ": "UniQuery4R", "OD": "OpenD4RT", "4RC": "4RC", "P4D": "Point4D"}
MISSING = {"oom": "OOM", "not_run_memory": "n/r", "not_run": "&mdash;", "not_exported": "&mdash;"}


def load_citation(path: Path) -> dict:
    """Reader for the flat fields of CITATION.cff that the page uses (no YAML dependency)."""
    text = path.read_text(encoding="utf-8")

    def field(key: str) -> str:
        m = re.search(rf"^{key}:\s*(.+?)\s*$", text, re.M)
        return m.group(1).strip("'\"") if m else ""

    authors = []
    for block in re.findall(r"^  - family-names:.*\n(?:    .*\n)*", text, re.M):
        fam = re.search(r"family-names:\s*(.+)", block).group(1).strip("'\"")
        giv = re.search(r"given-names:\s*(.+)", block).group(1).strip("'\"")
        authors.append((giv, fam))
    return {"title": field("title"), "year": field("year"), "version": field("version"), "authors": authors}


def bibtex(c: dict) -> str:
    key = re.sub(r"\W", "", (c["authors"][0][1] if c["authors"] else "anon") + c["year"]) + "memwin"
    names = " and ".join(f"{g} {f}" for g, f in c["authors"])
    return (f"@article{{{key},\n  title  = {{{c['title']}}},\n  author = {{{names}}},\n"
            f"  year   = {{{c['year']}}},\n  note   = {{Manuscript}}\n}}")


def table_html(d: dict) -> str:
    """Full table. Bold: the better of the two official modes and MemWin on each set (the paper's convention)."""
    sets = d["sets"]
    pair = {(p["model"], p["set"]): p for p in d["pairs"]}
    head = "".join(f'<th scope="col">{escape(s["label"])}</th>' for s in sets)
    body = []
    for row in d["rows"]:
        cls = ' class="mw"' if row["memwin"] else ""
        cells = []
        for s in sets:
            v = row["apd"].get(s["key"])
            p = pair.get((row["model"], s["label"]))
            wins = bool(p) and ((row["memwin"] and p["gain"] > 0) or (row["strategy"] in OFFICIAL and p["gain"] <= 0))
            if v is None:
                cells.append(f"<td>{MISSING.get(row['status'].get(s['key']), '&mdash;')}</td>")
            else:
                txt = f"{v:.3f}"
                cells.append(f"<td><strong>{txt}</strong></td>" if wins else f"<td>{txt}</td>")
        mark = "&#10003;" if row["online"] else "&mdash;"
        body.append(f'<tr{cls}><th scope="row">{escape(row["model"])}</th><td>{escape(row["strategy"])}</td>'
                    f'<td>{mark}</td>{"".join(cells)}</tr>')
    return ('<div class="tablewrap" role="region" aria-label="Full results table" tabindex="0"><table>'
            '<thead><tr><th scope="col">Model</th><th scope="col">Inference strategy</th>'
            f'<th scope="col">Online</th>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def tokens(d: dict, c: dict, site: dict) -> dict:
    s = d["pair_summary"]
    top = max(d["pairs"], key=lambda p: p["gain"])
    low = min(d["pairs"], key=lambda p: p["gain"])
    t = {
        "pairs": str(s["pairs"]),
        "higher": str(s["memwin_higher"]),
        "lower": str(s["pairs"] - s["memwin_higher"]),
        "sets": str(len(d["sets"]) - 2),           # the two HOT3D sets are listed with the pairs, not in the 9 main sets
        "all_sets": str(len(d["sets"])),
        "rows": str(len(d["rows"])),
        "top_model": MODEL_NAME[top["model"]],
        "top_set": escape(top["set"]),
        "top_official": f"{top['official']:.3f}",
        "top_memwin": f"{top['memwin']:.3f}",
        "top_gain": f"{top['gain']:.2f}",
        "low_model": MODEL_NAME[low["model"]],
        "low_set": escape(low["set"]),
        "low_gain": f"{low['gain']:+.4f}".replace("-", "&minus;"),
        "title": escape(c["title"]),
        "year": escape(c["year"]),
        "authors": escape(", ".join(f"{g} {f}" for g, f in c["authors"])),
        "bibtex": escape(bibtex(c)),
        "table": table_html(d),
        "commit": git_commit(),
    }
    t.update({k: escape(str(v)) for k, v in site.items()})
    return t


def main() -> None:
    d = json.loads((ROOT / "results" / "main_table.json").read_text(encoding="utf-8"))
    c = load_citation(ROOT / "CITATION.cff")
    site = json.loads((SITE / "site.json").read_text(encoding="utf-8"))
    vals = tokens(d, c, site)
    src = (SITE / "home" / "index.html").read_text(encoding="utf-8")
    missing = sorted(set(re.findall(r"\{\{(\w+)\}\}", src)) - set(vals))
    if missing:
        sys.exit(f"unknown tokens in index.html: {missing}")
    out = re.sub(r"\{\{(\w+)\}\}", lambda m: vals[m.group(1)], src)   # values are escaped, or HTML by construction
    DIST.mkdir(parents=True, exist_ok=True)
    (DIST / "index.html").write_text(out, encoding="utf-8")
    print(f"wrote {DIST / 'index.html'} ({len(out)} chars)")


if __name__ == "__main__":
    main()
