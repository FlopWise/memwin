#!/usr/bin/env python3
"""Fill the page from the repository's data. Standard library only.

Inputs : results/main_table.json (written by scripts/make_results.py), CITATION.cff (authors, affiliations),
         site/site.json (links, corresponding author).
Output : site/dist/index.html, with every {{token}} replaced. The table and the author block are written as HTML,
         so the page reads without JavaScript.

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
    """Reader for the fields of CITATION.cff that the page uses (no YAML dependency)."""
    text = path.read_text(encoding="utf-8")

    def field(key: str) -> str:
        m = re.search(rf"^{key}:\s*(.+?)\s*$", text, re.M)
        return m.group(1).strip("'\"") if m else ""

    authors = []
    for block in re.findall(r"^  - family-names:.*\n(?:    .*\n)*", text, re.M):
        def get(key: str) -> str:
            m = re.search(rf"{key}:\s*(.+)", block)
            return m.group(1).strip().strip("'\"") if m else ""
        authors.append({"given": get("given-names"), "family": get("family-names"),
                        "affiliation": get("affiliation")})
    return {"title": field("title"), "year": field("year"), "version": field("version"), "authors": authors}


def affiliation_index(authors: list) -> tuple:
    """Numbers affiliations in order of first appearance, as in the arXiv PDF."""
    order = []
    for a in authors:
        if a["affiliation"] not in order:
            order.append(a["affiliation"])
    return order, {aff: i + 1 for i, aff in enumerate(order)}


def is_corresponding(a: dict, site: dict) -> bool:
    return f"{a['given']} {a['family']}" == site.get("corresponding_author", "")


def author_line(c: dict, site: dict) -> str:
    """Names with affiliation numbers and the corresponding-author mark, in the arXiv order."""
    _, num = affiliation_index(c["authors"])
    parts = []
    for a in c["authors"]:
        sup = f"{num[a['affiliation']]}" + (",*" if is_corresponding(a, site) else "")
        parts.append(f"{escape(a['given'])} {escape(a['family'])}<sup>{sup}</sup>")
    return ", ".join(parts)


def affiliation_list(c: dict) -> str:
    order, _ = affiliation_index(c["authors"])
    items = "".join(f"<li><sup>{i}</sup> {escape(aff)}</li>" for i, aff in enumerate(order, start=1))
    return f'<ol class="affils" aria-label="Affiliations">{items}</ol>'


def correspondence(site: dict) -> str:
    name = escape(site.get("corresponding_author", ""))
    mail = escape(site.get("corresponding_email", ""))
    return f'<p class="corr"><sup>*</sup>Corresponding author: {name} &lt;{mail}&gt;</p>' if name else ""


def author_names(c: dict) -> str:
    return ", ".join(f"{a['given']} {a['family']}" for a in c["authors"])


def bibtex(c: dict) -> str:
    key = re.sub(r"\W", "", (c["authors"][0]["family"] if c["authors"] else "anon") + c["year"]) + "memwin"
    names = " and ".join(f"{a['given']} {a['family']}" for a in c["authors"])
    return (f"@article{{{key},\n  title  = {{{c['title']}}},\n  author = {{{names}}},\n"
            f"  year   = {{{c['year']}}},\n  note   = {{Manuscript}}\n}}")


def jsonld_authors(c: dict) -> str:
    people = [{"@type": "Person", "name": f"{a['given']} {a['family']}",
               "affiliation": {"@type": "Organization", "name": a["affiliation"]}} for a in c["authors"]]
    return json.dumps(people, ensure_ascii=False)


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
        "authors": escape(author_names(c)),
        "author_line": author_line(c, site),
        "affiliations": affiliation_list(c),
        "correspondence": correspondence(site),
        "authors_jsonld": escape(jsonld_authors(c), quote=False),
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
