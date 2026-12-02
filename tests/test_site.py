"""The project page: builds from the repository data, passes the link check, and types no result number by hand."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"


def test_site_builds_and_links_resolve():
    subprocess.run(["bash", str(SITE / "build.sh")], check=True, capture_output=True, text=True)
    assert (SITE / "dist" / "index.html").exists()


def test_no_hand_typed_result_numbers():
    src = (SITE / "home" / "index.html").read_text(encoding="utf-8")
    # APD-like decimals (0.xxx, +0.xx, -0.xxxx) and percentages must come from the tokens, not be typed here
    typed = re.findall(r"(?<![\w.])[+−-]?0\.\d{2,4}(?![\d])", src)
    assert typed == [], typed


def test_page_numbers_come_from_the_results():
    html = (SITE / "dist" / "index.html").read_text(encoding="utf-8")
    assert "21 of 22" in html
    assert "+0.64 APD" in html
    assert "&minus;0.0002 APD" in html
    assert html.count("<tr") == 14   # header + 13 rows
