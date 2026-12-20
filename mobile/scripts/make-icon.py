"""Draw the app's icon: two nines of hearts. Needs Playwright.

Run from the mobile folder: python scripts/make-icon.py [where to save it]
"""

import sys
from base64 import b64encode
from pathlib import Path

from playwright.sync_api import sync_playwright

APP = Path(__file__).resolve().parent.parent
FONT = b64encode((APP / "assets/fonts/DelaGothicOne-Latin.ttf").read_bytes()).decode()
PEACH, INK, RED = "#F7B6A6", "#1D1A2B", "#C4161C"

# The heart from src/components/suit.tsx, on a 24 by 24 grid.
HEART = """<path d="M2.81 11.82 12 22.5 21.19 11.82 17 7 12 8.4 7 7Z"/>
<circle cx="6.9" cy="8.3" r="5.4"/><circle cx="17.1" cy="8.3" r="5.4"/>"""


def card(x: int, y: int, turn: int) -> str:
    return f"""<g transform="translate({x} {y}) rotate({turn})">
    <rect x="-230" y="-335" width="460" height="670" rx="56" fill="#fff"
      stroke="{INK}" stroke-width="20"/>
    <g fill="{RED}">
      <text y="35" text-anchor="middle" font-family="Dela" font-size="430">9</text>
      <g transform="translate(-108 75) scale(9)">{HEART}</g>
    </g></g>"""


PAGE = f"""<style>
@font-face {{ font-family: Dela; src: url(data:font/ttf;base64,{FONT}); }}
body {{ margin: 0; }} svg {{ display: block; }}
</style>
<svg width="1024" height="1024" viewBox="0 0 1024 1024">
<rect width="1024" height="1024" fill="{PEACH}"/>
<g transform="translate(41 41) scale(0.92)">{card(302, 512, -8)}{card(722, 512, 8)}</g>
</svg>"""

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1024, "height": 1024})
    page.set_content(PAGE)
    page.evaluate("document.fonts.load('500px Dela', '9')")
    page.evaluate("document.fonts.ready")
    out = sys.argv[1] if len(sys.argv) > 1 else str(APP / "assets/icon/icon.png")
    page.screenshot(path=out)
    browser.close()
