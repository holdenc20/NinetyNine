"""Play the app through its screens, in a browser the size of an iPhone.

    npx expo export --platform web
    python scripts/play.py [--shots FOLDER] [--url http://localhost:8081]

Without --url it serves dist/, which `expo export` makes.
"""

import argparse
import functools
import http.server
import random
import re
import threading
from pathlib import Path

from playwright.sync_api import Page, expect, sync_playwright

DIST = Path(__file__).parent.parent / "dist"
WORTH = {"diamonds": 0, "spades": 1, "hearts": 2, "clubs": 3}

# What a person can see and tap, for the page itself to work out.
HELPERS = """
const CARD = / of (clubs|hearts|spades|diamonds)/;
const label = b => b.getAttribute('aria-label') || b.textContent;
const buttons = () => [...document.querySelectorAll('[role=button]')].filter(b => b.offsetParent);
const on = b => b.getAttribute('aria-disabled') !== 'true' && !b.disabled;
const cards = () => buttons().filter(b => CARD.test(label(b)));
const others = () => document.querySelectorAll('[role=radio], [role=tab]');
const misplaced = () => [...buttons(), ...others()].filter(b => {
    const r = b.getBoundingClientRect();
    const small = r.bottom > innerHeight + 1 || r.width < 43.5 || r.height < 43.5;
    return r.left < -1 || r.right > innerWidth + 1 || (CARD.test(label(b)) && small);
}).map(label);
let broken = false;
addEventListener('error', () => { broken = true; });
const needsPerson = () => broken || cards().some(on) ||
    buttons().some(b => /Show my cards|^(Next hand|Play again)$/.test(label(b)));
Object.assign(window, { label, on, cards, misplaced, needsPerson });
"""
SIZES = {"small": (375, 667), "usual": (393, 852), "large": (440, 956)}


class App:
    """One person at the phone. Knows only what is on the screen."""

    def __init__(self, page: Page, url: str, shots: "Path | None", name: str) -> None:
        self.page, self.url, self.shots, self.name = page, url, shots, name
        self.random = random.Random(name)
        self.errors: list[str] = []
        # Seen by state(), so a broken screen fails at once and says why.
        page.on("pageerror", lambda error: self.errors.append(str(error)))
        page.on("dialog", lambda dialog: dialog.accept())
        self.open()

    def open(self) -> None:
        """Start the app, as if it had been closed."""
        self.page.goto(self.url)
        ready = self.tab("How to play").or_(self.button("Show me how to play"))
        expect(ready).to_be_visible(timeout=60_000)

    def button(self, name: "str | re.Pattern[str]"):
        return self.page.get_by_role("button", name=name, exact=isinstance(name, str))

    def tab(self, name: str):
        return self.page.get_by_role("tab", name=name)

    def shot(self, label: str) -> None:
        if self.shots:
            self.page.wait_for_timeout(400)
            self.page.screenshot(path=str(self.shots / f"{self.name}-{label}.png"))

    def cards(self) -> "list[str]":
        """The cards that can be tapped now."""
        return self.page.evaluate("cards().filter(on).map(label)")

    def fits(self) -> None:
        """Nothing hangs off the sides, and the hand is all on the screen."""
        bad = self.page.evaluate("misplaced()")
        assert not bad, f"{self.name}: off the screen or too small: {bad}"

    def state(self) -> str:
        """Wait until the game needs a person, and say what for."""
        self.page.wait_for_function("needsPerson()", timeout=60_000)
        assert not self.errors, self.errors
        if self.button(re.compile("Show my cards")).is_visible():
            return "covered"
        if self.button("Play again").is_visible():
            return "won"
        if self.button("Next hand").is_visible():
            return "over"
        bidding = self.button(re.compile(r"^(Choose \d more|Bid \d)$")).is_visible()
        return "bid" if bidding else "play"

    def play_match(self, hands: "int | None" = None) -> int:
        """Play to the end of the match, or for some hands. Returns how many."""
        done, seen = 0, set()
        while True:
            state = self.state()
            label = state if state not in seen else None
            seen.add(state)
            if state == "covered":
                assert not self.cards(), "a covered phone shows someone's hand"
                if label:
                    self.shot("cover")
                self.button(re.compile("Show my cards")).click()
            elif state == "bid":
                self.bid(label)
            elif state == "play":
                self.play(label)
            else:
                done += 1
                self.check_scores()
                if label:
                    self.shot(state)
                if state == "won" or done == hands:
                    return done
                self.button("Next hand").click()

    def bid(self, label: "str | None") -> None:
        self.fits()
        if label:
            self.shot("bidding")
        hand = self.cards()
        assert len(hand) == 13, hand
        # An ordinary player's bid: anything, but not always the same shape.
        chosen = self.random.sample(hand, 3)
        for card in chosen:
            self.button(card).click()
        total = sum(WORTH[card.split()[-1]] for card in chosen)
        if label:
            self.shot("bid-chosen")
        self.button(f"Bid {total}").click()

    def play(self, label: "str | None") -> None:
        self.fits()
        if label:
            self.shot("playing")
        card = self.random.choice(self.cards())
        self.page.evaluate("name => cards().find(b => label(b) === name).click()", card)
        self.page.wait_for_timeout(30)

    def check_scores(self) -> None:
        """Add up the results page by the rules, from its own words."""
        rows = self.page.locator("[aria-label*='points. Bid ']").all()
        text = [row.get_attribute("aria-label") or "" for row in rows]
        assert len(text) == 3, text
        pattern = re.compile(r"Bid (\d), won (\d+)\. (\d+) tricks?(?: and a bonus of (\d+))?")
        results = [[int(n or 0) for n in found] for t in text for found in pattern.findall(t)]
        bonus = {0: 0, 1: 30, 2: 20, 3: 10}[sum(bid == won for bid, won, _, _ in results)]
        for bid, won, points, extra in results:
            assert points == won and extra == (bonus if bid == won else 0), text
        assert sum(won for _, won, _, _ in results) == 10, text


def solo(app: App) -> None:
    app.shot("home")
    app.page.get_by_role("radio", name="Medium").click()
    app.button("Play two bots").click()
    print(f"  {app.name}: a match against two bots, {app.play_match()} hands")
    app.button("Home").click()
    expect(app.button("Play two bots")).to_be_visible()
    expect(app.button("Continue your match")).to_have_count(0)


def carry_on(app: App) -> None:
    """Close the app in the middle of a hand, and pick it up again."""
    app.button("Play two bots").click()
    app.state()
    app.bid(None)
    for _ in range(3):
        assert app.state() == "play"
        app.play(None)
    assert app.state() == "play"
    before = sorted(app.page.evaluate("cards().map(label)"))
    app.open()
    app.button("Continue your match").click()
    assert app.state() == "play"
    after = sorted(app.page.evaluate("cards().map(label)"))
    assert before == after, (before, after)
    app.button("Suggest a move").click()
    expect(app.button(re.compile(", suggested$"))).to_have_count(1, timeout=30_000)
    app.shot("hint")
    app.play_match(1)
    app.button("Leave for now").click()
    app.shot("home-continue")
    print(f"  {app.name}: closed mid-hand and carried on")


def pass_the_phone(app: App) -> None:
    app.button("Pass the phone").click()
    for i, name in enumerate(("Ana", "Ben", "Cy")):
        app.page.get_by_label(f"Name of player {i + 1}").fill(name)
    app.shot("pass")
    app.button("Deal").click()
    app.play_match(2)
    app.button("Leave for now").click()
    print(f"  {app.name}: two hands passed between three people")


def first_open(app: App) -> None:
    """The lesson is offered once, and skipping it leads straight to a game."""
    app.shot("welcome")
    app.button("Skip, I know 99").click()
    app.button("Play two bots").click()
    assert app.state() == "bid"
    app.page.evaluate("localStorage.clear()")
    app.open()
    app.button("Show me how to play").click()
    expect(app.page.get_by_text("Your cards are your bid")).to_be_visible()
    app.open()
    expect(app.button("Play two bots")).to_be_visible()
    expect(app.button("Show me how to play")).to_have_count(0)
    print(f"  {app.name}: the first open")


def learn(app: App) -> None:
    app.tab("How to play").click()
    app.fits()
    app.shot("how-to-play")
    app.button("Take the lesson").click()
    app.shot("learn-1")
    app.button("Next").click()
    for card in ("nine of clubs", "queen of hearts", "ten of diamonds"):
        app.button(card).click()
    app.shot("learn-2")
    app.button("Next").click()
    app.button("ace of hearts").click()
    expect(app.page.get_by_text(re.compile("now you’re over"))).to_be_visible()
    app.button("three of hearts").click()
    app.shot("learn-3")
    app.button("Next").click()
    app.shot("learn-4")
    app.button("Play your first match").click()
    assert app.state() == "bid"
    app.button(re.compile("^Leave the table")).click()
    print(f"  {app.name}: the lesson")


def settings(app: App) -> None:
    app.button("Settings").click()
    app.page.get_by_role("radio", name="Quick").click()
    app.shot("settings")
    app.open()
    print(f"  {app.name}: settings")


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass


def serve() -> str:
    handler = functools.partial(Quiet, directory=str(DIST))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--shots", type=Path)
    parser.add_argument("--url")
    args = parser.parse_args()
    if args.shots:
        args.shots.mkdir(parents=True, exist_ok=True)
    url = args.url or serve()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for scheme, size in (("light", "usual"), ("dark", "large"), ("light", "small")):
            width, height = SIZES[size]
            context = browser.new_context(
                viewport={"width": width, "height": height},
                color_scheme=scheme,
                has_touch=True,
                reduced_motion="reduce",
            )
            context.add_init_script(HELPERS)
            app = App(context.new_page(), url, args.shots, f"{scheme}-{size}")
            for part in (first_open, learn, settings, pass_the_phone, carry_on, solo):
                app.page.evaluate("localStorage.removeItem('table')")
                app.open()
                part(app)
            assert not app.errors, app.errors
            context.close()
        browser.close()
    print("All good")


if __name__ == "__main__":
    main()
