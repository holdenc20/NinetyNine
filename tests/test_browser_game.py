"""A match played by clicking the real page in a real browser.

Skipped if Playwright or its browser isn't installed, except on GitHub.
"""

from __future__ import annotations

import os
import re

import pytest
from helpers import log_of, referee

if not os.environ.get("CI"):
    pytest.importorskip("playwright")
from playwright.sync_api import Error, expect, sync_playwright


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch()
        except Error:
            if os.environ.get("CI"):
                raise
            pytest.skip("no browser: run python -m playwright install chromium")
        yield browser
        browser.close()


@pytest.fixture
def page(browser):
    page = browser.new_page(viewport={"width": 375, "height": 740})
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))

    def on_console(message):
        # The browser logs refused moves itself; one test causes one on purpose.
        if message.type == "error" and "409 (Conflict)" not in message.text:
            problems.append(message.text)

    page.on("console", on_console)
    yield page
    page.close()
    assert problems == []


PLAYABLE = "#hand button.card:not(:disabled)"


def start(page, server, seed, target="50", left="easy", right="learned"):
    page.goto(f"{server.url}?fast&seed={seed}")
    page.select_option("[name=left]", left)
    page.select_option("[name=right]", right)
    page.select_option("[name=target]", target)
    page.click("text=Deal")
    # The server has dealt once the cards are showing, and not before.
    expect(page.locator("#hand .card")).to_have_count(13)


def play_hand(page, server):
    """Click through a hand, and check what the page shows at the end."""
    cards = page.locator("#hand .card")
    expect(cards).to_have_count(13)
    bid_button = page.locator("#bid-button")
    expect(bid_button).to_be_disabled()
    for i in range(4):
        cards.nth(i).click()  # The fourth must be ignored.
    expect(page.locator(".card.picked")).to_have_count(3)
    picked = [int(cards.nth(i).get_attribute("data-card")) for i in range(3)]
    expect(bid_button).to_have_text(f"Bid {sum(card // 13 for card in picked)}")
    bid_button.click()

    hand = server.game.session.match.hand
    for left in range(10, 0, -1):
        page.locator(PLAYABLE).first.wait_for()
        expect(cards).to_have_count(left)
        shown = {int(node.get_attribute("data-card")) for node in page.locator(PLAYABLE).all()}
        assert sum(1 << card for card in shown) == hand.legal(0)
        page.locator(PLAYABLE).first.click()
    page.locator("#next-button").wait_for()

    result = server.game.session.match.results[-1]
    rows = page.locator("#result tbody tr").all()
    for seat, row in enumerate(rows):
        numbers = [int(text) for text in row.locator("td:not(.aside)").all_inner_texts()]
        assert numbers == [
            result.bids[seat],
            result.won[seat],
            result.scores[seat],
            result.totals[seat],
        ]
        score = page.locator(f'.player[data-seat="{seat}"] .score')
        expect(score).to_have_text(f"Score {result.totals[seat]}")
    return log_of(hand, result)


def test_a_whole_match_by_clicking(page, server):
    start(page, server, seed=6)
    match = server.game.session.match
    logs = []
    while True:
        logs.append(play_hand(page, server))
        if match.winner is not None:
            break
        page.click("text=Next hand")
    referee(logs, 50, match.winner)
    title = page.locator("#result h2")
    expect(title).to_have_text(re.compile("win(s)? the match"))
    page.click("#next-button")
    expect(page.locator("#start-form")).to_be_visible()


def test_hints_rules_reloading_and_starting_again(page, server):
    start(page, server, seed=2)
    page.click("text=Rules")
    expect(page.locator("#rules")).to_contain_text("Set three aside")
    page.click("#rules button")
    page.click("text=Hint")
    expect(page.locator(".card.picked")).to_have_count(3)
    page.click("#bid-button")
    page.locator(PLAYABLE).first.wait_for()
    page.click("text=Hint")
    expect(page.locator(".card.hinted")).to_have_count(1)
    page.click(".card.hinted")
    page.locator(PLAYABLE).first.wait_for()
    expect(page.locator("#hand .card")).to_have_count(9)

    page.reload()
    expect(page.locator("#hand .card")).to_have_count(9)
    page.locator(PLAYABLE).first.wait_for()

    page.once("dialog", lambda dialog: dialog.dismiss())
    page.click("text=New match")
    expect(page.locator("#hand .card")).to_have_count(9)
    page.once("dialog", lambda dialog: dialog.accept())
    page.click("text=New match")
    expect(page.locator("#start-form")).to_be_visible()


@pytest.mark.parametrize("size", [(320, 640), (375, 740), (768, 1024), (1280, 800)])
def test_the_table_fits_the_screen(page, server, size):
    page.set_viewport_size({"width": size[0], "height": size[1]})
    start(page, server, seed=1)
    expect(page.locator("#hand .card")).to_have_count(13)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    tops = {round(card.bounding_box()["y"]) for card in page.locator("#hand .card").all()}
    assert len(tops) == (1 if size[0] > 720 else 2)


def test_a_refused_move_is_explained_and_play_goes_on(page, server):
    start(page, server, seed=1)
    expect(page.locator("#hand .card")).to_have_count(13)
    page.route("**/api/bid", lambda route: route.fulfill(status=409, json={"error": "Nope."}))
    for i in range(3):
        page.locator("#hand .card").nth(i).click()
    page.click("#bid-button")
    expect(page.locator("#error")).to_have_text("Nope.")
    page.unroute("**/api/bid")
    page.click("#bid-button")
    page.locator(PLAYABLE).first.wait_for()
    expect(page.locator("#error")).to_be_hidden()
