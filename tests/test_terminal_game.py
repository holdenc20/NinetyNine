"""Whole matches typed into the terminal game, and the other commands."""

from __future__ import annotations

import random
import re
import subprocess
import sys

import pytest
from helpers import log_of, referee

from ninetynine.__main__ import main
from ninetynine.cards import card_name, cards_in, parse_card
from ninetynine.cli import Terminal
from ninetynine.session import Session


class Typist:
    """Reads the screen and types, making mistakes along the way."""

    def __init__(self, session, seed):
        self.session = session
        self.rng = random.Random(seed)
        self.screen = []
        self.hands = []
        self.refused = 0

    def write(self, text):
        self.screen.append(text)

    def read(self, prompt):
        hand = self.session.match.hand
        if hand not in self.hands:
            self.hands.append(hand)
        if "next hand" in prompt:
            return ""
        shown = next(text for text in reversed(self.screen) if "Your hand:" in text)
        held = re.findall(r"(?:10|[2-9JQKA])[♦♠♥♣]", shown)
        assert sorted(map(parse_card, held)) == cards_in(hand.hands[0])
        if self.rng.random() < 0.15:
            return self.rng.choice(["help", "score", "", "banana", "2D 2D 2D", "99H"])
        # Any card held: the game itself must turn away the illegal ones.
        return " ".join(self.rng.sample(held, 3 if "bid" in prompt else 1))


@pytest.mark.parametrize("seed", range(8))
def test_a_whole_match_in_the_terminal(seed):
    session = Session(["easy", "learned"], target=100, seed=seed)
    typist = Typist(session, seed)
    winner = Terminal(session, typist.read, typist.write).run()
    results = session.match.results
    referee([log_of(h, r) for h, r in zip(typist.hands, results)], 100, winner)

    screen = "\n".join(typist.screen)
    assert screen.count("Trumps are") == len(results)
    assert "You must follow suit." in screen
    assert "is not a card" in screen
    assert ("You win the match!" if winner == 0 else "wins the match.") in typist.screen[-1]
    # Every card the others played was announced, in order.
    announced = [parse_card(card) for card in re.findall(r"plays (\S+)", screen)]
    assert announced == [
        card
        for hand in typist.hands
        for trick in hand.tricks
        for seat, card in trick.by_player()
        if seat != 0
    ]
    # The last table on screen is the final score.
    totals = [int(line.split("  made it")[0].split()[-1]) for line in typist.screen[-4:-1]]
    assert totals == list(session.match.scores)


def test_playing_by_hints_in_the_terminal():
    session = Session(["easy", "easy"], target=40, seed=5)
    screen = []

    def read(prompt):
        if "next hand" in prompt:
            return ""
        if not screen[-1].startswith("  Hint:"):
            return "hint"
        return screen[-1].split("Hint: ")[1].split(" (")[0]

    assert Terminal(session, read, screen.append).run() is not None
    assert not any("must" in text for text in screen)


def test_quitting_and_closing_the_terminal():
    for text in ("2D\nquit\n", ""):
        done = subprocess.run(
            [sys.executable, "-m", "ninetynine", "cli", "--seed", "1"],
            input=text,
            capture_output=True,
            encoding="utf-8",
            timeout=30,
        )
        assert done.returncode == 0
        assert "Hand 1." in done.stdout
        assert done.stdout.rstrip().endswith("Goodbye.")
        assert done.stderr == ""


def test_the_arena_command(capsys):
    assert main(["arena", "medium", "random", "--deals", "40"]) == 0
    out = capsys.readouterr().out
    assert "120 hands" in out
    assert re.search(r"\+\d+\.\d \(±", out)


def test_playing_needs_nothing_installed():
    """-S hides every installed package, leaving only the standard library."""
    script = (
        "import sys; sys.path.insert(0, '.')\n"
        "from ninetynine.__main__ import main\n"
        "import ninetynine.cli, ninetynine.web\n"
        "sys.exit(main(['arena', 'learned', 'hard', '--deals', '1']))"
    )
    done = subprocess.run(
        [sys.executable, "-S", "-c", script], capture_output=True, encoding="utf-8", timeout=60
    )
    assert done.returncode == 0, done.stderr
    assert "3 hands" in done.stdout


@pytest.mark.parametrize(
    "argv",
    [
        ["cli", "--opponents", "easy", "genius"],
        ["cli", "--target", "0"],
        ["arena", "easy", "easy", "--deals", "0"],
        ["web", "--port", "70000"],
        ["dance"],
    ],
)
def test_bad_commands_are_explained(argv, capsys):
    with pytest.raises(SystemExit) as stop:
        main(argv)
    assert stop.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_card_names_can_be_typed_back():
    assert [parse_card(card_name(card)) for card in range(52)] == list(range(52))
