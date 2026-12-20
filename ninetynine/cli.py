"""The game in a terminal."""

from __future__ import annotations

import sys
from collections.abc import Callable

from .cards import SUIT_NAMES, SUITS, card_name, cards_in, parse_card
from .game import BID_CARDS, MAX_BID, NUM_PLAYERS, IllegalMove, Phase, Trick, bid_value
from .session import YOU, Session

HELP = """\
Each turn, type a card: its rank, then a letter for its suit. 10H is the ten of
hearts; QS is the queen of spades. To bid, type three cards, such as: 2D 5H KC

  Bid      Set three cards aside. Diamonds count 0, spades 1, hearts 2 and
           clubs 3. The total is how many of the ten tricks you must take.
  Play     Follow the suit that was led if you can; otherwise play anything.
           The highest trump wins, or else the highest card of the suit led.
  Score    A point a trick. Take exactly your bid for a bonus: 30 if only you
           managed it, 20 if two players did, 10 if all three did.

Commands: hint, score, help, quit"""


class Quit(Exception):
    pass


def names(session: Session) -> list[str]:
    left, right = session.opponents
    return ["You", f"Left ({left})", f"Right ({right})"]


def show_hand(cards: int) -> str:
    groups = []
    for suit in range(4):
        held = [card for card in cards_in(cards) if card // 13 == suit]
        if held:
            groups.append(" ".join(card_name(card) for card in reversed(held)))
    return "   ".join(groups)


class Terminal:
    def __init__(
        self,
        session: Session,
        read: Callable[[str], str] = input,
        write: Callable[[str], None] = print,
    ) -> None:
        self.session = session
        self.read = read
        self.write = write
        self.names = names(session)

    def run(self) -> int | None:
        """Play until someone wins. Returns the winner, or None if you quit."""
        session = self.session
        self.write(f"Ninety-Nine, to {session.match.target} points. Type help for the rules.")
        try:
            while True:
                self._play_hand()
                self._show_result()
                winner = session.match.winner
                if winner is not None:
                    self.write(
                        "\nYou win the match!"
                        if winner == YOU
                        else f"\n{self.names[winner]} wins the match."
                    )
                    return winner
                self._ask("\nPress Enter for the next hand. ")
                session.next_hand()
        except Quit:
            self.write("Goodbye.")
            return None

    def _play_hand(self) -> None:
        session = self.session
        hand = session.match.hand
        number = len(session.match.results) + 1
        self.write(
            f"\nHand {number}. Trumps are {SUIT_NAMES[hand.trump]} {SUITS[hand.trump]}. "
            + ("You lead" if hand.leader == YOU else f"{self.names[hand.leader]} leads")
            + " the first trick."
        )
        self._bid()
        self.write(f"You bid {hand.bids[YOU]}.")
        while hand.phase is Phase.PLAYING:
            seat = hand.turn
            if not hand.trick:
                self.write("")
            if seat == YOU:
                trick = self._play()
            else:
                trick = session.advance()
                played = trick.cards[-1] if trick else hand.trick[-1]
                self.write(f"  {self.names[seat]} plays {card_name(played)}")
            if trick:
                self._show_trick(trick)

    def _bid(self) -> None:
        hand = self.session.match.hand
        while True:
            self.write(f"\nYour hand: {show_hand(hand.hands[YOU])}")
            text = self._ask(f"Set aside {BID_CARDS} cards to bid 0-{MAX_BID}: ")
            try:
                cards = [parse_card(word) for word in text.replace(",", " ").split()]
                self.session.bid(cards)
                return
            except ValueError as error:
                self.write(f"  {error}")

    def _play(self) -> Trick | None:
        hand = self.session.match.hand
        while True:
            self.write(f"  Your hand: {show_hand(hand.hands[YOU])}")
            text = self._ask(f"  Won {hand.won[YOU]} of {hand.bids[YOU]}. Your card: ")
            try:
                return self.session.play(parse_card(text))
            except ValueError as error:
                self.write(f"  {error}")

    def _ask(self, prompt: str) -> str:
        """Read a line, dealing with commands until there's something else."""
        while True:
            try:
                text = self.read(prompt).strip()
            except (EOFError, KeyboardInterrupt):
                raise Quit from None
            command = text.lower()
            if command in ("quit", "q", "exit"):
                raise Quit
            if command in ("help", "h", "?"):
                self.write(HELP)
            elif command == "score":
                self.write(self._standings())
            elif command == "hint":
                try:
                    cards = self.session.hint()
                except IllegalMove as error:
                    self.write(f"  {error}")
                    continue
                advice = " ".join(card_name(card) for card in cards)
                if len(cards) == BID_CARDS:
                    advice += f" (a bid of {bid_value(sum(1 << card for card in cards))})"
                self.write(f"  Hint: {advice}")
            else:
                return text

    def _standings(self) -> str:
        scores = self.session.match.scores
        return "  " + "   ".join(f"{self.names[i]}: {scores[i]}" for i in range(NUM_PLAYERS))

    def _show_trick(self, trick: Trick) -> None:
        won = self.session.match.hand.won
        taker = "You take" if trick.winner == YOU else f"{self.names[trick.winner]} takes"
        self.write(f"  {taker} the trick. Tricks so far: {won[0]}, {won[1]}, {won[2]}.")

    def _show_result(self) -> None:
        result = self.session.match.results[-1]
        width = max(len(name) for name in self.names)
        self.write(f"\n{'':{width}}  Bid  Won  Points  Total")
        for i, name in enumerate(self.names):
            made = "  made it" if result.bids[i] == result.won[i] else ""
            self.write(
                f"{name:{width}}  {result.bids[i]:3}  {result.won[i]:3}  "
                f"{result.scores[i]:6}  {result.totals[i]:5}{made}"
            )


def run(session: Session) -> int:
    # Card suits need UTF-8; some Windows consoles default to something else.
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure:
        reconfigure(encoding="utf-8", errors="replace")
    Terminal(session).run()
    return 0
