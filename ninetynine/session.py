"""One person playing a match against two bots.

The terminal and browser games are both thin layers over this class. It moves
one bot at a time, so each can pace the game as it likes.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from .bots import LEVELS, Bot, HardBot, make_bot
from .cards import cards_in
from .game import DEFAULT_TARGET, MAX_BID, NUM_PLAYERS, IllegalMove, Match, Phase, Trick

YOU = 0
MAX_TARGET = 1000


class Session:
    def __init__(
        self,
        opponents: Sequence[str] = ("medium", "medium"),
        target: int = DEFAULT_TARGET,
        seed: int | None = None,
    ) -> None:
        if len(opponents) != NUM_PLAYERS - 1:
            raise ValueError("choose two opponents")
        for level in opponents:
            if level not in LEVELS:
                raise ValueError(f"unknown level {level!r}; choose from {', '.join(LEVELS)}")
        if not 1 <= target <= MAX_TARGET:
            raise ValueError(f"the target must be from 1 to {MAX_TARGET}")
        self.opponents = tuple(opponents)
        self.match = Match(target, seed)
        self.bots: list[Bot] = [
            make_bot(level, self.match.rng.randrange(2**32)) for level in opponents
        ]
        self._adviser = HardBot(self.match.rng.randrange(2**32))
        # Goes up with every change, so a client can tell if it is out of date.
        self.version = 0

    @property
    def bot_to_act(self) -> int | None:
        """The bot whose move the game is waiting for."""
        hand = self.match.hand
        if hand.phase is Phase.PLAYING and hand.turn != YOU:
            return hand.turn
        return None

    def bid(self, cards: Iterable[int]) -> None:
        """Make your bid. The others' bids are made at the same moment, unseen."""
        self.match.bid(YOU, cards)
        for seat in range(1, NUM_PLAYERS):
            self.match.bid(seat, self.bots[seat - 1].choose_bid(self.match.view(seat)))
        self.version += 1

    def play(self, card: int) -> Trick | None:
        trick = self.match.play(YOU, card)
        self.version += 1
        return trick

    def advance(self) -> Trick | None:
        """Let the next bot play one card."""
        seat = self.bot_to_act
        if seat is None:
            raise IllegalMove("It's your move.")
        trick = self.match.play(seat, self.bots[seat - 1].choose_card(self.match.view(seat)))
        self.version += 1
        return trick

    def next_hand(self) -> None:
        self.match.next_hand()
        self.version += 1

    def hint(self) -> list[int]:
        """What the hard bot would do with your cards, knowing only what you know."""
        view = self.match.view(YOU)
        if not view.legal:
            raise IllegalMove("There's nothing for you to do yet.")
        if view.phase is Phase.BIDDING:
            return list(self._adviser.choose_bid(view))
        return [self._adviser.choose_card(view)]

    def state(self) -> dict[str, Any]:
        """Everything you may see, ready to send as JSON.

        Other players' cards are only counted, and their bids stay hidden until
        the hand is over.
        """
        match = self.match
        hand = match.hand
        over = hand.phase is Phase.OVER
        last = hand.tricks[-1] if hand.tricks else None
        return {
            "version": self.version,
            "phase": hand.phase.value,
            "target": match.target,
            "max_bid": MAX_BID,
            "opponents": list(self.opponents),
            "hand_number": len(match.results) + (0 if over else 1),
            "trump": hand.trump,
            "hand": cards_in(hand.hands[YOU]),
            "legal": cards_in(hand.legal(YOU)),
            "discards": cards_in(hand.discards[YOU]),
            "bid": hand.bids[YOU] if hand.has_bid(YOU) else None,
            "turn": None if over else hand.turn,
            "leader": hand.leader,
            "trick": [[(hand.leader + i) % NUM_PLAYERS, card] for i, card in enumerate(hand.trick)],
            "last_trick": last
            and {"cards": [list(play) for play in last.by_player()], "winner": last.winner},
            "tricks_played": len(hand.tricks),
            "won": list(hand.won),
            "cards_left": [len(cards_in(cards)) for cards in hand.hands],
            "scores": list(match.scores),
            "results": [
                {
                    "trump": r.trump,
                    "bids": list(r.bids),
                    "won": list(r.won),
                    "scores": list(r.scores),
                    "totals": list(r.totals),
                }
                for r in match.results
            ],
            "revealed": [cards_in(d) for d in hand.discards] if over else None,
            "winner": match.winner,
        }
