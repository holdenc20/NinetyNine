"""A hand played one card at a time, which is how the learner sees the game.

A bid is three separate choices, so a hand is 13 decisions for each player and
every decision is one of 52 cards.
"""

from __future__ import annotations

from dataclasses import replace

from ..bots import strategy
from ..bots.learned import encode
from ..bots.players import MediumBot
from ..game import BID_CARDS, NUM_PLAYERS, Hand, IllegalMove, Phase

# Keeps rewards near the range -1 to 1.
REWARD_SCALE = 30.0

_TEACHER = MediumBot()


class Table:
    def __init__(self, hand: Hand) -> None:
        self.hand = hand
        self._picked = 0
        self._picks = 0

    @property
    def done(self) -> bool:
        return self.hand.phase is Phase.OVER

    @property
    def seat(self) -> int:
        """Whose decision is next."""
        if self.hand.phase is Phase.BIDDING:
            return next(seat for seat in range(NUM_PLAYERS) if not self.hand.has_bid(seat))
        return self.hand.turn

    @property
    def legal(self) -> int:
        return self.hand.legal(self.seat) & ~self._picked

    def observe(self, seat: int | None = None) -> int:
        """The features of ``seat``, or of whoever decides next."""
        seat = self.seat if seat is None else seat
        view = self.hand.view(seat)
        if self._picked and seat == self.seat:
            view = replace(view, hand=view.hand & ~self._picked, discards=self._picked)
        return encode(view)

    def act(self, card: int) -> None:
        if not 0 <= card < 52 or not self.legal >> card & 1:
            raise IllegalMove("That card can't be played now.")
        if self.hand.phase is not Phase.BIDDING:
            self.hand.play(self.hand.turn, card)
            return
        self._picked |= 1 << card
        self._picks += 1
        if self._picks == BID_CARDS:
            seat = self.seat
            chosen = [c for c in range(52) if self._picked >> c & 1]
            self._picked = self._picks = 0
            self.hand.bid(seat, chosen)

    def advice(self) -> int:
        """What the medium bot would do."""
        hand = self.hand
        seat = self.seat
        if hand.phase is Phase.BIDDING:
            # Earlier picks were this same bid's other cards.
            bid = strategy.choose_bid(hand.hands[seat], hand.trump)
            return next(card for card in bid if not self._picked >> card & 1)
        return _TEACHER.choose_card(hand.view(seat))

    def rewards(self) -> tuple[float, ...]:
        """Each player's score less the average of the other two."""
        scores = self.hand.scores()
        total = sum(scores)
        return tuple((1.5 * score - 0.5 * total) / REWARD_SCALE for score in scores)
