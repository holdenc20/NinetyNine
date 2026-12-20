"""Play bots against each other and compare them."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field

from .bots import Bot, make_bot
from .game import NUM_PLAYERS, Hand, Match, Phase


def play_hand(hand: Hand, bots: Sequence[Bot], scores: tuple[int, ...] = (0, 0, 0)) -> None:
    """Play a dealt hand to its end."""
    for seat in range(NUM_PLAYERS):
        hand.bid(seat, bots[seat].choose_bid(hand.view(seat, scores)))
    while hand.phase is Phase.PLAYING:
        seat = hand.turn
        hand.play(seat, bots[seat].choose_card(hand.view(seat, scores)))


def play_match(match: Match, bots: Sequence[Bot]) -> int:
    """Play a match to its end and return the winner."""
    while True:
        for seat in range(NUM_PLAYERS):
            match.bid(seat, bots[seat].choose_bid(match.view(seat)))
        while match.hand.phase is Phase.PLAYING:
            seat = match.hand.turn
            match.play(seat, bots[seat].choose_card(match.view(seat)))
        if match.winner is not None:
            return match.winner
        match.next_hand()


@dataclass
class Tally:
    """How one bot did over a number of hands."""

    hands: int = 0
    points: int = 0
    made: int = 0
    edges: list[float] = field(default_factory=list)

    @property
    def average(self) -> float:
        return self.points / self.hands

    @property
    def success(self) -> float:
        return self.made / self.hands

    @property
    def edge(self) -> float:
        """Average points a hand ahead of the other two players."""
        return sum(self.edges) / len(self.edges)

    @property
    def edge_error(self) -> float:
        """Standard error of the edge. Counts each deal, not each seat, once."""
        n = len(self.edges)
        if n < 2:
            return float("inf")
        mean = self.edge
        return math.sqrt(sum((e - mean) ** 2 for e in self.edges) / (n - 1) / n)


def compare(challenger: Bot, field_bot: Bot, deals: int, seed: int = 0) -> Tally:
    """Put one bot against two copies of another.

    Each deal is played three times with the challenger in each seat, so
    neither side is helped by the luck of the cards.
    """
    rng = random.Random(seed)
    tally = Tally()
    for i in range(deals):
        dealt = Hand.deal(rng, i % NUM_PLAYERS)
        edges = 0.0
        for seat in range(NUM_PLAYERS):
            hand = Hand(dealt.dealt, dealt.trump, dealt.leader)
            bots = [field_bot] * NUM_PLAYERS
            bots[seat] = challenger
            play_hand(hand, bots)
            scores = hand.scores()
            tally.hands += 1
            tally.points += scores[seat]
            tally.made += hand.bids[seat] == hand.won[seat]
            edges += 1.5 * scores[seat] - 0.5 * sum(scores)
        tally.edges.append(edges / NUM_PLAYERS)
    return tally


def compare_levels(challenger: str, field_level: str, deals: int, seed: int = 0) -> Tally:
    return compare(make_bot(challenger, seed), make_bot(field_level, seed + 1), deals, seed)
