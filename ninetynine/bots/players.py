"""The bots. Each is given a `View`, so none of them can peek."""

from __future__ import annotations

import random
from typing import Protocol

from ..cards import cards_in, count, mask_of
from ..game import BID_CARDS, NUM_TRICKS, View, bid_value, score_hand
from . import strategy


class Bot(Protocol):
    def choose_bid(self, view: View) -> tuple[int, ...]: ...

    def choose_card(self, view: View) -> int: ...


class RandomBot:
    """Any legal move. A baseline to measure the others against."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def choose_bid(self, view: View) -> tuple[int, ...]:
        return tuple(self.rng.sample(cards_in(view.hand), BID_CARDS))

    def choose_card(self, view: View) -> int:
        return self.rng.choice(cards_in(view.legal))


class EasyBot:
    """Bids sensibly but loosely, and often plays without thinking."""

    def __init__(self, seed: int | None = None, carelessness: float = 0.35) -> None:
        self.rng = random.Random(seed)
        self.carelessness = carelessness

    def choose_bid(self, view: View) -> tuple[int, ...]:
        return self.rng.choice(strategy.rank_bids(view.hand, view.trump)[:60])[1]

    def choose_card(self, view: View) -> int:
        if self.rng.random() < self.carelessness:
            return self.rng.choice(cards_in(view.legal))
        return _rule_of_thumb(view)


class MediumBot:
    """Counts cards and plays to its bid by rules of thumb."""

    def __init__(self, seed: int | None = None) -> None:
        pass

    def choose_bid(self, view: View) -> tuple[int, ...]:
        return strategy.choose_bid(view.hand, view.trump)

    def choose_card(self, view: View) -> int:
        return _rule_of_thumb(view)


class HardBot:
    """Deals out the unseen cards many ways and plays each option to the end.

    The imagined deals respect every suit a player has shown out of, and lean
    towards deals in which the other players' bids make sense.
    """

    def __init__(
        self,
        seed: int | None = None,
        bid_deals: int = 150,
        bid_options: int = 30,
        play_deals: int = 300,
    ) -> None:
        self.rng = random.Random(seed)
        self.bid_deals = bid_deals
        self.bid_options = bid_options
        self.play_deals = play_deals

    def choose_bid(self, view: View) -> tuple[int, ...]:
        options = [cards for _, cards in strategy.rank_bids(view.hand, view.trump)]
        options = options[: self.bid_options]
        unseen = cards_in(view.unseen)
        seat = view.seat
        left, right = (seat + 1) % 3, (seat + 2) % 3
        totals = [0.0] * len(options)
        for _ in range(self.bid_deals):
            deal = self.rng.sample(unseen, 26)
            hands = [0, 0, 0]
            discards = [0, 0, 0]
            for other, cards in ((left, deal[:13]), (right, deal[13:])):
                hand = mask_of(cards)
                discards[other] = mask_of(strategy.choose_bid(hand, view.trump))
                hands[other] = hand & ~discards[other]
            for i, option in enumerate(options):
                discards[seat] = mask_of(option)
                hands[seat] = view.hand & ~discards[seat]
                totals[i] += _outcome(view, hands, discards, [], [0, 0, 0], view.leader, 0)
        return options[totals.index(max(totals))]

    def choose_card(self, view: View) -> int:
        options = _distinct(view)
        if len(options) == 1:
            return options[0]
        seat = view.seat
        trick = list(view.trick)
        played = view.played
        totals = [0.0] * len(options)
        for _ in range(self.play_deals):
            hands, discards = self._imagine(view)
            for i, card in enumerate(options):
                after = hands[:]
                after[seat] &= ~(1 << card)
                totals[i] += _outcome(
                    view,
                    after,
                    discards,
                    [*trick, card],
                    list(view.won),
                    view.leader,
                    played | 1 << card,
                )
        return options[totals.index(max(totals))]

    def _imagine(self, view: View) -> tuple[list[int], list[int]]:
        """One way the unseen cards could lie."""
        others = [(view.seat + 1) % 3, (view.seat + 2) % 3]
        sizes = {seat: NUM_TRICKS - len(view.tricks) for seat in others}
        for i in range(len(view.trick)):
            sizes[(view.leader + i) % 3] -= 1
        voids = view.voids()
        # The player we know most about chooses first, so they rarely run short.
        others.sort(key=lambda seat: -len(voids[seat]))
        unseen = cards_in(view.unseen)
        hands = [0, 0, 0]
        discards = [0, 0, 0]
        for attempt in range(20):
            self.rng.shuffle(unseen)
            pool = unseen
            for seat in others:
                # A void can't contradict the real deal, so some layout always
                # fits; the last attempt gives up only on unlucky draws.
                void = voids[seat] if attempt < 19 else set()
                held = [card for card in pool if card // 13 not in void][: sizes[seat]]
                hands[seat] = mask_of(held)
                pool = [card for card in pool if not hands[seat] >> card & 1]
            if all(count(hands[seat]) == sizes[seat] for seat in others):
                break
        hands[view.seat] = view.hand
        discards[view.seat] = view.discards

        played = [0, 0, 0]
        for trick in view.tricks:
            for seat, card in trick.by_player():
                played[seat] |= 1 << card
        for i, card in enumerate(view.trick):
            played[(view.leader + i) % 3] |= 1 << card
        for seat in others:
            # Of a few possible bids, the one that suits the ten cards best.
            worth = strategy.estimate_tricks(hands[seat] | played[seat], view.trump)
            best = min(
                (self.rng.sample(pool, BID_CARDS) for _ in range(4)),
                key=lambda cards: abs(sum(card // 13 for card in cards) - worth),
            )
            discards[seat] = mask_of(best)
            pool = [card for card in pool if card not in best]
        return hands, discards


def _outcome(
    view: View,
    hands: list[int],
    discards: list[int],
    trick: list[int],
    won: list[int],
    leader: int,
    played: int,
) -> float:
    """This player's score less the others' average, playing on from here."""
    bids = [bid_value(d) for d in discards]
    unseen = [strategy.unseen_by(hands[i], discards[i], played) for i in range(3)]
    final = strategy.play_out(hands[:], bids, won, view.trump, leader, trick, unseen)
    scores = score_hand(bids, final)
    return 1.5 * scores[view.seat] - 0.5 * sum(scores)


def _distinct(view: View) -> list[int]:
    """Legal cards, less those that are as good as one already listed.

    Two cards of a suit do the same job when every card between them is in
    this hand or already gone.
    """
    between = view.unseen | mask_of(view.trick)
    options: list[int] = []
    for card in cards_in(view.legal):
        if options and options[-1] // 13 == card // 13:
            gap = ((1 << card) - 1) & ~((2 << options[-1]) - 1)
            if not between & gap:
                continue
        options.append(card)
    return options


def _rule_of_thumb(view: View) -> int:
    need = view.bid - view.won[view.seat]
    return strategy.choose_card(view.hand, view.trick, view.trump, need, view.unseen)
