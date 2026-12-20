"""Fast card-play and bidding rules of thumb.

These work on bare masks rather than a `View` because the hard bot runs them
thousands of times a move to play out imagined deals. The medium bot is the
same rules used directly.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

from ..cards import FULL_DECK, SUIT_MASKS, cards_in

_POPCOUNT = bytes(bin(i).count("1") for i in range(1 << 13))

# Roughly how many tricks each kept card is worth, by rank from two to ace.
# Fitted by tools/fit_bidding.py from bot games.
TRUMP_WORTH = (0.52, 0.52, 0.52, 0.54, 0.58, 0.61, 0.66, 0.70, 0.75, 0.83, 0.92, 1.04, 1.26)
PLAIN_WORTH = (-0.11, -0.12, -0.12, -0.08, -0.05, -0.02, 0.03, 0.12, 0.23, 0.37, 0.54, 0.73, 0.91)

# The chance a card wins a trick, by how many higher cards of its suit are
# still unseen. Plain cards can also be trumped. These and the margin in
# choose_card were tuned by playing variants against each other, then checked on
# fresh deals.
_TRUMP_WIN = tuple(0.92**higher for higher in range(13))
_PLAIN_WIN = tuple(0.52 * 0.46**higher for higher in range(13))

# In hundredths, as whole numbers. Python 3.12 changed how sum() rounds floats,
# which was enough to change a bid made from the same cards.
_WORTH = tuple(
    tuple(
        round(100 * (TRUMP_WORTH if card // 13 == trump else PLAIN_WORTH)[card % 13])
        for card in range(52)
    )
    for trump in range(4)
)
_WIN = tuple(
    tuple(_TRUMP_WIN if card // 13 == trump else _PLAIN_WIN for card in range(52))
    for trump in range(4)
)


def estimate_tricks(kept: int, trump: int) -> float:
    """Roughly how many tricks ten kept cards should take."""
    worth = _WORTH[trump]
    return sum(worth[card] for card in cards_in(kept)) / 100


def rank_bids(hand: int, trump: int) -> list[tuple[int, tuple[int, ...]]]:
    """Every possible bid, closest match between its value and the tricks
    the remaining cards should take first."""
    worth = _WORTH[trump]
    cards = cards_in(hand)
    total = sum(worth[card] for card in cards)
    ranked: list[tuple[int, tuple[int, ...]]] = [
        (
            abs(100 * (a // 13 + b // 13 + c // 13) - (total - worth[a] - worth[b] - worth[c])),
            (a, b, c),
        )
        for a, b, c in combinations(cards, 3)
    ]
    ranked.sort()
    return ranked


def choose_bid(hand: int, trump: int) -> tuple[int, ...]:
    return rank_bids(hand, trump)[0][1]


def choose_card(hand: int, trick: Sequence[int], trump: int, need: int, unseen: int) -> int:
    """Play towards taking exactly ``need`` more tricks.

    ``unseen`` is every card this player can't account for.
    """
    legal = hand
    if trick:
        legal = hand & SUIT_MASKS[trick[0] // 13] or hand
    if not legal & (legal - 1):
        return legal.bit_length() - 1

    # The chance of each card in the hand winning a trick.
    win = _WIN[trump]
    chances = {}
    strength = 0.0
    left = 0
    rest = hand
    while rest:
        low = rest & -rest
        rest ^= low
        card = low.bit_length() - 1
        rank = card % 13
        above = (unseen >> (card - rank) & 0x1FFF) >> (rank + 1)
        chance = win[card][_POPCOUNT[above]]
        strength += chance
        left += 1
        if legal & low:
            chances[card] = chance

    if need == 0:
        want = False
    elif need < 0 or need >= left:
        # Either every trick is needed, or the bid is lost and each trick is a point.
        want = True
    else:
        want = need > strength - 1.31

    if not trick:
        key = chances.__getitem__
        return max(chances, key=key) if want else min(chances, key=key)

    best = trick[0]
    if len(trick) == 2:
        second = trick[1]
        if second // 13 == best // 13:
            if second > best:
                best = second
        elif second // 13 == trump:
            best = second
    best_suit = best // 13
    winners = []
    losers = []
    for card in chances:
        suit = card // 13
        if (card > best) if suit == best_suit else (suit == trump):
            winners.append(card)
        else:
            losers.append(card)

    key = chances.__getitem__
    if want:
        if not winners:
            return min(losers, key=key)
        # Last to play: win as cheaply as possible. Otherwise make it stick.
        return min(winners, key=key) if len(trick) == 2 else max(winners, key=key)
    if losers:
        return max(losers, key=key)
    # Forced to beat what's there: hope to be beaten, or spend a high card.
    return max(winners, key=key) if len(trick) == 2 else min(winners, key=key)


def play_out(
    hands: list[int],
    bids: Sequence[int],
    won: list[int],
    trump: int,
    leader: int,
    trick: list[int],
    unseen: list[int],
) -> list[int]:
    """Finish a hand with everyone playing `choose_card`. Changes its arguments
    and returns the tricks each player ends with."""
    while True:
        if len(trick) == 3:
            best = trick[0]
            taker = leader
            for i in (1, 2):
                card = trick[i]
                if card // 13 == best // 13:
                    if card > best:
                        best = card
                        taker = (leader + i) % 3
                elif card // 13 == trump:
                    best = card
                    taker = (leader + i) % 3
            won[taker] += 1
            leader = taker
            trick = []
        seat = (leader + len(trick)) % 3
        if not hands[seat]:
            return won
        card = choose_card(hands[seat], trick, trump, bids[seat] - won[seat], unseen[seat])
        gone = ~(1 << card)
        hands[seat] &= gone
        unseen[0] &= gone
        unseen[1] &= gone
        unseen[2] &= gone
        trick.append(card)


def unseen_by(hand: int, discards: int, played: int) -> int:
    return FULL_DECK & ~(hand | discards | played)


__all__ = [
    "choose_bid",
    "choose_card",
    "estimate_tricks",
    "play_out",
    "rank_bids",
    "unseen_by",
]
