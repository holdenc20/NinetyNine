"""Cards are the integers 0-51 and sets of cards are 52-bit masks.

``card // 13`` is the suit and ``card % 13`` the rank (0 is the two, 12 the
ace). The suit's index is also what a card of that suit is worth in a bid:
diamonds 0, spades 1, hearts 2, clubs 3.
"""

from __future__ import annotations

from collections.abc import Iterable

SUITS = "♦♠♥♣"
SUIT_NAMES = ("diamonds", "spades", "hearts", "clubs")
SUIT_LETTERS = "DSHC"
RANKS = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A")

NUM_CARDS = 52
RANKS_PER_SUIT = 13
FULL_DECK = (1 << NUM_CARDS) - 1
SUIT_MASKS = tuple(0x1FFF << (13 * suit) for suit in range(4))


def suit_of(card: int) -> int:
    return card // 13


def rank_of(card: int) -> int:
    return card % 13


def mask_of(cards: Iterable[int]) -> int:
    mask = 0
    for card in cards:
        mask |= 1 << card
    return mask


def cards_in(mask: int) -> list[int]:
    """The cards in a mask, lowest first."""
    cards = []
    while mask:
        low = mask & -mask
        cards.append(low.bit_length() - 1)
        mask ^= low
    return cards


def count(mask: int) -> int:
    return bin(mask).count("1")


def card_name(card: int) -> str:
    """A card as people write it, such as ``10♥``."""
    return RANKS[card % 13] + SUITS[card // 13]


def parse_card(text: str) -> int:
    """Read a card typed as ``10H``, ``th``, ``Q♠`` or ``qs``."""
    text = text.strip().upper()
    if len(text) < 2:
        raise ValueError(f"{text!r} is not a card")
    rank, suit = text[:-1], text[-1]
    if rank == "T":
        rank = "10"
    suit_index = SUIT_LETTERS.find(suit)
    if suit_index < 0:
        suit_index = SUITS.find(suit)
    if rank not in RANKS or suit_index < 0:
        raise ValueError(f"{text!r} is not a card")
    return suit_index * 13 + RANKS.index(rank)
