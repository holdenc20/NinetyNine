"""The rules: one deal (`Hand`) and a series of deals to a target (`Match`).

Every way of playing (browser, terminal, bots against each other, training)
goes through these classes, so nothing else decides what is legal.

Each player is dealt 13 cards and sets 3 aside, face down, as a bid worth the
sum of their suits (diamonds 0, spades 1, hearts 2, clubs 3). The other 10 are
played out as tricks. Taking exactly as many tricks as you bid earns a bonus,
which is larger the fewer players manage it.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum

from .cards import (
    FULL_DECK,
    NUM_CARDS,
    SUIT_MASKS,
    card_name,
    cards_in,
    count,
    mask_of,
)

NUM_PLAYERS = 3
HAND_SIZE = 13
BID_CARDS = 3
NUM_TRICKS = HAND_SIZE - BID_CARDS
MAX_BID = 3 * BID_CARDS
DEFAULT_TARGET = 100
# The bonus for making a bid, by how many players made theirs.
BONUS = {1: 30, 2: 20, 3: 10}


class IllegalMove(ValueError):
    """A move the rules don't allow. The game is unchanged when this is raised."""


class Phase(str, Enum):
    BIDDING = "bidding"
    PLAYING = "playing"
    OVER = "over"


@dataclass(frozen=True)
class Trick:
    """A finished trick. ``cards`` is in the order played, from ``leader``."""

    leader: int
    cards: tuple[int, ...]
    winner: int

    def by_player(self) -> list[tuple[int, int]]:
        return [((self.leader + i) % NUM_PLAYERS, card) for i, card in enumerate(self.cards)]


@dataclass(frozen=True)
class View:
    """What one player may know: their own cards and what is on the table.

    Bots are given this rather than the `Hand`, so they cannot see other
    players' cards or bids.
    """

    seat: int
    hand: int
    discards: int
    trump: int
    phase: Phase
    turn: int
    leader: int
    trick: tuple[int, ...]
    tricks: tuple[Trick, ...]
    won: tuple[int, ...]
    legal: int
    scores: tuple[int, ...] = (0, 0, 0)

    @property
    def bid(self) -> int:
        return bid_value(self.discards)

    @property
    def played(self) -> int:
        mask = mask_of(self.trick)
        for trick in self.tricks:
            mask |= mask_of(trick.cards)
        return mask

    @property
    def unseen(self) -> int:
        """Cards that could be anywhere: other hands, other bids or undealt."""
        return FULL_DECK & ~(self.hand | self.discards | self.played)

    def voids(self) -> list[set[int]]:
        """For each player, the suits they have shown they don't hold."""
        voids: list[set[int]] = [set() for _ in range(NUM_PLAYERS)]
        plays = [(t.leader, t.cards) for t in self.tricks] + [(self.leader, self.trick)]
        for leader, cards in plays:
            for i, card in enumerate(cards[1:], start=1):
                if card // 13 != cards[0] // 13:
                    voids[(leader + i) % NUM_PLAYERS].add(cards[0] // 13)
        return voids


def bid_value(discards: int) -> int:
    """What a mask of set-aside cards bids."""
    return sum(card // 13 for card in cards_in(discards))


def trick_winner(cards: Sequence[int], trump: int) -> int:
    """The position in ``cards`` (in the order played) that wins the trick."""
    best = 0
    for i in range(1, len(cards)):
        card, top = cards[i], cards[best]
        if card // 13 == top // 13:
            if card > top:
                best = i
        elif card // 13 == trump:
            best = i
    return best


def legal_cards(hand: int, trick: Sequence[int]) -> int:
    """The part of ``hand`` that may be played: follow suit if you can."""
    if trick:
        following = hand & SUIT_MASKS[trick[0] // 13]
        if following:
            return following
    return hand


def score_hand(bids: Sequence[int], won: Sequence[int]) -> tuple[int, ...]:
    """One point a trick, plus the bonus for everyone who made their bid."""
    made = [bid == tricks for bid, tricks in zip(bids, won)]
    bonus = BONUS.get(sum(made), 0)
    return tuple(tricks + (bonus if ok else 0) for tricks, ok in zip(won, made))


class Hand:
    """One deal, from bidding to the last trick."""

    def __init__(self, hands: Sequence[int], trump: int, leader: int) -> None:
        if len(hands) != NUM_PLAYERS or any(count(h) != HAND_SIZE for h in hands):
            raise ValueError(f"need {NUM_PLAYERS} hands of {HAND_SIZE} cards")
        if hands[0] & hands[1] or hands[0] & hands[2] or hands[1] & hands[2]:
            raise ValueError("the same card was dealt twice")
        if any(h & ~FULL_DECK for h in hands) or trump not in range(4):
            raise ValueError("no such card or suit")
        if leader not in range(NUM_PLAYERS):
            raise ValueError("no such player")
        self.hands = list(hands)
        self.dealt = tuple(hands)
        self.discards = [0] * NUM_PLAYERS
        self.trump = trump
        self.leader = leader
        self.turn = leader
        self.trick: list[int] = []
        self.tricks: list[Trick] = []
        self.won = [0] * NUM_PLAYERS
        self.phase = Phase.BIDDING

    @classmethod
    def deal(cls, rng: random.Random, leader: int) -> Hand:
        deck = rng.sample(range(NUM_CARDS), HAND_SIZE * NUM_PLAYERS)
        hands = [mask_of(deck[i * HAND_SIZE : (i + 1) * HAND_SIZE]) for i in range(NUM_PLAYERS)]
        return cls(hands, trump=rng.randrange(4), leader=leader)

    def has_bid(self, seat: int) -> bool:
        return self.discards[seat] != 0

    @property
    def bids(self) -> tuple[int, ...]:
        return tuple(bid_value(d) for d in self.discards)

    def bid(self, seat: int, cards: Iterable[int]) -> None:
        """Set three cards aside. Bids are secret, so they come in any order."""
        chosen = list(cards)
        if self.phase is not Phase.BIDDING:
            raise IllegalMove("The bidding is over.")
        if self.has_bid(seat):
            raise IllegalMove("You have already bid.")
        if len(chosen) != BID_CARDS or len(set(chosen)) != BID_CARDS:
            raise IllegalMove(f"Bid with exactly {BID_CARDS} different cards.")
        for card in chosen:
            self._check_held(seat, card)
        mask = mask_of(chosen)
        self.hands[seat] &= ~mask
        self.discards[seat] = mask
        if all(self.discards):
            self.phase = Phase.PLAYING

    def legal(self, seat: int) -> int:
        """Cards this player may act with now, as a mask. Empty if not their turn."""
        if self.phase is Phase.BIDDING:
            return 0 if self.has_bid(seat) else self.hands[seat]
        if self.phase is Phase.OVER or seat != self.turn:
            return 0
        return legal_cards(self.hands[seat], self.trick)

    def play(self, seat: int, card: int) -> Trick | None:
        """Play a card. Returns the trick if this card finished it."""
        if self.phase is Phase.BIDDING:
            raise IllegalMove("Everyone must bid before play starts.")
        if self.phase is Phase.OVER:
            raise IllegalMove("This hand is over.")
        if seat != self.turn:
            raise IllegalMove("It isn't your turn.")
        self._check_held(seat, card)
        if not legal_cards(self.hands[seat], self.trick) >> card & 1:
            raise IllegalMove("You must follow suit.")

        self.hands[seat] &= ~(1 << card)
        self.trick.append(card)
        if len(self.trick) < NUM_PLAYERS:
            self.turn = (seat + 1) % NUM_PLAYERS
            return None

        winner = (self.leader + trick_winner(self.trick, self.trump)) % NUM_PLAYERS
        trick = Trick(self.leader, tuple(self.trick), winner)
        self.tricks.append(trick)
        self.won[winner] += 1
        self.trick = []
        self.leader = self.turn = winner
        if len(self.tricks) == NUM_TRICKS:
            self.phase = Phase.OVER
        return trick

    def scores(self) -> tuple[int, ...]:
        if self.phase is not Phase.OVER:
            raise IllegalMove("The hand isn't finished.")
        return score_hand(self.bids, self.won)

    def view(self, seat: int, scores: tuple[int, ...] = (0, 0, 0)) -> View:
        return View(
            seat=seat,
            hand=self.hands[seat],
            discards=self.discards[seat],
            trump=self.trump,
            phase=self.phase,
            turn=self.turn,
            leader=self.leader,
            trick=tuple(self.trick),
            tricks=tuple(self.tricks),
            won=tuple(self.won),
            legal=self.legal(seat),
            scores=scores,
        )

    def _check_held(self, seat: int, card: int) -> None:
        # bool is an int, and True would otherwise mean the three of diamonds.
        if type(card) is not int or not 0 <= card < NUM_CARDS:
            raise IllegalMove("That isn't a card.")
        if not self.hands[seat] >> card & 1:
            raise IllegalMove(f"You don't hold {card_name(card)}.")


@dataclass(frozen=True)
class HandResult:
    trump: int
    bids: tuple[int, ...]
    won: tuple[int, ...]
    scores: tuple[int, ...]
    totals: tuple[int, ...]


class Match:
    """Hands are dealt until someone reaches the target; most points wins.

    A tie for first place is settled by playing another hand.
    """

    def __init__(self, target: int = DEFAULT_TARGET, seed: int | None = None) -> None:
        if target < 1:
            raise ValueError("the target must be at least 1")
        self.target = target
        self.rng = random.Random(seed)
        self.scores: tuple[int, ...] = (0,) * NUM_PLAYERS
        self.results: list[HandResult] = []
        self.first_leader = self.rng.randrange(NUM_PLAYERS)
        self.hand = Hand.deal(self.rng, self.first_leader)

    def bid(self, seat: int, cards: Iterable[int]) -> None:
        self.hand.bid(seat, cards)

    def play(self, seat: int, card: int) -> Trick | None:
        trick = self.hand.play(seat, card)
        if self.hand.phase is Phase.OVER:
            scores = self.hand.scores()
            self.scores = tuple(a + b for a, b in zip(self.scores, scores))
            self.results.append(
                HandResult(
                    self.hand.trump, self.hand.bids, tuple(self.hand.won), scores, self.scores
                )
            )
        return trick

    @property
    def winner(self) -> int | None:
        if self.hand.phase is not Phase.OVER:
            return None
        best = max(self.scores)
        if best < self.target or self.scores.count(best) > 1:
            return None
        return self.scores.index(best)

    def next_hand(self) -> None:
        """Deal again. The player to the left of the last first leader leads."""
        if self.hand.phase is not Phase.OVER:
            raise IllegalMove("Finish this hand first.")
        if self.winner is not None:
            raise IllegalMove("The match is over.")
        self.first_leader = (self.first_leader + 1) % NUM_PLAYERS
        self.hand = Hand.deal(self.rng, self.first_leader)

    def view(self, seat: int) -> View:
        return self.hand.view(seat, self.scores)
