"""Thousands of hands at once, as tensors, so a graphics card can play them.

Every table moves in step: three rounds of setting a card aside, then thirty
cards. The rules are `game.py`'s and the features are `learned.py`'s, written
again for whole batches; the tests play both side by side to keep them the same.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from typing import Protocol

import torch
from torch import Tensor

from ..bots import strategy
from ..bots.learned import NUM_FEATURES
from ..cards import NUM_CARDS
from ..game import BID_CARDS, BONUS, HAND_SIZE, NUM_PLAYERS, NUM_TRICKS, Hand

NUM_DECISIONS = BID_CARDS + NUM_TRICKS
_MARGIN = 1.31  # As in strategy.choose_card.


class Tables:
    """``count`` hands in progress. Players are numbered by seat."""

    def __init__(self, hands: Tensor, trump: Tensor, leader: Tensor) -> None:
        """``hands`` is true where a seat holds a card: tables by seats by cards."""
        self.count = len(hands)
        self.device = hands.device
        self.hands, self.trump, self.leader = hands.clone(), trump, leader.clone()
        self.discards = torch.zeros_like(hands)
        self.played = torch.zeros_like(hands)
        self.won = torch.zeros(self.count, NUM_PLAYERS, dtype=torch.long, device=self.device)
        self.voids = torch.zeros(self.count, NUM_PLAYERS, 4, dtype=torch.bool, device=self.device)
        self.trick: list[Tensor] = []
        self.tricks = 0
        self.picks = 0
        self.rows = torch.arange(self.count, device=self.device)
        self.cards = torch.arange(NUM_CARDS, device=self.device)
        self.suits = self.cards // 13
        self.trumps = self.suits == trump[:, None]

    @classmethod
    def deal(cls, count: int, device: torch.device) -> Tables:
        order = torch.rand(count, NUM_CARDS, device=device).argsort(1)
        dealt = order[:, : HAND_SIZE * NUM_PLAYERS].view(count, NUM_PLAYERS, HAND_SIZE)
        hands = torch.zeros(count, NUM_PLAYERS, NUM_CARDS, dtype=torch.bool, device=device)
        hands.scatter_(2, dealt, True)
        trump = torch.randint(4, (count,), device=device)
        return cls(hands, trump, torch.randint(NUM_PLAYERS, (count,), device=device))

    @classmethod
    def of(cls, hands: Sequence[Hand], device: torch.device) -> Tables:
        """The same deals as these hands, which nobody has bid on yet."""
        held = [[[m >> c & 1 for c in range(NUM_CARDS)] for m in hand.dealt] for hand in hands]
        return cls(
            torch.tensor(held, dtype=torch.bool, device=device),
            torch.tensor([hand.trump for hand in hands], device=device),
            torch.tensor([hand.leader for hand in hands], device=device),
        )

    @property
    def bidding(self) -> bool:
        return self.picks < BID_CARDS

    @property
    def bids(self) -> Tensor:
        total: Tensor = (self.discards * self.suits).sum(-1)
        return total

    @property
    def turn(self) -> Tensor:
        return (self.leader + len(self.trick)) % NUM_PLAYERS

    def unseen(self, seat: Tensor) -> Tensor:
        known = self.hands[self.rows, seat] | self.discards[self.rows, seat] | self.played.any(1)
        return ~known

    def legal(self, seat: Tensor) -> Tensor:
        hand = self.hands[self.rows, seat]
        if self.bidding or not self.trick:
            return hand
        following = hand & (self.suits == self.trick[0][:, None] // 13)
        return torch.where(following.any(1, keepdim=True), following, hand)

    def features(self, seat: Tensor) -> Tensor:
        """What `learned.encode` gives for each table's ``seat``, as 0s and 1s."""
        rows = self.rows
        left, right = (seat + 1) % NUM_PLAYERS, (seat + 2) % NUM_PLAYERS
        need = self.bids[rows, seat] - self.won[rows, seat]
        nobody = torch.full((self.count,), -1, device=self.device)
        trick = [*self.trick, nobody, nobody]
        remaining = torch.full((self.count,), NUM_TRICKS - self.tricks, device=self.device)
        parts = [
            self.hands[rows, seat],
            self.discards[rows, seat],
            self.unseen(seat),
            _one_hot(trick[0], NUM_CARDS),
            _one_hot(trick[1], NUM_CARDS),
            _one_hot(self.trump, 4),
            torch.full((self.count, 1), self.bidding, device=self.device),
            _one_hot(need.clamp(min=-1) + 1, 11),
            _one_hot(remaining, NUM_TRICKS + 1),
            _one_hot(self.won[rows, left], NUM_TRICKS + 1),
            _one_hot(self.won[rows, right], NUM_TRICKS + 1),
            self.voids[rows, left],
            self.voids[rows, right],
            _one_hot((self.leader - seat) % NUM_PLAYERS, NUM_PLAYERS),
        ]
        features = torch.cat([part.to(torch.uint8) for part in parts], 1)
        assert features.shape[1] == NUM_FEATURES
        return features

    def set_aside(self, seat: int, card: Tensor) -> None:
        """One card of this seat's bid. Seats go in turn, a card at a time."""
        self.hands[self.rows, seat, card] = False
        self.discards[self.rows, seat, card] = True
        if seat == NUM_PLAYERS - 1:
            self.picks += 1

    def play(self, card: Tensor) -> None:
        seat, rows = self.turn, self.rows
        self.hands[rows, seat, card] = False
        self.played[rows, seat, card] = True
        if self.trick:
            led = self.trick[0] // 13
            self.voids[rows, seat, led] |= card // 13 != led
        self.trick.append(card)
        if len(self.trick) < NUM_PLAYERS:
            return
        cards = torch.stack(self.trick, 1)
        suits = cards // 13
        power = cards % 13 + 100 * (suits == self.trump[:, None]) + 50 * (suits == suits[:, :1])
        self.leader = (self.leader + power.argmax(1)) % NUM_PLAYERS
        self.won[rows, self.leader] += 1
        self.trick = []
        self.tricks += 1

    def scores(self) -> Tensor:
        made = self.bids == self.won
        bonus = torch.tensor([0, *(BONUS[n] for n in (1, 2, 3))], device=self.device)
        return self.won + made * bonus[made.sum(1)][:, None]

    def edges(self) -> Tensor:
        """Each player's score less the average of the other two."""
        scores = self.scores().float()
        return 1.5 * scores - 0.5 * scores.sum(1, keepdim=True)


class Player(Protocol):
    """Chooses a card for one seat at every table."""

    def __call__(self, tables: Tables, seat: Tensor) -> Tensor: ...


class RulesOfThumb:
    """The medium bot, or with ``careless`` the easy one, at every table."""

    def __init__(self, careless: bool = False) -> None:
        self.careless = careless
        self._bids: dict[int, Tensor] = {}

    def __call__(self, tables: Tables, seat: Tensor) -> Tensor:
        if tables.bidding:
            # Everyone bids in step, so this is the same seat at every table.
            number = int(seat[0])
            if tables.picks == 0:
                self._bids[number] = self._bid(tables.hands[:, number], tables.trump)
            return self._bids[number][:, tables.picks]
        card = self._card(tables, seat)
        if not self.careless:
            return card
        noise = torch.rand(tables.count, NUM_CARDS, device=tables.device)
        anything = noise.masked_fill(~tables.legal(seat), -1).argmax(1)
        return torch.where(torch.rand(tables.count, device=tables.device) < 0.35, anything, card)

    def _bid(self, hands: Tensor, trump: Tensor) -> Tensor:
        device = hands.device
        cards = hands.nonzero()[:, 1].view(-1, HAND_SIZE)
        worth = torch.tensor(strategy._WORTH, device=device)[trump].gather(1, cards)
        options = torch.tensor(list(combinations(range(HAND_SIZE), BID_CARDS)), device=device)
        value = 100 * (cards // 13)[:, options].sum(-1)
        miss = (value - worth.sum(1, keepdim=True) + worth[:, options].sum(-1)).abs()
        # Ties go to the first option, as they do in rank_bids.
        order = miss * 1000 + torch.arange(len(options), device=device)
        if self.careless:
            best = (-order.float()).topk(60, dim=1).indices
            choice = torch.randint(60, (len(hands), 1), device=device)
            chosen = best.gather(1, choice)[:, 0]
        else:
            chosen = order.argmin(1)
        return cards.gather(1, options[chosen])

    def _card(self, tables: Tables, seat: Tensor) -> Tensor:
        """`strategy.choose_card` for every table."""
        hand, legal = tables.hands[tables.rows, seat], tables.legal(seat)
        unseen = tables.unseen(seat).view(-1, 4, 13).float()
        above = (unseen.flip(2).cumsum(2).flip(2) - unseen).view(-1, NUM_CARDS)
        chance = torch.where(tables.trumps, 0.92**above, 0.52 * 0.46**above)
        need = tables.bids[tables.rows, seat] - tables.won[tables.rows, seat]
        want = need > (chance * hand).sum(1) - _MARGIN
        want = (want | (need < 0) | (need >= hand.sum(1))) & (need != 0)

        # Equal chances go to the lowest card, as they do in choose_card.
        tie = tables.cards * 2e-7

        def highest(among: Tensor) -> Tensor:
            return (chance - tie).masked_fill(~among, -9).argmax(1)

        def lowest(among: Tensor) -> Tensor:
            return (-chance - tie).masked_fill(~among, -9).argmax(1)

        if not tables.trick:
            return torch.where(want, highest(legal), lowest(legal))
        best = tables.trick[0]
        last = len(tables.trick) == 2
        if last:
            second = tables.trick[1]
            same = second // 13 == best // 13
            beaten = (same & (second > best)) | (~same & (second // 13 == tables.trump))
            best = torch.where(beaten, second, best)
        beats = torch.where(
            tables.suits == best[:, None] // 13, tables.cards > best[:, None], tables.trumps
        )
        winners, losers = legal & beats, legal & ~beats
        take = torch.where(
            winners.any(1), lowest(winners) if last else highest(winners), lowest(losers)
        )
        duck = torch.where(
            losers.any(1), highest(losers), highest(winners) if last else lowest(winners)
        )
        return torch.where(want, take, duck)


class Greedy:
    """A network playing the card it likes best."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.model = model

    def __call__(self, tables: Tables, seat: Tensor) -> Tensor:
        liking: Tensor = self.model(tables.features(seat).float())
        return liking.masked_fill(~tables.legal(seat), -torch.inf).argmax(1)


@torch.no_grad()
def compare(
    player: Player, others: Player, deals: int, device: torch.device, seed: int = 0
) -> tuple[float, float]:
    """`arena.compare` for batch players: the edge and its standard error."""
    torch.manual_seed(seed)
    first = Tables.deal(deals, device)
    edges = torch.zeros(deals, device=device)
    for mine in range(NUM_PLAYERS):
        tables = Tables(first.hands, first.trump, first.leader)
        for _ in range(BID_CARDS):
            for number in range(NUM_PLAYERS):
                seat = torch.full((deals,), number, device=device)
                tables.set_aside(number, (player if number == mine else others)(tables, seat))
        for _ in range(NUM_TRICKS * NUM_PLAYERS):
            turn = tables.turn
            card = torch.where(turn == mine, player(tables, turn), others(tables, turn))
            tables.play(card)
        edges += tables.edges()[:, mine] / NUM_PLAYERS
    return edges.mean().item(), edges.std().item() / deals**0.5


def _one_hot(index: Tensor, size: int) -> Tensor:
    """Rows with one 1, or all 0s where the index is -1."""
    return index[:, None] == torch.arange(size, device=index.device)
