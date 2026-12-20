"""Fit what each card is worth when bidding (the tables in bots/strategy.py).

Plays hands where one player sets aside three random cards, then regresses the
tricks they took on the cards they kept and the bid they were stuck with. The
estimate is the bid at which the expected tricks equal the bid itself. Needs
numpy. Run from the repository root:

    python tools/fit_bidding.py --hands 150000
"""

from __future__ import annotations

import argparse
import random

import numpy as np

from ninetynine.bots import strategy
from ninetynine.cards import cards_in
from ninetynine.game import Hand, Phase, bid_value


def sample(rng: random.Random) -> tuple[np.ndarray, int]:
    hand = Hand.deal(rng, rng.randrange(3))
    hand.bid(0, rng.sample(cards_in(hand.hands[0]), 3))
    for seat in (1, 2):
        hand.bid(seat, strategy.choose_bid(hand.hands[seat], hand.trump))
    row = np.zeros(28)
    for card in cards_in(hand.hands[0]):
        row[card % 13 + (0 if card // 13 == hand.trump else 13)] += 1
    row[26] = 1
    row[27] = bid_value(hand.discards[0])
    while hand.phase is Phase.PLAYING:
        seat = hand.turn
        view = hand.view(seat)
        need = view.bid - view.won[seat]
        hand.play(seat, strategy.choose_card(view.hand, view.trick, view.trump, need, view.unseen))
    return row, hand.won[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hands", type=int, default=150_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    rows, won = zip(*(sample(rng) for _ in range(args.hands)))
    x, y = np.array(rows), np.array(won, dtype=float)
    # A light ridge settles the one dependency: the ten cards always sum to ten.
    weights = np.linalg.solve(x.T @ x + 1e-3 * np.eye(28), x.T @ y)
    weights = weights / (1 - weights[27])
    # Rolled into the cards, since ten are always kept.
    per_card = weights[:26] + weights[26] / 10

    def show(values: np.ndarray) -> str:
        return "(" + ", ".join(f"{v:.2f}" for v in values) + ")"

    print("TRUMP_WORTH =", show(per_card[:13]))
    print("PLAIN_WORTH =", show(per_card[13:]))


if __name__ == "__main__":
    main()
