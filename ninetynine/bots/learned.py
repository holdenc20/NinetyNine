"""A player that learned by self-play, and the features it sees.

The network is trained with PyTorch (see ``ninetynine.rl``) but runs here in
plain Python, so playing against it needs nothing installed. That is quick
enough because every input is 0 or 1 and few are 1: the first layer is a sum
of a few dozen rows instead of a full matrix product.
"""

from __future__ import annotations

import struct
import sys
from array import array
from collections.abc import Sequence
from dataclasses import replace
from functools import lru_cache
from operator import mul
from pathlib import Path

from ..cards import NUM_CARDS, cards_in
from ..game import BID_CARDS, NUM_PLAYERS, NUM_TRICKS, Phase, View

MODEL_FILE = Path(__file__).with_name("learned.bin")
_MAGIC = b"NN99\x01"

# Five sets of cards, then small one-hot groups.
_TRUMP = 5 * NUM_CARDS
_BIDDING = _TRUMP + 4
_NEED = _BIDDING + 1
_LEFT = _NEED + 11
_WON = _LEFT + NUM_TRICKS + 1
_VOIDS = _WON + 2 * (NUM_TRICKS + 1)
_LEADER = _VOIDS + 2 * 4
NUM_FEATURES = _LEADER + NUM_PLAYERS


def encode(view: View) -> int:
    """What a player knows, as a bit mask of the features that are on.

    Other players are described by where they sit relative to this one, so the
    same network plays any seat. While bidding, ``view.discards`` holds the
    cards set aside so far.
    """
    seat = view.seat
    bits = view.hand | view.discards << 52 | view.unseen << 104
    if view.trick:
        bits |= 1 << (156 + view.trick[0])
        if len(view.trick) > 1:
            bits |= 1 << (208 + view.trick[1])
    bits |= 1 << (_TRUMP + view.trump)
    if view.phase is Phase.BIDDING:
        bits |= 1 << _BIDDING
    # One value stands for every bid that has been overshot.
    bits |= 1 << (_NEED + 1 + max(view.bid - view.won[seat], -1))
    bits |= 1 << (_LEFT + NUM_TRICKS - len(view.tricks))
    voids = view.voids()
    for i in (1, 2):
        other = (seat + i) % NUM_PLAYERS
        bits |= 1 << (_WON + (i - 1) * (NUM_TRICKS + 1) + view.won[other])
        for suit in voids[other]:
            bits |= 1 << (_VOIDS + (i - 1) * 4 + suit)
    bits |= 1 << (_LEADER + (view.leader - seat) % NUM_PLAYERS)
    return bits


class Network:
    """A small fully connected network with ReLU between layers."""

    def __init__(self, layers: Sequence[tuple[Sequence[float], Sequence[float]]]) -> None:
        """``layers`` holds each layer's weights, one output's after another, and biases."""
        self.layers = [(list(weights), list(biases)) for weights, biases in layers]
        weights, biases = self.layers[0]
        self._hidden = len(biases)
        inputs = len(weights) // self._hidden
        self.inputs = inputs
        # The first layer is stored by input, the others by output.
        self._columns = [weights[i::inputs] for i in range(inputs)]
        self._rest = []
        for weights, biases in self.layers[1:]:
            width = len(weights) // len(biases)
            rows = [weights[i * width : (i + 1) * width] for i in range(len(biases))]
            self._rest.append(list(zip(rows, biases)))

    def values(self, features: int) -> list[float]:
        columns = [self._columns[i] for i in cards_in(features)]
        x = [sum(column) for column in zip(self.layers[0][1], *columns)]
        for layer in self._rest:
            x = [v if v > 0 else 0.0 for v in x]
            x = [sum(map(mul, row, x)) + bias for row, bias in layer]
        return x

    def best(self, features: int, legal: int) -> int:
        """The legal action with the highest value."""
        values = self.values(features)
        return max(cards_in(legal), key=values.__getitem__)

    def save(self, path: Path) -> None:
        sizes = [self.inputs] + [len(biases) for _, biases in self.layers]
        with path.open("wb") as file:
            file.write(_MAGIC + struct.pack(f"<B{len(sizes)}I", len(sizes), *sizes))
            for weights, biases in self.layers:
                for values in (weights, biases):
                    data = array("f", values)
                    if sys.byteorder == "big":
                        data.byteswap()
                    file.write(data.tobytes())

    @classmethod
    def load(cls, path: Path) -> Network:
        data = path.read_bytes()
        if not data.startswith(_MAGIC):
            raise ValueError(f"{path} is not a Ninety-Nine network")
        at = len(_MAGIC)
        count = data[at]
        sizes = struct.unpack_from(f"<{count}I", data, at + 1)
        at += 1 + 4 * count
        expected = at + sum(4 * (a + 1) * b for a, b in zip(sizes, sizes[1:]))
        if len(data) != expected or sizes[0] != NUM_FEATURES or sizes[-1] != NUM_CARDS:
            raise ValueError(f"{path} doesn't fit this version of the game")
        layers = []
        for before, after in zip(sizes, sizes[1:]):
            parts = []
            for length in (before * after, after):
                values = array("f", data[at : at + 4 * length])
                if sys.byteorder == "big":
                    values.byteswap()
                parts.append(values)
                at += 4 * length
            layers.append((parts[0], parts[1]))
        return cls(layers)


class LearnedBot:
    def __init__(self, network: Network) -> None:
        self.network = network

    @classmethod
    def shipped(cls) -> LearnedBot:
        """The trained player that comes with the game."""
        return cls(_shipped_network())

    def choose_bid(self, view: View) -> tuple[int, ...]:
        chosen: list[int] = []
        for _ in range(BID_CARDS):
            card = self.network.best(encode(view), view.hand)
            chosen.append(card)
            view = replace(view, hand=view.hand & ~(1 << card), discards=view.discards | 1 << card)
        return tuple(chosen)

    def choose_card(self, view: View) -> int:
        return self.network.best(encode(view), view.legal)


@lru_cache(maxsize=1)
def _shipped_network() -> Network:
    return Network.load(MODEL_FILE)
