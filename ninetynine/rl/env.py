"""A Gymnasium environment: one learner against two bots, one hand an episode."""

from __future__ import annotations

import random
from typing import Any

import gymnasium as gym
import numpy as np
import numpy.typing as npt
from gymnasium import spaces

from ..bots import Bot, make_bot
from ..bots.learned import NUM_FEATURES
from ..cards import NUM_CARDS
from ..game import NUM_PLAYERS, Hand, Phase
from .table import Table


class NinetyNineEnv(gym.Env[npt.NDArray[np.int8], np.int64]):
    """Actions are cards: three to bid with, then ten to play.

    ``info["action_mask"]`` marks the legal ones. An illegal action ends the
    episode with a reward of -1 rather than being ignored, so it can't be
    mistaken for a move that worked.
    """

    metadata = {"render_modes": []}  # noqa: RUF012  (Gymnasium declares it this way)

    def __init__(self, opponents: str = "medium") -> None:
        self.observation_space = spaces.MultiBinary(NUM_FEATURES)
        self.action_space = spaces.Discrete(NUM_CARDS)
        self.opponents = opponents
        self.table: Table | None = None
        self.learner = 0
        self._bots: list[Bot] = []

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[npt.NDArray[np.int8], dict[str, Any]]:
        super().reset(seed=seed)
        rng = random.Random(int(self.np_random.integers(2**32)))
        self.learner = rng.randrange(NUM_PLAYERS)
        self._bots = [make_bot(self.opponents, rng.randrange(2**32)) for _ in range(NUM_PLAYERS)]
        hand = Hand.deal(rng, rng.randrange(NUM_PLAYERS))
        for seat in range(NUM_PLAYERS):
            if seat != self.learner:
                hand.bid(seat, self._bots[seat].choose_bid(hand.view(seat)))
        self.table = Table(hand)
        return self._observation(), self._info()

    def step(self, action: Any) -> tuple[npt.NDArray[np.int8], float, bool, bool, dict[str, Any]]:
        table = self.table
        if table is None or table.done:
            raise RuntimeError("call reset() first")
        card = int(action)
        if not 0 <= card < NUM_CARDS or not table.legal >> card & 1:
            observation, info = self._observation(), self._info()
            self.table = None
            return observation, -1.0, True, False, {**info, "illegal": True}
        table.act(card)
        hand = table.hand
        while hand.phase is Phase.PLAYING and hand.turn != self.learner:
            seat = hand.turn
            hand.play(seat, self._bots[seat].choose_card(hand.view(seat)))
        reward = table.rewards()[self.learner] if table.done else 0.0
        return self._observation(), reward, table.done, False, self._info()

    def _observation(self) -> npt.NDArray[np.int8]:
        assert self.table is not None
        row: npt.NDArray[np.int8] = unpack(pack(self.table.observe(self.learner)))[0].astype(
            np.int8
        )
        return row

    def _info(self) -> dict[str, Any]:
        assert self.table is not None
        legal = 0 if self.table.done else self.table.legal
        mask = np.array([legal >> card & 1 for card in range(NUM_CARDS)], dtype=np.int8)
        info: dict[str, Any] = {"action_mask": mask}
        if self.table.done:
            info["scores"] = self.table.hand.scores()
            info["learner"] = self.learner
        return info


Bits = npt.NDArray[np.uint8]
PACKED_BYTES = (NUM_FEATURES + 7) // 8


def pack(features: int) -> Bits:
    return np.frombuffer(features.to_bytes(PACKED_BYTES, "little"), dtype=np.uint8)


def unpack(packed: Bits) -> Bits:
    """Packed features, one row each, as rows of 0s and 1s."""
    packed = np.atleast_2d(packed)
    return np.unpackbits(packed, axis=1, count=NUM_FEATURES, bitorder="little")
