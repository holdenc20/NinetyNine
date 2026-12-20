"""Double DQN with a replay memory and n-step returns."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor, nn

from ..bots.learned import NUM_FEATURES, Network
from ..cards import NUM_CARDS
from .env import PACKED_BYTES, Bits, unpack


class DQN(nn.Module):
    """Maps what a player knows to the value of each of the 52 cards."""

    def __init__(self, hidden: int = 256, layers: int = 3) -> None:
        super().__init__()
        sizes = [NUM_FEATURES] + [hidden] * (layers - 1) + [NUM_CARDS]
        self.linears = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))

    def forward(self, x: Tensor) -> Tensor:
        for linear in self.linears[:-1]:
            x = torch.relu(linear(x))
        out: Tensor = self.linears[-1](x)
        return out

    def export(self) -> Network:
        """The same network in the form the game plays with."""
        return Network(
            [
                (p.weight.detach().flatten().tolist(), p.bias.detach().tolist())
                for p in self.linears
                if isinstance(p, nn.Linear)
            ]
        )


def masks_to_bool(masks: npt.NDArray[np.int64]) -> npt.NDArray[np.bool_]:
    """Card masks, as 64-bit integers, to rows of 52 booleans."""
    return (masks[:, None] >> np.arange(NUM_CARDS, dtype=np.int64) & 1).astype(bool)


def masked_best(values: Tensor, legal: Tensor) -> Tensor:
    return values.masked_fill(~legal, -torch.inf).argmax(dim=1)


class ExponentialSchedule:
    """Decays from ``start`` to ``end`` over ``steps``, then stays there."""

    def __init__(self, start: float, end: float, steps: int) -> None:
        if start <= 0 or end <= 0 or steps < 1:
            raise ValueError("the schedule needs positive values and at least one step")
        self.start, self.end, self.steps = start, end, steps

    def value(self, step: int) -> float:
        done = min(max(step / self.steps, 0.0), 1.0)
        return self.start * math.exp(math.log(self.end / self.start) * done)


@dataclass
class Batch:
    states: Tensor
    actions: Tensor
    returns: Tensor
    next_states: Tensor
    next_legal: Tensor
    done: Tensor


class ReplayMemory:
    """A ring of transitions. States are stored as bits, so it stays small."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.states = np.zeros((capacity, PACKED_BYTES), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.returns = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, PACKED_BYTES), dtype=np.uint8)
        self.next_legal = np.zeros(capacity, dtype=np.int64)
        self.done = np.zeros(capacity, dtype=bool)
        self.size = 0
        self._at = 0

    def add(
        self,
        state: Bits,
        action: int,
        ret: float,
        next_state: Bits | None,
        next_legal: int,
    ) -> None:
        """Store a transition. ``next_state`` is None when the hand ended."""
        i = self._at
        self.states[i] = state
        self.actions[i] = action
        self.returns[i] = ret
        self.next_states[i] = 0 if next_state is None else next_state
        self.next_legal[i] = next_legal
        self.done[i] = next_state is None
        self._at = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, rng: np.random.Generator, size: int) -> Batch:
        i = rng.integers(self.size, size=size)
        return Batch(
            states=torch.from_numpy(unpack(self.states[i])).float(),
            actions=torch.from_numpy(self.actions[i]),
            returns=torch.from_numpy(self.returns[i]),
            next_states=torch.from_numpy(unpack(self.next_states[i])).float(),
            next_legal=torch.from_numpy(masks_to_bool(self.next_legal[i])),
            done=torch.from_numpy(self.done[i]),
        )


class Learner:
    def __init__(self, hidden: int = 256, lr: float = 5e-4, tau: float = 0.005) -> None:
        self.model = DQN(hidden)
        self.target = copy.deepcopy(self.model).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.tau = tau

    def targets(self, batch: Batch) -> Tensor:
        """The return, plus the value of the best legal card where it was cut short.

        The online network picks that card and the slower target network values
        it. Hands pay out only at the end, so nothing is discounted.
        """
        with torch.no_grad():
            # A finished hand has no legal cards; the value found there is dropped.
            best = masked_best(self.model(batch.next_states), batch.next_legal)
            value = self.target(batch.next_states).gather(1, best[:, None]).squeeze(1)
            return batch.returns + torch.where(batch.done, torch.zeros_like(value), value)

    def update(self, batch: Batch) -> float:
        values = self.model(batch.states).gather(1, batch.actions[:, None]).squeeze(1)
        loss = nn.functional.smooth_l1_loss(values, self.targets(batch))
        self.optimizer.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
        self.optimizer.step()
        with torch.no_grad():
            for slow, fast in zip(self.target.parameters(), self.model.parameters()):
                slow.lerp_(fast, self.tau)
        return loss.item()
