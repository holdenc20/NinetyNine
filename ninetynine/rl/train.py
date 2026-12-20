"""Train on many hands at once, played by the network and by the medium bot.

Left to itself a beginner seldom makes a bid, so it sees little worth learning.
Giving the medium bot some of the seats shows it sensible positions, and
Q-learning can learn from another player's moves as well as from its own.

python -m ninetynine train --hands 1200000 --out runs/mine
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..arena import compare
from ..bots import LearnedBot, make_bot
from ..bots.learned import Network
from ..cards import cards_in
from ..game import NUM_PLAYERS, Hand
from .env import Bits, pack, unpack
from .learner import ExponentialSchedule, Learner, ReplayMemory, masked_best, masks_to_bool
from .table import Table


@dataclass
class Config:
    hands: int = 1_200_000
    tables: int = 256
    batch: int = 1024
    # Learner updates for each round of one card at every table.
    updates: int = 2
    memory: int = 1_000_000
    warmup: int = 20_000
    hidden: int = 256
    lr: float = 5e-4
    final_lr: float = 5e-5
    # How many of a player's own decisions to look ahead before relying on the
    # target network. 13 or more waits for the result of the hand.
    n_step: int = 1
    # The share of seats played by the medium bot, at the start and at the end.
    teacher: float = 0.6
    final_teacher: float = 0.2
    epsilon: float = 0.3
    final_epsilon: float = 0.03
    seed: int = 0
    evaluate_every: int = 60_000
    evaluate_deals: int = 300


Step = tuple[Bits, int, int]  # features, legal cards, card chosen


@dataclass
class Seat:
    """One player in a hand: who is playing, and their decisions so far."""

    taught: bool
    steps: list[Step] = field(default_factory=list)


def record(memory: ReplayMemory, steps: list[Step], reward: float, n_step: int) -> None:
    """Store one player's finished hand.

    Each player's next state is their own next decision, and the reward is
    their own result.
    """
    for i, (state, _, card) in enumerate(steps):
        if i + n_step < len(steps):
            next_state, next_legal, _ = steps[i + n_step]
            memory.add(state, card, 0.0, next_state, next_legal)
        else:
            memory.add(state, card, reward, None, 0)


class Practice:
    """Many hands in progress, advanced a card at a time so that the network
    can value them all in one batch."""

    def __init__(
        self, tables: int, memory: ReplayMemory, n_step: int, seed: int, teacher: float = 0.0
    ) -> None:
        self.rng = random.Random(seed)
        self.memory = memory
        self.n_step = n_step
        self.teacher = teacher
        self.finished = 0
        # The network's own bids, and how many it made.
        self.bids = 0
        self.made = 0
        self.tables = [self._deal() for _ in range(tables)]
        self.seats = [self._seats() for _ in range(tables)]

    def _deal(self) -> Table:
        return Table(Hand.deal(self.rng, self.rng.randrange(NUM_PLAYERS)))

    def _seats(self) -> list[Seat]:
        return [Seat(self.rng.random() < self.teacher) for _ in range(NUM_PLAYERS)]

    def advance(self, learner: Learner, epsilon: float) -> None:
        states = np.stack([pack(table.observe()) for table in self.tables])
        legal = [table.legal for table in self.tables]
        with torch.no_grad():
            values = learner.model(torch.from_numpy(unpack(states)).float())
            allowed = torch.from_numpy(masks_to_bool(np.array(legal, dtype=np.int64)))
            chosen = masked_best(values, allowed).tolist()
        for i, table in enumerate(self.tables):
            seat = self.seats[i][table.seat]
            if seat.taught:
                card = table.advice()
            elif self.rng.random() < epsilon:
                card = self.rng.choice(cards_in(legal[i]))
            else:
                card = chosen[i]
            seat.steps.append((states[i], legal[i], card))
            table.act(card)
            if table.done:
                self._finish(i)

    def _finish(self, i: int) -> None:
        table = self.tables[i]
        for number, (seat, reward) in enumerate(zip(self.seats[i], table.rewards())):
            record(self.memory, seat.steps, reward, self.n_step)
            if not seat.taught:
                self.bids += 1
                self.made += table.hand.bids[number] == table.hand.won[number]
        self.finished += 1
        self.tables[i] = self._deal()
        self.seats[i] = self._seats()


def train(config: Config, out: Path) -> Network:
    """Train a network, saving the best so far and a log of progress in ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    sampler = np.random.default_rng(config.seed)
    learner = Learner(config.hidden, config.lr)
    memory = ReplayMemory(config.memory)
    play = Practice(config.tables, memory, config.n_step, config.seed, config.teacher)
    # Explore for the first half, then refine.
    epsilon = ExponentialSchedule(config.epsilon, config.final_epsilon, max(config.hands // 2, 1))
    rate = ExponentialSchedule(config.lr, config.final_lr, max(config.hands, 1))
    best, best_edge = learner.model.export(), float("-inf")
    next_evaluation = config.evaluate_every
    made_before = bids_before = 0
    losses: list[float] = []
    started = time.monotonic()

    with (out / "progress.csv").open("w", newline="") as file:
        log = csv.writer(file)
        log.writerow(["hands", "seconds", "loss", "bids_made", "edge", "edge_error"])
        while play.finished < config.hands:
            done = min(play.finished / config.hands, 1.0)
            play.teacher = config.teacher + (config.final_teacher - config.teacher) * done
            play.advance(learner, epsilon.value(play.finished))
            if memory.size >= min(config.warmup, config.memory):
                for group in learner.optimizer.param_groups:
                    group["lr"] = rate.value(play.finished)
                for _ in range(config.updates):
                    losses.append(learner.update(memory.sample(sampler, config.batch)))
            if play.finished >= min(next_evaluation, config.hands):
                next_evaluation += config.evaluate_every
                network = learner.model.export()
                network.save(out / "latest.bin")
                # The same deals every time, so evaluations can be compared.
                tally = compare(LearnedBot(network), make_bot("medium"), config.evaluate_deals, 99)
                if tally.edge > best_edge:
                    best, best_edge = network, tally.edge
                    best.save(out / "best.bin")
                loss = sum(losses) / len(losses) if losses else float("nan")
                made = (play.made - made_before) / max(play.bids - bids_before, 1)
                bids_before, made_before = play.bids, play.made
                losses = []
                seconds = time.monotonic() - started
                log.writerow(
                    [
                        play.finished,
                        f"{seconds:.0f}",
                        f"{loss:.5f}",
                        f"{made:.4f}",
                        f"{tally.edge:.3f}",
                        f"{tally.edge_error:.3f}",
                    ]
                )
                file.flush()
                print(
                    f"{play.finished:>8} hands  {seconds:6.0f} s  loss {loss:.4f}  "
                    f"bids made {made:.0%}  against medium {tally.edge:+.2f} "
                    f"(±{tally.edge_error:.2f}) points a hand",
                    flush=True,
                )
    return best


def add_arguments(parser: argparse.ArgumentParser) -> None:
    defaults = Config()
    parser.add_argument("--hands", type=int, default=defaults.hands)
    parser.add_argument("--hidden", type=int, default=defaults.hidden)
    parser.add_argument("--updates", type=int, default=defaults.updates)
    parser.add_argument("--n-step", type=int, default=defaults.n_step)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--out", type=Path, default=Path("runs/latest"))


def run(args: argparse.Namespace) -> None:
    config = Config(
        hands=args.hands,
        hidden=args.hidden,
        updates=args.updates,
        n_step=args.n_step,
        seed=args.seed,
    )
    train(config, args.out)
    print(f"Saved the best network to {args.out / 'best.bin'}")
