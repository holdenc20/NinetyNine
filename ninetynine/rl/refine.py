"""Make a trained network stronger by playing millions of hands against itself.

`train` teaches a network what each card is worth. This starts from one of those
and adjusts the choices directly (proximal policy optimization): after each batch
of hands, choices that did better than expected become likelier. Half the tables
also seat the easy and medium bots and the network it started from, so it learns
to beat other styles and not only its own.

python -m ninetynine refine --start runs/mine/best.bin --out runs/refined
"""

from __future__ import annotations

import argparse
import copy
import csv
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from ..bots.learned import NUM_FEATURES, Network
from ..cards import NUM_CARDS
from ..game import BID_CARDS, NUM_PLAYERS, NUM_TRICKS
from .batch import NUM_DECISIONS, Greedy, Player, RulesOfThumb, Tables, compare
from .learner import DQN

REWARD_SCALE = 15.0
# A network from `train` gives values near -1 to 1. Scaled up, they work as how
# much more often to choose one card than another. A refined network already does,
# so refine one from `train`, not one of these.
SHARPNESS = 30.0


@dataclass
class Config:
    hands: int = 20_000_000
    tables: int = 8192
    batch: int = 16384
    passes: int = 2
    lr: float = 5e-4
    final_lr: float = 5e-5
    # How strongly to keep trying other cards, at the start and at the end.
    curiosity: float = 0.03
    final_curiosity: float = 0.002
    # How far a choice's result is judged by later expectations, or by the score.
    trace: float = 0.95
    clip: float = 0.2
    # Batches for the critic to learn what to expect before the player changes.
    warmup: int = 15
    seed: int = 0
    evaluate_every: int = 1_000_000


class Critic(nn.Module):
    """Guesses a player's result from what that player knows."""

    def __init__(self, hidden: int = 512) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(NUM_FEATURES, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.layers(x)
        return out[:, 0]


@dataclass
class Play:
    """One batch of finished hands. Everything is decisions by tables by seats."""

    features: Tensor
    legal: Tensor
    cards: Tensor
    chances: Tensor
    expected: Tensor
    # Whether the network being trained was in the seat: tables by seats.
    learning: Tensor
    rewards: Tensor


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load(path: Path, sharpness: float = 1.0) -> DQN:
    """A saved network, ready to train."""
    layers = Network.load(path).layers
    model = DQN(len(layers[0][1]), len(layers))
    with torch.no_grad():
        for linear, (weights, biases) in zip(model.linears, layers):
            assert isinstance(linear, nn.Linear)
            linear.weight.copy_(torch.tensor(weights).view_as(linear.weight))
            linear.bias.copy_(torch.tensor(biases))
        last = model.linears[-1]
        assert isinstance(last, nn.Linear)
        last.weight.mul_(sharpness)
        last.bias.mul_(sharpness)
    return model


def log_chances(model: nn.Module, features: Tensor, legal: Tensor) -> Tensor:
    liking: Tensor = model(features.float())
    return liking.masked_fill(~legal, -1e9).log_softmax(1)


@torch.no_grad()
def play(
    model: nn.Module, critic: nn.Module, count: int, other: Player | None, at: torch.device
) -> Play:
    """Play ``count`` hands, with ``other`` in one or two seats at half the tables."""
    tables = Tables.deal(count, at)
    learning = torch.ones(count, NUM_PLAYERS, dtype=torch.bool, device=at)
    if other is not None:
        half = count // 2
        order = torch.rand(half, NUM_PLAYERS, device=at).argsort(1)
        two = torch.rand(half, 1, device=at) < 0.5
        learning[:half] = (order == 0) | ((order == 1) & two)
    shape = (NUM_DECISIONS, count, NUM_PLAYERS)
    done = Play(
        features=torch.zeros(*shape, NUM_FEATURES, dtype=torch.uint8, device=at),
        legal=torch.zeros(*shape, NUM_CARDS, dtype=torch.bool, device=at),
        cards=torch.zeros(shape, dtype=torch.long, device=at),
        chances=torch.zeros(shape, device=at),
        expected=torch.zeros(shape, device=at),
        learning=learning,
        rewards=torch.zeros(count, NUM_PLAYERS, device=at),
    )

    def choose(step: int, seat: Tensor) -> Tensor:
        features, legal = tables.features(seat), tables.legal(seat)
        chances = log_chances(model, features, legal)
        noise = torch.rand_like(chances).clamp(1e-10, 1 - 1e-7)
        card = (chances - (-noise.log()).log()).argmax(1)
        if other is not None:
            card = torch.where(learning[tables.rows, seat], card, other(tables, seat))
        where = (step, tables.rows, seat)
        done.features[where] = features
        done.legal[where] = legal
        done.cards[where] = card
        done.chances[where] = chances.gather(1, card[:, None])[:, 0]
        done.expected[where] = critic(features.float())
        return card

    for pick in range(BID_CARDS):
        for number in range(NUM_PLAYERS):
            seat = torch.full((count,), number, device=at)
            tables.set_aside(number, choose(pick, seat))
    for trick in range(NUM_TRICKS):
        for _ in range(NUM_PLAYERS):
            tables.play(choose(BID_CARDS + trick, tables.turn))
    done.rewards = tables.edges() / REWARD_SCALE
    return done


def advantages(expected: Tensor, rewards: Tensor, trace: float) -> Tensor:
    """How much better each choice turned out than the critic expected."""
    out = torch.zeros_like(expected)
    later = torch.zeros_like(rewards)
    for step in reversed(range(len(expected))):
        following = expected[step + 1] if step + 1 < len(expected) else rewards
        later = following - expected[step] + trace * later
        out[step] = later
    return out


class Refiner:
    def __init__(self, model: DQN, config: Config, at: torch.device) -> None:
        self.model, self.config, self.at = model.to(at), config, at
        self.critic = Critic().to(at)
        self.parameters = [*self.model.parameters(), *self.critic.parameters()]
        self.optimizer = torch.optim.Adam(self.parameters, lr=config.lr, eps=1e-5)
        self.batches = 0

    def learn(self, done: Play, curiosity: float) -> None:
        config = self.config
        gain = advantages(done.expected, done.rewards, config.trace)
        target = (gain + done.expected).flatten()
        mine = done.learning.expand(gain.shape).flatten().nonzero()[:, 0]
        gain = gain.flatten()
        gain = (gain - gain[mine].mean()) / gain[mine].std().clamp(min=1e-6)
        features, legal = done.features.flatten(0, 2), done.legal.flatten(0, 2)
        cards, before = done.cards.flatten(), done.chances.flatten()
        for _ in range(config.passes):
            order = mine[torch.randperm(len(mine), device=self.at)]
            for i in torch.split(order, config.batch):
                error = (self.critic(features[i].float()) - target[i]).pow(2).mean()
                loss = 0.5 * error
                if self.batches >= config.warmup:
                    chances = log_chances(self.model, features[i], legal[i])
                    ratio = (chances.gather(1, cards[i][:, None])[:, 0] - before[i]).exp()
                    limited = ratio.clamp(1 - config.clip, 1 + config.clip)
                    spread = -(chances.exp() * chances.masked_fill(~legal[i], 0)).sum(1).mean()
                    loss = loss - torch.min(ratio * gain[i], limited * gain[i]).mean()
                    loss = loss - curiosity * spread
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.optimizer.step()
        self.batches += 1


def refine(start: Path, config: Config, out: Path) -> Network:
    """Improve the network in ``start``, saving it and a log of progress in ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    at = device()
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)
    original = Greedy(load(start).to(at))
    medium = RulesOfThumb()
    others: list[Player] = [medium, RulesOfThumb(careless=True), original]
    refiner = Refiner(load(start, SHARPNESS), config, at)
    hands, next_evaluation = 0, config.evaluate_every
    started = time.monotonic()
    with (out / "progress.csv").open("w", newline="") as file:
        log = csv.writer(file)
        log.writerow(["hands", "seconds", "against_start", "against_medium", "error"])
        while hands < config.hands:
            done = min(hands / config.hands, 1.0)
            for group in refiner.optimizer.param_groups:
                group["lr"] = config.lr * (config.final_lr / config.lr) ** done
            curiosity = config.curiosity * (config.final_curiosity / config.curiosity) ** done
            games = play(refiner.model, refiner.critic, config.tables, rng.choice(others), at)
            refiner.learn(games, curiosity)
            hands += config.tables
            if hands >= min(next_evaluation, config.hands):
                next_evaluation += config.evaluate_every
                player = Greedy(refiner.model)
                edge, error = compare(player, original, 4096, at, seed=hands)
                against_medium, _ = compare(player, medium, 4096, at, seed=hands)
                seconds = time.monotonic() - started
                log.writerow(
                    [
                        hands,
                        f"{seconds:.0f}",
                        f"{edge:.3f}",
                        f"{against_medium:.3f}",
                        f"{error:.3f}",
                    ]
                )
                file.flush()
                copy.deepcopy(refiner.model).cpu().export().save(out / "latest.bin")
                print(
                    f"{hands:>9} hands  {seconds:6.0f} s  against the start {edge:+.2f}  "
                    f"against medium {against_medium:+.2f} (±{error:.2f}) points a hand",
                    flush=True,
                )
    network = refiner.model.cpu().export()
    network.save(out / "refined.bin")
    return network


def add_arguments(parser: argparse.ArgumentParser) -> None:
    defaults = Config()
    parser.add_argument("--start", type=Path, required=True, help="a network saved by train")
    parser.add_argument("--hands", type=int, default=defaults.hands)
    parser.add_argument("--tables", type=int, default=defaults.tables)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--out", type=Path, default=Path("runs/refined"))


def run(args: argparse.Namespace) -> None:
    refine(args.start, Config(hands=args.hands, tables=args.tables, seed=args.seed), args.out)
    print(f"Saved the network to {args.out / 'refined.bin'}")
