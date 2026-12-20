"""The batched tables must be the real game, and refining must make a player stronger."""

from __future__ import annotations

import csv
import random
from dataclasses import replace

import pytest
from helpers import play_and_log, referee

from ninetynine.bots import LearnedBot, MediumBot, RandomBot
from ninetynine.bots.learned import Network, encode
from ninetynine.cards import cards_in, mask_of
from ninetynine.game import Hand, Match

torch = pytest.importorskip("torch")

from ninetynine.rl import refine  # noqa: E402
from ninetynine.rl.batch import Greedy, RulesOfThumb, Tables, compare  # noqa: E402
from ninetynine.rl.learner import DQN  # noqa: E402

CPU = torch.device("cpu")


def _as_mask(row):
    return sum(1 << i for i, on in enumerate(row) if on)


def test_batched_tables_play_the_same_game():
    """Play hands both ways at once: same features, legal cards, bots and scores."""
    rng = random.Random(5)
    hands = [Hand.deal(rng, i % 3) for i in range(200)]
    tables = Tables.of(hands, CPU)
    medium, batched = MediumBot(), RulesOfThumb()

    bids = [[medium.choose_bid(hand.view(seat)) for seat in range(3)] for hand in hands]
    # Look at the batched bot's bids, then play others at half the tables.
    trial = Tables.of(hands, CPU)
    for _ in range(3):
        for seat in range(3):
            trial.set_aside(seat, batched(trial, torch.full((200,), seat)))
    for i in range(200):
        for seat in range(3):
            assert _as_mask(trial.discards[i, seat].tolist()) == mask_of(bids[i][seat])
            if i % 2:
                bids[i][seat] = tuple(rng.sample(cards_in(hands[i].hands[seat]), 3))

    for pick in range(3):
        for seat in range(3):
            features = tables.features(torch.full((200,), seat)).tolist()
            for i, hand in enumerate(hands):
                aside = mask_of(bids[i][seat][:pick])
                view = hand.view(seat)
                view = replace(view, hand=view.hand & ~aside, discards=aside)
                assert _as_mask(features[i]) == encode(view)
            tables.set_aside(seat, torch.tensor([bid[seat][pick] for bid in bids]))
    for i, hand in enumerate(hands):
        for seat in range(3):
            hand.bid(seat, bids[i][seat])

    for _ in range(30):
        turn = tables.turn
        features, legal = tables.features(turn).tolist(), tables.legal(turn).tolist()
        advice = batched(tables, turn).tolist()
        played = []
        for i, hand in enumerate(hands):
            view = hand.view(hand.turn)
            assert turn[i] == hand.turn
            assert _as_mask(features[i]) == encode(view)
            assert _as_mask(legal[i]) == view.legal
            assert advice[i] == medium.choose_card(view)
            card = advice[i] if rng.random() < 0.7 else rng.choice(cards_in(view.legal))
            hand.play(hand.turn, card)
            played.append(card)
        tables.play(torch.tensor(played))
    assert tables.scores().tolist() == [list(hand.scores()) for hand in hands]


def test_an_advantage_is_the_result_less_what_was_expected():
    rewards = torch.tensor([[2.0, -1.0, -1.0]])
    expected = torch.tensor([[[0.5, 0.0, 0.0]], [[1.0, 0.0, -2.0]]])
    # Judged by the score alone, every choice shares the hand's result.
    assert torch.equal(refine.advantages(expected, rewards, 1.0), rewards - expected)
    step_by_step = refine.advantages(expected, rewards, 0.0)
    assert step_by_step[0].tolist() == [[0.5, 0.0, -2.0]]
    assert step_by_step[1].tolist() == [[1.0, -1.0, 1.0]]


def test_refining_makes_a_beginner_stronger(tmp_path, monkeypatch):
    monkeypatch.setattr(refine, "device", lambda: CPU)
    torch.manual_seed(1)
    start = tmp_path / "start.bin"
    DQN(64).export().save(start)
    config = refine.Config(
        hands=40_000, tables=1000, batch=2048, lr=2e-3, warmup=3, evaluate_every=20_000
    )
    refined = refine.refine(start, config, tmp_path / "out")
    with (tmp_path / "out" / "progress.csv").open() as file:
        assert len(list(csv.DictReader(file))) == 2

    before, after = refine.load(start), refine.load(tmp_path / "out" / "refined.bin")
    edge, error = compare(Greedy(after), Greedy(before), 3000, CPU, seed=3)
    assert edge > 5 * error, (edge, error)

    reloaded = Network.load(tmp_path / "out" / "refined.bin")
    features = encode(Hand.deal(random.Random(1), 0).view(0))
    assert reloaded.values(features) == pytest.approx(refined.values(features), abs=1e-4)
    logs, winner = play_and_log(Match(seed=1), [LearnedBot(reloaded), MediumBot(), RandomBot(1)])
    referee(logs, 100, winner)
