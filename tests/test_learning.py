"""The learning side: whole hands through the environment, and real training."""

from __future__ import annotations

import csv
import random
import warnings

import pytest
from helpers import play_and_log, referee

from ninetynine.arena import compare, play_hand
from ninetynine.bots import LearnedBot, MediumBot, RandomBot
from ninetynine.bots.learned import MODEL_FILE, NUM_FEATURES, Network
from ninetynine.cards import cards_in, mask_of
from ninetynine.game import Hand, Match

np = pytest.importorskip("numpy")
gym = pytest.importorskip("gymnasium")
torch = pytest.importorskip("torch")

from gymnasium.utils.env_checker import check_env  # noqa: E402

from ninetynine.rl.env import NinetyNineEnv, pack, unpack  # noqa: E402
from ninetynine.rl.learner import DQN, Learner, ReplayMemory  # noqa: E402
from ninetynine.rl.table import Table  # noqa: E402
from ninetynine.rl.train import Config, Practice, Seat, train  # noqa: E402


def test_the_shipped_player_beats_the_bots_it_should():
    bot = LearnedBot.shipped()
    for opponent in (RandomBot(1), MediumBot()):
        tally = compare(bot, opponent, 150, seed=5)
        assert tally.edge > 3 * tally.edge_error, (tally.edge, tally.edge_error)


def test_whole_episodes_in_the_environment():
    env = NinetyNineEnv("easy")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_env(env, skip_render_check=True)
    rng = random.Random(0)
    for episode in range(100):
        observation, info = env.reset(seed=episode)
        steps, done = 0, False
        while not done:
            assert env.observation_space.contains(observation)
            # The first 52 features are the cards in hand, so actions match them.
            assert (info["action_mask"] <= observation[:52]).all()
            card = rng.choice(list(np.flatnonzero(info["action_mask"])))
            observation, reward, done, truncated, info = env.step(card)
            steps += 1
            assert not truncated
            assert done or reward == 0
        assert steps == 13
        scores = info["scores"]
        mine = scores[info["learner"]]
        others = (sum(scores) - mine) / 2
        assert reward == pytest.approx((mine - others) / 30)
        assert not info["action_mask"].any()
        with pytest.raises(RuntimeError):
            env.step(0)


def test_an_illegal_action_ends_the_episode():
    env = NinetyNineEnv()
    _, info = env.reset(seed=1)
    _, reward, done, _, info = env.step(int(np.flatnonzero(info["action_mask"] == 0)[0]))
    assert (reward, done, info["illegal"]) == (-1.0, True, True)


@pytest.mark.parametrize("n_step", [1, 13])
def test_practice_records_each_players_own_story(n_step):
    """Check every stored transition of whole hands.

    The old trainer stored other players' positions as a player's next state,
    and gave everyone player one's reward.
    """
    memory = ReplayMemory(200_000)
    play = Practice(8, memory, n_step, seed=3)
    learner = Learner(hidden=8)
    while play.finished < 60:
        play.advance(learner, epsilon=1.0)
    n = memory.size
    assert n == play.finished * 39
    states = unpack(memory.states[:n])
    following = unpack(memory.next_states[:n])
    acted = memory.actions[:n]
    assert states[np.arange(n), acted].all(), "acted with a card that wasn't held"
    ended = memory.done[:n]
    assert ended.sum() == play.finished * 3 * min(n_step, 13)
    if n_step == 1:
        for i in np.flatnonzero(~ended):
            # The same hand, one card shorter, and a legal move in it.
            expected = states[i, :52].copy()
            expected[acted[i]] = 0
            assert (following[i, :52] == expected).all()
            legal = cards_in(int(memory.next_legal[i]))
            assert legal
            assert expected[legal].all()
        # What one player gains the others lose.
        assert memory.returns[:n][ended].reshape(-1, 3).sum(axis=1) == pytest.approx(0, abs=1e-5)
        assert (memory.returns[:n][~ended] == 0).all()


@pytest.mark.parametrize("seed", [0, 1, 4])
def test_it_learns_to_win_a_hand_that_beats_the_medium_bot(seed):
    """Deal one hand over and over: it must find a way to make its bid.

    The medium bot misses its bid with these cards.
    """
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    deal = Hand.deal(random.Random(seed), seed % 3)

    class OneDeal(Practice):
        def _deal(self):
            return Table(Hand(deal.dealt, deal.trump, deal.leader))

        def _seats(self):
            return [Seat(taught=False), Seat(taught=True), Seat(taught=True)]

    def result(bot):
        hand = Hand(deal.dealt, deal.trump, deal.leader)
        play_hand(hand, [bot, MediumBot(), MediumBot()])
        return hand.scores()[0]

    learner = Learner(hidden=64, lr=1e-3, tau=0.02)
    memory = ReplayMemory(50_000)
    practice = OneDeal(32, memory, 1, seed)
    rng = np.random.default_rng(seed)
    assert result(LearnedBot(learner.model.export())) < 10
    while practice.finished < 1600:
        practice.advance(learner, epsilon=0.3)
        if memory.size > 1000:
            for _ in range(2):
                learner.update(memory.sample(rng, 256))
    assert result(MediumBot()) < 10
    assert result(LearnedBot(learner.model.export())) > 30


def test_a_finished_hand_is_worth_its_result_and_no_more():
    memory = ReplayMemory(10_000)
    learner = Learner(hidden=16)
    practice = Practice(8, memory, 1, seed=1, teacher=0.5)
    while practice.finished < 40:
        practice.advance(learner, epsilon=0.5)
    batch = memory.sample(np.random.default_rng(0), 2000)
    targets = learner.targets(batch)
    assert batch.done.any()
    assert torch.equal(targets[batch.done], batch.returns[batch.done])
    # Otherwise it's the value of a card that could legally be played next.
    with torch.no_grad():
        values = learner.target(batch.next_states)
    for i in torch.nonzero(~batch.done).flatten()[:300].tolist():
        assert targets[i] in values[i][batch.next_legal[i]]


def test_the_train_command_saves_a_network_that_plays(tmp_path):
    torch.set_num_threads(2)
    out = tmp_path / "run"
    config = Config(
        hands=1000, tables=32, batch=64, warmup=500, hidden=16, evaluate_every=500, evaluate_deals=5
    )
    trained = train(config, out)
    with (out / "progress.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2
    assert int(rows[-1]["hands"]) >= 1000

    reloaded = Network.load(out / "best.bin")
    logs, winner = play_and_log(Match(seed=1), [LearnedBot(reloaded), MediumBot(), RandomBot(1)])
    referee(logs, 100, winner)
    features = Table(Hand.deal(random.Random(1), 0)).observe()
    assert reloaded.values(features) == pytest.approx(trained.values(features), abs=1e-4)


def test_the_plain_python_network_matches_pytorch():
    torch.manual_seed(0)
    model = DQN(32)
    network = model.export()
    table = Table(Hand.deal(random.Random(5), 1))
    while not table.done:
        features = table.observe()
        with torch.no_grad():
            expected = model(torch.from_numpy(unpack(pack(features))).float())[0].tolist()
        assert network.values(features) == pytest.approx(expected, abs=1e-5)
        table.act(network.best(features, table.legal))


def test_bidding_one_card_at_a_time_matches_the_game():
    """The bot builds its own bidding positions; they must be the trained ones."""
    bot = LearnedBot.shipped()
    for seed in range(10):
        hand = Hand.deal(random.Random(seed), 0)
        chosen = bot.choose_bid(hand.view(0))
        table = Table(hand)
        for card in chosen:
            assert bot.network.best(table.observe(), table.legal) == card
            table.act(card)
        assert hand.discards[0] == mask_of(chosen)


def test_a_damaged_model_file_is_refused(tmp_path):
    good = MODEL_FILE.read_bytes()
    for name, data in (("short", good[:-4]), ("other", b"PK" + good), ("empty", b"")):
        path = tmp_path / name
        path.write_bytes(data)
        with pytest.raises(ValueError):
            Network.load(path)
    assert Network.load(MODEL_FILE).inputs == NUM_FEATURES
