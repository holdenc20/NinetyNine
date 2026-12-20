"""Whole matches between bots, checked against an independent referee."""

from __future__ import annotations

import random

import pytest
from helpers import RANK_ORDER, play_and_log, referee

from ninetynine.arena import compare, play_match
from ninetynine.bots import EasyBot, HardBot, MediumBot, RandomBot, make_bot, strategy
from ninetynine.cards import FULL_DECK, SUIT_MASKS, cards_in, count, mask_of, parse_card
from ninetynine.game import Hand, IllegalMove, Match, Phase


def quick_hard(seed=0):
    """The hard bot, thinking less so that tests stay fast."""
    return HardBot(seed, bid_rounds=((286, 1), (8, 5)), play_deals=8)


@pytest.mark.parametrize("seed", range(150))
def test_random_matches_obey_the_rules(seed):
    """Random players reach the odd corners that sensible ones avoid."""
    match = Match(target=99, seed=seed)
    logs, winner = play_and_log(match, [RandomBot(seed + i) for i in range(3)])
    referee(logs, 99, winner)


def test_the_random_matches_cover_every_way_to_score():
    """Guards the test above: each bonus, and no bonus, must really come up."""
    seen = set()
    for seed in range(20):
        logs, _ = play_and_log(Match(seed=seed), [MediumBot(), RandomBot(seed), EasyBot(seed)])
        seen |= {sum(score > 9 for score in log.scores) for log in logs}
    assert seen == {0, 1, 2, 3}


@pytest.mark.parametrize("seed", range(25))
def test_matches_between_every_kind_of_bot_obey_the_rules(seed):
    kinds = [EasyBot(seed), MediumBot(), quick_hard(seed), make_bot("learned"), RandomBot(seed)]
    bots = random.Random(seed).sample(kinds, 3)
    match = Match(target=100, seed=seed)
    logs, winner = play_and_log(match, bots)
    referee(logs, 100, winner)


def test_a_tie_for_first_place_is_played_off():
    """Find matches that reach the target level, and check they went on."""
    ties = 0
    for seed in range(400):
        match = Match(target=20, seed=seed)
        logs, winner = play_and_log(match, [RandomBot(seed + i) for i in range(3)])
        referee(logs, 20, winner)
        for log in logs[:-1]:
            if max(log.totals) >= 20:
                assert log.totals.count(max(log.totals)) > 1
                ties += 1
    assert ties >= 3


def test_the_same_seed_plays_the_same_match():
    def transcript(seed):
        bots = [EasyBot(1), quick_hard(2), RandomBot(3)]
        return play_and_log(Match(seed=seed), bots)

    assert transcript(7) == transcript(7)
    assert transcript(7) != transcript(8)


def test_every_illegal_move_in_a_match_is_refused_and_changes_nothing():
    """At every decision, try every card that isn't allowed, and wrong players."""

    def snapshot(match):
        return [match.view(seat) for seat in range(3)], match.hand.bids, match.scores

    rng = random.Random(4)
    refused_revokes = 0
    for seed in range(6):
        match = Match(target=60, seed=seed)
        while True:
            hand = match.hand
            for seat in range(3):
                held = cards_in(hand.hands[seat])
                stranger = cards_in(FULL_DECK & ~hand.hands[seat])[0]
                before = snapshot(match)
                for bad in (
                    [],
                    held[:2],
                    held[:4],
                    [held[0]] * 3,
                    [*held[:2], stranger],
                    [*held[:2], 52],
                    [*held[:2], -1],
                ):
                    with pytest.raises(IllegalMove):
                        match.bid(seat, bad)
                with pytest.raises(IllegalMove):
                    match.play(seat, held[0])
                with pytest.raises(IllegalMove):
                    match.next_hand()
                assert snapshot(match) == before
                match.bid(seat, rng.sample(held, 3))
                if seat < 2:
                    with pytest.raises(IllegalMove, match="already bid"):
                        match.bid(seat, cards_in(hand.hands[seat])[:3])
            while hand.phase is Phase.PLAYING:
                seat = hand.turn
                legal = match.view(seat).legal
                before = snapshot(match)
                for card in [*cards_in(FULL_DECK & ~legal), -1, 52, True, 1.0, "3"]:
                    with pytest.raises(IllegalMove):
                        match.play(seat, card)
                refused_revokes += count(hand.hands[seat] & ~legal)
                other = (seat + 1) % 3
                for card in cards_in(hand.hands[other]):
                    with pytest.raises(IllegalMove, match="turn"):
                        match.play(other, card)
                assert snapshot(match) == before
                match.play(seat, rng.choice(cards_in(legal)))
            with pytest.raises(IllegalMove):
                match.play(hand.turn, 0)
            with pytest.raises(IllegalMove):
                match.bid(0, [0, 1, 2])
            if match.winner is not None:
                with pytest.raises(IllegalMove, match="match is over"):
                    match.next_hand()
                break
            match.next_hand()
    assert refused_revokes > 500


def cards(text):
    return [parse_card(word) for word in text.split()]


def scripted(hands, trump, leader, bids, plays):
    """Play out a hand written as text."""
    hand = Hand([mask_of(cards(h)) for h in hands], "DSHC".index(trump), leader)
    for seat, bid in enumerate(bids):
        hand.bid(seat, cards(bid))
    for card in cards(plays):
        hand.play(hand.turn, card)
    return hand


SUITED = [
    "2D 3D 4D 5D 6D 7D 8D 9D 10D JD QD KD AD",
    "2S 3S 4S 5S 6S 7S 8S 9S 10S JS QS KS AS",
    "2H 3H 4H 5H 6H 7H 8H 9H 10H JH QH KH AH",
]
IN_TURN = " ".join(f"{r}D {r}S {r}H" for r in RANK_ORDER[3:])
BIDS = ["2D 3D 4D", "2S 3S 4S", "2H 3H 4H"]


def test_a_hand_where_trumps_take_everything():
    """Right holds all the hearts, which are trumps; diamonds bid nothing."""
    second = "5D 5S 5H " + " ".join(f"{r}H {r}D {r}S" for r in RANK_ORDER[4:])
    hand = scripted(SUITED, "H", 0, BIDS, second)
    assert hand.bids == (0, 3, 6)
    assert hand.won == [0, 0, 10]
    # Only the player who bid nothing made it. The other just gets their tricks.
    assert hand.scores() == (30, 0, 10)


def test_a_hand_where_nobody_can_follow_goes_to_the_leader():
    """With clubs as trumps and none dealt, the suit led always wins."""
    hand = scripted(SUITED, "C", 0, BIDS, IN_TURN)
    assert hand.won == [10, 0, 0]
    assert hand.scores() == (10, 0, 0)


def test_a_hand_where_all_three_make_their_bids():
    hands = [
        "2D 5S 10H AD KD QD 2S 3S 4S 2H 3H 4H 5H",
        "4D 10D 2C AS KS QS 5D 6D 7D 6H 7H 8H 9H",
        "3D 9S 5C AC KC QC JC 8D 9D JD 6S 7S 8S",
    ]
    plays = (
        "AD 5D 8D KD 6D 9D QD 7D JD "  # You take three with diamonds.
        "2S AS 6S KS 7S 3S QS 8S 4S "  # Left takes three with spades.
        "6H AC 2H KC 3H 7H QC 4H 8H JC 5H 9H"  # Right trumps in, then leads trumps.
    )
    hand = scripted(hands, "C", 0, ["2D 5S 10H", "4D 10D 2C", "3D 9S 5C"], plays)
    assert hand.bids == (3, 3, 4)
    assert hand.won == [3, 3, 4]
    assert hand.scores() == (13, 13, 14)


def test_bots_see_nothing_that_is_hidden():
    """Swap the cards a player can't see and every bot must act the same."""
    rng = random.Random(11)
    levels = [
        lambda: EasyBot(5),
        MediumBot,
        lambda: quick_hard(5),
        lambda: make_bot("learned"),
    ]
    for trial in range(12):
        dealt = Hand.deal(rng, trial % 3)
        hidden = cards_in(FULL_DECK & ~dealt.hands[0])
        rng.shuffle(hidden)
        other = Hand(
            [dealt.hands[0], mask_of(hidden[:13]), mask_of(hidden[13:26])],
            dealt.trump,
            dealt.leader,
        )
        for hand in (dealt, other):
            for seat in (1, 2):
                hand.bid(seat, rng.sample(cards_in(hand.hands[seat]), 3))
        for make in levels:
            chosen = [make().choose_bid(hand.view(0)) for hand in (dealt, other)]
            assert chosen[0] == chosen[1]


@pytest.mark.parametrize("seed", range(4))
def test_the_hard_bot_imagines_only_deals_that_could_be_real(seed):
    """During whole hands, check each deal it invents against what's on show."""
    bot = quick_hard(seed)
    rng = random.Random(seed)
    for _ in range(5):
        hand = Hand.deal(rng, rng.randrange(3))
        for seat in range(3):
            hand.bid(seat, MediumBot().choose_bid(hand.view(seat)))
        while hand.phase is Phase.PLAYING:
            view = hand.view(hand.turn)
            for _ in range(10):
                hands, discards = bot._imagine(view)
                assert hands[view.seat] == view.hand
                assert discards[view.seat] == view.discards
                assert [count(h) for h in hands] == [count(h) for h in hand.hands]
                assert [count(d) for d in discards] == [3, 3, 3]
                piles = [*hands, *discards, view.played]
                assert sum(count(pile) for pile in piles) == 39
                assert len({card for pile in piles for card in cards_in(pile)}) == 39
                for seat, suits in enumerate(view.voids()):
                    for suit in suits:
                        assert not hands[seat] & SUIT_MASKS[suit]
            hand.play(view.seat, MediumBot().choose_card(view))


def test_the_hard_bots_fast_simulator_follows_the_same_rules():
    """It has its own copy of trick-taking for speed. From every point of many
    hands, it must finish them just as the real game does."""
    rng = random.Random(9)
    medium = MediumBot()
    for _ in range(60):
        hand = Hand.deal(rng, rng.randrange(3))
        for seat in range(3):
            hand.bid(seat, rng.sample(cards_in(hand.hands[seat]), 3))
        predictions = []
        while hand.phase is Phase.PLAYING:
            predictions.append(
                strategy.play_out(
                    list(hand.hands),
                    hand.bids,
                    list(hand.won),
                    hand.trump,
                    hand.leader,
                    list(hand.trick),
                    [hand.view(seat).unseen for seat in range(3)],
                )
            )
            hand.play(hand.turn, medium.choose_card(hand.view(hand.turn)))
        assert predictions == [hand.won] * 30


def test_the_levels_are_in_order_of_strength():
    """On the same deals, from every seat, by a margin luck can't explain."""
    for better, worse, deals in (
        (EasyBot(1), RandomBot(2), 300),
        (MediumBot(), EasyBot(1), 300),
        (HardBot(3, bid_rounds=((286, 2), (40, 6), (10, 12)), play_deals=30), MediumBot(), 160),
    ):
        tally = compare(better, worse, deals, seed=21)
        assert tally.edge > 3 * tally.edge_error, (better, tally.edge, tally.edge_error)


def test_a_seeded_match_is_the_same_on_every_python():
    """Recorded on 3.9. Rounding differences used to change bids on 3.12 and up."""
    match = Match(target=1000, seed=12)
    play_match(match, [MediumBot(), EasyBot(1), quick_hard(2)])
    assert (len(match.results), match.scores) == (65, (1000, 722, 668))


def test_play_match_agrees_with_the_match():
    match = Match(target=50, seed=3)
    assert play_match(match, [MediumBot()] * 3) == match.winner


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        Match(target=0)
    with pytest.raises(ValueError):
        Hand([mask_of(range(13))] * 3, 0, 0)
    with pytest.raises(ValueError):
        Hand([mask_of(range(12)), mask_of(range(13, 26)), mask_of(range(26, 39))], 0, 0)
    with pytest.raises(ValueError):
        make_bot("expert")
    for text in ("", "H", "1H", "11H", "QX", "10"):
        with pytest.raises(ValueError):
            parse_card(text)
    assert parse_card("th") == parse_card("10♥") == parse_card(" 10H ")
