"""An independent reading of the rules, and players that drive the game.

The referee shares no code with the engine. It works with suits and ranks as
text and checks a finished match from what was dealt, bid and played.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from ninetynine.cards import cards_in
from ninetynine.game import Hand, HandResult, Match, Phase

SUIT_ORDER = ["diamonds", "spades", "hearts", "clubs"]
RANK_ORDER = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
BID_WORTH = {"diamonds": 0, "spades": 1, "hearts": 2, "clubs": 3}


def name(card: int) -> tuple[str, str]:
    return RANK_ORDER[card % 13], SUIT_ORDER[card // 13]


@dataclass
class HandLog:
    dealt: list[list[int]]
    trump: int
    leader: int
    bids: list[list[int]] = field(default_factory=lambda: [[], [], []])
    plays: list[tuple[int, int]] = field(default_factory=list)
    won: list[int] = field(default_factory=list)
    scores: list[int] = field(default_factory=list)
    totals: list[int] = field(default_factory=list)


def referee(hands: list[HandLog], target: int, winner: int) -> None:
    """Replay a whole match by the written rules and check every outcome."""
    totals = [0, 0, 0]
    for number, log in enumerate(hands):
        if number:
            assert max(totals) < target or sorted(totals)[-1] == sorted(totals)[-2], (
                "another hand was dealt after the match was decided"
            )
            assert log.leader == (hands[number - 1].leader + 1) % 3
        everything = [card for cards in log.dealt for card in cards]
        assert [len(cards) for cards in log.dealt] == [13, 13, 13]
        assert len(set(everything)) == 39
        assert set(everything) <= set(range(52))

        trump = SUIT_ORDER[log.trump]
        holding = [{name(card) for card in cards} for cards in log.dealt]
        bids = []
        for seat in range(3):
            aside = {name(card) for card in log.bids[seat]}
            assert len(aside) == 3
            assert aside <= holding[seat]
            holding[seat] -= aside
            bids.append(sum(BID_WORTH[suit] for _, suit in aside))

        assert len(log.plays) == 30
        won = [0, 0, 0]
        to_play = log.leader
        for start in range(0, 30, 3):
            trick = []
            for seat, number_of_card in log.plays[start : start + 3]:
                card = name(number_of_card)
                assert seat == to_play, "played out of turn"
                assert card in holding[seat], "played a card they didn't have"
                if trick and card[1] != trick[0][1][1]:
                    led = trick[0][1][1]
                    assert all(suit != led for _, suit in holding[seat]), "failed to follow suit"
                holding[seat].remove(card)
                trick.append((seat, card))
                to_play = (to_play + 1) % 3
            trumps = [(seat, card) for seat, card in trick if card[1] == trump]
            led = trick[0][1][1]
            contenders = trumps or [(seat, card) for seat, card in trick if card[1] == led]
            to_play = max(contenders, key=lambda play: RANK_ORDER.index(play[1][0]))[0]
            won[to_play] += 1
        assert not any(holding)
        assert log.won == won

        makers = [seat for seat in range(3) if bids[seat] == won[seat]]
        bonus = {0: 0, 1: 30, 2: 20, 3: 10}[len(makers)]
        scores = [won[seat] + (bonus if seat in makers else 0) for seat in range(3)]
        assert log.scores == scores
        totals = [a + b for a, b in zip(totals, scores)]
        assert log.totals == totals
    assert max(totals) >= target
    assert [seat for seat in range(3) if totals[seat] == max(totals)] == [winner]


def log_of(hand: Hand, result: HandResult) -> HandLog:
    """Write up a hand that was played some other way, such as in the browser."""
    return HandLog(
        dealt=[cards_in(cards) for cards in hand.dealt],
        trump=hand.trump,
        leader=hand.tricks[0].leader,
        bids=[cards_in(cards) for cards in hand.discards],
        plays=[play for trick in hand.tricks for play in trick.by_player()],
        won=list(result.won),
        scores=list(result.scores),
        totals=list(result.totals),
    )


def play_and_log(match: Match, bots: list[Any], limit: int = 1000) -> tuple[list[HandLog], int]:
    """Play a match between bots, writing down everything that happens."""
    logs = []
    for _ in range(limit):
        hand = match.hand
        log = HandLog([cards_in(cards) for cards in hand.dealt], hand.trump, hand.leader)
        logs.append(log)
        order = [0, 1, 2]
        random.Random(len(logs)).shuffle(order)  # Bids may come in any order.
        for seat in order:
            log.bids[seat] = list(bots[seat].choose_bid(match.view(seat)))
            match.bid(seat, log.bids[seat])
        while match.hand.phase is Phase.PLAYING:
            seat = match.hand.turn
            card = bots[seat].choose_card(match.view(seat))
            log.plays.append((seat, card))
            match.play(seat, card)
        result = match.results[-1]
        log.won, log.scores, log.totals = (
            list(result.won),
            list(result.scores),
            list(result.totals),
        )
        if match.winner is not None:
            return logs, match.winner
        match.next_hand()
    raise AssertionError("the match never ended")
