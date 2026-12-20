"""Whole matches played over HTTP, as the page plays them."""

from __future__ import annotations

import http.client
import json
import random
import re
import subprocess
import sys
import threading

import pytest
from helpers import HandLog, referee

from ninetynine.game import Match, Phase


class Client:
    def __init__(self, port):
        self.port = port
        self.connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)

    def request(self, method, path, body=None, headers=None):
        headers = {"Content-Type": "application/json", **(headers or {})}
        self.connection.request(method, path, body, headers)
        response = self.connection.getresponse()
        return response, response.read()

    def post(self, action, **data):
        response, body = self.request("POST", f"/api/{action}", json.dumps(data))
        return response.status, json.loads(body)

    def ok(self, action, **data):
        status, reply = self.post(action, **data)
        assert status == 200, reply
        return reply["game"]

    def state(self):
        response, body = self.request("GET", "/api/state")
        assert response.status == 200
        return json.loads(body)["game"]


def play_match(client, game, choose):
    """Play to the end using only what the server sends. Returns the hands."""
    logs = []
    while True:
        mine = list(game["hand"])
        log = HandLog([mine, [], []], game["trump"], game["leader"])
        logs.append(log)
        assert len(mine) == 13
        assert game["phase"] == "bidding"
        game = client.ok("bid", cards=choose(game["legal"], 3), version=game["version"])
        while game["phase"] == "playing":
            # While the hand is on, nothing about the others' cards is sent.
            assert game["revealed"] is None
            assert len(game["results"]) == len(logs) - 1
            seat, tricks = game["turn"], game["tricks_played"]
            if seat == 0:
                card = choose(game["legal"], 1)[0]
                game = client.ok("play", card=card, version=game["version"])
            else:
                assert game["legal"] == []
                game = client.ok("advance", version=game["version"])
            finished = game["tricks_played"] > tricks
            played = (game["last_trick"]["cards"] if finished else game["trick"])[-1]
            assert played[0] == seat
            log.plays.append((seat, played[1]))
            if finished:
                assert game["trick"] == []
        log.bids = game["revealed"]
        for seat in (1, 2):
            log.dealt[seat] = log.bids[seat] + [card for who, card in log.plays if who == seat]
        result = game["results"][-1]
        log.won, log.scores, log.totals = result["won"], result["scores"], result["totals"]
        assert game["scores"] == log.totals
        assert game["won"] == log.won
        assert result["bids"][0] == game["bid"]
        if game["winner"] is not None:
            return logs, game["winner"]
        game = client.ok("next", version=game["version"])


@pytest.mark.parametrize(
    ("opponents", "seed"),
    [
        (["easy", "easy"], 1),
        (["medium", "easy"], 2),
        (["learned", "medium"], 3),
        (["hard", "learned"], 4),
    ],
)
def test_a_whole_match_over_http(server, opponents, seed):
    client = Client(server.server_address[1])
    assert client.state() is None
    game = client.ok("new", opponents=opponents, target=100, seed=seed)
    assert game["opponents"] == opponents
    rng = random.Random(seed)
    logs, winner = play_match(client, game, rng.sample)
    referee(logs, 100, winner)
    assert client.state()["winner"] == winner

    status, reply = client.post("next")
    assert (status, reply) == (409, {"error": "The match is over."})
    assert client.ok("new")["scores"] == [0, 0, 0]


def test_following_hints_wins_bonuses(server):
    """Take the hard bot's advice for a whole match against easy players."""
    client = Client(server.server_address[1])
    game = client.ok("new", opponents=["easy", "easy"], target=100, seed=8)

    def advice(legal, count):
        status, reply = client.post("hint")
        assert status == 200
        assert len(reply["hint"]) == count
        assert set(reply["hint"]) <= set(legal)
        return reply["hint"]

    logs, winner = play_match(client, game, advice)
    referee(logs, 100, winner)
    made = sum(log.scores[0] >= 10 for log in logs)
    assert made >= len(logs) / 3


def test_cheating_and_mistakes_leave_the_match_alone(server):
    client = Client(server.server_address[1])
    assert client.post("bid", cards=[0, 1, 2])[0] == 409
    game = client.ok("new", opponents=["easy", "easy"], seed=1)
    others = [card for card in range(52) if card not in game["hand"]]

    def refused(status, action, **data):
        got, reply = client.post(action, **data)
        assert got == status, (action, data, reply)
        assert reply["error"]
        assert client.state() == before

    before = game
    refused(409, "play", card=game["hand"][0])
    refused(409, "advance")
    refused(409, "next")
    refused(409, "bid", cards=game["hand"][:2])
    refused(409, "bid", cards=others[:3])
    refused(409, "bid", cards=[game["hand"][0]] * 3)
    for nonsense in (None, "abc", 5, [1, "2", 3], [True, False, 2], [1.5, 2, 3]):
        refused(400, "bid", cards=nonsense)
    for bad in (
        {"opponents": ["easy"]},
        {"opponents": ["easy", "genius"]},
        {"opponents": "easy"},
        {"opponents": [1, 2]},
        {"target": 0},
        {"target": 10**9},
        {"target": "100"},
        {"seed": "x"},
    ):
        refused(400, "new", **bad)

    game = client.ok("bid", cards=game["hand"][:3])
    while game["turn"] != 0:
        before = game
        refused(409, "play", card=game["hand"][0])
        refused(409, "hint")
        game = client.ok("advance")
    before = game
    refused(409, "advance")
    refused(409, "play", card=others[0])
    refused(409, "play", card=99)
    refused(409, "bid", cards=game["hand"][:3])
    refused(400, "play", card="5")
    refused(400, "play")


def test_a_stale_or_repeated_request_is_not_played_twice(server):
    """Such as a double click, or a second tab left on an old position."""
    client = Client(server.server_address[1])
    start = client.ok("new", opponents=["easy", "easy"], seed=2)
    game = client.ok("bid", cards=start["hand"][:3], version=start["version"])
    again = client.ok("bid", cards=start["hand"][3:6], version=start["version"])
    assert again == game
    while game["turn"] != 0:
        game = client.ok("advance", version=game["version"])

    replies = []

    def click():
        mine = Client(server.server_address[1])
        replies.append(mine.post("play", card=game["legal"][0], version=game["version"]))

    threads = [threading.Thread(target=click) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert [status for status, _ in replies] == [200] * 8
    assert len(client.state()["hand"]) == len(game["hand"]) - 1


def test_requests_from_elsewhere_are_turned_away(server):
    port = server.server_address[1]
    for method, path, body, headers, expected in (
        ("GET", "/api/state", None, {"Host": "evil.example"}, 403),
        ("POST", "/api/new", "{}", {"Host": f"evil.example:{port}"}, 403),
        ("POST", "/api/new", "{}", {"Origin": "https://evil.example"}, 403),
        ("POST", "/api/new", "{}", {"Origin": "null"}, 403),
        ("POST", "/api/new", "{}", {"Content-Type": "text/plain"}, 415),
        ("POST", "/api/new", "[]", {}, 400),
        ("POST", "/api/new", "{", {}, 400),
        ("POST", "/api/new", b"\xff\xfe", {}, 400),
        ("POST", "/api/new", "[" * 9000, {}, 400),
        ("POST", "/api/new", " " * 20_000, {}, 400),
        ("POST", "/api/new", "{}", {"Content-Length": "-1"}, 400),
        ("POST", "/api/explode", "{}", {}, 404),
        ("GET", "/../game.py", None, {}, 404),
        ("GET", "/static/../../README.md", None, {}, 404),
    ):
        response, reply = Client(port).request(method, path, body, headers)
        assert response.status == expected, (method, path, headers, reply)
        assert json.loads(reply)["error"]
    assert Client(port).state() is None
    good = {"Origin": f"http://127.0.0.1:{port}"}
    assert Client(port).request("POST", "/api/new", "{}", good)[0].status == 200


def test_the_page_and_everything_it_uses_is_served(server):
    client = Client(server.server_address[1])
    response, page = client.request("GET", "/")
    assert response.status == 200
    for path in re.findall(r'(?:src|href)="([^"]+)"', page.decode()):
        assert client.request("GET", path)[0].status == 200, path


def test_the_command_starts_a_game_you_can_play():
    """The real program in its own process, from its printed address to a hand."""
    process = subprocess.Popen(
        [sys.executable, "-m", "ninetynine", "web", "--no-browser"],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None
        match = re.search(r"http://127\.0\.0\.1:(\d+)/", process.stdout.readline())
        assert match
        client = Client(int(match.group(1)))
        game = client.ok("new", target=1, seed=3)
        logs, winner = play_match(client, game, random.Random(0).sample)
        referee(logs, 1, winner)
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_a_busy_port_is_explained(server):
    port = str(server.server_address[1])
    done = subprocess.run(
        [sys.executable, "-m", "ninetynine", "web", "--no-browser", "--port", port],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.returncode == 1
    assert f"Can't use port {port}" in done.stdout
    assert "Traceback" not in done.stderr


def test_a_seed_deals_the_same_cards_on_every_route(server):
    game = Client(server.server_address[1]).ok("new", seed=42)
    match = Match(seed=42)
    assert match.hand.phase is Phase.BIDDING
    assert sum(1 << card for card in game["hand"]) == match.hand.hands[0]
