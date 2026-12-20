"""Records whole matches from the Python game, for the app's engine to repeat.

    python3 mobile/scripts/record-games.py                     # the committed recording
    python3 mobile/scripts/record-games.py 3000 10 out.json    # a longer one

Each hand is a string of cards, one letter a card: three for each player's bid,
then the thirty cards in the order they were played.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ninetynine.bots import LEVELS, make_bot  # noqa: E402
from ninetynine.cards import cards_in  # noqa: E402
from ninetynine.game import Match, Phase  # noqa: E402

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def record(seed: int, levels: list[str], target: int) -> dict[str, object]:
    match = Match(target, seed)
    bots = [make_bot(level, 1000 * seed + seat) for seat, level in enumerate(levels)]
    hands = []
    while True:
        for seat, bot in enumerate(bots):
            match.bid(seat, bot.choose_bid(match.view(seat)))
        hand = match.hand
        cards = [card for aside in hand.discards for card in cards_in(aside)]
        while hand.phase is Phase.PLAYING:
            card = bots[hand.turn].choose_card(match.view(hand.turn))
            match.play(hand.turn, card)
            cards.append(card)
        hands.append("".join(LETTERS[card] for card in cards))
        if match.winner is not None:
            break
        match.next_hand()
    return {
        "seed": seed,
        "levels": levels,
        "target": target,
        "hands": hands,
        "scores": list(match.scores),
    }


def main() -> None:
    quick, hard = (int(n) for n in sys.argv[1:3]) if len(sys.argv) > 2 else (150, 3)
    default = ROOT / "mobile/src/core/__tests__/recorded-games.json"
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else default
    fast = [level for level in LEVELS if level != "hard"]
    matches = [record(n, [fast[(n // 3**i) % 3] for i in range(3)], 100) for n in range(quick)]
    matches += [record(n, ["hard", LEVELS[n % 4], "hard"], 40) for n in range(quick, quick + hard)]
    lines = ",\n".join(json.dumps(match, separators=(",", ":")) for match in matches)
    out.write_text(f"[\n{lines}\n]\n")
    print(f"{len(matches)} matches, {sum(len(m['hands']) for m in matches)} hands in {out}")


if __name__ == "__main__":
    main()
