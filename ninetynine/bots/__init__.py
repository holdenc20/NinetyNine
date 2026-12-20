"""Computer players, by name."""

from __future__ import annotations

from .learned import LearnedBot
from .players import Bot, EasyBot, HardBot, MediumBot, RandomBot

LEVELS = ("easy", "medium", "hard", "learned")


def make_bot(level: str, seed: int | None = None) -> Bot:
    if level == "easy":
        return EasyBot(seed)
    if level == "medium":
        return MediumBot(seed)
    if level == "hard":
        return HardBot(seed)
    if level == "learned":
        return LearnedBot.shipped()
    if level == "random":
        return RandomBot(seed)
    raise ValueError(f"unknown level {level!r}; choose from {', '.join(LEVELS)}")


__all__ = [
    "LEVELS",
    "Bot",
    "EasyBot",
    "HardBot",
    "LearnedBot",
    "MediumBot",
    "RandomBot",
    "make_bot",
]
