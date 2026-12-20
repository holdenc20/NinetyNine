"""Command line: ``python -m ninetynine``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from .bots import LEVELS
from .game import DEFAULT_TARGET
from .session import Session


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ninetynine", description="Play Ninety-Nine against two computer players."
    )
    commands = parser.add_subparsers(dest="command")

    web = commands.add_parser("web", help="play in your browser (the default)")
    web.add_argument("--port", type=int, default=0, help="default: any free port")
    web.add_argument("--no-browser", action="store_true", help="only print the address")

    cli = commands.add_parser("cli", help="play in this terminal")
    cli.add_argument(
        "--opponents",
        nargs=2,
        choices=LEVELS,
        default=("medium", "medium"),
        metavar=("LEFT", "RIGHT"),
        help=f"two of: {', '.join(LEVELS)}",
    )
    cli.add_argument("--target", type=int, default=DEFAULT_TARGET, help="points to win")
    cli.add_argument("--seed", type=int, help="deal the same cards every time")

    arena = commands.add_parser("arena", help="measure one bot against two of another")
    arena.add_argument("challenger", choices=("random", *LEVELS))
    arena.add_argument("opponents", choices=("random", *LEVELS))
    arena.add_argument("--deals", type=int, default=100, help="each is played from all 3 seats")
    arena.add_argument("--seed", type=int, default=0)

    # The training options live with the training code, which needs PyTorch.
    commands.add_parser("train", help="train the learned player", add_help=False)
    commands.add_parser("refine", help="make a trained player stronger", add_help=False)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if argv[:1] in (["train"], ["refine"]):
        return _train(argv[0], argv[1:])
    args = parser.parse_args(argv or ["web"])

    if args.command == "cli":
        from . import cli

        try:
            session = Session(args.opponents, args.target, args.seed)
        except ValueError as error:
            parser.error(str(error))
        return cli.run(session)
    if args.command == "arena":
        from .arena import compare_levels

        if args.deals < 1:
            parser.error("--deals must be at least 1")
        tally = compare_levels(args.challenger, args.opponents, args.deals, args.seed)
        print(
            f"{args.challenger} against two {args.opponents} players, {tally.hands} hands:\n"
            f"  {tally.average:.1f} points a hand, {tally.edge:+.1f} "
            f"(±{tally.edge_error:.1f}) against the others' average\n"
            f"  made its bid in {tally.success:.0%} of hands"
        )
        return 0

    from . import web

    if not 0 <= args.port <= 65535:
        parser.error("--port must be from 0 to 65535")
    return web.run(args.port, open_browser=not args.no_browser)


def _train(command: str, argv: Sequence[str]) -> int:
    try:
        from .rl import refine, train
    except ImportError as error:
        print(
            f"Training needs extra packages ({error.name} is missing). Install them with:\n"
            '    python -m pip install -e ".[train]"',
            file=sys.stderr,
        )
        return 1
    if command == "train":
        about, add_arguments, run = (
            "Train a network to play by self-play.",
            train.add_arguments,
            train.run,
        )
    else:
        about, add_arguments, run = (
            "Make a trained network stronger.",
            refine.add_arguments,
            refine.run,
        )
    parser = argparse.ArgumentParser(prog=f"ninetynine {command}", description=about)
    add_arguments(parser)
    run(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
