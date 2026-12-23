"""The `qts` command. Subcommands are added together with the features they run."""

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from quanttouchstone.audit.calibration import FULL, Settings, calibrate, markdown


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="qts", description="QuantTouchstone command line")
    parser.set_defaults(run=None)
    commands = parser.add_subparsers(title="commands")
    _add_calibration(commands.add_parser("calibration", help="test the audit on simulated markets"))
    arguments = parser.parse_args(argv)
    if arguments.run is None:
        parser.print_help()
        return 0
    result: int = arguments.run(arguments)
    return result


def _add_calibration(parser: argparse.ArgumentParser) -> None:
    run = parser.add_subparsers(required=True).add_parser(
        "run", help="run it and write a JSON and a Markdown report (spec 12, section 4)"
    )
    run.add_argument("--processes", type=int, default=os.process_cpu_count() or 1)
    run.add_argument("--out", type=Path, default=Path("data/calibration"), help="folder")
    fewer = "fewer than %(default)s is a short run, which cannot replace the full one"
    run.add_argument("--random-markets", type=int, default=FULL.random_markets, help=fewer)
    run.add_argument("--trend-markets", type=int, default=FULL.trend_markets, help=fewer)
    run.add_argument("--look-ahead-markets", type=int, default=FULL.look_ahead_markets, help=fewer)
    run.set_defaults(run=_run_calibration)


def _run_calibration(arguments: argparse.Namespace) -> int:
    """Exit code 1 if a criterion fails. The reports are written first."""
    settings = Settings(
        random_markets=arguments.random_markets,
        trend_markets=arguments.trend_markets,
        look_ahead_markets=arguments.look_ahead_markets,
    )
    arguments.out.mkdir(parents=True, exist_ok=True)  # fail now, not after the long run
    result = calibrate(
        settings,
        processes=arguments.processes,
        progress=lambda line: print(line, file=sys.stderr, flush=True),
    )
    text = markdown(result)
    content = json.dumps(result.as_dict(), indent=2, ensure_ascii=False, allow_nan=False)
    (arguments.out / "calibration.json").write_text(content + "\n", encoding="utf-8")
    (arguments.out / "calibration.md").write_text(text, encoding="utf-8")
    print(text)
    return 0 if result.passed else 1
