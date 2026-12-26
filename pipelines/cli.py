"""The `qts` command. Subcommands are added together with the features they run."""

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from app.db.engine import get_engine
from quanttouchstone.audit.calibration import FULL, Settings, calibrate, markdown
from quanttouchstone.synthetic import DEFAULT_SEED

from pipelines import demo, research
from pipelines.jobs import cli as jobs
from pipelines.schedule import cli as schedule


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="qts", description="QuantTouchstone command line")
    parser.set_defaults(run=None)
    commands = parser.add_subparsers(title="commands")
    _add_calibration(commands.add_parser("calibration", help="test the audit on simulated markets"))
    _add_demo(commands.add_parser("demo", help="load the made-up demo data"))
    jobs.add_commands(commands)
    research.add_commands(commands)
    schedule.add_commands(commands)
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


def _add_demo(parser: argparse.ArgumentParser) -> None:
    build = parser.add_subparsers(required=True).add_parser(
        "build", help="write the demo data to DATABASE_URL (spec 03, section 10)"
    )
    build.add_argument("--seed", type=int, default=DEFAULT_SEED)
    build.add_argument(
        "--if-needed", action="store_true", help="do nothing if this demo is complete already"
    )
    build.set_defaults(run=_run_demo_build)


def _run_demo_build(arguments: argparse.Namespace) -> int:
    if not os.environ.get("DATABASE_URL"):
        print("qts demo build: DATABASE_URL is not set", file=sys.stderr)
        return 1
    try:
        outcome = demo.build_demo(get_engine(), arguments.seed, if_needed=arguments.if_needed)
    except demo.ERRORS as error:
        print(f"qts demo build: FAILED: {demo.describe(error)}", file=sys.stderr)
        return 1
    what = "built" if outcome.built else "already complete, skipped"
    print(f"demo data {what}: {outcome.rows:,} rows up to {outcome.data_through}")
    return 0
