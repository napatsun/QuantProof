"""The `qts` command. Subcommands are added together with the features they run."""

import argparse
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="qts", description="QuantTouchstone command line")
    parser.parse_args(argv)
    parser.print_help()
    return 0
