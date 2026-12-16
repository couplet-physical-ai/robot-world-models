"""Command-line entry point: `rwm <command>`."""

from __future__ import annotations

import argparse

from robot_world_models import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rwm", description=__doc__)
    parser.add_argument("--version", action="version", version=f"rwm {__version__}")
    parser.parse_args(argv)
    parser.print_help()
    return 0
