#!/usr/bin/env python3
"""Run the self-checking demonstrations: ``python run_demos.py``."""

import sys

from facet import demos


def main() -> int:
    for index, demo in enumerate(demos.run_all()):
        if index:
            print()
        print(demos.render(demo))
    return 0


if __name__ == "__main__":
    sys.exit(main())
