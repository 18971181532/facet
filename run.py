#!/usr/bin/env python3
"""Run the command line from a checkout: ``python run.py list``."""

import sys

from facet.cli import main

if __name__ == "__main__":
    sys.exit(main())
