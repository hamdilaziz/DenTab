#!/usr/bin/env python3
"""Backward-compatible wrapper for `dentab eval-robustness` (see `dentab eval-robustness --help`)."""

import sys

from dentab.cli import main

if __name__ == "__main__":
    main(["eval-robustness", *sys.argv[1:]])
