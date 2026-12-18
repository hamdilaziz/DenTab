#!/usr/bin/env python3
"""Backward-compatible wrapper for `dentab robustness` (see `dentab robustness --help`)."""

import sys

from dentab.cli import main

if __name__ == "__main__":
    main(["robustness", *sys.argv[1:]])
