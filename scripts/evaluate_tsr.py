#!/usr/bin/env python3
"""Backward-compatible wrapper for `dentab eval-tsr` (see `dentab eval-tsr --help`)."""

import sys

from dentab.cli import main

if __name__ == "__main__":
    main(["eval-tsr", *sys.argv[1:]])
