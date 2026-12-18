#!/usr/bin/env python3
"""Backward-compatible wrapper for `dentab eval-tqa` (see `dentab eval-tqa --help`)."""

import sys

from dentab.cli import main

if __name__ == "__main__":
    main(["eval-tqa", *sys.argv[1:]])
