#!/usr/bin/env python3
"""Backward-compatible wrapper for `dentab tqa` (see `dentab tqa --help`)."""

import sys

from dentab.cli import main

if __name__ == "__main__":
    main(["tqa", *sys.argv[1:]])
