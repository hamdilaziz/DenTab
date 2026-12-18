#!/usr/bin/env python3
"""Backward-compatible wrapper for `dentab tsr` (see `dentab tsr --help`)."""

import sys

from dentab.cli import main

if __name__ == "__main__":
    main(["tsr", *sys.argv[1:]])
