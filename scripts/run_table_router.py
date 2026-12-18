#!/usr/bin/env python3
"""Backward-compatible wrapper for `dentab router` (see `dentab router --help`)."""

import sys

from dentab.cli import main

if __name__ == "__main__":
    main(["router", *sys.argv[1:]])
