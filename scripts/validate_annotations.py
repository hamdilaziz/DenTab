#!/usr/bin/env python3
"""Backward-compatible wrapper for `dentab validate` (see `dentab validate --help`)."""

import sys

from dentab.cli import main

if __name__ == "__main__":
    main(["validate", *sys.argv[1:]])
